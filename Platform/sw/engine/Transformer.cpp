#include "engine/Transformer.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "model/ModelLoader.hpp"
#include "profiling/Profiler.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

    void failAlloc(const char* name)
    {
        printf("Llama2: failed to allocate %s\n", name);
        exit(1);
    }

    constexpr int RES_MAX_ROWS = 65535;
    constexpr int RES_MAX_SCORE_BLOCK_LEN = 4096;

    bool isAligned16(const void* ptr)
    {
        return (reinterpret_cast<uintptr_t>(ptr) & (DMA_ALIGNMENT - 1u)) == 0u;
    }

    bool canNpuLinear(const QuantMatrix& w, bool requireSingleTile)
    {
        if (w.cols < 32 || w.cols > 2048 || (w.cols % 32) != 0)
        {
            return false;
        }
        if (w.rows < 1 || (requireSingleTile && w.rows > RES_MAX_ROWS))
        {
            return false;
        }
        if (w.wbits != 8 && !(w.wbits == 6 && NPUDriver::isV7()) && !(w.wbits == 4 && w.gshift >= 5 && w.gshift <= 7))
        {
            return false;
        }
        if (w.data.empty() || !isAligned16(w.data.data()))
        {
            return false;
        }
        return true;
    }

    struct ResidentActLayout
    {
        uint16_t x;
        uint16_t xb;
        uint16_t q16;
        uint16_t q;
        uint16_t k16;
        uint16_t k;
        uint16_t v;
        uint16_t attn;
        uint16_t h1;
        uint16_t h3;
        uint16_t hp;
        uint16_t tmp32;
        size_t totalBytes;
    };

    ResidentActLayout computeResidentLayout(const ModelConfig& cfg)
    {
        const size_t dim = static_cast<size_t>(cfg.dim);
        const size_t kvDim = static_cast<size_t>(cfg.kvDim());
        const size_t paddedHidden = static_cast<size_t>(cfg.paddedHiddenDim());
        const bool hdr = cfg.highDynamicRange;

        size_t cur = 0u;
        auto alloc = [&](size_t bytes) -> uint16_t
        {
            const uint16_t off = static_cast<uint16_t>(cur);
            cur += alignUp(bytes, DMA_ALIGNMENT);
            return off;
        };

        ResidentActLayout lay = {};
        lay.x = alloc(dim * (hdr ? sizeof(int32_t) : sizeof(int16_t)));
        lay.xb = alloc(dim);
        lay.q16 = alloc(dim * sizeof(int16_t));
        lay.q = alloc(dim);
        lay.k16 = alloc(kvDim * sizeof(int16_t));
        lay.k = alloc(kvDim);
        lay.v = alloc(kvDim);
        lay.attn = alloc(dim);
        lay.h1 = alloc(paddedHidden * (hdr ? sizeof(int16_t) : sizeof(int8_t)));
        lay.h3 = alloc(paddedHidden * (hdr ? sizeof(int16_t) : sizeof(int8_t)));
        lay.hp = alloc(paddedHidden);
        lay.tmp32 = hdr ? alloc(paddedHidden * sizeof(int32_t)) : 0u;
        lay.totalBytes = cur;
        return lay;
    }

    struct ResidentFlashCtx
    {
        uint16_t qAct;
        uint16_t outAct;
        int numPositions;
        int numHeads;
        int kvMul;
        int headSize;
        int kvDim;
        const int32_t* expLutDdr;
        Requant scoreRq;
        Requant attendRq;
        int blockIdx;
        bool ok;
    };

    void residentFlashVisitor(const KVBlock& block, void* userData)
    {
        ResidentFlashCtx* ctx = static_cast<ResidentFlashCtx*>(userData);
        if (!ctx->ok)
        {
            return;
        }

        const int blockLen = static_cast<int>(block.keys.rows());
        const size_t kvStrideBytes = static_cast<size_t>(ctx->kvDim);

        int offset = 0;
        while (offset < blockLen)
        {
            const int remaining = blockLen - offset;
            const int len = remaining < RES_MAX_SCORE_BLOCK_LEN ? remaining : RES_MAX_SCORE_BLOCK_LEN;
            const int8_t* keysPtr = block.keys[static_cast<size_t>(offset)].data();
            const int8_t* valuesPtr = block.values[static_cast<size_t>(offset)].data();

            if (!isAligned16(keysPtr) || !isAligned16(valuesPtr) || (block.keys.stride() != kvStrideBytes) ||
                (block.values.stride() != kvStrideBytes))
            {
                ctx->ok = false;
                return;
            }

            NPUDriver::AttnFlashCmd cmd = {};
            cmd.qAct = ctx->qAct;
            cmd.outAct = ctx->outAct;
            cmd.keysDdr = keysPtr;
            cmd.valuesDdr = valuesPtr;
            cmd.expLutDdr = ctx->expLutDdr;
            cmd.blockLen = len;
            cmd.numHeads = ctx->numHeads;
            cmd.kvMul = ctx->kvMul;
            cmd.headSize = ctx->headSize;
            cmd.firstBlock = (ctx->blockIdx == 0);
            cmd.lastBlock = (block.startPos + offset + len == ctx->numPositions);
            cmd.scoreRq = ctx->scoreRq;
            cmd.attendRq = ctx->attendRq;

            if (!NPUDriver::attnFlashAsync(cmd).ok())
            {
                ctx->ok = false;
                return;
            }

            ++ctx->blockIdx;
            offset += len;
        }
    }

    void addShiftedResidual(Span<int32_t> x, Span<const int32_t> delta, int shiftK)
    {
        const size_t size = x.size();
        if (shiftK > 0)
        {
            const int64_t half = int64_t{1} << (shiftK - 1);
            for (size_t i = 0; i < size; ++i)
            {
                x[i] = sat32(static_cast<int64_t>(x[i]) + ((static_cast<int64_t>(delta[i]) + half) >> shiftK));
            }
        }
        else if (shiftK == 0)
        {
            for (size_t i = 0; i < size; ++i)
            {
                x[i] = sat32(static_cast<int64_t>(x[i]) + static_cast<int64_t>(delta[i]));
            }
        }
        else
        {
            const int64_t scale = int64_t{1} << (-shiftK);
            for (size_t i = 0; i < size; ++i)
            {
                x[i] = sat32(static_cast<int64_t>(x[i]) + static_cast<int64_t>(delta[i]) * scale);
            }
        }
    }

} // namespace

Transformer::Transformer() : config{}, weights{}, backend(nullptr), attention(nullptr), kvCache(nullptr), loaded(false)
{
}

void Transformer::load(Span<const uint8_t> payload, ComputeBackendInterface* backendPtr,
                       AttentionInterface* attentionPtr, KVCacheInterface* kvCachePtr)
{
    ModelLoader::load(payload, this->config, this->weights);
    this->backend = backendPtr;
    this->attention = attentionPtr;
    this->kvCache = kvCachePtr;
    this->allocateWorkspaces();
    this->loaded = true;
}

void Transformer::allocateWorkspaces()
{
    const size_t dim = static_cast<size_t>(this->config.dim);
    const size_t kvDim = static_cast<size_t>(this->config.kvDim());
    const size_t paddedHidden = static_cast<size_t>(this->config.paddedHiddenDim());
    const size_t vocab = static_cast<size_t>(this->config.vocabSize);
    const size_t tile = static_cast<size_t>(PREFILL_TILE_TOKENS);

    if (!this->xTile.resize(tile * dim) || !this->xbTile.resize(tile * dim) || !this->q16Tile.resize(tile * dim) ||
        !this->k16Tile.resize(tile * kvDim) || !this->vTile.resize(tile * kvDim) || !this->qTile.resize(tile * dim) ||
        !this->kTile.resize(tile * kvDim) || !this->attnTile.resize(tile * dim) ||
        !this->h1Tile.resize(tile * paddedHidden) || !this->h3Tile.resize(tile * paddedHidden) ||
        !this->hpTile.resize(tile * paddedHidden))
    {
        failAlloc("prefill tile workspace");
    }

    if (!this->x.resize(dim) || !this->xb.resize(dim) || !this->q16.resize(dim) || !this->k16.resize(kvDim) ||
        !this->q.resize(dim) || !this->k.resize(kvDim) || !this->v.resize(kvDim) || !this->attn.resize(dim) ||
        !this->h1.resize(paddedHidden) || !this->h3.resize(paddedHidden) || !this->hp.resize(paddedHidden) ||
        !this->logits.resize(vocab))
    {
        failAlloc("decode workspace");
    }

    if (this->config.highDynamicRange)
    {
        if (!this->x32Tile.resize(tile * dim) || !this->resDelta32Tile.resize(tile * dim) ||
            !this->h1_16Tile.resize(tile * paddedHidden) || !this->h3_16Tile.resize(tile * paddedHidden) ||
            !this->x32.resize(dim) || !this->resDelta32.resize(dim) || !this->h1_16.resize(paddedHidden) ||
            !this->h3_16.resize(paddedHidden) || !this->hpTmp32.resize(paddedHidden))
        {
            failAlloc("HDR workspace");
        }
    }
}

AttentionParams Transformer::makeAttentionParams(const LayerWeights& layer) const
{
    AttentionParams params = {};
    params.numHeads = this->config.numHeads;
    params.numKvHeads = this->config.numKvHeads;
    params.headSize = this->config.headSize();
    params.scoreRq = layer.scoreRq;
    params.attendRq = layer.attendRq;
    params.softmaxTable = this->weights.softmax;
    return params;
}

void Transformer::runTileLayers(Span<const int> tileTokens, int startPos, int seqId)
{
    const size_t numTokens = tileTokens.size();
    const size_t dim = static_cast<size_t>(this->config.dim);
    const size_t kvDim = static_cast<size_t>(this->config.kvDim());
    const size_t hidden = static_cast<size_t>(this->config.hiddenDim);
    const size_t paddedHidden = static_cast<size_t>(this->config.paddedHiddenDim());
    const int headSize = this->config.headSize();

    const bool hdr = this->config.highDynamicRange;
    MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int32_t> x32Mat =
        hdr ? this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens) : MatrixView<int32_t>();
    MatrixView<int32_t> resDelta32Mat =
        hdr ? this->resDelta32Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens) : MatrixView<int32_t>();
    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int16_t> q16Mat = this->q16Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int16_t> k16Mat = this->k16Tile.asMatrix(PREFILL_TILE_TOKENS, kvDim).subRows(0, numTokens);
    MatrixView<int8_t> vMat = this->vTile.asMatrix(PREFILL_TILE_TOKENS, kvDim).subRows(0, numTokens);
    MatrixView<int8_t> qMat = this->qTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int8_t> kMat = this->kTile.asMatrix(PREFILL_TILE_TOKENS, kvDim).subRows(0, numTokens);
    MatrixView<int8_t> attnMat = this->attnTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int8_t> h1Mat = this->h1Tile.asMatrix(PREFILL_TILE_TOKENS, paddedHidden).subRows(0, numTokens);
    MatrixView<int8_t> h3Mat = this->h3Tile.asMatrix(PREFILL_TILE_TOKENS, paddedHidden).subRows(0, numTokens);
    MatrixView<int16_t> h1_16Mat =
        hdr ? this->h1_16Tile.asMatrix(PREFILL_TILE_TOKENS, paddedHidden).subRows(0, numTokens) : MatrixView<int16_t>();
    MatrixView<int16_t> h3_16Mat =
        hdr ? this->h3_16Tile.asMatrix(PREFILL_TILE_TOKENS, paddedHidden).subRows(0, numTokens) : MatrixView<int16_t>();
    MatrixView<int8_t> hpMat = this->hpTile.asMatrix(PREFILL_TILE_TOKENS, paddedHidden).subRows(0, numTokens);
    int hpShiftK[PREFILL_TILE_TOKENS] = {};

    {
        ScopedProfile profile(ProfileOp::Embedding);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const size_t tok = static_cast<size_t>(tileTokens[t]);
            if (hdr)
            {
                this->backend->embed32(this->weights.tokenTable[tok], this->weights.tokenRq[tok], x32Mat[t]);
            }
            else
            {
                this->backend->embed(this->weights.tokenTable[tok], this->weights.tokenRq[tok], xMat[t]);
            }
        }
    }

    for (int l = 0; l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = this->weights.layers[static_cast<size_t>(l)];

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            for (size_t t = 0; t < numTokens; ++t)
            {
                if (hdr)
                {
                    this->backend->rmsNorm32(x32Mat[t], layer.rmsAtt, this->config.normEps, xbMat[t]);
                }
                else
                {
                    this->backend->rmsNorm(xMat[t], layer.rmsAtt, this->config.normEps, xbMat[t]);
                }
            }
        }

        {
            ScopedProfile profile(ProfileOp::QkvProj);
            this->backend->gemmOut16(layer.wq, xbMat, q16Mat);
            this->backend->gemmOut16(layer.wk, xbMat, k16Mat);
            this->backend->gemmOut8(layer.wv, xbMat, vMat);
        }

        {
            ScopedProfile profile(ProfileOp::Rope);
            for (size_t t = 0; t < numTokens; ++t)
            {
                const Span<const int16_t> cosSin =
                    this->weights.rope[static_cast<size_t>(startPos + static_cast<int>(t))];
                this->backend->ropeRotate(q16Mat[t], cosSin, headSize, layer.ropeQ, qMat[t]);
                this->backend->ropeRotate(k16Mat[t], cosSin, headSize, layer.ropeK, kMat[t]);
            }
        }

        {
            ScopedProfile profile(ProfileOp::KvStore);
            this->kvCache->appendBatch(seqId, l, startPos, kMat, vMat);
        }

        const AttentionParams attnParams = this->makeAttentionParams(layer);
        this->attention->prefill(qMat, *this->kvCache, seqId, l, startPos, attnParams, attnMat);

        {
            ScopedProfile profile(ProfileOp::OutProj);
            if (hdr)
            {
                if (NPUDriver::isV7())
                {
                    this->backend->gemmResidual32(layer.wo, attnMat, x32Mat);
                }
                else
                {
                    this->backend->gemmOut32(layer.wo, attnMat, resDelta32Mat);
                    for (size_t t = 0; t < numTokens; ++t)
                    {
                        addShiftedResidual(x32Mat[t], resDelta32Mat[t], 0);
                    }
                }
            }
            else
            {
                this->backend->gemmResidual(layer.wo, attnMat, xMat);
            }
        }

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            for (size_t t = 0; t < numTokens; ++t)
            {
                if (hdr)
                {
                    this->backend->rmsNorm32(x32Mat[t], layer.rmsFfn, this->config.normEps, xbMat[t]);
                }
                else
                {
                    this->backend->rmsNorm(xMat[t], layer.rmsFfn, this->config.normEps, xbMat[t]);
                }
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnGateUp);
            if (hdr)
            {
                this->backend->gemmOut16(layer.w1, xbMat, h1_16Mat);
                this->backend->gemmOut16(layer.w3, xbMat, h3_16Mat);
            }
            else
            {
                this->backend->gemmOut8(layer.w1, xbMat, h1Mat);
                this->backend->gemmOut8(layer.w3, xbMat, h3Mat);
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnSwiGlu);
            if (hdr)
            {
                Span<int32_t> tmpSpan = this->hpTmp32.asSpan().subspan(0, hidden);
                for (size_t t = 0; t < numTokens; ++t)
                {
                    hpShiftK[t] =
                        this->backend->swiglu16Dyn(h1_16Mat[t].subspan(0, hidden), h3_16Mat[t].subspan(0, hidden),
                                                   layer.silu, layer.swigluRq, tmpSpan, hpMat[t].subspan(0, hidden));
                }
            }
            else
            {
                for (size_t t = 0; t < numTokens; ++t)
                {
                    this->backend->swiglu(h1Mat[t].subspan(0, hidden), h3Mat[t].subspan(0, hidden), layer.silu,
                                          layer.swigluRq, hpMat[t].subspan(0, hidden));
                }
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnDown);
            if (hdr)
            {
                bool allZeroShift = NPUDriver::isV7();
                for (size_t t = 0; allZeroShift && t < numTokens; ++t)
                {
                    allZeroShift = (hpShiftK[t] == 0);
                }
                if (allZeroShift)
                {
                    this->backend->gemmResidual32(layer.w2, hpMat, x32Mat);
                }
                else
                {
                    this->backend->gemmOut32(layer.w2, hpMat, resDelta32Mat);
                    for (size_t t = 0; t < numTokens; ++t)
                    {
                        addShiftedResidual(x32Mat[t], resDelta32Mat[t], hpShiftK[t]);
                    }
                }
            }
            else
            {
                this->backend->gemmResidual(layer.w2, hpMat, xMat);
            }
        }
    }
}

void Transformer::prefill(Span<const int> promptTokens, SequenceState& seq, Span<int32_t> lastLogitsOut)
{
    if (!this->loaded || promptTokens.empty()) return;

    Profiler::instance().setPhase(ProfilePhase::Prefill);
    Profiler::instance().recordTokens(ProfilePhase::Prefill, static_cast<uint32_t>(promptTokens.size()));

    const size_t dim = static_cast<size_t>(this->config.dim);
    size_t offset = 0;
    size_t lastTileSize = 0;

    while (offset < promptTokens.size())
    {
        const size_t remaining = promptTokens.size() - offset;
        const size_t tileCount =
            remaining < static_cast<size_t>(PREFILL_TILE_TOKENS) ? remaining : static_cast<size_t>(PREFILL_TILE_TOKENS);
        this->runTileLayers(promptTokens.subspan(offset, tileCount), seq.currentPos + static_cast<int>(offset),
                            seq.seqId);
        offset += tileCount;
        lastTileSize = tileCount;
    }

    const size_t lastRow = lastTileSize - 1u;
    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim);

    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        if (this->config.highDynamicRange)
        {
            MatrixView<int32_t> x32Mat = this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm32(x32Mat[lastRow], this->weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
        else
        {
            MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm(xMat[lastRow], this->weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
    }

    {
        ScopedProfile profile(ProfileOp::Classifier);
        this->backend->gemvOut32(this->weights.wcls, xbMat[lastRow], lastLogitsOut);
    }

    seq.advance(static_cast<int>(promptTokens.size()));
}

int Transformer::prefillNextToken(Span<const int> promptTokens, SequenceState& seq, SamplerInterface& sampler)
{
    if (!sampler.isGreedy())
    {
        Span<int32_t> logitsView = this->logits.asSpan();
        this->prefill(promptTokens, seq, logitsView);
        return sampler.sample(logitsView);
    }

    if (!this->loaded || promptTokens.empty()) return 0;

    Profiler::instance().setPhase(ProfilePhase::Prefill);
    Profiler::instance().recordTokens(ProfilePhase::Prefill, static_cast<uint32_t>(promptTokens.size()));

    const size_t dim = static_cast<size_t>(this->config.dim);
    size_t offset = 0;
    size_t lastTileSize = 0;

    while (offset < promptTokens.size())
    {
        const size_t remaining = promptTokens.size() - offset;
        const size_t tileCount =
            remaining < static_cast<size_t>(PREFILL_TILE_TOKENS) ? remaining : static_cast<size_t>(PREFILL_TILE_TOKENS);
        this->runTileLayers(promptTokens.subspan(offset, tileCount), seq.currentPos + static_cast<int>(offset),
                            seq.seqId);
        offset += tileCount;
        lastTileSize = tileCount;
    }

    const size_t lastRow = lastTileSize - 1u;
    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim);

    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        if (this->config.highDynamicRange)
        {
            MatrixView<int32_t> x32Mat = this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm32(x32Mat[lastRow], this->weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
        else
        {
            MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm(xMat[lastRow], this->weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
    }

    int nextToken = 0;
    {
        ScopedProfile profile(ProfileOp::Classifier);
        nextToken = this->backend->gemvArgmax(this->weights.wcls, xbMat[lastRow]);
    }

    seq.advance(static_cast<int>(promptTokens.size()));
    return nextToken;
}

void Transformer::forwardBatch(Span<const int> tokens, SequenceState& seq, MatrixView<int32_t> logitsOut)
{
    if (!this->loaded || tokens.empty()) return;

    Profiler::instance().setPhase(ProfilePhase::Prefill);
    Profiler::instance().recordTokens(ProfilePhase::Prefill, static_cast<uint32_t>(tokens.size()));

    const size_t dim = static_cast<size_t>(this->config.dim);
    size_t offset = 0;

    while (offset < tokens.size())
    {
        const size_t remaining = tokens.size() - offset;
        const size_t tileCount =
            remaining < static_cast<size_t>(PREFILL_TILE_TOKENS) ? remaining : static_cast<size_t>(PREFILL_TILE_TOKENS);

        this->runTileLayers(tokens.subspan(offset, tileCount), seq.currentPos + static_cast<int>(offset), seq.seqId);

        MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            if (this->config.highDynamicRange)
            {
                MatrixView<int32_t> x32Mat = this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);
                for (size_t t = 0; t < tileCount; ++t)
                {
                    this->backend->rmsNorm32(x32Mat[t], this->weights.rmsFinal, this->config.normEps, xbMat[t]);
                }
            }
            else
            {
                MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);
                for (size_t t = 0; t < tileCount; ++t)
                {
                    this->backend->rmsNorm(xMat[t], this->weights.rmsFinal, this->config.normEps, xbMat[t]);
                }
            }
        }

        {
            ScopedProfile profile(ProfileOp::Classifier);
            this->backend->gemmOut32(this->weights.wcls, xbMat, logitsOut.subRows(offset, tileCount));
        }

        offset += tileCount;
    }

    seq.advance(static_cast<int>(tokens.size()));
}

void Transformer::runSingleTokenLayers(int token, int pos, int seqId)
{
    const size_t hidden = static_cast<size_t>(this->config.hiddenDim);
    const int headSize = this->config.headSize();
    const Span<const int16_t> cosSin = this->weights.rope[static_cast<size_t>(pos)];

    const bool hdr = this->config.highDynamicRange;
    Span<int16_t> xVec = this->x.asSpan();
    Span<int32_t> x32Vec = hdr ? this->x32.asSpan() : Span<int32_t>();
    Span<int32_t> resDelta32Vec = hdr ? this->resDelta32.asSpan() : Span<int32_t>();
    Span<int8_t> xbVec = this->xb.asSpan();
    Span<int16_t> q16Vec = this->q16.asSpan();
    Span<int16_t> k16Vec = this->k16.asSpan();
    Span<int8_t> qVec = this->q.asSpan();
    Span<int8_t> kVec = this->k.asSpan();
    Span<int8_t> vVec = this->v.asSpan();
    Span<int8_t> attnVec = this->attn.asSpan();
    Span<int8_t> h1Vec = this->h1.asSpan();
    Span<int8_t> h3Vec = this->h3.asSpan();
    Span<int16_t> h1_16Vec = hdr ? this->h1_16.asSpan() : Span<int16_t>();
    Span<int16_t> h3_16Vec = hdr ? this->h3_16.asSpan() : Span<int16_t>();
    Span<int8_t> hpVec = this->hp.asSpan();

    {
        ScopedProfile profile(ProfileOp::Embedding);
        const size_t tok = static_cast<size_t>(token);
        if (hdr)
        {
            this->backend->embed32(this->weights.tokenTable[tok], this->weights.tokenRq[tok], x32Vec);
        }
        else
        {
            this->backend->embed(this->weights.tokenTable[tok], this->weights.tokenRq[tok], xVec);
        }
    }

    for (int l = 0; l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = this->weights.layers[static_cast<size_t>(l)];

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            if (hdr)
            {
                this->backend->rmsNorm32(x32Vec, layer.rmsAtt, this->config.normEps, xbVec);
            }
            else
            {
                this->backend->rmsNorm(xVec, layer.rmsAtt, this->config.normEps, xbVec);
            }
        }

        {
            ScopedProfile profile(ProfileOp::QkvProj);
            this->backend->gemvOut16(layer.wq, xbVec, q16Vec);
            this->backend->gemvOut16(layer.wk, xbVec, k16Vec);
            this->backend->gemvOut8(layer.wv, xbVec, vVec);
        }

        {
            ScopedProfile profile(ProfileOp::Rope);
            this->backend->ropeRotate(q16Vec, cosSin, headSize, layer.ropeQ, qVec);
            this->backend->ropeRotate(k16Vec, cosSin, headSize, layer.ropeK, kVec);
        }

        {
            ScopedProfile profile(ProfileOp::KvStore);
            this->kvCache->append(seqId, l, pos, kVec, vVec);
        }

        const AttentionParams attnParams = this->makeAttentionParams(layer);
        this->attention->decode(qVec, *this->kvCache, seqId, l, pos, attnParams, attnVec);

        {
            ScopedProfile profile(ProfileOp::OutProj);
            if (hdr)
            {
                if (NPUDriver::isV7())
                {
                    this->backend->gemvResidual32(layer.wo, attnVec, x32Vec);
                }
                else
                {
                    this->backend->gemvOut32(layer.wo, attnVec, resDelta32Vec);
                    addShiftedResidual(x32Vec, resDelta32Vec, 0);
                }
            }
            else
            {
                this->backend->gemvResidual(layer.wo, attnVec, xVec);
            }
        }

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            if (hdr)
            {
                this->backend->rmsNorm32(x32Vec, layer.rmsFfn, this->config.normEps, xbVec);
            }
            else
            {
                this->backend->rmsNorm(xVec, layer.rmsFfn, this->config.normEps, xbVec);
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnGateUp);
            if (hdr)
            {
                this->backend->gemvOut16(layer.w1, xbVec, h1_16Vec);
                this->backend->gemvOut16(layer.w3, xbVec, h3_16Vec);
            }
            else
            {
                this->backend->gemvOut8(layer.w1, xbVec, h1Vec);
                this->backend->gemvOut8(layer.w3, xbVec, h3Vec);
            }
        }

        int hpShiftK = 0;
        {
            ScopedProfile profile(ProfileOp::FfnSwiGlu);
            if (hdr)
            {
                hpShiftK = this->backend->swiglu16Dyn(
                    h1_16Vec.subspan(0, hidden), h3_16Vec.subspan(0, hidden), layer.silu, layer.swigluRq,
                    this->hpTmp32.asSpan().subspan(0, hidden), hpVec.subspan(0, hidden));
            }
            else
            {
                this->backend->swiglu(h1Vec.subspan(0, hidden), h3Vec.subspan(0, hidden), layer.silu, layer.swigluRq,
                                      hpVec.subspan(0, hidden));
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnDown);
            if (hdr)
            {
                if (NPUDriver::isV7() && hpShiftK == 0)
                {
                    this->backend->gemvResidual32(layer.w2, hpVec, x32Vec);
                }
                else
                {
                    this->backend->gemvOut32(layer.w2, hpVec, resDelta32Vec);
                    addShiftedResidual(x32Vec, resDelta32Vec, hpShiftK);
                }
            }
            else
            {
                this->backend->gemvResidual(layer.w2, hpVec, xVec);
            }
        }
    }

    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        if (hdr)
        {
            this->backend->rmsNorm32(x32Vec, this->weights.rmsFinal, this->config.normEps, xbVec);
        }
        else
        {
            this->backend->rmsNorm(xVec, this->weights.rmsFinal, this->config.normEps, xbVec);
        }
    }
}

bool Transformer::canUseResidentDecode() const
{
    if (!this->loaded || this->backend == nullptr || this->attention == nullptr || this->kvCache == nullptr)
    {
        return false;
    }
    if (!NPUDriver::isV6() || strcmp(this->backend->name(), "npu") != 0 || !this->attention->isNPUFlashCapable())
    {
        return false;
    }

    const int dim = this->config.dim;
    const int kvDim = this->config.kvDim();
    const int hidden = this->config.hiddenDim;
    const int paddedHidden = this->config.paddedHiddenDim();
    const int numHeads = this->config.numHeads;
    const int numKvHeads = this->config.numKvHeads;
    const int headSize = this->config.headSize();
    const bool hdr = this->config.highDynamicRange;

    if (dim < 32 || dim > 1024 || (dim % 32) != 0 || kvDim < 16 || kvDim > 1024 || (kvDim % 16) != 0)
    {
        return false;
    }
    if (numHeads < 1 || numHeads > 16 || numKvHeads < 1 || (numHeads % numKvHeads) != 0)
    {
        return false;
    }
    if (headSize < 8 || headSize > 128 || (headSize % 8) != 0)
    {
        return false;
    }
    if (hidden < 1 || hidden > 4096 || paddedHidden < 32 || paddedHidden > 2048 || (paddedHidden % 32) != 0)
    {
        return false;
    }
    if (this->weights.softmax.exp.size() != 1024u || !isAligned16(this->weights.softmax.exp.data()))
    {
        return false;
    }
    if (this->weights.rmsFinal.rq.size() < static_cast<size_t>(dim) || !isAligned16(this->weights.rmsFinal.rq.data()))
    {
        return false;
    }
    if (this->weights.rope.rows() < static_cast<size_t>(this->config.seqLen) ||
        !isAligned16(this->weights.rope[0].data()) ||
        ((this->weights.rope.stride() * sizeof(int16_t)) % DMA_ALIGNMENT) != 0u)
    {
        return false;
    }
    if (!canNpuLinear(this->weights.wcls, false))
    {
        return false;
    }

    const size_t minSilu = hdr ? 257u : 256u;
    for (int l = 0; l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = this->weights.layers[static_cast<size_t>(l)];
        if (layer.rmsAtt.rq.size() < static_cast<size_t>(dim) || !isAligned16(layer.rmsAtt.rq.data()) ||
            layer.rmsFfn.rq.size() < static_cast<size_t>(dim) || !isAligned16(layer.rmsFfn.rq.data()))
        {
            return false;
        }
        if (layer.silu.size() < minSilu || !isAligned16(layer.silu.data()))
        {
            return false;
        }
        if (layer.scoreRq.s < 1 || layer.scoreRq.s > 62 || layer.attendRq.s < 1 || layer.attendRq.s > 62)
        {
            return false;
        }
        if (!canNpuLinear(layer.wq, true) || !canNpuLinear(layer.wk, true) || !canNpuLinear(layer.wv, true) ||
            !canNpuLinear(layer.wo, true) || !canNpuLinear(layer.w1, true) || !canNpuLinear(layer.w3, true) ||
            !canNpuLinear(layer.w2, true))
        {
            return false;
        }
        if (layer.wq.rows != dim || layer.wk.rows != kvDim || layer.wv.rows != kvDim || layer.wo.rows != dim ||
            layer.w1.rows != hidden || layer.w3.rows != hidden || layer.w2.rows != dim ||
            layer.w2.cols != paddedHidden)
        {
            return false;
        }
    }

    const ResidentActLayout lay = computeResidentLayout(this->config);
    return lay.totalBytes <= static_cast<size_t>(NPUDriver::actBytes());
}

bool Transformer::runResidentDecodeLayers(int token, int pos, int seqId, uint16_t& xbActOut, uint16_t& argmaxScratchOut)
{
    if (pos < 0 || pos >= this->config.seqLen)
    {
        return false;
    }

    const int dim = this->config.dim;
    const int kvDim = this->config.kvDim();
    const int hidden = this->config.hiddenDim;
    const int paddedHidden = this->config.paddedHiddenDim();
    const int headSize = this->config.headSize();
    const int numHeads = this->config.numHeads;
    const int kvMul = this->config.kvGroupSize();
    const bool hdr = this->config.highDynamicRange;
    const bool prof = Profiler::instance().isEnabled();
    const uint16_t dimU16 = static_cast<uint16_t>(dim);
    const uint16_t kvDimU16 = static_cast<uint16_t>(kvDim);
    const uint16_t padHiddenU16 = static_cast<uint16_t>(paddedHidden);
    const uint16_t hiddenU16 = static_cast<uint16_t>(hidden);
    const uint16_t hidden16Stride = static_cast<uint16_t>(hidden * sizeof(int16_t));
    const Span<const int16_t> cosSin = this->weights.rope[static_cast<size_t>(pos)];
    const size_t cosSinBytes = alignUp(static_cast<size_t>(headSize) * sizeof(int16_t), DMA_ALIGNMENT);
    const size_t rqBytes = alignUp(static_cast<size_t>(dim) * sizeof(Requant), DMA_ALIGNMENT);
    const size_t siluBytes = hdr ? 528u : 512u;
    const ResidentActLayout lay = computeResidentLayout(this->config);

    auto syncIfProf = [prof]()
    {
        if (prof)
        {
            (void)NPUDriver::wait();
        }
    };

    bool ok = true;

    // 1. Embedding -> ACT_X
    {
        ScopedProfile profile(ProfileOp::Embedding);
        const size_t tok = static_cast<size_t>(token);
        if (hdr)
        {
            this->backend->embed32(this->weights.tokenTable[tok], this->weights.tokenRq[tok], this->x32.asSpan());
            const size_t xBytes = static_cast<size_t>(dim) * sizeof(int32_t);
            CacheOps::cleanRange(this->x32.data(), xBytes);
            ok = ok && NPUDriver::dmaLoadAsync(lay.x, this->x32.data(), static_cast<uint16_t>(xBytes)).ok();
        }
        else
        {
            this->backend->embed(this->weights.tokenTable[tok], this->weights.tokenRq[tok], this->x.asSpan());
            const size_t xBytes = static_cast<size_t>(dim) * sizeof(int16_t);
            CacheOps::cleanRange(this->x.data(), xBytes);
            ok = ok && NPUDriver::dmaLoadAsync(lay.x, this->x.data(), static_cast<uint16_t>(xBytes)).ok();
        }
        syncIfProf();
    }

    // Zero tail of ACT_HP once when hidden < paddedHidden so w2 sees exact zeros.
    if (ok && hidden < paddedHidden)
    {
        memset(this->hp.data() + hidden, 0, static_cast<size_t>(paddedHidden - hidden));
        CacheOps::cleanRange(this->hp.data(), static_cast<size_t>(paddedHidden));
        ok = NPUDriver::dmaLoadAsync(lay.hp, this->hp.data(), padHiddenU16).ok();
    }

    // Ensure no stale dirty CPU cache line can ever evict over NPU Out32 residual deltas.
    if (hdr)
    {
        CacheOps::invalidateRange(this->resDelta32.data(), static_cast<size_t>(dim) * sizeof(int32_t));
    }
    CacheOps::cleanRange(this->weights.softmax.exp.data(), 1024u * sizeof(int32_t));
    CacheOps::cleanRange(cosSin.data(), cosSinBytes);

    // 2. Transformer layers resident inside act_sram.
    for (int l = 0; ok && l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = this->weights.layers[static_cast<size_t>(l)];

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            CacheOps::cleanRange(layer.rmsAtt.rq.data(), rqBytes);
            const NPUDriver::VecRmsNormCmd normCmd = {lay.x, lay.xb, dim, hdr, layer.rmsAtt.rq.data(),
                                                      this->config.normEps};
            ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
            syncIfProf();
        }

        // Queue Q/K/V projections + RoPE with zero CPU stalls.
        {
            ScopedProfile profile(ProfileOp::QkvProj);
            NPUDriver::LinearCmd wqCmd = {&layer.wq, lay.xb, dimU16, 1, Epilogue::Out16, lay.q16,
                                          static_cast<uint16_t>(dim * sizeof(int16_t)), nullptr};
            NPUDriver::LinearCmd wkCmd = {&layer.wk, lay.xb, dimU16, 1, Epilogue::Out16, lay.k16,
                                          static_cast<uint16_t>(kvDim * sizeof(int16_t)), nullptr};
            NPUDriver::LinearCmd wvCmd = {&layer.wv, lay.xb, dimU16, 1, Epilogue::Out8, lay.v, kvDimU16, nullptr};
            ok = ok && NPUDriver::linearAsync(wqCmd).ok();
            if (prof)
            {
                syncIfProf();
            }
            else
            {
                const NPUDriver::VecRopeCmd ropeQCmd = {lay.q16, lay.q, dim, headSize, cosSin.data(), layer.ropeQ};
                ok = ok && NPUDriver::vecRopeAsync(ropeQCmd).ok();
                ok = ok && NPUDriver::linearAsync(wkCmd).ok();
                const NPUDriver::VecRopeCmd ropeKCmd = {lay.k16, lay.k, kvDim, headSize, cosSin.data(), layer.ropeK};
                ok = ok && NPUDriver::vecRopeAsync(ropeKCmd).ok();
                ok = ok && NPUDriver::linearAsync(wvCmd).ok();
            }
        }

        if (prof)
        {
            {
                ScopedProfile profile(ProfileOp::Rope);
                const NPUDriver::VecRopeCmd ropeQCmd = {lay.q16, lay.q, dim, headSize, cosSin.data(), layer.ropeQ};
                ok = ok && NPUDriver::vecRopeAsync(ropeQCmd).ok();
                syncIfProf();
            }
            {
                ScopedProfile profile(ProfileOp::QkvProj);
                NPUDriver::LinearCmd wkCmd = {&layer.wk, lay.xb, dimU16, 1, Epilogue::Out16, lay.k16,
                                              static_cast<uint16_t>(kvDim * sizeof(int16_t)), nullptr};
                ok = ok && NPUDriver::linearAsync(wkCmd).ok();
                syncIfProf();
            }
            {
                ScopedProfile profile(ProfileOp::Rope);
                const NPUDriver::VecRopeCmd ropeKCmd = {lay.k16, lay.k, kvDim, headSize, cosSin.data(), layer.ropeK};
                ok = ok && NPUDriver::vecRopeAsync(ropeKCmd).ok();
                syncIfProf();
            }
            {
                ScopedProfile profile(ProfileOp::QkvProj);
                NPUDriver::LinearCmd wvCmd = {&layer.wv, lay.xb, dimU16, 1, Epilogue::Out8, lay.v, kvDimU16, nullptr};
                ok = ok && NPUDriver::linearAsync(wvCmd).ok();
                syncIfProf();
            }
        }

        // Direct-DMA KV store into 32B-aligned KV cache slots when available.
        {
            ScopedProfile profile(ProfileOp::KvStore);
            int8_t* kPtr = nullptr;
            int8_t* vPtr = nullptr;
            const bool canDirect =
                this->kvCache->directAppendPtrs(seqId, l, pos, &kPtr, &vPtr) &&
                ((reinterpret_cast<uintptr_t>(kPtr) % CACHE_LINE_BYTES) == 0u) &&
                ((reinterpret_cast<uintptr_t>(vPtr) % CACHE_LINE_BYTES) == 0u) &&
                ((static_cast<size_t>(kvDim) % CACHE_LINE_BYTES) == 0u);
            if (canDirect)
            {
                CacheOps::invalidateRange(kPtr, static_cast<size_t>(kvDim));
                CacheOps::invalidateRange(vPtr, static_cast<size_t>(kvDim));
                ok = ok && NPUDriver::dmaStoreAsync(kPtr, lay.k, kvDimU16).ok();
                ok = ok && NPUDriver::dmaStoreAsync(vPtr, lay.v, kvDimU16).ok();
            }
            else
            {
                CacheOps::cleanRange(this->k.data(), static_cast<size_t>(kvDim));
                CacheOps::cleanRange(this->v.data(), static_cast<size_t>(kvDim));
                ok = ok && NPUDriver::dmaStore(this->k.data(), lay.k, kvDimU16).ok();
                ok = ok && NPUDriver::dmaStore(this->v.data(), lay.v, kvDimU16).ok();
                if (ok)
                {
                    CacheOps::invalidateRange(this->k.data(), static_cast<size_t>(kvDim));
                    CacheOps::invalidateRange(this->v.data(), static_cast<size_t>(kvDim));
                    this->kvCache->append(seqId, l, pos, this->k.asSpan(), this->v.asSpan());
                }
            }
            syncIfProf();
        }

        // Fused FlashAttention directly from ACT_Q -> ACT_ATTN.
        {
            ScopedProfile profile(ProfileOp::AttnScores);
            ResidentFlashCtx fCtx = {
                lay.q,
                lay.attn,
                pos + 1,
                numHeads,
                kvMul,
                headSize,
                kvDim,
                this->weights.softmax.exp.data(),
                layer.scoreRq,
                layer.attendRq,
                0,
                ok,
            };
            this->kvCache->visitBlocks(seqId, l, pos + 1, &residentFlashVisitor, &fCtx);
            ok = fCtx.ok;
            syncIfProf();
        }

        // Attention output projection + residual add.
        {
            ScopedProfile profile(ProfileOp::OutProj);
            if (hdr)
            {
                if (NPUDriver::isV7())
                {
                    NPUDriver::LinearCmd woCmd = {&layer.wo, lay.attn, dimU16, 1, Epilogue::Residual32, lay.x,
                                                  static_cast<uint16_t>(dim * sizeof(int32_t)), nullptr};
                    ok = ok && NPUDriver::linearAsync(woCmd).ok();
                }
                else
                {
                    NPUDriver::LinearCmd woCmd = {&layer.wo, lay.attn, dimU16, 1, Epilogue::Out32, 0u, 0u,
                                                  this->resDelta32.data()};
                    const NPUDriver::VecResAdd32Cmd addCmd = {lay.x, 0u, dim, true, this->resDelta32.data(), 0};
                    ok = ok && NPUDriver::linearAsync(woCmd).ok();
                    ok = ok && NPUDriver::vecResAdd32Async(addCmd).ok();
                }
            }
            else
            {
                NPUDriver::LinearCmd woCmd = {&layer.wo, lay.attn, dimU16, 1, Epilogue::Residual, lay.x,
                                              static_cast<uint16_t>(dim * sizeof(int16_t)), nullptr};
                ok = ok && NPUDriver::linearAsync(woCmd).ok();
            }
            syncIfProf();
        }

        // FFN RMSNorm.
        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            CacheOps::cleanRange(layer.rmsFfn.rq.data(), rqBytes);
            const NPUDriver::VecRmsNormCmd normCmd = {lay.x, lay.xb, dim, hdr, layer.rmsFfn.rq.data(),
                                                      this->config.normEps};
            ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
            syncIfProf();
        }

        // FFN gate & up projections.
        {
            ScopedProfile profile(ProfileOp::FfnGateUp);
            if (hdr)
            {
                NPUDriver::LinearCmd w1Cmd = {&layer.w1, lay.xb, dimU16, 1, Epilogue::Out16, lay.h1, hidden16Stride,
                                              nullptr};
                NPUDriver::LinearCmd w3Cmd = {&layer.w3, lay.xb, dimU16, 1, Epilogue::Out16, lay.h3, hidden16Stride,
                                              nullptr};
                ok = ok && NPUDriver::linearAsync(w1Cmd).ok();
                ok = ok && NPUDriver::linearAsync(w3Cmd).ok();
            }
            else
            {
                NPUDriver::LinearCmd w1Cmd = {&layer.w1, lay.xb, dimU16, 1, Epilogue::Out8, lay.h1, hiddenU16, nullptr};
                NPUDriver::LinearCmd w3Cmd = {&layer.w3, lay.xb, dimU16, 1, Epilogue::Out8, lay.h3, hiddenU16, nullptr};
                ok = ok && NPUDriver::linearAsync(w1Cmd).ok();
                ok = ok && NPUDriver::linearAsync(w3Cmd).ok();
            }
            syncIfProf();
        }

        // SwiGLU (sync in HDR mode to retrieve hpShiftK).
        int hpShiftK = 0;
        {
            ScopedProfile profile(ProfileOp::FfnSwiGlu);
            CacheOps::cleanRange(layer.silu.data(), siluBytes);
            if (hdr)
            {
                const NPUDriver::VecSwiglu16DynCmd swCmd = {lay.h1, lay.h3, lay.hp, lay.tmp32, hidden,
                                                            layer.silu.data(), layer.swigluRq};
                const NPUResult res = NPUDriver::vecSwiglu16Dyn(swCmd);
                ok = ok && res.ok();
                hpShiftK = static_cast<int>(NPUDriver::decodeSigned30(res.value));
            }
            else
            {
                const NPUDriver::VecSwiglu8Cmd swCmd = {lay.h1, lay.h3, lay.hp, hidden, layer.silu.data(),
                                                        layer.swigluRq};
                ok = ok && NPUDriver::vecSwiglu8Async(swCmd).ok();
                syncIfProf();
            }
        }

        // FFN down projection + residual add.
        {
            ScopedProfile profile(ProfileOp::FfnDown);
            if (hdr)
            {
                if (NPUDriver::isV7() && hpShiftK == 0)
                {
                    NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, padHiddenU16, 1, Epilogue::Residual32, lay.x,
                                                  static_cast<uint16_t>(dim * sizeof(int32_t)), nullptr};
                    ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
                }
                else
                {
                    NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, padHiddenU16, 1, Epilogue::Out32, 0u, 0u,
                                                  this->resDelta32.data()};
                    const NPUDriver::VecResAdd32Cmd addCmd = {lay.x, 0u, dim, true, this->resDelta32.data(), hpShiftK};
                    ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
                    ok = ok && NPUDriver::vecResAdd32Async(addCmd).ok();
                }
            }
            else
            {
                NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, padHiddenU16, 1, Epilogue::Residual, lay.x,
                                              static_cast<uint16_t>(dim * sizeof(int16_t)), nullptr};
                ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
            }
            syncIfProf();
        }
    }

    // 3. Final RMSNorm -> ACT_XB.
    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        CacheOps::cleanRange(this->weights.rmsFinal.rq.data(), rqBytes);
        const NPUDriver::VecRmsNormCmd normCmd = {lay.x, lay.xb, dim, hdr, this->weights.rmsFinal.rq.data(),
                                                  this->config.normEps};
        ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
        syncIfProf();
    }

    // Check sticky error status from all queued async ops before classifier.
    const NPUResult waitRes = NPUDriver::wait();
    xbActOut = lay.xb;
    argmaxScratchOut = lay.q16;
    return ok && waitRes.ok();
}

void Transformer::decode(int token, SequenceState& seq, Span<int32_t> logitsOut)
{
    if (!this->loaded) return;

    Profiler::instance().setPhase(ProfilePhase::Decode);
    Profiler::instance().recordTokens(ProfilePhase::Decode, 1u);

    if (this->canUseResidentDecode())
    {
        uint16_t xbAct = 0u;
        uint16_t argmaxScratch = 0u;
        const bool layersOk = this->runResidentDecodeLayers(token, seq.currentPos, seq.seqId, xbAct, argmaxScratch);
        if (layersOk)
        {
            ScopedProfile profile(ProfileOp::Classifier);
            const size_t dim = static_cast<size_t>(this->config.dim);
            if (this->weights.wcls.rows <= RES_MAX_ROWS)
            {
                const size_t outBytes = static_cast<size_t>(this->weights.wcls.rows) * sizeof(int32_t);
                const bool useScratch = !isAligned16(logitsOut.data());
                int32_t* dstPtr = useScratch ? this->logits.data() : logitsOut.data();
                CacheOps::cleanRange(dstPtr, outBytes);
                NPUDriver::LinearCmd clsCmd = {&this->weights.wcls, xbAct, static_cast<uint16_t>(dim), 1,
                                               Epilogue::Out32, 0u, 0u, dstPtr};
                if (NPUDriver::linear(clsCmd).ok())
                {
                    CacheOps::invalidateRange(dstPtr, outBytes);
                    if (useScratch)
                    {
                        memcpy(logitsOut.data(), dstPtr, outBytes);
                    }
                    seq.advance(1);
                    return;
                }
            }

            // Row-tiled or fallback classifier path: store ACT_XB to DDR.
            CacheOps::cleanRange(this->xb.data(), dim);
            if (NPUDriver::dmaStore(this->xb.data(), xbAct, static_cast<uint16_t>(dim)).ok())
            {
                CacheOps::invalidateRange(this->xb.data(), dim);
                this->backend->gemvOut32(this->weights.wcls, this->xb.asSpan(), logitsOut);
                seq.advance(1);
                return;
            }
        }
        printf("Llama2: resident decode failed at pos %d\n", seq.currentPos);
        exit(1);
    }

    this->runSingleTokenLayers(token, seq.currentPos, seq.seqId);

    {
        ScopedProfile profile(ProfileOp::Classifier);
        this->backend->gemvOut32(this->weights.wcls, this->xb.asSpan(), logitsOut);
    }

    seq.advance(1);
}

int Transformer::decodeNextToken(int token, SequenceState& seq, SamplerInterface& sampler)
{
    if (!sampler.isGreedy())
    {
        Span<int32_t> logitsView = this->logits.asSpan();
        this->decode(token, seq, logitsView);
        return sampler.sample(logitsView);
    }

    if (!this->loaded) return 0;

    Profiler::instance().setPhase(ProfilePhase::Decode);
    Profiler::instance().recordTokens(ProfilePhase::Decode, 1u);

    if (this->canUseResidentDecode())
    {
        uint16_t xbAct = 0u;
        uint16_t argmaxScratch = 0u;
        const bool layersOk = this->runResidentDecodeLayers(token, seq.currentPos, seq.seqId, xbAct, argmaxScratch);
        if (layersOk)
        {
            ScopedProfile profile(ProfileOp::Classifier);
            const size_t dim = static_cast<size_t>(this->config.dim);
            if (this->weights.wcls.rows <= RES_MAX_ROWS)
            {
                NPUDriver::LinearCmd clsCmd = {&this->weights.wcls, xbAct, static_cast<uint16_t>(dim), 1,
                                               Epilogue::Argmax, argmaxScratch, 0u, nullptr};
                const NPUResult res = NPUDriver::linear(clsCmd);
                if (res.ok())
                {
                    seq.advance(1);
                    return static_cast<int>(res.value);
                }
            }

            // Row-tiled or fallback classifier path: store ACT_XB to DDR.
            CacheOps::cleanRange(this->xb.data(), dim);
            if (NPUDriver::dmaStore(this->xb.data(), xbAct, static_cast<uint16_t>(dim)).ok())
            {
                CacheOps::invalidateRange(this->xb.data(), dim);
                const int nextToken = this->backend->gemvArgmax(this->weights.wcls, this->xb.asSpan());
                seq.advance(1);
                return nextToken;
            }
        }
        printf("Llama2: resident decode failed at pos %d\n", seq.currentPos);
        exit(1);
    }

    this->runSingleTokenLayers(token, seq.currentPos, seq.seqId);

    int nextToken = 0;
    {
        ScopedProfile profile(ProfileOp::Classifier);
        nextToken = this->backend->gemvArgmax(this->weights.wcls, this->xb.asSpan());
    }

    seq.advance(1);
    return nextToken;
}

const ModelConfig& Transformer::getConfig() const
{
    return this->config;
}

const ModelWeights& Transformer::getWeights() const
{
    return this->weights;
}

ComputeBackendInterface* Transformer::getBackend() const
{
    return this->backend;
}
