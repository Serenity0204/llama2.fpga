#include "engine/Transformer.hpp"

#include <stdio.h>
#include <stdlib.h>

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
                this->backend->gemmOut32(layer.wo, attnMat, resDelta32Mat);
                for (size_t t = 0; t < numTokens; ++t)
                {
                    addShiftedResidual(x32Mat[t], resDelta32Mat[t], 0);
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
                this->backend->gemmOut32(layer.w2, hpMat, resDelta32Mat);
                for (size_t t = 0; t < numTokens; ++t)
                {
                    addShiftedResidual(x32Mat[t], resDelta32Mat[t], hpShiftK[t]);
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
                this->backend->gemvOut32(layer.wo, attnVec, resDelta32Vec);
                addShiftedResidual(x32Vec, resDelta32Vec, 0);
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
                this->backend->gemvOut32(layer.w2, hpVec, resDelta32Vec);
                addShiftedResidual(x32Vec, resDelta32Vec, hpShiftK);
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

void Transformer::decode(int token, SequenceState& seq, Span<int32_t> logitsOut)
{
    if (!this->loaded) return;

    Profiler::instance().setPhase(ProfilePhase::Decode);
    Profiler::instance().recordTokens(ProfilePhase::Decode, 1u);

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
