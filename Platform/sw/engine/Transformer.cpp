#include "engine/Transformer.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "profiling/Profiler.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

    constexpr int RES_MAX_ROWS = 65535;
    constexpr int RES_MAX_SCORE_BLOCK_LEN = 4096;

    void failAlloc(const char* name)
    {
        printf("Llama2: failed to allocate %s\n", name);
        exit(1);
    }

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
        if (w.wbits != 8 && w.wbits != 6 && !(w.wbits == 4 && w.gshift >= 5 && w.gshift <= 7))
        {
            return false;
        }
        return !w.data.empty() && isAligned16(w.data.data());
    }

    struct ResidentActLayout
    {
        uint32_t x;
        uint32_t xb;
        uint32_t q16;
        uint32_t q;
        uint32_t k16;
        uint32_t k;
        uint32_t v;
        uint32_t attn;
        uint32_t h1;
        uint32_t h3;
        uint32_t hp;
        uint32_t tmp32;
        size_t totalBytes;
    };

    ResidentActLayout computeResidentLayout(const ModelConfig& cfg)
    {
        const size_t dim = static_cast<size_t>(cfg.dim);
        const size_t kvDim = static_cast<size_t>(cfg.kvDim());
        const size_t paddedHidden = static_cast<size_t>(cfg.paddedHiddenDim());
        const bool hdr = cfg.highDynamicRange;

        size_t cur = 0u;
        auto alloc = [&](size_t bytes) -> uint32_t
        {
            const uint32_t off = static_cast<uint32_t>(cur);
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

    bool tryBatchedRmsNorm(bool isInt32, const void* xBase, size_t xRowStrideBytes, size_t numTokens, int size,
                           const NormWeights& weights, int32_t eps, int8_t* outBase, size_t outRowStrideBytes)
    {
        if (numTokens < 2u || numTokens > 8u || size < 1 || size > 4096 || !isAligned16(weights.rq.data()) ||
            !isAligned16(xBase) || !isAligned16(outBase))
        {
            return false;
        }
        const size_t elemBytes = isInt32 ? sizeof(int32_t) : sizeof(int16_t);
        const size_t xStride = alignUp(static_cast<size_t>(size) * elemBytes, DMA_ALIGNMENT);
        const size_t outStride = alignUp(static_cast<size_t>(size), DMA_ALIGNMENT);
        if ((xRowStrideBytes % DMA_ALIGNMENT) != 0u || (outRowStrideBytes % DMA_ALIGNMENT) != 0u ||
            xRowStrideBytes < xStride || outRowStrideBytes < outStride)
        {
            return false;
        }
        const size_t xTotal = numTokens * xStride;
        const size_t outTotal = numTokens * outStride;
        if (xTotal + outTotal > static_cast<size_t>(NPUDriver::actBytes()))
        {
            return false;
        }
        const uint32_t xAct = 0u;
        const uint32_t outAct = static_cast<uint32_t>(xTotal);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const uint8_t* src = static_cast<const uint8_t*>(xBase) + t * xRowStrideBytes;
            CacheOps::cleanRange(src, xStride);
            if (!NPUDriver::dmaLoadAsync(xAct + static_cast<uint32_t>(t * xStride), src, static_cast<uint16_t>(xStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        NPUDriver::VecRmsNormCmd cmd = {};
        cmd.xAct = xAct;
        cmd.outAct = outAct;
        cmd.size = size;
        cmd.isInt32 = isInt32;
        cmd.normRqDdr = weights.rq.data();
        cmd.eps = eps;
        cmd.numVecs = static_cast<int>(numTokens);
        cmd.stride0 = static_cast<uint32_t>(xStride);
        cmd.stride1 = static_cast<uint32_t>(outStride);
        if (!NPUDriver::vecRmsNormAsync(cmd).ok())
        {
            (void)NPUDriver::wait();
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            uint8_t* dst = reinterpret_cast<uint8_t*>(outBase) + t * outRowStrideBytes;
            CacheOps::cleanRange(dst, outStride);
            if (!NPUDriver::dmaStoreAsync(dst, outAct + static_cast<uint32_t>(t * outStride),
                                          static_cast<uint16_t>(outStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        if (!NPUDriver::wait().ok())
        {
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            CacheOps::invalidateRange(reinterpret_cast<uint8_t*>(outBase) + t * outRowStrideBytes, outStride);
        }
        return true;
    }

    bool tryBatchedRope(const int16_t* inBase, size_t inRowStrideBytes, size_t numTokens, int dim, int headSize,
                        const int16_t* cosSinBase, size_t cosSinStrideBytes, Requant rq, int8_t* outBase,
                        size_t outRowStrideBytes)
    {
        if (numTokens < 2u || numTokens > 8u || dim < 2 || dim > 4096 || headSize < 2 || headSize > 128 ||
            (dim & 1) != 0 || (headSize & 1) != 0 || (dim % headSize) != 0 || !isAligned16(cosSinBase) ||
            (cosSinStrideBytes % DMA_ALIGNMENT) != 0u || cosSinStrideBytes > 65535u || !isAligned16(inBase) ||
            !isAligned16(outBase))
        {
            return false;
        }
        const size_t inStride = alignUp(static_cast<size_t>(dim) * sizeof(int16_t), DMA_ALIGNMENT);
        const size_t outStride = alignUp(static_cast<size_t>(dim), DMA_ALIGNMENT);
        if ((inRowStrideBytes % DMA_ALIGNMENT) != 0u || (outRowStrideBytes % DMA_ALIGNMENT) != 0u ||
            inRowStrideBytes < inStride || outRowStrideBytes < outStride)
        {
            return false;
        }
        const size_t inTotal = numTokens * inStride;
        const size_t outTotal = numTokens * outStride;
        if (inTotal + outTotal > static_cast<size_t>(NPUDriver::actBytes()))
        {
            return false;
        }
        const uint32_t inAct = 0u;
        const uint32_t outAct = static_cast<uint32_t>(inTotal);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(inBase) + t * inRowStrideBytes;
            CacheOps::cleanRange(src, inStride);
            if (!NPUDriver::dmaLoadAsync(inAct + static_cast<uint32_t>(t * inStride), src,
                                         static_cast<uint16_t>(inStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        NPUDriver::VecRopeCmd cmd = {};
        cmd.inAct = inAct;
        cmd.outAct = outAct;
        cmd.dim = dim;
        cmd.headSize = headSize;
        cmd.cosSinDdr = cosSinBase;
        cmd.rq = rq;
        cmd.numVecs = static_cast<int>(numTokens);
        cmd.stride0 = static_cast<uint32_t>(inStride);
        cmd.stride1 = static_cast<uint32_t>(outStride);
        cmd.cosSinStride = static_cast<uint32_t>(cosSinStrideBytes);
        if (!NPUDriver::vecRopeAsync(cmd).ok())
        {
            (void)NPUDriver::wait();
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            uint8_t* dst = reinterpret_cast<uint8_t*>(outBase) + t * outRowStrideBytes;
            CacheOps::cleanRange(dst, outStride);
            if (!NPUDriver::dmaStoreAsync(dst, outAct + static_cast<uint32_t>(t * outStride),
                                          static_cast<uint16_t>(outStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        if (!NPUDriver::wait().ok())
        {
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            CacheOps::invalidateRange(reinterpret_cast<uint8_t*>(outBase) + t * outRowStrideBytes, outStride);
        }
        return true;
    }

    bool tryBatchedSwiglu8(const int8_t* h1Base, size_t h1StrideBytes, const int8_t* h3Base, size_t h3StrideBytes,
                           size_t numTokens, int hidden, Span<const int16_t> lut, Requant rq, int8_t* outBase,
                           size_t outStrideBytes)
    {
        if (numTokens < 2u || numTokens > 8u || hidden < 1 || hidden > 4096 || lut.size() < 256u ||
            !isAligned16(lut.data()) || !isAligned16(h1Base) || !isAligned16(h3Base) || !isAligned16(outBase))
        {
            return false;
        }
        const size_t vStride = alignUp(static_cast<size_t>(hidden), DMA_ALIGNMENT);
        if ((h1StrideBytes % DMA_ALIGNMENT) != 0u || (h3StrideBytes % DMA_ALIGNMENT) != 0u ||
            (outStrideBytes % DMA_ALIGNMENT) != 0u || h1StrideBytes < vStride || h3StrideBytes < vStride ||
            outStrideBytes < vStride)
        {
            return false;
        }
        if (numTokens * vStride * 3u > static_cast<size_t>(NPUDriver::actBytes()))
        {
            return false;
        }
        const uint32_t h1Act = 0u;
        const uint32_t h3Act = static_cast<uint32_t>(numTokens * vStride);
        const uint32_t outAct = static_cast<uint32_t>(numTokens * vStride * 2u);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const uint8_t* s1 = reinterpret_cast<const uint8_t*>(h1Base) + t * h1StrideBytes;
            const uint8_t* s3 = reinterpret_cast<const uint8_t*>(h3Base) + t * h3StrideBytes;
            CacheOps::cleanRange(s1, vStride);
            CacheOps::cleanRange(s3, vStride);
            if (!NPUDriver::dmaLoadAsync(h1Act + static_cast<uint32_t>(t * vStride), s1,
                                         static_cast<uint16_t>(vStride))
                     .ok() ||
                !NPUDriver::dmaLoadAsync(h3Act + static_cast<uint32_t>(t * vStride), s3,
                                         static_cast<uint16_t>(vStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        NPUDriver::VecSwiglu8Cmd cmd = {};
        cmd.h1Act = h1Act;
        cmd.h3Act = h3Act;
        cmd.outAct = outAct;
        cmd.size = hidden;
        cmd.lut256Ddr = lut.data();
        cmd.rq = rq;
        cmd.numVecs = static_cast<int>(numTokens);
        cmd.stride0 = static_cast<uint32_t>(vStride);
        cmd.stride1 = static_cast<uint32_t>(vStride);
        cmd.stride2 = static_cast<uint32_t>(vStride);
        if (!NPUDriver::vecSwiglu8Async(cmd).ok())
        {
            (void)NPUDriver::wait();
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            uint8_t* dst = reinterpret_cast<uint8_t*>(outBase) + t * outStrideBytes;
            CacheOps::cleanRange(dst, vStride);
            if (!NPUDriver::dmaStoreAsync(dst, outAct + static_cast<uint32_t>(t * vStride),
                                          static_cast<uint16_t>(vStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        if (!NPUDriver::wait().ok())
        {
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            CacheOps::invalidateRange(reinterpret_cast<uint8_t*>(outBase) + t * outStrideBytes, vStride);
        }
        return true;
    }

    bool tryBatchedSwiglu16Dyn(const int16_t* h1Base, size_t h1StrideBytes, const int16_t* h3Base, size_t h3StrideBytes,
                               size_t numTokens, int hidden, Span<const int16_t> lut257, Requant rq, int8_t* outBase,
                               size_t outStrideBytes, int* shiftsOut)
    {
        if (numTokens < 2u || numTokens > 8u || hidden < 1 || hidden > 4096 || lut257.size() < 257u ||
            !isAligned16(lut257.data()) || !isAligned16(h1Base) || !isAligned16(h3Base) || !isAligned16(outBase))
        {
            return false;
        }
        const size_t inStride = alignUp(static_cast<size_t>(hidden) * sizeof(int16_t), DMA_ALIGNMENT);
        const size_t outStride = alignUp(static_cast<size_t>(hidden), DMA_ALIGNMENT);
        const size_t tmpStride = alignUp(static_cast<size_t>(hidden) * sizeof(int32_t), DMA_ALIGNMENT);
        if ((h1StrideBytes % DMA_ALIGNMENT) != 0u || (h3StrideBytes % DMA_ALIGNMENT) != 0u ||
            (outStrideBytes % DMA_ALIGNMENT) != 0u || h1StrideBytes < inStride || h3StrideBytes < inStride ||
            outStrideBytes < outStride)
        {
            return false;
        }
        if (numTokens * (inStride * 2u + outStride) + tmpStride > static_cast<size_t>(NPUDriver::actBytes()))
        {
            return false;
        }
        const uint32_t h1Act = 0u;
        const uint32_t h3Act = static_cast<uint32_t>(numTokens * inStride);
        const uint32_t outAct = static_cast<uint32_t>(numTokens * inStride * 2u);
        const uint32_t tmpAct = outAct + static_cast<uint32_t>(numTokens * outStride);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const uint8_t* s1 = reinterpret_cast<const uint8_t*>(h1Base) + t * h1StrideBytes;
            const uint8_t* s3 = reinterpret_cast<const uint8_t*>(h3Base) + t * h3StrideBytes;
            CacheOps::cleanRange(s1, inStride);
            CacheOps::cleanRange(s3, inStride);
            if (!NPUDriver::dmaLoadAsync(h1Act + static_cast<uint32_t>(t * inStride), s1,
                                         static_cast<uint16_t>(inStride))
                     .ok() ||
                !NPUDriver::dmaLoadAsync(h3Act + static_cast<uint32_t>(t * inStride), s3,
                                         static_cast<uint16_t>(inStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        NPUDriver::VecSwiglu16DynCmd cmd = {};
        cmd.h1Act = h1Act;
        cmd.h3Act = h3Act;
        cmd.outAct = outAct;
        cmd.tmpAct = tmpAct;
        cmd.size = hidden;
        cmd.lut257Ddr = lut257.data();
        cmd.rq = rq;
        cmd.numVecs = static_cast<int>(numTokens);
        cmd.stride0 = static_cast<uint32_t>(inStride);
        cmd.stride1 = static_cast<uint32_t>(inStride);
        cmd.stride2 = static_cast<uint32_t>(outStride);
        if (!NPUDriver::vecSwiglu16Dyn(cmd).ok())
        {
            return false;
        }
        const uint32_t mags = NPUDriver::readVecShifts();
        const uint8_t dirs = NPUDriver::readVecShiftDirs();
        for (size_t t = 0; t < numTokens; ++t)
        {
            const int mag = static_cast<int>((mags >> (4u * static_cast<uint32_t>(t))) & 0xFu);
            const bool isRight = ((dirs >> static_cast<uint32_t>(t)) & 1u) != 0u;
            shiftsOut[t] = isRight ? mag : -mag;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            uint8_t* dst = reinterpret_cast<uint8_t*>(outBase) + t * outStrideBytes;
            CacheOps::cleanRange(dst, outStride);
            if (!NPUDriver::dmaStoreAsync(dst, outAct + static_cast<uint32_t>(t * outStride),
                                          static_cast<uint16_t>(outStride))
                     .ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        if (!NPUDriver::wait().ok())
        {
            return false;
        }
        for (size_t t = 0; t < numTokens; ++t)
        {
            CacheOps::invalidateRange(reinterpret_cast<uint8_t*>(outBase) + t * outStrideBytes, outStride);
        }
        return true;
    }

} // namespace

void Transformer::load(const ModelConfig& cfg, const ModelWeights& w, Backend* backendPtr, Attention* attentionPtr,
                       KVCache* kvCachePtr)
{
    this->config = cfg;
    this->weightsPtr = &w;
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
        !this->k16Tile.resize(tile * kvDim) || !this->qTile.resize(tile * dim) || !this->attnTile.resize(tile * dim) ||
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
    return {
        this->config.numHeads,
        this->config.numKvHeads,
        this->config.headSize(),
        layer.scoreRq,
        layer.attendRq,
        this->weightsPtr->softmax,
    };
}

void Transformer::runTileLayers(Span<const int> tileTokens, int startPos)
{
    const ModelWeights& weights = *this->weightsPtr;
    const size_t numTokens = tileTokens.size();
    const size_t dim = static_cast<size_t>(this->config.dim);
    const size_t kvDim = static_cast<size_t>(this->config.kvDim());
    const size_t hidden = static_cast<size_t>(this->config.hiddenDim);
    const size_t paddedHidden = static_cast<size_t>(this->config.paddedHiddenDim());
    const int headSize = this->config.headSize();
    const bool hdr = this->config.highDynamicRange;
    const bool useNpu = this->backend->usesNpu();

    MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int32_t> x32Mat =
        hdr ? this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens) : MatrixView<int32_t>();
    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int16_t> q16Mat = this->q16Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
    MatrixView<int16_t> k16Mat = this->k16Tile.asMatrix(PREFILL_TILE_TOKENS, kvDim).subRows(0, numTokens);
    MatrixView<int8_t> qMat = this->qTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, numTokens);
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
                this->backend->embed32(weights.tokenTable[tok], weights.tokenRq[tok], x32Mat[t]);
            }
            else
            {
                this->backend->embed(weights.tokenTable[tok], weights.tokenRq[tok], xMat[t]);
            }
        }
    }

    for (int l = 0; l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = weights.layers[static_cast<size_t>(l)];

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            const bool batched =
                useNpu &&
                tryBatchedRmsNorm(hdr, hdr ? static_cast<const void*>(x32Mat.data()) : static_cast<const void*>(xMat.data()),
                                  (hdr ? sizeof(int32_t) : sizeof(int16_t)) * dim, numTokens, static_cast<int>(dim),
                                  layer.rmsAtt, this->config.normEps, xbMat.data(), dim);
            if (!batched)
            {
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
        }

        // Write K (after RoPE) and V directly into KVCache (AXI DMA zero-copy in NPU mode).
        MatrixView<int8_t> kDst = this->kvCache->keysSlice(l, startPos, numTokens);
        MatrixView<int8_t> vDst = this->kvCache->valuesSlice(l, startPos, numTokens);

        {
            ScopedProfile profile(ProfileOp::QkvProj);
            this->backend->gemmOut16(layer.wq, xbMat, q16Mat);
            this->backend->gemmOut16(layer.wk, xbMat, k16Mat);
            this->backend->gemmOut8(layer.wv, xbMat, vDst);
            if (useNpu && (!canNpuLinear(layer.wv, true) || !isAligned16(vDst.data()) || (kvDim % DMA_ALIGNMENT) != 0u))
            {
                CacheOps::cleanRange(vDst.data(), numTokens * kvDim);
            }
        }

        {
            ScopedProfile profile(ProfileOp::Rope);
            const size_t csStrideBytes = weights.rope.stride() * sizeof(int16_t);
            const int16_t* csBase = weights.rope[static_cast<size_t>(startPos)].data();
            const bool qBatched =
                useNpu && tryBatchedRope(q16Mat.data(), dim * sizeof(int16_t), numTokens, static_cast<int>(dim),
                                         headSize, csBase, csStrideBytes, layer.ropeQ, qMat.data(), dim);
            const bool kBatched =
                useNpu && tryBatchedRope(k16Mat.data(), kvDim * sizeof(int16_t), numTokens, static_cast<int>(kvDim),
                                         headSize, csBase, csStrideBytes, layer.ropeK, kDst.data(), kvDim);
            if (!qBatched || !kBatched)
            {
                for (size_t t = 0; t < numTokens; ++t)
                {
                    const Span<const int16_t> cosSin =
                        weights.rope[static_cast<size_t>(startPos + static_cast<int>(t))];
                    if (!qBatched) this->backend->ropeRotate(q16Mat[t], cosSin, headSize, layer.ropeQ, qMat[t]);
                    if (!kBatched) this->backend->ropeRotate(k16Mat[t], cosSin, headSize, layer.ropeK, kDst[t]);
                }
                if (useNpu && !kBatched)
                {
                    CacheOps::cleanRange(kDst.data(), numTokens * kvDim);
                }
            }
        }

        this->kvCache->advanceTo(startPos + static_cast<int>(numTokens));

        const AttentionParams attnParams = this->makeAttentionParams(layer);
        this->attention->prefill(qMat, *this->kvCache, l, startPos, attnParams, attnMat);

        {
            ScopedProfile profile(ProfileOp::OutProj);
            if (hdr)
            {
                this->backend->gemmResidual32(layer.wo, attnMat, x32Mat);
            }
            else
            {
                this->backend->gemmResidual(layer.wo, attnMat, xMat);
            }
        }

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            const bool batched =
                useNpu &&
                tryBatchedRmsNorm(hdr, hdr ? static_cast<const void*>(x32Mat.data()) : static_cast<const void*>(xMat.data()),
                                  (hdr ? sizeof(int32_t) : sizeof(int16_t)) * dim, numTokens, static_cast<int>(dim),
                                  layer.rmsFfn, this->config.normEps, xbMat.data(), dim);
            if (!batched)
            {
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
                const bool batched =
                    useNpu && tryBatchedSwiglu16Dyn(h1_16Mat.data(), paddedHidden * sizeof(int16_t), h3_16Mat.data(),
                                                     paddedHidden * sizeof(int16_t), numTokens,
                                                     static_cast<int>(hidden), layer.silu, layer.swigluRq,
                                                     hpMat.data(), paddedHidden, hpShiftK);
                if (!batched)
                {
                    Span<int32_t> tmpSpan = this->hpTmp32.asSpan().subspan(0, hidden);
                    for (size_t t = 0; t < numTokens; ++t)
                    {
                        hpShiftK[t] = this->backend->swiglu16Dyn(
                            h1_16Mat[t].subspan(0, hidden), h3_16Mat[t].subspan(0, hidden), layer.silu, layer.swigluRq,
                            tmpSpan, hpMat[t].subspan(0, hidden));
                    }
                }
            }
            else
            {
                const bool batched =
                    useNpu && tryBatchedSwiglu8(h1Mat.data(), paddedHidden, h3Mat.data(), paddedHidden, numTokens,
                                                static_cast<int>(hidden), layer.silu, layer.swigluRq, hpMat.data(),
                                                paddedHidden);
                if (!batched)
                {
                    for (size_t t = 0; t < numTokens; ++t)
                    {
                        this->backend->swiglu(h1Mat[t].subspan(0, hidden), h3Mat[t].subspan(0, hidden), layer.silu,
                                              layer.swigluRq, hpMat[t].subspan(0, hidden));
                    }
                }
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnDown);
            if (hdr)
            {
                this->backend->gemmResidual32Shifted(layer.w2, hpMat, x32Mat, hpShiftK);
            }
            else
            {
                this->backend->gemmResidual(layer.w2, hpMat, xMat);
            }
        }
    }
}

void Transformer::prefill(Span<const int> promptTokens, int& pos, Span<int32_t> lastLogitsOut)
{
    if (!this->loaded || promptTokens.empty()) return;

    const ModelWeights& weights = *this->weightsPtr;
    Profiler::instance().setPhase(ProfilePhase::Prefill);
    Profiler::instance().recordTokens(ProfilePhase::Prefill, static_cast<uint32_t>(promptTokens.size()));

    const size_t dim = static_cast<size_t>(this->config.dim);
    size_t offset = 0;
    size_t lastTileSize = 0;
    bool lastResident = false;
    ResidentBatchLayout lastLay = {};

    while (offset < promptTokens.size())
    {
        const size_t remaining = promptTokens.size() - offset;
        const size_t tileCount =
            remaining < static_cast<size_t>(PREFILL_TILE_TOKENS) ? remaining : static_cast<size_t>(PREFILL_TILE_TOKENS);
        const Span<const int> tileSpan = promptTokens.subspan(offset, tileCount);
        const int basePos = pos + static_cast<int>(offset);
        if (this->canUseResidentBatch(static_cast<int>(tileCount)))
        {
            if (!this->runResidentBatchLayers(tileSpan, basePos, lastLay))
            {
                printf("Llama2: resident prefill failed at pos %d\n", basePos);
                exit(1);
            }
            lastResident = true;
        }
        else
        {
            this->runTileLayers(tileSpan, basePos);
            lastResident = false;
        }
        offset += tileCount;
        lastTileSize = tileCount;
    }

    const size_t lastRow = lastTileSize - 1u;
    if (lastResident)
    {
        const uint32_t lastXAct = lastLay.x + static_cast<uint32_t>(lastRow * lastLay.xStride);
        const uint32_t lastXbAct = lastLay.xb + static_cast<uint32_t>(lastRow * lastLay.xbStride);
        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            NPUDriver::VecRmsNormCmd normCmd = {};
            normCmd.xAct = lastXAct;
            normCmd.outAct = lastXbAct;
            normCmd.size = static_cast<int>(dim);
            normCmd.isInt32 = this->config.highDynamicRange;
            normCmd.normRqDdr = weights.rmsFinal.rq.data();
            normCmd.eps = this->config.normEps;
            if (!NPUDriver::vecRmsNormAsync(normCmd).ok() || !NPUDriver::wait().ok())
            {
                printf("Llama2: resident prefill final norm failed\n");
                exit(1);
            }
        }
        {
            ScopedProfile profile(ProfileOp::Classifier);
            if (weights.wcls.rows <= RES_MAX_ROWS)
            {
                const size_t outBytes = static_cast<size_t>(weights.wcls.rows) * sizeof(int32_t);
                const bool useScratch = !isAligned16(lastLogitsOut.data());
                int32_t* dstPtr = useScratch ? this->logits.data() : lastLogitsOut.data();
                CacheOps::cleanRange(dstPtr, outBytes);
                NPUDriver::LinearCmd clsCmd = {&weights.wcls, lastXbAct, static_cast<uint16_t>(dim), 1,
                                               Epilogue::Out32, 0u, 0u, dstPtr, 0u, 0u};
                if (NPUDriver::linear(clsCmd).ok())
                {
                    CacheOps::invalidateRange(dstPtr, outBytes);
                    if (useScratch)
                    {
                        memcpy(lastLogitsOut.data(), dstPtr, outBytes);
                    }
                    pos += static_cast<int>(promptTokens.size());
                    return;
                }
            }
            CacheOps::cleanRange(this->xb.data(), dim);
            if (!NPUDriver::dmaStore(this->xb.data(), lastXbAct, static_cast<uint16_t>(dim)).ok())
            {
                printf("Llama2: resident prefill xb store failed\n");
                exit(1);
            }
            CacheOps::invalidateRange(this->xb.data(), dim);
            this->backend->gemvOut32(weights.wcls, this->xb.asSpan(), lastLogitsOut);
        }
        pos += static_cast<int>(promptTokens.size());
        return;
    }

    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim);

    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        if (this->config.highDynamicRange)
        {
            MatrixView<int32_t> x32Mat = this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm32(x32Mat[lastRow], weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
        else
        {
            MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm(xMat[lastRow], weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
    }

    {
        ScopedProfile profile(ProfileOp::Classifier);
        this->backend->gemvOut32(weights.wcls, xbMat[lastRow], lastLogitsOut);
    }

    pos += static_cast<int>(promptTokens.size());
}

int Transformer::prefillNextToken(Span<const int> promptTokens, int& pos)
{
    if (!this->loaded || promptTokens.empty()) return 0;

    const ModelWeights& weights = *this->weightsPtr;
    Profiler::instance().setPhase(ProfilePhase::Prefill);
    Profiler::instance().recordTokens(ProfilePhase::Prefill, static_cast<uint32_t>(promptTokens.size()));

    const size_t dim = static_cast<size_t>(this->config.dim);
    size_t offset = 0;
    size_t lastTileSize = 0;
    bool lastResident = false;
    ResidentBatchLayout lastLay = {};

    while (offset < promptTokens.size())
    {
        const size_t remaining = promptTokens.size() - offset;
        const size_t tileCount =
            remaining < static_cast<size_t>(PREFILL_TILE_TOKENS) ? remaining : static_cast<size_t>(PREFILL_TILE_TOKENS);
        const Span<const int> tileSpan = promptTokens.subspan(offset, tileCount);
        const int basePos = pos + static_cast<int>(offset);
        if (this->canUseResidentBatch(static_cast<int>(tileCount)))
        {
            if (!this->runResidentBatchLayers(tileSpan, basePos, lastLay))
            {
                printf("Llama2: resident prefill failed at pos %d\n", basePos);
                exit(1);
            }
            lastResident = true;
        }
        else
        {
            this->runTileLayers(tileSpan, basePos);
            lastResident = false;
        }
        offset += tileCount;
        lastTileSize = tileCount;
    }

    const size_t lastRow = lastTileSize - 1u;
    if (lastResident)
    {
        const uint32_t lastXAct = lastLay.x + static_cast<uint32_t>(lastRow * lastLay.xStride);
        const uint32_t lastXbAct = lastLay.xb + static_cast<uint32_t>(lastRow * lastLay.xbStride);
        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            NPUDriver::VecRmsNormCmd normCmd = {};
            normCmd.xAct = lastXAct;
            normCmd.outAct = lastXbAct;
            normCmd.size = static_cast<int>(dim);
            normCmd.isInt32 = this->config.highDynamicRange;
            normCmd.normRqDdr = weights.rmsFinal.rq.data();
            normCmd.eps = this->config.normEps;
            if (!NPUDriver::vecRmsNormAsync(normCmd).ok())
            {
                printf("Llama2: resident prefill final norm failed\n");
                exit(1);
            }
            if (Profiler::instance().isEnabled())
            {
                (void)NPUDriver::wait();
            }
        }
        int nextToken = 0;
        {
            ScopedProfile profile(ProfileOp::Classifier);
            if (weights.wcls.rows <= RES_MAX_ROWS)
            {
                NPUDriver::LinearCmd clsCmd = {&weights.wcls, lastXbAct, static_cast<uint16_t>(dim), 1,
                                               Epilogue::Argmax, lastLay.scratchStart, 0u, nullptr, 0u, 0u};
                const NPUResult res = NPUDriver::linear(clsCmd);
                if (res.ok())
                {
                    pos += static_cast<int>(promptTokens.size());
                    return static_cast<int>(res.value);
                }
            }
            CacheOps::cleanRange(this->xb.data(), dim);
            if (!NPUDriver::dmaStore(this->xb.data(), lastXbAct, static_cast<uint16_t>(dim)).ok())
            {
                printf("Llama2: resident prefill xb store failed\n");
                exit(1);
            }
            CacheOps::invalidateRange(this->xb.data(), dim);
            nextToken = this->backend->gemvArgmax(weights.wcls, this->xb.asSpan());
        }
        pos += static_cast<int>(promptTokens.size());
        return nextToken;
    }

    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim);

    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        if (this->config.highDynamicRange)
        {
            MatrixView<int32_t> x32Mat = this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm32(x32Mat[lastRow], weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
        else
        {
            MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim);
            this->backend->rmsNorm(xMat[lastRow], weights.rmsFinal, this->config.normEps, xbMat[lastRow]);
        }
    }

    int nextToken = 0;
    {
        ScopedProfile profile(ProfileOp::Classifier);
        nextToken = this->backend->gemvArgmax(weights.wcls, xbMat[lastRow]);
    }

    pos += static_cast<int>(promptTokens.size());
    return nextToken;
}

void Transformer::forwardBatch(Span<const int> tokens, int& pos, MatrixView<int32_t> logitsOut)
{
    if (!this->loaded || tokens.empty()) return;

    const ModelWeights& weights = *this->weightsPtr;
    Profiler::instance().setPhase(ProfilePhase::Prefill);
    Profiler::instance().recordTokens(ProfilePhase::Prefill, static_cast<uint32_t>(tokens.size()));

    const size_t dim = static_cast<size_t>(this->config.dim);
    size_t offset = 0;

    while (offset < tokens.size())
    {
        const size_t remaining = tokens.size() - offset;
        const size_t tileCount =
            remaining < static_cast<size_t>(PREFILL_TILE_TOKENS) ? remaining : static_cast<size_t>(PREFILL_TILE_TOKENS);
        const Span<const int> tileSpan = tokens.subspan(offset, tileCount);
        const int basePos = pos + static_cast<int>(offset);

        if (this->canUseResidentBatch(static_cast<int>(tileCount)))
        {
            ResidentBatchLayout lay = {};
            if (!this->runResidentBatchLayers(tileSpan, basePos, lay))
            {
                printf("Llama2: resident forwardBatch failed at pos %d\n", basePos);
                exit(1);
            }

            {
                ScopedProfile profile(ProfileOp::RmsNorm);
                NPUDriver::VecRmsNormCmd normCmd = {};
                normCmd.xAct = lay.x;
                normCmd.outAct = lay.xb;
                normCmd.size = static_cast<int>(dim);
                normCmd.isInt32 = this->config.highDynamicRange;
                normCmd.normRqDdr = weights.rmsFinal.rq.data();
                normCmd.eps = this->config.normEps;
                normCmd.numVecs = static_cast<int>(tileCount);
                normCmd.stride0 = lay.xStride;
                normCmd.stride1 = lay.xbStride;
                if (!NPUDriver::vecRmsNormAsync(normCmd).ok() || !NPUDriver::wait().ok())
                {
                    printf("Llama2: resident forwardBatch final norm failed\n");
                    exit(1);
                }
            }

            {
                ScopedProfile profile(ProfileOp::Classifier);
                bool clsDone = false;
                if (weights.wcls.rows <= RES_MAX_ROWS)
                {
                    const size_t totalElems = tileCount * static_cast<size_t>(weights.wcls.rows);
                    if (this->clsOutScratch.size() >= totalElems || this->clsOutScratch.resize(totalElems))
                    {
                        const size_t totalBytes = totalElems * sizeof(int32_t);
                        CacheOps::cleanRange(this->clsOutScratch.data(), totalBytes);
                        NPUDriver::LinearCmd clsCmd = {&weights.wcls, lay.xb, lay.xbStride, static_cast<int>(tileCount),
                                                       Epilogue::Out32, 0u, 0u, this->clsOutScratch.data(), 0u, 0u};
                        if (NPUDriver::linear(clsCmd).ok())
                        {
                            CacheOps::invalidateRange(this->clsOutScratch.data(), totalBytes);
                            for (int r = 0; r < weights.wcls.rows; ++r)
                            {
                                for (size_t j = 0; j < tileCount; ++j)
                                {
                                    logitsOut[offset + j][static_cast<size_t>(r)] =
                                        this->clsOutScratch[static_cast<size_t>(r) * tileCount + j];
                                }
                            }
                            clsDone = true;
                        }
                    }
                }
                if (!clsDone)
                {
                    MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);
                    for (size_t j = 0; j < tileCount; ++j)
                    {
                        uint8_t* dst = reinterpret_cast<uint8_t*>(xbMat[j].data());
                        CacheOps::cleanRange(dst, dim);
                        if (!NPUDriver::dmaStore(dst, lay.xb + static_cast<uint32_t>(j * lay.xbStride),
                                                 static_cast<uint16_t>(dim))
                                 .ok())
                        {
                            printf("Llama2: resident forwardBatch xb store failed\n");
                            exit(1);
                        }
                        CacheOps::invalidateRange(dst, dim);
                    }
                    this->backend->gemmOut32(weights.wcls, xbMat, logitsOut.subRows(offset, tileCount));
                }
            }

            offset += tileCount;
            continue;
        }

        this->runTileLayers(tileSpan, basePos);

        MatrixView<int8_t> xbMat = this->xbTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            if (this->config.highDynamicRange)
            {
                MatrixView<int32_t> x32Mat = this->x32Tile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);
                for (size_t t = 0; t < tileCount; ++t)
                {
                    this->backend->rmsNorm32(x32Mat[t], weights.rmsFinal, this->config.normEps, xbMat[t]);
                }
            }
            else
            {
                MatrixView<int16_t> xMat = this->xTile.asMatrix(PREFILL_TILE_TOKENS, dim).subRows(0, tileCount);
                for (size_t t = 0; t < tileCount; ++t)
                {
                    this->backend->rmsNorm(xMat[t], weights.rmsFinal, this->config.normEps, xbMat[t]);
                }
            }
        }

        {
            ScopedProfile profile(ProfileOp::Classifier);
            this->backend->gemmOut32(weights.wcls, xbMat, logitsOut.subRows(offset, tileCount));
        }

        offset += tileCount;
    }

    pos += static_cast<int>(tokens.size());
}

void Transformer::runSingleTokenLayers(int token, int pos)
{
    const ModelWeights& weights = *this->weightsPtr;
    const size_t hidden = static_cast<size_t>(this->config.hiddenDim);
    const int headSize = this->config.headSize();
    const Span<const int16_t> cosSin = weights.rope[static_cast<size_t>(pos)];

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
            this->backend->embed32(weights.tokenTable[tok], weights.tokenRq[tok], x32Vec);
        }
        else
        {
            this->backend->embed(weights.tokenTable[tok], weights.tokenRq[tok], xVec);
        }
    }

    for (int l = 0; l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = weights.layers[static_cast<size_t>(l)];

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
            this->kvCache->append(l, pos, kVec, vVec);
        }

        const AttentionParams attnParams = this->makeAttentionParams(layer);
        this->attention->decode(qVec, *this->kvCache, l, pos, attnParams, attnVec);

        {
            ScopedProfile profile(ProfileOp::OutProj);
            if (hdr)
            {
                this->backend->gemvResidual32(layer.wo, attnVec, x32Vec);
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
                hpShiftK = this->backend->swiglu16Dyn(h1_16Vec.subspan(0, hidden), h3_16Vec.subspan(0, hidden),
                                                      layer.silu, layer.swigluRq,
                                                      this->hpTmp32.asSpan().subspan(0, hidden),
                                                      hpVec.subspan(0, hidden));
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
                if (hpShiftK == 0)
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
            this->backend->rmsNorm32(x32Vec, weights.rmsFinal, this->config.normEps, xbVec);
        }
        else
        {
            this->backend->rmsNorm(xVec, weights.rmsFinal, this->config.normEps, xbVec);
        }
    }
}

bool Transformer::canUseResidentDecode() const
{
    if (!this->loaded || this->backend == nullptr || this->attention == nullptr || this->kvCache == nullptr ||
        !this->backend->usesNpu())
    {
        return false;
    }

    const ModelWeights& weights = *this->weightsPtr;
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
    if (weights.softmax.exp.size() != 1024u || !isAligned16(weights.softmax.exp.data()))
    {
        return false;
    }
    if (weights.rmsFinal.rq.size() < static_cast<size_t>(dim) || !isAligned16(weights.rmsFinal.rq.data()))
    {
        return false;
    }
    if (weights.rope.rows() < static_cast<size_t>(this->config.seqLen) || !isAligned16(weights.rope[0].data()) ||
        ((weights.rope.stride() * sizeof(int16_t)) % DMA_ALIGNMENT) != 0u)
    {
        return false;
    }
    if (!canNpuLinear(weights.wcls, false))
    {
        return false;
    }

    const size_t minSilu = hdr ? 257u : 256u;
    for (int l = 0; l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = weights.layers[static_cast<size_t>(l)];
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

bool Transformer::runResidentDecodeLayers(int token, int pos, uint32_t& xbActOut, uint32_t& argmaxScratchOut)
{
    if (pos < 0 || pos >= this->config.seqLen)
    {
        return false;
    }

    const ModelWeights& weights = *this->weightsPtr;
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
    const Span<const int16_t> cosSin = weights.rope[static_cast<size_t>(pos)];
    const ResidentActLayout lay = computeResidentLayout(this->config);

    auto syncIfProf = [prof]()
    {
        if (prof)
        {
            (void)NPUDriver::wait();
        }
    };

    bool ok = true;

    // 1. Embedding -> ACT_X (single async VEC_EMBED command).
    {
        ScopedProfile profile(ProfileOp::Embedding);
        const size_t tok = static_cast<size_t>(token);
        const int8_t* rowPtr = weights.tokenTable[tok].data();
        if (dim <= 4096 && isAligned16(rowPtr))
        {
            const NPUDriver::VecEmbedCmd embCmd = {lay.x, dim, hdr, rowPtr, weights.tokenRq[tok]};
            ok = ok && NPUDriver::vecEmbedAsync(embCmd).ok();
        }
        else if (hdr)
        {
            this->backend->embed32(weights.tokenTable[tok], weights.tokenRq[tok], this->x32.asSpan());
            const size_t xBytes = static_cast<size_t>(dim) * sizeof(int32_t);
            CacheOps::cleanRange(this->x32.data(), xBytes);
            ok = ok && NPUDriver::dmaLoadAsync(lay.x, this->x32.data(), static_cast<uint16_t>(xBytes)).ok();
        }
        else
        {
            this->backend->embed(weights.tokenTable[tok], weights.tokenRq[tok], this->x.asSpan());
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

    // 2. Transformer layers resident inside act_sram.
    for (int l = 0; ok && l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = weights.layers[static_cast<size_t>(l)];

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            NPUDriver::VecRmsNormCmd normCmd = {};
            normCmd.xAct = lay.x;
            normCmd.outAct = lay.xb;
            normCmd.size = dim;
            normCmd.isInt32 = hdr;
            normCmd.normRqDdr = layer.rmsAtt.rq.data();
            normCmd.eps = this->config.normEps;
            ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
            syncIfProf();
        }

        // Queue Q/K/V projections + RoPE with zero CPU stalls.
        {
            ScopedProfile profile(ProfileOp::QkvProj);
            NPUDriver::LinearCmd wqCmd = {&layer.wq, lay.xb, dimU16, 1, Epilogue::Out16, lay.q16,
                                          static_cast<uint16_t>(dim * sizeof(int16_t)), nullptr, 0u, 0u};
            NPUDriver::LinearCmd wkCmd = {&layer.wk, lay.xb, dimU16, 1, Epilogue::Out16, lay.k16,
                                          static_cast<uint16_t>(kvDim * sizeof(int16_t)), nullptr, 0u, 0u};
            NPUDriver::LinearCmd wvCmd = {&layer.wv, lay.xb, dimU16, 1, Epilogue::Out8, lay.v, kvDimU16, nullptr, 0u,
                                          0u};
            ok = ok && NPUDriver::linearAsync(wqCmd).ok();
            if (prof)
            {
                syncIfProf();
            }
            else
            {
                NPUDriver::VecRopeCmd ropeQCmd = {};
                ropeQCmd.inAct = lay.q16;
                ropeQCmd.outAct = lay.q;
                ropeQCmd.dim = dim;
                ropeQCmd.headSize = headSize;
                ropeQCmd.cosSinDdr = cosSin.data();
                ropeQCmd.rq = layer.ropeQ;
                ok = ok && NPUDriver::vecRopeAsync(ropeQCmd).ok();
                ok = ok && NPUDriver::linearAsync(wkCmd).ok();
                NPUDriver::VecRopeCmd ropeKCmd = {};
                ropeKCmd.inAct = lay.k16;
                ropeKCmd.outAct = lay.k;
                ropeKCmd.dim = kvDim;
                ropeKCmd.headSize = headSize;
                ropeKCmd.cosSinDdr = cosSin.data();
                ropeKCmd.rq = layer.ropeK;
                ok = ok && NPUDriver::vecRopeAsync(ropeKCmd).ok();
                ok = ok && NPUDriver::linearAsync(wvCmd).ok();
            }
        }

        if (prof)
        {
            {
                ScopedProfile profile(ProfileOp::Rope);
                NPUDriver::VecRopeCmd ropeQCmd = {};
                ropeQCmd.inAct = lay.q16;
                ropeQCmd.outAct = lay.q;
                ropeQCmd.dim = dim;
                ropeQCmd.headSize = headSize;
                ropeQCmd.cosSinDdr = cosSin.data();
                ropeQCmd.rq = layer.ropeQ;
                ok = ok && NPUDriver::vecRopeAsync(ropeQCmd).ok();
                syncIfProf();
            }
            {
                ScopedProfile profile(ProfileOp::QkvProj);
                NPUDriver::LinearCmd wkCmd = {&layer.wk, lay.xb, dimU16, 1, Epilogue::Out16, lay.k16,
                                              static_cast<uint16_t>(kvDim * sizeof(int16_t)), nullptr, 0u, 0u};
                ok = ok && NPUDriver::linearAsync(wkCmd).ok();
                syncIfProf();
            }
            {
                ScopedProfile profile(ProfileOp::Rope);
                NPUDriver::VecRopeCmd ropeKCmd = {};
                ropeKCmd.inAct = lay.k16;
                ropeKCmd.outAct = lay.k;
                ropeKCmd.dim = kvDim;
                ropeKCmd.headSize = headSize;
                ropeKCmd.cosSinDdr = cosSin.data();
                ropeKCmd.rq = layer.ropeK;
                ok = ok && NPUDriver::vecRopeAsync(ropeKCmd).ok();
                syncIfProf();
            }
            {
                ScopedProfile profile(ProfileOp::QkvProj);
                NPUDriver::LinearCmd wvCmd = {&layer.wv, lay.xb, dimU16, 1, Epilogue::Out8, lay.v, kvDimU16, nullptr,
                                              0u, 0u};
                ok = ok && NPUDriver::linearAsync(wvCmd).ok();
                syncIfProf();
            }
        }

        // Direct-DMA KV store into 32B-aligned KV cache slots when available.
        {
            ScopedProfile profile(ProfileOp::KvStore);
            int8_t* kPtr = this->kvCache->keyRow(l, pos);
            int8_t* vPtr = this->kvCache->valRow(l, pos);
            const bool canDirect = ((reinterpret_cast<uintptr_t>(kPtr) % CACHE_LINE_BYTES) == 0u) &&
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
                    this->kvCache->append(l, pos, this->k.asSpan(), this->v.asSpan());
                }
            }
            syncIfProf();
        }

        // Fused FlashAttention directly from ACT_Q -> ACT_ATTN.
        {
            ScopedProfile profile(ProfileOp::AttnScores);
            const int numPositions = pos + 1;
            const int8_t* keysBase = this->kvCache->keyRow(l, 0);
            const int8_t* valsBase = this->kvCache->valRow(l, 0);
            if (!isAligned16(keysBase) || !isAligned16(valsBase))
            {
                ok = false;
            }
            else
            {
                for (int offset = 0; ok && offset < numPositions;)
                {
                    const int remaining = numPositions - offset;
                    const int len = remaining < RES_MAX_SCORE_BLOCK_LEN ? remaining : RES_MAX_SCORE_BLOCK_LEN;
                    NPUDriver::AttnFlashCmd cmd = {};
                    cmd.qAct = lay.q;
                    cmd.outAct = lay.attn;
                    cmd.keysDdr = keysBase + static_cast<size_t>(offset) * static_cast<size_t>(kvDim);
                    cmd.valuesDdr = valsBase + static_cast<size_t>(offset) * static_cast<size_t>(kvDim);
                    cmd.expLutDdr = weights.softmax.exp.data();
                    cmd.blockLen = len;
                    cmd.numHeads = numHeads;
                    cmd.kvMul = kvMul;
                    cmd.headSize = headSize;
                    cmd.firstBlock = (offset == 0);
                    cmd.lastBlock = (offset + len == numPositions);
                    cmd.scoreRq = layer.scoreRq;
                    cmd.attendRq = layer.attendRq;
                    ok = ok && NPUDriver::attnFlashAsync(cmd).ok();
                    offset += len;
                }
            }
            syncIfProf();
        }

        // Attention output projection + residual add.
        {
            ScopedProfile profile(ProfileOp::OutProj);
            if (hdr)
            {
                NPUDriver::LinearCmd woCmd = {&layer.wo, lay.attn, dimU16, 1, Epilogue::Residual32, lay.x,
                                              static_cast<uint16_t>(dim * sizeof(int32_t)), nullptr, 0u, 0u};
                ok = ok && NPUDriver::linearAsync(woCmd).ok();
            }
            else
            {
                NPUDriver::LinearCmd woCmd = {&layer.wo, lay.attn, dimU16, 1, Epilogue::Residual, lay.x,
                                              static_cast<uint16_t>(dim * sizeof(int16_t)), nullptr, 0u, 0u};
                ok = ok && NPUDriver::linearAsync(woCmd).ok();
            }
            syncIfProf();
        }

        // FFN RMSNorm.
        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            NPUDriver::VecRmsNormCmd normCmd = {};
            normCmd.xAct = lay.x;
            normCmd.outAct = lay.xb;
            normCmd.size = dim;
            normCmd.isInt32 = hdr;
            normCmd.normRqDdr = layer.rmsFfn.rq.data();
            normCmd.eps = this->config.normEps;
            ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
            syncIfProf();
        }

        // FFN gate & up projections.
        {
            ScopedProfile profile(ProfileOp::FfnGateUp);
            if (hdr)
            {
                NPUDriver::LinearCmd w1Cmd = {&layer.w1, lay.xb, dimU16, 1, Epilogue::Out16, lay.h1, hidden16Stride,
                                              nullptr, 0u, 0u};
                NPUDriver::LinearCmd w3Cmd = {&layer.w3, lay.xb, dimU16, 1, Epilogue::Out16, lay.h3, hidden16Stride,
                                              nullptr, 0u, 0u};
                ok = ok && NPUDriver::linearAsync(w1Cmd).ok();
                ok = ok && NPUDriver::linearAsync(w3Cmd).ok();
            }
            else
            {
                NPUDriver::LinearCmd w1Cmd = {&layer.w1, lay.xb, dimU16, 1, Epilogue::Out8, lay.h1, hiddenU16, nullptr,
                                              0u, 0u};
                NPUDriver::LinearCmd w3Cmd = {&layer.w3, lay.xb, dimU16, 1, Epilogue::Out8, lay.h3, hiddenU16, nullptr,
                                              0u, 0u};
                ok = ok && NPUDriver::linearAsync(w1Cmd).ok();
                ok = ok && NPUDriver::linearAsync(w3Cmd).ok();
            }
            syncIfProf();
        }

        // SwiGLU (sync in HDR mode to retrieve hpShiftK).
        int hpShiftK = 0;
        {
            ScopedProfile profile(ProfileOp::FfnSwiGlu);
            if (hdr)
            {
                NPUDriver::VecSwiglu16DynCmd swCmd = {};
                swCmd.h1Act = lay.h1;
                swCmd.h3Act = lay.h3;
                swCmd.outAct = lay.hp;
                swCmd.tmpAct = lay.tmp32;
                swCmd.size = hidden;
                swCmd.lut257Ddr = layer.silu.data();
                swCmd.rq = layer.swigluRq;
                const NPUResult res = NPUDriver::vecSwiglu16Dyn(swCmd);
                ok = ok && res.ok();
                hpShiftK = static_cast<int>(NPUDriver::decodeSigned30(res.value));
            }
            else
            {
                NPUDriver::VecSwiglu8Cmd swCmd = {};
                swCmd.h1Act = lay.h1;
                swCmd.h3Act = lay.h3;
                swCmd.outAct = lay.hp;
                swCmd.size = hidden;
                swCmd.lut256Ddr = layer.silu.data();
                swCmd.rq = layer.swigluRq;
                ok = ok && NPUDriver::vecSwiglu8Async(swCmd).ok();
                syncIfProf();
            }
        }

        // FFN down projection + fused dynamic-shift residual add.
        {
            ScopedProfile profile(ProfileOp::FfnDown);
            if (hdr)
            {
                uint32_t mags = 0u;
                uint8_t dirs = 0u;
                NPUDriver::packRes32Shifts(&hpShiftK, 1, mags, dirs);
                NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, padHiddenU16, 1, Epilogue::Residual32, lay.x,
                                              static_cast<uint16_t>(dim * sizeof(int32_t)), nullptr, mags, dirs};
                ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
            }
            else
            {
                NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, padHiddenU16, 1, Epilogue::Residual, lay.x,
                                              static_cast<uint16_t>(dim * sizeof(int16_t)), nullptr, 0u, 0u};
                ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
            }
            syncIfProf();
        }
    }

    // 3. Final RMSNorm -> ACT_XB.
    {
        ScopedProfile profile(ProfileOp::RmsNorm);
        NPUDriver::VecRmsNormCmd normCmd = {};
        normCmd.xAct = lay.x;
        normCmd.outAct = lay.xb;
        normCmd.size = dim;
        normCmd.isInt32 = hdr;
        normCmd.normRqDdr = weights.rmsFinal.rq.data();
        normCmd.eps = this->config.normEps;
        ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
        syncIfProf();
    }

    const NPUResult waitRes = NPUDriver::wait();
    xbActOut = lay.xb;
    argmaxScratchOut = lay.q16;
    return ok && waitRes.ok();
}

void Transformer::decode(int token, int& pos, Span<int32_t> logitsOut)
{
    if (!this->loaded) return;

    const ModelWeights& weights = *this->weightsPtr;
    Profiler::instance().setPhase(ProfilePhase::Decode);
    Profiler::instance().recordTokens(ProfilePhase::Decode, 1u);

    if (this->canUseResidentDecode())
    {
        uint32_t xbAct = 0u;
        uint32_t argmaxScratch = 0u;
        if (this->runResidentDecodeLayers(token, pos, xbAct, argmaxScratch))
        {
            ScopedProfile profile(ProfileOp::Classifier);
            const size_t dim = static_cast<size_t>(this->config.dim);
            if (weights.wcls.rows <= RES_MAX_ROWS)
            {
                const size_t outBytes = static_cast<size_t>(weights.wcls.rows) * sizeof(int32_t);
                const bool useScratch = !isAligned16(logitsOut.data());
                int32_t* dstPtr = useScratch ? this->logits.data() : logitsOut.data();
                CacheOps::cleanRange(dstPtr, outBytes);
                NPUDriver::LinearCmd clsCmd = {&weights.wcls, xbAct, static_cast<uint16_t>(dim), 1, Epilogue::Out32,
                                               0u, 0u, dstPtr, 0u, 0u};
                if (NPUDriver::linear(clsCmd).ok())
                {
                    CacheOps::invalidateRange(dstPtr, outBytes);
                    if (useScratch)
                    {
                        memcpy(logitsOut.data(), dstPtr, outBytes);
                    }
                    ++pos;
                    return;
                }
            }

            CacheOps::cleanRange(this->xb.data(), dim);
            if (NPUDriver::dmaStore(this->xb.data(), xbAct, static_cast<uint16_t>(dim)).ok())
            {
                CacheOps::invalidateRange(this->xb.data(), dim);
                this->backend->gemvOut32(weights.wcls, this->xb.asSpan(), logitsOut);
                ++pos;
                return;
            }
        }
        printf("Llama2: resident decode failed at pos %d\n", pos);
        exit(1);
    }

    this->runSingleTokenLayers(token, pos);

    {
        ScopedProfile profile(ProfileOp::Classifier);
        this->backend->gemvOut32(weights.wcls, this->xb.asSpan(), logitsOut);
    }

    ++pos;
}

int Transformer::decodeNextToken(int token, int& pos)
{
    if (!this->loaded) return 0;

    const ModelWeights& weights = *this->weightsPtr;
    Profiler::instance().setPhase(ProfilePhase::Decode);
    Profiler::instance().recordTokens(ProfilePhase::Decode, 1u);

    if (this->canUseResidentDecode())
    {
        uint32_t xbAct = 0u;
        uint32_t argmaxScratch = 0u;
        if (this->runResidentDecodeLayers(token, pos, xbAct, argmaxScratch))
        {
            ScopedProfile profile(ProfileOp::Classifier);
            const size_t dim = static_cast<size_t>(this->config.dim);
            if (weights.wcls.rows <= RES_MAX_ROWS)
            {
                NPUDriver::LinearCmd clsCmd = {&weights.wcls, xbAct, static_cast<uint16_t>(dim), 1, Epilogue::Argmax,
                                               argmaxScratch, 0u, nullptr, 0u, 0u};
                const NPUResult res = NPUDriver::linear(clsCmd);
                if (res.ok())
                {
                    ++pos;
                    return static_cast<int>(res.value);
                }
            }

            CacheOps::cleanRange(this->xb.data(), dim);
            if (NPUDriver::dmaStore(this->xb.data(), xbAct, static_cast<uint16_t>(dim)).ok())
            {
                CacheOps::invalidateRange(this->xb.data(), dim);
                const int nextToken = this->backend->gemvArgmax(weights.wcls, this->xb.asSpan());
                ++pos;
                return nextToken;
            }
        }
        printf("Llama2: resident decode failed at pos %d\n", pos);
        exit(1);
    }

    this->runSingleTokenLayers(token, pos);

    int nextToken = 0;
    {
        ScopedProfile profile(ProfileOp::Classifier);
        nextToken = this->backend->gemvArgmax(weights.wcls, this->xb.asSpan());
    }

    ++pos;
    return nextToken;
}

Transformer::ResidentBatchLayout Transformer::computeResidentBatchLayout(const ModelConfig& cfg, int numTokens)
{
    const size_t n = static_cast<size_t>(numTokens);
    const size_t dim = static_cast<size_t>(cfg.dim);
    const size_t kvDim = static_cast<size_t>(cfg.kvDim());
    const size_t hidden = static_cast<size_t>(cfg.hiddenDim);
    const size_t paddedHidden = static_cast<size_t>(cfg.paddedHiddenDim());
    const bool hdr = cfg.highDynamicRange;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes) -> uint32_t
    {
        const uint32_t off = static_cast<uint32_t>(cur);
        cur += alignUp(bytes, DMA_ALIGNMENT);
        return off;
    };

    ResidentBatchLayout lay = {};
    lay.xStride = static_cast<uint16_t>(alignUp(dim * (hdr ? sizeof(int32_t) : sizeof(int16_t)), DMA_ALIGNMENT));
    lay.xbStride = static_cast<uint16_t>(alignUp(dim, DMA_ALIGNMENT));
    lay.q16Stride = static_cast<uint16_t>(alignUp(dim * sizeof(int16_t), DMA_ALIGNMENT));
    lay.k16Stride = static_cast<uint16_t>(alignUp(kvDim * sizeof(int16_t), DMA_ALIGNMENT));
    lay.vStride = static_cast<uint16_t>(alignUp(kvDim, DMA_ALIGNMENT));
    lay.qStride = static_cast<uint16_t>(alignUp(dim, DMA_ALIGNMENT));
    lay.kStride = static_cast<uint16_t>(alignUp(kvDim, DMA_ALIGNMENT));
    lay.attnStride = static_cast<uint16_t>(alignUp(dim, DMA_ALIGNMENT));
    lay.h1Stride = static_cast<uint16_t>(alignUp(paddedHidden * (hdr ? sizeof(int16_t) : sizeof(int8_t)), DMA_ALIGNMENT));
    lay.h3Stride = lay.h1Stride;
    lay.hpStride = static_cast<uint16_t>(alignUp(paddedHidden, DMA_ALIGNMENT));
    lay.hpPermanent = (hidden < paddedHidden);

    lay.x = alloc(n * lay.xStride);
    lay.xb = alloc(n * lay.xbStride);
    if (lay.hpPermanent)
    {
        lay.hp = alloc(n * lay.hpStride);
    }

    lay.scratchStart = static_cast<uint32_t>(cur);

    // Attention branch aliases scratchStart with FFN branch.
    cur = lay.scratchStart;
    lay.q16 = alloc(n * lay.q16Stride);
    lay.k16 = alloc(n * lay.k16Stride);
    lay.v = alloc(n * lay.vStride);
    lay.q = alloc(n * lay.qStride);
    lay.k = alloc(n * lay.kStride);
    lay.attn = alloc(n * lay.attnStride);
    const size_t attnEnd = cur;

    cur = lay.scratchStart;
    lay.h1 = alloc(n * lay.h1Stride);
    lay.h3 = alloc(n * lay.h3Stride);
    if (!lay.hpPermanent)
    {
        lay.hp = alloc(n * lay.hpStride);
    }
    lay.tmp32 = hdr ? alloc(paddedHidden * sizeof(int32_t)) : 0u;
    const size_t ffnEnd = cur;

    lay.totalBytes = (attnEnd > ffnEnd) ? attnEnd : ffnEnd;
    return lay;
}

bool Transformer::canUseResidentBatch(int numTokens) const
{
    if (numTokens < 2 || numTokens > PREFILL_TILE_TOKENS || !this->canUseResidentDecode())
    {
        return false;
    }
    if (numTokens > NPUDriver::maxVectors())
    {
        return false;
    }
    return computeResidentBatchLayout(this->config, numTokens).totalBytes <= static_cast<size_t>(NPUDriver::actBytes());
}

bool Transformer::runResidentBatchLayers(Span<const int> tokens, int basePos, ResidentBatchLayout& layOut)
{
    const int numTokens = static_cast<int>(tokens.size());
    if (numTokens < 2 || numTokens > PREFILL_TILE_TOKENS || basePos < 0 || basePos + numTokens > this->config.seqLen)
    {
        return false;
    }

    const ModelWeights& weights = *this->weightsPtr;
    const int dim = this->config.dim;
    const int kvDim = this->config.kvDim();
    const int hidden = this->config.hiddenDim;
    const int paddedHidden = this->config.paddedHiddenDim();
    const int headSize = this->config.headSize();
    const int numHeads = this->config.numHeads;
    const int kvMul = this->config.kvGroupSize();
    const bool hdr = this->config.highDynamicRange;
    const bool prof = Profiler::instance().isEnabled();
    const ResidentBatchLayout lay = computeResidentBatchLayout(this->config, numTokens);
    const size_t csStride = weights.rope.stride();
    const size_t csStrideBytes = csStride * sizeof(int16_t);
    const int16_t* csBase = weights.rope[static_cast<size_t>(basePos)].data();

    auto syncIfProf = [prof]()
    {
        if (prof)
        {
            (void)NPUDriver::wait();
        }
    };

    bool ok = true;

    // 1. Embeddings -> lay.x[0..N-1].
    {
        ScopedProfile profile(ProfileOp::Embedding);
        for (int t = 0; ok && t < numTokens; ++t)
        {
            const size_t tok = static_cast<size_t>(tokens[static_cast<size_t>(t)]);
            const int8_t* rowPtr = weights.tokenTable[tok].data();
            const uint32_t dstAct = lay.x + static_cast<uint32_t>(static_cast<size_t>(t) * lay.xStride);
            if (dim <= 4096 && isAligned16(rowPtr))
            {
                const NPUDriver::VecEmbedCmd embCmd = {dstAct, dim, hdr, rowPtr, weights.tokenRq[tok]};
                ok = ok && NPUDriver::vecEmbedAsync(embCmd).ok();
            }
            else if (hdr)
            {
                this->backend->embed32(weights.tokenTable[tok], weights.tokenRq[tok], this->x32.asSpan());
                const size_t xBytes = static_cast<size_t>(dim) * sizeof(int32_t);
                CacheOps::cleanRange(this->x32.data(), xBytes);
                ok = ok && NPUDriver::dmaLoad(dstAct, this->x32.data(), static_cast<uint16_t>(xBytes)).ok();
            }
            else
            {
                this->backend->embed(weights.tokenTable[tok], weights.tokenRq[tok], this->x.asSpan());
                const size_t xBytes = static_cast<size_t>(dim) * sizeof(int16_t);
                CacheOps::cleanRange(this->x.data(), xBytes);
                ok = ok && NPUDriver::dmaLoad(dstAct, this->x.data(), static_cast<uint16_t>(xBytes)).ok();
            }
        }
        syncIfProf();
    }

    // Zero tail of permanent lay.hp once when hidden < paddedHidden.
    if (ok && lay.hpPermanent)
    {
        memset(this->hp.data() + hidden, 0, static_cast<size_t>(paddedHidden - hidden));
        CacheOps::cleanRange(this->hp.data(), static_cast<size_t>(paddedHidden));
        for (int t = 0; ok && t < numTokens; ++t)
        {
            const uint32_t dstAct = lay.hp + static_cast<uint32_t>(static_cast<size_t>(t) * lay.hpStride);
            ok = NPUDriver::dmaLoadAsync(dstAct, this->hp.data(), lay.hpStride).ok();
        }
    }

    const size_t totalKvBytes = static_cast<size_t>(numTokens) * static_cast<size_t>(kvDim);
    const int totalPos = basePos + numTokens;

    // 2. Transformer layers resident inside act_sram.
    for (int l = 0; ok && l < this->config.numLayers; ++l)
    {
        const LayerWeights& layer = weights.layers[static_cast<size_t>(l)];

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            NPUDriver::VecRmsNormCmd normCmd = {};
            normCmd.xAct = lay.x;
            normCmd.outAct = lay.xb;
            normCmd.size = dim;
            normCmd.isInt32 = hdr;
            normCmd.normRqDdr = layer.rmsAtt.rq.data();
            normCmd.eps = this->config.normEps;
            normCmd.numVecs = numTokens;
            normCmd.stride0 = lay.xStride;
            normCmd.stride1 = lay.xbStride;
            ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
            syncIfProf();
        }

        {
            ScopedProfile profile(ProfileOp::QkvProj);
            NPUDriver::LinearCmd wqCmd = {&layer.wq, lay.xb, lay.xbStride, numTokens, Epilogue::Out16, lay.q16,
                                          lay.q16Stride, nullptr, 0u, 0u};
            NPUDriver::LinearCmd wkCmd = {&layer.wk, lay.xb, lay.xbStride, numTokens, Epilogue::Out16, lay.k16,
                                          lay.k16Stride, nullptr, 0u, 0u};
            NPUDriver::LinearCmd wvCmd = {&layer.wv, lay.xb, lay.xbStride, numTokens, Epilogue::Out8, lay.v,
                                          lay.vStride, nullptr, 0u, 0u};
            ok = ok && NPUDriver::linearAsync(wqCmd).ok();
            ok = ok && NPUDriver::linearAsync(wkCmd).ok();
            ok = ok && NPUDriver::linearAsync(wvCmd).ok();
            syncIfProf();
        }

        {
            ScopedProfile profile(ProfileOp::Rope);
            NPUDriver::VecRopeCmd ropeQCmd = {};
            ropeQCmd.inAct = lay.q16;
            ropeQCmd.outAct = lay.q;
            ropeQCmd.dim = dim;
            ropeQCmd.headSize = headSize;
            ropeQCmd.cosSinDdr = csBase;
            ropeQCmd.rq = layer.ropeQ;
            ropeQCmd.numVecs = numTokens;
            ropeQCmd.stride0 = lay.q16Stride;
            ropeQCmd.stride1 = lay.qStride;
            ropeQCmd.cosSinStride = static_cast<uint32_t>(csStrideBytes);
            NPUDriver::VecRopeCmd ropeKCmd = {};
            ropeKCmd.inAct = lay.k16;
            ropeKCmd.outAct = lay.k;
            ropeKCmd.dim = kvDim;
            ropeKCmd.headSize = headSize;
            ropeKCmd.cosSinDdr = csBase;
            ropeKCmd.rq = layer.ropeK;
            ropeKCmd.numVecs = numTokens;
            ropeKCmd.stride0 = lay.k16Stride;
            ropeKCmd.stride1 = lay.kStride;
            ropeKCmd.cosSinStride = static_cast<uint32_t>(csStrideBytes);
            ok = ok && NPUDriver::vecRopeAsync(ropeQCmd).ok();
            ok = ok && NPUDriver::vecRopeAsync(ropeKCmd).ok();
            syncIfProf();
        }

        // Direct AXI DMA KV write into KVCache[l, basePos..basePos+N-1].
        {
            ScopedProfile profile(ProfileOp::KvStore);
            int8_t* kPtr = this->kvCache->keyRow(l, basePos);
            int8_t* vPtr = this->kvCache->valRow(l, basePos);
            const bool canDirect = ((reinterpret_cast<uintptr_t>(kPtr) % CACHE_LINE_BYTES) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(vPtr) % CACHE_LINE_BYTES) == 0u) &&
                                   ((static_cast<size_t>(kvDim) % CACHE_LINE_BYTES) == 0u) &&
                                   (lay.kStride == static_cast<uint16_t>(kvDim)) &&
                                   (lay.vStride == static_cast<uint16_t>(kvDim)) && (totalKvBytes <= 65535u);
            if (canDirect)
            {
                CacheOps::invalidateRange(kPtr, totalKvBytes);
                CacheOps::invalidateRange(vPtr, totalKvBytes);
                ok = ok && NPUDriver::dmaStoreAsync(kPtr, lay.k, static_cast<uint16_t>(totalKvBytes)).ok();
                ok = ok && NPUDriver::dmaStoreAsync(vPtr, lay.v, static_cast<uint16_t>(totalKvBytes)).ok();
            }
            else
            {
                for (int t = 0; ok && t < numTokens; ++t)
                {
                    CacheOps::cleanRange(this->k.data(), static_cast<size_t>(kvDim));
                    CacheOps::cleanRange(this->v.data(), static_cast<size_t>(kvDim));
                    ok = ok && NPUDriver::dmaStore(this->k.data(),
                                                   lay.k + static_cast<uint32_t>(static_cast<size_t>(t) * lay.kStride),
                                                   static_cast<uint16_t>(kvDim))
                                   .ok();
                    ok = ok && NPUDriver::dmaStore(this->v.data(),
                                                   lay.v + static_cast<uint32_t>(static_cast<size_t>(t) * lay.vStride),
                                                   static_cast<uint16_t>(kvDim))
                                   .ok();
                    if (ok)
                    {
                        CacheOps::invalidateRange(this->k.data(), static_cast<size_t>(kvDim));
                        CacheOps::invalidateRange(this->v.data(), static_cast<size_t>(kvDim));
                        this->kvCache->append(l, basePos + t, this->k.asSpan(), this->v.asSpan());
                    }
                }
            }
            this->kvCache->advanceTo(totalPos);
            syncIfProf();
        }

        // FlashAttention MQ directly on lay.q -> lay.attn.
        {
            ScopedProfile profile(ProfileOp::AttnScores);
            const int8_t* keysBase = this->kvCache->keyRow(l, 0);
            const int8_t* valsBase = this->kvCache->valRow(l, 0);
            if (!isAligned16(keysBase) || !isAligned16(valsBase))
            {
                ok = false;
            }
            else
            {
                for (int offset = 0; ok && offset < totalPos;)
                {
                    const int remaining = totalPos - offset;
                    int len = remaining < RES_MAX_SCORE_BLOCK_LEN ? remaining : RES_MAX_SCORE_BLOCK_LEN;
                    if (remaining > RES_MAX_SCORE_BLOCK_LEN && (remaining - len) < numTokens)
                    {
                        len = remaining - numTokens;
                    }
                    const bool lastBlock = (offset + len == totalPos);
                    NPUDriver::AttnFlashMqCmd cmd = {};
                    cmd.qAct = lay.q;
                    cmd.outAct = lay.attn;
                    cmd.keysDdr = keysBase + static_cast<size_t>(offset) * static_cast<size_t>(kvDim);
                    cmd.valuesDdr = valsBase + static_cast<size_t>(offset) * static_cast<size_t>(kvDim);
                    cmd.expLutDdr = weights.softmax.exp.data();
                    cmd.blockLen = len;
                    cmd.numHeads = numHeads;
                    cmd.kvMul = kvMul;
                    cmd.headSize = headSize;
                    cmd.numQueries = numTokens;
                    cmd.causalTail = lastBlock;
                    cmd.firstBlock = (offset == 0);
                    cmd.lastBlock = lastBlock;
                    cmd.scoreRq = layer.scoreRq;
                    cmd.attendRq = layer.attendRq;
                    ok = ok && NPUDriver::attnFlashMqAsync(cmd).ok();
                    offset += len;
                }
            }
            syncIfProf();
        }

        {
            ScopedProfile profile(ProfileOp::OutProj);
            const Epilogue epi = hdr ? Epilogue::Residual32 : Epilogue::Residual;
            NPUDriver::LinearCmd woCmd = {&layer.wo, lay.attn, lay.attnStride, numTokens, epi, lay.x, lay.xStride,
                                          nullptr, 0u, 0u};
            ok = ok && NPUDriver::linearAsync(woCmd).ok();
            syncIfProf();
        }

        {
            ScopedProfile profile(ProfileOp::RmsNorm);
            NPUDriver::VecRmsNormCmd normCmd = {};
            normCmd.xAct = lay.x;
            normCmd.outAct = lay.xb;
            normCmd.size = dim;
            normCmd.isInt32 = hdr;
            normCmd.normRqDdr = layer.rmsFfn.rq.data();
            normCmd.eps = this->config.normEps;
            normCmd.numVecs = numTokens;
            normCmd.stride0 = lay.xStride;
            normCmd.stride1 = lay.xbStride;
            ok = ok && NPUDriver::vecRmsNormAsync(normCmd).ok();
            syncIfProf();
        }

        {
            ScopedProfile profile(ProfileOp::FfnGateUp);
            const Epilogue epi = hdr ? Epilogue::Out16 : Epilogue::Out8;
            NPUDriver::LinearCmd w1Cmd = {&layer.w1, lay.xb, lay.xbStride, numTokens, epi, lay.h1, lay.h1Stride,
                                          nullptr, 0u, 0u};
            NPUDriver::LinearCmd w3Cmd = {&layer.w3, lay.xb, lay.xbStride, numTokens, epi, lay.h3, lay.h3Stride,
                                          nullptr, 0u, 0u};
            ok = ok && NPUDriver::linearAsync(w1Cmd).ok();
            ok = ok && NPUDriver::linearAsync(w3Cmd).ok();
            syncIfProf();
        }

        uint32_t hpShiftMags = 0u;
        uint8_t hpShiftDirs = 0u;
        {
            ScopedProfile profile(ProfileOp::FfnSwiGlu);
            if (hdr)
            {
                NPUDriver::VecSwiglu16DynCmd swCmd = {};
                swCmd.h1Act = lay.h1;
                swCmd.h3Act = lay.h3;
                swCmd.outAct = lay.hp;
                swCmd.tmpAct = lay.tmp32;
                swCmd.size = hidden;
                swCmd.lut257Ddr = layer.silu.data();
                swCmd.rq = layer.swigluRq;
                swCmd.numVecs = numTokens;
                swCmd.stride0 = lay.h1Stride;
                swCmd.stride1 = lay.h3Stride;
                swCmd.stride2 = lay.hpStride;
                ok = ok && NPUDriver::vecSwiglu16DynAsync(swCmd).ok();
                ok = ok && NPUDriver::wait().ok();
                if (ok)
                {
                    hpShiftMags = NPUDriver::readVecShifts();
                    hpShiftDirs = NPUDriver::readVecShiftDirs();
                }
            }
            else
            {
                NPUDriver::VecSwiglu8Cmd swCmd = {};
                swCmd.h1Act = lay.h1;
                swCmd.h3Act = lay.h3;
                swCmd.outAct = lay.hp;
                swCmd.size = hidden;
                swCmd.lut256Ddr = layer.silu.data();
                swCmd.rq = layer.swigluRq;
                swCmd.numVecs = numTokens;
                swCmd.stride0 = lay.h1Stride;
                swCmd.stride1 = lay.h3Stride;
                swCmd.stride2 = lay.hpStride;
                ok = ok && NPUDriver::vecSwiglu8Async(swCmd).ok();
                syncIfProf();
            }
        }

        {
            ScopedProfile profile(ProfileOp::FfnDown);
            if (hdr)
            {
                NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, lay.hpStride, numTokens, Epilogue::Residual32,
                                              lay.x, lay.xStride, nullptr, hpShiftMags, hpShiftDirs};
                ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
            }
            else
            {
                NPUDriver::LinearCmd w2Cmd = {&layer.w2, lay.hp, lay.hpStride, numTokens, Epilogue::Residual,
                                              lay.x, lay.xStride, nullptr, 0u, 0u};
                ok = ok && NPUDriver::linearAsync(w2Cmd).ok();
            }
            syncIfProf();
        }
    }

    layOut = lay;
    return ok;
}
