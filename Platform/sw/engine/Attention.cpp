#include "engine/Attention.hpp"

#include <string.h>

#include "backend/CPUKernels.hpp"
#include "common/Types.hpp"
#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

    constexpr int MAX_ATTN_HEADS = 16;
    constexpr int MAX_ATTN_HEAD_SIZE = 128;
    constexpr int MAX_ATTN_DIM = 1024;
    constexpr int MAX_FLASH_BLOCK_LEN = 4096;

    bool isAligned16(const void* ptr)
    {
        return (reinterpret_cast<uintptr_t>(ptr) & (DMA_ALIGNMENT - 1u)) == 0u;
    }

    int32_t dotInt8(Span<const int8_t> a, Span<const int8_t> b)
    {
        int32_t sum = 0;
        for (size_t k = 0; k < a.size(); ++k)
        {
            sum += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
        }
        return sum;
    }

} // namespace

bool Attention::init(int numHeads, int seqLen, int dim, bool npuEnabled)
{
    if (numHeads <= 0 || seqLen <= 0 || dim <= 0)
    {
        return false;
    }

    const size_t scoreCount = static_cast<size_t>(numHeads) * static_cast<size_t>(seqLen);
    if (!this->scoreBuf.resize(scoreCount) || !this->accBuf.resize(static_cast<size_t>(dim)) ||
        !this->qBuf.resize(static_cast<size_t>(dim)))
    {
        this->maxHeads = 0;
        this->maxSeqLen = 0;
        this->maxDim = 0;
        this->useNpu = false;
        return false;
    }

    this->maxHeads = numHeads;
    this->maxSeqLen = seqLen;
    this->maxDim = dim;
    this->useNpu = npuEnabled;
    return true;
}

bool Attention::canAccelerateFlash(const AttentionParams& params, int numPositions) const
{
    if (numPositions <= 0 || numPositions > this->maxSeqLen)
    {
        return false;
    }
    if (params.numHeads < 1 || params.numHeads > MAX_ATTN_HEADS || params.numHeads > this->maxHeads)
    {
        return false;
    }
    if (params.numKvHeads < 1 || (params.numHeads % params.numKvHeads) != 0)
    {
        return false;
    }
    const int kvMul = params.numHeads / params.numKvHeads;
    if (kvMul < 1 || kvMul > MAX_ATTN_HEADS)
    {
        return false;
    }
    if (params.headSize < 8 || params.headSize > MAX_ATTN_HEAD_SIZE || (params.headSize % 8) != 0)
    {
        return false;
    }
    const int dim = params.numHeads * params.headSize;
    const int kvDim = params.numKvHeads * params.headSize;
    if (dim <= 0 || dim > MAX_ATTN_DIM || dim > this->maxDim)
    {
        return false;
    }
    if (kvDim <= 0 || kvDim > MAX_ATTN_DIM || (kvDim % 16) != 0)
    {
        return false;
    }
    if (params.softmaxTable.exp.size() != 1024u || !isAligned16(params.softmaxTable.exp.data()))
    {
        return false;
    }
    return params.scoreRq.s >= 1 && params.scoreRq.s <= 62 && params.attendRq.s >= 1 && params.attendRq.s <= 62;
}

bool Attention::tryDecodeNpu(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos,
                             const AttentionParams& params, Span<int8_t> out)
{
    const int numPositions = pos + 1;
    if (!this->canAccelerateFlash(params, numPositions))
    {
        return false;
    }

    const int kvMul = params.numHeads / params.numKvHeads;
    const size_t dim = static_cast<size_t>(params.numHeads * params.headSize);
    const size_t kvDim = static_cast<size_t>(params.numKvHeads * params.headSize);
    const MatrixView<const int8_t> keys = kvCache.keys(layer);
    const MatrixView<const int8_t> values = kvCache.values(layer);
    if (keys.stride() != kvDim || values.stride() != kvDim || !isAligned16(keys.data()) || !isAligned16(values.data()))
    {
        return false;
    }

    const void* qPtr = q.data();
    if (!isAligned16(qPtr))
    {
        memcpy(this->qBuf.data(), q.data(), dim);
        qPtr = this->qBuf.data();
    }
    int8_t* outDst = out.data();
    int8_t* dmaDst = isAligned16(outDst) ? outDst : this->qBuf.data();

    ScopedProfile profile(ProfileOp::AttnScores);
    CacheOps::cleanRange(qPtr, dim);
    CacheOps::cleanRange(params.softmaxTable.exp.data(), 1024u * sizeof(int32_t));
    if (!NPUDriver::dmaLoad(0u, qPtr, static_cast<uint16_t>(dim)).ok())
    {
        return false;
    }

    for (int offset = 0; offset < numPositions;)
    {
        const int remaining = numPositions - offset;
        const int len = remaining < MAX_FLASH_BLOCK_LEN ? remaining : MAX_FLASH_BLOCK_LEN;

        NPUDriver::AttnFlashCmd cmd = {};
        cmd.qAct = 0u;
        cmd.outAct = static_cast<uint32_t>(dim);
        cmd.keysDdr = keys[static_cast<size_t>(offset)].data();
        cmd.valuesDdr = values[static_cast<size_t>(offset)].data();
        cmd.expLutDdr = params.softmaxTable.exp.data();
        cmd.blockLen = len;
        cmd.numHeads = params.numHeads;
        cmd.kvMul = kvMul;
        cmd.headSize = params.headSize;
        cmd.firstBlock = (offset == 0);
        cmd.lastBlock = (offset + len == numPositions);
        cmd.scoreRq = params.scoreRq;
        cmd.attendRq = params.attendRq;

        if (!NPUDriver::attnFlash(cmd).ok())
        {
            return false;
        }
        offset += len;
    }

    CacheOps::cleanRange(dmaDst, dim);
    if (!NPUDriver::dmaStore(dmaDst, static_cast<uint32_t>(dim), static_cast<uint16_t>(dim)).ok())
    {
        return false;
    }
    CacheOps::invalidateRange(dmaDst, dim);
    if (dmaDst != outDst)
    {
        memcpy(outDst, dmaDst, dim);
    }
    return true;
}

bool Attention::tryPrefillNpu(MatrixView<const int8_t> qBatch, const KVCache& kvCache, int layer, int startPos,
                              const AttentionParams& params, MatrixView<int8_t> outBatch)
{
    const int numTokens = static_cast<int>(qBatch.rows());
    const int totalPositions = startPos + numTokens;
    const size_t dim = static_cast<size_t>(params.numHeads * params.headSize);
    const size_t kvDim = static_cast<size_t>(params.numKvHeads * params.headSize);
    const size_t batchBytes = static_cast<size_t>(numTokens) * dim;

    if (numTokens < 2 || numTokens > 8 || !this->canAccelerateFlash(params, totalPositions) || (dim % 16u) != 0u ||
        (2u * batchBytes > static_cast<size_t>(NPUDriver::actBytes())))
    {
        return false;
    }

    const MatrixView<const int8_t> keys = kvCache.keys(layer);
    const MatrixView<const int8_t> values = kvCache.values(layer);
    if (keys.stride() != kvDim || values.stride() != kvDim || !isAligned16(keys.data()) || !isAligned16(values.data()))
    {
        return false;
    }

    const int kvMul = params.numHeads / params.numKvHeads;
    const uint32_t qAct = 0u;
    const uint32_t outAct = static_cast<uint32_t>(batchBytes);

    ScopedProfile profile(ProfileOp::AttnScores);
    for (int t = 0; t < numTokens; ++t)
    {
        const void* qPtr = qBatch[static_cast<size_t>(t)].data();
        if (!isAligned16(qPtr))
        {
            memcpy(this->qBuf.data(), qPtr, dim);
            qPtr = this->qBuf.data();
        }
        CacheOps::cleanRange(qPtr, dim);
        if (!NPUDriver::dmaLoad(qAct + static_cast<uint32_t>(static_cast<size_t>(t) * dim), qPtr,
                                static_cast<uint16_t>(dim))
                 .ok())
        {
            return false;
        }
    }

    CacheOps::cleanRange(params.softmaxTable.exp.data(), 1024u * sizeof(int32_t));
    for (int offset = 0; offset < totalPositions;)
    {
        const int remaining = totalPositions - offset;
        int len = remaining < MAX_FLASH_BLOCK_LEN ? remaining : MAX_FLASH_BLOCK_LEN;
        // Keep the final block holding the NQ causal tail at least numTokens long.
        if (remaining > MAX_FLASH_BLOCK_LEN && (remaining - len) < numTokens)
        {
            len = remaining - numTokens;
        }
        const bool lastBlock = (offset + len == totalPositions);
        if (lastBlock && len < numTokens)
        {
            return false;
        }

        NPUDriver::AttnFlashMqCmd cmd = {};
        cmd.qAct = qAct;
        cmd.outAct = outAct;
        cmd.keysDdr = keys[static_cast<size_t>(offset)].data();
        cmd.valuesDdr = values[static_cast<size_t>(offset)].data();
        cmd.expLutDdr = params.softmaxTable.exp.data();
        cmd.blockLen = len;
        cmd.numHeads = params.numHeads;
        cmd.kvMul = kvMul;
        cmd.headSize = params.headSize;
        cmd.numQueries = numTokens;
        cmd.causalTail = lastBlock;
        cmd.firstBlock = (offset == 0);
        cmd.lastBlock = lastBlock;
        cmd.scoreRq = params.scoreRq;
        cmd.attendRq = params.attendRq;

        if (!NPUDriver::attnFlashMq(cmd).ok())
        {
            return false;
        }
        offset += len;
    }

    for (int t = 0; t < numTokens; ++t)
    {
        int8_t* outDst = outBatch[static_cast<size_t>(t)].data();
        int8_t* dmaDst = isAligned16(outDst) ? outDst : this->qBuf.data();
        CacheOps::cleanRange(dmaDst, dim);
        if (!NPUDriver::dmaStore(dmaDst, outAct + static_cast<uint32_t>(static_cast<size_t>(t) * dim),
                                 static_cast<uint16_t>(dim))
                 .ok())
        {
            return false;
        }
        CacheOps::invalidateRange(dmaDst, dim);
        if (dmaDst != outDst)
        {
            memcpy(outDst, dmaDst, dim);
        }
    }
    return true;
}

void Attention::decodeCpu(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos,
                          const AttentionParams& params, Span<int8_t> out)
{
    const int numPositions = pos + 1;
    const int kvGroupSize = params.numHeads / params.numKvHeads;
    const size_t headDim = static_cast<size_t>(params.headSize);
    const size_t dim = static_cast<size_t>(params.numHeads) * headDim;

    if (numPositions <= 0 || numPositions > this->maxSeqLen || params.numHeads > this->maxHeads ||
        static_cast<int>(dim) > this->maxDim)
    {
        return;
    }

    MatrixView<int32_t> scores =
        this->scoreBuf.asMatrix(static_cast<size_t>(params.numHeads), static_cast<size_t>(this->maxSeqLen));
    Span<int32_t> acc = this->accBuf.asSpan().subspan(0u, dim);
    const MatrixView<const int8_t> keys = kvCache.keys(layer);
    const MatrixView<const int8_t> values = kvCache.values(layer);

    {
        ScopedProfile profile(ProfileOp::AttnScores);
        for (int h = 0; h < params.numHeads; ++h)
        {
            const Span<const int8_t> qHead = q.subspan(static_cast<size_t>(h) * headDim, headDim);
            const size_t kOffset = static_cast<size_t>(h / kvGroupSize) * headDim;
            Span<int32_t> scoreRow = scores[static_cast<size_t>(h)];
            for (int t = 0; t < numPositions; ++t)
            {
                scoreRow[static_cast<size_t>(t)] = dotInt8(qHead, keys[static_cast<size_t>(t)].subspan(kOffset, headDim));
            }
        }
    }

    {
        ScopedProfile profile(ProfileOp::AttnSoftmax);
        for (int h = 0; h < params.numHeads; ++h)
        {
            cpuSoftmax(scores[static_cast<size_t>(h)].subspan(0u, static_cast<size_t>(numPositions)), params.scoreRq,
                       params.softmaxTable);
        }
    }

    {
        ScopedProfile profile(ProfileOp::AttnValues);
        memset(acc.data(), 0, dim * sizeof(int32_t));
        for (int h = 0; h < params.numHeads; ++h)
        {
            const Span<const int32_t> probRow = scores[static_cast<size_t>(h)];
            const size_t vOffset = static_cast<size_t>(h / kvGroupSize) * headDim;
            Span<int32_t> accHead = acc.subspan(static_cast<size_t>(h) * headDim, headDim);
            for (int t = 0; t < numPositions; ++t)
            {
                const int32_t prob = probRow[static_cast<size_t>(t)];
                const Span<const int8_t> vHead = values[static_cast<size_t>(t)].subspan(vOffset, headDim);
                for (size_t i = 0; i < headDim; ++i)
                {
                    accHead[i] += prob * static_cast<int32_t>(vHead[i]);
                }
            }
        }
    }

    {
        ScopedProfile profile(ProfileOp::AttnRequant);
        cpuRequantizeAll(acc, params.attendRq, out);
    }
}

void Attention::decode(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos, const AttentionParams& params,
                       Span<int8_t> out)
{
    if (this->useNpu && this->tryDecodeNpu(q, kvCache, layer, pos, params, out))
    {
        return;
    }
    this->decodeCpu(q, kvCache, layer, pos, params, out);
}

void Attention::prefill(MatrixView<const int8_t> qBatch, const KVCache& kvCache, int layer, int startPos,
                        const AttentionParams& params, MatrixView<int8_t> outBatch)
{
    if (this->useNpu && this->tryPrefillNpu(qBatch, kvCache, layer, startPos, params, outBatch))
    {
        return;
    }
    const size_t numTokens = qBatch.rows();
    for (size_t t = 0; t < numTokens; ++t)
    {
        this->decode(qBatch[t], kvCache, layer, startPos + static_cast<int>(t), params, outBatch[t]);
    }
}
