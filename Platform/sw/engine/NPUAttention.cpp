#include "engine/NPUAttention.hpp"

#include <string.h>

#include "backend/cpu/CPUVectorOps.hpp"
#include "common/FixedPoint.hpp"
#include "common/Types.hpp"
#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

    constexpr int MAX_ATTN_HEADS = 16;
    constexpr int MAX_ATTN_HEAD_SIZE = 128;
    constexpr int MAX_ATTN_DIM = 1024;
    constexpr int MAX_SCORE_BLOCK_LEN = 4096;
    constexpr int MAX_VALUE_BLOCK_LEN = 512;

    bool isAligned16(const void* ptr)
    {
        return (reinterpret_cast<uintptr_t>(ptr) & (DMA_ALIGNMENT - 1u)) == 0u;
    }

    struct NPUScoreCtx
    {
        int32_t* scoresBase;
        int scoreRowInts;
        const AttentionParams* params;
        int kvMul;
        bool ok;
    };

    struct NPUValueCtx
    {
        const int32_t* scoresBase;
        int scoreRowInts;
        uint16_t probsAct;
        uint16_t accAct;
        int maxChunk;
        const AttentionParams* params;
        int kvMul;
        int chunkIdx;
        bool ok;
    };

} // namespace

NPUAttention::NPUAttention() : maxHeads(0), maxSeqLen(0), maxDim(0), maxScoreRowInts(0) {}

bool NPUAttention::configure(int numHeads, int maxSeqLen, int dim)
{
    if (!this->fallback.configure(numHeads, maxSeqLen, dim))
    {
        return false;
    }

    const int scoreRowInts = static_cast<int>(alignUp(static_cast<size_t>(numHeads), 4u));
    const size_t scoreCount = static_cast<size_t>(maxSeqLen) * static_cast<size_t>(scoreRowInts);

    if (!this->qBuf.resize(static_cast<size_t>(dim)) || !this->scoresBuf.resize(scoreCount) ||
        !this->headTmpBuf.resize(static_cast<size_t>(maxSeqLen)) || !this->accBuf.resize(static_cast<size_t>(dim)))
    {
        this->maxHeads = 0;
        this->maxSeqLen = 0;
        this->maxDim = 0;
        this->maxScoreRowInts = 0;
        return false;
    }

    this->maxHeads = numHeads;
    this->maxSeqLen = maxSeqLen;
    this->maxDim = dim;
    this->maxScoreRowInts = scoreRowInts;
    return true;
}

bool NPUAttention::canAccelerate(const AttentionParams& params, int numPositions) const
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
    return true;
}

void NPUAttention::scoreBlockVisitor(const KVBlock& block, void* userData)
{
    NPUScoreCtx* ctx = static_cast<NPUScoreCtx*>(userData);
    if (!ctx->ok)
    {
        return;
    }

    const int blockLen = static_cast<int>(block.keys.rows());
    const int kvDim = ctx->params->numKvHeads * ctx->params->headSize;
    const size_t kvStrideBytes = static_cast<size_t>(kvDim);

    int offset = 0;
    while (offset < blockLen)
    {
        const int remaining = blockLen - offset;
        const int len = remaining < MAX_SCORE_BLOCK_LEN ? remaining : MAX_SCORE_BLOCK_LEN;
        const int8_t* keysPtr = block.keys[static_cast<size_t>(offset)].data();
        int32_t* scoresPtr =
            ctx->scoresBase + static_cast<size_t>(block.startPos + offset) * static_cast<size_t>(ctx->scoreRowInts);
        const size_t scoreBytes = static_cast<size_t>(len) * static_cast<size_t>(ctx->scoreRowInts) * sizeof(int32_t);

        if (!isAligned16(keysPtr) || !isAligned16(scoresPtr) || (block.keys.stride() != kvStrideBytes))
        {
            ctx->ok = false;
            return;
        }

        CacheOps::cleanRange(scoresPtr, scoreBytes);

        NPUDriver::AttnScoresCmd cmd = {};
        cmd.qAct = 0u;
        cmd.keysDdr = keysPtr;
        cmd.scoresDdr = scoresPtr;
        cmd.blockLen = len;
        cmd.numHeads = ctx->params->numHeads;
        cmd.kvMul = ctx->kvMul;
        cmd.headSize = ctx->params->headSize;

        if (!NPUDriver::attnScores(cmd).ok())
        {
            ctx->ok = false;
            return;
        }

        CacheOps::invalidateRange(scoresPtr, scoreBytes);
        offset += len;
    }
}

void NPUAttention::valueBlockVisitor(const KVBlock& block, void* userData)
{
    NPUValueCtx* ctx = static_cast<NPUValueCtx*>(userData);
    if (!ctx->ok)
    {
        return;
    }

    const int blockLen = static_cast<int>(block.values.rows());
    const int kvDim = ctx->params->numKvHeads * ctx->params->headSize;
    const size_t kvStrideBytes = static_cast<size_t>(kvDim);

    int offset = 0;
    while (offset < blockLen)
    {
        const int remaining = blockLen - offset;
        const int len = remaining < ctx->maxChunk ? remaining : ctx->maxChunk;
        const int8_t* valuesPtr = block.values[static_cast<size_t>(offset)].data();
        const int32_t* probsPtr =
            ctx->scoresBase + static_cast<size_t>(block.startPos + offset) * static_cast<size_t>(ctx->scoreRowInts);
        const size_t probsBytes = static_cast<size_t>(len) * static_cast<size_t>(ctx->scoreRowInts) * sizeof(int32_t);

        if (!isAligned16(valuesPtr) || !isAligned16(probsPtr) || (block.values.stride() != kvStrideBytes))
        {
            ctx->ok = false;
            return;
        }

        CacheOps::cleanRange(probsPtr, probsBytes);
        if (!NPUDriver::dmaLoad(ctx->probsAct, probsPtr, static_cast<uint16_t>(probsBytes)).ok())
        {
            ctx->ok = false;
            return;
        }

        NPUDriver::AttnValuesCmd cmd = {};
        cmd.probsAct = ctx->probsAct;
        cmd.accAct = ctx->accAct;
        cmd.valuesDdr = valuesPtr;
        cmd.blockLen = len;
        cmd.numHeads = ctx->params->numHeads;
        cmd.kvMul = ctx->kvMul;
        cmd.headSize = ctx->params->headSize;
        cmd.accumulate = (ctx->chunkIdx > 0);

        if (!NPUDriver::attnValues(cmd).ok())
        {
            ctx->ok = false;
            return;
        }

        ++ctx->chunkIdx;
        offset += len;
    }
}

void NPUAttention::decode(Span<const int8_t> q, const KVCacheInterface& kvCache, int seqId, int layer, int pos,
                          const AttentionParams& params, Span<int8_t> out)
{
    const int numPositions = pos + 1;
    if (!this->canAccelerate(params, numPositions))
    {
        this->fallback.decode(q, kvCache, seqId, layer, pos, params, out);
        return;
    }

    const int kvMul = params.numHeads / params.numKvHeads;
    const size_t dim = static_cast<size_t>(params.numHeads * params.headSize);
    const int scoreRowInts = static_cast<int>(alignUp(static_cast<size_t>(params.numHeads), 4u));
    const size_t scoreRowBytes = static_cast<size_t>(scoreRowInts) * sizeof(int32_t);
    const size_t accBytes = dim * sizeof(int32_t);

    if (scoreRowInts > this->maxScoreRowInts || accBytes >= static_cast<size_t>(NPUDriver::NPU_MAX_ACT_BYTES))
    {
        this->fallback.decode(q, kvCache, seqId, layer, pos, params, out);
        return;
    }

    const int maxChunkRaw =
        static_cast<int>((static_cast<size_t>(NPUDriver::NPU_MAX_ACT_BYTES) - accBytes) / scoreRowBytes);
    const int maxChunk = maxChunkRaw < MAX_VALUE_BLOCK_LEN ? maxChunkRaw : MAX_VALUE_BLOCK_LEN;
    if (maxChunk < 1)
    {
        this->fallback.decode(q, kvCache, seqId, layer, pos, params, out);
        return;
    }

    // Load Q into act_sram[0].
    const void* qPtr = q.data();
    if (!isAligned16(qPtr))
    {
        memcpy(this->qBuf.data(), q.data(), dim);
        qPtr = this->qBuf.data();
    }

    bool ok = true;
    {
        ScopedProfile profile(ProfileOp::AttnScores);
        CacheOps::cleanRange(qPtr, dim);
        if (!NPUDriver::dmaLoad(0u, qPtr, static_cast<uint16_t>(dim)).ok())
        {
            ok = false;
        }
        else
        {
            NPUScoreCtx sCtx = {this->scoresBuf.data(), scoreRowInts, &params, kvMul, true};
            kvCache.visitBlocks(seqId, layer, numPositions, &NPUAttention::scoreBlockVisitor, &sCtx);
            ok = sCtx.ok;
        }
    }

    if (!ok)
    {
        this->fallback.decode(q, kvCache, seqId, layer, pos, params, out);
        return;
    }

    {
        ScopedProfile profile(ProfileOp::AttnSoftmax);
        Span<int32_t> headScores = this->headTmpBuf.asSpan().subspan(0u, static_cast<size_t>(numPositions));
        for (int h = 0; h < params.numHeads; ++h)
        {
            for (int t = 0; t < numPositions; ++t)
            {
                headScores[static_cast<size_t>(t)] =
                    this->scoresBuf[static_cast<size_t>(t) * static_cast<size_t>(scoreRowInts) +
                                    static_cast<size_t>(h)];
            }
            CPUVectorOps::softmax(headScores, params.scoreRq, params.softmaxTable);
            for (int t = 0; t < numPositions; ++t)
            {
                this->scoresBuf[static_cast<size_t>(t) * static_cast<size_t>(scoreRowInts) + static_cast<size_t>(h)] =
                    headScores[static_cast<size_t>(t)];
            }
        }
    }

    {
        ScopedProfile profile(ProfileOp::AttnValues);
        NPUValueCtx vCtx = {
            this->scoresBuf.data(),
            scoreRowInts,
            static_cast<uint16_t>(accBytes),
            0u,
            maxChunk,
            &params,
            kvMul,
            0,
            true,
        };
        kvCache.visitBlocks(seqId, layer, numPositions, &NPUAttention::valueBlockVisitor, &vCtx);
        ok = vCtx.ok;
        if (ok)
        {
            CacheOps::cleanRange(this->accBuf.data(), accBytes);
            ok = NPUDriver::dmaStore(this->accBuf.data(), 0u, static_cast<uint16_t>(accBytes)).ok();
            if (ok)
            {
                CacheOps::invalidateRange(this->accBuf.data(), accBytes);
            }
        }
    }

    if (!ok)
    {
        this->fallback.decode(q, kvCache, seqId, layer, pos, params, out);
        return;
    }

    {
        ScopedProfile profile(ProfileOp::AttnRequant);
        CPUVectorOps::requantizeAll(this->accBuf.asSpan().subspan(0u, dim), params.attendRq, out);
    }
}

void NPUAttention::prefill(MatrixView<const int8_t> qBatch, const KVCacheInterface& kvCache, int seqId, int layer,
                           int startPos, const AttentionParams& params, MatrixView<int8_t> outBatch)
{
    const size_t numTokens = qBatch.rows();
    for (size_t t = 0; t < numTokens; ++t)
    {
        const int pos = startPos + static_cast<int>(t);
        this->decode(qBatch[t], kvCache, seqId, layer, pos, params, outBatch[t]);
    }
}
