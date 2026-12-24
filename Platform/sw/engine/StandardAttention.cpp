#include "engine/StandardAttention.hpp"

#include "backend/cpu/CPUVectorOps.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

    int32_t dotInt8(Span<const int8_t> a, Span<const int8_t> b)
    {
        int32_t sum = 0;
        for (size_t k = 0; k < a.size(); ++k)
        {
            sum += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
        }
        return sum;
    }

    struct ScoreVisitorContext
    {
        Span<const int8_t> q;
        MatrixView<int32_t> scores;
        const AttentionParams* params;
        int kvGroupSize;
    };

    struct ValueVisitorContext
    {
        MatrixView<const int32_t> probs;
        Span<int32_t> acc;
        const AttentionParams* params;
        int kvGroupSize;
    };

} // namespace

StandardAttention::StandardAttention() : maxHeads(0), maxSeqLen(0), maxDim(0) {}

bool StandardAttention::configure(int numHeads, int seqLen, int dim)
{
    if (numHeads <= 0 || seqLen <= 0 || dim <= 0)
    {
        return false;
    }

    const size_t scoreCount = static_cast<size_t>(numHeads) * static_cast<size_t>(seqLen);
    if (!this->scoreBuf.resize(scoreCount) || !this->accBuf.resize(static_cast<size_t>(dim)))
    {
        this->maxHeads = 0;
        this->maxSeqLen = 0;
        this->maxDim = 0;
        return false;
    }

    this->maxHeads = numHeads;
    this->maxSeqLen = seqLen;
    this->maxDim = dim;
    return true;
}

void StandardAttention::scoreBlockVisitor(const KVBlock& block, void* userData)
{
    ScoreVisitorContext* ctx = static_cast<ScoreVisitorContext*>(userData);
    const AttentionParams& params = *ctx->params;
    const size_t headDim = static_cast<size_t>(params.headSize);
    const size_t blockLen = block.keys.rows();

    for (int h = 0; h < params.numHeads; ++h)
    {
        const size_t qOffset = static_cast<size_t>(h) * headDim;
        const size_t kOffset = static_cast<size_t>(h / ctx->kvGroupSize) * headDim;
        const Span<const int8_t> qHead = ctx->q.subspan(qOffset, headDim);
        Span<int32_t> scoreRow = ctx->scores[static_cast<size_t>(h)];

        for (size_t bt = 0; bt < blockLen; ++bt)
        {
            const Span<const int8_t> kHead = block.keys[bt].subspan(kOffset, headDim);
            scoreRow[static_cast<size_t>(block.startPos) + bt] = dotInt8(qHead, kHead);
        }
    }
}

void StandardAttention::valueBlockVisitor(const KVBlock& block, void* userData)
{
    ValueVisitorContext* ctx = static_cast<ValueVisitorContext*>(userData);
    const AttentionParams& params = *ctx->params;
    const size_t headDim = static_cast<size_t>(params.headSize);
    const size_t blockLen = block.values.rows();

    for (int h = 0; h < params.numHeads; ++h)
    {
        const size_t outOffset = static_cast<size_t>(h) * headDim;
        const size_t vOffset = static_cast<size_t>(h / ctx->kvGroupSize) * headDim;
        const Span<const int32_t> probRow = ctx->probs[static_cast<size_t>(h)];
        Span<int32_t> accHead = ctx->acc.subspan(outOffset, headDim);

        for (size_t bt = 0; bt < blockLen; ++bt)
        {
            const int32_t prob = probRow[static_cast<size_t>(block.startPos) + bt];
            const Span<const int8_t> vHead = block.values[bt].subspan(vOffset, headDim);
            for (size_t i = 0; i < headDim; ++i)
            {
                accHead[i] += prob * static_cast<int32_t>(vHead[i]);
            }
        }
    }
}

void StandardAttention::decode(Span<const int8_t> q, const KVCacheInterface& kvCache, int seqId, int layer, int pos,
                               const AttentionParams& params, Span<int8_t> out)
{
    const int numPositions = pos + 1;
    const int kvGroupSize = params.numHeads / params.numKvHeads;
    const size_t dim = static_cast<size_t>(params.numHeads * params.headSize);

    if (numPositions <= 0 || numPositions > this->maxSeqLen || params.numHeads > this->maxHeads ||
        static_cast<int>(dim) > this->maxDim)
    {
        return;
    }

    MatrixView<int32_t> scores =
        this->scoreBuf.asMatrix(static_cast<size_t>(params.numHeads), static_cast<size_t>(this->maxSeqLen));
    Span<int32_t> acc = this->accBuf.asSpan().subspan(0u, dim);

    {
        ScopedProfile profile(ProfileOp::AttnScores);
        ScoreVisitorContext ctx = {q, scores, &params, kvGroupSize};
        kvCache.visitBlocks(seqId, layer, numPositions, &StandardAttention::scoreBlockVisitor, &ctx);
    }

    {
        ScopedProfile profile(ProfileOp::AttnSoftmax);
        for (int h = 0; h < params.numHeads; ++h)
        {
            Span<int32_t> headScores = scores[static_cast<size_t>(h)].subspan(0u, static_cast<size_t>(numPositions));
            CPUVectorOps::softmax(headScores, params.scoreRq, params.softmaxTable);
        }
    }

    {
        ScopedProfile profile(ProfileOp::AttnValues);
        for (size_t i = 0; i < acc.size(); ++i)
        {
            acc[i] = 0;
        }
        ValueVisitorContext ctx = {scores, acc, &params, kvGroupSize};
        kvCache.visitBlocks(seqId, layer, numPositions, &StandardAttention::valueBlockVisitor, &ctx);
    }

    {
        ScopedProfile profile(ProfileOp::AttnRequant);
        CPUVectorOps::requantizeAll(acc, params.attendRq, out);
    }
}

void StandardAttention::prefill(MatrixView<const int8_t> qBatch, const KVCacheInterface& kvCache, int seqId, int layer,
                                int startPos, const AttentionParams& params, MatrixView<int8_t> outBatch)
{
    const size_t numTokens = qBatch.rows();
    for (size_t t = 0; t < numTokens; ++t)
    {
        const int pos = startPos + static_cast<int>(t);
        this->decode(qBatch[t], kvCache, seqId, layer, pos, params, outBatch[t]);
    }
}
