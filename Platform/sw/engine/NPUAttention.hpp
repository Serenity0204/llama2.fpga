#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "engine/AttentionInterface.hpp"
#include "engine/StandardAttention.hpp"

// ============================================================================
// NPUAttention
// ============================================================================
// Block-visitor attention implementation accelerated by the NPU v5 attn_unit.
// Works identically with ContiguousKVCache and paged KV caches via visitBlocks.
// Falls back cleanly to StandardAttention for unsupported head/dim shapes.
class NPUAttention : public AttentionInterface
{
public:
    NPUAttention();

    bool configure(int numHeads, int maxSeqLen, int dim);

    void prefill(MatrixView<const int8_t> qBatch, const KVCacheInterface& kvCache, int seqId, int layer, int startPos,
                 const AttentionParams& params, MatrixView<int8_t> outBatch) override;

    void decode(Span<const int8_t> q, const KVCacheInterface& kvCache, int seqId, int layer, int pos,
                const AttentionParams& params, Span<int8_t> out) override;

    bool isNPUFlashCapable() const override;

private:
    bool canAccelerate(const AttentionParams& params, int numPositions) const;

    static void scoreBlockVisitor(const KVBlock& block, void* userData);
    static void valueBlockVisitor(const KVBlock& block, void* userData);

    StandardAttention fallback;
    AlignedBuffer<int8_t> qBuf;
    AlignedBuffer<int32_t> scoresBuf;
    AlignedBuffer<int32_t> headTmpBuf;
    AlignedBuffer<int32_t> accBuf;

    int maxHeads;
    int maxSeqLen;
    int maxDim;
    int maxScoreRowInts;
};
