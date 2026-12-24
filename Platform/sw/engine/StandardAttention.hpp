#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "engine/AttentionInterface.hpp"

// ============================================================================
// StandardAttention
// ============================================================================
// Block-visitor attention implementation supporting GQA and causal prefill.
// Bit-exact with legacy cpu_attention_scores + softmax + cpu_attention_values
// + requantize_all.
class StandardAttention : public AttentionInterface
{
public:
    StandardAttention();

    bool configure(int numHeads, int maxSeqLen, int dim);

    void prefill(MatrixView<const int8_t> qBatch, const KVCacheInterface& kvCache, int seqId, int layer,
                 int startPos, const AttentionParams& params, MatrixView<int8_t> outBatch) override;

    void decode(Span<const int8_t> q, const KVCacheInterface& kvCache, int seqId, int layer, int pos,
                const AttentionParams& params, Span<int8_t> out) override;

private:
    static void scoreBlockVisitor(const KVBlock& block, void* userData);
    static void valueBlockVisitor(const KVBlock& block, void* userData);

    AlignedBuffer<int32_t> scoreBuf;
    AlignedBuffer<int32_t> accBuf;
    int maxHeads;
    int maxSeqLen;
    int maxDim;
};
