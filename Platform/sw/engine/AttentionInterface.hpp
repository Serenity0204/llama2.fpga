#pragma once

#include <stdint.h>

#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "kvcache/KVCacheInterface.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// AttentionParams
// ============================================================================
struct AttentionParams
{
    int numHeads;
    int numKvHeads;
    int headSize;
    Requant scoreRq;
    Requant attendRq;
    SoftmaxTable softmaxTable;
};

// ============================================================================
// AttentionInterface
// ============================================================================
// Abstract attention operator reading from KVCacheInterface via visitBlocks
// so implementations work identically with contiguous and paged KV caches.
class AttentionInterface
{
public:
    virtual ~AttentionInterface() = default;

    virtual void prefill(MatrixView<const int8_t> qBatch, const KVCacheInterface& kvCache, int seqId, int layer,
                         int startPos, const AttentionParams& params, MatrixView<int8_t> outBatch) = 0;

    virtual void decode(Span<const int8_t> q, const KVCacheInterface& kvCache, int seqId, int layer, int pos,
                        const AttentionParams& params, Span<int8_t> out) = 0;

    virtual bool isNPUFlashCapable() const { return false; }
};
