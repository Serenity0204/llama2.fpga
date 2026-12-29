#pragma once

#include <stdint.h>

#include "common/MatrixView.hpp"
#include "common/Span.hpp"

// ============================================================================
// KVBlock
// ============================================================================
// Contiguous slice of cached keys and values for a single layer.
// rows = block length, cols = kvDim.
struct KVBlock
{
    MatrixView<const int8_t> keys;
    MatrixView<const int8_t> values;
    int startPos;
};

using KVBlockVisitor = void (*)(const KVBlock& block, void* userData);

// ============================================================================
// KVCacheInterface
// ============================================================================
// Abstract KV cache interface supporting contiguous and future paged/blocked
// KV caches, batch prefill appends, and speculative-decoding rollback.
class KVCacheInterface
{
public:
    virtual ~KVCacheInterface() = default;

    virtual bool allocate(int seqId, int maxLen) = 0;
    virtual void free(int seqId) = 0;

    virtual void append(int seqId, int layer, int pos, Span<const int8_t> k, Span<const int8_t> v) = 0;
    virtual void appendBatch(int seqId, int layer, int startPos, MatrixView<const int8_t> kBatch,
                             MatrixView<const int8_t> vBatch) = 0;

    virtual bool directAppendPtrs(int seqId, int layer, int pos, int8_t** kOut, int8_t** vOut)
    {
        (void)seqId;
        (void)layer;
        (void)pos;
        (void)kOut;
        (void)vOut;
        return false;
    }

    virtual void visitBlocks(int seqId, int layer, int posCount, KVBlockVisitor visitor, void* userData) const = 0;
    virtual void rollback(int seqId, int newLen) = 0;

    virtual int getLength(int seqId) const = 0;
    virtual int getKvDim() const = 0;
    virtual int getNumLayers() const = 0;
    virtual int getMaxSeqLen() const = 0;
};
