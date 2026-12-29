#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "kvcache/KVCacheInterface.hpp"

// ============================================================================
// ContiguousKVCache
// ============================================================================
// Single-sequence baseline KV cache backed by 16-byte aligned contiguous
// key and value buffers laid out as [numLayers][maxSeqLen][kvDim].
class ContiguousKVCache : public KVCacheInterface
{
public:
    ContiguousKVCache();
    ContiguousKVCache(int numLayers, int maxSeqLen, int kvDim);

    bool configure(int numLayers, int maxSeqLen, int kvDim);

    bool allocate(int seqId, int maxLen) override;
    void free(int seqId) override;

    void append(int seqId, int layer, int pos, Span<const int8_t> k, Span<const int8_t> v) override;
    void appendBatch(int seqId, int layer, int startPos, MatrixView<const int8_t> kBatch,
                     MatrixView<const int8_t> vBatch) override;
    bool directAppendPtrs(int seqId, int layer, int pos, int8_t** kOut, int8_t** vOut) override;

    void visitBlocks(int seqId, int layer, int posCount, KVBlockVisitor visitor, void* userData) const override;
    void rollback(int seqId, int newLen) override;

    int getLength(int seqId) const override;
    int getKvDim() const override;
    int getNumLayers() const override;
    int getMaxSeqLen() const override;

    // Direct layer views for future DMA-based NPU attention kernels.
    MatrixView<int8_t> getRawKeys(int layer);
    MatrixView<const int8_t> getRawKeys(int layer) const;
    MatrixView<int8_t> getRawValues(int layer);
    MatrixView<const int8_t> getRawValues(int layer) const;

private:
    MatrixView<int8_t> layerKeys(int layer);
    MatrixView<const int8_t> layerKeys(int layer) const;
    MatrixView<int8_t> layerValues(int layer);
    MatrixView<const int8_t> layerValues(int layer) const;

    bool isActive(int seqId) const;

    AlignedBuffer<int8_t> keyBuf;
    AlignedBuffer<int8_t> valueBuf;
    int numLayers;
    int maxSeqLen;
    int kvDim;
    int activeSeqId;
    int allocatedLen;
    int seqLen;
    bool allocated;
};
