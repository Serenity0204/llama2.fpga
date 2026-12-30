#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "kvcache/KVCache.hpp"
#include "model/ModelWeights.hpp"

struct AttentionParams
{
    int numHeads;
    int numKvHeads;
    int headSize;
    Requant scoreRq;
    Requant attendRq;
    SoftmaxTable softmaxTable;
};

// Concrete attention implementation: NPU v8 FlashAttention when useNpu is true, else CPU baseline.
class Attention
{
public:
    Attention() = default;

    bool init(int numHeads, int maxSeqLen, int dim, bool useNpu);

    void prefill(MatrixView<const int8_t> qBatch, const KVCache& kvCache, int layer, int startPos,
                 const AttentionParams& params, MatrixView<int8_t> outBatch);

    void decode(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos, const AttentionParams& params,
                Span<int8_t> out);

private:
    bool canAccelerateFlash(const AttentionParams& params, int numPositions) const;
    bool tryDecodeNpu(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos, const AttentionParams& params,
                      Span<int8_t> out);
    bool tryPrefillNpu(MatrixView<const int8_t> qBatch, const KVCache& kvCache, int layer, int startPos,
                       const AttentionParams& params, MatrixView<int8_t> outBatch);
    void decodeCpu(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos, const AttentionParams& params,
                   Span<int8_t> out);

    AlignedBuffer<int32_t> scoreBuf;
    AlignedBuffer<int32_t> accBuf;
    AlignedBuffer<int8_t> qBuf;
    int maxHeads = 0;
    int maxSeqLen = 0;
    int maxDim = 0;
    bool useNpu = false;
};
