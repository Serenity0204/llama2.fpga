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

// CUDA-style software-driven FlashAttention (TILE_K = 64 online softmax).
// Dispatches 5 composable NPU tile micro-ops (INIT/SCORE/SOFTMAX/VALUE/FINALIZE)
// or runs the bit-exact tiled online-softmax algorithm on CPU.
class FlashAttention
{
public:
    static constexpr int TILE_K = 64;
    static constexpr int MQ_SUB_TILE = 16;

    FlashAttention() = default;

    bool init(int numHeads, int maxSeqLen, int dim, bool useNpu);

    bool decodeResident(uint32_t qAct, uint32_t outAct, const KVCache& kvCache, int layer, int pos,
                        const AttentionParams& params);

    bool prefillResident(uint32_t qAct, uint32_t outAct, const KVCache& kvCache, int layer, int startPos, int numTokens,
                         const AttentionParams& params);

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

    AlignedBuffer<int64_t> accBuf;
    AlignedBuffer<int8_t> qBuf;
    int maxHeads = 0;
    int maxSeqLen = 0;
    int maxDim = 0;
    bool useNpu = false;
};
