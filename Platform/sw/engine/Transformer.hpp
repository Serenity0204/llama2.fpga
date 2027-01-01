#pragma once

#include <stdint.h>

#include "backend/Backend.hpp"
#include "common/AlignedBuffer.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "engine/FlashAttention.hpp"
#include "kvcache/KVCache.hpp"
#include "model/ModelConfig.hpp"
#include "model/ModelWeights.hpp"

// Quantized Llama-2 prefill (tiled GEMM) and decode (GEMV / SRAM-resident NPU v8).
class Transformer
{
public:
    static constexpr int PREFILL_TILE_TOKENS = 8;

    Transformer() = default;

    void load(const ModelConfig& cfg, const ModelWeights& w, Backend* backendPtr, FlashAttention* attentionPtr,
              KVCache* kvCachePtr);

    void prefill(Span<const int> promptTokens, int& pos, Span<int32_t> lastLogitsOut);
    int prefillNextToken(Span<const int> promptTokens, int& pos);
    void forwardBatch(Span<const int> tokens, int& pos, MatrixView<int32_t> logitsOut);
    void decode(int token, int& pos, Span<int32_t> logitsOut);
    int decodeNextToken(int token, int& pos);

    const ModelConfig& getConfig() const { return this->config; }
    const ModelWeights& getWeights() const { return *this->weightsPtr; }

private:
    struct ResidentBatchLayout
    {
        uint32_t x;
        uint32_t xb;
        uint32_t scratchStart;
        uint32_t q16;
        uint32_t k16;
        uint32_t v;
        uint32_t q;
        uint32_t k;
        uint32_t attn;
        uint32_t h1;
        uint32_t h3;
        uint32_t hp;
        uint32_t tmp32;
        uint16_t xStride;
        uint16_t xbStride;
        uint16_t q16Stride;
        uint16_t k16Stride;
        uint16_t vStride;
        uint16_t qStride;
        uint16_t kStride;
        uint16_t attnStride;
        uint16_t h1Stride;
        uint16_t h3Stride;
        uint16_t hpStride;
        bool hpPermanent;
        size_t totalBytes;
    };

    static ResidentBatchLayout computeResidentBatchLayout(const ModelConfig& cfg, int numTokens);
    void allocateWorkspaces();
    void runTileLayers(Span<const int> tileTokens, int startPos);
    void runSingleTokenLayers(int token, int pos);
    bool canUseResidentDecode() const;
    bool canUseResidentBatch(int numTokens) const;
    bool runResidentDecodeLayers(int token, int pos, uint32_t& xbActOut, uint32_t& argmaxScratchOut);
    bool runResidentBatchLayers(Span<const int> tokens, int basePos, ResidentBatchLayout& layOut);
    AttentionParams makeAttentionParams(const LayerWeights& layer) const;

    ModelConfig config = {};
    const ModelWeights* weightsPtr = nullptr;
    Backend* backend = nullptr;
    FlashAttention* attention = nullptr;
    KVCache* kvCache = nullptr;
    bool loaded = false;

    // Prefill / batch tile scratch buffers ([PREFILL_TILE_TOKENS, ...]).
    AlignedBuffer<int32_t> clsOutScratch;
    AlignedBuffer<int16_t> xTile;
    AlignedBuffer<int32_t> x32Tile;
    AlignedBuffer<int32_t> resDelta32Tile;
    AlignedBuffer<int8_t> xbTile;
    AlignedBuffer<int16_t> q16Tile;
    AlignedBuffer<int16_t> k16Tile;
    AlignedBuffer<int8_t> qTile;
    AlignedBuffer<int8_t> attnTile;
    AlignedBuffer<int8_t> h1Tile;
    AlignedBuffer<int8_t> h3Tile;
    AlignedBuffer<int16_t> h1_16Tile;
    AlignedBuffer<int16_t> h3_16Tile;
    AlignedBuffer<int8_t> hpTile;

    // Single-token decode scratch buffers.
    AlignedBuffer<int16_t> x;
    AlignedBuffer<int32_t> x32;
    AlignedBuffer<int32_t> resDelta32;
    AlignedBuffer<int8_t> xb;
    AlignedBuffer<int16_t> q16;
    AlignedBuffer<int16_t> k16;
    AlignedBuffer<int8_t> q;
    AlignedBuffer<int8_t> k;
    AlignedBuffer<int8_t> v;
    AlignedBuffer<int8_t> attn;
    AlignedBuffer<int8_t> h1;
    AlignedBuffer<int8_t> h3;
    AlignedBuffer<int16_t> h1_16;
    AlignedBuffer<int16_t> h3_16;
    AlignedBuffer<int32_t> hpTmp32;
    AlignedBuffer<int8_t> hp;
    AlignedBuffer<int32_t> logits;
};
