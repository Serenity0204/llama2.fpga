#pragma once

#include <stdint.h>

#include "backend/ComputeBackendInterface.hpp"
#include "common/AlignedBuffer.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "engine/AttentionInterface.hpp"
#include "engine/SamplerInterface.hpp"
#include "engine/SequenceState.hpp"
#include "kvcache/KVCacheInterface.hpp"
#include "model/ModelConfig.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// Transformer
// ============================================================================
// Orchestrates quantized Llama-2 prefill (tiled GEMM) and decode (GEMV)
// through pluggable backend, attention, and KV-cache interfaces.
class Transformer
{
public:
    static constexpr int PREFILL_TILE_TOKENS = 8;

    Transformer();

    void load(Span<const uint8_t> payload, ComputeBackendInterface* backendPtr, AttentionInterface* attentionPtr,
              KVCacheInterface* kvCachePtr);

    // Runs tiled GEMM prefill over `promptTokens`, storing K/V in `kvCache`,
    // advancing `seq`, and writing logits for the last prompt token.
    void prefill(Span<const int> promptTokens, SequenceState& seq, Span<int32_t> lastLogitsOut);

    // Runs tiled GEMM prefill over `promptTokens` and returns the sampled next
    // token using `sampler`.
    int prefillNextToken(Span<const int> promptTokens, SequenceState& seq, SamplerInterface& sampler);

    // Runs tiled GEMM over `tokens`, computing logits for every token row in
    // `logitsOut` ([tokens.size(), vocabSize]). Ready for teacher-forcing and
    // speculative decoding verification.
    void forwardBatch(Span<const int> tokens, SequenceState& seq, MatrixView<int32_t> logitsOut);

    // Runs single-token GEMV decode, updating `kvCache`, advancing `seq`, and
    // writing logits into `logitsOut`.
    void decode(int token, SequenceState& seq, Span<int32_t> logitsOut);

    // Runs single-token GEMV decode and returns the next sampled token.
    int decodeNextToken(int token, SequenceState& seq, SamplerInterface& sampler);

    const ModelConfig& getConfig() const;
    const ModelWeights& getWeights() const;
    ComputeBackendInterface* getBackend() const;

private:
    void allocateWorkspaces();
    void runTileLayers(Span<const int> tileTokens, int startPos, int seqId);
    void runSingleTokenLayers(int token, int pos, int seqId);
    bool canUseResidentDecode() const;
    bool runResidentDecodeLayers(int token, int pos, int seqId, uint16_t& xbActOut, uint16_t& argmaxScratchOut);
    AttentionParams makeAttentionParams(const LayerWeights& layer) const;

    ModelConfig config;
    ModelWeights weights;
    ComputeBackendInterface* backend;
    AttentionInterface* attention;
    KVCacheInterface* kvCache;
    bool loaded;

    // Prefill / batch tile scratch buffers ([PREFILL_TILE_TOKENS, ...]).
    AlignedBuffer<int16_t> xTile;
    AlignedBuffer<int32_t> x32Tile;
    AlignedBuffer<int32_t> resDelta32Tile;
    AlignedBuffer<int8_t> xbTile;
    AlignedBuffer<int16_t> q16Tile;
    AlignedBuffer<int16_t> k16Tile;
    AlignedBuffer<int8_t> vTile;
    AlignedBuffer<int8_t> qTile;
    AlignedBuffer<int8_t> kTile;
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
