#pragma once

#include "backend/Backend.hpp"
#include "common/Span.hpp"
#include "common/Types.hpp"
#include "engine/FlashAttention.hpp"
#include "engine/GreedySampler.hpp"
#include "engine/Transformer.hpp"
#include "kvcache/KVCache.hpp"
#include "model/ModelConfig.hpp"
#include "model/ModelWeights.hpp"

class InferenceEngine
{
public:
    bool init(const ModelConfig& config, const ModelWeights& weights, bool useNpu);
    void setTokenCallback(TokenCallback cb, void* userData);

    // Prefill -> KV cache -> autoregressive decode.
    int run(Span<const int> promptTokens, int maxNewTokens);

    const char* backendName() const { return this->backend.name(); }
    bool usingNpu() const { return this->backend.usesNpu(); }

    Transformer& getTransformer() { return this->transformer; }
    KVCache& getKVCache() { return this->kvCache; }

private:
    Backend backend;
    KVCache kvCache;
    FlashAttention attention;
    GreedySampler sampler;
    Transformer transformer;
    TokenCallback tokenCb = nullptr;
    void* tokenUserData = nullptr;
};
