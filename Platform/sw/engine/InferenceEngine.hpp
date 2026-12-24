#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "common/Span.hpp"
#include "engine/SamplerInterface.hpp"
#include "engine/Transformer.hpp"
#include "kvcache/KVCacheInterface.hpp"

using TokenCallback = void (*)(int token, void* userData);

// ============================================================================
// InferenceEngine
// ============================================================================
// Coordinates prompt validation, KV-cache lifetime, prefill (GEMM), and
// autoregressive decode (GEMV).
class InferenceEngine
{
public:
    InferenceEngine(Transformer* transformerPtr, KVCacheInterface* kvCachePtr, SamplerInterface* samplerPtr);

    int generate(Span<const int> promptTokens, int maxNewTokens, TokenCallback onToken, void* userData);

private:
    Transformer* transformer;
    KVCacheInterface* kvCache;
    SamplerInterface* sampler;
    AlignedBuffer<int32_t> logitsBuf;
};
