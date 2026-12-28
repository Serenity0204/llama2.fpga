#include "engine/InferenceEngine.hpp"

#include "common/Types.hpp"
#include "engine/SequenceState.hpp"
#include "model/ModelConfig.hpp"

InferenceEngine::InferenceEngine(Transformer* transformerPtr, KVCacheInterface* kvCachePtr,
                                 SamplerInterface* samplerPtr)
    : transformer(transformerPtr), kvCache(kvCachePtr), sampler(samplerPtr)
{
}

int InferenceEngine::generate(Span<const int> promptTokens, int maxNewTokens, TokenCallback onToken, void* userData)
{
    if (this->transformer == nullptr || this->kvCache == nullptr || this->sampler == nullptr)
    {
        return -1;
    }

    const ModelConfig& cfg = this->transformer->getConfig();
    if (promptTokens.empty() || promptTokens.size() > static_cast<size_t>(cfg.seqLen) ||
        (cfg.bosTokenId >= 0 && promptTokens[0] != cfg.bosTokenId))
    {
        return -1;
    }

    for (size_t i = 0; i < promptTokens.size(); ++i)
    {
        if (promptTokens[i] < 0 || promptTokens[i] >= cfg.vocabSize)
        {
            return -1;
        }
    }

    if (maxNewTokens <= 0) return 0;

    const size_t vocabSize = static_cast<size_t>(cfg.vocabSize);
    if (this->logitsBuf.size() < vocabSize && !this->logitsBuf.resize(vocabSize))
    {
        return -1;
    }

    const int seqId = 0;
    if (!this->kvCache->allocate(seqId, cfg.seqLen))
    {
        return -1;
    }

    SequenceState seq;
    seq.reset(seqId, cfg.seqLen);

    int token = this->transformer->prefillNextToken(promptTokens, seq, *this->sampler);

    int generated = 0;
    for (;;)
    {
        if (token == cfg.eosTokenId || (cfg.altEosTokenId >= 0 && token == cfg.altEosTokenId) ||
            (cfg.bosTokenId >= 0 && token == cfg.bosTokenId))
        {
            break;
        }
        if (onToken != nullptr) onToken(token, userData);
        ++generated;
        if (generated >= maxNewTokens || seq.currentPos >= cfg.seqLen) break;
        token = this->transformer->decodeNextToken(token, seq, *this->sampler);
    }

    this->kvCache->free(seqId);
    return generated;
}
