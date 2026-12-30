#include "engine/InferenceEngine.hpp"

bool InferenceEngine::init(const ModelConfig& config, const ModelWeights& weights, bool useNpu)
{
    this->backend.setUseNpu(useNpu);
    if (!this->kvCache.init(config.numLayers, config.seqLen, config.kvDim()) ||
        !this->attention.init(config.numHeads, config.seqLen, config.dim, useNpu))
    {
        return false;
    }
    this->transformer.load(config, weights, &this->backend, &this->attention, &this->kvCache);
    return true;
}

void InferenceEngine::setTokenCallback(TokenCallback cb, void* userData)
{
    this->tokenCb = cb;
    this->tokenUserData = userData;
}

int InferenceEngine::run(Span<const int> promptTokens, int maxNewTokens)
{
    const ModelConfig& cfg = this->transformer.getConfig();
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

    this->kvCache.reset();
    int pos = 0;
    int token = this->transformer.prefillNextToken(promptTokens, pos);

    int generated = 0;
    for (;;)
    {
        if (token == cfg.eosTokenId || (cfg.altEosTokenId >= 0 && token == cfg.altEosTokenId) ||
            (cfg.bosTokenId >= 0 && token == cfg.bosTokenId))
        {
            break;
        }
        if (this->tokenCb != nullptr)
        {
            this->tokenCb(token, this->tokenUserData);
        }
        ++generated;
        if (generated >= maxNewTokens || pos >= cfg.seqLen) break;
        token = this->transformer.decodeNextToken(token, pos);
    }

    return generated;
}
