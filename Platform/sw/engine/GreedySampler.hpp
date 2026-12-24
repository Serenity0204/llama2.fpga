#pragma once

#include "engine/SamplerInterface.hpp"

// ============================================================================
// GreedySampler
// ============================================================================
// Selects the first token index with the largest logit value.
class GreedySampler : public SamplerInterface
{
public:
    int sample(Span<const int32_t> logits) override;

    bool isGreedy() const override { return true; }
};
