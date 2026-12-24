#pragma once

#include <stdint.h>

#include "common/Span.hpp"

// ============================================================================
// SamplerInterface
// ============================================================================
class SamplerInterface
{
public:
    virtual ~SamplerInterface() = default;

    virtual int sample(Span<const int32_t> logits) = 0;

    virtual bool isGreedy() const { return false; }
};
