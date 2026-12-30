#pragma once

#include <stdint.h>

#include "common/Span.hpp"

class GreedySampler
{
public:
    int sample(Span<const int32_t> logits) const;
};
