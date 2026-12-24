#pragma once

#include <stdint.h>

#include "common/Span.hpp"
#include "model/ModelConfig.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// ModelImage
// ============================================================================
// Validated LMDL container header + LQI8 payload slice.
struct ModelImage
{
    Span<const uint8_t> payload;
    char name[17];
};

// ============================================================================
// ModelLoader
// ============================================================================
class ModelLoader
{
public:
    // Validates an LMDL image (magic, version 1, size, and 32-bit word sum
    // checksum) and populates `out`. Returns false and prints the reason on failure.
    static bool openImage(Span<const uint8_t> region, ModelImage& out);

    // Parses an LQI8 v4 payload into `config` and `weights`.
    // Exits with failure if the payload is unaligned, truncated, or invalid.
    static void load(Span<const uint8_t> payload, ModelConfig& config, ModelWeights& weights);
};
