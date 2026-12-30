#pragma once

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Matrix-Vector / GEMM Epilogue Modes
// ============================================================================
// Every mode first computes v = requantize(acc, rowRequantizer).
enum class Epilogue : uint8_t
{
    Out8,       // int8  out[r] = sat8(v)
    Out16,      // int16 out[r] = sat16(v)
    Residual,   // int16 out[r] = sat16(out[r] + v)
    Out32,      // int32 out[r * nvec + j] = v
    Argmax,     // int32 out[j] = first r with the largest v
    Residual32, // int32 out[r] = sat32(out[r] + v)
};

// ============================================================================
// Model & Token Constants
// ============================================================================
constexpr int32_t TOKEN_BOS = 1;
constexpr int32_t TOKEN_EOS = 2;
constexpr int32_t MAX_NEW_TOKENS = 128;

// ============================================================================
// Fixed-Point Formats
// ============================================================================
constexpr int32_t NORM_FRAC_BITS = 16;
constexpr int32_t PROB_FRAC_BITS = 15;

// ============================================================================
// Hardware Alignment Requirements
// ============================================================================
constexpr size_t DMA_ALIGNMENT = 16u;
