#pragma once

#include <stdint.h>

#include "common/Span.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// CPUGemv
// ============================================================================
// Scalar integer decode GEMV kernels supporting int8, int6, and group-scaled int4
// QuantMatrix formats.
namespace CPUGemv
{

    int32_t rowDot(const QuantMatrix& w, int row, Span<const int8_t> x);

    void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out);
    void gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out);
    void gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut);
    void gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut);
    void gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out);
    int gemvArgmax(const QuantMatrix& w, Span<const int8_t> x);

} // namespace CPUGemv
