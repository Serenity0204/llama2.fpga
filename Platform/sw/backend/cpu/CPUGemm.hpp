#pragma once

#include <stdint.h>

#include "common/MatrixView.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// CPUGemm
// ============================================================================
// Multi-token prefill GEMM kernels iterating weight rows outer and tokens
// inner to maximize weight reuse across tokens in cache.
// Bit-exact with CPUGemv applied independently to each token row.
namespace CPUGemm
{

    void gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out);
    void gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out);
    void gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut);
    void gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut);
    void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out);

} // namespace CPUGemm
