#pragma once

#include <stdint.h>

#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// ComputeBackendInterface
// ============================================================================
// Hardware-agnostic compute backend interface explicitly separating
// multi-token GEMM (prefill) and single-vector GEMV (decode).
class ComputeBackendInterface
{
public:
    virtual ~ComputeBackendInterface() = default;

    virtual const char* name() const = 0;

    // Elementwise / reduction vector operations
    virtual void embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out) = 0;
    virtual void embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out) = 0;
    virtual void rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out) = 0;
    virtual void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out) = 0;
    virtual void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq,
                            Span<int8_t> out) = 0;
    virtual void swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq,
                        Span<int8_t> out) = 0;
    virtual int swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                            Span<int32_t> tmp32, Span<int8_t> out) = 0;
    virtual void requantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out) = 0;
    virtual void softmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table) = 0;
    virtual int argmax(Span<const int32_t> values) = 0;

    // Decode GEMV: single vector x[cols] -> single vector out[rows]
    virtual void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out) = 0;
    virtual void gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out) = 0;
    virtual void gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut) = 0;
    virtual void gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut) = 0;
    virtual void gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out) = 0;
    virtual int gemvArgmax(const QuantMatrix& w, Span<const int8_t> x) = 0;

    // Prefill GEMM: matrix x[numTokens, cols] -> matrix out[numTokens, rows]
    virtual void gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out) = 0;
    virtual void gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out) = 0;
    virtual void gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut) = 0;
    virtual void gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut) = 0;
    virtual void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out) = 0;
};
