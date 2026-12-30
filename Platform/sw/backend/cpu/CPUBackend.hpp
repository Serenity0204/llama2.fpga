#pragma once

#include <stdint.h>

#include "backend/ComputeBackendInterface.hpp"

// ============================================================================
// CPUBackend
// ============================================================================
// Scalar integer CPU implementation of ComputeBackendInterface.
class CPUBackend : public ComputeBackendInterface
{
public:
    const char* name() const override;

    void embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out) override;
    void embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out) override;
    void rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out) override;
    void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out) override;
    void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq,
                    Span<int8_t> out) override;
    void swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq,
                Span<int8_t> out) override;
    int swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                    Span<int32_t> tmp32, Span<int8_t> out) override;
    void requantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out) override;
    void softmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table) override;
    int argmax(Span<const int32_t> values) override;

    void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out) override;
    void gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out) override;
    void gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut) override;
    void gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut) override;
    void gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out) override;
    int gemvArgmax(const QuantMatrix& w, Span<const int8_t> x) override;

    void gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out) override;
    void gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out) override;
    void gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut) override;
    void gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut) override;
    void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out) override;
};
