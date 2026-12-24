#pragma once

#include <stdint.h>

#include "backend/cpu/CPUBackend.hpp"
#include "common/AlignedBuffer.hpp"

// ============================================================================
// NPUBackend
// ============================================================================
// NPU v5 accelerated compute backend. Inherits scalar vector/elementwise ops
// from CPUBackend and accelerates linear GEMV/GEMM ops via NPUDriver.
// Falls back cleanly to CPUBackend for any shape unsupported by hardware.
class NPUBackend : public CPUBackend
{
public:
    NPUBackend();

    const char* name() const override;

    void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out) override;
    void gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out) override;
    void gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut) override;
    void gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out) override;
    int gemvArgmax(const QuantMatrix& w, Span<const int8_t> x) override;

    void gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out) override;
    void gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out) override;
    void gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut) override;
    void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out) override;

private:
    bool canAccelerateLinear(const QuantMatrix& w) const;
    int chooseChunkSize(const QuantMatrix& w, Epilogue epi, int maxTokens) const;
    bool ensureByteScratch(AlignedBuffer<uint8_t>& buf, size_t bytes);
    bool ensureInt32Scratch(AlignedBuffer<int32_t>& buf, size_t count);

    bool runGemmChunkOut(const QuantMatrix& w, MatrixView<const int8_t> x, size_t t0, int n, Epilogue epi,
                         size_t elemSize, uint8_t* outBase, size_t outRowStrideBytes);

    AlignedBuffer<uint8_t> inScratch;
    AlignedBuffer<uint8_t> outScratch;
    AlignedBuffer<int32_t> out32Scratch;
};
