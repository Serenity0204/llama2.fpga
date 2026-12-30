#pragma once

#include <stdint.h>

#include "backend/cpu/CPUBackend.hpp"
#include "common/AlignedBuffer.hpp"

// ============================================================================
// NPUBackend
// ============================================================================
// NPU v5/v6 accelerated compute backend. Accelerates linear GEMV/GEMM ops on
// v5/v6 and rmsNorm/rope/swiglu elementwise ops via vec_unit on v6.
// Falls back cleanly to CPUBackend for any shape unsupported by hardware.
class NPUBackend : public CPUBackend
{
public:
    NPUBackend();

    const char* name() const override;

    void rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out) override;
    void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out) override;
    void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq,
                    Span<int8_t> out) override;
    void swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq,
                Span<int8_t> out) override;
    int swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                    Span<int32_t> tmp32, Span<int8_t> out) override;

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
    void gemmResidual32Shifted(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut,
                               const int* shifts);
    void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out) override;

private:
    bool canAccelerateLinear(const QuantMatrix& w) const;
    int chooseChunkSize(const QuantMatrix& w, Epilogue epi, int maxTokens) const;
    bool ensureByteScratch(AlignedBuffer<uint8_t>& buf, size_t bytes);
    bool ensureInt32Scratch(AlignedBuffer<int32_t>& buf, size_t count);

    bool runGemmChunkOut(const QuantMatrix& w, MatrixView<const int8_t> x, size_t t0, int n, Epilogue epi,
                         size_t elemSize, uint8_t* outBase, size_t outRowStrideBytes, uint32_t res32Shifts = 0u,
                         uint8_t res32ShiftDirs = 0u);

    bool stageToAct(uint32_t actOffset, const void* src, size_t rawBytes, size_t alignedBytes);
    bool storeFromAct(void* dst, uint32_t actOffset, size_t rawBytes, size_t alignedBytes);

    AlignedBuffer<uint8_t> inScratch;
    AlignedBuffer<uint8_t> outScratch;
    AlignedBuffer<int32_t> out32Scratch;
};
