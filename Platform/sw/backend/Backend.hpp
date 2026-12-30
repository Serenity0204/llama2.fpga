#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "common/Types.hpp"
#include "model/ModelWeights.hpp"

// Concrete compute backend dispatching to NPU v8 when useNpu is true, else CPUKernels.
class Backend
{
public:
    Backend() = default;

    void setUseNpu(bool enable) { this->useNpu = enable; }
    bool usesNpu() const { return this->useNpu; }
    const char* name() const { return this->useNpu ? "npu" : "cpu"; }

    void embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out);
    void embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out);
    void rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out);
    void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out);
    void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq, Span<int8_t> out);
    void swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq, Span<int8_t> out);
    int swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                    Span<int32_t> tmp32, Span<int8_t> out);

    void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out);
    void gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out);
    void gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut);
    void gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut);
    void gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out);
    int gemvArgmax(const QuantMatrix& w, Span<const int8_t> x);

    void gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out);
    void gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out);
    void gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut);
    void gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut);
    void gemmResidual32Shifted(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut,
                               const int* shifts);
    void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out);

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

    bool useNpu = false;
    AlignedBuffer<uint8_t> inScratch;
    AlignedBuffer<uint8_t> outScratch;
    AlignedBuffer<int32_t> out32Scratch;
};
