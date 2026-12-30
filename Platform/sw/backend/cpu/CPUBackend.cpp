#include "backend/cpu/CPUBackend.hpp"

#include "backend/cpu/CPUGemm.hpp"
#include "backend/cpu/CPUGemv.hpp"
#include "backend/cpu/CPUVectorOps.hpp"
#include "profiling/ScopedProfile.hpp"

const char* CPUBackend::name() const
{
    return "cpu";
}

void CPUBackend::embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out)
{
    CPUVectorOps::embed(weightRow, rq, out);
}

void CPUBackend::embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out)
{
    CPUVectorOps::embed32(weightRow, rq, out);
}

void CPUBackend::rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    CPUVectorOps::rmsNorm(x, weights, eps, out);
}

void CPUBackend::rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    CPUVectorOps::rmsNorm32(x, weights, eps, out);
}

void CPUBackend::ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq,
                            Span<int8_t> out)
{
    CPUVectorOps::ropeRotate(in, cosSinRow, headSize, rq, out);
}

void CPUBackend::swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq,
                        Span<int8_t> out)
{
    CPUVectorOps::swiglu(h1, h3, siluLut, rq, out);
}

int CPUBackend::swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                            Span<int32_t> tmp32, Span<int8_t> out)
{
    return CPUVectorOps::swiglu16Dyn(h1, h3, siluLut257, rq, tmp32, out);
}

void CPUBackend::requantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out)
{
    CPUVectorOps::requantizeAll(acc, rq, out);
}

void CPUBackend::softmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table)
{
    CPUVectorOps::softmax(scores, scoreRq, table);
}

int CPUBackend::argmax(Span<const int32_t> values)
{
    return CPUVectorOps::argmax(values);
}

void CPUBackend::gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out)
{
    ScopedProfile profile(ProfileOp::Gemv);
    CPUGemv::gemvOut8(w, x, out);
}

void CPUBackend::gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out)
{
    ScopedProfile profile(ProfileOp::Gemv);
    CPUGemv::gemvOut16(w, x, out);
}

void CPUBackend::gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemv);
    CPUGemv::gemvResidual(w, x, accOut);
}

void CPUBackend::gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemv);
    CPUGemv::gemvResidual32(w, x, accOut);
}

void CPUBackend::gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out)
{
    ScopedProfile profile(ProfileOp::Gemv);
    CPUGemv::gemvOut32(w, x, out);
}

int CPUBackend::gemvArgmax(const QuantMatrix& w, Span<const int8_t> x)
{
    ScopedProfile profile(ProfileOp::Gemv);
    return CPUGemv::gemvArgmax(w, x);
}

void CPUBackend::gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out)
{
    ScopedProfile profile(ProfileOp::Gemm);
    CPUGemm::gemmOut8(w, x, out);
}

void CPUBackend::gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out)
{
    ScopedProfile profile(ProfileOp::Gemm);
    CPUGemm::gemmOut16(w, x, out);
}

void CPUBackend::gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemm);
    CPUGemm::gemmResidual(w, x, accOut);
}

void CPUBackend::gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemm);
    CPUGemm::gemmResidual32(w, x, accOut);
}

void CPUBackend::gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out)
{
    ScopedProfile profile(ProfileOp::Gemm);
    CPUGemm::gemmOut32(w, x, out);
}
