#pragma once

#include <stdint.h>

#include "common/FixedPoint.hpp"
#include "common/Span.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// CPUVectorOps
// ============================================================================
// Scalar integer vector operations, bit-exact with legacy llama2/cpu/kernels.cc.
namespace CPUVectorOps
{

void embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out);
void embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out);
void rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out);
void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out);
void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq, Span<int8_t> out);
void swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq, Span<int8_t> out);
int swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                Span<int32_t> tmp32, Span<int8_t> out);
void requantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out);
void softmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table);
int argmax(Span<const int32_t> values);

} // namespace CPUVectorOps
