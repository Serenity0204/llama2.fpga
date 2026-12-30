#pragma once

#include <stdint.h>

#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "model/ModelWeights.hpp"

void cpuEmbed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out);
void cpuEmbed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out);
void cpuRmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out);
void cpuRmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out);
void cpuRopeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq, Span<int8_t> out);
void cpuSwiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq, Span<int8_t> out);
int cpuSwiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                   Span<int32_t> tmp32, Span<int8_t> out);
void cpuRequantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out);
void cpuSoftmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table);
int cpuArgmax(Span<const int32_t> values);

int32_t cpuRowDot(const QuantMatrix& w, int row, Span<const int8_t> x);
void cpuGemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out);
void cpuGemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out);
void cpuGemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut);
void cpuGemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut);
void cpuGemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out);
int cpuGemvArgmax(const QuantMatrix& w, Span<const int8_t> x);

void cpuGemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out);
void cpuGemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out);
void cpuGemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut);
void cpuGemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut);
void cpuGemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out);
