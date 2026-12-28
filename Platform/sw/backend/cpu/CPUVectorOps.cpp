#include "backend/cpu/CPUVectorOps.hpp"

#include <stddef.h>

namespace CPUVectorOps
{

void embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out)
{
    for (size_t k = 0; k < weightRow.size(); ++k)
    {
        out[k] = sat16(requantize(weightRow[k], rq));
    }
}

void embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out)
{
    for (size_t k = 0; k < weightRow.size(); ++k)
    {
        out[k] = requantize(weightRow[k], rq);
    }
}

void rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    const size_t size = x.size();
    int64_t ss = 0;
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t xi = static_cast<int32_t>(x[i]);
        ss += xi * xi;
    }

    const uint64_t mean = (static_cast<uint64_t>(ss) << 16) / static_cast<uint64_t>(size) + static_cast<uint64_t>(eps);
    uint32_t rms = isqrt64(mean);
    if (rms == 0)
    {
        rms = 1;
    }

    const int64_t inv = (int64_t{1} << 46) / rms;
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t t = static_cast<int32_t>((static_cast<int64_t>(x[i]) * inv + (1 << 21)) >> 22);
        out[i] = sat8(requantize(t, weights.rq[i]));
    }
}

void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    const size_t size = x.size();
    uint32_t maxAbs = 0u;
    for (size_t i = 0; i < size; ++i)
    {
        const int64_t ax = (x[i] < 0) ? -static_cast<int64_t>(x[i]) : static_cast<int64_t>(x[i]);
        const uint32_t mag = static_cast<uint32_t>(ax);
        if (mag > maxAbs)
        {
            maxAbs = mag;
        }
    }

    int shift = 0;
    while ((maxAbs >> shift) > 32767u)
    {
        ++shift;
    }

    int64_t ss = 0;
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t xi = (shift > 0) ? (x[i] >> shift) : x[i];
        ss += static_cast<int64_t>(xi) * static_cast<int64_t>(xi);
    }

    const uint64_t epsTerm = (shift * 2 < 32) ? (static_cast<uint64_t>(eps) >> (shift * 2)) : 0ULL;
    const uint64_t mean = (static_cast<uint64_t>(ss) << 16) / static_cast<uint64_t>(size) + epsTerm;
    uint32_t rms = isqrt64(mean);
    if (rms == 0u)
    {
        rms = 1u;
    }

    const int64_t inv = (int64_t{1} << 46) / rms;
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t xi = (shift > 0) ? (x[i] >> shift) : x[i];
        const int32_t t = static_cast<int32_t>((static_cast<int64_t>(xi) * inv + (1 << 21)) >> 22);
        out[i] = sat8(requantize(t, weights.rq[i]));
    }
}

void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq, Span<int8_t> out)
{
    const size_t halfHead = static_cast<size_t>(headSize) / 2u;
    const Span<const int16_t> cosTable = cosSinRow.subspan(0u, halfHead);
    const Span<const int16_t> sinTable = cosSinRow.subspan(halfHead, halfHead);
    const size_t headDim = static_cast<size_t>(headSize);

    for (size_t i = 0; i < in.size(); i += 2u)
    {
        const size_t f = (i % headDim) / 2u;
        const int32_t a = in[i];
        const int32_t b = in[i + 1u];
        out[i] = sat8(requantize(a * cosTable[f] - b * sinTable[f], rq));
        out[i + 1u] = sat8(requantize(a * sinTable[f] + b * cosTable[f], rq));
    }
}

void swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq, Span<int8_t> out)
{
    for (size_t i = 0; i < h1.size(); ++i)
    {
        const size_t lutIdx = static_cast<size_t>(static_cast<int32_t>(h1[i]) + 128);
        out[i] = sat8(requantize(static_cast<int32_t>(siluLut[lutIdx]) * static_cast<int32_t>(h3[i]), rq));
    }
}

int swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                Span<int32_t> tmp32, Span<int8_t> out)
{
    constexpr int HP_DYN_FRAC = 12;
    const size_t size = h1.size();
    uint32_t maxAbs = 0u;

    for (size_t i = 0; i < size; ++i)
    {
        const uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(h1[i]) + 32768);
        const size_t idx = static_cast<size_t>(u >> 8u);
        const int32_t frac = static_cast<int32_t>(u & 255u);
        const int32_t y0 = static_cast<int32_t>(siluLut257[idx]);
        const int32_t y1 = static_cast<int32_t>(siluLut257[idx + 1u]);
        const int32_t siluVal = y0 + (((y1 - y0) * frac + 128) >> 8);
        const int32_t prod = siluVal * static_cast<int32_t>(h3[i]);
        const int32_t v = requantize(prod, rq);
        tmp32[i] = v;
        const int64_t av = (v < 0) ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
        const uint32_t mag = static_cast<uint32_t>(av);
        if (mag > maxAbs)
        {
            maxAbs = mag;
        }
    }

    int shiftOut = 0;
    while ((maxAbs >> shiftOut) > 127u && shiftOut < 24)
    {
        ++shiftOut;
    }

    if (shiftOut == 0)
    {
        for (size_t i = 0; i < size; ++i)
        {
            out[i] = sat8(tmp32[i]);
        }
    }
    else
    {
        const int32_t half = int32_t{1} << (shiftOut - 1);
        for (size_t i = 0; i < size; ++i)
        {
            const int32_t rounded = (tmp32[i] + half) >> shiftOut;
            out[i] = sat8(rounded);
        }
    }

    return HP_DYN_FRAC - shiftOut;
}

void requantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out)
{
    for (size_t i = 0; i < acc.size(); ++i)
    {
        out[i] = sat8(requantize(acc[i], rq));
    }
}

void softmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table)
{
    const size_t size = scores.size();
    if (size == 0u)
    {
        return;
    }

    int32_t maxVal = scores[0];
    for (size_t i = 1u; i < size; ++i)
    {
        if (scores[i] > maxVal)
        {
            maxVal = scores[i];
        }
    }

    int32_t sum = 0;
    const int32_t tableSize = static_cast<int32_t>(table.exp.size());
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t idx = requantize(maxVal - scores[i], scoreRq);
        scores[i] = idx < tableSize ? table.exp[static_cast<size_t>(idx)] : 0;
        sum += scores[i];
    }

    const int64_t inv = (int64_t{1} << 47) / sum;
    for (size_t i = 0; i < size; ++i)
    {
        scores[i] = static_cast<int32_t>((static_cast<int64_t>(scores[i]) * inv + (int64_t{1} << 31)) >> 32);
    }
}

int argmax(Span<const int32_t> values)
{
    if (values.empty())
    {
        return 0;
    }

    size_t bestIdx = 0u;
    int32_t bestVal = values[0];
    for (size_t i = 1u; i < values.size(); ++i)
    {
        if (values[i] > bestVal)
        {
            bestVal = values[i];
            bestIdx = i;
        }
    }
    return static_cast<int>(bestIdx);
}

} // namespace CPUVectorOps
