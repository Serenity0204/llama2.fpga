#include "backend/CPUKernels.hpp"

#include <stddef.h>

void cpuEmbed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out)
{
    for (size_t k = 0; k < weightRow.size(); ++k)
    {
        out[k] = sat16(requantize(weightRow[k], rq));
    }
}

void cpuEmbed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out)
{
    for (size_t k = 0; k < weightRow.size(); ++k)
    {
        out[k] = requantize(weightRow[k], rq);
    }
}

void cpuRmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    const size_t size = x.size();
    const int16_t* xp = x.data();
    const Requant* rqp = weights.rq.data();
    int8_t* outp = out.data();

    int64_t ss = 0;
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t xi = static_cast<int32_t>(xp[i]);
        ss += xi * xi;
    }

    const uint64_t mean =
        fastDivPow2OrRecipU64(static_cast<uint64_t>(ss) << 16, static_cast<uint32_t>(size)) +
        static_cast<uint64_t>(eps);
    uint32_t rms = isqrt64(mean);
    if (rms == 0)
    {
        rms = 1;
    }

    const int64_t inv = static_cast<int64_t>(fastRecip46(rms));
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t t = static_cast<int32_t>((static_cast<int64_t>(xp[i]) * inv + (1 << 21)) >> 22);
        outp[i] = sat8(requantize(t, rqp[i]));
    }
}

void cpuRmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    const size_t size = x.size();
    const int32_t* xp = x.data();
    const Requant* rqp = weights.rq.data();
    int8_t* outp = out.data();

    uint32_t maxAbs = 0u;
    for (size_t i = 0; i < size; ++i)
    {
        const uint32_t u = static_cast<uint32_t>(xp[i]);
        const uint32_t mask = static_cast<uint32_t>(xp[i] >> 31);
        const uint32_t mag = (u ^ mask) - mask;
        if (mag > maxAbs)
        {
            maxAbs = mag;
        }
    }

    const int shift = (maxAbs > 32767u) ? (17 - __builtin_clz(maxAbs)) : 0;

    int64_t ss = 0;
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t xi = (shift > 0) ? (xp[i] >> shift) : xp[i];
        ss += static_cast<int64_t>(xi) * static_cast<int64_t>(xi);
    }

    const uint64_t epsTerm = (shift * 2 < 32) ? (static_cast<uint64_t>(eps) >> (shift * 2)) : 0ULL;
    const uint64_t mean =
        fastDivPow2OrRecipU64(static_cast<uint64_t>(ss) << 16, static_cast<uint32_t>(size)) + epsTerm;
    uint32_t rms = isqrt64(mean);
    if (rms == 0u)
    {
        rms = 1u;
    }

    const int64_t inv = static_cast<int64_t>(fastRecip46(rms));
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t xi = (shift > 0) ? (xp[i] >> shift) : xp[i];
        const int32_t t = static_cast<int32_t>((static_cast<int64_t>(xi) * inv + (1 << 21)) >> 22);
        outp[i] = sat8(requantize(t, rqp[i]));
    }
}

void cpuRopeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq, Span<int8_t> out)
{
    const size_t halfHead = static_cast<size_t>(headSize) / 2u;
    const size_t headDim = static_cast<size_t>(headSize);
    const size_t n = in.size();
    const int16_t* inPtr = in.data();
    const int16_t* cosPtr = cosSinRow.data();
    const int16_t* sinPtr = cosSinRow.data() + halfHead;
    int8_t* outPtr = out.data();

    for (size_t base = 0u; base < n; base += headDim)
    {
        for (size_t f = 0u; f < halfHead; ++f)
        {
            const size_t i = base + 2u * f;
            const int32_t a = inPtr[i];
            const int32_t b = inPtr[i + 1u];
            const int32_t c = cosPtr[f];
            const int32_t s = sinPtr[f];
            outPtr[i] = sat8(requantize(a * c - b * s, rq));
            outPtr[i + 1u] = sat8(requantize(a * s + b * c, rq));
        }
    }
}

void cpuSwiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq, Span<int8_t> out)
{
    for (size_t i = 0; i < h1.size(); ++i)
    {
        const size_t lutIdx = static_cast<size_t>(static_cast<int32_t>(h1[i]) + 128);
        out[i] = sat8(requantize(static_cast<int32_t>(siluLut[lutIdx]) * static_cast<int32_t>(h3[i]), rq));
    }
}

int cpuSwiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                   Span<int32_t> tmp32, Span<int8_t> out)
{
    constexpr int HP_DYN_FRAC = 12;
    const size_t size = h1.size();
    const int16_t* h1p = h1.data();
    const int16_t* h3p = h3.data();
    const int16_t* lutp = siluLut257.data();
    int32_t* tmpp = tmp32.data();
    int8_t* outp = out.data();
    uint32_t maxAbs = 0u;

    for (size_t i = 0; i < size; ++i)
    {
        const uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(h1p[i]) + 32768);
        const size_t idx = static_cast<size_t>(u >> 8u);
        const int32_t frac = static_cast<int32_t>(u & 255u);
        const int32_t y0 = static_cast<int32_t>(lutp[idx]);
        const int32_t y1 = static_cast<int32_t>(lutp[idx + 1u]);
        const int32_t siluVal = y0 + (((y1 - y0) * frac + 128) >> 8);
        const int32_t prod = siluVal * static_cast<int32_t>(h3p[i]);
        const int32_t v = requantize(prod, rq);
        tmpp[i] = v;
        const uint32_t uv = static_cast<uint32_t>(v);
        const uint32_t mask = static_cast<uint32_t>(v >> 31);
        const uint32_t mag = (uv ^ mask) - mask;
        if (mag > maxAbs)
        {
            maxAbs = mag;
        }
    }

    int shiftOut = (maxAbs > 127u) ? (25 - __builtin_clz(maxAbs)) : 0;
    if (shiftOut > 24)
    {
        shiftOut = 24;
    }

    if (shiftOut == 0)
    {
        for (size_t i = 0; i < size; ++i)
        {
            outp[i] = sat8(tmpp[i]);
        }
    }
    else
    {
        const int32_t half = int32_t{1} << (shiftOut - 1);
        for (size_t i = 0; i < size; ++i)
        {
            const int32_t rounded = (tmpp[i] + half) >> shiftOut;
            outp[i] = sat8(rounded);
        }
    }

    return HP_DYN_FRAC - shiftOut;
}

void cpuRequantizeAll(Span<const int32_t> acc, Requant rq, Span<int8_t> out)
{
    for (size_t i = 0; i < acc.size(); ++i)
    {
        out[i] = sat8(requantize(acc[i], rq));
    }
}

void cpuSoftmax(Span<int32_t> scores, Requant scoreRq, const SoftmaxTable& table)
{
    const size_t size = scores.size();
    if (size == 0u)
    {
        return;
    }

    int32_t* scoresPtr = scores.data();
    int32_t maxVal = scoresPtr[0];
    for (size_t i = 1u; i < size; ++i)
    {
        if (scoresPtr[i] > maxVal)
        {
            maxVal = scoresPtr[i];
        }
    }

    int32_t sum = 0;
    const int32_t tableSize = static_cast<int32_t>(table.exp.size());
    const auto* expPtr = table.exp.data();
    for (size_t i = 0; i < size; ++i)
    {
        const int32_t idx = requantize(maxVal - scoresPtr[i], scoreRq);
        scoresPtr[i] = idx < tableSize ? expPtr[static_cast<size_t>(idx)] : 0;
        sum += scoresPtr[i];
    }

    const int64_t inv = (sum > 0) ? static_cast<int64_t>(fastRecip47(static_cast<uint32_t>(sum))) : 0;
    for (size_t i = 0; i < size; ++i)
    {
        scoresPtr[i] = static_cast<int32_t>((static_cast<int64_t>(scoresPtr[i]) * inv + (int64_t{1} << 31)) >> 32);
    }
}

int cpuArgmax(Span<const int32_t> values)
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

int32_t cpuRowDot(const QuantMatrix& w, int row, Span<const int8_t> x)
{
    const Span<const uint8_t> q = w.rowWeights(row);
    if (w.wbits == 8)
    {
        const Span<const int8_t> w8(reinterpret_cast<const int8_t*>(q.data()), static_cast<size_t>(w.cols));
        int32_t sum = 0;
        for (int k = 0; k < w.cols; ++k)
        {
            sum += static_cast<int32_t>(w8[static_cast<size_t>(k)]) * static_cast<int32_t>(x[static_cast<size_t>(k)]);
        }
        return sum;
    }

    if (w.wbits == 6)
    {
        int32_t sum = 0;
        for (int k = 0; k < w.cols; k += 4)
        {
            const size_t bIdx = static_cast<size_t>((k / 4) * 3);
            const uint32_t v = static_cast<uint32_t>(q[bIdx]) | (static_cast<uint32_t>(q[bIdx + 1u]) << 8u) |
                               (static_cast<uint32_t>(q[bIdx + 2u]) << 16u);
            const int32_t w0 = static_cast<int32_t>(v << 26u) >> 26;
            const int32_t w1 = static_cast<int32_t>(v << 20u) >> 26;
            const int32_t w2 = static_cast<int32_t>(v << 14u) >> 26;
            const int32_t w3 = static_cast<int32_t>(v << 8u) >> 26;
            const size_t xk = static_cast<size_t>(k);
            sum += w0 * static_cast<int32_t>(x[xk]) + w1 * static_cast<int32_t>(x[xk + 1u]) +
                   w2 * static_cast<int32_t>(x[xk + 2u]) + w3 * static_cast<int32_t>(x[xk + 3u]);
        }
        return sum;
    }

    const Span<const uint8_t> scales = w.rowScales(row);
    const int group = 1 << w.gshift;
    const int numGroups = w.cols >> w.gshift;
    int32_t acc = 0;
    for (int g = 0; g < numGroups; ++g)
    {
        int32_t sum = 0;
        const int kStart = g * group;
        const int kEnd = kStart + group;
        for (int k = kStart; k < kEnd; k += 2)
        {
            const uint8_t packed = q[static_cast<size_t>(k / 2)];
            const int32_t lo = static_cast<int8_t>(packed << 4) >> 4;
            const int32_t hi = static_cast<int8_t>(packed) >> 4;
            sum += lo * static_cast<int32_t>(x[static_cast<size_t>(k)]) +
                   hi * static_cast<int32_t>(x[static_cast<size_t>(k + 1)]);
        }
        acc += static_cast<int32_t>(scales[static_cast<size_t>(g)]) * sum;
    }
    return acc;
}

void cpuGemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out)
{
    for (int r = 0; r < w.rows; ++r)
    {
        out[static_cast<size_t>(r)] = sat8(requantize(cpuRowDot(w, r, x), w.rowRequant(r)));
    }
}

void cpuGemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out)
{
    for (int r = 0; r < w.rows; ++r)
    {
        out[static_cast<size_t>(r)] = sat16(requantize(cpuRowDot(w, r, x), w.rowRequant(r)));
    }
}

void cpuGemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut)
{
    for (int r = 0; r < w.rows; ++r)
    {
        const size_t idx = static_cast<size_t>(r);
        const int32_t v = requantize(cpuRowDot(w, r, x), w.rowRequant(r));
        accOut[idx] = sat16(static_cast<int32_t>(accOut[idx]) + v);
    }
}

void cpuGemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut)
{
    for (int r = 0; r < w.rows; ++r)
    {
        const size_t idx = static_cast<size_t>(r);
        const int32_t v = requantize(cpuRowDot(w, r, x), w.rowRequant(r));
        accOut[idx] = sat32(static_cast<int64_t>(accOut[idx]) + static_cast<int64_t>(v));
    }
}

void cpuGemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out)
{
    for (int r = 0; r < w.rows; ++r)
    {
        out[static_cast<size_t>(r)] = requantize(cpuRowDot(w, r, x), w.rowRequant(r));
    }
}

int cpuGemvArgmax(const QuantMatrix& w, Span<const int8_t> x)
{
    int bestRow = 0;
    int32_t bestVal = 0;
    for (int r = 0; r < w.rows; ++r)
    {
        const int32_t v = requantize(cpuRowDot(w, r, x), w.rowRequant(r));
        if (r == 0 || v > bestVal)
        {
            bestVal = v;
            bestRow = r;
        }
    }
    return bestRow;
}

void cpuGemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out)
{
    const size_t numTokens = x.rows();
    for (int r = 0; r < w.rows; ++r)
    {
        const Requant rq = w.rowRequant(r);
        const size_t col = static_cast<size_t>(r);
        for (size_t t = 0; t < numTokens; ++t)
        {
            out[t][col] = sat8(requantize(cpuRowDot(w, r, x[t]), rq));
        }
    }
}

void cpuGemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out)
{
    const size_t numTokens = x.rows();
    for (int r = 0; r < w.rows; ++r)
    {
        const Requant rq = w.rowRequant(r);
        const size_t col = static_cast<size_t>(r);
        for (size_t t = 0; t < numTokens; ++t)
        {
            out[t][col] = sat16(requantize(cpuRowDot(w, r, x[t]), rq));
        }
    }
}

void cpuGemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut)
{
    const size_t numTokens = x.rows();
    for (int r = 0; r < w.rows; ++r)
    {
        const Requant rq = w.rowRequant(r);
        const size_t col = static_cast<size_t>(r);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const int32_t v = requantize(cpuRowDot(w, r, x[t]), rq);
            accOut[t][col] = sat16(static_cast<int32_t>(accOut[t][col]) + v);
        }
    }
}

void cpuGemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut)
{
    const size_t numTokens = x.rows();
    for (int r = 0; r < w.rows; ++r)
    {
        const Requant rq = w.rowRequant(r);
        const size_t col = static_cast<size_t>(r);
        for (size_t t = 0; t < numTokens; ++t)
        {
            const int32_t v = requantize(cpuRowDot(w, r, x[t]), rq);
            accOut[t][col] = sat32(static_cast<int64_t>(accOut[t][col]) + static_cast<int64_t>(v));
        }
    }
}

void cpuGemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out)
{
    const size_t numTokens = x.rows();
    for (int r = 0; r < w.rows; ++r)
    {
        const Requant rq = w.rowRequant(r);
        const size_t col = static_cast<size_t>(r);
        for (size_t t = 0; t < numTokens; ++t)
        {
            out[t][col] = requantize(cpuRowDot(w, r, x[t]), rq);
        }
    }
}
