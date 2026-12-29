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

    void rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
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

    void ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq, Span<int8_t> out)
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
