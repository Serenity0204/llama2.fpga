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
