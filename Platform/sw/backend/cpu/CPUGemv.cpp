#include "backend/cpu/CPUGemv.hpp"

#include "common/FixedPoint.hpp"

namespace CPUGemv
{

    int32_t rowDot(const QuantMatrix& w, int row, Span<const int8_t> x)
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

    void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out)
    {
        for (int r = 0; r < w.rows; ++r)
        {
            const int32_t v = requantize(rowDot(w, r, x), w.rowRequant(r));
            out[static_cast<size_t>(r)] = sat8(v);
        }
    }

    void gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out)
    {
        for (int r = 0; r < w.rows; ++r)
        {
            const int32_t v = requantize(rowDot(w, r, x), w.rowRequant(r));
            out[static_cast<size_t>(r)] = sat16(v);
        }
    }

    void gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut)
    {
        for (int r = 0; r < w.rows; ++r)
        {
            const size_t idx = static_cast<size_t>(r);
            const int32_t v = requantize(rowDot(w, r, x), w.rowRequant(r));
            accOut[idx] = sat16(static_cast<int32_t>(accOut[idx]) + v);
        }
    }

    void gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut)
    {
        for (int r = 0; r < w.rows; ++r)
        {
            const size_t idx = static_cast<size_t>(r);
            const int32_t v = requantize(rowDot(w, r, x), w.rowRequant(r));
            accOut[idx] = sat32(static_cast<int64_t>(accOut[idx]) + static_cast<int64_t>(v));
        }
    }

    void gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out)
    {
        for (int r = 0; r < w.rows; ++r)
        {
            out[static_cast<size_t>(r)] = requantize(rowDot(w, r, x), w.rowRequant(r));
        }
    }

    int gemvArgmax(const QuantMatrix& w, Span<const int8_t> x)
    {
        int bestRow = 0;
        int32_t bestVal = 0;
        for (int r = 0; r < w.rows; ++r)
        {
            const int32_t v = requantize(rowDot(w, r, x), w.rowRequant(r));
            if (r == 0 || v > bestVal)
            {
                bestVal = v;
                bestRow = r;
            }
        }
        return bestRow;
    }

} // namespace CPUGemv
