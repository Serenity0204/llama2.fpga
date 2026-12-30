#include "backend/cpu/CPUGemm.hpp"

#include "backend/cpu/CPUGemv.hpp"
#include "common/FixedPoint.hpp"

namespace CPUGemm
{

    void gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out)
    {
        const size_t numTokens = x.rows();
        for (int r = 0; r < w.rows; ++r)
        {
            const Requant rq = w.rowRequant(r);
            const size_t col = static_cast<size_t>(r);
            for (size_t t = 0; t < numTokens; ++t)
            {
                const int32_t v = requantize(CPUGemv::rowDot(w, r, x[t]), rq);
                out[t][col] = sat8(v);
            }
        }
    }

    void gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out)
    {
        const size_t numTokens = x.rows();
        for (int r = 0; r < w.rows; ++r)
        {
            const Requant rq = w.rowRequant(r);
            const size_t col = static_cast<size_t>(r);
            for (size_t t = 0; t < numTokens; ++t)
            {
                const int32_t v = requantize(CPUGemv::rowDot(w, r, x[t]), rq);
                out[t][col] = sat16(v);
            }
        }
    }

    void gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut)
    {
        const size_t numTokens = x.rows();
        for (int r = 0; r < w.rows; ++r)
        {
            const Requant rq = w.rowRequant(r);
            const size_t col = static_cast<size_t>(r);
            for (size_t t = 0; t < numTokens; ++t)
            {
                const int32_t v = requantize(CPUGemv::rowDot(w, r, x[t]), rq);
                accOut[t][col] = sat16(static_cast<int32_t>(accOut[t][col]) + v);
            }
        }
    }

    void gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut)
    {
        const size_t numTokens = x.rows();
        for (int r = 0; r < w.rows; ++r)
        {
            const Requant rq = w.rowRequant(r);
            const size_t col = static_cast<size_t>(r);
            for (size_t t = 0; t < numTokens; ++t)
            {
                const int32_t v = requantize(CPUGemv::rowDot(w, r, x[t]), rq);
                accOut[t][col] = sat32(static_cast<int64_t>(accOut[t][col]) + static_cast<int64_t>(v));
            }
        }
    }

    void gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out)
    {
        const size_t numTokens = x.rows();
        for (int r = 0; r < w.rows; ++r)
        {
            const Requant rq = w.rowRequant(r);
            const size_t col = static_cast<size_t>(r);
            for (size_t t = 0; t < numTokens; ++t)
            {
                out[t][col] = requantize(CPUGemv::rowDot(w, r, x[t]), rq);
            }
        }
    }

} // namespace CPUGemm
