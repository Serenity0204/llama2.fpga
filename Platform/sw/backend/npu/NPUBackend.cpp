#include "backend/npu/NPUBackend.hpp"

#include <string.h>

#include "backend/cpu/CPUGemv.hpp"
#include "common/FixedPoint.hpp"
#include "common/Types.hpp"
#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

constexpr int NPU_MAX_ROWS = 65535;
// Multiple of 4 so int32 row-tiled output offsets remain 16-byte aligned.
constexpr int NPU_ROW_TILE = 65532;

bool isAligned16(const void* ptr)
{
    return (reinterpret_cast<uintptr_t>(ptr) & (DMA_ALIGNMENT - 1u)) == 0u;
}

QuantMatrix sliceRows(const QuantMatrix& w, int rowStart, int numRows)
{
    QuantMatrix sub = w;
    sub.rows = numRows;
    sub.data = w.data.subspan(static_cast<size_t>(rowStart) * static_cast<size_t>(w.recordBytes),
                              static_cast<size_t>(numRows) * static_cast<size_t>(w.recordBytes));
    return sub;
}

} // namespace

NPUBackend::NPUBackend() = default;

const char* NPUBackend::name() const
{
    return "npu";
}

bool NPUBackend::canAccelerateLinear(const QuantMatrix& w) const
{
    if (w.cols < 32 || w.cols > 2048 || (w.cols % 32) != 0)
    {
        return false;
    }
    if (w.rows < 1)
    {
        return false;
    }
    if (w.wbits != 8 && !(w.wbits == 4 && w.gshift >= 5 && w.gshift <= 7))
    {
        return false;
    }
    if (w.data.empty() || !isAligned16(w.data.data()))
    {
        return false;
    }
    return true;
}

int NPUBackend::chooseChunkSize(const QuantMatrix& w, Epilogue epi, int maxTokens) const
{
    const size_t actLimit = static_cast<size_t>(NPUDriver::NPU_MAX_ACT_BYTES);
    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);

    size_t outStride = 0u;
    if (epi == Epilogue::Out8)
    {
        outStride = alignUp(static_cast<size_t>(w.rows), DMA_ALIGNMENT);
    }
    else if (epi == Epilogue::Out16 || epi == Epilogue::Residual)
    {
        outStride = alignUp(static_cast<size_t>(w.rows) * sizeof(int16_t), DMA_ALIGNMENT);
    }

    int limit = NPUDriver::NPU_MAX_NVEC;
    if (maxTokens < limit) limit = maxTokens;

    for (int n = limit; n >= 1; --n)
    {
        const size_t xTotal = static_cast<size_t>(n) * xStride;
        const size_t needed =
            (epi == Epilogue::Out32)
                ? xTotal
                : (epi == Epilogue::Argmax ? (xTotal + DMA_ALIGNMENT) : (xTotal + static_cast<size_t>(n) * outStride));
        if (needed <= actLimit)
        {
            return n;
        }
    }
    return 0;
}

bool NPUBackend::ensureByteScratch(AlignedBuffer<uint8_t>& buf, size_t bytes)
{
    if (buf.size() >= bytes)
    {
        return true;
    }
    return buf.resize(bytes);
}

bool NPUBackend::ensureInt32Scratch(AlignedBuffer<int32_t>& buf, size_t count)
{
    if (buf.size() >= count)
    {
        return true;
    }
    return buf.resize(count);
}

bool NPUBackend::runGemmChunkOut(const QuantMatrix& w, MatrixView<const int8_t> x, size_t t0, int n, Epilogue epi,
                                 size_t elemSize, uint8_t* outBase, size_t outRowStrideBytes)
{
    const size_t xBytes = static_cast<size_t>(w.cols);
    const size_t xStride = alignUp(xBytes, DMA_ALIGNMENT);
    const size_t outBytes = static_cast<size_t>(w.rows) * elemSize;
    const size_t outStride = alignUp(outBytes, DMA_ALIGNMENT);
    const uint16_t outAct = static_cast<uint16_t>(static_cast<size_t>(n) * xStride);

    // Load n input vectors into act_sram[j * xStride].
    for (int j = 0; j < n; ++j)
    {
        const Span<const int8_t> xRow = x[t0 + static_cast<size_t>(j)];
        const void* srcPtr = xRow.data();
        if (!isAligned16(srcPtr))
        {
            if (!this->ensureByteScratch(this->inScratch, xStride))
            {
                return false;
            }
            memcpy(this->inScratch.data(), xRow.data(), xBytes);
            srcPtr = this->inScratch.data();
        }
        CacheOps::cleanRange(srcPtr, xStride);
        const NPUResult ldRes = NPUDriver::dmaLoad(static_cast<uint16_t>(static_cast<size_t>(j) * xStride), srcPtr,
                                                   static_cast<uint16_t>(xStride));
        if (!ldRes.ok())
        {
            return false;
        }
    }

    // For Residual, load the n existing accumulator vectors into outAct[j * outStride].
    if (epi == Epilogue::Residual)
    {
        for (int j = 0; j < n; ++j)
        {
            const uint8_t* dstRow = outBase + (t0 + static_cast<size_t>(j)) * outRowStrideBytes;
            const void* srcPtr = dstRow;
            if (!isAligned16(srcPtr))
            {
                if (!this->ensureByteScratch(this->outScratch, outStride))
                {
                    return false;
                }
                memcpy(this->outScratch.data(), dstRow, outBytes);
                srcPtr = this->outScratch.data();
            }
            CacheOps::cleanRange(srcPtr, outStride);
            const NPUResult ldRes =
                NPUDriver::dmaLoad(static_cast<uint16_t>(outAct + static_cast<size_t>(j) * outStride), srcPtr,
                                   static_cast<uint16_t>(outStride));
            if (!ldRes.ok())
            {
                return false;
            }
        }
    }

    NPUDriver::LinearCmd cmd = {};
    cmd.matrix = &w;
    cmd.xAct = 0u;
    cmd.xStride = static_cast<uint16_t>(xStride);
    cmd.numVecs = n;
    cmd.epilogue = epi;
    cmd.outAct = outAct;
    cmd.outStride = static_cast<uint16_t>(outStride);
    cmd.ddrOut = nullptr;

    const NPUResult runRes = NPUDriver::linear(cmd);
    if (!runRes.ok())
    {
        return false;
    }

    // Store n output vectors back to DDR.
    for (int j = 0; j < n; ++j)
    {
        uint8_t* dstRow = outBase + (t0 + static_cast<size_t>(j)) * outRowStrideBytes;
        const bool directStore = isAligned16(dstRow) && ((outBytes == outStride) || (outRowStrideBytes >= outStride));
        if (directStore)
        {
            CacheOps::cleanRange(dstRow, outStride);
            const NPUResult stRes =
                NPUDriver::dmaStore(dstRow, static_cast<uint16_t>(outAct + static_cast<size_t>(j) * outStride),
                                    static_cast<uint16_t>(outStride));
            if (!stRes.ok())
            {
                return false;
            }
            CacheOps::invalidateRange(dstRow, outStride);
        }
        else
        {
            if (!this->ensureByteScratch(this->outScratch, outStride))
            {
                return false;
            }
            CacheOps::cleanRange(this->outScratch.data(), outStride);
            const NPUResult stRes = NPUDriver::dmaStore(
                this->outScratch.data(), static_cast<uint16_t>(outAct + static_cast<size_t>(j) * outStride),
                static_cast<uint16_t>(outStride));
            if (!stRes.ok())
            {
                return false;
            }
            CacheOps::invalidateRange(this->outScratch.data(), outStride);
            memcpy(dstRow, this->outScratch.data(), outBytes);
        }
    }

    return true;
}

void NPUBackend::gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out)
{
    if (!this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || this->chooseChunkSize(w, Epilogue::Out8, 1) < 1)
    {
        CPUBackend::gemvOut8(w, x, out);
        return;
    }

    ScopedProfile profile(ProfileOp::Gemv);
    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows);
    const size_t outStride = alignUp(outBytes, DMA_ALIGNMENT);
    const bool directStore = isAligned16(out.data()) && (outStride == alignUp(outBytes, DMA_ALIGNMENT));

    // For single-vector outputs, only store directly if caller buffer is aligned
    // and is backed by at least outStride bytes (which AlignedBuffer guarantees).
    // When w.rows is not a multiple of 16 and out.data() may be a subspan, route
    // through outScratch to avoid overwriting adjacent bytes.
    if (directStore && ((outBytes % DMA_ALIGNMENT) == 0u))
    {
        if (this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Out8, sizeof(int8_t),
                                  reinterpret_cast<uint8_t*>(out.data()), outStride))
        {
            return;
        }
    }
    else if (this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Out8, sizeof(int8_t),
                                   reinterpret_cast<uint8_t*>(out.data()), outBytes))
    {
        return;
    }

    CPUBackend::gemvOut8(w, x, out);
}

void NPUBackend::gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out)
{
    if (!this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || this->chooseChunkSize(w, Epilogue::Out16, 1) < 1)
    {
        CPUBackend::gemvOut16(w, x, out);
        return;
    }

    ScopedProfile profile(ProfileOp::Gemv);
    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int16_t);
    if (this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Out16, sizeof(int16_t), reinterpret_cast<uint8_t*>(out.data()),
                              outBytes))
    {
        return;
    }

    CPUBackend::gemvOut16(w, x, out);
}

void NPUBackend::gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut)
{
    if (!this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || this->chooseChunkSize(w, Epilogue::Residual, 1) < 1)
    {
        CPUBackend::gemvResidual(w, x, accOut);
        return;
    }

    ScopedProfile profile(ProfileOp::Gemv);
    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int16_t);
    if (this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Residual, sizeof(int16_t),
                              reinterpret_cast<uint8_t*>(accOut.data()), outBytes))
    {
        return;
    }

    CPUBackend::gemvResidual(w, x, accOut);
}

void NPUBackend::gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out)
{
    if (!this->canAccelerateLinear(w) || this->chooseChunkSize(w, Epilogue::Out32, 1) < 1)
    {
        CPUBackend::gemvOut32(w, x, out);
        return;
    }

    if (w.rows > NPU_MAX_ROWS)
    {
        for (int r0 = 0; r0 < w.rows; r0 += NPU_ROW_TILE)
        {
            const int sliceCount = (w.rows - r0) < NPU_ROW_TILE ? (w.rows - r0) : NPU_ROW_TILE;
            const QuantMatrix sub = sliceRows(w, r0, sliceCount);
            this->gemvOut32(sub, x, out.subspan(static_cast<size_t>(r0), static_cast<size_t>(sliceCount)));
        }
        return;
    }

    ScopedProfile profile(ProfileOp::Gemv);
    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);
    const void* srcPtr = x.data();
    if (!isAligned16(srcPtr))
    {
        if (!this->ensureByteScratch(this->inScratch, xStride))
        {
            CPUBackend::gemvOut32(w, x, out);
            return;
        }
        memcpy(this->inScratch.data(), x.data(), static_cast<size_t>(w.cols));
        srcPtr = this->inScratch.data();
    }

    CacheOps::cleanRange(srcPtr, xStride);
    if (!NPUDriver::dmaLoad(0u, srcPtr, static_cast<uint16_t>(xStride)).ok())
    {
        CPUBackend::gemvOut32(w, x, out);
        return;
    }

    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int32_t);
    int32_t* dstPtr = out.data();
    const bool useScratch = !isAligned16(dstPtr);
    if (useScratch)
    {
        if (!this->ensureInt32Scratch(this->out32Scratch, static_cast<size_t>(w.rows)))
        {
            CPUBackend::gemvOut32(w, x, out);
            return;
        }
        dstPtr = this->out32Scratch.data();
    }

    CacheOps::cleanRange(dstPtr, outBytes);

    NPUDriver::LinearCmd cmd = {};
    cmd.matrix = &w;
    cmd.xAct = 0u;
    cmd.xStride = static_cast<uint16_t>(xStride);
    cmd.numVecs = 1;
    cmd.epilogue = Epilogue::Out32;
    cmd.outAct = 0u;
    cmd.outStride = 0u;
    cmd.ddrOut = dstPtr;

    if (!NPUDriver::linear(cmd).ok())
    {
        CPUBackend::gemvOut32(w, x, out);
        return;
    }

    CacheOps::invalidateRange(dstPtr, outBytes);
    if (useScratch)
    {
        memcpy(out.data(), dstPtr, outBytes);
    }
}

int NPUBackend::gemvArgmax(const QuantMatrix& w, Span<const int8_t> x)
{
    if (!this->canAccelerateLinear(w) || this->chooseChunkSize(w, Epilogue::Argmax, 1) < 1)
    {
        return CPUBackend::gemvArgmax(w, x);
    }

    if (w.rows > NPU_MAX_ROWS)
    {
        int bestRow = 0;
        int32_t bestVal = 0;
        for (int r0 = 0; r0 < w.rows; r0 += NPU_MAX_ROWS)
        {
            const int sliceCount = (w.rows - r0) < NPU_MAX_ROWS ? (w.rows - r0) : NPU_MAX_ROWS;
            const QuantMatrix sub = sliceRows(w, r0, sliceCount);
            const int bestLocal = this->gemvArgmax(sub, x);
            const QuantMatrix singleRow = sliceRows(w, r0 + bestLocal, 1);
            int32_t val = 0;
            CPUGemv::gemvOut32(singleRow, x, Span<int32_t>(&val, 1u));
            if (r0 == 0 || val > bestVal)
            {
                bestVal = val;
                bestRow = r0 + bestLocal;
            }
        }
        return bestRow;
    }

    ScopedProfile profile(ProfileOp::Gemv);
    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);
    const void* srcPtr = x.data();
    if (!isAligned16(srcPtr))
    {
        if (!this->ensureByteScratch(this->inScratch, xStride))
        {
            return CPUBackend::gemvArgmax(w, x);
        }
        memcpy(this->inScratch.data(), x.data(), static_cast<size_t>(w.cols));
        srcPtr = this->inScratch.data();
    }

    CacheOps::cleanRange(srcPtr, xStride);
    if (!NPUDriver::dmaLoad(0u, srcPtr, static_cast<uint16_t>(xStride)).ok())
    {
        return CPUBackend::gemvArgmax(w, x);
    }

    NPUDriver::LinearCmd cmd = {};
    cmd.matrix = &w;
    cmd.xAct = 0u;
    cmd.xStride = static_cast<uint16_t>(xStride);
    cmd.numVecs = 1;
    cmd.epilogue = Epilogue::Argmax;
    cmd.outAct = static_cast<uint16_t>(xStride);
    cmd.outStride = 0u;
    cmd.ddrOut = nullptr;

    const NPUResult res = NPUDriver::linear(cmd);
    if (!res.ok())
    {
        return CPUBackend::gemvArgmax(w, x);
    }
    return static_cast<int>(res.value);
}

void NPUBackend::gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out)
{
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->chooseChunkSize(w, Epilogue::Out8, numTokens);
    if (numTokens <= 0 || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        CPUBackend::gemmOut8(w, x, out);
        return;
    }

    ScopedProfile profile(ProfileOp::Gemm);
    const size_t rowStrideBytes = out.stride() * sizeof(int8_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(out.data());
    int t = 0;
    while (t < numTokens)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Out8, sizeof(int8_t), outBase,
                                   rowStrideBytes))
        {
            CPUBackend::gemmOut8(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                 out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void NPUBackend::gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out)
{
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->chooseChunkSize(w, Epilogue::Out16, numTokens);
    if (numTokens <= 0 || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        CPUBackend::gemmOut16(w, x, out);
        return;
    }

    ScopedProfile profile(ProfileOp::Gemm);
    const size_t rowStrideBytes = out.stride() * sizeof(int16_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(out.data());
    int t = 0;
    while (t < numTokens)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Out16, sizeof(int16_t), outBase,
                                   rowStrideBytes))
        {
            CPUBackend::gemmOut16(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                  out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void NPUBackend::gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut)
{
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->chooseChunkSize(w, Epilogue::Residual, numTokens);
    if (numTokens <= 0 || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        CPUBackend::gemmResidual(w, x, accOut);
        return;
    }

    ScopedProfile profile(ProfileOp::Gemm);
    const size_t rowStrideBytes = accOut.stride() * sizeof(int16_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(accOut.data());
    int t = 0;
    while (t < numTokens)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Residual, sizeof(int16_t), outBase,
                                   rowStrideBytes))
        {
            CPUBackend::gemmResidual(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                     accOut.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void NPUBackend::gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out)
{
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->chooseChunkSize(w, Epilogue::Out32, numTokens);
    if (numTokens <= 0 || !this->canAccelerateLinear(w) || chunkMax < 1)
    {
        CPUBackend::gemmOut32(w, x, out);
        return;
    }

    if (w.rows > NPU_MAX_ROWS)
    {
        for (int r0 = 0; r0 < w.rows; r0 += NPU_ROW_TILE)
        {
            const int sliceCount = (w.rows - r0) < NPU_ROW_TILE ? (w.rows - r0) : NPU_ROW_TILE;
            const QuantMatrix sub = sliceRows(w, r0, sliceCount);
            MatrixView<int32_t> outSlice(out.data() + static_cast<size_t>(r0), out.rows(),
                                         static_cast<size_t>(sliceCount), out.stride());
            this->gemmOut32(sub, x, outSlice);
        }
        return;
    }

    ScopedProfile profile(ProfileOp::Gemm);
    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);
    int t = 0;
    while (t < numTokens)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;

        // Load n input vectors into act_sram.
        bool loadOk = true;
        for (int j = 0; j < n; ++j)
        {
            const Span<const int8_t> xRow = x[static_cast<size_t>(t + j)];
            const void* srcPtr = xRow.data();
            if (!isAligned16(srcPtr))
            {
                if (!this->ensureByteScratch(this->inScratch, xStride))
                {
                    loadOk = false;
                    break;
                }
                memcpy(this->inScratch.data(), xRow.data(), static_cast<size_t>(w.cols));
                srcPtr = this->inScratch.data();
            }
            CacheOps::cleanRange(srcPtr, xStride);
            if (!NPUDriver::dmaLoad(static_cast<uint16_t>(static_cast<size_t>(j) * xStride), srcPtr,
                                    static_cast<uint16_t>(xStride))
                     .ok())
            {
                loadOk = false;
                break;
            }
        }

        if (!loadOk)
        {
            CPUBackend::gemmOut32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                  out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }

        const size_t totalElems = static_cast<size_t>(n) * static_cast<size_t>(w.rows);
        const size_t totalBytes = totalElems * sizeof(int32_t);
        const bool directSingle = (n == 1) && isAligned16(out[static_cast<size_t>(t)].data());
        int32_t* dstPtr = directSingle ? out[static_cast<size_t>(t)].data() : nullptr;

        if (!directSingle)
        {
            if (!this->ensureInt32Scratch(this->out32Scratch, totalElems))
            {
                CPUBackend::gemmOut32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                      out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
                return;
            }
            dstPtr = this->out32Scratch.data();
        }

        CacheOps::cleanRange(dstPtr, totalBytes);

        NPUDriver::LinearCmd cmd = {};
        cmd.matrix = &w;
        cmd.xAct = 0u;
        cmd.xStride = static_cast<uint16_t>(xStride);
        cmd.numVecs = n;
        cmd.epilogue = Epilogue::Out32;
        cmd.outAct = 0u;
        cmd.outStride = 0u;
        cmd.ddrOut = dstPtr;

        if (!NPUDriver::linear(cmd).ok())
        {
            CPUBackend::gemmOut32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                  out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }

        CacheOps::invalidateRange(dstPtr, totalBytes);

        if (!directSingle)
        {
            // Hardware Out32 layout is [row][vec]; transpose to [token][row].
            for (int r = 0; r < w.rows; ++r)
            {
                for (int j = 0; j < n; ++j)
                {
                    out[static_cast<size_t>(t + j)][static_cast<size_t>(r)] =
                        this->out32Scratch[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(j)];
                }
            }
        }

        t += n;
    }
}
