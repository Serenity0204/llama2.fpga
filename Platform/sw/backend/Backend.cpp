#include "backend/Backend.hpp"

#include <string.h>

#include "backend/CPUKernels.hpp"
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

    void addShiftedResidualMatrix(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut,
                                  const int* shifts)
    {
        const size_t n = x.rows();
        AlignedBuffer<int32_t> tmp(n * static_cast<size_t>(w.rows));
        MatrixView<int32_t> tmpView = tmp.asMatrix(n, static_cast<size_t>(w.rows));
        cpuGemmOut32(w, x, tmpView);
        for (size_t j = 0; j < n; ++j)
        {
            const int k = shifts[j];
            Span<int32_t> dst = accOut[j];
            Span<const int32_t> src = tmpView[j];
            for (int r = 0; r < w.rows; ++r)
            {
                int64_t d = static_cast<int64_t>(src[static_cast<size_t>(r)]);
                if (k > 0)
                {
                    d = (d + (int64_t{1} << (k - 1))) >> k;
                }
                else if (k < 0)
                {
                    d = d * (int64_t{1} << (-k));
                }
                dst[static_cast<size_t>(r)] = sat32(static_cast<int64_t>(dst[static_cast<size_t>(r)]) + d);
            }
        }
    }

} // namespace

void Backend::embed(Span<const int8_t> weightRow, Requant rq, Span<int16_t> out)
{
    cpuEmbed(weightRow, rq, out);
}

void Backend::embed32(Span<const int8_t> weightRow, Requant rq, Span<int32_t> out)
{
    cpuEmbed32(weightRow, rq, out);
}

bool Backend::canAccelerateLinear(const QuantMatrix& w) const
{
    if (w.cols < 32 || w.cols > 2048 || (w.cols % 32) != 0 || w.rows < 1)
    {
        return false;
    }
    if (w.wbits != 8 && w.wbits != 6 && !(w.wbits == 4 && w.gshift >= 5 && w.gshift <= 7))
    {
        return false;
    }
    return !w.data.empty() && isAligned16(w.data.data());
}

int Backend::chooseChunkSize(const QuantMatrix& w, Epilogue epi, int maxTokens) const
{
    const size_t actLimit = static_cast<size_t>(NPUDriver::actBytes());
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
    else if (epi == Epilogue::Residual32)
    {
        outStride = alignUp(static_cast<size_t>(w.rows) * sizeof(int32_t), DMA_ALIGNMENT);
    }

    int limit = NPUDriver::maxVectors();
    if (limit > NPUDriver::NPU_MAX_NVEC) limit = NPUDriver::NPU_MAX_NVEC;
    if (maxTokens < limit) limit = maxTokens;

    for (int n = limit; n >= 1; --n)
    {
        const size_t xTotal = static_cast<size_t>(n) * xStride;
        const size_t amBytes = (n > 4) ? (2u * DMA_ALIGNMENT) : DMA_ALIGNMENT;
        const size_t needed =
            (epi == Epilogue::Out32)
                ? xTotal
                : (epi == Epilogue::Argmax ? (xTotal + amBytes) : (xTotal + static_cast<size_t>(n) * outStride));
        if (needed <= actLimit)
        {
            return n;
        }
    }
    return 0;
}

bool Backend::ensureByteScratch(AlignedBuffer<uint8_t>& buf, size_t bytes)
{
    return buf.size() >= bytes || buf.resize(bytes);
}

bool Backend::ensureInt32Scratch(AlignedBuffer<int32_t>& buf, size_t count)
{
    return buf.size() >= count || buf.resize(count);
}

bool Backend::stageToAct(uint32_t actOffset, const void* src, size_t rawBytes, size_t alignedBytes)
{
    const void* ptr = src;
    if (!isAligned16(src) || rawBytes != alignedBytes)
    {
        if (!this->ensureByteScratch(this->inScratch, alignedBytes))
        {
            return false;
        }
        memcpy(this->inScratch.data(), src, rawBytes);
        if (alignedBytes > rawBytes)
        {
            memset(this->inScratch.data() + rawBytes, 0, alignedBytes - rawBytes);
        }
        ptr = this->inScratch.data();
    }
    CacheOps::cleanRange(ptr, alignedBytes);
    return NPUDriver::dmaLoad(actOffset, ptr, static_cast<uint16_t>(alignedBytes)).ok();
}

bool Backend::storeFromAct(void* dst, uint32_t actOffset, size_t rawBytes, size_t alignedBytes)
{
    if (isAligned16(dst) && rawBytes == alignedBytes)
    {
        CacheOps::cleanRange(dst, alignedBytes);
        if (!NPUDriver::dmaStore(dst, actOffset, static_cast<uint16_t>(alignedBytes)).ok())
        {
            return false;
        }
        CacheOps::invalidateRange(dst, alignedBytes);
        return true;
    }
    if (!this->ensureByteScratch(this->outScratch, alignedBytes))
    {
        return false;
    }
    CacheOps::cleanRange(this->outScratch.data(), alignedBytes);
    if (!NPUDriver::dmaStore(this->outScratch.data(), actOffset, static_cast<uint16_t>(alignedBytes)).ok())
    {
        return false;
    }
    CacheOps::invalidateRange(this->outScratch.data(), alignedBytes);
    memcpy(dst, this->outScratch.data(), rawBytes);
    return true;
}

void Backend::rmsNorm(Span<const int16_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    const size_t size = x.size();
    if (!this->useNpu || size < 1u || size > 4096u || weights.rq.size() < size || out.size() < size ||
        !isAligned16(weights.rq.data()))
    {
        cpuRmsNorm(x, weights, eps, out);
        return;
    }

    const size_t xRaw = size * sizeof(int16_t);
    const size_t xAl = alignUp(xRaw, DMA_ALIGNMENT);
    const size_t outAl = alignUp(size, DMA_ALIGNMENT);
    if (xAl + outAl > static_cast<size_t>(NPUDriver::actBytes()))
    {
        cpuRmsNorm(x, weights, eps, out);
        return;
    }

    const uint32_t xAct = 0u;
    const uint32_t outAct = static_cast<uint32_t>(xAl);
    if (!this->stageToAct(xAct, x.data(), xRaw, xAl))
    {
        cpuRmsNorm(x, weights, eps, out);
        return;
    }

    CacheOps::cleanRange(weights.rq.data(), alignUp(size * sizeof(Requant), DMA_ALIGNMENT));
    NPUDriver::VecRmsNormCmd cmd = {};
    cmd.xAct = xAct;
    cmd.outAct = outAct;
    cmd.size = static_cast<int>(size);
    cmd.isInt32 = false;
    cmd.normRqDdr = weights.rq.data();
    cmd.eps = eps;
    if (!NPUDriver::vecRmsNorm(cmd).ok() || !this->storeFromAct(out.data(), outAct, size, outAl))
    {
        cpuRmsNorm(x, weights, eps, out);
    }
}

void Backend::rmsNorm32(Span<const int32_t> x, const NormWeights& weights, int32_t eps, Span<int8_t> out)
{
    const size_t size = x.size();
    if (!this->useNpu || size < 1u || size > 4096u || weights.rq.size() < size || out.size() < size ||
        !isAligned16(weights.rq.data()))
    {
        cpuRmsNorm32(x, weights, eps, out);
        return;
    }

    const size_t xRaw = size * sizeof(int32_t);
    const size_t xAl = alignUp(xRaw, DMA_ALIGNMENT);
    const size_t outAl = alignUp(size, DMA_ALIGNMENT);
    if (xAl + outAl > static_cast<size_t>(NPUDriver::actBytes()))
    {
        cpuRmsNorm32(x, weights, eps, out);
        return;
    }

    const uint32_t xAct = 0u;
    const uint32_t outAct = static_cast<uint32_t>(xAl);
    if (!this->stageToAct(xAct, x.data(), xRaw, xAl))
    {
        cpuRmsNorm32(x, weights, eps, out);
        return;
    }

    CacheOps::cleanRange(weights.rq.data(), alignUp(size * sizeof(Requant), DMA_ALIGNMENT));
    NPUDriver::VecRmsNormCmd cmd = {};
    cmd.xAct = xAct;
    cmd.outAct = outAct;
    cmd.size = static_cast<int>(size);
    cmd.isInt32 = true;
    cmd.normRqDdr = weights.rq.data();
    cmd.eps = eps;
    if (!NPUDriver::vecRmsNorm(cmd).ok() || !this->storeFromAct(out.data(), outAct, size, outAl))
    {
        cpuRmsNorm32(x, weights, eps, out);
    }
}

void Backend::ropeRotate(Span<const int16_t> in, Span<const int16_t> cosSinRow, int headSize, Requant rq,
                         Span<int8_t> out)
{
    const size_t dim = in.size();
    if (!this->useNpu || dim < 2u || dim > 4096u || (dim & 1u) != 0u || headSize < 2 || headSize > 128 ||
        (headSize & 1) != 0 || dim < static_cast<size_t>(headSize) || (dim % static_cast<size_t>(headSize)) != 0u ||
        out.size() < dim || !isAligned16(cosSinRow.data()))
    {
        cpuRopeRotate(in, cosSinRow, headSize, rq, out);
        return;
    }

    const size_t inRaw = dim * sizeof(int16_t);
    const size_t inAl = alignUp(inRaw, DMA_ALIGNMENT);
    const size_t outAl = alignUp(dim, DMA_ALIGNMENT);
    if (inAl + outAl > static_cast<size_t>(NPUDriver::actBytes()))
    {
        cpuRopeRotate(in, cosSinRow, headSize, rq, out);
        return;
    }

    const uint32_t inAct = 0u;
    const uint32_t outAct = static_cast<uint32_t>(inAl);
    if (!this->stageToAct(inAct, in.data(), inRaw, inAl))
    {
        cpuRopeRotate(in, cosSinRow, headSize, rq, out);
        return;
    }

    CacheOps::cleanRange(cosSinRow.data(), alignUp(static_cast<size_t>(headSize) * sizeof(int16_t), DMA_ALIGNMENT));
    NPUDriver::VecRopeCmd cmd = {};
    cmd.inAct = inAct;
    cmd.outAct = outAct;
    cmd.dim = static_cast<int>(dim);
    cmd.headSize = headSize;
    cmd.cosSinDdr = cosSinRow.data();
    cmd.rq = rq;
    if (!NPUDriver::vecRope(cmd).ok() || !this->storeFromAct(out.data(), outAct, dim, outAl))
    {
        cpuRopeRotate(in, cosSinRow, headSize, rq, out);
    }
}

void Backend::swiglu(Span<const int8_t> h1, Span<const int8_t> h3, Span<const int16_t> siluLut, Requant rq,
                     Span<int8_t> out)
{
    const size_t size = h1.size();
    if (!this->useNpu || size < 1u || size > 4096u || h3.size() < size || out.size() < size || siluLut.size() < 256u ||
        !isAligned16(siluLut.data()))
    {
        cpuSwiglu(h1, h3, siluLut, rq, out);
        return;
    }

    const size_t vAl = alignUp(size, DMA_ALIGNMENT);
    if (vAl * 3u > static_cast<size_t>(NPUDriver::actBytes()))
    {
        cpuSwiglu(h1, h3, siluLut, rq, out);
        return;
    }

    const uint32_t h1Act = 0u;
    const uint32_t h3Act = static_cast<uint32_t>(vAl);
    const uint32_t outAct = static_cast<uint32_t>(vAl * 2u);
    if (!this->stageToAct(h1Act, h1.data(), size, vAl) || !this->stageToAct(h3Act, h3.data(), size, vAl))
    {
        cpuSwiglu(h1, h3, siluLut, rq, out);
        return;
    }

    CacheOps::cleanRange(siluLut.data(), 512u);
    NPUDriver::VecSwiglu8Cmd cmd = {};
    cmd.h1Act = h1Act;
    cmd.h3Act = h3Act;
    cmd.outAct = outAct;
    cmd.size = static_cast<int>(size);
    cmd.lut256Ddr = siluLut.data();
    cmd.rq = rq;
    if (!NPUDriver::vecSwiglu8(cmd).ok() || !this->storeFromAct(out.data(), outAct, size, vAl))
    {
        cpuSwiglu(h1, h3, siluLut, rq, out);
    }
}

int Backend::swiglu16Dyn(Span<const int16_t> h1, Span<const int16_t> h3, Span<const int16_t> siluLut257, Requant rq,
                         Span<int32_t> tmp32, Span<int8_t> out)
{
    const size_t size = h1.size();
    if (!this->useNpu || size < 1u || size > 4096u || h3.size() < size || out.size() < size ||
        siluLut257.size() < 257u || !isAligned16(siluLut257.data()))
    {
        return cpuSwiglu16Dyn(h1, h3, siluLut257, rq, tmp32, out);
    }

    const size_t inRaw = size * sizeof(int16_t);
    const size_t inAl = alignUp(inRaw, DMA_ALIGNMENT);
    const size_t outAl = alignUp(size, DMA_ALIGNMENT);
    const size_t tmpAl = alignUp(size * sizeof(int32_t), DMA_ALIGNMENT);
    if (inAl * 2u + outAl + tmpAl > static_cast<size_t>(NPUDriver::actBytes()))
    {
        return cpuSwiglu16Dyn(h1, h3, siluLut257, rq, tmp32, out);
    }

    const uint32_t h1Act = 0u;
    const uint32_t h3Act = static_cast<uint32_t>(inAl);
    const uint32_t outAct = static_cast<uint32_t>(inAl * 2u);
    const uint32_t tmpAct = static_cast<uint32_t>(inAl * 2u + outAl);
    if (!this->stageToAct(h1Act, h1.data(), inRaw, inAl) || !this->stageToAct(h3Act, h3.data(), inRaw, inAl))
    {
        return cpuSwiglu16Dyn(h1, h3, siluLut257, rq, tmp32, out);
    }

    CacheOps::cleanRange(siluLut257.data(), 528u);
    NPUDriver::VecSwiglu16DynCmd cmd = {};
    cmd.h1Act = h1Act;
    cmd.h3Act = h3Act;
    cmd.outAct = outAct;
    cmd.tmpAct = tmpAct;
    cmd.size = static_cast<int>(size);
    cmd.lut257Ddr = siluLut257.data();
    cmd.rq = rq;
    const NPUResult res = NPUDriver::vecSwiglu16Dyn(cmd);
    if (!res.ok() || !this->storeFromAct(out.data(), outAct, size, outAl))
    {
        return cpuSwiglu16Dyn(h1, h3, siluLut257, rq, tmp32, out);
    }
    return static_cast<int>(NPUDriver::decodeSigned30(res.value));
}

bool Backend::runGemmChunkOut(const QuantMatrix& w, MatrixView<const int8_t> x, size_t t0, int n, Epilogue epi,
                              size_t elemSize, uint8_t* outBase, size_t outRowStrideBytes, uint32_t res32Shifts,
                              uint8_t res32ShiftDirs)
{
    const size_t xBytes = static_cast<size_t>(w.cols);
    const size_t xStride = alignUp(xBytes, DMA_ALIGNMENT);
    const size_t outBytes = static_cast<size_t>(w.rows) * elemSize;
    const size_t outStride = alignUp(outBytes, DMA_ALIGNMENT);
    const uint32_t outAct = static_cast<uint32_t>(static_cast<size_t>(n) * xStride);

    for (int j = 0; j < n; ++j)
    {
        const Span<const int8_t> xRow = x[t0 + static_cast<size_t>(j)];
        const uint32_t dstAct = static_cast<uint32_t>(static_cast<size_t>(j) * xStride);
        if (isAligned16(xRow.data()))
        {
            CacheOps::cleanRange(xRow.data(), xStride);
            if (!NPUDriver::dmaLoadAsync(dstAct, xRow.data(), static_cast<uint16_t>(xStride)).ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
        }
        else
        {
            if (!this->ensureByteScratch(this->inScratch, xStride))
            {
                (void)NPUDriver::wait();
                return false;
            }
            memcpy(this->inScratch.data(), xRow.data(), xBytes);
            CacheOps::cleanRange(this->inScratch.data(), xStride);
            if (!NPUDriver::dmaLoad(dstAct, this->inScratch.data(), static_cast<uint16_t>(xStride)).ok())
            {
                return false;
            }
        }
    }

    if (epi == Epilogue::Residual || epi == Epilogue::Residual32)
    {
        for (int j = 0; j < n; ++j)
        {
            const uint8_t* dstRow = outBase + (t0 + static_cast<size_t>(j)) * outRowStrideBytes;
            const uint32_t dstAct = outAct + static_cast<uint32_t>(static_cast<size_t>(j) * outStride);
            if (isAligned16(dstRow))
            {
                CacheOps::cleanRange(dstRow, outStride);
                if (!NPUDriver::dmaLoadAsync(dstAct, dstRow, static_cast<uint16_t>(outStride)).ok())
                {
                    (void)NPUDriver::wait();
                    return false;
                }
            }
            else
            {
                if (!this->ensureByteScratch(this->outScratch, outStride))
                {
                    (void)NPUDriver::wait();
                    return false;
                }
                memcpy(this->outScratch.data(), dstRow, outBytes);
                CacheOps::cleanRange(this->outScratch.data(), outStride);
                if (!NPUDriver::dmaLoad(dstAct, this->outScratch.data(), static_cast<uint16_t>(outStride)).ok())
                {
                    return false;
                }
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
    cmd.res32Shifts = res32Shifts;
    cmd.res32ShiftDirs = res32ShiftDirs;

    if (!NPUDriver::linearAsync(cmd).ok())
    {
        (void)NPUDriver::wait();
        return false;
    }

    bool needWait = true;
    for (int j = 0; j < n; ++j)
    {
        uint8_t* dstRow = outBase + (t0 + static_cast<size_t>(j)) * outRowStrideBytes;
        const uint32_t srcAct = outAct + static_cast<uint32_t>(static_cast<size_t>(j) * outStride);
        const bool directStore = isAligned16(dstRow) && (outBytes == outStride || outRowStrideBytes >= outStride);
        if (directStore)
        {
            CacheOps::cleanRange(dstRow, outStride);
            if (!NPUDriver::dmaStoreAsync(dstRow, srcAct, static_cast<uint16_t>(outStride)).ok())
            {
                (void)NPUDriver::wait();
                return false;
            }
            needWait = true;
        }
        else
        {
            if (!this->ensureByteScratch(this->outScratch, outStride))
            {
                (void)NPUDriver::wait();
                return false;
            }
            CacheOps::cleanRange(this->outScratch.data(), outStride);
            if (!NPUDriver::dmaStore(this->outScratch.data(), srcAct, static_cast<uint16_t>(outStride)).ok())
            {
                return false;
            }
            CacheOps::invalidateRange(this->outScratch.data(), outStride);
            memcpy(dstRow, this->outScratch.data(), outBytes);
            needWait = false;
        }
    }

    if (needWait && !NPUDriver::wait().ok())
    {
        return false;
    }

    for (int j = 0; j < n; ++j)
    {
        uint8_t* dstRow = outBase + (t0 + static_cast<size_t>(j)) * outRowStrideBytes;
        const bool directStore = isAligned16(dstRow) && (outBytes == outStride || outRowStrideBytes >= outStride);
        if (directStore)
        {
            CacheOps::invalidateRange(dstRow, outStride);
        }
    }

    return true;
}

void Backend::gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out)
{
    ScopedProfile profile(ProfileOp::Gemv);
    if (!this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS ||
        this->chooseChunkSize(w, Epilogue::Out8, 1) < 1)
    {
        cpuGemvOut8(w, x, out);
        return;
    }

    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows);
    const size_t outStride = ((outBytes % DMA_ALIGNMENT) == 0u && isAligned16(out.data()))
                                 ? alignUp(outBytes, DMA_ALIGNMENT)
                                 : outBytes;
    if (!this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Out8, sizeof(int8_t), reinterpret_cast<uint8_t*>(out.data()),
                               outStride))
    {
        cpuGemvOut8(w, x, out);
    }
}

void Backend::gemvOut16(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> out)
{
    ScopedProfile profile(ProfileOp::Gemv);
    if (!this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS ||
        this->chooseChunkSize(w, Epilogue::Out16, 1) < 1)
    {
        cpuGemvOut16(w, x, out);
        return;
    }

    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int16_t);
    if (!this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Out16, sizeof(int16_t),
                               reinterpret_cast<uint8_t*>(out.data()), outBytes))
    {
        cpuGemvOut16(w, x, out);
    }
}

void Backend::gemvResidual(const QuantMatrix& w, Span<const int8_t> x, Span<int16_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemv);
    if (!this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS ||
        this->chooseChunkSize(w, Epilogue::Residual, 1) < 1)
    {
        cpuGemvResidual(w, x, accOut);
        return;
    }

    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int16_t);
    if (!this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Residual, sizeof(int16_t),
                               reinterpret_cast<uint8_t*>(accOut.data()), outBytes))
    {
        cpuGemvResidual(w, x, accOut);
    }
}

void Backend::gemvResidual32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemv);
    if (!this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS ||
        this->chooseChunkSize(w, Epilogue::Residual32, 1) < 1)
    {
        cpuGemvResidual32(w, x, accOut);
        return;
    }

    MatrixView<const int8_t> xView(x.data(), 1u, static_cast<size_t>(w.cols));
    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int32_t);
    if (!this->runGemmChunkOut(w, xView, 0u, 1, Epilogue::Residual32, sizeof(int32_t),
                               reinterpret_cast<uint8_t*>(accOut.data()), outBytes))
    {
        cpuGemvResidual32(w, x, accOut);
    }
}

void Backend::gemvOut32(const QuantMatrix& w, Span<const int8_t> x, Span<int32_t> out)
{
    ScopedProfile profile(ProfileOp::Gemv);
    if (!this->useNpu || !this->canAccelerateLinear(w) || this->chooseChunkSize(w, Epilogue::Out32, 1) < 1)
    {
        cpuGemvOut32(w, x, out);
        return;
    }

    if (w.rows > NPU_MAX_ROWS)
    {
        for (int r0 = 0; r0 < w.rows; r0 += NPU_ROW_TILE)
        {
            const int sliceCount = (w.rows - r0) < NPU_ROW_TILE ? (w.rows - r0) : NPU_ROW_TILE;
            this->gemvOut32(sliceRows(w, r0, sliceCount), x,
                            out.subspan(static_cast<size_t>(r0), static_cast<size_t>(sliceCount)));
        }
        return;
    }

    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);
    const void* srcPtr = x.data();
    if (!isAligned16(srcPtr))
    {
        if (!this->ensureByteScratch(this->inScratch, xStride))
        {
            cpuGemvOut32(w, x, out);
            return;
        }
        memcpy(this->inScratch.data(), x.data(), static_cast<size_t>(w.cols));
        srcPtr = this->inScratch.data();
    }

    CacheOps::cleanRange(srcPtr, xStride);
    if (!NPUDriver::dmaLoad(0u, srcPtr, static_cast<uint16_t>(xStride)).ok())
    {
        cpuGemvOut32(w, x, out);
        return;
    }

    const size_t outBytes = static_cast<size_t>(w.rows) * sizeof(int32_t);
    int32_t* dstPtr = out.data();
    const bool useScratch = !isAligned16(dstPtr);
    if (useScratch)
    {
        if (!this->ensureInt32Scratch(this->out32Scratch, static_cast<size_t>(w.rows)))
        {
            cpuGemvOut32(w, x, out);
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
        cpuGemvOut32(w, x, out);
        return;
    }

    CacheOps::invalidateRange(dstPtr, outBytes);
    if (useScratch)
    {
        memcpy(out.data(), dstPtr, outBytes);
    }
}

int Backend::gemvArgmax(const QuantMatrix& w, Span<const int8_t> x)
{
    ScopedProfile profile(ProfileOp::Gemv);
    if (!this->useNpu || !this->canAccelerateLinear(w) || this->chooseChunkSize(w, Epilogue::Argmax, 1) < 1)
    {
        return cpuGemvArgmax(w, x);
    }

    if (w.rows > NPU_MAX_ROWS)
    {
        int bestRow = 0;
        int32_t bestVal = 0;
        for (int r0 = 0; r0 < w.rows; r0 += NPU_MAX_ROWS)
        {
            const int sliceCount = (w.rows - r0) < NPU_MAX_ROWS ? (w.rows - r0) : NPU_MAX_ROWS;
            const int bestLocal = this->gemvArgmax(sliceRows(w, r0, sliceCount), x);
            const QuantMatrix singleRow = sliceRows(w, r0 + bestLocal, 1);
            int32_t val = 0;
            cpuGemvOut32(singleRow, x, Span<int32_t>(&val, 1u));
            if (r0 == 0 || val > bestVal)
            {
                bestVal = val;
                bestRow = r0 + bestLocal;
            }
        }
        return bestRow;
    }

    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);
    const void* srcPtr = x.data();
    if (!isAligned16(srcPtr))
    {
        if (!this->ensureByteScratch(this->inScratch, xStride))
        {
            return cpuGemvArgmax(w, x);
        }
        memcpy(this->inScratch.data(), x.data(), static_cast<size_t>(w.cols));
        srcPtr = this->inScratch.data();
    }

    CacheOps::cleanRange(srcPtr, xStride);
    if (!NPUDriver::dmaLoad(0u, srcPtr, static_cast<uint16_t>(xStride)).ok())
    {
        return cpuGemvArgmax(w, x);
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
    return res.ok() ? static_cast<int>(res.value) : cpuGemvArgmax(w, x);
}

void Backend::gemmOut8(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int8_t> out)
{
    ScopedProfile profile(ProfileOp::Gemm);
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->useNpu ? this->chooseChunkSize(w, Epilogue::Out8, numTokens) : 0;
    if (numTokens <= 0 || !this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        cpuGemmOut8(w, x, out);
        return;
    }

    const size_t rowStrideBytes = out.stride() * sizeof(int8_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(out.data());
    for (int t = 0; t < numTokens;)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Out8, sizeof(int8_t), outBase,
                                   rowStrideBytes))
        {
            cpuGemmOut8(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                        out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void Backend::gemmOut16(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> out)
{
    ScopedProfile profile(ProfileOp::Gemm);
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->useNpu ? this->chooseChunkSize(w, Epilogue::Out16, numTokens) : 0;
    if (numTokens <= 0 || !this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        cpuGemmOut16(w, x, out);
        return;
    }

    const size_t rowStrideBytes = out.stride() * sizeof(int16_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(out.data());
    for (int t = 0; t < numTokens;)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Out16, sizeof(int16_t), outBase,
                                   rowStrideBytes))
        {
            cpuGemmOut16(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                         out.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void Backend::gemmResidual(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int16_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemm);
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->useNpu ? this->chooseChunkSize(w, Epilogue::Residual, numTokens) : 0;
    if (numTokens <= 0 || !this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        cpuGemmResidual(w, x, accOut);
        return;
    }

    const size_t rowStrideBytes = accOut.stride() * sizeof(int16_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(accOut.data());
    for (int t = 0; t < numTokens;)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Residual, sizeof(int16_t), outBase,
                                   rowStrideBytes))
        {
            cpuGemmResidual(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                            accOut.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void Backend::gemmResidual32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut)
{
    ScopedProfile profile(ProfileOp::Gemm);
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->useNpu ? this->chooseChunkSize(w, Epilogue::Residual32, numTokens) : 0;
    if (numTokens <= 0 || !this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        cpuGemmResidual32(w, x, accOut);
        return;
    }

    const size_t rowStrideBytes = accOut.stride() * sizeof(int32_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(accOut.data());
    for (int t = 0; t < numTokens;)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Residual32, sizeof(int32_t), outBase,
                                   rowStrideBytes))
        {
            cpuGemmResidual32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                              accOut.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)));
            return;
        }
        t += n;
    }
}

void Backend::gemmResidual32Shifted(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> accOut,
                                    const int* shifts)
{
    ScopedProfile profile(ProfileOp::Gemm);
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->useNpu ? this->chooseChunkSize(w, Epilogue::Residual32, numTokens) : 0;
    if (numTokens <= 0 || !this->useNpu || !this->canAccelerateLinear(w) || w.rows > NPU_MAX_ROWS || chunkMax < 1)
    {
        addShiftedResidualMatrix(w, x, accOut, shifts);
        return;
    }

    const size_t rowStrideBytes = accOut.stride() * sizeof(int32_t);
    uint8_t* outBase = reinterpret_cast<uint8_t*>(accOut.data());
    for (int t = 0; t < numTokens;)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;
        uint32_t mags = 0u;
        uint8_t dirs = 0u;
        NPUDriver::packRes32Shifts(shifts + t, n, mags, dirs);
        if (!this->runGemmChunkOut(w, x, static_cast<size_t>(t), n, Epilogue::Residual32, sizeof(int32_t), outBase,
                                   rowStrideBytes, mags, dirs))
        {
            addShiftedResidualMatrix(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                     accOut.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
                                     shifts + t);
            return;
        }
        t += n;
    }
}

void Backend::gemmOut32(const QuantMatrix& w, MatrixView<const int8_t> x, MatrixView<int32_t> out)
{
    ScopedProfile profile(ProfileOp::Gemm);
    const int numTokens = static_cast<int>(x.rows());
    const int chunkMax = this->useNpu ? this->chooseChunkSize(w, Epilogue::Out32, numTokens) : 0;
    if (numTokens <= 0 || !this->useNpu || !this->canAccelerateLinear(w) || chunkMax < 1)
    {
        cpuGemmOut32(w, x, out);
        return;
    }

    if (w.rows > NPU_MAX_ROWS)
    {
        for (int r0 = 0; r0 < w.rows; r0 += NPU_ROW_TILE)
        {
            const int sliceCount = (w.rows - r0) < NPU_ROW_TILE ? (w.rows - r0) : NPU_ROW_TILE;
            MatrixView<int32_t> outSlice(out.data() + static_cast<size_t>(r0), out.rows(),
                                         static_cast<size_t>(sliceCount), out.stride());
            this->gemmOut32(sliceRows(w, r0, sliceCount), x, outSlice);
        }
        return;
    }

    const size_t xStride = alignUp(static_cast<size_t>(w.cols), DMA_ALIGNMENT);
    for (int t = 0; t < numTokens;)
    {
        const int remaining = numTokens - t;
        const int n = remaining < chunkMax ? remaining : chunkMax;

        bool loadOk = true;
        for (int j = 0; j < n; ++j)
        {
            const Span<const int8_t> xRow = x[static_cast<size_t>(t + j)];
            const uint32_t dstAct = static_cast<uint32_t>(static_cast<size_t>(j) * xStride);
            if (isAligned16(xRow.data()))
            {
                CacheOps::cleanRange(xRow.data(), xStride);
                if (!NPUDriver::dmaLoadAsync(dstAct, xRow.data(), static_cast<uint16_t>(xStride)).ok())
                {
                    (void)NPUDriver::wait();
                    loadOk = false;
                    break;
                }
            }
            else
            {
                if (!this->ensureByteScratch(this->inScratch, xStride))
                {
                    (void)NPUDriver::wait();
                    loadOk = false;
                    break;
                }
                memcpy(this->inScratch.data(), xRow.data(), static_cast<size_t>(w.cols));
                CacheOps::cleanRange(this->inScratch.data(), xStride);
                if (!NPUDriver::dmaLoad(dstAct, this->inScratch.data(), static_cast<uint16_t>(xStride)).ok())
                {
                    loadOk = false;
                    break;
                }
            }
        }

        if (!loadOk)
        {
            cpuGemmOut32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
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
                (void)NPUDriver::wait();
                cpuGemmOut32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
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

        if (!NPUDriver::linearAsync(cmd).ok() || !NPUDriver::wait().ok())
        {
            (void)NPUDriver::wait();
            cpuGemmOut32(w, x.subRows(static_cast<size_t>(t), static_cast<size_t>(remaining)),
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
