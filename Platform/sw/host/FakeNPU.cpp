#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "common/FixedPoint.hpp"
#include "common/Types.hpp"
#include "hal/CustomInsn.hpp"
#include "hal/NPUDriver.hpp"

// Controlled by HostCheck.cpp to simulate NPU presence / absence.
bool gFakeNpuEnabled = true;

namespace
{

    constexpr uint32_t STATUS_OK = 0u;
    constexpr uint32_t STATUS_BAD = (1u << 30u);

    constexpr uint32_t UNIT_SCALAR = 0u;
    constexpr uint32_t UNIT_LINEAR = 4u;
    constexpr uint32_t UNIT_VEC = 5u;
    constexpr uint32_t UNIT_ATTN = 6u;
    constexpr uint32_t UNIT_SYS = 7u;

    constexpr uint32_t NVEC = 8u;
    constexpr uint32_t ACT_KB = 128u;
    constexpr uint32_t ACT_BYTES = ACT_KB * 1024u;
    constexpr uint32_t INFO_WORD = (0x4E08u << 16u) | (NVEC << 8u) | ACT_KB;

    // 64-entry rotating handle table mapping host pointers to 32-bit handles while
    // preserving the low 4 alignment bits so BadConfig alignment checks match RTL.
    constexpr uint32_t HANDLE_TAG = 0x10000000u;
    constexpr uint32_t HANDLE_MASK = 0xF0000000u;
    constexpr size_t HANDLE_SLOTS = 256u;

    uintptr_t gHandleTable[HANDLE_SLOTS] = {};
    size_t gHandleCursor = 0u;

    uint8_t gActSram[ACT_BYTES] = {};
    uint64_t gArgs[16] = {};
    uint32_t gCounters[4] = {};
    uint32_t gVecShifts = 0u;
    uint32_t gVecShiftDirs = 0u;
    uint32_t gStickyErr = 0u;
    uint32_t gLastAsyncVal = 0u;

    // Persistent ATTN_FLASH / ATTN_FLASH_MQ state (matches RTL attn_flash_dp.v)
    bool gFlashExpValid = false;
    uint32_t gFlashExpAddr = 0u;
    uint16_t gFlashExpLut[1024] = {};
    bool gFlashMValid[128] = {};
    int32_t gFlashM[128] = {};
    uint32_t gFlashL[128] = {};
    int64_t gFlashAcc[8192] = {};

    bool flashMaskAllowed(uint32_t q, uint32_t kPos, bool causalTail, uint32_t causalStart, bool useTree,
                          uint32_t treeMask28)
    {
        if (!causalTail || kPos < causalStart)
        {
            return true;
        }
        const uint32_t kl = kPos - causalStart;
        if (kl == q)
        {
            return true;
        }
        if (kl > q)
        {
            return false;
        }
        if (!useTree)
        {
            return true;
        }
        const uint32_t bit = (q * (q - 1u)) / 2u + kl;
        return ((treeMask28 >> bit) & 1u) != 0u;
    }

    int64_t signExtend40(int64_t v)
    {
        const uint64_t u = static_cast<uint64_t>(v) & 0xFFFFFFFFFFull;
        return (u & (1ull << 39u)) != 0ull ? static_cast<int64_t>(u | 0xFFFFFF0000000000ull) : static_cast<int64_t>(u);
    }

    int8_t readActI8(size_t offset)
    {
        return static_cast<int8_t>(gActSram[offset]);
    }

    void writeActI8(size_t offset, int8_t val)
    {
        gActSram[offset] = static_cast<uint8_t>(val);
    }

    int16_t readActI16(size_t offset)
    {
        int16_t val = 0;
        memcpy(&val, gActSram + offset, sizeof(int16_t));
        return val;
    }

    void writeActI16(size_t offset, int16_t val)
    {
        memcpy(gActSram + offset, &val, sizeof(int16_t));
    }

    int32_t readActI32(size_t offset)
    {
        int32_t val = 0;
        memcpy(&val, gActSram + offset, sizeof(int32_t));
        return val;
    }

    void writeActI32(size_t offset, int32_t val)
    {
        memcpy(gActSram + offset, &val, sizeof(int32_t));
    }

    int32_t signExtend4(uint32_t nibble)
    {
        return (nibble & 0x8u) != 0u ? static_cast<int32_t>(nibble | 0xFFFFFFF0u) : static_cast<int32_t>(nibble & 0x7u);
    }

    uint32_t handleSys(uint32_t op, uint32_t rs1, uint32_t rs2)
    {
        switch (op)
        {
        case 0u: // INFO
            return INFO_WORD;
        case 1u: // COUNTER
        {
            const uint32_t idx = rs1 & 0x7u;
            if (idx == 4u) return gVecShifts;
            if (idx == 5u) return gVecShiftDirs & 0xFFu;
            return gCounters[idx & 0x3u] & 0x3FFFFFFFu;
        }
        case 2u: // CLEAR_COUNTERS
            memset(gCounters, 0, sizeof(gCounters));
            return STATUS_OK;
        case 3u: // DMA_LOAD
        case 4u: // DMA_STORE
        {
            const uint32_t actOffset = ((rs1 & 1u) << 16u) | (rs2 & 0xFFFFu);
            const uint32_t ddrHandle = rs1 & ~0xFu;
            const uint32_t bytes = (rs2 >> 16u) & 0xFFFFu;
            if ((rs1 & 0xEu) != 0u || (actOffset & 0xFu) != 0u || (bytes & 0xFu) != 0u || bytes == 0u ||
                actOffset + bytes > ACT_BYTES)
            {
                return STATUS_BAD;
            }
            void* ddrPtr = NPUDriver::decodeHostPtr(ddrHandle);
            if (ddrPtr == nullptr)
            {
                return STATUS_BAD;
            }
            const uint32_t beats = bytes >> 4u;
            if (op == 3u)
            {
                memcpy(gActSram + actOffset, ddrPtr, bytes);
                gCounters[1] += beats;
            }
            else
            {
                memcpy(ddrPtr, gActSram + actOffset, bytes);
                gCounters[3] += beats;
            }
            gCounters[0] += beats;
            return STATUS_OK;
        }
        case 5u: // WAIT
        {
            const uint32_t ret = (gStickyErr << 30u) | (gLastAsyncVal & 0x3FFFFFFFu);
            gStickyErr = 0u;
            return ret;
        }
        default:
            return STATUS_BAD;
        }
    }

    uint32_t handleLinear(uint32_t op, uint32_t mode, uint32_t res32Shifts)
    {
        if (op != 0u)
        {
            return STATUS_BAD;
        }

        const uint32_t wDdrHandle = static_cast<uint32_t>(gArgs[0] & 0xFFFFFFFFu);
        const uint32_t ddrOutHandle = static_cast<uint32_t>((gArgs[0] >> 32u) & 0xFFFFFFFFu);
        const uint32_t rows = static_cast<uint32_t>(gArgs[1] & 0xFFFFFFFFu);
        const uint32_t cols = static_cast<uint32_t>((gArgs[1] >> 32u) & 0xFFFFFFFFu);
        const uint32_t xAct = static_cast<uint32_t>(gArgs[2] & 0xFFFFu) | (((mode >> 12u) & 1u) << 16u);
        const uint32_t xStride = static_cast<uint32_t>((gArgs[2] >> 16u) & 0xFFFFu);
        const uint32_t outAct = static_cast<uint32_t>((gArgs[2] >> 32u) & 0xFFFFu) | (((mode >> 13u) & 1u) << 16u);
        const uint32_t outStride = static_cast<uint32_t>((gArgs[2] >> 48u) & 0xFFFFu);
        const uint32_t res32Dirs = (mode >> 14u) & 0xFFu;

        const uint32_t epi = mode & 0x7u;
        const bool isInt4 = ((mode >> 3u) & 0x1u) != 0u;
        const uint32_t gshiftC = (mode >> 4u) & 0x3u;
        const bool isInt6 = ((mode >> 6u) & 0x1u) != 0u;
        const uint32_t nvecM1 = (mode >> 8u) & 0xFu;
        const uint32_t nvec = nvecM1 + 1u;

        if (epi > 5u || (isInt4 && isInt6) || (isInt4 && gshiftC > 2u) || nvecM1 >= NVEC || rows < 1u || rows > 65535u ||
            cols < 32u || cols > 2048u || (cols & 31u) != 0u || (wDdrHandle & 0xFu) != 0u || (xAct & 0xFu) != 0u ||
            (nvec > 1u && (xStride & 0xFu) != 0u) || (xAct + nvecM1 * xStride + cols > ACT_BYTES))
        {
            return STATUS_BAD;
        }

        const uint8_t* wBase = static_cast<const uint8_t*>(NPUDriver::decodeHostPtr(wDdrHandle));
        if (wBase == nullptr)
        {
            return STATUS_BAD;
        }

        int32_t* ddrOut = nullptr;
        if (epi == 0u)
        {
            if ((outAct & 0xFu) != 0u || (nvec > 1u && (outStride & 0xFu) != 0u) ||
                (outAct + nvecM1 * outStride + rows > ACT_BYTES))
            {
                return STATUS_BAD;
            }
        }
        else if (epi == 1u || epi == 2u)
        {
            if ((outAct & 0xFu) != 0u || (nvec > 1u && (outStride & 0xFu) != 0u) ||
                (outAct + nvecM1 * outStride + rows * 2u > ACT_BYTES))
            {
                return STATUS_BAD;
            }
        }
        else if (epi == 3u)
        {
            if ((ddrOutHandle & 0xFu) != 0u)
            {
                return STATUS_BAD;
            }
            ddrOut = static_cast<int32_t*>(NPUDriver::decodeHostPtr(ddrOutHandle));
            if (ddrOut == nullptr)
            {
                return STATUS_BAD;
            }
        }
        else if (epi == 4u)
        {
            const uint32_t amBytes = (nvec > 4u) ? 32u : 16u;
            if ((outAct & 0xFu) != 0u || (outAct + amBytes > ACT_BYTES))
            {
                return STATUS_BAD;
            }
        }
        else if (epi == 5u) // Res32
        {
            if ((outAct & 0xFu) != 0u || (nvec > 1u && (outStride & 0xFu) != 0u) ||
                (outAct + nvecM1 * outStride + rows * 4u > ACT_BYTES))
            {
                return STATUS_BAD;
            }
        }

        const uint32_t gshift = gshiftC + 5u;
        const uint32_t scaleBytes = isInt4 ? (((cols >> gshift) + 15u) & ~15u) : 0u;
        const uint32_t weightBytes = isInt4 ? (cols / 2u) : (isInt6 ? (((cols * 6u) / 8u + 15u) & ~15u) : cols);
        const uint32_t recordBytes = 16u + scaleBytes + weightBytes;

        int32_t bestVal[NVEC] = {};
        uint32_t bestIdx[NVEC] = {};

        for (uint32_t r = 0u; r < rows; ++r)
        {
            const uint8_t* rec = wBase + static_cast<size_t>(r) * static_cast<size_t>(recordBytes);
            Requant rq = {0, 0};
            memcpy(&rq, rec, sizeof(Requant));
            const uint8_t* scales = rec + 16u;
            const uint8_t* weights = rec + 16u + scaleBytes;

            for (uint32_t j = 0u; j < nvec; ++j)
            {
                const size_t xOff = static_cast<size_t>(xAct) + static_cast<size_t>(j) * static_cast<size_t>(xStride);
                int32_t acc = 0;

                if (isInt6)
                {
                    for (uint32_t c = 0u; c < cols; c += 4u)
                    {
                        const size_t bIdx = static_cast<size_t>((c / 4u) * 3u);
                        const uint32_t v = static_cast<uint32_t>(weights[bIdx]) |
                                           (static_cast<uint32_t>(weights[bIdx + 1u]) << 8u) |
                                           (static_cast<uint32_t>(weights[bIdx + 2u]) << 16u);
                        const int32_t w0 = static_cast<int32_t>(v << 26u) >> 26;
                        const int32_t w1 = static_cast<int32_t>(v << 20u) >> 26;
                        const int32_t w2 = static_cast<int32_t>(v << 14u) >> 26;
                        const int32_t w3 = static_cast<int32_t>(v << 8u) >> 26;
                        acc += w0 * static_cast<int32_t>(readActI8(xOff + c)) +
                               w1 * static_cast<int32_t>(readActI8(xOff + c + 1u)) +
                               w2 * static_cast<int32_t>(readActI8(xOff + c + 2u)) +
                               w3 * static_cast<int32_t>(readActI8(xOff + c + 3u));
                    }
                }
                else if (!isInt4)
                {
                    for (uint32_t c = 0u; c < cols; ++c)
                    {
                        acc += static_cast<int32_t>(static_cast<int8_t>(weights[c])) *
                               static_cast<int32_t>(readActI8(xOff + c));
                    }
                }
                else
                {
                    const uint32_t groupSize = 1u << gshift;
                    const uint32_t numGroups = cols >> gshift;
                    for (uint32_t g = 0u; g < numGroups; ++g)
                    {
                        int32_t gSum = 0;
                        const uint32_t cStart = g * groupSize;
                        for (uint32_t i = 0u; i < groupSize; i += 2u)
                        {
                            const uint8_t packed = weights[(cStart + i) >> 1u];
                            const int32_t w0 = signExtend4(packed & 0xFu);
                            const int32_t w1 = signExtend4((packed >> 4u) & 0xFu);
                            gSum += w0 * static_cast<int32_t>(readActI8(xOff + cStart + i));
                            gSum += w1 * static_cast<int32_t>(readActI8(xOff + cStart + i + 1u));
                        }
                        acc += gSum * static_cast<int32_t>(scales[g]);
                    }
                }

                const int32_t v = requantize(acc, rq);
                const size_t outOff = static_cast<size_t>(outAct) + static_cast<size_t>(j) * static_cast<size_t>(outStride);

                switch (epi)
                {
                case 0u: // Out8
                    writeActI8(outOff + r, sat8(v));
                    break;
                case 1u: // Out16
                    writeActI16(outOff + static_cast<size_t>(r) * 2u, sat16(v));
                    break;
                case 2u: // Residual
                {
                    const int32_t prev = static_cast<int32_t>(readActI16(outOff + static_cast<size_t>(r) * 2u));
                    writeActI16(outOff + static_cast<size_t>(r) * 2u, sat16(prev + v));
                    break;
                }
                case 3u: // Out32
                    ddrOut[static_cast<size_t>(r) * static_cast<size_t>(nvec) + static_cast<size_t>(j)] = v;
                    break;
                case 4u: // Argmax
                    if (r == 0u || v > bestVal[j])
                    {
                        bestVal[j] = v;
                        bestIdx[j] = r;
                    }
                    break;
                case 5u: // Res32 (saturating signed int32 RMW w/ per-vec sign-magnitude shift)
                {
                    const int64_t prev = static_cast<int64_t>(readActI32(outOff + static_cast<size_t>(r) * 4u));
                    const uint32_t mag = (res32Shifts >> (4u * j)) & 0xFu;
                    const bool isRight = ((res32Dirs >> j) & 1u) != 0u;
                    int64_t delta = static_cast<int64_t>(v);
                    if (isRight && mag > 0u)
                    {
                        delta = (delta + (int64_t{1} << (mag - 1u))) >> mag;
                    }
                    else if (!isRight && mag > 0u)
                    {
                        delta = delta << mag;
                    }
                    int64_t sum = prev + delta;
                    if (sum > 2147483647ll) sum = 2147483647ll;
                    if (sum < -2147483648ll) sum = -2147483648ll;
                    writeActI32(outOff + static_cast<size_t>(r) * 4u, static_cast<int32_t>(sum));
                    break;
                }
                default:
                    break;
                }
            }
        }

        if (epi == 4u)
        {
            for (uint32_t j = 0u; j < nvec; ++j)
            {
                writeActI32(static_cast<size_t>(outAct) + static_cast<size_t>(j) * 4u, static_cast<int32_t>(bestIdx[j]));
            }
            gCounters[0] += rows;
            gCounters[1] += (rows * recordBytes) >> 4u;
            return bestIdx[0] & 0x3FFFFFFFu;
        }

        gCounters[0] += rows;
        gCounters[1] += (rows * recordBytes) >> 4u;
        if (epi == 3u)
        {
            gCounters[3] += (rows * nvec * 4u + 15u) >> 4u;
        }
        return STATUS_OK;
    }

    uint32_t handleVecSingle(uint32_t op, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, bool flag,
                             uint32_t ddrHandle, uint32_t tmpAct, int32_t arg1Hi, Requant rq)
    {
        switch (op)
        {
        case 0u: // VEC_RMSNORM
        {
            const uint32_t size = a2;
            const bool isInt32 = flag;
            const uint32_t xBytes = isInt32 ? (size * 4u) : (size * 2u);
            if (size < 1u || size > 4096u || (a0 & 0xFu) != 0u || (a1 & 0xFu) != 0u || (ddrHandle & 0xFu) != 0u ||
                (a0 + xBytes > ACT_BYTES) || (a1 + size > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const Requant* normRq = static_cast<const Requant*>(NPUDriver::decodeHostPtr(ddrHandle));
            if (normRq == nullptr)
            {
                return STATUS_BAD;
            }
            const int32_t eps = arg1Hi;
            if (!isInt32)
            {
                int64_t ss = 0;
                for (uint32_t i = 0u; i < size; ++i)
                {
                    const int32_t xi = static_cast<int32_t>(readActI16(a0 + i * 2u));
                    ss += static_cast<int64_t>(xi) * static_cast<int64_t>(xi);
                }
                const uint64_t mean = (static_cast<uint64_t>(ss) << 16u) / size + static_cast<uint64_t>(static_cast<uint32_t>(eps));
                uint32_t rms = isqrt64(mean);
                if (rms == 0u) rms = 1u;
                const int64_t inv = static_cast<int64_t>((uint64_t{1} << 46u) / rms);
                for (uint32_t i = 0u; i < size; ++i)
                {
                    const int32_t xi = static_cast<int32_t>(readActI16(a0 + i * 2u));
                    const int32_t t = static_cast<int32_t>((static_cast<int64_t>(xi) * inv + (1 << 21)) >> 22);
                    writeActI8(a1 + i, sat8(requantize(t, normRq[i])));
                }
            }
            else
            {
                uint32_t maxAbs = 0u;
                for (uint32_t i = 0u; i < size; ++i)
                {
                    const int32_t x = readActI32(a0 + i * 4u);
                    const uint32_t u = static_cast<uint32_t>(x);
                    const uint32_t mask = static_cast<uint32_t>(x >> 31);
                    const uint32_t mag = (u ^ mask) - mask;
                    if (mag > maxAbs) maxAbs = mag;
                }
                const int shift = (maxAbs > 32767u) ? (17 - __builtin_clz(maxAbs)) : 0;
                int64_t ss = 0;
                for (uint32_t i = 0u; i < size; ++i)
                {
                    const int32_t x = readActI32(a0 + i * 4u);
                    const int32_t xi = (shift > 0) ? (x >> shift) : x;
                    ss += static_cast<int64_t>(xi) * static_cast<int64_t>(xi);
                }
                const uint64_t epsTerm = (shift * 2 < 32) ? (static_cast<uint64_t>(static_cast<uint32_t>(eps)) >> (shift * 2)) : 0ULL;
                const uint64_t mean = (static_cast<uint64_t>(ss) << 16u) / size + epsTerm;
                uint32_t rms = isqrt64(mean);
                if (rms == 0u) rms = 1u;
                const int64_t inv = static_cast<int64_t>((uint64_t{1} << 46u) / rms);
                for (uint32_t i = 0u; i < size; ++i)
                {
                    const int32_t x = readActI32(a0 + i * 4u);
                    const int32_t xi = (shift > 0) ? (x >> shift) : x;
                    const int32_t t = static_cast<int32_t>((static_cast<int64_t>(xi) * inv + (1 << 21)) >> 22);
                    writeActI8(a1 + i, sat8(requantize(t, normRq[i])));
                }
            }
            gCounters[1] += (size + 1u) >> 1u;
            return STATUS_OK;
        }
        case 1u: // VEC_ROPE
        {
            const uint32_t dim = a2;
            const uint32_t headSize = a3;
            if (dim < 2u || dim > 4096u || (dim & 1u) != 0u || headSize < 2u || headSize > 128u ||
                (headSize & 1u) != 0u || dim < headSize || (dim % headSize) != 0u || (a0 & 0xFu) != 0u ||
                (a1 & 0xFu) != 0u || (ddrHandle & 0xFu) != 0u || (a0 + dim * 2u > ACT_BYTES) || (a1 + dim > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int16_t* cosSin = static_cast<const int16_t*>(NPUDriver::decodeHostPtr(ddrHandle));
            if (cosSin == nullptr)
            {
                return STATUS_BAD;
            }
            const uint32_t halfHead = headSize >> 1u;
            for (uint32_t base = 0u; base < dim; base += headSize)
            {
                for (uint32_t f = 0u; f < halfHead; ++f)
                {
                    const uint32_t i = base + 2u * f;
                    const int32_t a = readActI16(a0 + i * 2u);
                    const int32_t b = readActI16(a0 + (i + 1u) * 2u);
                    const int32_t c = cosSin[f];
                    const int32_t s = cosSin[halfHead + f];
                    writeActI8(a1 + i, sat8(requantize(a * c - b * s, rq)));
                    writeActI8(a1 + i + 1u, sat8(requantize(a * s + b * c, rq)));
                }
            }
            gCounters[1] += (headSize + 7u) >> 3u;
            return STATUS_OK;
        }
        case 2u: // VEC_SWIGLU8
        {
            const uint32_t size = a3;
            if (size < 1u || size > 4096u || (a0 & 0xFu) != 0u || (a1 & 0xFu) != 0u || (a2 & 0xFu) != 0u ||
                (ddrHandle & 0xFu) != 0u || (a0 + size > ACT_BYTES) || (a1 + size > ACT_BYTES) || (a2 + size > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int16_t* lut = static_cast<const int16_t*>(NPUDriver::decodeHostPtr(ddrHandle));
            if (lut == nullptr)
            {
                return STATUS_BAD;
            }
            uint8_t outTmp[4096];
            for (uint32_t i = 0u; i < size; ++i)
            {
                const size_t lutIdx = static_cast<size_t>(static_cast<int32_t>(readActI8(a0 + i)) + 128);
                const int32_t h3 = static_cast<int32_t>(readActI8(a1 + i));
                outTmp[i] = static_cast<uint8_t>(sat8(requantize(static_cast<int32_t>(lut[lutIdx]) * h3, rq)));
            }
            memcpy(gActSram + a2, outTmp, size);
            return STATUS_OK;
        }
        case 3u: // VEC_SWIGLU16_DYN
        {
            const uint32_t size = a3;
            const uint32_t tmpAligned = (size * 4u + 15u) & ~15u;
            if (size < 1u || size > 4096u || (a0 & 0xFu) != 0u || (a1 & 0xFu) != 0u || (a2 & 0xFu) != 0u ||
                (tmpAct & 0xFu) != 0u || (ddrHandle & 0xFu) != 0u || (a0 + size * 2u > ACT_BYTES) ||
                (a1 + size * 2u > ACT_BYTES) || (a2 + size > ACT_BYTES) || (tmpAct + tmpAligned > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int16_t* lut = static_cast<const int16_t*>(NPUDriver::decodeHostPtr(ddrHandle));
            if (lut == nullptr)
            {
                return STATUS_BAD;
            }
            uint32_t maxAbs = 0u;
            for (uint32_t i = 0u; i < size; ++i)
            {
                const uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(readActI16(a0 + i * 2u)) + 32768);
                const size_t idx = static_cast<size_t>(u >> 8u);
                const int32_t frac = static_cast<int32_t>(u & 255u);
                const int32_t y0 = static_cast<int32_t>(lut[idx]);
                const int32_t y1 = static_cast<int32_t>(lut[idx + 1u]);
                const int32_t siluVal = y0 + (((y1 - y0) * frac + 128) >> 8);
                const int32_t prod = siluVal * static_cast<int32_t>(readActI16(a1 + i * 2u));
                const int32_t v = requantize(prod, rq);
                writeActI32(tmpAct + i * 4u, v);
                const uint32_t uv = static_cast<uint32_t>(v);
                const uint32_t mask = static_cast<uint32_t>(v >> 31);
                const uint32_t mag = (uv ^ mask) - mask;
                if (mag > maxAbs) maxAbs = mag;
            }
            int shiftOut = (maxAbs > 127u) ? (25 - __builtin_clz(maxAbs)) : 0;
            if (shiftOut > 24) shiftOut = 24;
            if (shiftOut == 0)
            {
                for (uint32_t i = 0u; i < size; ++i)
                {
                    writeActI8(a2 + i, sat8(readActI32(tmpAct + i * 4u)));
                }
            }
            else
            {
                const int32_t half = int32_t{1} << (shiftOut - 1);
                for (uint32_t i = 0u; i < size; ++i)
                {
                    const int32_t rounded = (readActI32(tmpAct + i * 4u) + half) >> shiftOut;
                    writeActI8(a2 + i, sat8(rounded));
                }
            }
            const int32_t hpShiftK = 12 - shiftOut;
            return static_cast<uint32_t>(hpShiftK) & 0x3FFFFFFFu;
        }
        case 4u: // VEC_RES_ADD32
        {
            const uint32_t size = a2;
            const bool fromDdr = flag;
            const int32_t shiftK = arg1Hi;
            if (size < 1u || size > 4096u || shiftK < -16 || shiftK > 24 || (a0 & 0xFu) != 0u ||
                (a0 + size * 4u > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int32_t* deltaDdr = nullptr;
            if (fromDdr)
            {
                if ((ddrHandle & 0xFu) != 0u) return STATUS_BAD;
                deltaDdr = static_cast<const int32_t*>(NPUDriver::decodeHostPtr(ddrHandle));
                if (deltaDdr == nullptr) return STATUS_BAD;
            }
            else
            {
                if ((a1 & 0xFu) != 0u || (a1 + size * 4u > ACT_BYTES)) return STATUS_BAD;
            }
            for (uint32_t i = 0u; i < size; ++i)
            {
                const int64_t x = static_cast<int64_t>(readActI32(a0 + i * 4u));
                const int64_t d = static_cast<int64_t>(fromDdr ? deltaDdr[i] : readActI32(a1 + i * 4u));
                int64_t shifted = d;
                if (shiftK > 0)
                {
                    const int64_t half = int64_t{1} << (shiftK - 1);
                    shifted = (d + half) >> shiftK;
                }
                else if (shiftK < 0)
                {
                    shifted = d * (int64_t{1} << (-shiftK));
                }
                writeActI32(a0 + i * 4u, sat32(x + shifted));
            }
            if (fromDdr)
            {
                gCounters[1] += (size + 3u) >> 2u;
            }
            return STATUS_OK;
        }
        case 5u: // VEC_REQUANT
        {
            const uint32_t size = a2;
            if (size < 1u || size > 4096u || (a0 & 0xFu) != 0u || (a1 & 0xFu) != 0u ||
                (a0 + size * 4u > ACT_BYTES) || (a1 + size > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            for (uint32_t i = 0u; i < size; ++i)
            {
                writeActI8(a1 + i, sat8(requantize(readActI32(a0 + i * 4u), rq)));
            }
            return STATUS_OK;
        }
        case 6u: // VEC_EMBED
        {
            const uint32_t dim = a1;
            const bool isInt32 = flag;
            const uint32_t outBytes = isInt32 ? (dim * 4u) : (dim * 2u);
            if (dim < 1u || dim > 4096u || (a0 & 0xFu) != 0u || (ddrHandle & 0xFu) != 0u || (a0 + outBytes > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int8_t* row = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(ddrHandle));
            if (row == nullptr)
            {
                return STATUS_BAD;
            }
            for (uint32_t i = 0u; i < dim; ++i)
            {
                const int32_t v = requantize(static_cast<int32_t>(row[i]), rq);
                if (isInt32)
                {
                    writeActI32(a0 + i * 4u, v);
                }
                else
                {
                    writeActI16(a0 + i * 2u, sat16(v));
                }
            }
            gCounters[1] += (dim + 15u) >> 4u;
            return STATUS_OK;
        }
        default:
            return STATUS_BAD;
        }
    }

    uint32_t handleVec(uint32_t op, uint32_t rs1, uint32_t rs2)
    {
        const uint32_t stride0 = rs1 & 0xFFFFu;
        const uint32_t stride1 = (rs1 >> 16u) & 0xFFFFu;
        const uint32_t nvecM1 = rs2 & 0xFu;
        const uint32_t stride2 = (rs2 >> 8u) & 0xFFFFu;
        if (nvecM1 >= NVEC)
        {
            return STATUS_BAD;
        }
        const uint32_t nvec = nvecM1 + 1u;
        if (op == 6u && nvec > 1u)
        {
            return STATUS_BAD;
        }
        if (nvec > 1u && ((stride0 & 0xFu) != 0u || (stride1 & 0xFu) != 0u ||
                          ((op == 1u || op == 2u || op == 3u) && (stride2 & 0xFu) != 0u)))
        {
            return STATUS_BAD;
        }

        const uint32_t baseA0 = static_cast<uint32_t>(gArgs[0] & 0xFFFFu) | (((rs2 >> 4u) & 1u) << 16u);
        const uint32_t baseA1 = static_cast<uint32_t>((gArgs[0] >> 16u) & 0xFFFFu) | (((rs2 >> 5u) & 1u) << 16u);
        const uint32_t baseA2 = static_cast<uint32_t>((gArgs[0] >> 32u) & 0xFFFFu) | (((rs2 >> 6u) & 1u) << 16u);
        const uint32_t a3 = static_cast<uint32_t>((gArgs[0] >> 48u) & 0xFFFFu);
        const bool flag = ((gArgs[0] >> 48u) & 0x1u) != 0u;
        const uint32_t baseDdrHandle = static_cast<uint32_t>(gArgs[1] & 0xFFFFFFFFu);
        const uint32_t tmpAct = static_cast<uint32_t>((gArgs[1] >> 32u) & 0xFFFFu) | (((rs2 >> 7u) & 1u) << 16u);
        const int32_t arg1Hi = static_cast<int32_t>(static_cast<uint32_t>(gArgs[1] >> 32u));
        const Requant rq = {static_cast<int32_t>(static_cast<uint32_t>(gArgs[2] & 0xFFFFFFFFu)),
                            static_cast<int32_t>(static_cast<uint32_t>(gArgs[2] >> 32u))};

        if (op == 4u && flag && nvec > 1u && (stride2 & 0xFu) != 0u)
        {
            return STATUS_BAD;
        }

        const uint8_t* baseDdrPtr = nullptr;
        if ((op == 1u) || (op == 4u && flag))
        {
            if ((baseDdrHandle & 0xFu) != 0u) return STATUS_BAD;
            baseDdrPtr = static_cast<const uint8_t*>(NPUDriver::decodeHostPtr(baseDdrHandle));
            if (baseDdrPtr == nullptr) return STATUS_BAD;
        }

        if (op == 3u)
        {
            gVecShifts = 0u;
            gVecShiftDirs = 0u;
        }

        uint32_t lastRet = STATUS_OK;
        for (uint32_t j = 0u; j < nvec; ++j)
        {
            const uint32_t a0 = baseA0 + j * stride0;
            const uint32_t a1 = (op == 6u) ? (baseA1 & 0xFFFFu) : (baseA1 + j * stride1);
            const uint32_t a2 = (op == 2u || op == 3u) ? (baseA2 + j * stride2) : (baseA2 & 0xFFFFu);
            uint32_t ddrH = baseDdrHandle;
            if ((op == 1u) || (op == 4u && flag))
            {
                ddrH = NPUDriver::encodeHostPtr(baseDdrPtr + static_cast<size_t>(j) * static_cast<size_t>(stride2));
            }
            const uint32_t r = handleVecSingle(op, a0, a1, a2, a3, flag, ddrH, tmpAct, arg1Hi, rq);
            if (((r >> 30u) & 0x3u) != 0u)
            {
                return r;
            }
            if (op == 3u)
            {
                const int32_t k = NPUDriver::decodeSigned30(r);
                const uint32_t mag = static_cast<uint32_t>(k < 0 ? -k : k) & 0xFu;
                gVecShifts |= (mag << (4u * j));
                if (k > 0) gVecShiftDirs |= (1u << j);
            }
            lastRet = r;
        }
        return (op == 3u && nvec > 1u) ? STATUS_OK : lastRet;
    }

    uint32_t handleAttn(uint32_t op, uint32_t rs1, uint32_t rs2)
    {
        const uint32_t actBase = static_cast<uint32_t>(gArgs[0] & 0xFFFFu) |
                                 (static_cast<uint32_t>((gArgs[1] >> 30u) & 1u) << 16u);
        const uint32_t blockLen = static_cast<uint32_t>((gArgs[0] >> 16u) & 0xFFFFu);
        const uint32_t kvMul = static_cast<uint32_t>((gArgs[0] >> 32u) & 0xFFu);
        const uint32_t numHeads = static_cast<uint32_t>((gArgs[0] >> 40u) & 0xFFu);
        const uint32_t headSize = static_cast<uint32_t>((gArgs[0] >> 48u) & 0xFFFFu);
        const uint32_t accAct = static_cast<uint32_t>(gArgs[1] & 0xFFFFu) |
                                (static_cast<uint32_t>((gArgs[1] >> 31u) & 1u) << 16u);

        if (kvMul < 1u || kvMul > 16u || numHeads < 1u || numHeads > 16u || (numHeads % kvMul) != 0u || headSize < 8u ||
            headSize > 128u || (headSize & 7u) != 0u)
        {
            return STATUS_BAD;
        }

        const uint32_t numKvHeads = numHeads / kvMul;
        const uint32_t dim = numHeads * headSize;
        const uint32_t kvDim = numKvHeads * headSize;
        const uint32_t scoreRowInts = ((numHeads + 3u) / 4u) * 4u;

        if (dim == 0u || dim > 1024u || kvDim == 0u || kvDim > 1024u || (kvDim & 15u) != 0u)
        {
            return STATUS_BAD;
        }

        if (op == 0u) // ATTN_SCORES
        {
            if ((rs1 & 0xFu) != 0u || (rs2 & 0xFu) != 0u || (actBase & 0xFu) != 0u || blockLen < 1u || blockLen > 4096u ||
                (actBase + dim > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int8_t* keys = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(rs1));
            int32_t* scores = static_cast<int32_t*>(NPUDriver::decodeHostPtr(rs2));
            if (keys == nullptr || scores == nullptr)
            {
                return STATUS_BAD;
            }

            for (uint32_t t = 0u; t < blockLen; ++t)
            {
                for (uint32_t h = 0u; h < scoreRowInts; ++h)
                {
                    if (h < numHeads)
                    {
                        const uint32_t kh = h / kvMul;
                        int32_t sum = 0;
                        for (uint32_t i = 0u; i < headSize; ++i)
                        {
                            sum += static_cast<int32_t>(readActI8(actBase + h * headSize + i)) *
                                   static_cast<int32_t>(keys[t * kvDim + kh * headSize + i]);
                        }
                        scores[t * scoreRowInts + h] = sum;
                    }
                    else
                    {
                        scores[t * scoreRowInts + h] = 0;
                    }
                }
            }
            gCounters[1] += (blockLen * kvDim) >> 4u;
            gCounters[3] += (blockLen * scoreRowInts * 4u) >> 4u;
            return STATUS_OK;
        }
        else if (op == 1u) // ATTN_VALUES
        {
            const uint32_t probsBytes = blockLen * scoreRowInts * 4u;
            if ((rs1 & 0xFu) != 0u || (actBase & 0xFu) != 0u || (accAct & 0xFu) != 0u || blockLen < 1u || blockLen > 512u ||
                (actBase + probsBytes > ACT_BYTES) || (accAct + dim * 4u > ACT_BYTES))
            {
                return STATUS_BAD;
            }
            const int8_t* values = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(rs1));
            if (values == nullptr)
            {
                return STATUS_BAD;
            }
            const bool accumulate = (rs2 & 0x1u) != 0u;
            if (!accumulate)
            {
                memset(gActSram + accAct, 0, dim * 4u);
            }

            for (uint32_t t = 0u; t < blockLen; ++t)
            {
                for (uint32_t h = 0u; h < numHeads; ++h)
                {
                    const int32_t prob = readActI32(actBase + (t * scoreRowInts + h) * 4u);
                    const uint32_t kh = h / kvMul;
                    for (uint32_t i = 0u; i < headSize; ++i)
                    {
                        const size_t accOff = accAct + (h * headSize + i) * 4u;
                        const int32_t prev = readActI32(accOff);
                        const int32_t vByte = static_cast<int32_t>(values[t * kvDim + kh * headSize + i]);
                        writeActI32(accOff, prev + prob * vByte);
                    }
                }
            }
            gCounters[1] += (blockLen * kvDim) >> 4u;
            return STATUS_OK;
        }
        else if (op == 2u) // ATTN_FLASH
        {
            const bool firstBlock = ((gArgs[1] >> 16u) & 0x1u) != 0u;
            const bool lastBlock = ((gArgs[1] >> 17u) & 0x1u) != 0u;
            const uint32_t scoreRqS = static_cast<uint32_t>((gArgs[1] >> 18u) & 0x3Fu);
            const uint32_t attendRqS = static_cast<uint32_t>((gArgs[1] >> 24u) & 0x3Fu);
            const uint32_t expDdrHandle = static_cast<uint32_t>((gArgs[1] >> 32u) & 0xFFFFFFFFu);
            const Requant scoreRq = {static_cast<int32_t>(static_cast<uint32_t>(gArgs[2] & 0xFFFFFFFFu)),
                                     static_cast<int32_t>(scoreRqS)};
            const Requant attendRq = {static_cast<int32_t>(static_cast<uint32_t>(gArgs[2] >> 32u)),
                                      static_cast<int32_t>(attendRqS)};

            if ((rs1 & 0xFu) != 0u || (rs2 & 0xFu) != 0u || (expDdrHandle & 0xFu) != 0u || (actBase & 0xFu) != 0u ||
                (actBase + dim > ACT_BYTES) || blockLen < 1u || blockLen > 4096u || scoreRqS < 1u || scoreRqS > 62u ||
                attendRqS < 1u || attendRqS > 62u || (lastBlock && ((accAct & 0xFu) != 0u || (accAct + dim > ACT_BYTES))))
            {
                return STATUS_BAD;
            }
            const int8_t* keys = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(rs1));
            const int8_t* values = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(rs2));
            const int32_t* expSrc = static_cast<const int32_t*>(NPUDriver::decodeHostPtr(expDdrHandle));
            if (keys == nullptr || values == nullptr || expSrc == nullptr)
            {
                return STATUS_BAD;
            }

            // Load Q
            int8_t qLocal[1024] = {};
            for (uint32_t i = 0u; i < dim; ++i)
            {
                qLocal[i] = readActI8(actBase + i);
            }

            // Cached exp_lut (1024 x int32 -> low 16 bits unsigned Q15)
            if (!gFlashExpValid || gFlashExpAddr != expDdrHandle)
            {
                for (uint32_t i = 0u; i < 1024u; ++i)
                {
                    gFlashExpLut[i] = static_cast<uint16_t>(static_cast<uint32_t>(expSrc[i]) & 0xFFFFu);
                }
                gFlashExpValid = true;
                gFlashExpAddr = expDdrHandle;
                gCounters[1] += 256u;
            }

            if (firstBlock)
            {
                memset(gFlashAcc, 0, dim * sizeof(int64_t));
                for (uint32_t h = 0u; h < 16u; ++h)
                {
                    gFlashMValid[h] = false;
                    gFlashM[h] = 0;
                    gFlashL[h] = 0u;
                }
            }

            constexpr uint32_t TILE_LEN = 64u;
            int32_t scoreTile[TILE_LEN * 16u];
            uint16_t pTile[TILE_LEN * 16u];

            for (uint32_t tileStart = 0u; tileStart < blockLen; tileStart += TILE_LEN)
            {
                const uint32_t tlen = (blockLen - tileStart > TILE_LEN) ? TILE_LEN : (blockLen - tileStart);
                int32_t tileMax[16] = {};

                // Step A: K-Pass
                for (uint32_t t = 0u; t < tlen; ++t)
                {
                    const uint32_t pos = tileStart + t;
                    for (uint32_t h = 0u; h < numHeads; ++h)
                    {
                        const uint32_t kh = h / kvMul;
                        int32_t sum = 0;
                        for (uint32_t d = 0u; d < headSize; ++d)
                        {
                            sum += static_cast<int32_t>(qLocal[h * headSize + d]) *
                                   static_cast<int32_t>(keys[pos * kvDim + kh * headSize + d]);
                        }
                        scoreTile[t * 16u + h] = sum;
                        if (t == 0u || sum > tileMax[h])
                        {
                            tileMax[h] = sum;
                        }
                    }
                }
                gCounters[1] += (tlen * kvDim) >> 4u;

                // Step B1: Online max & rescale
                for (uint32_t h = 0u; h < numHeads; ++h)
                {
                    if (!gFlashMValid[h])
                    {
                        gFlashM[h] = tileMax[h];
                        gFlashMValid[h] = true;
                    }
                    else if (tileMax[h] > gFlashM[h])
                    {
                        const int32_t diff = tileMax[h] - gFlashM[h];
                        int32_t idx = requantize(diff, scoreRq);
                        if (idx < 0)
                        {
                            idx = 0;
                        }
                        const uint16_t alpha = (idx < 1024) ? gFlashExpLut[idx] : 0u;
                        gFlashL[h] = static_cast<uint32_t>(
                            (static_cast<uint64_t>(gFlashL[h]) * static_cast<uint64_t>(alpha) + 16384ull) >> 15u);
                        for (uint32_t d = 0u; d < headSize; ++d)
                        {
                            const size_t ai = h * headSize + d;
                            const int64_t prod = gFlashAcc[ai] * static_cast<int64_t>(alpha) + 16384ll;
                            gFlashAcc[ai] = signExtend40(prod >> 15);
                        }
                        gFlashM[h] = tileMax[h];
                    }
                }

                // Step B2: P-Compute
                for (uint32_t t = 0u; t < tlen; ++t)
                {
                    for (uint32_t h = 0u; h < numHeads; ++h)
                    {
                        const int32_t diff = gFlashM[h] - scoreTile[t * 16u + h];
                        int32_t idx = requantize(diff, scoreRq);
                        if (idx < 0)
                        {
                            idx = 0;
                        }
                        const uint16_t p = (idx < 1024) ? gFlashExpLut[idx] : 0u;
                        pTile[t * 16u + h] = p;
                        gFlashL[h] += static_cast<uint32_t>(p);
                    }
                }

                // Step C: V-Pass
                for (uint32_t t = 0u; t < tlen; ++t)
                {
                    const uint32_t pos = tileStart + t;
                    for (uint32_t h = 0u; h < numHeads; ++h)
                    {
                        const int64_t p = static_cast<int64_t>(pTile[t * 16u + h]);
                        const uint32_t kh = h / kvMul;
                        for (uint32_t d = 0u; d < headSize; ++d)
                        {
                            const size_t ai = h * headSize + d;
                            const int64_t vb = static_cast<int64_t>(values[pos * kvDim + kh * headSize + d]);
                            gFlashAcc[ai] = signExtend40(gFlashAcc[ai] + p * vb);
                        }
                    }
                }
                gCounters[1] += (tlen * kvDim) >> 4u;
            }

            // Step D: Finalize
            if (lastBlock)
            {
                for (uint32_t h = 0u; h < numHeads; ++h)
                {
                    const uint64_t invL =
                        (gFlashL[h] > 0u) ? ((uint64_t{1} << 47u) / static_cast<uint64_t>(gFlashL[h])) : 0ull;
                    for (uint32_t d = 0u; d < headSize; ++d)
                    {
                        const uint64_t prodU = static_cast<uint64_t>(gFlashAcc[h * headSize + d]) * invL;
                        const int64_t prodS = static_cast<int64_t>(prodU);
                        const int32_t norm32 = static_cast<int32_t>((prodS + (int64_t{1} << 31)) >> 32);
                        writeActI8(accAct + h * headSize + d, sat8(requantize(norm32, attendRq)));
                    }
                }
            }
            return STATUS_OK;
        }
        else if (op == 3u) // ATTN_FLASH_MQ
        {
            const bool firstBlock = ((gArgs[1] >> 16u) & 0x1u) != 0u;
            const bool lastBlock = ((gArgs[1] >> 17u) & 0x1u) != 0u;
            const uint32_t scoreRqS = static_cast<uint32_t>((gArgs[1] >> 18u) & 0x3Fu);
            const uint32_t attendRqS = static_cast<uint32_t>((gArgs[1] >> 24u) & 0x3Fu);
            const uint32_t expDdrHandle = static_cast<uint32_t>((gArgs[1] >> 32u) & 0xFFFFFFFFu);
            const Requant scoreRq = {static_cast<int32_t>(static_cast<uint32_t>(gArgs[2] & 0xFFFFFFFFu)),
                                     static_cast<int32_t>(scoreRqS)};
            const Requant attendRq = {static_cast<int32_t>(static_cast<uint32_t>(gArgs[2] >> 32u)),
                                      static_cast<int32_t>(attendRqS)};

            const uint64_t arg3 = gArgs[3];
            const uint32_t nq = static_cast<uint32_t>(arg3 & 0x7u) + 1u;
            const bool causalTail = ((arg3 >> 3u) & 0x1u) != 0u;
            const bool pagedMode = ((arg3 >> 4u) & 0x1u) != 0u;
            const uint32_t pageLenCode = static_cast<uint32_t>((arg3 >> 5u) & 0x3u);
            const bool useTreeMask = ((arg3 >> 7u) & 0x1u) != 0u;
            const uint32_t treeMask28 = static_cast<uint32_t>((arg3 >> 8u) & 0x0FFFFFFFu);
            const uint32_t kPtabAct = (rs1 & 0xFFFFu) | (static_cast<uint32_t>((arg3 >> 36u) & 1u) << 16u);
            const uint32_t vPtabAct = (rs2 & 0xFFFFu) | (static_cast<uint32_t>((arg3 >> 37u) & 1u) << 16u);

            if ((arg3 >> 38u) != 0ull || pageLenCode == 3u || (expDdrHandle & 0xFu) != 0u || (actBase & 0xFu) != 0u ||
                (actBase + nq * dim > ACT_BYTES) || blockLen < 1u || blockLen > 4096u ||
                (causalTail && blockLen < nq) || scoreRqS < 1u || scoreRqS > 62u || attendRqS < 1u ||
                attendRqS > 62u || (lastBlock && ((accAct & 0xFu) != 0u || (accAct + nq * dim > ACT_BYTES))))
            {
                return STATUS_BAD;
            }

            const uint32_t pageShift = (pageLenCode == 0u) ? 4u : ((pageLenCode == 1u) ? 5u : 6u);
            const uint32_t pageLen = 1u << pageShift;
            const uint32_t pageMask = pageLen - 1u;
            const uint32_t numPages = (blockLen + pageMask) >> pageShift;

            const int8_t* keysContig = nullptr;
            const int8_t* valsContig = nullptr;
            const int8_t* kPagePtrs[64] = {};
            const int8_t* vPagePtrs[64] = {};

            if (pagedMode)
            {
                if ((rs1 & 0xFFFF000Fu) != 0u || (rs2 & 0xFFFF000Fu) != 0u || blockLen > 64u * pageLen ||
                    (kPtabAct + numPages * 4u > ACT_BYTES) || (vPtabAct + numPages * 4u > ACT_BYTES))
                {
                    return STATUS_BAD;
                }
                for (uint32_t p = 0u; p < numPages; ++p)
                {
                    const uint32_t kh = static_cast<uint32_t>(readActI32(kPtabAct + p * 4u));
                    const uint32_t vh = static_cast<uint32_t>(readActI32(vPtabAct + p * 4u));
                    if ((kh & 0xFu) != 0u || (vh & 0xFu) != 0u)
                    {
                        return STATUS_BAD;
                    }
                    kPagePtrs[p] = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(kh));
                    vPagePtrs[p] = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(vh));
                    if (kPagePtrs[p] == nullptr || vPagePtrs[p] == nullptr)
                    {
                        return STATUS_BAD;
                    }
                }
            }
            else
            {
                if ((rs1 & 0xFu) != 0u || (rs2 & 0xFu) != 0u)
                {
                    return STATUS_BAD;
                }
                keysContig = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(rs1));
                valsContig = static_cast<const int8_t*>(NPUDriver::decodeHostPtr(rs2));
                if (keysContig == nullptr || valsContig == nullptr)
                {
                    return STATUS_BAD;
                }
            }

            const int32_t* expSrc = static_cast<const int32_t*>(NPUDriver::decodeHostPtr(expDdrHandle));
            if (expSrc == nullptr)
            {
                return STATUS_BAD;
            }

            // Load Q[0..nq-1]
            int8_t qLocal[8192] = {};
            for (uint32_t i = 0u; i < nq * dim; ++i)
            {
                qLocal[i] = readActI8(actBase + i);
            }

            // Cached exp_lut
            if (!gFlashExpValid || gFlashExpAddr != expDdrHandle)
            {
                for (uint32_t i = 0u; i < 1024u; ++i)
                {
                    gFlashExpLut[i] = static_cast<uint16_t>(static_cast<uint32_t>(expSrc[i]) & 0xFFFFu);
                }
                gFlashExpValid = true;
                gFlashExpAddr = expDdrHandle;
                gCounters[1] += 256u;
            }

            if (firstBlock)
            {
                memset(gFlashAcc, 0, nq * dim * sizeof(int64_t));
                for (uint32_t qi = 0u; qi < nq; ++qi)
                {
                    for (uint32_t h = 0u; h < 16u; ++h)
                    {
                        const uint32_t idx = qi * 16u + h;
                        gFlashMValid[idx] = false;
                        gFlashM[idx] = 0;
                        gFlashL[idx] = 0u;
                    }
                }
            }

            const uint32_t causalStart = blockLen - nq;
            constexpr uint32_t MACRO_LEN = 64u;
            constexpr uint32_t TILE_LEN_MQ = 16u;
            int32_t scoreTile[TILE_LEN_MQ * 16u];
            uint16_t pTile[8u * TILE_LEN_MQ * 16u];

            // 64-row macro-tile matches ATTN_FLASH (op=2, TILE_LEN=64) bit-exactly!
            for (uint32_t macroStart = 0u; macroStart < blockLen; macroStart += MACRO_LEN)
            {
                const uint32_t macroEnd =
                    (macroStart + MACRO_LEN < blockLen) ? (macroStart + MACRO_LEN) : blockLen;
                const uint32_t macroLen = macroEnd - macroStart;

                int32_t macroMax[8u * 16u] = {};
                bool macroValid[8u] = {};

                // Pass 1: Macro-max across all sub-tiles (<=16 rows, clamped to page boundary)
                uint32_t subStart = macroStart;
                uint32_t subCount = 0u;
                while (subStart < macroEnd)
                {
                    uint32_t tlen = macroEnd - subStart;
                    if (tlen > TILE_LEN_MQ) tlen = TILE_LEN_MQ;
                    const uint32_t pgIdx = subStart >> pageShift;
                    const uint32_t pgOff = subStart & pageMask;
                    if (pagedMode && (pageLen - pgOff < tlen)) tlen = pageLen - pgOff;

                    const int8_t* kTilePtr =
                        pagedMode ? (kPagePtrs[pgIdx] + pgOff * kvDim) : (keysContig + subStart * kvDim);
                    gCounters[1] += (tlen * kvDim) >> 4u;

                    for (uint32_t q = 0u; q < nq; ++q)
                    {
                        for (uint32_t t = 0u; t < tlen; ++t)
                        {
                            const bool allowed =
                                flashMaskAllowed(q, subStart + t, causalTail, causalStart, useTreeMask, treeMask28);
                            if (!allowed) continue;
                            for (uint32_t h = 0u; h < numHeads; ++h)
                            {
                                const uint32_t kh = h / kvMul;
                                int32_t sum = 0;
                                for (uint32_t d = 0u; d < headSize; ++d)
                                {
                                    sum += static_cast<int32_t>(qLocal[q * dim + h * headSize + d]) *
                                           static_cast<int32_t>(kTilePtr[t * kvDim + kh * headSize + d]);
                                }
                                if (!macroValid[q] || sum > macroMax[q * 16u + h])
                                {
                                    macroMax[q * 16u + h] = sum;
                                }
                            }
                            macroValid[q] = true;
                        }
                    }
                    subStart += tlen;
                    ++subCount;
                }

                // Step B1: Online max & rescale ONCE per 64-row macro-tile (bit-exact w/ op=2!)
                for (uint32_t q = 0u; q < nq; ++q)
                {
                    if (!macroValid[q]) continue;
                    for (uint32_t h = 0u; h < numHeads; ++h)
                    {
                        const uint32_t ml = q * 16u + h;
                        if (!gFlashMValid[ml])
                        {
                            gFlashM[ml] = macroMax[ml];
                            gFlashMValid[ml] = true;
                        }
                        else if (macroMax[ml] > gFlashM[ml])
                        {
                            int32_t idx = requantize(macroMax[ml] - gFlashM[ml], scoreRq);
                            if (idx < 0) idx = 0;
                            const uint16_t alpha = (idx < 1024) ? gFlashExpLut[idx] : 0u;
                            gFlashL[ml] = static_cast<uint32_t>(
                                (static_cast<uint64_t>(gFlashL[ml]) * static_cast<uint64_t>(alpha) + 16384ull) >> 15u);
                            for (uint32_t d = 0u; d < headSize; ++d)
                            {
                                const size_t ai = q * dim + h * headSize + d;
                                const int64_t prod = gFlashAcc[ai] * static_cast<int64_t>(alpha) + 16384ll;
                                gFlashAcc[ai] = signExtend40(prod >> 15);
                            }
                            gFlashM[ml] = macroMax[ml];
                        }
                    }
                }

                // Pass 2: P + V per sub-tile (single-sub macro-tile reuses buffered K!)
                const bool singleSub = (subCount == 1u) && (macroLen <= TILE_LEN_MQ);
                subStart = macroStart;
                while (subStart < macroEnd)
                {
                    uint32_t tlen = macroEnd - subStart;
                    if (tlen > TILE_LEN_MQ) tlen = TILE_LEN_MQ;
                    const uint32_t pgIdx = subStart >> pageShift;
                    const uint32_t pgOff = subStart & pageMask;
                    if (pagedMode && (pageLen - pgOff < tlen)) tlen = pageLen - pgOff;

                    const int8_t* kTilePtr =
                        pagedMode ? (kPagePtrs[pgIdx] + pgOff * kvDim) : (keysContig + subStart * kvDim);
                    const int8_t* vTilePtr =
                        pagedMode ? (vPagePtrs[pgIdx] + pgOff * kvDim) : (valsContig + subStart * kvDim);

                    if (!singleSub)
                    {
                        gCounters[1] += (tlen * kvDim) >> 4u;
                    }
                    gCounters[1] += (tlen * kvDim) >> 4u;

                    for (uint32_t q = 0u; q < nq; ++q)
                    {
                        for (uint32_t t = 0u; t < tlen; ++t)
                        {
                            for (uint32_t h = 0u; h < numHeads; ++h)
                            {
                                const uint32_t kh = h / kvMul;
                                int32_t sum = 0;
                                for (uint32_t d = 0u; d < headSize; ++d)
                                {
                                    sum += static_cast<int32_t>(qLocal[q * dim + h * headSize + d]) *
                                           static_cast<int32_t>(kTilePtr[t * kvDim + kh * headSize + d]);
                                }
                                scoreTile[t * 16u + h] = sum;
                            }
                        }
                        for (uint32_t t = 0u; t < tlen; ++t)
                        {
                            const bool allowed =
                                flashMaskAllowed(q, subStart + t, causalTail, causalStart, useTreeMask, treeMask28);
                            for (uint32_t h = 0u; h < numHeads; ++h)
                            {
                                const uint32_t ml = q * 16u + h;
                                uint16_t p = 0u;
                                if (allowed)
                                {
                                    int32_t idx = requantize(gFlashM[ml] - scoreTile[t * 16u + h], scoreRq);
                                    if (idx < 0) idx = 0;
                                    p = (idx < 1024) ? gFlashExpLut[idx] : 0u;
                                    gFlashL[ml] += static_cast<uint32_t>(p);
                                }
                                pTile[(q * TILE_LEN_MQ + t) * 16u + h] = p;
                            }
                        }
                    }

                    for (uint32_t q = 0u; q < nq; ++q)
                    {
                        for (uint32_t t = 0u; t < tlen; ++t)
                        {
                            for (uint32_t h = 0u; h < numHeads; ++h)
                            {
                                const int64_t p = static_cast<int64_t>(pTile[(q * TILE_LEN_MQ + t) * 16u + h]);
                                const uint32_t kh = h / kvMul;
                                for (uint32_t d = 0u; d < headSize; ++d)
                                {
                                    const size_t ai = q * dim + h * headSize + d;
                                    const int64_t vb = static_cast<int64_t>(vTilePtr[t * kvDim + kh * headSize + d]);
                                    gFlashAcc[ai] = signExtend40(gFlashAcc[ai] + p * vb);
                                }
                            }
                        }
                    }

                    subStart += tlen;
                }
            }

            // Step D: Finalize
            if (lastBlock)
            {
                for (uint32_t q = 0u; q < nq; ++q)
                {
                    for (uint32_t h = 0u; h < numHeads; ++h)
                    {
                        const uint32_t ml = q * 16u + h;
                        const uint64_t invL =
                            (gFlashL[ml] > 0u) ? ((uint64_t{1} << 47u) / static_cast<uint64_t>(gFlashL[ml])) : 0ull;
                        for (uint32_t d = 0u; d < headSize; ++d)
                        {
                            const uint64_t prodU = static_cast<uint64_t>(gFlashAcc[q * dim + h * headSize + d]) * invL;
                            const int64_t prodS = static_cast<int64_t>(prodU);
                            const int32_t norm32 = static_cast<int32_t>((prodS + (int64_t{1} << 31)) >> 32);
                            writeActI8(accAct + q * dim + h * headSize + d, sat8(requantize(norm32, attendRq)));
                        }
                    }
                }
            }
            return STATUS_OK;
        }

        return STATUS_BAD;
    }

} // namespace

uint32_t NPUDriver::encodeHostPtr(const void* ptr)
{
    if (ptr == nullptr)
    {
        return 0u;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const size_t slot = gHandleCursor;
    gHandleCursor = (gHandleCursor + 1u) % HANDLE_SLOTS;
    gHandleTable[slot] = addr;
    return HANDLE_TAG | (static_cast<uint32_t>(slot) << 4u) | static_cast<uint32_t>(addr & 0xFu);
}

void* NPUDriver::decodeHostPtr(uint32_t handle)
{
    if ((handle & HANDLE_MASK) != HANDLE_TAG)
    {
        return nullptr;
    }
    const size_t slot = (handle >> 4u) & (HANDLE_SLOTS - 1u);
    return reinterpret_cast<void*>(gHandleTable[slot]);
}

uint32_t softwareCustomInsn(uint32_t funct3, uint32_t funct7, uint32_t rs1, uint32_t rs2)
{
    if (!gFakeNpuEnabled)
    {
        return 0u;
    }

    const uint32_t f3 = funct3 & 0x7u;
    if (f3 == UNIT_SCALAR)
    {
        return rs1 + rs2 + funct7;
    }
    if (funct7 < 16u)
    {
        gArgs[funct7] = static_cast<uint64_t>(rs1) | (static_cast<uint64_t>(rs2) << 32u);
        return STATUS_OK;
    }
    if (funct7 < 64u)
    {
        return STATUS_BAD;
    }

    const bool isAsync = (funct7 & 0x20u) != 0u;
    const uint32_t op = funct7 & 0x1Fu;
    uint32_t res = STATUS_BAD;
    switch (f3)
    {
    case UNIT_SYS:
        if (isAsync && op == 5u)
        {
            res = STATUS_OK;
        }
        else
        {
            res = handleSys(op, rs1, rs2);
        }
        break;
    case UNIT_LINEAR:
        res = handleLinear(op, rs1, rs2);
        break;
    case UNIT_VEC:
        res = handleVec(op, rs1, rs2);
        break;
    case UNIT_ATTN:
        res = handleAttn(op, rs1, rs2);
        break;
    default:
        res = STATUS_BAD;
        break;
    }

    if (isAsync)
    {
        const uint32_t err = (res >> 30u) & 0x3u;
        if (gStickyErr == 0u && err != 0u)
        {
            gStickyErr = err;
        }
        gLastAsyncVal = res & 0x3FFFFFFFu;
        return STATUS_OK;
    }
    return res;
}
