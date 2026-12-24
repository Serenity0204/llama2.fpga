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
    constexpr uint32_t UNIT_ATTN = 6u;
    constexpr uint32_t UNIT_SYS = 7u;

    constexpr uint32_t NVEC = 4u;
    constexpr uint32_t ACT_KB = 32u;
    constexpr uint32_t ACT_BYTES = ACT_KB * 1024u;
    constexpr uint32_t INFO_WORD = (0x4E05u << 16u) | (NVEC << 8u) | ACT_KB;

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
            return gCounters[rs1 & 0x3u] & 0x3FFFFFFFu;
        case 2u: // CLEAR_COUNTERS
            memset(gCounters, 0, sizeof(gCounters));
            return STATUS_OK;
        case 3u: // DMA_LOAD
        case 4u: // DMA_STORE
        {
            const uint32_t actOffset = rs2 & 0xFFFFu;
            const uint32_t bytes = (rs2 >> 16u) & 0xFFFFu;
            if ((rs1 & 0xFu) != 0u || (actOffset & 0xFu) != 0u || (bytes & 0xFu) != 0u || bytes == 0u ||
                actOffset + bytes > ACT_BYTES)
            {
                return STATUS_BAD;
            }
            void* ddrPtr = NPUDriver::decodeHostPtr(rs1);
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
        default:
            return STATUS_BAD;
        }
    }

    uint32_t handleLinear(uint32_t op, uint32_t mode)
    {
        if (op != 0u)
        {
            return STATUS_BAD;
        }

        const uint32_t wDdrHandle = static_cast<uint32_t>(gArgs[0] & 0xFFFFFFFFu);
        const uint32_t ddrOutHandle = static_cast<uint32_t>((gArgs[0] >> 32u) & 0xFFFFFFFFu);
        const uint32_t rows = static_cast<uint32_t>(gArgs[1] & 0xFFFFFFFFu);
        const uint32_t cols = static_cast<uint32_t>((gArgs[1] >> 32u) & 0xFFFFFFFFu);
        const uint32_t xAct = static_cast<uint32_t>(gArgs[2] & 0xFFFFu);
        const uint32_t xStride = static_cast<uint32_t>((gArgs[2] >> 16u) & 0xFFFFu);
        const uint32_t outAct = static_cast<uint32_t>((gArgs[2] >> 32u) & 0xFFFFu);
        const uint32_t outStride = static_cast<uint32_t>((gArgs[2] >> 48u) & 0xFFFFu);

        const uint32_t epi = mode & 0x7u;
        const bool isInt4 = ((mode >> 3u) & 0x1u) != 0u;
        const uint32_t gshiftC = (mode >> 4u) & 0x3u;
        const uint32_t nvecM1 = (mode >> 8u) & 0xFu;
        const uint32_t nvec = nvecM1 + 1u;

        if (epi > 4u || (isInt4 && gshiftC > 2u) || nvecM1 >= NVEC || rows < 1u || rows > 65535u || cols < 32u ||
            cols > 2048u || (cols & 31u) != 0u || (wDdrHandle & 0xFu) != 0u || (xAct & 0xFu) != 0u ||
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
            if ((outAct & 0xFu) != 0u || (outAct + 16u > ACT_BYTES))
            {
                return STATUS_BAD;
            }
        }

        const uint32_t gshift = gshiftC + 5u;
        const uint32_t scaleBytes = isInt4 ? (((cols >> gshift) + 15u) & ~15u) : 0u;
        const uint32_t weightBytes = isInt4 ? (cols / 2u) : cols;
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

                if (!isInt4)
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

    uint32_t handleAttn(uint32_t op, uint32_t rs1, uint32_t rs2)
    {
        const uint32_t actBase = static_cast<uint32_t>(gArgs[0] & 0xFFFFu);
        const uint32_t blockLen = static_cast<uint32_t>((gArgs[0] >> 16u) & 0xFFFFu);
        const uint32_t kvMul = static_cast<uint32_t>((gArgs[0] >> 32u) & 0xFFu);
        const uint32_t numHeads = static_cast<uint32_t>((gArgs[0] >> 40u) & 0xFFu);
        const uint32_t headSize = static_cast<uint32_t>((gArgs[0] >> 48u) & 0xFFFFu);
        const uint32_t accAct = static_cast<uint32_t>(gArgs[1] & 0xFFFFu);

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

    const uint32_t op = funct7 & 0x3Fu;
    switch (f3)
    {
    case UNIT_SYS:
        return handleSys(op, rs1, rs2);
    case UNIT_LINEAR:
        return handleLinear(op, rs1);
    case UNIT_ATTN:
        return handleAttn(op, rs1, rs2);
    default:
        return STATUS_BAD;
    }
}
