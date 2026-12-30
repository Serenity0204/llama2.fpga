#include "hal/NPUDriver.hpp"

#include "hal/CustomInsn.hpp"

namespace
{

    constexpr uint32_t UNIT_SCALAR = 0u;
    constexpr uint32_t UNIT_LINEAR = 4u;
    constexpr uint32_t UNIT_VEC = 5u;
    constexpr uint32_t UNIT_ATTN = 6u;
    constexpr uint32_t UNIT_SYS = 7u;

    constexpr uint32_t ARG_0 = 0u;
    constexpr uint32_t ARG_1 = 1u;
    constexpr uint32_t ARG_2 = 2u;
    constexpr uint32_t ARG_3 = 3u;

    constexpr uint32_t RUN_BASE = 64u;
    constexpr uint32_t ASYNC_BIT = 32u; // funct7[5] = 1 for non-blocking enqueue

    constexpr uint32_t SYS_INFO = RUN_BASE + 0u;
    constexpr uint32_t SYS_COUNTER = RUN_BASE + 1u;
    constexpr uint32_t SYS_CLEAR_COUNTERS = RUN_BASE + 2u;
    constexpr uint32_t SYS_DMA_LOAD = RUN_BASE + 3u;
    constexpr uint32_t SYS_DMA_STORE = RUN_BASE + 4u;
    constexpr uint32_t SYS_WAIT = RUN_BASE + 5u;

    constexpr uint32_t SYS_DMA_LOAD_ASYNC = SYS_DMA_LOAD | ASYNC_BIT;
    constexpr uint32_t SYS_DMA_STORE_ASYNC = SYS_DMA_STORE | ASYNC_BIT;

    constexpr uint32_t LINEAR_RUN = RUN_BASE + 0u;
    constexpr uint32_t LINEAR_RUN_ASYNC = LINEAR_RUN | ASYNC_BIT;

    constexpr uint32_t VEC_RMSNORM = RUN_BASE + 0u;
    constexpr uint32_t VEC_ROPE = RUN_BASE + 1u;
    constexpr uint32_t VEC_SWIGLU8 = RUN_BASE + 2u;
    constexpr uint32_t VEC_SWIGLU16_DYN = RUN_BASE + 3u;
    constexpr uint32_t VEC_RES_ADD32 = RUN_BASE + 4u;
    constexpr uint32_t VEC_REQUANT = RUN_BASE + 5u;
    constexpr uint32_t VEC_EMBED = RUN_BASE + 6u;

    constexpr uint32_t ATTN_SCORES = RUN_BASE + 0u;
    constexpr uint32_t ATTN_VALUES = RUN_BASE + 1u;
    constexpr uint32_t ATTN_FLASH = RUN_BASE + 2u;
    constexpr uint32_t ATTN_FLASH_MQ = RUN_BASE + 3u;

    uint32_t addrToU32(const void* ptr)
    {
#if defined(__riscv)
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
#else
        return NPUDriver::encodeHostPtr(ptr);
#endif
    }

    uint64_t packAttnArg0(uint32_t actBase, int blockLen, int kvMul, int numHeads, int headSize)
    {
        return static_cast<uint64_t>(actBase & 0xFFFFu) |
               (static_cast<uint64_t>(static_cast<uint16_t>(blockLen)) << 16u) |
               (static_cast<uint64_t>(static_cast<uint8_t>(kvMul)) << 32u) |
               (static_cast<uint64_t>(static_cast<uint8_t>(numHeads)) << 40u) |
               (static_cast<uint64_t>(static_cast<uint16_t>(headSize)) << 48u);
    }

    uint32_t packVecRs1(uint32_t stride0, uint32_t stride1)
    {
        return (stride0 & 0xFFFFu) | ((stride1 & 0xFFFFu) << 16u);
    }

    uint32_t packVecRs2(int numVecs, uint32_t act0, uint32_t act1, uint32_t act2, uint32_t tmpAct, uint32_t stride2)
    {
        const uint32_t nvecM1 = (numVecs <= 1) ? 0u : static_cast<uint32_t>(numVecs - 1);
        const uint32_t banks = ((act0 >> 16u) & 1u) | (((act1 >> 16u) & 1u) << 1u) | (((act2 >> 16u) & 1u) << 2u) |
                               (((tmpAct >> 16u) & 1u) << 3u);
        return (nvecM1 & 0xFu) | (banks << 4u) | ((stride2 & 0xFFFFu) << 8u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchLinear(const NPUDriver::LinearCmd& cmd, bool& validOut)
    {
        if (cmd.matrix == nullptr || cmd.numVecs < 1 || cmd.numVecs > NPUDriver::maxVectors())
        {
            validOut = false;
            return 0u;
        }

        const QuantMatrix& w = *cmd.matrix;
        const uint32_t isInt4 = (w.wbits == 4) ? 1u : 0u;
        const uint32_t isInt6 = (w.wbits == 6) ? 1u : 0u;
        if (w.wbits != 8 && w.wbits != 6 && w.wbits != 4)
        {
            validOut = false;
            return 0u;
        }
        if (isInt6 != 0u && !NPUDriver::isV7())
        {
            validOut = false;
            return 0u;
        }
        if (isInt4 != 0u && (w.gshift < 5 || w.gshift > 7))
        {
            validOut = false;
            return 0u;
        }

        const uint32_t gshiftCode = isInt4 != 0u ? static_cast<uint32_t>(w.gshift - 5) : 0u;
        const uint32_t epiCode = static_cast<uint32_t>(cmd.epilogue);
        const uint32_t nvecM1 = static_cast<uint32_t>(cmd.numVecs - 1);
        const uint32_t xHi = (cmd.xAct >> 16u) & 1u;
        const uint32_t outHi = (cmd.outAct >> 16u) & 1u;
        const uint32_t mode = epiCode | (isInt4 << 3u) | (gshiftCode << 4u) | (isInt6 << 6u) | (nvecM1 << 8u) |
                              (xHi << 12u) | (outHi << 13u) | (static_cast<uint32_t>(cmd.res32ShiftDirs) << 14u);

        const uint32_t wDdr = addrToU32(w.data.data());
        const uint32_t ddrOut = addrToU32(cmd.ddrOut);
        const uint32_t rows = static_cast<uint32_t>(w.rows);
        const uint32_t cols = static_cast<uint32_t>(w.cols);
        const uint32_t xPack = (cmd.xAct & 0xFFFFu) | (static_cast<uint32_t>(cmd.xStride) << 16u);
        const uint32_t outPack = (cmd.outAct & 0xFFFFu) | (static_cast<uint32_t>(cmd.outStride) << 16u);

        CustomInsn::exec<UNIT_SYS, ARG_0>(wDdr, ddrOut);
        CustomInsn::exec<UNIT_SYS, ARG_1>(rows, cols);
        CustomInsn::exec<UNIT_SYS, ARG_2>(xPack, outPack);
        validOut = true;
        return CustomInsn::exec<UNIT_LINEAR, Funct7>(mode, cmd.res32Shifts);
    }

    void writeArg64(uint32_t idx, uint64_t val)
    {
        const uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFull);
        const uint32_t hi = static_cast<uint32_t>(val >> 32u);
        if (idx == 0u)
        {
            CustomInsn::exec<UNIT_SYS, ARG_0>(lo, hi);
        }
        else if (idx == 1u)
        {
            CustomInsn::exec<UNIT_SYS, ARG_1>(lo, hi);
        }
        else if (idx == 2u)
        {
            CustomInsn::exec<UNIT_SYS, ARG_2>(lo, hi);
        }
        else
        {
            CustomInsn::exec<UNIT_SYS, ARG_3>(lo, hi);
        }
    }

    uint64_t packRequant(Requant rq)
    {
        return static_cast<uint64_t>(static_cast<uint32_t>(rq.m)) |
               (static_cast<uint64_t>(static_cast<uint32_t>(rq.s)) << 32u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecRmsNorm(const NPUDriver::VecRmsNormCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.xAct & 0xFFFFu) |
                              (static_cast<uint64_t>(cmd.outAct & 0xFFFFu) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 32u) |
                              (cmd.isInt32 ? (uint64_t{1} << 48u) : 0ull);
        const uint64_t arg1 = static_cast<uint64_t>(addrToU32(cmd.normRqDdr)) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(cmd.eps)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        return CustomInsn::exec<UNIT_VEC, Funct7>(packVecRs1(cmd.stride0, cmd.stride1),
                                                  packVecRs2(cmd.numVecs, cmd.xAct, cmd.outAct, 0u, 0u, 0u));
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecRope(const NPUDriver::VecRopeCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.inAct & 0xFFFFu) |
                              (static_cast<uint64_t>(cmd.outAct & 0xFFFFu) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.dim)) << 32u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.headSize)) << 48u);
        writeArg64(0u, arg0);
        writeArg64(1u, static_cast<uint64_t>(addrToU32(cmd.cosSinDdr)));
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(
            packVecRs1(cmd.stride0, cmd.stride1),
            packVecRs2(cmd.numVecs, cmd.inAct, cmd.outAct, 0u, 0u, cmd.cosSinStride));
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecSwiglu8(const NPUDriver::VecSwiglu8Cmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.h1Act & 0xFFFFu) |
                              (static_cast<uint64_t>(cmd.h3Act & 0xFFFFu) << 16u) |
                              (static_cast<uint64_t>(cmd.outAct & 0xFFFFu) << 32u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 48u);
        writeArg64(0u, arg0);
        writeArg64(1u, static_cast<uint64_t>(addrToU32(cmd.lut256Ddr)));
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(
            packVecRs1(cmd.stride0, cmd.stride1),
            packVecRs2(cmd.numVecs, cmd.h1Act, cmd.h3Act, cmd.outAct, 0u, cmd.stride2));
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecSwiglu16Dyn(const NPUDriver::VecSwiglu16DynCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.h1Act & 0xFFFFu) |
                              (static_cast<uint64_t>(cmd.h3Act & 0xFFFFu) << 16u) |
                              (static_cast<uint64_t>(cmd.outAct & 0xFFFFu) << 32u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 48u);
        const uint64_t arg1 = static_cast<uint64_t>(addrToU32(cmd.lut257Ddr)) |
                              (static_cast<uint64_t>(cmd.tmpAct & 0xFFFFu) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(
            packVecRs1(cmd.stride0, cmd.stride1),
            packVecRs2(cmd.numVecs, cmd.h1Act, cmd.h3Act, cmd.outAct, cmd.tmpAct, cmd.stride2));
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecResAdd32(const NPUDriver::VecResAdd32Cmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.x32Act & 0xFFFFu) |
                              (static_cast<uint64_t>(cmd.deltaAct & 0xFFFFu) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 32u) |
                              (cmd.deltaFromDdr ? (uint64_t{1} << 48u) : 0ull);
        const uint64_t arg1 = static_cast<uint64_t>(addrToU32(cmd.deltaDdr)) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(cmd.shiftK)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        return CustomInsn::exec<UNIT_VEC, Funct7>(
            packVecRs1(cmd.stride0, cmd.stride1),
            packVecRs2(cmd.numVecs, cmd.x32Act, cmd.deltaAct, 0u, 0u, cmd.ddrStride));
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecRequant(const NPUDriver::VecRequantCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.in32Act & 0xFFFFu) |
                              (static_cast<uint64_t>(cmd.out8Act & 0xFFFFu) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(packVecRs1(cmd.stride0, cmd.stride1),
                                                  packVecRs2(cmd.numVecs, cmd.in32Act, cmd.out8Act, 0u, 0u, 0u));
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecEmbed(const NPUDriver::VecEmbedCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.outAct & 0xFFFFu) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.dim)) << 16u) |
                              (cmd.isInt32 ? (uint64_t{1} << 48u) : 0ull);
        writeArg64(0u, arg0);
        writeArg64(1u, static_cast<uint64_t>(addrToU32(cmd.rowDdr)));
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, packVecRs2(1, cmd.outAct, 0u, 0u, 0u, 0u));
    }

} // namespace

int32_t NPUDriver::decodeSigned30(uint32_t val)
{
    const uint32_t v30 = val & 0x3FFFFFFFu;
    return (v30 & 0x20000000u) != 0u ? static_cast<int32_t>(v30 | 0xC0000000u) : static_cast<int32_t>(v30);
}

void NPUDriver::packRes32Shifts(const int* shifts, int n, uint32_t& magsOut, uint8_t& dirsOut)
{
    uint32_t mags = 0u;
    uint8_t dirs = 0u;
    const int lim = (n > NPU_MAX_NVEC) ? NPU_MAX_NVEC : n;
    for (int j = 0; j < lim; ++j)
    {
        const int k = shifts[j];
        if (k > 0)
        {
            mags |= (static_cast<uint32_t>(k & 0xF) << (4u * static_cast<uint32_t>(j)));
            dirs |= static_cast<uint8_t>(1u << static_cast<uint32_t>(j));
        }
        else if (k < 0)
        {
            mags |= (static_cast<uint32_t>((-k) & 0xF) << (4u * static_cast<uint32_t>(j)));
        }
    }
    magsOut = mags;
    dirsOut = dirs;
}

uint32_t NPUDriver::setTreeMaskBit(uint32_t mask, int q, int kLocal, bool allow)
{
    if (q < 1 || q > 7 || kLocal < 0 || kLocal >= q)
    {
        return mask;
    }
    const uint32_t bit = static_cast<uint32_t>((q * (q - 1)) / 2 + kLocal);
    if (allow)
    {
        return mask | (1u << bit);
    }
    return mask & ~(1u << bit);
}

uint32_t NPUDriver::queryInfo()
{
    return CustomInsn::exec<UNIT_SYS, SYS_INFO>(0u, 0u);
}

NPUResult NPUDriver::decodeResult(uint32_t raw)
{
    NPUResult res = {};
    res.status = static_cast<NPUStatus>((raw >> 30u) & 0x3u);
    res.value = raw & 0x3FFFFFFFu;
    return res;
}

bool NPUDriver::isPresent()
{
#if defined(__riscv) && defined(CFU_SOFTWARE_DEFINED)
    return false;
#else
    const uint32_t info = queryInfo();
    const uint32_t magic = (info >> 16u) & 0xFFFFu;
    const uint32_t nvec = (info >> 8u) & 0xFFu;
    return ((magic == NPU_MAGIC_V5) || (magic == NPU_MAGIC_V6) || (magic == NPU_MAGIC_V7) || (magic == NPU_MAGIC_V8)) &&
           (nvec > 0u);
#endif
}

bool NPUDriver::isV6()
{
#if defined(__riscv) && defined(CFU_SOFTWARE_DEFINED)
    return false;
#else
    const uint32_t info = queryInfo();
    const uint32_t magic = (info >> 16u) & 0xFFFFu;
    return (magic == NPU_MAGIC_V6) || (magic == NPU_MAGIC_V7) || (magic == NPU_MAGIC_V8);
#endif
}

bool NPUDriver::isV7()
{
#if defined(__riscv) && defined(CFU_SOFTWARE_DEFINED)
    return false;
#else
    const uint32_t info = queryInfo();
    const uint32_t magic = (info >> 16u) & 0xFFFFu;
    return (magic == NPU_MAGIC_V7) || (magic == NPU_MAGIC_V8);
#endif
}

bool NPUDriver::isV8()
{
#if defined(__riscv) && defined(CFU_SOFTWARE_DEFINED)
    return false;
#else
    const uint32_t info = queryInfo();
    const uint32_t magic = (info >> 16u) & 0xFFFFu;
    return magic == NPU_MAGIC_V8;
#endif
}

int NPUDriver::maxVectors()
{
    const uint32_t info = queryInfo();
    return static_cast<int>((info >> 8u) & 0xFFu);
}

int NPUDriver::actBytes()
{
    const uint32_t info = queryInfo();
    const int kb = static_cast<int>(info & 0xFFu);
    return kb * 1024;
}

uint32_t NPUDriver::scalarTest(uint32_t a, uint32_t b)
{
    return CustomInsn::exec<UNIT_SCALAR, 0u>(a, b);
}

uint32_t NPUDriver::readCounter(NPUCounter counter)
{
    const uint32_t raw = CustomInsn::exec<UNIT_SYS, SYS_COUNTER>(static_cast<uint32_t>(counter), 0u);
    return raw & 0x3FFFFFFFu;
}

uint32_t NPUDriver::readVecShifts()
{
    return CustomInsn::exec<UNIT_SYS, SYS_COUNTER>(static_cast<uint32_t>(NPUCounter::VecShifts), 0u);
}

uint8_t NPUDriver::readVecShiftDirs()
{
    return static_cast<uint8_t>(
        CustomInsn::exec<UNIT_SYS, SYS_COUNTER>(static_cast<uint32_t>(NPUCounter::VecShiftDirs), 0u) & 0xFFu);
}

void NPUDriver::clearCounters()
{
    (void)CustomInsn::exec<UNIT_SYS, SYS_CLEAR_COUNTERS>(0u, 0u);
}

NPUResult NPUDriver::wait()
{
    if (!isV6())
    {
        return {NPUStatus::Ok, 0u};
    }
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_WAIT>(0u, 0u));
}

NPUResult NPUDriver::dmaLoad(uint32_t actOffset, const void* ddrSrc, uint16_t bytes)
{
    const uint32_t rs1 = addrToU32(ddrSrc) | ((actOffset >> 16u) & 1u);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | (actOffset & 0xFFFFu);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_LOAD>(rs1, rs2));
}

NPUResult NPUDriver::dmaStore(void* ddrDst, uint32_t actOffset, uint16_t bytes)
{
    const uint32_t rs1 = addrToU32(ddrDst) | ((actOffset >> 16u) & 1u);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | (actOffset & 0xFFFFu);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_STORE>(rs1, rs2));
}

NPUResult NPUDriver::dmaLoadAsync(uint32_t actOffset, const void* ddrSrc, uint16_t bytes)
{
    if (!isV6())
    {
        return dmaLoad(actOffset, ddrSrc, bytes);
    }
    const uint32_t rs1 = addrToU32(ddrSrc) | ((actOffset >> 16u) & 1u);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | (actOffset & 0xFFFFu);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_LOAD_ASYNC>(rs1, rs2));
}

NPUResult NPUDriver::dmaStoreAsync(void* ddrDst, uint32_t actOffset, uint16_t bytes)
{
    if (!isV6())
    {
        return dmaStore(ddrDst, actOffset, bytes);
    }
    const uint32_t rs1 = addrToU32(ddrDst) | ((actOffset >> 16u) & 1u);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | (actOffset & 0xFFFFu);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_STORE_ASYNC>(rs1, rs2));
}

NPUResult NPUDriver::linear(const LinearCmd& cmd)
{
    bool valid = false;
    const uint32_t raw = dispatchLinear<LINEAR_RUN>(cmd, valid);
    if (!valid)
    {
        return {NPUStatus::BadConfig, 0u};
    }
    return decodeResult(raw);
}

NPUResult NPUDriver::linearAsync(const LinearCmd& cmd)
{
    if (!isV6())
    {
        return linear(cmd);
    }
    bool valid = false;
    const uint32_t raw = dispatchLinear<LINEAR_RUN_ASYNC>(cmd, valid);
    if (!valid)
    {
        return {NPUStatus::BadConfig, 0u};
    }
    return decodeResult(raw);
}

NPUResult NPUDriver::vecRmsNorm(const VecRmsNormCmd& cmd)
{
    return decodeResult(dispatchVecRmsNorm<VEC_RMSNORM>(cmd));
}

NPUResult NPUDriver::vecRmsNormAsync(const VecRmsNormCmd& cmd)
{
    if (!isV6()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecRmsNorm<VEC_RMSNORM | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::vecRope(const VecRopeCmd& cmd)
{
    return decodeResult(dispatchVecRope<VEC_ROPE>(cmd));
}

NPUResult NPUDriver::vecRopeAsync(const VecRopeCmd& cmd)
{
    if (!isV6()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecRope<VEC_ROPE | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::vecSwiglu8(const VecSwiglu8Cmd& cmd)
{
    return decodeResult(dispatchVecSwiglu8<VEC_SWIGLU8>(cmd));
}

NPUResult NPUDriver::vecSwiglu8Async(const VecSwiglu8Cmd& cmd)
{
    if (!isV6()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecSwiglu8<VEC_SWIGLU8 | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::vecSwiglu16Dyn(const VecSwiglu16DynCmd& cmd)
{
    return decodeResult(dispatchVecSwiglu16Dyn<VEC_SWIGLU16_DYN>(cmd));
}

NPUResult NPUDriver::vecSwiglu16DynAsync(const VecSwiglu16DynCmd& cmd)
{
    if (!isV6()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecSwiglu16Dyn<VEC_SWIGLU16_DYN | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::vecResAdd32(const VecResAdd32Cmd& cmd)
{
    return decodeResult(dispatchVecResAdd32<VEC_RES_ADD32>(cmd));
}

NPUResult NPUDriver::vecResAdd32Async(const VecResAdd32Cmd& cmd)
{
    if (!isV6()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecResAdd32<VEC_RES_ADD32 | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::vecRequant(const VecRequantCmd& cmd)
{
    return decodeResult(dispatchVecRequant<VEC_REQUANT>(cmd));
}

NPUResult NPUDriver::vecRequantAsync(const VecRequantCmd& cmd)
{
    if (!isV6()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecRequant<VEC_REQUANT | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::vecEmbed(const VecEmbedCmd& cmd)
{
    if (!isV8()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecEmbed<VEC_EMBED>(cmd));
}

NPUResult NPUDriver::vecEmbedAsync(const VecEmbedCmd& cmd)
{
    if (!isV8()) return {NPUStatus::BadConfig, 0u};
    return decodeResult(dispatchVecEmbed<VEC_EMBED | ASYNC_BIT>(cmd));
}

NPUResult NPUDriver::attnScores(const AttnScoresCmd& cmd)
{
    const uint64_t arg0 = packAttnArg0(cmd.qAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
    CustomInsn::exec<UNIT_SYS, ARG_0>(static_cast<uint32_t>(arg0), static_cast<uint32_t>(arg0 >> 32u));
    CustomInsn::exec<UNIT_SYS, ARG_1>(((cmd.qAct >> 16u) & 1u) << 30u, 0u);
    return decodeResult(CustomInsn::exec<UNIT_ATTN, ATTN_SCORES>(addrToU32(cmd.keysDdr), addrToU32(cmd.scoresDdr)));
}

NPUResult NPUDriver::attnValues(const AttnValuesCmd& cmd)
{
    const uint64_t arg0 = packAttnArg0(cmd.probsAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
    const uint32_t arg1Lo =
        (cmd.accAct & 0xFFFFu) | (((cmd.probsAct >> 16u) & 1u) << 30u) | (((cmd.accAct >> 16u) & 1u) << 31u);
    CustomInsn::exec<UNIT_SYS, ARG_0>(static_cast<uint32_t>(arg0), static_cast<uint32_t>(arg0 >> 32u));
    CustomInsn::exec<UNIT_SYS, ARG_1>(arg1Lo, 0u);
    return decodeResult(CustomInsn::exec<UNIT_ATTN, ATTN_VALUES>(addrToU32(cmd.valuesDdr), cmd.accumulate ? 1u : 0u));
}

namespace
{

    template <uint32_t Funct7>
    uint32_t dispatchAttnFlash(const NPUDriver::AttnFlashCmd& cmd)
    {
        const uint64_t arg0 = packAttnArg0(cmd.qAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
        const uint32_t arg1Lo = (cmd.outAct & 0xFFFFu) | (cmd.firstBlock ? (1u << 16u) : 0u) |
                                (cmd.lastBlock ? (1u << 17u) : 0u) |
                                ((static_cast<uint32_t>(cmd.scoreRq.s) & 0x3Fu) << 18u) |
                                ((static_cast<uint32_t>(cmd.attendRq.s) & 0x3Fu) << 24u) |
                                (((cmd.qAct >> 16u) & 1u) << 30u) | (((cmd.outAct >> 16u) & 1u) << 31u);
        const uint32_t arg1Hi = addrToU32(cmd.expLutDdr);
        const uint64_t arg1 = static_cast<uint64_t>(arg1Lo) | (static_cast<uint64_t>(arg1Hi) << 32u);
        const uint64_t arg2 = static_cast<uint64_t>(static_cast<uint32_t>(cmd.scoreRq.m)) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(cmd.attendRq.m)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        writeArg64(2u, arg2);
        return CustomInsn::exec<UNIT_ATTN, Funct7>(addrToU32(cmd.keysDdr), addrToU32(cmd.valuesDdr));
    }

} // namespace

NPUResult NPUDriver::attnFlash(const AttnFlashCmd& cmd)
{
    return decodeResult(dispatchAttnFlash<ATTN_FLASH>(cmd));
}

NPUResult NPUDriver::attnFlashAsync(const AttnFlashCmd& cmd)
{
    if (!isV6())
    {
        return {NPUStatus::BadConfig, 0u};
    }
    return decodeResult(dispatchAttnFlash<ATTN_FLASH | ASYNC_BIT>(cmd));
}

namespace
{

    template <uint32_t Funct7>
    uint32_t dispatchAttnFlashMq(const NPUDriver::AttnFlashMqCmd& cmd)
    {
        const uint32_t nqM1 = (cmd.numQueries >= 1 && cmd.numQueries <= 8)
                                  ? static_cast<uint32_t>(cmd.numQueries - 1)
                                  : 0u;
        const uint64_t arg0 = packAttnArg0(cmd.qAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
        const uint32_t arg1Lo = (cmd.outAct & 0xFFFFu) | (cmd.firstBlock ? (1u << 16u) : 0u) |
                                (cmd.lastBlock ? (1u << 17u) : 0u) |
                                ((static_cast<uint32_t>(cmd.scoreRq.s) & 0x3Fu) << 18u) |
                                ((static_cast<uint32_t>(cmd.attendRq.s) & 0x3Fu) << 24u) |
                                (((cmd.qAct >> 16u) & 1u) << 30u) | (((cmd.outAct >> 16u) & 1u) << 31u);
        const uint32_t arg1Hi = addrToU32(cmd.expLutDdr);
        const uint64_t arg1 = static_cast<uint64_t>(arg1Lo) | (static_cast<uint64_t>(arg1Hi) << 32u);
        const uint64_t arg2 = static_cast<uint64_t>(static_cast<uint32_t>(cmd.scoreRq.m)) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(cmd.attendRq.m)) << 32u);
        const uint64_t arg3 = static_cast<uint64_t>(nqM1 & 0x7u) |
                              (cmd.causalTail ? (1ull << 3u) : 0ull) |
                              (cmd.pagedMode ? (1ull << 4u) : 0ull) |
                              (static_cast<uint64_t>(cmd.pageLenCode & 0x3u) << 5u) |
                              (cmd.useTreeMask ? (1ull << 7u) : 0ull) |
                              (static_cast<uint64_t>(cmd.treeMask28 & 0x0FFFFFFFu) << 8u) |
                              (cmd.pagedMode ? (static_cast<uint64_t>((cmd.kPtabAct >> 16u) & 1u) << 36u) : 0ull) |
                              (cmd.pagedMode ? (static_cast<uint64_t>((cmd.vPtabAct >> 16u) & 1u) << 37u) : 0ull);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        writeArg64(2u, arg2);
        writeArg64(3u, arg3);
        const uint32_t rs1 = cmd.pagedMode ? (cmd.kPtabAct & 0xFFFFu) : addrToU32(cmd.keysDdr);
        const uint32_t rs2 = cmd.pagedMode ? (cmd.vPtabAct & 0xFFFFu) : addrToU32(cmd.valuesDdr);
        return CustomInsn::exec<UNIT_ATTN, Funct7>(rs1, rs2);
    }

} // namespace

NPUResult NPUDriver::attnFlashMq(const AttnFlashMqCmd& cmd)
{
    if (!isV8() || cmd.numQueries < 1 || cmd.numQueries > 8)
    {
        return {NPUStatus::BadConfig, 0u};
    }
    return decodeResult(dispatchAttnFlashMq<ATTN_FLASH_MQ>(cmd));
}

NPUResult NPUDriver::attnFlashMqAsync(const AttnFlashMqCmd& cmd)
{
    if (!isV8() || cmd.numQueries < 1 || cmd.numQueries > 8)
    {
        return {NPUStatus::BadConfig, 0u};
    }
    return decodeResult(dispatchAttnFlashMq<ATTN_FLASH_MQ | ASYNC_BIT>(cmd));
}
