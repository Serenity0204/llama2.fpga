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

    constexpr uint32_t ATTN_SCORES = RUN_BASE + 0u;
    constexpr uint32_t ATTN_VALUES = RUN_BASE + 1u;
    constexpr uint32_t ATTN_FLASH = RUN_BASE + 2u;

    uint32_t addrToU32(const void* ptr)
    {
#if defined(__riscv)
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
#else
        return NPUDriver::encodeHostPtr(ptr);
#endif
    }

    uint64_t packAttnArg0(uint16_t actBase, int blockLen, int kvMul, int numHeads, int headSize)
    {
        return static_cast<uint64_t>(actBase) | (static_cast<uint64_t>(static_cast<uint16_t>(blockLen)) << 16u) |
               (static_cast<uint64_t>(static_cast<uint8_t>(kvMul)) << 32u) |
               (static_cast<uint64_t>(static_cast<uint8_t>(numHeads)) << 40u) |
               (static_cast<uint64_t>(static_cast<uint16_t>(headSize)) << 48u);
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
        const uint32_t mode = epiCode | (isInt4 << 3u) | (gshiftCode << 4u) | (isInt6 << 6u) | (nvecM1 << 8u);

        const uint32_t wDdr = addrToU32(w.data.data());
        const uint32_t ddrOut = addrToU32(cmd.ddrOut);
        const uint32_t rows = static_cast<uint32_t>(w.rows);
        const uint32_t cols = static_cast<uint32_t>(w.cols);
        const uint32_t xPack = static_cast<uint32_t>(cmd.xAct) | (static_cast<uint32_t>(cmd.xStride) << 16u);
        const uint32_t outPack = static_cast<uint32_t>(cmd.outAct) | (static_cast<uint32_t>(cmd.outStride) << 16u);

        CustomInsn::exec<UNIT_SYS, ARG_0>(wDdr, ddrOut);
        CustomInsn::exec<UNIT_SYS, ARG_1>(rows, cols);
        CustomInsn::exec<UNIT_SYS, ARG_2>(xPack, outPack);
        validOut = true;
        return CustomInsn::exec<UNIT_LINEAR, Funct7>(mode, 0u);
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
        else
        {
            CustomInsn::exec<UNIT_SYS, ARG_2>(lo, hi);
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
        const uint64_t arg0 = static_cast<uint64_t>(cmd.xAct) | (static_cast<uint64_t>(cmd.outAct) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 32u) |
                              (cmd.isInt32 ? (uint64_t{1} << 48u) : 0ull);
        const uint64_t arg1 = static_cast<uint64_t>(addrToU32(cmd.normRqDdr)) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(cmd.eps)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, 0u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecRope(const NPUDriver::VecRopeCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.inAct) | (static_cast<uint64_t>(cmd.outAct) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.dim)) << 32u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.headSize)) << 48u);
        writeArg64(0u, arg0);
        writeArg64(1u, static_cast<uint64_t>(addrToU32(cmd.cosSinDdr)));
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, 0u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecSwiglu8(const NPUDriver::VecSwiglu8Cmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.h1Act) | (static_cast<uint64_t>(cmd.h3Act) << 16u) |
                              (static_cast<uint64_t>(cmd.outAct) << 32u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 48u);
        writeArg64(0u, arg0);
        writeArg64(1u, static_cast<uint64_t>(addrToU32(cmd.lut256Ddr)));
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, 0u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecSwiglu16Dyn(const NPUDriver::VecSwiglu16DynCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.h1Act) | (static_cast<uint64_t>(cmd.h3Act) << 16u) |
                              (static_cast<uint64_t>(cmd.outAct) << 32u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 48u);
        const uint64_t arg1 =
            static_cast<uint64_t>(addrToU32(cmd.lut257Ddr)) | (static_cast<uint64_t>(cmd.tmpAct) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, 0u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecResAdd32(const NPUDriver::VecResAdd32Cmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.x32Act) | (static_cast<uint64_t>(cmd.deltaAct) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 32u) |
                              (cmd.deltaFromDdr ? (uint64_t{1} << 48u) : 0ull);
        const uint64_t arg1 = static_cast<uint64_t>(addrToU32(cmd.deltaDdr)) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(cmd.shiftK)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(1u, arg1);
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, 0u);
    }

    template <uint32_t Funct7>
    uint32_t dispatchVecRequant(const NPUDriver::VecRequantCmd& cmd)
    {
        const uint64_t arg0 = static_cast<uint64_t>(cmd.in32Act) | (static_cast<uint64_t>(cmd.out8Act) << 16u) |
                              (static_cast<uint64_t>(static_cast<uint16_t>(cmd.size)) << 32u);
        writeArg64(0u, arg0);
        writeArg64(2u, packRequant(cmd.rq));
        return CustomInsn::exec<UNIT_VEC, Funct7>(0u, 0u);
    }

} // namespace

int32_t NPUDriver::decodeSigned30(uint32_t val)
{
    const uint32_t v30 = val & 0x3FFFFFFFu;
    return (v30 & 0x20000000u) != 0u ? static_cast<int32_t>(v30 | 0xC0000000u) : static_cast<int32_t>(v30);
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
    return ((magic == NPU_MAGIC_V5) || (magic == NPU_MAGIC_V6) || (magic == NPU_MAGIC_V7)) && (nvec > 0u);
#endif
}

bool NPUDriver::isV6()
{
#if defined(__riscv) && defined(CFU_SOFTWARE_DEFINED)
    return false;
#else
    const uint32_t info = queryInfo();
    const uint32_t magic = (info >> 16u) & 0xFFFFu;
    return (magic == NPU_MAGIC_V6) || (magic == NPU_MAGIC_V7);
#endif
}

bool NPUDriver::isV7()
{
#if defined(__riscv) && defined(CFU_SOFTWARE_DEFINED)
    return false;
#else
    const uint32_t info = queryInfo();
    const uint32_t magic = (info >> 16u) & 0xFFFFu;
    return magic == NPU_MAGIC_V7;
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

NPUResult NPUDriver::dmaLoad(uint16_t actOffset, const void* ddrSrc, uint16_t bytes)
{
    const uint32_t rs1 = addrToU32(ddrSrc);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | static_cast<uint32_t>(actOffset);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_LOAD>(rs1, rs2));
}

NPUResult NPUDriver::dmaStore(void* ddrDst, uint16_t actOffset, uint16_t bytes)
{
    const uint32_t rs1 = addrToU32(ddrDst);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | static_cast<uint32_t>(actOffset);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_STORE>(rs1, rs2));
}

NPUResult NPUDriver::dmaLoadAsync(uint16_t actOffset, const void* ddrSrc, uint16_t bytes)
{
    if (!isV6())
    {
        return dmaLoad(actOffset, ddrSrc, bytes);
    }
    const uint32_t rs1 = addrToU32(ddrSrc);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | static_cast<uint32_t>(actOffset);
    return decodeResult(CustomInsn::exec<UNIT_SYS, SYS_DMA_LOAD_ASYNC>(rs1, rs2));
}

NPUResult NPUDriver::dmaStoreAsync(void* ddrDst, uint16_t actOffset, uint16_t bytes)
{
    if (!isV6())
    {
        return dmaStore(ddrDst, actOffset, bytes);
    }
    const uint32_t rs1 = addrToU32(ddrDst);
    const uint32_t rs2 = (static_cast<uint32_t>(bytes) << 16u) | static_cast<uint32_t>(actOffset);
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

NPUResult NPUDriver::attnScores(const AttnScoresCmd& cmd)
{
    const uint64_t arg0 = packAttnArg0(cmd.qAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
    CustomInsn::exec<UNIT_SYS, ARG_0>(static_cast<uint32_t>(arg0), static_cast<uint32_t>(arg0 >> 32u));
    return decodeResult(CustomInsn::exec<UNIT_ATTN, ATTN_SCORES>(addrToU32(cmd.keysDdr), addrToU32(cmd.scoresDdr)));
}

NPUResult NPUDriver::attnValues(const AttnValuesCmd& cmd)
{
    const uint64_t arg0 = packAttnArg0(cmd.probsAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
    CustomInsn::exec<UNIT_SYS, ARG_0>(static_cast<uint32_t>(arg0), static_cast<uint32_t>(arg0 >> 32u));
    CustomInsn::exec<UNIT_SYS, ARG_1>(static_cast<uint32_t>(cmd.accAct), 0u);
    return decodeResult(CustomInsn::exec<UNIT_ATTN, ATTN_VALUES>(addrToU32(cmd.valuesDdr), cmd.accumulate ? 1u : 0u));
}

namespace
{

    template <uint32_t Funct7>
    uint32_t dispatchAttnFlash(const NPUDriver::AttnFlashCmd& cmd)
    {
        const uint64_t arg0 = packAttnArg0(cmd.qAct, cmd.blockLen, cmd.kvMul, cmd.numHeads, cmd.headSize);
        const uint32_t arg1Lo = static_cast<uint32_t>(cmd.outAct) | (cmd.firstBlock ? (1u << 16u) : 0u) |
                                (cmd.lastBlock ? (1u << 17u) : 0u) |
                                ((static_cast<uint32_t>(cmd.scoreRq.s) & 0x3Fu) << 18u) |
                                ((static_cast<uint32_t>(cmd.attendRq.s) & 0x3Fu) << 24u);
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
