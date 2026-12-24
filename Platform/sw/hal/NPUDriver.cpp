#include "hal/NPUDriver.hpp"

#include "hal/CustomInsn.hpp"

namespace
{

    constexpr uint32_t UNIT_SCALAR = 0u;
    constexpr uint32_t UNIT_LINEAR = 4u;
    constexpr uint32_t UNIT_ATTN = 6u;
    constexpr uint32_t UNIT_SYS = 7u;

    constexpr uint32_t ARG_0 = 0u;
    constexpr uint32_t ARG_1 = 1u;
    constexpr uint32_t ARG_2 = 2u;

    constexpr uint32_t RUN_BASE = 64u;

    constexpr uint32_t SYS_INFO = RUN_BASE + 0u;
    constexpr uint32_t SYS_COUNTER = RUN_BASE + 1u;
    constexpr uint32_t SYS_CLEAR_COUNTERS = RUN_BASE + 2u;
    constexpr uint32_t SYS_DMA_LOAD = RUN_BASE + 3u;
    constexpr uint32_t SYS_DMA_STORE = RUN_BASE + 4u;

    constexpr uint32_t LINEAR_RUN = RUN_BASE + 0u;

    constexpr uint32_t ATTN_SCORES = RUN_BASE + 0u;
    constexpr uint32_t ATTN_VALUES = RUN_BASE + 1u;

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

} // namespace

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
    return (magic == NPU_MAGIC) && (nvec > 0u);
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

NPUResult NPUDriver::linear(const LinearCmd& cmd)
{
    if (cmd.matrix == nullptr || cmd.numVecs < 1 || cmd.numVecs > NPU_MAX_NVEC)
    {
        return {NPUStatus::BadConfig, 0u};
    }

    const QuantMatrix& w = *cmd.matrix;
    const uint32_t isInt4 = (w.wbits == 4) ? 1u : 0u;
    if (isInt4 != 0u && (w.gshift < 5 || w.gshift > 7))
    {
        return {NPUStatus::BadConfig, 0u};
    }

    const uint32_t gshiftCode = isInt4 != 0u ? static_cast<uint32_t>(w.gshift - 5) : 0u;
    const uint32_t epiCode = static_cast<uint32_t>(cmd.epilogue);
    const uint32_t nvecM1 = static_cast<uint32_t>(cmd.numVecs - 1);
    const uint32_t mode = epiCode | (isInt4 << 3u) | (gshiftCode << 4u) | (nvecM1 << 8u);

    const uint32_t wDdr = addrToU32(w.data.data());
    const uint32_t ddrOut = addrToU32(cmd.ddrOut);
    const uint32_t rows = static_cast<uint32_t>(w.rows);
    const uint32_t cols = static_cast<uint32_t>(w.cols);
    const uint32_t xPack = static_cast<uint32_t>(cmd.xAct) | (static_cast<uint32_t>(cmd.xStride) << 16u);
    const uint32_t outPack = static_cast<uint32_t>(cmd.outAct) | (static_cast<uint32_t>(cmd.outStride) << 16u);

    CustomInsn::exec<UNIT_SYS, ARG_0>(wDdr, ddrOut);
    CustomInsn::exec<UNIT_SYS, ARG_1>(rows, cols);
    CustomInsn::exec<UNIT_SYS, ARG_2>(xPack, outPack);
    return decodeResult(CustomInsn::exec<UNIT_LINEAR, LINEAR_RUN>(mode, 0u));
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
