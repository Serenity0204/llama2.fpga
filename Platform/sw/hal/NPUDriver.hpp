#pragma once

#include <stdint.h>

#include "common/Types.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// NPUDriver
// ============================================================================
// Low-level driver for the modular NPU v5/v6/v7 accelerator (magic 0x4E05/0x4E06/0x4E07).
// All commands go through CustomInsn::exec so firmware runs against the RTL
// CUSTOM-0 interface while host builds can link FakeNPU via softwareCustomInsn.
enum class NPUStatus : uint32_t
{
    Ok = 0,
    BadConfig = 1,
    AxiError = 2,
};

enum class NPUCounter : uint32_t
{
    BusyCycles = 0,
    ReadBeats = 1,
    ReadStalls = 2,
    WriteBeats = 3,
};

struct NPUResult
{
    NPUStatus status;
    uint32_t value;

    bool ok() const { return this->status == NPUStatus::Ok; }
};

class NPUDriver
{
public:
    static constexpr uint32_t NPU_MAGIC_V5 = 0x4E05u;
    static constexpr uint32_t NPU_MAGIC_V6 = 0x4E06u;
    static constexpr uint32_t NPU_MAGIC_V7 = 0x4E07u;
    static constexpr int NPU_MAX_ACT_BYTES = 65536;
    static constexpr int NPU_MAX_NVEC = 8;

    struct LinearCmd
    {
        const QuantMatrix* matrix;
        uint16_t xAct;
        uint16_t xStride;
        int numVecs;
        Epilogue epilogue;
        uint16_t outAct;
        uint16_t outStride;
        void* ddrOut;
    };

    struct AttnScoresCmd
    {
        uint16_t qAct;
        const int8_t* keysDdr;
        int32_t* scoresDdr;
        int blockLen;
        int numHeads;
        int kvMul;
        int headSize;
    };

    struct AttnValuesCmd
    {
        uint16_t probsAct;
        uint16_t accAct;
        const int8_t* valuesDdr;
        int blockLen;
        int numHeads;
        int kvMul;
        int headSize;
        bool accumulate;
    };

    struct AttnFlashCmd
    {
        uint16_t qAct;
        uint16_t outAct;
        const int8_t* keysDdr;
        const int8_t* valuesDdr;
        const int32_t* expLutDdr;
        int blockLen;
        int numHeads;
        int kvMul;
        int headSize;
        bool firstBlock;
        bool lastBlock;
        Requant scoreRq;
        Requant attendRq;
    };

    struct VecRmsNormCmd
    {
        uint16_t xAct;
        uint16_t outAct;
        int size;
        bool isInt32;
        const Requant* normRqDdr;
        int32_t eps;
    };

    struct VecRopeCmd
    {
        uint16_t inAct;
        uint16_t outAct;
        int dim;
        int headSize;
        const int16_t* cosSinDdr;
        Requant rq;
    };

    struct VecSwiglu8Cmd
    {
        uint16_t h1Act;
        uint16_t h3Act;
        uint16_t outAct;
        int size;
        const int16_t* lut256Ddr;
        Requant rq;
    };

    struct VecSwiglu16DynCmd
    {
        uint16_t h1Act;
        uint16_t h3Act;
        uint16_t outAct;
        uint16_t tmpAct;
        int size;
        const int16_t* lut257Ddr;
        Requant rq;
    };

    struct VecResAdd32Cmd
    {
        uint16_t x32Act;
        uint16_t deltaAct;
        int size;
        bool deltaFromDdr;
        const int32_t* deltaDdr;
        int32_t shiftK;
    };

    struct VecRequantCmd
    {
        uint16_t in32Act;
        uint16_t out8Act;
        int size;
        Requant rq;
    };

    static int32_t decodeSigned30(uint32_t val);

    static bool isPresent();
    static bool isV6();
    static bool isV7();
    static int maxVectors();
    static int actBytes();

    static uint32_t scalarTest(uint32_t a, uint32_t b);
    static uint32_t readCounter(NPUCounter counter);
    static void clearCounters();
    static NPUResult wait();

    static NPUResult dmaLoad(uint16_t actOffset, const void* ddrSrc, uint16_t bytes);
    static NPUResult dmaStore(void* ddrDst, uint16_t actOffset, uint16_t bytes);
    static NPUResult dmaLoadAsync(uint16_t actOffset, const void* ddrSrc, uint16_t bytes);
    static NPUResult dmaStoreAsync(void* ddrDst, uint16_t actOffset, uint16_t bytes);

    static NPUResult linear(const LinearCmd& cmd);
    static NPUResult linearAsync(const LinearCmd& cmd);
    static NPUResult vecRmsNorm(const VecRmsNormCmd& cmd);
    static NPUResult vecRmsNormAsync(const VecRmsNormCmd& cmd);
    static NPUResult vecRope(const VecRopeCmd& cmd);
    static NPUResult vecRopeAsync(const VecRopeCmd& cmd);
    static NPUResult vecSwiglu8(const VecSwiglu8Cmd& cmd);
    static NPUResult vecSwiglu8Async(const VecSwiglu8Cmd& cmd);
    static NPUResult vecSwiglu16Dyn(const VecSwiglu16DynCmd& cmd);
    static NPUResult vecSwiglu16DynAsync(const VecSwiglu16DynCmd& cmd);
    static NPUResult vecResAdd32(const VecResAdd32Cmd& cmd);
    static NPUResult vecResAdd32Async(const VecResAdd32Cmd& cmd);
    static NPUResult vecRequant(const VecRequantCmd& cmd);
    static NPUResult vecRequantAsync(const VecRequantCmd& cmd);
    static NPUResult attnScores(const AttnScoresCmd& cmd);
    static NPUResult attnValues(const AttnValuesCmd& cmd);
    static NPUResult attnFlash(const AttnFlashCmd& cmd);
    static NPUResult attnFlashAsync(const AttnFlashCmd& cmd);

#if !defined(__riscv)
    static uint32_t encodeHostPtr(const void* ptr);
    static void* decodeHostPtr(uint32_t handle);
#endif

private:
    static uint32_t queryInfo();
    static NPUResult decodeResult(uint32_t raw);
};
