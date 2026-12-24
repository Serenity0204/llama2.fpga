#pragma once

#include <stdint.h>

#include "common/Types.hpp"
#include "model/ModelWeights.hpp"

// ============================================================================
// NPUDriver
// ============================================================================
// Low-level driver for the modular NPU v5 accelerator (magic 0x4E05).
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
    static constexpr uint32_t NPU_MAGIC = 0x4E05u;
    static constexpr int NPU_MAX_ACT_BYTES = 32768;
    static constexpr int NPU_MAX_NVEC = 4;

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

    static bool isPresent();
    static int maxVectors();
    static int actBytes();

    static uint32_t scalarTest(uint32_t a, uint32_t b);
    static uint32_t readCounter(NPUCounter counter);
    static void clearCounters();

    static NPUResult dmaLoad(uint16_t actOffset, const void* ddrSrc, uint16_t bytes);
    static NPUResult dmaStore(void* ddrDst, uint16_t actOffset, uint16_t bytes);

    static NPUResult linear(const LinearCmd& cmd);
    static NPUResult attnScores(const AttnScoresCmd& cmd);
    static NPUResult attnValues(const AttnValuesCmd& cmd);

#if !defined(__riscv)
    static uint32_t encodeHostPtr(const void* ptr);
    static void* decodeHostPtr(uint32_t handle);
#endif

private:
    static uint32_t queryInfo();
    static NPUResult decodeResult(uint32_t raw);
};
