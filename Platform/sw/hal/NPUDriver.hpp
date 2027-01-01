#pragma once

#include <stdint.h>

#include "common/Types.hpp"
#include "model/ModelWeights.hpp"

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
    VecShifts = 4,
    VecShiftDirs = 5,
};

struct NPUResult
{
    NPUStatus status;
    uint32_t value;

    bool ok() const { return this->status == NPUStatus::Ok; }
};

// Low-level driver for the NPU v8 accelerator (magic 0x4E, version >= 8).
class NPUDriver
{
public:
    static constexpr uint32_t NPU_MAGIC_ID = 0x4Eu;
    static constexpr uint32_t NPU_MIN_VERSION = 8u;
    static constexpr int NPU_MAX_ACT_BYTES = 131072;
    static constexpr int NPU_MAX_NVEC = 8;

    struct LinearCmd
    {
        const QuantMatrix* matrix;
        uint32_t xAct;
        uint16_t xStride;
        int numVecs;
        Epilogue epilogue;
        uint32_t outAct;
        uint16_t outStride;
        void* ddrOut;
        uint32_t res32Shifts;   // EPI_RES32 per-vec shift magnitudes |k[j]| (4b each, j=0..7)
        uint8_t res32ShiftDirs; // EPI_RES32 per-vec shift dir (0=left, 1=right rounded)
    };

    struct AttnTileInitCmd
    {
        uint32_t qAct;
        const int32_t* expLutDdr;
        int numHeads;
        int kvMul;
        int headSize;
        int numQueries; // 1..8
    };

    struct AttnTileScoreCmd
    {
        const int8_t* keysDdr;
        int tileLen; // 1..64 (NQ=1), 1..16 (NQ=2..8)
        bool causalTail;
        int16_t causalOffset;
        bool updateMax;
        bool resetMax;
    };

    struct AttnTileSoftmaxCmd
    {
        int tileLen;
        Requant scoreRq;
        bool causalTail;
        int16_t causalOffset;
        bool doRescale;
    };

    struct AttnTileValueCmd
    {
        const int8_t* valuesDdr;
        int tileLen;
    };

    struct AttnTileFinalizeCmd
    {
        uint32_t outAct;
        Requant attendRq;
    };

    struct VecRmsNormCmd
    {
        uint32_t xAct;
        uint32_t outAct;
        int size;
        bool isInt32;
        const Requant* normRqDdr;
        int32_t eps;
        int numVecs;
        uint32_t stride0;
        uint32_t stride1;
    };

    struct VecRopeCmd
    {
        uint32_t inAct;
        uint32_t outAct;
        int dim;
        int headSize;
        const int16_t* cosSinDdr;
        Requant rq;
        int numVecs;
        uint32_t stride0;
        uint32_t stride1;
        uint32_t cosSinStride;
    };

    struct VecSwiglu8Cmd
    {
        uint32_t h1Act;
        uint32_t h3Act;
        uint32_t outAct;
        int size;
        const int16_t* lut256Ddr;
        Requant rq;
        int numVecs;
        uint32_t stride0;
        uint32_t stride1;
        uint32_t stride2;
    };

    struct VecSwiglu16DynCmd
    {
        uint32_t h1Act;
        uint32_t h3Act;
        uint32_t outAct;
        uint32_t tmpAct;
        int size;
        const int16_t* lut257Ddr;
        Requant rq;
        int numVecs;
        uint32_t stride0;
        uint32_t stride1;
        uint32_t stride2;
    };

    struct VecEmbedCmd
    {
        uint32_t outAct;
        int dim;
        bool isInt32;
        const int8_t* rowDdr;
        Requant rq;
    };

    static int32_t decodeSigned30(uint32_t val);
    static void packRes32Shifts(const int* shifts, int n, uint32_t& magsOut, uint8_t& dirsOut);

    static bool isPresent();
    static int maxVectors();
    static int actBytes();

    static uint32_t scalarTest(uint32_t a, uint32_t b);
    static uint32_t readCounter(NPUCounter counter);
    static uint32_t readVecShifts();
    static uint8_t readVecShiftDirs();
    static void clearCounters();
    static NPUResult wait();

    static NPUResult dmaLoad(uint32_t actOffset, const void* ddrSrc, uint16_t bytes);
    static NPUResult dmaStore(void* ddrDst, uint32_t actOffset, uint16_t bytes);
    static NPUResult dmaLoadAsync(uint32_t actOffset, const void* ddrSrc, uint16_t bytes);
    static NPUResult dmaStoreAsync(void* ddrDst, uint32_t actOffset, uint16_t bytes);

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
    static NPUResult vecEmbed(const VecEmbedCmd& cmd);
    static NPUResult vecEmbedAsync(const VecEmbedCmd& cmd);
    static NPUResult attnTileInit(const AttnTileInitCmd& cmd);
    static NPUResult attnTileInitAsync(const AttnTileInitCmd& cmd);
    static NPUResult attnTileScore(const AttnTileScoreCmd& cmd);
    static NPUResult attnTileScoreAsync(const AttnTileScoreCmd& cmd);
    static NPUResult attnTileSoftmax(const AttnTileSoftmaxCmd& cmd);
    static NPUResult attnTileSoftmaxAsync(const AttnTileSoftmaxCmd& cmd);
    static NPUResult attnTileValue(const AttnTileValueCmd& cmd);
    static NPUResult attnTileValueAsync(const AttnTileValueCmd& cmd);
    static NPUResult attnTileFinalize(const AttnTileFinalizeCmd& cmd);
    static NPUResult attnTileFinalizeAsync(const AttnTileFinalizeCmd& cmd);

#if !defined(__riscv)
    static uint32_t encodeHostPtr(const void* ptr);
    static void* decodeHostPtr(uint32_t handle);
#endif

private:
    static uint32_t queryInfo();
    static NPUResult decodeResult(uint32_t raw);
};
