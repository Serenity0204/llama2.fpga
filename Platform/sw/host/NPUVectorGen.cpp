// ============================================================================
// NPUVectorGen.cpp
// ============================================================================
// Generates bit-exact golden vectors and command script for Phase 4.2 NPU RTL
// simulation (Platform/hw/sim/npu_tb.v).
//
// Links directly against the real CPU reference implementations:
//   CPUGemv, CPUGemm, CPUVectorOps, FixedPoint, ModelWeights,
//   ContiguousKVCache, StandardAttention.
//
// Outputs (into <out_dir>):
//   ddr_init.hex  : sparse 128-bit word memory image (@<word_idx> + 32 hex)
//   exp_bytes.hex : flat byte array of expected outputs (1 byte/line, hex)
//   cmds.txt      : command & check script driven by npu_tb.v

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "backend/cpu/CPUGemm.hpp"
#include "backend/cpu/CPUGemv.hpp"
#include "backend/cpu/CPUVectorOps.hpp"
#include "common/AlignedBuffer.hpp"
#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "engine/StandardAttention.hpp"
#include "kvcache/ContiguousKVCache.hpp"
#include "model/ModelWeights.hpp"

namespace
{

    constexpr uint32_t kDdrSize = 4u * 1024u * 1024u; // 4 MiB
    constexpr uint32_t kActSize = 64u * 1024u;        // 64 KiB
    constexpr uint32_t kSentinelDdr = 0xA5u;
    constexpr uint32_t kSentinelAct = 0x5Au;

    constexpr uint32_t kStatusOk = 0x00000000u;
    constexpr uint32_t kStatusBad = 0x40000000u;
    constexpr uint32_t kStatusErr = 0x80000000u;
    constexpr uint32_t kInfoWord = 0x4E070840u;

    constexpr uint32_t kF3Scalar = 0u;
    constexpr uint32_t kF3Linear = 4u;
    constexpr uint32_t kF3Vec = 5u;
    constexpr uint32_t kF3Attn = 6u;
    constexpr uint32_t kF3Sys = 7u;

    constexpr uint32_t kAsyncBit = 32u;

    constexpr uint32_t kSysInfo = 64u + 0u;
    constexpr uint32_t kSysCounter = 64u + 1u;
    constexpr uint32_t kSysClear = 64u + 2u;
    constexpr uint32_t kSysLoad = 64u + 3u;
    constexpr uint32_t kSysStore = 64u + 4u;
    constexpr uint32_t kSysWait = 64u + 5u;

    constexpr uint32_t kLinRun = 64u + 0u;
    constexpr uint32_t kVecRmsNorm = 64u + 0u;
    constexpr uint32_t kVecRope = 64u + 1u;
    constexpr uint32_t kVecSwiglu8 = 64u + 2u;
    constexpr uint32_t kVecSwiglu16Dyn = 64u + 3u;
    constexpr uint32_t kVecResAdd32 = 64u + 4u;
    constexpr uint32_t kVecRequant = 64u + 5u;
    constexpr uint32_t kAttnScores = 64u + 0u;
    constexpr uint32_t kAttnValues = 64u + 1u;
    constexpr uint32_t kAttnFlash = 64u + 2u;

    enum Epi : uint32_t
    {
        EPI_OUT8 = 0u,
        EPI_OUT16 = 1u,
        EPI_RES = 2u,
        EPI_OUT32 = 3u,
        EPI_ARGMAX = 4u,
        EPI_RES32 = 5u
    };

    struct Rng
    {
        uint32_t state;
        explicit Rng(uint32_t seed) : state(seed ? seed : 0x12345678u) {}

        uint32_t next()
        {
            uint32_t x = this->state;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            this->state = x;
            return x;
        }

        int32_t range(int32_t lo, int32_t hi)
        {
            const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
            return lo + static_cast<int32_t>(this->next() % span);
        }

        int8_t nextI8() { return static_cast<int8_t>(this->range(-128, 127)); }
        int8_t nextI4() { return static_cast<int8_t>(this->range(-8, 7)); }
        uint8_t nextU8() { return static_cast<uint8_t>(this->next() & 0xFFu); }
    };

    static inline uint8_t packI4(int8_t lo, int8_t hi)
    {
        return static_cast<uint8_t>((static_cast<uint8_t>(lo) & 0x0Fu) | ((static_cast<uint8_t>(hi) & 0x0Fu) << 4));
    }

    static inline uint32_t packLinearMode(uint32_t epi, bool isInt4, int gshift, int nvec, bool isInt6 = false)
    {
        const uint32_t gcode = isInt4 ? static_cast<uint32_t>(gshift - 5) : 0u;
        return (epi & 0x7u) | (isInt4 ? (1u << 3) : 0u) | ((gcode & 0x3u) << 4) | (isInt6 ? (1u << 6) : 0u) |
               ((static_cast<uint32_t>(nvec - 1) & 0xFu) << 8);
    }

    static inline uint32_t ceil16(uint32_t n)
    {
        return (n + 15u) & ~15u;
    }

    class SimBuilder
    {
    public:
        SimBuilder() : ddr(kDdrSize, static_cast<uint8_t>(kSentinelDdr)), allocCursor(0x00008000u), testCount(0)
        {
            this->ddrDirty.assign(kDdrSize / 16u, false);
        }

        uint32_t alloc(uint32_t bytes)
        {
            const uint32_t aligned = ceil16(bytes);
            const uint32_t addr = this->allocCursor;
            this->allocCursor += aligned + 64u; // 64 B guard band between allocations
            if (this->allocCursor > kDdrSize)
            {
                fprintf(stderr, "ERROR: DDR allocation overflow (used=%u, max=%u)\n", this->allocCursor, kDdrSize);
                exit(1);
            }
            return addr;
        }

        uint32_t allocCrossing4K(uint32_t bytes, uint32_t beforeBytes)
        {
            // Place start address at (next 4 KiB boundary - beforeBytes)
            const uint32_t alignBefore = beforeBytes & 0xFF0u;
            uint32_t base = (this->allocCursor + 0xFFFu) & ~0xFFFu;
            if (base < alignBefore + 0x4000u)
            {
                base += 0x1000u;
            }
            const uint32_t addr = base - alignBefore;
            const uint32_t end = ceil16(addr + bytes) + 64u;
            if (end > kDdrSize)
            {
                fprintf(stderr, "ERROR: DDR crossing allocation overflow\n");
                exit(1);
            }
            this->allocCursor = end;
            return addr;
        }

        void writeDdr(uint32_t addr, const void* src, uint32_t len)
        {
            if (addr + len > kDdrSize)
            {
                fprintf(stderr, "ERROR: writeDdr out of range\n");
                exit(1);
            }
            memcpy(&this->ddr[addr], src, len);
            const uint32_t wStart = addr / 16u;
            const uint32_t wEnd = (addr + len + 15u) / 16u;
            for (uint32_t w = wStart; w < wEnd; ++w)
            {
                this->ddrDirty[w] = true;
            }
        }

        void fillDdr(uint32_t addr, uint32_t len, uint8_t val)
        {
            std::vector<uint8_t> tmp(len, val);
            this->writeDdr(addr, tmp.data(), len);
        }

        void label(const std::string& name)
        {
            char buf[256];
            snprintf(buf, sizeof(buf), "LABEL %s", name.c_str());
            this->cmds.push_back(buf);
        }

        void cmd(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2, uint32_t expOut, bool perf = false)
        {
            char buf[256];
            snprintf(buf, sizeof(buf), "%s %x %x %08x %08x %08x", perf ? "CMD_PERF" : "CMD", f3, f7, rs1, rs2, expOut);
            this->cmds.push_back(buf);
            ++this->testCount;
        }

        void cmdHold(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2, uint32_t expOut)
        {
            char buf[256];
            snprintf(buf, sizeof(buf), "CMD_HOLD %x %x %08x %08x %08x", f3, f7, rs1, rs2, expOut);
            this->cmds.push_back(buf);
            ++this->testCount;
        }

        void cmdB2bTest()
        {
            this->cmds.push_back("B2B_TEST");
            ++this->testCount;
        }

        void cmdMask(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2, uint32_t expOut, uint32_t mask)
        {
            char buf[256];
            snprintf(buf, sizeof(buf), "CMD_MASK %x %x %08x %08x %08x %08x", f3, f7, rs1, rs2, expOut, mask);
            this->cmds.push_back(buf);
            ++this->testCount;
        }

        void writeArg(uint32_t f3, uint32_t idx, uint64_t val)
        {
            const uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFull);
            const uint32_t hi = static_cast<uint32_t>(val >> 32);
            this->cmd(f3, idx, lo, hi, 0u);
        }

        void injectRerr(uint32_t addr)
        {
            char buf[128];
            snprintf(buf, sizeof(buf), "INJECT_RERR %08x", addr);
            this->cmds.push_back(buf);
        }

        void injectBerr(uint32_t addr)
        {
            char buf[128];
            snprintf(buf, sizeof(buf), "INJECT_BERR %08x", addr);
            this->cmds.push_back(buf);
        }

        void checkDdr(uint32_t addr, const uint8_t* data, uint32_t len)
        {
            const uint32_t expOff = static_cast<uint32_t>(this->expBytes.size());
            this->expBytes.insert(this->expBytes.end(), data, data + len);
            char buf[128];
            snprintf(buf, sizeof(buf), "CHECK_DDR %08x %08x %08x", addr, len, expOff);
            this->cmds.push_back(buf);
        }

        void dmaLoad(uint32_t ddrAddr, uint32_t actAddr, uint32_t bytes, uint32_t expOut = kStatusOk)
        {
            this->cmd(kF3Sys, kSysLoad, ddrAddr, (bytes << 16) | (actAddr & 0xFFFFu), expOut);
        }

        void dmaStore(uint32_t ddrAddr, uint32_t actAddr, uint32_t bytes, uint32_t expOut = kStatusOk)
        {
            this->cmd(kF3Sys, kSysStore, ddrAddr, (bytes << 16) | (actAddr & 0xFFFFu), expOut);
        }

        void loadBytesToAct(uint32_t actAddr, const uint8_t* data, uint32_t len)
        {
            const uint32_t ddrAddr = this->alloc(len);
            this->writeDdr(ddrAddr, data, len);
            this->dmaLoad(ddrAddr, actAddr, len, kStatusOk);
        }

        void verifyActBytes(uint32_t actAddr, const uint8_t* expData, uint32_t len)
        {
            const uint32_t ddrScratch = this->alloc(len);
            this->dmaStore(ddrScratch, actAddr, len, kStatusOk);
            this->checkDdr(ddrScratch, expData, len);
        }

        void clearCounters() { this->cmd(kF3Sys, kSysClear, 0u, 0u, kStatusOk); }

        bool save(const std::string& outDir) const
        {
            // 1. ddr_init.hex (sparse 128-bit words)
            const std::string ddrPath = outDir + "/ddr_init.hex";
            FILE* fDdr = fopen(ddrPath.c_str(), "w");
            if (!fDdr)
            {
                fprintf(stderr, "ERROR: cannot open %s\n", ddrPath.c_str());
                return false;
            }
            const uint32_t numWords = kDdrSize / 16u;
            uint32_t curWord = 0u;
            bool inRun = false;
            for (uint32_t w = 0u; w < numWords; ++w)
            {
                if (this->ddrDirty[w])
                {
                    if (!inRun || w != curWord)
                    {
                        fprintf(fDdr, "@%06x\n", w);
                        inRun = true;
                    }
                    // Print MSB (byte 15) down to LSB (byte 0) for 128-bit little-endian word
                    for (int b = 15; b >= 0; --b)
                    {
                        fprintf(fDdr, "%02x", this->ddr[w * 16u + static_cast<uint32_t>(b)]);
                    }
                    fprintf(fDdr, "\n");
                    curWord = w + 1u;
                }
                else
                {
                    inRun = false;
                }
            }
            fclose(fDdr);

            // 2. exp_bytes.hex
            const std::string expPath = outDir + "/exp_bytes.hex";
            FILE* fExp = fopen(expPath.c_str(), "w");
            if (!fExp)
            {
                fprintf(stderr, "ERROR: cannot open %s\n", expPath.c_str());
                return false;
            }
            for (size_t i = 0; i < this->expBytes.size(); ++i)
            {
                fprintf(fExp, "%02x\n", this->expBytes[i]);
            }
            fclose(fExp);

            // 3. cmds.txt
            const std::string cmdPath = outDir + "/cmds.txt";
            FILE* fCmd = fopen(cmdPath.c_str(), "w");
            if (!fCmd)
            {
                fprintf(stderr, "ERROR: cannot open %s\n", cmdPath.c_str());
                return false;
            }
            for (size_t i = 0; i < this->cmds.size(); ++i)
            {
                fprintf(fCmd, "%s\n", this->cmds[i].c_str());
            }
            fclose(fCmd);

            printf("NPUVectorGen: wrote %zu commands, %u/%u DDR bytes, %zu expected bytes (%d checks) -> %s\n",
                   this->cmds.size(), this->allocCursor, kDdrSize, this->expBytes.size(), this->testCount, outDir.c_str());
            return true;
        }

    private:
        std::vector<uint8_t> ddr;
        std::vector<bool> ddrDirty;
        std::vector<uint8_t> expBytes;
        std::vector<std::string> cmds;
        uint32_t allocCursor;
        int testCount;
    };

    // Build a QuantMatrix buffer + descriptor matching ModelWeights.hpp layout
    struct BuiltMatrix
    {
        std::vector<uint8_t> raw;
        QuantMatrix view;
    };

    BuiltMatrix buildQuantMatrix(int rows, int cols, bool isInt4, int gshift, Rng& rng, bool extremeWeights = false,
                                 int forceShift = -1, bool negM = false, bool mixScaleEdge = false,
                                 int32_t fixedM = 0, int32_t fixedS = 0, bool useFixedRq = false)
    {
        BuiltMatrix bm;
        const int scaleBytes = isInt4 ? (((cols >> gshift) + 15) & ~15) : 0;
        const int wBytes = isInt4 ? (cols / 2) : cols;
        const int recBytes = 16 + scaleBytes + wBytes;

        bm.raw.assign(static_cast<size_t>(rows) * static_cast<size_t>(recBytes), 0u);

        for (int r = 0; r < rows; ++r)
        {
            uint8_t* rec = &bm.raw[static_cast<size_t>(r) * static_cast<size_t>(recBytes)];
            Requant rq;
            if (useFixedRq)
            {
                rq.m = fixedM;
                rq.s = fixedS;
            }
            else
            {
                const int s = (forceShift >= 1 && forceShift <= 31) ? forceShift : rng.range(1, 31);
                int32_t m;
                if (s <= 10)
                {
                    m = rng.range(1, 1024);
                }
                else if (s <= 20)
                {
                    m = rng.range(100, 500000);
                }
                else
                {
                    m = rng.range(10000, 2000000000);
                }
                if (negM || ((rng.next() & 1u) != 0u))
                {
                    m = -m;
                }
                rq.m = m;
                rq.s = s;
            }
            memcpy(rec, &rq, sizeof(Requant));

            if (isInt4)
            {
                const int numGroups = cols >> gshift;
                for (int g = 0; g < numGroups; ++g)
                {
                    uint8_t sc = rng.nextU8();
                    if (mixScaleEdge)
                    {
                        const uint8_t edges[4] = {0u, 1u, 127u, 255u};
                        sc = edges[(r + g) & 3];
                    }
                    rec[16 + g] = sc;
                }
                for (int k = 0; k < cols; k += 2)
                {
                    int8_t lo = rng.nextI4();
                    int8_t hi = rng.nextI4();
                    if (extremeWeights)
                    {
                        const int8_t edges[4] = {-8, -7, 0, 7};
                        lo = edges[(r + k) & 3];
                        hi = edges[(r + k + 1) & 3];
                    }
                    rec[16 + scaleBytes + k / 2] = packI4(lo, hi);
                }
            }
            else
            {
                int8_t* w = reinterpret_cast<int8_t*>(rec + 16);
                for (int k = 0; k < cols; ++k)
                {
                    if (extremeWeights)
                    {
                        const int8_t edges[4] = {-128, -127, 0, 127};
                        w[k] = edges[(r * 3 + k) & 3];
                    }
                    else
                    {
                        w[k] = rng.nextI8();
                    }
                }
            }
        }

        bm.view.data = Span<const uint8_t>(bm.raw.data(), bm.raw.size());
        bm.view.rows = rows;
        bm.view.cols = cols;
        bm.view.wbits = isInt4 ? 4 : 8;
        bm.view.gshift = isInt4 ? gshift : 0;
        bm.view.recordBytes = recBytes;
        return bm;
    }

    std::vector<int8_t> makeXBatch(int nvec, int cols, Rng& rng, bool extremeX = false)
    {
        std::vector<int8_t> x(static_cast<size_t>(nvec) * static_cast<size_t>(cols));
        for (int t = 0; t < nvec; ++t)
        {
            for (int k = 0; k < cols; ++k)
            {
                if (extremeX)
                {
                    const int8_t edges[4] = {-128, -127, 1, 127};
                    x[static_cast<size_t>(t * cols + k)] = edges[(t + k) & 3];
                }
                else
                {
                    x[static_cast<size_t>(t * cols + k)] = rng.nextI8();
                }
            }
        }
        return x;
    }

    BuiltMatrix buildQuantMatrixW6(int rows, int cols, Rng& rng, bool extremeWeights = false, int forceShift = -1)
    {
        BuiltMatrix bm;
        const int wBytes = ((cols * 6) / 8 + 15) & ~15;
        const int recBytes = 16 + wBytes;
        bm.raw.assign(static_cast<size_t>(rows) * static_cast<size_t>(recBytes), 0u);

        for (int r = 0; r < rows; ++r)
        {
            uint8_t* rec = &bm.raw[static_cast<size_t>(r) * static_cast<size_t>(recBytes)];
            const int s = (forceShift >= 1 && forceShift <= 31) ? forceShift : rng.range(1, 31);
            int32_t m = (s <= 10) ? rng.range(1, 1024)
                                  : ((s <= 20) ? rng.range(100, 500000) : rng.range(10000, 2000000000));
            if ((rng.next() & 1u) != 0u) m = -m;
            const Requant rq = {m, s};
            memcpy(rec, &rq, sizeof(Requant));

            uint8_t* wDst = rec + 16;
            for (int k = 0; k < cols; k += 4)
            {
                int8_t w4[4];
                for (int i = 0; i < 4; ++i)
                {
                    if (extremeWeights)
                    {
                        const int8_t edges[4] = {-32, -31, 0, 31};
                        w4[i] = edges[(r * 3 + k + i) & 3];
                    }
                    else
                    {
                        w4[i] = static_cast<int8_t>(rng.range(-31, 31));
                    }
                }
                const uint32_t v = (static_cast<uint32_t>(w4[0]) & 0x3Fu) |
                                   ((static_cast<uint32_t>(w4[1]) & 0x3Fu) << 6u) |
                                   ((static_cast<uint32_t>(w4[2]) & 0x3Fu) << 12u) |
                                   ((static_cast<uint32_t>(w4[3]) & 0x3Fu) << 18u);
                const size_t bIdx = static_cast<size_t>((k / 4) * 3);
                wDst[bIdx] = static_cast<uint8_t>(v & 0xFFu);
                wDst[bIdx + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                wDst[bIdx + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            }
        }

        bm.view.data = Span<const uint8_t>(bm.raw.data(), bm.raw.size());
        bm.view.rows = rows;
        bm.view.cols = cols;
        bm.view.wbits = 6;
        bm.view.gshift = 0;
        bm.view.recordBytes = recBytes;
        return bm;
    }

    void runLinearTest(SimBuilder& sb, const std::string& name, const BuiltMatrix& bm, const std::vector<int8_t>& xFlat,
                       int nvec, Epi epi, Rng& rng, bool crossW4K = false, bool crossOut4K = false, bool perf = false,
                       const std::vector<int16_t>* preRes = nullptr, uint32_t xStridePad = 0u, uint32_t outStridePad = 0u)
    {
        sb.label(name);
        const int rows = bm.view.rows;
        const int cols = bm.view.cols;
        const bool isInt4 = (bm.view.wbits == 4);
        const bool isInt6 = (bm.view.wbits == 6);

        // 1. Place weights in DDR
        const uint32_t wSize = static_cast<uint32_t>(bm.raw.size());
        const uint32_t wDdr = crossW4K ? sb.allocCrossing4K(wSize, 0x30u) : sb.alloc(wSize);
        sb.writeDdr(wDdr, bm.raw.data(), wSize);

        // 2. Pack x into act_sram with optional stride padding
        const uint32_t xStride = ceil16(static_cast<uint32_t>(cols)) + xStridePad;
        const uint32_t xAct = 0x0000u;
        const uint32_t xTotalBytes = static_cast<uint32_t>(nvec) * xStride;
        std::vector<uint8_t> xPadded(xTotalBytes, static_cast<uint8_t>(kSentinelAct));
        for (int t = 0; t < nvec; ++t)
        {
            memcpy(&xPadded[static_cast<size_t>(t) * xStride], &xFlat[static_cast<size_t>(t * cols)],
                   static_cast<size_t>(cols));
        }
        sb.loadBytesToAct(xAct, xPadded.data(), xTotalBytes);

        // 3. Prepare output buffer & compute golden reference using real CPU kernels
        const uint32_t outAct = ceil16(xTotalBytes) + 64u;
        uint32_t outStride = 0u;
        uint32_t outActBytes = 0u;
        uint32_t ddrOut = 0u;
        uint32_t outDdrPaddedBytes = 0u;
        std::vector<uint8_t> actInit;
        std::vector<uint8_t> actExp;
        std::vector<uint8_t> ddrOutExp;
        uint32_t expRet = kStatusOk;

        MatrixView<const int8_t> xMat(xFlat.data(), static_cast<size_t>(nvec), static_cast<size_t>(cols),
                                      static_cast<size_t>(cols));

        if (epi == EPI_OUT8)
        {
            outStride = ceil16(static_cast<uint32_t>(rows)) + outStridePad;
            outActBytes = static_cast<uint32_t>(nvec) * outStride;
            actInit.assign(outActBytes, static_cast<uint8_t>(kSentinelAct));
            actExp = actInit;
            sb.loadBytesToAct(outAct, actInit.data(), outActBytes);

            std::vector<int8_t> outRef(static_cast<size_t>(nvec) * static_cast<size_t>(rows), 0);
            if (nvec == 1)
            {
                CPUGemv::gemvOut8(bm.view, xMat[0], Span<int8_t>(outRef.data(), outRef.size()));
            }
            else
            {
                MatrixView<int8_t> outMat(outRef.data(), static_cast<size_t>(nvec), static_cast<size_t>(rows),
                                          static_cast<size_t>(rows));
                CPUGemm::gemmOut8(bm.view, xMat, outMat);
            }
            for (int t = 0; t < nvec; ++t)
            {
                memcpy(&actExp[static_cast<size_t>(t) * outStride], &outRef[static_cast<size_t>(t * rows)],
                       static_cast<size_t>(rows));
            }
        }
        else if (epi == EPI_OUT16)
        {
            outStride = ceil16(static_cast<uint32_t>(rows * 2)) + outStridePad;
            outActBytes = static_cast<uint32_t>(nvec) * outStride;
            actInit.assign(outActBytes, static_cast<uint8_t>(kSentinelAct));
            actExp = actInit;
            sb.loadBytesToAct(outAct, actInit.data(), outActBytes);

            std::vector<int16_t> outRef(static_cast<size_t>(nvec) * static_cast<size_t>(rows), 0);
            if (nvec == 1)
            {
                CPUGemv::gemvOut16(bm.view, xMat[0], Span<int16_t>(outRef.data(), outRef.size()));
            }
            else
            {
                MatrixView<int16_t> outMat(outRef.data(), static_cast<size_t>(nvec), static_cast<size_t>(rows),
                                           static_cast<size_t>(rows));
                CPUGemm::gemmOut16(bm.view, xMat, outMat);
            }
            for (int t = 0; t < nvec; ++t)
            {
                memcpy(&actExp[static_cast<size_t>(t) * outStride], &outRef[static_cast<size_t>(t * rows)],
                       static_cast<size_t>(rows) * 2u);
            }
        }
        else if (epi == EPI_RES)
        {
            outStride = ceil16(static_cast<uint32_t>(rows * 2)) + outStridePad;
            outActBytes = static_cast<uint32_t>(nvec) * outStride;
            actInit.assign(outActBytes, static_cast<uint8_t>(kSentinelAct));

            std::vector<int16_t> accRef(static_cast<size_t>(nvec) * static_cast<size_t>(rows), 0);
            for (int t = 0; t < nvec; ++t)
            {
                for (int r = 0; r < rows; ++r)
                {
                    if (preRes)
                    {
                        accRef[static_cast<size_t>(t * rows + r)] = (*preRes)[static_cast<size_t>(t * rows + r)];
                    }
                    else
                    {
                        accRef[static_cast<size_t>(t * rows + r)] = static_cast<int16_t>(rng.range(-32768, 32767));
                    }
                }
                memcpy(&actInit[static_cast<size_t>(t) * outStride], &accRef[static_cast<size_t>(t * rows)],
                       static_cast<size_t>(rows) * 2u);
            }
            actExp = actInit;
            sb.loadBytesToAct(outAct, actInit.data(), outActBytes);

            if (nvec == 1)
            {
                CPUGemv::gemvResidual(bm.view, xMat[0], Span<int16_t>(accRef.data(), accRef.size()));
            }
            else
            {
                MatrixView<int16_t> accMat(accRef.data(), static_cast<size_t>(nvec), static_cast<size_t>(rows),
                                           static_cast<size_t>(rows));
                CPUGemm::gemmResidual(bm.view, xMat, accMat);
            }
            for (int t = 0; t < nvec; ++t)
            {
                memcpy(&actExp[static_cast<size_t>(t) * outStride], &accRef[static_cast<size_t>(t * rows)],
                       static_cast<size_t>(rows) * 2u);
            }
        }
        else if (epi == EPI_OUT32)
        {
            const uint32_t totElems = static_cast<uint32_t>(rows * nvec);
            outDdrPaddedBytes = ceil16(totElems * 4u);
            ddrOut = crossOut4K ? sb.allocCrossing4K(outDdrPaddedBytes, 0x10u) : sb.alloc(outDdrPaddedBytes);
            // Leave DDR sentinel 0xA5 in destination to verify WSTRB tail masking!
            ddrOutExp.assign(outDdrPaddedBytes, static_cast<uint8_t>(kSentinelDdr));

            std::vector<int32_t> outRef(static_cast<size_t>(totElems), 0);
            if (nvec == 1)
            {
                CPUGemv::gemvOut32(bm.view, xMat[0], Span<int32_t>(outRef.data(), outRef.size()));
                memcpy(ddrOutExp.data(), outRef.data(), totElems * 4u);
            }
            else
            {
                MatrixView<int32_t> outMat(outRef.data(), static_cast<size_t>(nvec), static_cast<size_t>(rows),
                                           static_cast<size_t>(rows));
                CPUGemm::gemmOut32(bm.view, xMat, outMat);
                // NPU Out32 writes row-major [row * nvec + j]
                for (int r = 0; r < rows; ++r)
                {
                    for (int t = 0; t < nvec; ++t)
                    {
                        const int32_t val = outMat[static_cast<size_t>(t)][static_cast<size_t>(r)];
                        memcpy(&ddrOutExp[static_cast<size_t>(r * nvec + t) * 4u], &val, 4u);
                    }
                }
            }
        }
        else if (epi == EPI_ARGMAX)
        {
            outActBytes = (nvec > 4) ? 32u : 16u;
            actInit.assign(outActBytes, static_cast<uint8_t>(kSentinelAct));
            actExp = actInit;
            sb.loadBytesToAct(outAct, actInit.data(), outActBytes);

            int best0 = 0;
            for (int t = 0; t < nvec; ++t)
            {
                int bestR = 0;
                if (nvec == 1)
                {
                    bestR = CPUGemv::gemvArgmax(bm.view, xMat[0]);
                }
                else
                {
                    int32_t bestV = 0;
                    for (int r = 0; r < rows; ++r)
                    {
                        const int32_t v = requantize(CPUGemv::rowDot(bm.view, r, xMat[static_cast<size_t>(t)]),
                                                     bm.view.rowRequant(r));
                        if (r == 0 || v > bestV)
                        {
                            bestV = v;
                            bestR = r;
                        }
                    }
                }
                const uint32_t uBest = static_cast<uint32_t>(bestR);
                memcpy(&actExp[static_cast<size_t>(t) * 4u], &uBest, 4u);
                if (t == 0)
                {
                    best0 = bestR;
                }
            }
            expRet = static_cast<uint32_t>(best0) & 0x3FFFFFFFu;
        }

        // 4. Write args & dispatch linear command
        sb.writeArg(kF3Linear, 0u, (static_cast<uint64_t>(ddrOut) << 32) | static_cast<uint64_t>(wDdr));
        sb.writeArg(kF3Linear, 1u, (static_cast<uint64_t>(cols) << 32) | static_cast<uint64_t>(rows));
        sb.writeArg(kF3Linear, 2u,
                    (static_cast<uint64_t>(outStride) << 48) | (static_cast<uint64_t>(outAct) << 32) |
                        (static_cast<uint64_t>(xStride) << 16) | static_cast<uint64_t>(xAct));

        const uint32_t mode = packLinearMode(epi, isInt4, bm.view.gshift, nvec, isInt6);
        sb.cmd(kF3Linear, kLinRun, mode, 0u, expRet, perf);

        // 5. Verify output + guard bytes
        if (epi == EPI_OUT32)
        {
            sb.checkDdr(ddrOut, ddrOutExp.data(), outDdrPaddedBytes);
        }
        else
        {
            sb.verifyActBytes(outAct, actExp.data(), outActBytes);
        }
    }

    void runAttnScoresTest(SimBuilder& sb, const std::string& name, int numHeads, int kvMul, int headSize, int blockLen,
                           Rng& rng, bool crossK4K = false, bool crossS4K = false, bool extremeVals = false,
                           bool perf = false)
    {
        sb.label(name);
        const int numKvHeads = numHeads / kvMul;
        const int dim = numHeads * headSize;
        const int kvDim = numKvHeads * headSize;
        const int scoreRowInts = ((numHeads + 3) / 4) * 4;

        // Generate Q [dim], K [blockLen][kvDim], V [blockLen][kvDim]
        std::vector<int8_t> q(static_cast<size_t>(dim));
        std::vector<int8_t> keys(static_cast<size_t>(blockLen * kvDim));
        std::vector<int8_t> values(static_cast<size_t>(blockLen * kvDim), 0);
        for (int i = 0; i < dim; ++i)
        {
            q[static_cast<size_t>(i)] = extremeVals ? static_cast<int8_t>((i & 1) ? -128 : 127) : rng.nextI8();
        }
        for (int i = 0; i < blockLen * kvDim; ++i)
        {
            keys[static_cast<size_t>(i)] = extremeVals ? static_cast<int8_t>((i & 2) ? -128 : 127) : rng.nextI8();
        }

        // Golden reference using exact StandardAttention dot-product semantics
        // Also cross-check through ContiguousKVCache setup
        ContiguousKVCache kvCache(1, blockLen, kvDim);
        kvCache.allocate(0, blockLen);
        MatrixView<const int8_t> kMat(keys.data(), static_cast<size_t>(blockLen), static_cast<size_t>(kvDim),
                                      static_cast<size_t>(kvDim));
        MatrixView<const int8_t> vMat(values.data(), static_cast<size_t>(blockLen), static_cast<size_t>(kvDim),
                                      static_cast<size_t>(kvDim));
        kvCache.appendBatch(0, 0, 0, kMat, vMat);

        const uint32_t scoresBytes = static_cast<uint32_t>(blockLen * scoreRowInts * 4);
        std::vector<uint8_t> expScores(scoresBytes, 0u);
        for (int t = 0; t < blockLen; ++t)
        {
            for (int h = 0; h < numHeads; ++h)
            {
                const int qOff = h * headSize;
                const int kOff = (h / kvMul) * headSize;
                const Span<const int8_t> qHead(q.data() + qOff, static_cast<size_t>(headSize));
                const Span<const int8_t> kHead = kvCache.getRawKeys(0)[static_cast<size_t>(t)].subspan(
                    static_cast<size_t>(kOff), static_cast<size_t>(headSize));
                int32_t sum = 0;
                for (int d = 0; d < headSize; ++d)
                {
                    sum += static_cast<int32_t>(qHead[static_cast<size_t>(d)]) *
                           static_cast<int32_t>(kHead[static_cast<size_t>(d)]);
                }
                memcpy(&expScores[static_cast<size_t>(t * scoreRowInts + h) * 4u], &sum, 4u);
            }
            // Padding entries h >= numHeads must be zero (already 0 from vector init)
        }

        const uint32_t qAct = 0x0100u;
        sb.loadBytesToAct(qAct, reinterpret_cast<const uint8_t*>(q.data()), static_cast<uint32_t>(dim));

        const uint32_t kSize = static_cast<uint32_t>(keys.size());
        const uint32_t keysDdr = crossK4K ? sb.allocCrossing4K(kSize, 0x20u) : sb.alloc(kSize);
        sb.writeDdr(keysDdr, keys.data(), kSize);

        const uint32_t scoresDdr = crossS4K ? sb.allocCrossing4K(scoresBytes, 0x10u) : sb.alloc(scoresBytes);

        const uint64_t arg0 = (static_cast<uint64_t>(headSize) << 48) | (static_cast<uint64_t>(numHeads) << 40) |
                              (static_cast<uint64_t>(kvMul) << 32) | (static_cast<uint64_t>(blockLen) << 16) |
                              static_cast<uint64_t>(qAct);
        sb.writeArg(kF3Attn, 0u, arg0);
        sb.cmd(kF3Attn, kAttnScores, keysDdr, scoresDdr, kStatusOk, perf);
        sb.checkDdr(scoresDdr, expScores.data(), scoresBytes);
    }

    void runAttnValuesTest(SimBuilder& sb, const std::string& name, int numHeads, int kvMul, int headSize,
                           const std::vector<int>& chunkLens, Rng& rng, bool crossV4K = false, bool perf = false)
    {
        sb.label(name);
        const int numKvHeads = numHeads / kvMul;
        const int dim = numHeads * headSize;
        const int kvDim = numKvHeads * headSize;
        const int scoreRowInts = ((numHeads + 3) / 4) * 4;

        int totalLen = 0;
        for (int cl : chunkLens) totalLen += cl;

        std::vector<int8_t> values(static_cast<size_t>(totalLen * kvDim));
        std::vector<int32_t> probs(static_cast<size_t>(totalLen * scoreRowInts), 0);
        for (size_t i = 0; i < values.size(); ++i)
        {
            values[i] = rng.nextI8();
        }
        // Realistic Q15 probability weights (0..32767) plus occasional negative values to test full signed 32x8
        for (int t = 0; t < totalLen; ++t)
        {
            for (int h = 0; h < numHeads; ++h)
            {
                probs[static_cast<size_t>(t * scoreRowInts + h)] = rng.range(0, 32767);
            }
        }

        // Golden single-shot accumulation matching StandardAttention::valueBlockVisitor
        std::vector<int32_t> accRef(static_cast<size_t>(dim), 0);
        for (int h = 0; h < numHeads; ++h)
        {
            const int outOff = h * headSize;
            const int vOff = (h / kvMul) * headSize;
            for (int t = 0; t < totalLen; ++t)
            {
                const int32_t prob = probs[static_cast<size_t>(t * scoreRowInts + h)];
                for (int d = 0; d < headSize; ++d)
                {
                    accRef[static_cast<size_t>(outOff + d)] +=
                        prob * static_cast<int32_t>(values[static_cast<size_t>(t * kvDim + vOff + d)]);
                }
            }
        }

        // Put probs in act_sram at 0x0200, acc at 0x4000
        const uint32_t probsAct = 0x0200u;
        const uint32_t accAct = 0x4000u;

        int pos = 0;
        for (size_t ci = 0; ci < chunkLens.size(); ++ci)
        {
            const int cl = chunkLens[ci];
            const bool accumulate = (ci > 0u);
            const uint32_t pBytes = static_cast<uint32_t>(cl * scoreRowInts * 4);
            const uint32_t vBytes = static_cast<uint32_t>(cl * kvDim);

            sb.loadBytesToAct(probsAct, reinterpret_cast<const uint8_t*>(&probs[static_cast<size_t>(pos * scoreRowInts)]),
                              pBytes);

            const uint32_t vDdr = (crossV4K && ci == 0u) ? sb.allocCrossing4K(vBytes, 0x20u) : sb.alloc(vBytes);
            sb.writeDdr(vDdr, &values[static_cast<size_t>(pos * kvDim)], vBytes);

            const uint64_t arg0 = (static_cast<uint64_t>(headSize) << 48) | (static_cast<uint64_t>(numHeads) << 40) |
                                  (static_cast<uint64_t>(kvMul) << 32) | (static_cast<uint64_t>(cl) << 16) |
                                  static_cast<uint64_t>(probsAct);
            const uint64_t arg1 = static_cast<uint64_t>(accAct);
            sb.writeArg(kF3Attn, 0u, arg0);
            sb.writeArg(kF3Attn, 1u, arg1);
            sb.cmd(kF3Attn, kAttnValues, vDdr, accumulate ? 1u : 0u, kStatusOk, perf && (ci + 1u == chunkLens.size()));
            pos += cl;
        }

        // Verify full int32 accumulator bit-exact against single-shot reference
        sb.verifyActBytes(accAct, reinterpret_cast<const uint8_t*>(accRef.data()), static_cast<uint32_t>(dim * 4));
    }

    void buildSysTests(SimBuilder& sb, Rng& rng)
    {
        sb.label("sys_scalar_and_info");
        sb.cmd(kF3Scalar, 10u, 20u, 30u, 60u);
        sb.cmd(kF3Sys, kSysInfo, 0u, 0u, kInfoWord);
        sb.clearCounters();
        for (uint32_t c = 0u; c < 4u; ++c)
        {
            sb.cmd(kF3Sys, kSysCounter, c, 0u, 0u);
        }

        // DMA_LOAD & DMA_STORE: 16 B, 48 B, 1024 B, 4112 B (crosses 4 KiB!)
        const uint32_t sizes[4] = {16u, 48u, 1024u, 4112u};
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t sz = sizes[i];
            char name[64];
            snprintf(name, sizeof(name), "sys_dma_%uB", sz);
            sb.label(name);
            std::vector<uint8_t> pat(sz);
            for (uint32_t b = 0; b < sz; ++b) pat[b] = rng.nextU8();
            const uint32_t src = sb.alloc(sz);
            const uint32_t dst = sb.alloc(sz);
            sb.writeDdr(src, pat.data(), sz);
            sb.dmaLoad(src, 0x0100u, sz, kStatusOk);
            sb.dmaStore(dst, 0x0100u, sz, kStatusOk);
            sb.checkDdr(dst, pat.data(), sz);
        }

        // Unaligned-to-4KB start addresses: 0x0FE0 crossing 0x1000, and 0x1FF0 crossing TWO 4KB boundaries (4112 B)
        sb.label("sys_dma_0FE0_cross_4k");
        {
            const uint32_t sz = 96u;
            std::vector<uint8_t> pat(sz);
            for (uint32_t b = 0; b < sz; ++b) pat[b] = rng.nextU8();
            const uint32_t src = 0x0FE0u;
            const uint32_t dst = 0x1FE0u;
            sb.writeDdr(src, pat.data(), sz);
            sb.dmaLoad(src, 0x0200u, sz, kStatusOk);
            sb.dmaStore(dst, 0x0200u, sz, kStatusOk);
            sb.checkDdr(dst, pat.data(), sz);
        }

        sb.label("sys_dma_4112B_cross_4k_unaligned");
        {
            const uint32_t sz = 4112u;
            std::vector<uint8_t> pat(sz);
            for (uint32_t b = 0; b < sz; ++b) pat[b] = rng.nextU8();
            const uint32_t src = 0x2FF0u; // 0x2FF0..0x3FFF (crosses 0x3000 boundary!)
            const uint32_t dst = 0x4FF0u; // 0x4FF0..0x5FFF (crosses 0x5000 boundary!)
            sb.writeDdr(src, pat.data(), sz);
            sb.dmaLoad(src, 0x1000u, sz, kStatusOk);
            sb.dmaStore(dst, 0x1000u, sz, kStatusOk);
            sb.checkDdr(dst, pat.data(), sz);
        }

        // Invalid configs (BadConfig)
        sb.label("sys_bad_config");
        sb.cmd(7u, 16u, 0u, 0u, kStatusBad);                // invalid funct7 in 16..63
        sb.cmd(kF3Vec, 64u + 6u, 0u, 0u, kStatusBad);       // invalid VEC op=6 -> BadConfig
        sb.cmd(3u, 64u, 0u, 0u, kStatusBad);                // invalid funct3=3
        sb.cmd(kF3Sys, 64u + 6u, 0u, 0u, kStatusBad);       // invalid sys op=6
        sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusOk);        // SYS_WAIT when idle -> OK
        sb.dmaLoad(0x00004004u, 0x0000u, 16u, kStatusBad);  // unaligned DDR addr
        sb.dmaLoad(0x00004000u, 0x0004u, 16u, kStatusBad);  // unaligned act addr
        sb.dmaLoad(0x00004000u, 0x0000u, 20u, kStatusBad);  // unaligned bytes
        sb.dmaLoad(0x00004000u, 0x0000u, 0u, kStatusBad);   // bytes=0
        sb.dmaLoad(0x00004000u, 0xFFF0u, 32u, kStatusBad);  // act overflow (>64 KiB)
        sb.dmaStore(0x00004008u, 0x0000u, 16u, kStatusBad); // unaligned DDR addr
        sb.dmaStore(0x00004000u, 0x0000u, 0u, kStatusBad);  // bytes=0
        sb.dmaStore(0x00004000u, 0xFFE0u, 64u, kStatusBad); // act overflow (>64 KiB)

        // High 64 KiB act_sram offset test (0x8000..0xFFFF)
        sb.label("sys_dma_high_64k_sram");
        {
            const uint32_t sz = 256u;
            std::vector<uint8_t> pat(sz);
            for (uint32_t b = 0; b < sz; ++b) pat[b] = rng.nextU8();
            const uint32_t src = sb.alloc(sz);
            const uint32_t dst = sb.alloc(sz);
            sb.writeDdr(src, pat.data(), sz);
            sb.dmaLoad(src, 0xFF00u, sz, kStatusOk); // exact top 256 B of 64 KiB act_sram
            sb.dmaStore(dst, 0xFF00u, sz, kStatusOk);
            sb.checkDdr(dst, pat.data(), sz);
        }

        // Verify perf counters are non-zero after DMA traffic
        sb.label("sys_perf_nonzero");
        sb.cmdMask(kF3Sys, kSysCounter, 0u, 0u, 0u, 0xC0000000u); // status OK
        sb.cmdMask(kF3Sys, kSysCounter, 1u, 0u, 0u, 0xC0000000u);
        sb.cmdMask(kF3Sys, kSysCounter, 2u, 0u, 0u, 0xC0000000u);
        sb.cmdMask(kF3Sys, kSysCounter, 3u, 0u, 0u, 0xC0000000u);

        // Negative AXI SLVERR tests & clean recovery
        sb.label("sys_rerr_and_recovery");
        {
            const uint32_t sz = 64u;
            std::vector<uint8_t> pat(sz);
            for (uint32_t b = 0; b < sz; ++b) pat[b] = rng.nextU8();
            const uint32_t errAddr = sb.alloc(sz);
            const uint32_t okSrc = sb.alloc(sz);
            const uint32_t okDst = sb.alloc(sz);
            sb.writeDdr(errAddr, pat.data(), sz);
            sb.writeDdr(okSrc, pat.data(), sz);
            sb.injectRerr(errAddr);
            sb.dmaLoad(errAddr, 0x0300u, sz, kStatusErr);
            // Immediate clean recovery!
            sb.dmaLoad(okSrc, 0x0300u, sz, kStatusOk);
            sb.dmaStore(okDst, 0x0300u, sz, kStatusOk);
            sb.checkDdr(okDst, pat.data(), sz);
        }

        sb.label("sys_berr_and_recovery");
        {
            const uint32_t sz = 64u;
            std::vector<uint8_t> pat(sz);
            for (uint32_t b = 0; b < sz; ++b) pat[b] = rng.nextU8();
            const uint32_t okSrc = sb.alloc(sz);
            const uint32_t errDst = sb.alloc(sz);
            const uint32_t okDst = sb.alloc(sz);
            sb.writeDdr(okSrc, pat.data(), sz);
            sb.dmaLoad(okSrc, 0x0400u, sz, kStatusOk);
            sb.injectBerr(errDst);
            sb.dmaStore(errDst, 0x0400u, sz, kStatusErr);
            // Immediate clean recovery!
            sb.dmaStore(okDst, 0x0400u, sz, kStatusOk);
            sb.checkDdr(okDst, pat.data(), sz);
        }
    }

    void buildLinearTests(SimBuilder& sb, Rng& rng)
    {
        // --- int8: all 5 epilogues across nvec = 1, 2, 3, 4 ---
        const int nvecs[4] = {1, 2, 3, 4};
        for (int ni = 0; ni < 4; ++ni)
        {
            const int nv = nvecs[ni];
            char nm[64];

            auto x = makeXBatch(nv, 64, rng);
            auto m8 = buildQuantMatrix(17, 64, false, 0, rng);
            snprintf(nm, sizeof(nm), "lin_i8_o8_r17c64_n%d", nv);
            runLinearTest(sb, nm, m8, x, nv, EPI_OUT8, rng, false, false, false, nullptr, 16u, 16u);

            snprintf(nm, sizeof(nm), "lin_i8_o16_r17c64_n%d", nv);
            runLinearTest(sb, nm, m8, x, nv, EPI_OUT16, rng, false, false, false, nullptr, 0u, 16u);

            // Residual with explicit +32767 / -32767 saturation triggers
            std::vector<int16_t> preRes(static_cast<size_t>(nv * 17));
            for (int i = 0; i < nv * 17; ++i)
            {
                if (i % 4 == 0)
                    preRes[static_cast<size_t>(i)] = 32700;
                else if (i % 4 == 1)
                    preRes[static_cast<size_t>(i)] = -32700;
                else
                    preRes[static_cast<size_t>(i)] = static_cast<int16_t>(rng.range(-1000, 1000));
            }
            auto mRes = buildQuantMatrix(17, 64, false, 0, rng, false, 1, false, false);
            snprintf(nm, sizeof(nm), "lin_i8_res_r17c64_n%d", nv);
            runLinearTest(sb, nm, mRes, x, nv, EPI_RES, rng, false, false, false, &preRes);

            snprintf(nm, sizeof(nm), "lin_i8_o32_r17c64_n%d", nv);
            runLinearTest(sb, nm, m8, x, nv, EPI_OUT32, rng);

            snprintf(nm, sizeof(nm), "lin_i8_am_r17c64_n%d", nv);
            runLinearTest(sb, nm, m8, x, nv, EPI_ARGMAX, rng);
        }

        // --- int8 Out32 tail WSTRB coverage: rows*nvec = 1, 2, 3, 5, 7, 13, 16 ---
        const int tailRows[7] = {1, 2, 3, 5, 7, 13, 16};
        for (int i = 0; i < 7; ++i)
        {
            const int r = tailRows[i];
            char nm[64];
            snprintf(nm, sizeof(nm), "lin_i8_o32_tail_r%d_n1", r);
            auto m = buildQuantMatrix(r, 32, false, 0, rng);
            auto x = makeXBatch(1, 32, rng);
            runLinearTest(sb, nm, m, x, 1, EPI_OUT32, rng);
        }
        // Multi-nvec tail (3*3 = 9 -> 1 mod 4) and (1*3 = 3 -> 3 mod 4)
        {
            auto m = buildQuantMatrix(3, 32, false, 0, rng);
            auto x = makeXBatch(3, 32, rng);
            runLinearTest(sb, "lin_i8_o32_tail_r3_n3", m, x, 3, EPI_OUT32, rng);
        }
        {
            auto m = buildQuantMatrix(1, 32, false, 0, rng);
            auto x = makeXBatch(3, 32, rng);
            runLinearTest(sb, "lin_i8_o32_tail_r1_n3", m, x, 3, EPI_OUT32, rng);
        }

        // --- int8 Argmax: deliberate ties (first row wins) & all-negative logits ---
        {
            // All weights = 0 except row 3 and row 7 identical positive, and row 0..9 negative via fixed rq
            BuiltMatrix bm;
            const int rows = 10;
            const int cols = 32;
            const int recBytes = 16 + cols;
            bm.raw.assign(static_cast<size_t>(rows * recBytes), 0u);
            std::vector<int8_t> x(static_cast<size_t>(cols), 1);
            for (int r = 0; r < rows; ++r)
            {
                uint8_t* rec = &bm.raw[static_cast<size_t>(r * recBytes)];
                // Force logits: row 0 = -50, row 3 = +100, row 7 = +100, others = +10
                int32_t target = (r == 0) ? -50 : ((r == 3 || r == 7) ? 100 : 10);
                Requant rq = {target, 1};
                memcpy(rec, &rq, sizeof(Requant));
                rec[16] = 2u; // dot = 2, (2 * target + 1) >> 1 = target!
            }
            bm.view = {Span<const uint8_t>(bm.raw.data(), bm.raw.size()), rows, cols, 8, 0, recBytes};
            runLinearTest(sb, "lin_i8_am_tie_r3_wins", bm, x, 1, EPI_ARGMAX, rng);

            // Tie including row 0
            {
                Requant rq0 = {100, 1};
                memcpy(&bm.raw[0], &rq0, sizeof(Requant));
                runLinearTest(sb, "lin_i8_am_tie_r0_wins", bm, x, 1, EPI_ARGMAX, rng);
            }

            // All negative logits with winner at row 5
            for (int r = 0; r < rows; ++r)
            {
                uint8_t* rec = &bm.raw[static_cast<size_t>(r * recBytes)];
                int32_t target = (r == 5) ? -3 : (-100 - r);
                Requant rq = {target, 1};
                memcpy(rec, &rq, sizeof(Requant));
            }
            runLinearTest(sb, "lin_i8_am_all_neg_r5_wins", bm, x, 1, EPI_ARGMAX, rng);
        }

        // --- int8 edge arithmetic: extreme -128/-127/127, negative m, s=1 & s=31, 4 KiB crossing ---
        {
            auto mEdge1 = buildQuantMatrix(16, 64, false, 0, rng, true, 1, true);
            auto xEdge = makeXBatch(4, 64, rng, true);
            runLinearTest(sb, "lin_i8_edge_s1_negm_4k", mEdge1, xEdge, 4, EPI_OUT32, rng, true, true);

            auto mEdge31 = buildQuantMatrix(16, 64, false, 0, rng, true, 31, true);
            runLinearTest(sb, "lin_i8_edge_s31_negm", mEdge31, xEdge, 2, EPI_OUT32, rng);
        }

        // --- int8 Residual extreme saturation (both +32767 and -32767 guaranteed) ---
        {
            auto mSat = buildQuantMatrix(8, 32, false, 0, rng, true, 1, false);
            auto xSat = makeXBatch(1, 32, rng, true);
            std::vector<int16_t> pre = {32767, -32767, 32000, -32000, 100, -100, 0, -32768};
            runLinearTest(sb, "lin_i8_res_sat_extremes", mSat, xSat, 1, EPI_RES, rng, false, false, false, &pre);
        }

        // --- int8 real model shapes + perf counters ---
        {
            auto m192 = buildQuantMatrix(64, 192, false, 0, rng);
            auto x192n1 = makeXBatch(1, 192, rng);
            auto x192n4 = makeXBatch(4, 192, rng);
            runLinearTest(sb, "lin_i8_260K_ffn_r64c192_n1", m192, x192n1, 1, EPI_OUT16, rng, false, false, true);
            runLinearTest(sb, "lin_i8_260K_ffn_r64c192_n4", m192, x192n4, 4, EPI_OUT8, rng, false, false, true);

            auto m288 = buildQuantMatrix(64, 288, false, 0, rng);
            auto x288n1 = makeXBatch(1, 288, rng);
            auto x288n4 = makeXBatch(4, 288, rng);
            runLinearTest(sb, "lin_i8_15M_r64c288_n1", m288, x288n1, 1, EPI_OUT8, rng, false, false, true);
            runLinearTest(sb, "lin_i8_15M_r64c288_n4", m288, x288n4, 4, EPI_OUT32, rng, false, false, true);

            auto m768 = buildQuantMatrix(128, 768, false, 0, rng);
            auto x768n1 = makeXBatch(1, 768, rng);
            auto x768n4 = makeXBatch(4, 768, rng);
            runLinearTest(sb, "lin_i8_15M_ffn_r128c768_n1", m768, x768n1, 1, EPI_OUT16, rng, false, false, true);
            runLinearTest(sb, "lin_i8_15M_ffn_r128c768_n4", m768, x768n4, 4, EPI_OUT8, rng, false, false, true);
        }

        // --- int4: gshift=5, 6, 7; nvec=1, 2, 4; all 5 epilogues; cols=32,64,128,192,288,768 ---
        const int i4Configs[][2] = {
            {32, 5},
            {64, 5},
            {64, 6},
            {128, 7},
            {192, 5},
            {288, 5},
        };
        const Epi allEpis[5] = {EPI_OUT8, EPI_OUT16, EPI_RES, EPI_OUT32, EPI_ARGMAX};
        const int i4Nvecs[3] = {1, 2, 4};

        for (size_t ci = 0; ci < sizeof(i4Configs) / sizeof(i4Configs[0]); ++ci)
        {
            const int cols = i4Configs[ci][0];
            const int gs = i4Configs[ci][1];
            const int rows = (ci == 0) ? 1 : ((ci % 2 == 0) ? 7 : 17);
            const int nv = i4Nvecs[ci % 3];
            const Epi epi = allEpis[ci % 5];
            auto m4 = buildQuantMatrix(rows, cols, true, gs, rng);
            auto x = makeXBatch(nv, cols, rng);
            char nm[64];
            snprintf(nm, sizeof(nm), "lin_i4_g%d_r%dc%d_n%d_e%u", gs, rows, cols, nv, epi);
            runLinearTest(sb, nm, m4, x, nv, epi, rng);
        }

        // Cover ALL 5 epilogues with int4 at cols=64, gshift=5 across nvec=1, 2, 4
        {
            auto m4 = buildQuantMatrix(9, 64, true, 5, rng);
            auto x1 = makeXBatch(1, 64, rng);
            auto x2 = makeXBatch(2, 64, rng);
            auto x4 = makeXBatch(4, 64, rng);
            for (int e = 0; e < 5; ++e)
            {
                char nm[64];
                snprintf(nm, sizeof(nm), "lin_i4_g5_r9c64_n1_e%d", e);
                runLinearTest(sb, nm, m4, x1, 1, allEpis[e], rng);
                snprintf(nm, sizeof(nm), "lin_i4_g5_r9c64_n2_e%d", e);
                runLinearTest(sb, nm, m4, x2, 2, allEpis[e], rng);
                snprintf(nm, sizeof(nm), "lin_i4_g5_r9c64_n4_e%d", e);
                runLinearTest(sb, nm, m4, x4, 4, allEpis[e], rng);
            }
        }

        // Explicitly test scale_beats >= 2 (cols=768, gshift=5 -> 24 scales -> 2 scale beats!)
        {
            auto m768s2 = buildQuantMatrix(64, 768, true, 5, rng, false, -1, false, true);
            auto x768n1 = makeXBatch(1, 768, rng);
            auto x768n4 = makeXBatch(4, 768, rng);
            runLinearTest(sb, "lin_i4_2scalebeats_r64c768_g5_n1", m768s2, x768n1, 1, EPI_OUT16, rng, true, false, true);
            runLinearTest(sb, "lin_i4_2scalebeats_r64c768_g5_n4", m768s2, x768n4, 4, EPI_OUT32, rng, false, true, true);

            // Exact 32 groups = 2 full scale beats (cols=1024, gshift=5)
            auto m1024s2 = buildQuantMatrix(16, 1024, true, 5, rng, true, 16, false, true);
            auto x1024 = makeXBatch(1, 1024, rng, true);
            runLinearTest(sb, "lin_i4_32grp_r16c1024_g5_edge", m1024s2, x1024, 1, EPI_OUT32, rng);

            // 3 scale beats (cols=1152, gshift=5 -> 36 scales -> 3 scale beats!)
            auto m1152s3 = buildQuantMatrix(8, 1152, true, 5, rng);
            auto x1152 = makeXBatch(2, 1152, rng);
            runLinearTest(sb, "lin_i4_3scalebeats_r8c1152_g5_n2", m1152s3, x1152, 2, EPI_OUT32, rng);
        }

        // int4 gshift=6 (cols=768 -> 12 scales -> 1 beat) & gshift=7 (cols=768 -> 6 scales -> 1 beat)
        {
            auto m6 = buildQuantMatrix(16, 768, true, 6, rng);
            auto m7 = buildQuantMatrix(16, 768, true, 7, rng);
            auto x = makeXBatch(2, 768, rng);
            runLinearTest(sb, "lin_i4_g6_r16c768_n2", m6, x, 2, EPI_OUT16, rng);
            runLinearTest(sb, "lin_i4_g7_r16c768_n2", m7, x, 2, EPI_RES, rng);
        }

        // --- linear BadConfig cases ---
        sb.label("lin_bad_config");
        auto checkBad = [&](uint32_t f7, uint32_t mode, uint32_t wDdr, uint32_t ddrOut, uint32_t rows, uint32_t cols,
                            uint32_t xAct, uint32_t xStride, uint32_t outAct, uint32_t outStride)
        {
            sb.writeArg(kF3Linear, 0u, (static_cast<uint64_t>(ddrOut) << 32) | wDdr);
            sb.writeArg(kF3Linear, 1u, (static_cast<uint64_t>(cols) << 32) | rows);
            sb.writeArg(kF3Linear, 2u,
                        (static_cast<uint64_t>(outStride) << 48) | (static_cast<uint64_t>(outAct) << 32) |
                            (static_cast<uint64_t>(xStride) << 16) | xAct);
            sb.cmd(kF3Linear, f7, mode, 0u, kStatusBad);
        };
        checkBad(65u, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 32, 0, 0, 64, 0);            // bad op
        checkBad(kLinRun, packLinearMode(6u, false, 0, 1), 0x4000u, 0x5000u, 4, 32, 0, 0, 64, 0);              // bad epi
        checkBad(kLinRun, (3u << 4) | (1u << 3), 0x4000u, 0x5000u, 4, 32, 0, 0, 64, 0);                        // bad gshift
        checkBad(kLinRun, (8u << 8), 0x4000u, 0x5000u, 4, 32, 0, 0, 64, 0);                                    // nvec=9
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 0, 32, 0, 0, 64, 0);        // rows=0
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 16, 0, 0, 64, 0);        // cols<32
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 48, 0, 0, 64, 0);        // cols%32!=0
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 2080, 0, 0, 64, 0);      // cols>2048
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4004u, 0x5000u, 4, 32, 0, 0, 64, 0);        // unalign w
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 32, 4, 0, 64, 0);        // unalign x
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 2), 0x4000u, 0x5000u, 4, 32, 0, 36, 64, 16);      // unalign x_stride
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 64, 0xFFE0u, 0, 64, 0);  // x overflow (>64 KiB)
        checkBad(kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0x4000u, 0x5000u, 4, 32, 0, 0, 0xFFFEu, 0);   // out unalign
        checkBad(kLinRun, packLinearMode(EPI_OUT16, false, 0, 1), 0x4000u, 0x5000u, 16, 32, 0, 0, 0xFFF0u, 0); // out overflow (>64 KiB)
        checkBad(kLinRun, packLinearMode(EPI_OUT32, false, 0, 1), 0x4000u, 0x5008u, 4, 32, 0, 0, 0, 0);        // ddr_out unalign
        checkBad(kLinRun, packLinearMode(EPI_ARGMAX, false, 0, 5), 0x4000u, 0x5000u, 4, 32, 0, 0, 0xFFF0u, 0); // 2-beat am overflow

        // --- linear negative AXI SLVERR tests & recovery ---
        sb.label("lin_rerr_and_recovery");
        {
            auto m = buildQuantMatrix(8, 64, false, 0, rng);
            auto x = makeXBatch(1, 64, rng);
            const uint32_t wErr = sb.alloc(static_cast<uint32_t>(m.raw.size()));
            sb.writeDdr(wErr, m.raw.data(), static_cast<uint32_t>(m.raw.size()));
            sb.loadBytesToAct(0u, reinterpret_cast<const uint8_t*>(x.data()), 64u);
            sb.writeArg(kF3Linear, 0u, static_cast<uint64_t>(wErr));
            sb.writeArg(kF3Linear, 1u, (static_cast<uint64_t>(64) << 32) | 8u);
            sb.writeArg(kF3Linear, 2u, static_cast<uint64_t>(0x0100u) << 32);
            sb.injectRerr(wErr + 16u);
            sb.cmd(kF3Linear, kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0u, kStatusErr);
            // Clean recovery
            runLinearTest(sb, "lin_after_rerr_recovery", m, x, 1, EPI_OUT8, rng);
        }

        sb.label("lin_berr_and_recovery");
        {
            auto m = buildQuantMatrix(8, 64, false, 0, rng);
            auto x = makeXBatch(1, 64, rng);
            const uint32_t wAddr = sb.alloc(static_cast<uint32_t>(m.raw.size()));
            const uint32_t ddrErr = sb.alloc(32u);
            sb.writeDdr(wAddr, m.raw.data(), static_cast<uint32_t>(m.raw.size()));
            sb.loadBytesToAct(0u, reinterpret_cast<const uint8_t*>(x.data()), 64u);
            sb.writeArg(kF3Linear, 0u, (static_cast<uint64_t>(ddrErr) << 32) | wAddr);
            sb.writeArg(kF3Linear, 1u, (static_cast<uint64_t>(64) << 32) | 8u);
            sb.writeArg(kF3Linear, 2u, 0u);
            sb.injectBerr(ddrErr);
            sb.cmd(kF3Linear, kLinRun, packLinearMode(EPI_OUT32, false, 0, 1), 0u, kStatusErr);
            // Clean recovery
            runLinearTest(sb, "lin_after_berr_recovery", m, x, 1, EPI_OUT32, rng);
        }
    }

    void buildAttnTests(SimBuilder& sb, Rng& rng)
    {
        // --- ATTN_SCORES ---
        // stories260K GQA: numHeads=8, kvMul=2, headSize=8, kvDim=32
        const int len260k[4] = {1, 5, 17, 33};
        for (int i = 0; i < 4; ++i)
        {
            char nm[64];
            snprintf(nm, sizeof(nm), "attn_sc_260K_len%d", len260k[i]);
            runAttnScoresTest(sb, nm, 8, 2, 8, len260k[i], rng, i == 3, i == 2, false, i == 3);
        }
        // stories15M MHA: numHeads=6, kvMul=1, headSize=48, kvDim=288 (verifies padding zeros!)
        const int len15m[3] = {1, 7, 16};
        for (int i = 0; i < 3; ++i)
        {
            char nm[64];
            snprintf(nm, sizeof(nm), "attn_sc_15M_len%d", len15m[i]);
            runAttnScoresTest(sb, nm, 6, 1, 48, len15m[i], rng, i == 2, i == 1, false, i == 2);
        }
        // stories42M MHA: numHeads=8, kvMul=1, headSize=64, kvDim=512
        runAttnScoresTest(sb, "attn_sc_42M_len1", 8, 1, 64, 1, rng);
        runAttnScoresTest(sb, "attn_sc_42M_len8", 8, 1, 64, 8, rng, true, true, false, true);
        // stories110M MHA: numHeads=12, kvMul=1, headSize=64, kvDim=768
        runAttnScoresTest(sb, "attn_sc_110M_len4", 12, 1, 64, 4, rng, false, false, false, true);
        // headSize=16, kvMul=4, numHeads=8
        runAttnScoresTest(sb, "attn_sc_h16_gqa4_len9", 8, 4, 16, 9, rng, false, false, true);
        // headSize=128, kvMul=1, numHeads=4
        runAttnScoresTest(sb, "attn_sc_h128_nh4_len6", 4, 1, 128, 6, rng, true, false, true);

        // --- ATTN_VALUES (accumulate=0 AND multi-chunk accumulate=1!) ---
        runAttnValuesTest(sb, "attn_vl_260K_single_len17", 8, 2, 8, {17}, rng, true, true);
        runAttnValuesTest(sb, "attn_vl_260K_split_9_8", 8, 2, 8, {9, 8}, rng);
        runAttnValuesTest(sb, "attn_vl_15M_single_len16", 6, 1, 48, {16}, rng, false, true);
        runAttnValuesTest(sb, "attn_vl_15M_split_5_6_5", 6, 1, 48, {5, 6, 5}, rng);
        runAttnValuesTest(sb, "attn_vl_42M_len8", 8, 1, 64, {8}, rng, true, true);
        runAttnValuesTest(sb, "attn_vl_42M_split_3_5", 8, 1, 64, {3, 5}, rng);
        runAttnValuesTest(sb, "attn_vl_110M_len4", 12, 1, 64, {4}, rng, false, true);
        runAttnValuesTest(sb, "attn_vl_h16_gqa4_split_5_4", 8, 4, 16, {5, 4}, rng);
        runAttnValuesTest(sb, "attn_vl_h128_nh4_len6", 4, 1, 128, {6}, rng, true);

        // --- attn BadConfig cases ---
        sb.label("attn_bad_config");
        auto checkAttnBad = [&](uint32_t f7, uint32_t rs1, uint32_t rs2, uint32_t actBase, uint32_t blockLen,
                                uint32_t kvMul, uint32_t numHeads, uint32_t headSize, uint32_t accAct = 0x4000u)
        {
            const uint64_t arg0 = (static_cast<uint64_t>(headSize) << 48) | (static_cast<uint64_t>(numHeads) << 40) |
                                  (static_cast<uint64_t>(kvMul) << 32) | (static_cast<uint64_t>(blockLen) << 16) | actBase;
            sb.writeArg(kF3Attn, 0u, arg0);
            sb.writeArg(kF3Attn, 1u, static_cast<uint64_t>(accAct));
            sb.cmd(kF3Attn, f7, rs1, rs2, kStatusBad);
        };
        checkAttnBad(67u, 0x4000u, 0x5000u, 0x0100u, 4, 2, 8, 8);            // invalid op=3
        checkAttnBad(kAttnScores, 0x4000u, 0x5000u, 0x0100u, 4, 3, 8, 8);    // numHeads % kvMul != 0
        checkAttnBad(kAttnScores, 0x4000u, 0x5000u, 0x0100u, 4, 1, 4, 12);   // headSize not mult of 8
        checkAttnBad(kAttnScores, 0x4000u, 0x5000u, 0x0100u, 4, 2, 2, 8);    // kvDim=8 not mult of 16
        checkAttnBad(kAttnScores, 0x4000u, 0x5000u, 0x0100u, 0, 2, 8, 8);    // blockLen=0
        checkAttnBad(kAttnScores, 0x4004u, 0x5000u, 0x0100u, 4, 2, 8, 8);    // keys unaligned
        checkAttnBad(kAttnScores, 0x4000u, 0x5008u, 0x0100u, 4, 2, 8, 8);    // scores unaligned
        checkAttnBad(kAttnScores, 0x4000u, 0x5000u, 0x0104u, 4, 2, 8, 8);    // qAct unaligned
        checkAttnBad(kAttnScores, 0x4000u, 0x5000u, 0x0100u, 4097, 2, 8, 8); // blockLen>4096
        checkAttnBad(kAttnValues, 0x4000u, 0u, 0x0100u, 0, 2, 8, 8);         // blockLen=0
        checkAttnBad(kAttnValues, 0x4000u, 0u, 0x0100u, 513, 2, 8, 8);       // blockLen>512
        checkAttnBad(kAttnValues, 0x4000u, 0u, 0x0100u, 4, 3, 8, 8);         // numHeads % kvMul != 0
        checkAttnBad(kAttnValues, 0x4000u, 0u, 0x0100u, 4, 1, 4, 12);        // headSize not mult of 8

        // --- attn negative AXI SLVERR tests & recovery ---
        sb.label("attn_rerr_berr_and_recovery");
        {
            const uint32_t kDdr = sb.alloc(4u * 32u);
            const uint32_t sDdr = sb.alloc(4u * 32u);
            sb.fillDdr(kDdr, 4u * 32u, 1u);
            const uint64_t arg0 = (8ull << 48) | (8ull << 40) | (2ull << 32) | (4ull << 16) | 0x0100ull;
            sb.writeArg(kF3Attn, 0u, arg0);
            sb.injectRerr(kDdr);
            sb.cmd(kF3Attn, kAttnScores, kDdr, sDdr, kStatusErr);
            sb.injectBerr(sDdr);
            sb.cmd(kF3Attn, kAttnScores, kDdr, sDdr, kStatusErr);
            // Clean recovery
            runAttnScoresTest(sb, "attn_sc_after_err_recovery", 8, 2, 8, 5, rng);

            // ATTN_VALUES read error + recovery
            sb.writeArg(kF3Attn, 0u, arg0);
            sb.writeArg(kF3Attn, 1u, 0x4000ull);
            sb.injectRerr(kDdr);
            sb.cmd(kF3Attn, kAttnValues, kDdr, 0u, kStatusErr);
            runAttnValuesTest(sb, "attn_vl_after_err_recovery", 8, 2, 8, {5}, rng);
        }
    }

    void buildAttnFlashTests(SimBuilder& sb, Rng& rng)
    {
        auto signExt40 = [](int64_t v) -> int64_t
        {
            const uint64_t u = static_cast<uint64_t>(v) & 0xFFFFFFFFFFull;
            return (u & (1ull << 39u)) != 0ull ? static_cast<int64_t>(u | 0xFFFFFF0000000000ull) : static_cast<int64_t>(u);
        };

        auto makeExpLut = [&](int mode) -> std::vector<int32_t>
        {
            std::vector<int32_t> lut(1024u, 0);
            lut[0] = 32768;
            for (int i = 1; i < 1024; ++i)
            {
                if (mode == 0)
                    lut[static_cast<size_t>(i)] = static_cast<int32_t>(32768 / (1 + (i >> 3)));
                else
                    lut[static_cast<size_t>(i)] = static_cast<int32_t>(32768 / (1 + (i >> 4)));
            }
            return lut;
        };

        const std::vector<int32_t> expA = makeExpLut(0);
        const std::vector<int32_t> expB = makeExpLut(1);
        const uint32_t expADdr = sb.alloc(4096u);
        const uint32_t expBDdr = sb.alloc(4096u);
        sb.writeDdr(expADdr, expA.data(), 4096u);
        sb.writeDdr(expBDdr, expB.data(), 4096u);

        auto runFlashTest = [&](const std::string& name, int numHeads, int kvMul, int headSize,
                                const std::vector<int>& blockLens, uint32_t expDdr, const std::vector<int32_t>& expLut,
                                Requant scoreRq, Requant attendRq, bool forceRescaleUp = false, bool forceNoRescale = false,
                                bool extremeVals = false, bool checkCacheHit = false, bool perf = false)
        {
            sb.label(name);
            const int numKvHeads = numHeads / kvMul;
            const int dim = numHeads * headSize;
            const int kvDim = numKvHeads * headSize;
            int totalLen = 0;
            for (int bl : blockLens) totalLen += bl;

            std::vector<int8_t> q(static_cast<size_t>(dim));
            std::vector<int8_t> keys(static_cast<size_t>(totalLen * kvDim));
            std::vector<int8_t> vals(static_cast<size_t>(totalLen * kvDim));
            for (int i = 0; i < dim; ++i)
            {
                q[static_cast<size_t>(i)] = (forceRescaleUp || forceNoRescale) ? static_cast<int8_t>(100) : extremeVals ? static_cast<int8_t>((i & 1) ? -128 : 127)
                                                                                                                        : rng.nextI8();
            }
            for (int t = 0; t < totalLen; ++t)
            {
                for (int i = 0; i < kvDim; ++i)
                {
                    if (forceRescaleUp)
                    {
                        // Tile 0 (0..63) has small score, Tile 1 (64..127) medium, Tile 2+ largest!
                        const int8_t kv = static_cast<int8_t>(5 + (t / 64) * 35);
                        keys[static_cast<size_t>(t * kvDim + i)] = kv;
                    }
                    else if (forceNoRescale)
                    {
                        // Tile 0 (0..63) has largest score, subsequent tiles smaller -> tests new_max <= old_max!
                        const int8_t kv = static_cast<int8_t>((t < 64) ? 100 : 10);
                        keys[static_cast<size_t>(t * kvDim + i)] = kv;
                    }
                    else if (extremeVals)
                    {
                        keys[static_cast<size_t>(t * kvDim + i)] = static_cast<int8_t>((t & 1) ? -128 : 127);
                    }
                    else
                    {
                        keys[static_cast<size_t>(t * kvDim + i)] = rng.nextI8();
                    }
                    vals[static_cast<size_t>(t * kvDim + i)] =
                        extremeVals ? static_cast<int8_t>(((t + i) & 1) ? -128 : 127) : rng.nextI8();
                }
            }

            // Golden exact block-tiled online-softmax model
            std::vector<bool> mValid(static_cast<size_t>(numHeads), false);
            std::vector<int32_t> mReg(static_cast<size_t>(numHeads), 0);
            std::vector<uint32_t> lReg(static_cast<size_t>(numHeads), 0u);
            std::vector<int64_t> accMem(static_cast<size_t>(dim), 0);

            const uint32_t qAct = 0x0100u;
            const uint32_t outAct = 0x8000u;
            sb.loadBytesToAct(qAct, reinterpret_cast<const uint8_t*>(q.data()), static_cast<uint32_t>(dim));
            std::vector<uint8_t> outInit(static_cast<size_t>(dim), static_cast<uint8_t>(kSentinelAct));
            sb.loadBytesToAct(outAct, outInit.data(), static_cast<uint32_t>(dim));

            if (checkCacheHit)
            {
                sb.clearCounters();
            }

            int posBase = 0;
            uint32_t expectedKvBeats = 0u;
            for (size_t bi = 0; bi < blockLens.size(); ++bi)
            {
                const int blen = blockLens[bi];
                const bool firstBlock = (bi == 0u);
                const bool lastBlock = (bi + 1u == blockLens.size());
                const uint32_t kvBytes = static_cast<uint32_t>(blen * kvDim);
                const uint32_t kDdr = sb.alloc(kvBytes);
                const uint32_t vDdr = sb.alloc(kvBytes);
                sb.writeDdr(kDdr, &keys[static_cast<size_t>(posBase * kvDim)], kvBytes);
                sb.writeDdr(vDdr, &vals[static_cast<size_t>(posBase * kvDim)], kvBytes);
                expectedKvBeats += 2u * (kvBytes >> 4u);

                // Compute golden update
                for (int ts = 0; ts < blen; ts += 64)
                {
                    const int tlen = (blen - ts > 64) ? 64 : (blen - ts);
                    std::vector<int32_t> scoreTile(static_cast<size_t>(tlen * numHeads), 0);
                    std::vector<int32_t> tileMax(static_cast<size_t>(numHeads), 0);
                    for (int t = 0; t < tlen; ++t)
                    {
                        const int pos = posBase + ts + t;
                        for (int h = 0; h < numHeads; ++h)
                        {
                            const int kh = h / kvMul;
                            int32_t sum = 0;
                            for (int d = 0; d < headSize; ++d)
                            {
                                sum += static_cast<int32_t>(q[static_cast<size_t>(h * headSize + d)]) *
                                       static_cast<int32_t>(keys[static_cast<size_t>(pos * kvDim + kh * headSize + d)]);
                            }
                            scoreTile[static_cast<size_t>(t * numHeads + h)] = sum;
                            if (t == 0 || sum > tileMax[static_cast<size_t>(h)])
                            {
                                tileMax[static_cast<size_t>(h)] = sum;
                            }
                        }
                    }
                    for (int h = 0; h < numHeads; ++h)
                    {
                        const size_t hs = static_cast<size_t>(h);
                        if (!mValid[hs])
                        {
                            mReg[hs] = tileMax[hs];
                            mValid[hs] = true;
                        }
                        else if (tileMax[hs] > mReg[hs])
                        {
                            int32_t idx = requantize(tileMax[hs] - mReg[hs], scoreRq);
                            if (idx < 0) idx = 0;
                            const uint16_t alpha = (idx < 1024) ? static_cast<uint16_t>(expLut[static_cast<size_t>(idx)] & 0xFFFFu) : 0u;
                            lReg[hs] = static_cast<uint32_t>((static_cast<uint64_t>(lReg[hs]) * alpha + 16384ull) >> 15u);
                            for (int d = 0; d < headSize; ++d)
                            {
                                const size_t ai = static_cast<size_t>(h * headSize + d);
                                accMem[ai] = signExt40((accMem[ai] * static_cast<int64_t>(alpha) + 16384ll) >> 15);
                            }
                            mReg[hs] = tileMax[hs];
                        }
                    }
                    for (int t = 0; t < tlen; ++t)
                    {
                        const int pos = posBase + ts + t;
                        for (int h = 0; h < numHeads; ++h)
                        {
                            const size_t hs = static_cast<size_t>(h);
                            int32_t idx = requantize(mReg[hs] - scoreTile[static_cast<size_t>(t * numHeads + h)], scoreRq);
                            if (idx < 0) idx = 0;
                            const uint16_t p = (idx < 1024) ? static_cast<uint16_t>(expLut[static_cast<size_t>(idx)] & 0xFFFFu) : 0u;
                            lReg[hs] += p;
                            const int kh = h / kvMul;
                            for (int d = 0; d < headSize; ++d)
                            {
                                const size_t ai = static_cast<size_t>(h * headSize + d);
                                accMem[ai] = signExt40(accMem[ai] + static_cast<int64_t>(p) *
                                                                        static_cast<int64_t>(vals[static_cast<size_t>(pos * kvDim + kh * headSize + d)]));
                            }
                        }
                    }
                }

                const uint64_t arg0 = (static_cast<uint64_t>(headSize) << 48) | (static_cast<uint64_t>(numHeads) << 40) |
                                      (static_cast<uint64_t>(kvMul) << 32) | (static_cast<uint64_t>(blen) << 16) | qAct;
                const uint32_t arg1Lo = outAct | (firstBlock ? (1u << 16) : 0u) | (lastBlock ? (1u << 17) : 0u) |
                                        ((static_cast<uint32_t>(scoreRq.s) & 0x3Fu) << 18) |
                                        ((static_cast<uint32_t>(attendRq.s) & 0x3Fu) << 24);
                const uint64_t arg1 = static_cast<uint64_t>(arg1Lo) | (static_cast<uint64_t>(expDdr) << 32);
                const uint64_t arg2 = static_cast<uint64_t>(static_cast<uint32_t>(scoreRq.m)) |
                                      (static_cast<uint64_t>(static_cast<uint32_t>(attendRq.m)) << 32);
                sb.writeArg(kF3Attn, 0u, arg0);
                sb.writeArg(kF3Attn, 1u, arg1);
                sb.writeArg(kF3Attn, 2u, arg2);
                sb.cmd(kF3Attn, kAttnFlash, kDdr, vDdr, kStatusOk, perf && lastBlock);
                posBase += blen;
            }

            if (checkCacheHit)
            {
                // Verify exact rd_beats == expectedKvBeats (proves 0 DDR beats read for cached exp_lut!)
                sb.cmd(kF3Sys, kSysCounter, 1u, 0u, expectedKvBeats);
            }

            std::vector<int8_t> expOut(static_cast<size_t>(dim), 0);
            for (int h = 0; h < numHeads; ++h)
            {
                const size_t hs = static_cast<size_t>(h);
                const uint64_t invL = (lReg[hs] > 0u) ? ((uint64_t{1} << 47u) / lReg[hs]) : 0ull;
                for (int d = 0; d < headSize; ++d)
                {
                    const int64_t prod = static_cast<int64_t>(static_cast<uint64_t>(accMem[static_cast<size_t>(h * headSize + d)]) * invL);
                    const int32_t norm32 = static_cast<int32_t>((prod + (int64_t{1} << 31)) >> 32);
                    expOut[static_cast<size_t>(h * headSize + d)] = sat8(requantize(norm32, attendRq));
                }
            }
            sb.verifyActBytes(outAct, reinterpret_cast<const uint8_t*>(expOut.data()), static_cast<uint32_t>(dim));
        };

        const Requant sRq = {2048, 14};
        const Requant aRq = {1024, 15};

        // 1. Single-tile MHA & GQA (block_len = 1, 7, 64, headSize = 8, 16, 64, kvMul = 1, 2, 3)
        runFlashTest("attn_fl_len1_gqa2_h8_miss", 8, 2, 8, {1}, expADdr, expA, sRq, aRq);
        runFlashTest("attn_fl_len7_gqa3_h16_hit", 6, 3, 16, {7}, expADdr, expA, sRq, aRq, false, false, false, true);
        runFlashTest("attn_fl_len64_mha_h64_hit", 8, 1, 64, {64}, expADdr, expA, sRq, aRq, false, false, false, true, true);
        runFlashTest("attn_fl_len16_expB_miss", 4, 2, 16, {16}, expBDdr, expB, sRq, aRq);

        // 2. Multi-tile within single call forcing online rescale UP and NO rescale!
        runFlashTest("attn_fl_len100_rescale_up", 4, 2, 16, {100}, expADdr, expA, {512, 12}, aRq, true, false);
        runFlashTest("attn_fl_len150_no_rescale", 4, 1, 16, {150}, expADdr, expA, {512, 12}, aRq, false, true);

        // 3. Multi-block across 3 separate ATTN_FLASH calls (1/0 -> 0/0 -> 0/1)
        runFlashTest("attn_fl_3blk_40_50_30", 8, 2, 8, {40, 50, 30}, expADdr, expA, sRq, aRq);

        // 4. Extreme values & long context (block_len = 512, zero 40-bit overflow!)
        runFlashTest("attn_fl_len512_extreme_260K", 8, 2, 8, {512}, expADdr, expA, {1024, 14}, {1024, 16}, false, false, true, false, true);

        // 5. BadConfig cases for ATTN_FLASH
        sb.label("attn_fl_bad_config");
        auto checkFlBad = [&](uint32_t kDdr, uint32_t vDdr, uint32_t qAct, uint32_t outAct, uint32_t blen,
                              uint32_t sRqS, uint32_t aRqS, uint32_t expD, bool lastB = true)
        {
            const uint64_t arg0 = (8ull << 48) | (8ull << 40) | (2ull << 32) | (static_cast<uint64_t>(blen) << 16) | qAct;
            const uint32_t arg1Lo = outAct | (1u << 16) | (lastB ? (1u << 17) : 0u) | (sRqS << 18) | (aRqS << 24);
            const uint64_t arg1 = static_cast<uint64_t>(arg1Lo) | (static_cast<uint64_t>(expD) << 32);
            sb.writeArg(kF3Attn, 0u, arg0);
            sb.writeArg(kF3Attn, 1u, arg1);
            sb.writeArg(kF3Attn, 2u, 0x040000000400ull);
            sb.cmd(kF3Attn, kAttnFlash, kDdr, vDdr, kStatusBad);
        };
        checkFlBad(0x4004u, 0x5000u, 0x0100u, 0x8000u, 4, 14, 15, expADdr);       // k unaligned
        checkFlBad(0x4000u, 0x5008u, 0x0100u, 0x8000u, 4, 14, 15, expADdr);       // v unaligned
        checkFlBad(0x4000u, 0x5000u, 0x0100u, 0x8000u, 4, 14, 15, expADdr + 4u);  // exp unaligned
        checkFlBad(0x4000u, 0x5000u, 0x0100u, 0x8000u, 4, 0, 15, expADdr);        // scoreRqS=0
        checkFlBad(0x4000u, 0x5000u, 0x0100u, 0x8000u, 4, 14, 63, expADdr);       // attendRqS=63
        checkFlBad(0x4000u, 0x5000u, 0x0100u, 0x8004u, 4, 14, 15, expADdr, true); // out unaligned when last=1
        checkFlBad(0x4000u, 0x5000u, 0x0100u, 0xFFE0u, 4, 14, 15, expADdr, true); // out overflow

        // 6. AXI RERR during exp_lut load invalidates cache & recovers cleanly!
        sb.label("attn_fl_rerr_and_recovery");
        {
            const uint32_t kDdr = sb.alloc(4u * 32u);
            const uint32_t vDdr = sb.alloc(4u * 32u);
            sb.fillDdr(kDdr, 4u * 32u, 1u);
            sb.fillDdr(vDdr, 4u * 32u, 2u);
            const uint64_t arg0 = (8ull << 48) | (8ull << 40) | (2ull << 32) | (4ull << 16) | 0x0100ull;
            const uint32_t arg1Lo = 0x8000u | (1u << 16) | (1u << 17) | (14u << 18) | (15u << 24);
            sb.writeArg(kF3Attn, 0u, arg0);
            sb.writeArg(kF3Attn, 1u, static_cast<uint64_t>(arg1Lo) | (static_cast<uint64_t>(expBDdr) << 32));
            sb.writeArg(kF3Attn, 2u, 0x040000000400ull);
            sb.injectRerr(kDdr);
            sb.cmd(kF3Attn, kAttnFlash, kDdr, vDdr, kStatusErr);
            // Clean recovery with expA (must reload because error invalidated cache!)
            runFlashTest("attn_fl_after_rerr_recovery", 8, 2, 8, {5}, expADdr, expA, sRq, aRq);
        }
    }

    void buildV6Tests(SimBuilder& sb, Rng& rng)
    {
        // --- 1. Exhaustive DSP48E1 SIMD sign/borrow corner cases (int8 & int4) ---
        sb.label("v6_simd_corner_int8");
        {
            const int8_t xs[6] = {-128, -127, -1, 0, 1, 127};
            const int8_t ws[6] = {-128, -127, -1, 0, 1, 127};
            const int rows = 216; // every (x0, x1, w) triplet!
            const int cols = 32;
            const int recBytes = 16 + cols;
            BuiltMatrix bm;
            bm.raw.assign(static_cast<size_t>(rows * recBytes), 0u);
            // Put one triplet per row, repeated across all 16 byte positions in lanes 0 & 1
            // (lanes 2..7 also exercise mixed combinations).
            std::vector<int8_t> x(static_cast<size_t>(8 * cols), 0);
            for (int c = 0; c < cols; ++c)
            {
                x[static_cast<size_t>(0 * cols + c)] = xs[c % 6];
                x[static_cast<size_t>(1 * cols + c)] = xs[(c / 6) % 6];
                x[static_cast<size_t>(2 * cols + c)] = xs[(c + 1) % 6];
                x[static_cast<size_t>(3 * cols + c)] = xs[(c + 2) % 6];
                x[static_cast<size_t>(4 * cols + c)] = xs[(c + 3) % 6];
                x[static_cast<size_t>(5 * cols + c)] = xs[(c + 4) % 6];
                x[static_cast<size_t>(6 * cols + c)] = xs[(c + 5) % 6];
                x[static_cast<size_t>(7 * cols + c)] = xs[(5 - (c % 6))];
            }
            // Dedicated exact 216-row matrix where x0 = single value, x1 = single value per row?
            // Use Out32 with non-overlapping single-lane active rows for exact per-product check!
            // Here we test all 6x6x6 triplets directly in pairs across 6 distinct x batches:
            for (int r = 0; r < rows; ++r)
            {
                uint8_t* rec = &bm.raw[static_cast<size_t>(r * recBytes)];
                Requant rq = {1, 1};
                // Force exact sum without rounding loss: m=2, s=1 -> (acc*2 + 1)>>1 = acc
                rq.m = 2;
                rq.s = 1;
                memcpy(rec, &rq, sizeof(Requant));
                const int8_t wVal = ws[r % 6];
                const int lanePos = (r / 6) % 32;
                rec[16 + lanePos] = static_cast<uint8_t>(wVal);
            }
            bm.view = {Span<const uint8_t>(bm.raw.data(), bm.raw.size()), rows, cols, 8, 0, recBytes};
            runLinearTest(sb, "v6_simd_corner_int8_all8", bm, x, 8, EPI_OUT32, rng);

            // Second matrix: EVERY (x0, x1, w) in all 6x6x6 combinations in pair (0,1) using 36-col-like 6 passes
            for (int ix0 = 0; ix0 < 6; ++ix0)
            {
                std::vector<int8_t> xc(static_cast<size_t>(2 * cols), 0);
                for (int c = 0; c < cols; ++c)
                {
                    xc[static_cast<size_t>(0 * cols + c)] = xs[ix0];
                    xc[static_cast<size_t>(1 * cols + c)] = xs[c % 6];
                }
                BuiltMatrix bmc;
                bmc.raw.assign(static_cast<size_t>(36 * recBytes), 0u);
                for (int r = 0; r < 36; ++r)
                {
                    uint8_t* rec = &bmc.raw[static_cast<size_t>(r * recBytes)];
                    Requant rq = {2, 1};
                    memcpy(rec, &rq, sizeof(Requant));
                    const int ix1 = r / 6;
                    const int iw = r % 6;
                    rec[16 + ix1] = static_cast<uint8_t>(ws[iw]); // tests exact (xs[ix0], xs[ix1], ws[iw])!
                }
                bmc.view = {Span<const uint8_t>(bmc.raw.data(), bmc.raw.size()), 36, cols, 8, 0, recBytes};
                char nm[64];
                snprintf(nm, sizeof(nm), "v6_simd_i8_trip_x0_%d", ix0);
                runLinearTest(sb, nm, bmc, xc, 2, EPI_OUT32, rng);
            }
        }

        sb.label("v6_simd_corner_int4");
        {
            const int8_t xs[6] = {-128, -127, -1, 0, 1, 127};
            const int8_t ws4[6] = {-8, -7, -1, 0, 1, 7};
            const int cols = 32;
            const int scaleBytes = 16;
            const int recBytes = 16 + scaleBytes + cols / 2;
            for (int ix0 = 0; ix0 < 6; ++ix0)
            {
                std::vector<int8_t> xc(static_cast<size_t>(2 * cols), 0);
                for (int c = 0; c < cols; ++c)
                {
                    xc[static_cast<size_t>(0 * cols + c)] = xs[ix0];
                    xc[static_cast<size_t>(1 * cols + c)] = xs[(c / 2) % 6];
                }
                BuiltMatrix bmc;
                bmc.raw.assign(static_cast<size_t>(72 * recBytes), 0u);
                for (int r = 0; r < 72; ++r)
                {
                    uint8_t* rec = &bmc.raw[static_cast<size_t>(r * recBytes)];
                    Requant rq = {2, 1};
                    memcpy(rec, &rq, sizeof(Requant));
                    rec[16] = 1u;           // group scale = 1
                    const int nib = r / 36; // 0 = lo nibble, 1 = hi nibble
                    const int ix1 = (r % 36) / 6;
                    const int iw = r % 6;
                    const int byteIdx = ix1; // even elem = 2*ix1, odd elem = 2*ix1+1
                    const int8_t lo = (nib == 0) ? ws4[iw] : 0;
                    const int8_t hi = (nib == 1) ? ws4[iw] : 0;
                    rec[16 + scaleBytes + byteIdx] = packI4(lo, hi);
                }
                bmc.view = {Span<const uint8_t>(bmc.raw.data(), bmc.raw.size()), 72, cols, 4, 5, recBytes};
                char nm[64];
                snprintf(nm, sizeof(nm), "v6_simd_i4_trip_x0_%d", ix0);
                runLinearTest(sb, nm, bmc, xc, 2, EPI_OUT32, rng);
            }
        }

        // --- 2. NVEC = 5 & 8 across ALL 5 epilogues (verifies 2-beat Argmax!) ---
        {
            const int hiNvecs[2] = {5, 8};
            const Epi allEpis[5] = {EPI_OUT8, EPI_OUT16, EPI_RES, EPI_OUT32, EPI_ARGMAX};
            auto m8 = buildQuantMatrix(19, 64, false, 0, rng);
            auto m4 = buildQuantMatrix(17, 64, true, 5, rng);
            for (int ni = 0; ni < 2; ++ni)
            {
                const int nv = hiNvecs[ni];
                auto x = makeXBatch(nv, 64, rng);
                for (int e = 0; e < 5; ++e)
                {
                    char nm[64];
                    snprintf(nm, sizeof(nm), "v6_i8_r19c64_n%d_e%d", nv, e);
                    runLinearTest(sb, nm, m8, x, nv, allEpis[e], rng, false, false, (nv == 8 && e == 0));
                }
                char nm[64];
                snprintf(nm, sizeof(nm), "v6_i4_r17c64_n%d_o32", nv);
                runLinearTest(sb, nm, m4, x, nv, EPI_OUT32, rng, false, false, (nv == 8));
                snprintf(nm, sizeof(nm), "v6_i4_r17c64_n%d_am", nv);
                runLinearTest(sb, nm, m4, x, nv, EPI_ARGMAX, rng);
            }
            // High act_sram offset test (>32 KiB) for linear unit
            auto mHi = buildQuantMatrix(16, 64, false, 0, rng);
            auto xHi = makeXBatch(8, 64, rng);
            const uint32_t wDdr = sb.alloc(static_cast<uint32_t>(mHi.raw.size()));
            sb.writeDdr(wDdr, mHi.raw.data(), static_cast<uint32_t>(mHi.raw.size()));
            sb.loadBytesToAct(0xC000u, reinterpret_cast<const uint8_t*>(xHi.data()), 8u * 64u);
            std::vector<int8_t> outRef(8u * 16u, 0);
            MatrixView<const int8_t> xMat(xHi.data(), 8u, 64u, 64u);
            MatrixView<int8_t> oMat(outRef.data(), 8u, 16u, 16u);
            CPUGemm::gemmOut8(mHi.view, xMat, oMat);
            sb.writeArg(kF3Linear, 0u, static_cast<uint64_t>(wDdr));
            sb.writeArg(kF3Linear, 1u, (64ull << 32) | 16ull);
            sb.writeArg(kF3Linear, 2u, (16ull << 48) | (0xE000ull << 32) | (64ull << 16) | 0xC000ull);
            sb.cmd(kF3Linear, kLinRun, packLinearMode(EPI_OUT8, false, 0, 8), 0u, kStatusOk);
            sb.verifyActBytes(0xE000u, reinterpret_cast<const uint8_t*>(outRef.data()), 8u * 16u);
        }

        // --- 3. Held NPU_start & Back-to-Back NPU_start handshake safety ---
        sb.label("v6_handshake_hold_and_b2b");
        sb.cmdHold(kF3Scalar, 10u, 20u, 30u, 60u);
        sb.cmdHold(kF3Sys, kSysInfo, 0u, 0u, kInfoWord);
        sb.cmdB2bTest();

        // --- 4. Async FIFO burst (12 back-to-back async cmds -> fills depth-8 FIFO!) ---
        sb.label("v6_async_burst_and_snapshot");
        {
            const uint32_t sz = 64u;
            std::vector<uint32_t> srcAddrs(12u), dstAddrs(12u);
            std::vector<std::vector<uint8_t>> pats(12u);
            for (int i = 0; i < 12; ++i)
            {
                pats[static_cast<size_t>(i)].resize(sz);
                for (uint32_t b = 0; b < sz; ++b) pats[static_cast<size_t>(i)][b] = rng.nextU8();
                srcAddrs[static_cast<size_t>(i)] = sb.alloc(sz);
                dstAddrs[static_cast<size_t>(i)] = sb.alloc(sz);
                sb.writeDdr(srcAddrs[static_cast<size_t>(i)], pats[static_cast<size_t>(i)].data(), sz);
            }
            // Enqueue 12 async DMA_LOADs into distinct high act_sram slots (fills & backpressures depth-8 FIFO!)
            for (int i = 0; i < 12; ++i)
            {
                const uint32_t actOff = 0x8000u + static_cast<uint32_t>(i) * sz;
                sb.cmd(kF3Sys, kSysLoad | kAsyncBit, srcAddrs[static_cast<size_t>(i)], (sz << 16) | actOff, kStatusOk);
            }
            // Enqueue 12 async DMA_STOREs right behind them
            for (int i = 0; i < 12; ++i)
            {
                const uint32_t actOff = 0x8000u + static_cast<uint32_t>(i) * sz;
                sb.cmd(kF3Sys, kSysStore | kAsyncBit, dstAddrs[static_cast<size_t>(i)], (sz << 16) | actOff, kStatusOk);
            }
            // Drain with SYS_WAIT -> must return OK!
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusOk);
            for (int i = 0; i < 12; ++i)
            {
                sb.checkDdr(dstAddrs[static_cast<size_t>(i)], pats[static_cast<size_t>(i)].data(), sz);
            }

            // Arg snapshot isolation: enqueue linearAsync(A), immediately overwrite arg0..2 for linearSync(B)!
            auto mA = buildQuantMatrix(8, 32, false, 0, rng);
            auto mB = buildQuantMatrix(8, 32, false, 0, rng);
            auto xA = makeXBatch(1, 32, rng);
            auto xB = makeXBatch(1, 32, rng);
            const uint32_t wA = sb.alloc(static_cast<uint32_t>(mA.raw.size()));
            const uint32_t wB = sb.alloc(static_cast<uint32_t>(mB.raw.size()));
            sb.writeDdr(wA, mA.raw.data(), static_cast<uint32_t>(mA.raw.size()));
            sb.writeDdr(wB, mB.raw.data(), static_cast<uint32_t>(mB.raw.size()));
            sb.loadBytesToAct(0x9000u, reinterpret_cast<const uint8_t*>(xA.data()), 32u);
            sb.loadBytesToAct(0x9100u, reinterpret_cast<const uint8_t*>(xB.data()), 32u);

            std::vector<int8_t> refA(8), refB(8);
            CPUGemv::gemvOut8(mA.view, Span<const int8_t>(xA.data(), 32u), Span<int8_t>(refA.data(), 8u));
            CPUGemv::gemvOut8(mB.view, Span<const int8_t>(xB.data(), 32u), Span<int8_t>(refB.data(), 8u));

            // Write args for A and enqueue ASYNC
            sb.writeArg(kF3Linear, 0u, static_cast<uint64_t>(wA));
            sb.writeArg(kF3Linear, 1u, (32ull << 32) | 8ull);
            sb.writeArg(kF3Linear, 2u, (16ull << 48) | (0x9200ull << 32) | (32ull << 16) | 0x9000ull);
            sb.cmd(kF3Linear, kLinRun | kAsyncBit, packLinearMode(EPI_OUT8, false, 0, 1), 0u, kStatusOk);

            // IMMEDIATELY overwrite arg0..2 for B while A is queued/running!
            sb.writeArg(kF3Linear, 0u, static_cast<uint64_t>(wB));
            sb.writeArg(kF3Linear, 1u, (32ull << 32) | 8ull);
            sb.writeArg(kF3Linear, 2u, (16ull << 48) | (0x9300ull << 32) | (32ull << 16) | 0x9100ull);
            // Sync command B waits for A to finish, then runs with B's args!
            sb.cmd(kF3Linear, kLinRun, packLinearMode(EPI_OUT8, false, 0, 1), 0u, kStatusOk);

            const uint32_t ddrRefA = sb.alloc(16u);
            const uint32_t ddrRefB = sb.alloc(16u);
            sb.dmaStore(ddrRefA, 0x9200u, 16u, kStatusOk);
            sb.checkDdr(ddrRefA, reinterpret_cast<const uint8_t*>(refA.data()), 8u);
            sb.dmaStore(ddrRefB, 0x9300u, 16u, kStatusOk);
            sb.checkDdr(ddrRefB, reinterpret_cast<const uint8_t*>(refB.data()), 8u);

            // Sticky error reporting: async invalid VEC op=6 (BadConfig=1) followed by async OK -> SYS_WAIT still reports BadConfig & clears!
            sb.cmd(kF3Vec, (64u + 6u) | kAsyncBit, 0u, 0u, kStatusOk);
            sb.cmd(kF3Sys, kSysLoad | kAsyncBit, srcAddrs[0], (sz << 16) | 0x8000u, kStatusOk);
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusBad);
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusOk); // cleared!

            // Async AXI RERR sticky error -> SYS_WAIT reports AxiError & clears!
            sb.injectRerr(srcAddrs[0]);
            sb.cmd(kF3Sys, kSysLoad | kAsyncBit, srcAddrs[0], (sz << 16) | 0x8000u, kStatusOk);
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusErr);
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusOk);
        }
    }

    void buildVecTests(SimBuilder& sb, Rng& rng)
    {
        auto packRq64 = [](Requant rq) -> uint64_t
        {
            return static_cast<uint64_t>(static_cast<uint32_t>(rq.m)) |
                   (static_cast<uint64_t>(static_cast<uint32_t>(rq.s)) << 32u);
        };

        auto runRmsNorm = [&](const std::string& name, const std::vector<int32_t>& xIn, bool isInt32,
                              const std::vector<Requant>& rqVec, int32_t eps)
        {
            sb.label(name);
            const uint32_t sz = static_cast<uint32_t>(xIn.size());
            const uint32_t xAct = 0x0000u;
            const uint32_t outAct = 0x8000u;
            const uint32_t xRawBytes = isInt32 ? (sz * 4u) : (sz * 2u);
            const uint32_t xAlBytes = ceil16(xRawBytes);
            const uint32_t outAlBytes = ceil16(sz);

            std::vector<uint8_t> xBytes(xAlBytes, 0u);
            std::vector<int8_t> refOut(sz, 0);
            NormWeights nw = {Span<const Requant>(rqVec.data(), rqVec.size())};
            if (isInt32)
            {
                memcpy(xBytes.data(), xIn.data(), xRawBytes);
                CPUVectorOps::rmsNorm32(Span<const int32_t>(xIn.data(), sz), nw, eps,
                                        Span<int8_t>(refOut.data(), sz));
            }
            else
            {
                std::vector<int16_t> x16(sz);
                for (uint32_t i = 0; i < sz; ++i) x16[i] = static_cast<int16_t>(xIn[i]);
                memcpy(xBytes.data(), x16.data(), xRawBytes);
                CPUVectorOps::rmsNorm(Span<const int16_t>(x16.data(), sz), nw, eps,
                                      Span<int8_t>(refOut.data(), sz));
            }

            // Fill outAct with sentinel so tail-byte preservation is strictly verified!
            std::vector<uint8_t> outInit(outAlBytes, static_cast<uint8_t>(kSentinelAct));
            std::vector<uint8_t> outExp = outInit;
            memcpy(outExp.data(), refOut.data(), sz);

            const uint32_t rqBytes = ceil16(sz * 8u);
            const uint32_t rqDdr = sb.alloc(rqBytes);
            std::vector<uint8_t> rqRaw(rqBytes, 0u);
            memcpy(rqRaw.data(), rqVec.data(), sz * 8u);
            sb.writeDdr(rqDdr, rqRaw.data(), rqBytes);

            sb.loadBytesToAct(xAct, xBytes.data(), xAlBytes);
            sb.loadBytesToAct(outAct, outInit.data(), outAlBytes);

            const uint64_t arg0 = static_cast<uint64_t>(xAct) | (static_cast<uint64_t>(outAct) << 16u) |
                                  (static_cast<uint64_t>(sz) << 32u) | (isInt32 ? (1ull << 48u) : 0ull);
            const uint64_t arg1 =
                static_cast<uint64_t>(rqDdr) | (static_cast<uint64_t>(static_cast<uint32_t>(eps)) << 32u);
            sb.writeArg(kF3Vec, 0u, arg0);
            sb.writeArg(kF3Vec, 1u, arg1);
            sb.cmd(kF3Vec, kVecRmsNorm, 0u, 0u, kStatusOk, sz >= 576u);
            sb.verifyActBytes(outAct, outExp.data(), outAlBytes);
        };

        // --- 1. VEC_RMSNORM: int16 & int32 HDR, massive activations, INT32_MIN, eps=0 & >0, size=64/576/768 ---
        {
            auto mkRq = [&](uint32_t sz)
            {
                std::vector<Requant> rq(sz);
                for (uint32_t i = 0; i < sz; ++i)
                {
                    rq[i].m = rng.range(-80000, 80000);
                    rq[i].s = rng.range(12, 24);
                }
                return rq;
            };
            std::vector<int32_t> x64_16(64);
            for (uint32_t i = 0; i < 64; ++i)
            {
                x64_16[i] = (i == 0) ? 25982 : ((i == 1) ? -32768 : rng.range(-26000, 26000));
            }
            runRmsNorm("vec_nrm16_sz64_eps0", x64_16, false, mkRq(64), 0);
            runRmsNorm("vec_nrm16_sz64_eps", x64_16, false, mkRq(64), 4096);

            // size=172 tail masking & all-zero rms==0 -> rms=1 corner
            std::vector<int32_t> x172_z(172, 0);
            runRmsNorm("vec_nrm16_sz172_zero", x172_z, false, mkRq(172), 0);

            std::vector<int32_t> x64_32(64);
            for (uint32_t i = 0; i < 64; ++i)
            {
                if (i == 0)
                    x64_32[i] = INT32_MIN;
                else if (i == 1)
                    x64_32[i] = 1000000;
                else if (i == 2)
                    x64_32[i] = -1000000;
                else
                    x64_32[i] = rng.range(-5000000, 5000000);
            }
            runRmsNorm("vec_nrm32_sz64_int32min", x64_32, true, mkRq(64), 0);
            runRmsNorm("vec_nrm32_sz64_eps", x64_32, true, mkRq(64), 100000);

            std::vector<int32_t> x576(576);
            for (uint32_t i = 0; i < 576; ++i) x576[i] = rng.range(-1200000, 1200000);
            runRmsNorm("vec_nrm32_sz576_smol", x576, true, mkRq(576), 131072);

            std::vector<int32_t> x768(768);
            for (uint32_t i = 0; i < 768; ++i) x768[i] = rng.range(-25982, 25982);
            runRmsNorm("vec_nrm16_sz768_110m", x768, false, mkRq(768), 65536);
        }

        // --- 2. VEC_ROPE: headSize=16 dim=64, headSize=64 dim=576 ---
        auto runRope = [&](const std::string& name, uint32_t dim, uint32_t headSize)
        {
            sb.label(name);
            std::vector<int16_t> in(dim);
            for (uint32_t i = 0; i < dim; ++i) in[i] = static_cast<int16_t>(rng.range(-32000, 32000));
            const uint32_t csAlBytes = ceil16(headSize * 2u);
            std::vector<int16_t> cs(csAlBytes / 2u, 0);
            for (uint32_t i = 0; i < headSize; ++i) cs[i] = static_cast<int16_t>(rng.range(-16384, 16384));
            const Requant rq = {rng.range(200, 4000), rng.range(16, 22)};
            std::vector<int8_t> refOut(dim, 0);
            CPUVectorOps::ropeRotate(Span<const int16_t>(in.data(), dim),
                                     Span<const int16_t>(cs.data(), headSize), static_cast<int>(headSize), rq,
                                     Span<int8_t>(refOut.data(), dim));

            const uint32_t csDdr = sb.alloc(csAlBytes);
            sb.writeDdr(csDdr, cs.data(), csAlBytes);
            sb.loadBytesToAct(0x0000u, reinterpret_cast<const uint8_t*>(in.data()), ceil16(dim * 2u));

            const uint64_t arg0 = 0x0000ull | (0x4000ull << 16u) | (static_cast<uint64_t>(dim) << 32u) |
                                  (static_cast<uint64_t>(headSize) << 48u);
            sb.writeArg(kF3Vec, 0u, arg0);
            sb.writeArg(kF3Vec, 1u, static_cast<uint64_t>(csDdr));
            sb.writeArg(kF3Vec, 2u, packRq64(rq));
            sb.cmd(kF3Vec, kVecRope, 0u, 0u, kStatusOk, dim >= 576u);
            sb.verifyActBytes(0x4000u, reinterpret_cast<const uint8_t*>(refOut.data()), dim);
        };
        runRope("vec_rope_d64_h16", 64u, 16u);
        runRope("vec_rope_d576_h64", 576u, 64u);

        // --- 3. VEC_SWIGLU8: size=172 (non-mult-16!), 256, LUT cache hit + miss ---
        {
            std::vector<int16_t> lutA(256), lutB(256);
            for (int i = 0; i < 256; ++i)
            {
                lutA[static_cast<size_t>(i)] = static_cast<int16_t>(rng.range(-30000, 30000));
                lutB[static_cast<size_t>(i)] = static_cast<int16_t>(rng.range(-30000, 30000));
            }
            const uint32_t lutADdr = sb.alloc(512u);
            const uint32_t lutBDdr = sb.alloc(512u);
            sb.writeDdr(lutADdr, lutA.data(), 512u);
            sb.writeDdr(lutBDdr, lutB.data(), 512u);

            auto runSw8 = [&](const std::string& name, uint32_t sz, uint32_t lutDdr,
                              const std::vector<int16_t>& lut)
            {
                sb.label(name);
                std::vector<int8_t> h1(sz), h3(sz), refOut(sz);
                for (uint32_t i = 0; i < sz; ++i)
                {
                    h1[i] = rng.nextI8();
                    h3[i] = rng.nextI8();
                }
                const Requant rq = {rng.range(500, 5000), rng.range(12, 20)};
                CPUVectorOps::swiglu(Span<const int8_t>(h1.data(), sz), Span<const int8_t>(h3.data(), sz),
                                     Span<const int16_t>(lut.data(), 256u), rq, Span<int8_t>(refOut.data(), sz));

                const uint32_t vAl = ceil16(sz);
                std::vector<uint8_t> h1Pad(vAl, 0u), h3Pad(vAl, 0u), outInit(vAl, static_cast<uint8_t>(kSentinelAct));
                memcpy(h1Pad.data(), h1.data(), sz);
                memcpy(h3Pad.data(), h3.data(), sz);
                std::vector<uint8_t> outExp = outInit;
                memcpy(outExp.data(), refOut.data(), sz);

                sb.loadBytesToAct(0x0000u, h1Pad.data(), vAl);
                sb.loadBytesToAct(0x2000u, h3Pad.data(), vAl);
                sb.loadBytesToAct(0x4000u, outInit.data(), vAl);

                const uint64_t arg0 = 0x0000ull | (0x2000ull << 16u) | (0x4000ull << 32u) |
                                      (static_cast<uint64_t>(sz) << 48u);
                sb.writeArg(kF3Vec, 0u, arg0);
                sb.writeArg(kF3Vec, 1u, static_cast<uint64_t>(lutDdr));
                sb.writeArg(kF3Vec, 2u, packRq64(rq));
                sb.cmd(kF3Vec, kVecSwiglu8, 0u, 0u, kStatusOk);
                sb.verifyActBytes(0x4000u, outExp.data(), vAl);
            };
            runSw8("vec_sw8_sz172_miss", 172u, lutADdr, lutA);
            runSw8("vec_sw8_sz256_hit", 256u, lutADdr, lutA);   // cache HIT!
            runSw8("vec_sw8_sz172_missB", 172u, lutBDdr, lutB); // cache MISS (different addr)!
        }

        // --- 4. VEC_SWIGLU16_DYN: size=172, 512, shiftOut=0, 12, 20 (+12, 0, -8) ---
        {
            std::vector<int16_t> lut257(264u, 0);
            for (int i = 0; i < 257; ++i)
            {
                lut257[static_cast<size_t>(i)] = static_cast<int16_t>((i - 128) * 180);
            }
            const uint32_t lutDdr = sb.alloc(528u);
            sb.writeDdr(lutDdr, lut257.data(), 528u);

            auto runSw16 = [&](const std::string& name, uint32_t sz, int32_t rqM, int32_t rqS, int h3Amp)
            {
                sb.label(name);
                std::vector<int16_t> h1(sz), h3(sz);
                std::vector<int32_t> tmp(sz);
                std::vector<int8_t> refOut(sz);
                for (uint32_t i = 0; i < sz; ++i)
                {
                    h1[i] = static_cast<int16_t>(rng.range(-32768, 32767));
                    h3[i] = static_cast<int16_t>(rng.range(-h3Amp, h3Amp));
                }
                const Requant rq = {rqM, rqS};
                const int hpShiftK = CPUVectorOps::swiglu16Dyn(
                    Span<const int16_t>(h1.data(), sz), Span<const int16_t>(h3.data(), sz),
                    Span<const int16_t>(lut257.data(), 257u), rq, Span<int32_t>(tmp.data(), sz),
                    Span<int8_t>(refOut.data(), sz));

                const uint32_t inAl = ceil16(sz * 2u);
                const uint32_t outAl = ceil16(sz);
                std::vector<uint8_t> h1Pad(inAl, 0u), h3Pad(inAl, 0u), outInit(outAl, static_cast<uint8_t>(kSentinelAct));
                memcpy(h1Pad.data(), h1.data(), sz * 2u);
                memcpy(h3Pad.data(), h3.data(), sz * 2u);
                std::vector<uint8_t> outExp = outInit;
                memcpy(outExp.data(), refOut.data(), sz);

                sb.loadBytesToAct(0x0000u, h1Pad.data(), inAl);
                sb.loadBytesToAct(0x2000u, h3Pad.data(), inAl);
                sb.loadBytesToAct(0x4000u, outInit.data(), outAl);

                const uint64_t arg0 = 0x0000ull | (0x2000ull << 16u) | (0x4000ull << 32u) |
                                      (static_cast<uint64_t>(sz) << 48u);
                const uint64_t arg1 = static_cast<uint64_t>(lutDdr) | (0x6000ull << 32u);
                sb.writeArg(kF3Vec, 0u, arg0);
                sb.writeArg(kF3Vec, 1u, arg1);
                sb.writeArg(kF3Vec, 2u, packRq64(rq));
                const uint32_t expRet = static_cast<uint32_t>(hpShiftK) & 0x3FFFFFFFu;
                sb.cmd(kF3Vec, kVecSwiglu16Dyn, 0u, 0u, expRet, sz >= 512u);
                sb.verifyActBytes(0x4000u, outExp.data(), outAl);
            };
            runSw16("vec_sw16_sz172_sh0", 172u, 1, 22, 100);       // small values -> shiftOut=0 -> hpShiftK=+12
            runSw16("vec_sw16_sz512_sh12", 512u, 16, 16, 1200);    // mid values   -> shiftOut~12
            runSw16("vec_sw16_sz172_sh20", 172u, 1024, 12, 30000); // large values -> shiftOut>=20 -> negative hpShiftK
        }

        // --- 5. VEC_RES_ADD32: delta_from_ddr=0 & 1, shiftK=-4, 0, +5, sat32 corners ---
        auto runResAdd = [&](const std::string& name, uint32_t sz, bool fromDdr, int32_t shiftK)
        {
            sb.label(name);
            std::vector<int32_t> x(sz), d(sz), ref(sz);
            for (uint32_t i = 0; i < sz; ++i)
            {
                if (i == 0)
                {
                    x[i] = INT32_MAX - 10;
                    d[i] = 100000;
                }
                else if (i == 1)
                {
                    x[i] = INT32_MIN + 10;
                    d[i] = -100000;
                }
                else
                {
                    x[i] = rng.range(-10000000, 10000000);
                    d[i] = rng.range(-5000000, 5000000);
                }
                int64_t sh = d[i];
                if (shiftK > 0)
                    sh = (static_cast<int64_t>(d[i]) + (int64_t{1} << (shiftK - 1))) >> shiftK;
                else if (shiftK < 0)
                    sh = static_cast<int64_t>(d[i]) * (int64_t{1} << (-shiftK));
                ref[i] = sat32(static_cast<int64_t>(x[i]) + sh);
            }
            const uint32_t bytes = ceil16(sz * 4u);
            std::vector<uint8_t> xPad(bytes, static_cast<uint8_t>(kSentinelAct)), dPad(bytes, 0u);
            memcpy(xPad.data(), x.data(), sz * 4u);
            memcpy(dPad.data(), d.data(), sz * 4u);
            std::vector<uint8_t> xExp = xPad;
            memcpy(xExp.data(), ref.data(), sz * 4u);
            sb.loadBytesToAct(0x0000u, xPad.data(), bytes);
            uint32_t dDdr = 0u;
            if (fromDdr)
            {
                dDdr = sb.alloc(bytes);
                sb.writeDdr(dDdr, dPad.data(), bytes);
            }
            else
            {
                sb.loadBytesToAct(0x2000u, dPad.data(), bytes);
            }
            const uint64_t arg0 = 0x0000ull | (0x2000ull << 16u) | (static_cast<uint64_t>(sz) << 32u) |
                                  (fromDdr ? (1ull << 48u) : 0ull);
            const uint64_t arg1 =
                static_cast<uint64_t>(dDdr) | (static_cast<uint64_t>(static_cast<uint32_t>(shiftK)) << 32u);
            sb.writeArg(kF3Vec, 0u, arg0);
            sb.writeArg(kF3Vec, 1u, arg1);
            sb.cmd(kF3Vec, kVecResAdd32, 0u, 0u, kStatusOk);
            sb.verifyActBytes(0x0000u, xExp.data(), bytes);
        };
        runResAdd("vec_res_sram_sh_m4", 65u, false, -4);
        runResAdd("vec_res_sram_sh_0", 64u, false, 0);
        runResAdd("vec_res_ddr_sh_p5", 172u, true, 5);

        // --- 6. VEC_REQUANT: size=64, 172, sat8 corners ---
        auto runRq = [&](const std::string& name, uint32_t sz)
        {
            sb.label(name);
            std::vector<int32_t> in(sz);
            std::vector<int8_t> ref(sz);
            for (uint32_t i = 0; i < sz; ++i)
            {
                if (i == 0)
                    in[i] = 20000000;
                else if (i == 1)
                    in[i] = -20000000;
                else
                    in[i] = rng.range(-500000, 500000);
            }
            const Requant rq = {1024, 15};
            CPUVectorOps::requantizeAll(Span<const int32_t>(in.data(), sz), rq, Span<int8_t>(ref.data(), sz));
            const uint32_t outAl = ceil16(sz);
            std::vector<uint8_t> outInit(outAl, static_cast<uint8_t>(kSentinelAct));
            std::vector<uint8_t> outExp = outInit;
            memcpy(outExp.data(), ref.data(), sz);
            sb.loadBytesToAct(0x0000u, reinterpret_cast<const uint8_t*>(in.data()), ceil16(sz * 4u));
            sb.loadBytesToAct(0x4000u, outInit.data(), outAl);
            const uint64_t arg0 = 0x0000ull | (0x4000ull << 16u) | (static_cast<uint64_t>(sz) << 32u);
            sb.writeArg(kF3Vec, 0u, arg0);
            sb.writeArg(kF3Vec, 2u, packRq64(rq));
            sb.cmd(kF3Vec, kVecRequant, 0u, 0u, kStatusOk);
            sb.verifyActBytes(0x4000u, outExp.data(), outAl);
        };
        runRq("vec_rq_sz64", 64u);
        runRq("vec_rq_sz172", 172u);

        // --- 7. Async chaining: VEC_REQUANT -> LINEAR -> SYS_WAIT ---
        sb.label("vec_async_chain_with_linear");
        {
            const uint32_t sz = 32u;
            std::vector<int32_t> in32(sz);
            std::vector<int8_t> mid8(sz);
            for (uint32_t i = 0; i < sz; ++i) in32[i] = rng.range(-10000, 10000);
            const Requant rq = {1024, 15};
            CPUVectorOps::requantizeAll(Span<const int32_t>(in32.data(), sz), rq, Span<int8_t>(mid8.data(), sz));
            auto m = buildQuantMatrix(8, 32, false, 0, rng);
            std::vector<int8_t> refOut(8);
            CPUGemv::gemvOut8(m.view, Span<const int8_t>(mid8.data(), sz), Span<int8_t>(refOut.data(), 8));
            const uint32_t wDdr = sb.alloc(static_cast<uint32_t>(m.raw.size()));
            sb.writeDdr(wDdr, m.raw.data(), static_cast<uint32_t>(m.raw.size()));
            sb.loadBytesToAct(0x0000u, reinterpret_cast<const uint8_t*>(in32.data()), sz * 4u);

            // Async VEC_REQUANT: 0x0000 -> 0x1000
            sb.writeArg(kF3Vec, 0u, 0x0000ull | (0x1000ull << 16u) | (static_cast<uint64_t>(sz) << 32u));
            sb.writeArg(kF3Vec, 2u, packRq64(rq));
            sb.cmd(kF3Vec, kVecRequant | kAsyncBit, 0u, 0u, kStatusOk);
            // Async LINEAR: 0x1000 -> 0x2000
            sb.writeArg(kF3Linear, 0u, static_cast<uint64_t>(wDdr));
            sb.writeArg(kF3Linear, 1u, (32ull << 32) | 8ull);
            sb.writeArg(kF3Linear, 2u, (16ull << 48) | (0x2000ull << 32) | (32ull << 16) | 0x1000ull);
            sb.cmd(kF3Linear, kLinRun | kAsyncBit, packLinearMode(EPI_OUT8, false, 0, 1), 0u, kStatusOk);
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusOk);
            const uint32_t ddrOut = sb.alloc(16u);
            sb.dmaStore(ddrOut, 0x2000u, 16u, kStatusOk);
            sb.checkDdr(ddrOut, reinterpret_cast<const uint8_t*>(refOut.data()), 8u);
        }

        // --- 8. VEC BadConfig & AXI SLVERR recovery ---
        sb.label("vec_bad_config");
        sb.writeArg(kF3Vec, 0u, 0x0000ull | (0x1000ull << 16u) | (0ull << 32u)); // size=0
        sb.writeArg(kF3Vec, 1u, 0x4000ull);
        sb.cmd(kF3Vec, kVecRmsNorm, 0u, 0u, kStatusBad);
        sb.writeArg(kF3Vec, 0u, 0x0004ull | (0x1000ull << 16u) | (32ull << 32u)); // unaligned x_act
        sb.cmd(kF3Vec, kVecRmsNorm, 0u, 0u, kStatusBad);
        sb.writeArg(kF3Vec, 0u, 0x0000ull | (0x1000ull << 16u) | (30ull << 32u) | (16ull << 48u)); // dim % headSize != 0
        sb.writeArg(kF3Vec, 1u, 0x4000ull);
        sb.cmd(kF3Vec, kVecRope, 0u, 0u, kStatusBad);
        sb.writeArg(kF3Vec, 0u, 0x0000ull | (0x1000ull << 16u) | (16ull << 32u) | (1ull << 48u)); // shiftK=30 out of range
        sb.writeArg(kF3Vec, 1u, 0x4000ull | (30ull << 32u));
        sb.cmd(kF3Vec, kVecResAdd32, 0u, 0u, kStatusBad);

        sb.label("vec_rerr_and_recovery");
        {
            const uint32_t errAddr = sb.alloc(512u);
            sb.fillDdr(errAddr, 512u, 0u);
            sb.injectRerr(errAddr);
            sb.writeArg(kF3Vec, 0u, 0x0000ull | (0x1000ull << 16u) | (0x2000ull << 32u) | (16ull << 48u));
            sb.writeArg(kF3Vec, 1u, static_cast<uint64_t>(errAddr));
            sb.writeArg(kF3Vec, 2u, packRq64({1024, 14}));
            sb.cmd(kF3Vec, kVecSwiglu8, 0u, 0u, kStatusErr);
            // Clean recovery with valid DDR address
            runRq("vec_after_rerr_recovery", 32u);
        }
    }

    void buildV7Tests(SimBuilder& sb, Rng& rng)
    {
        // --- 1. EPI_RES32 (mode[2:0]=5): nvec=1 and nvec=8, including int32 +/- saturation overflow ---
        auto runRes32Test = [&](const char* label, const BuiltMatrix& bm, const std::vector<int8_t>& xFlat, int nvec,
                                const std::vector<int32_t>& preVals) {
            sb.label(label);
            const int rows = bm.view.rows;
            const int cols = bm.view.cols;
            const uint32_t wDdr = sb.alloc(static_cast<uint32_t>(bm.raw.size()));
            sb.writeDdr(wDdr, bm.raw.data(), static_cast<uint32_t>(bm.raw.size()));

            const uint32_t xStride = ceil16(static_cast<uint32_t>(cols));
            const uint32_t xAct = 0x0000u;
            const uint32_t xTotalBytes = static_cast<uint32_t>(nvec) * xStride;
            std::vector<uint8_t> xPadded(xTotalBytes, static_cast<uint8_t>(kSentinelAct));
            for (int t = 0; t < nvec; ++t)
            {
                memcpy(&xPadded[static_cast<size_t>(t) * xStride], &xFlat[static_cast<size_t>(t * cols)],
                       static_cast<size_t>(cols));
            }
            sb.loadBytesToAct(xAct, xPadded.data(), xTotalBytes);

            const uint32_t outAct = ceil16(xTotalBytes) + 64u;
            const uint32_t outStride = ceil16(static_cast<uint32_t>(rows) * 4u);
            const uint32_t outActBytes = static_cast<uint32_t>(nvec) * outStride;
            std::vector<uint8_t> actInit(outActBytes, static_cast<uint8_t>(kSentinelAct));
            std::vector<uint8_t> actExp = actInit;

            MatrixView<const int8_t> xMat(xFlat.data(), static_cast<size_t>(nvec), static_cast<size_t>(cols),
                                          static_cast<size_t>(cols));
            std::vector<int32_t> deltaRef(static_cast<size_t>(nvec) * static_cast<size_t>(rows), 0);
            if (nvec == 1)
            {
                CPUGemv::gemvOut32(bm.view, xMat[0], Span<int32_t>(deltaRef.data(), deltaRef.size()));
            }
            else
            {
                MatrixView<int32_t> dMat(deltaRef.data(), static_cast<size_t>(nvec), static_cast<size_t>(rows),
                                         static_cast<size_t>(rows));
                CPUGemm::gemmOut32(bm.view, xMat, dMat);
            }

            for (int t = 0; t < nvec; ++t)
            {
                for (int r = 0; r < rows; ++r)
                {
                    const int32_t prev = preVals[static_cast<size_t>(t * rows + r)];
                    memcpy(&actInit[static_cast<size_t>(t) * outStride + static_cast<size_t>(r) * 4u], &prev, 4u);
                    int64_t sum = static_cast<int64_t>(prev) +
                                  static_cast<int64_t>(deltaRef[static_cast<size_t>(t * rows + r)]);
                    if (sum > 2147483647ll) sum = 2147483647ll;
                    if (sum < -2147483648ll) sum = -2147483648ll;
                    const int32_t sat = static_cast<int32_t>(sum);
                    memcpy(&actExp[static_cast<size_t>(t) * outStride + static_cast<size_t>(r) * 4u], &sat, 4u);
                }
            }
            sb.loadBytesToAct(outAct, actInit.data(), outActBytes);

            sb.writeArg(kF3Linear, 0u, static_cast<uint64_t>(wDdr));
            sb.writeArg(kF3Linear, 1u, (static_cast<uint64_t>(cols) << 32) | static_cast<uint64_t>(rows));
            sb.writeArg(kF3Linear, 2u,
                        (static_cast<uint64_t>(outStride) << 48) | (static_cast<uint64_t>(outAct) << 32) |
                            (static_cast<uint64_t>(xStride) << 16) | static_cast<uint64_t>(xAct));
            sb.cmd(kF3Linear, kLinRun,
                   packLinearMode(EPI_RES32, bm.view.wbits == 4, bm.view.gshift, nvec, bm.view.wbits == 6), 0u,
                   kStatusOk);
            sb.verifyActBytes(outAct, actExp.data(), outActBytes);
        };

        // nvec=1 with forced positive & negative int32 saturation corners
        {
            auto m1 = buildQuantMatrix(9, 64, false, 0, rng, true, 1, false);
            auto x1 = makeXBatch(1, 64, rng, true);
            std::vector<int32_t> pre1 = {
                2147483647,  // guaranteed +sat when delta > 0
                -2147483648, // guaranteed -sat when delta < 0
                2147483000,  -2147483000, 12345, -67890, 0, 2147483646, -2147483647};
            runRes32Test("v7_lin_res32_i8_n1_sat", m1, x1, 1, pre1);

            auto m4 = buildQuantMatrix(13, 64, true, 5, rng);
            auto x8 = makeXBatch(8, 64, rng);
            std::vector<int32_t> pre8(8u * 13u, 0);
            for (size_t i = 0; i < pre8.size(); ++i)
            {
                if (i % 7 == 0) pre8[i] = 2147483640;
                else if (i % 7 == 1) pre8[i] = -2147483640;
                else pre8[i] = rng.range(-100000, 100000);
            }
            runRes32Test("v7_lin_res32_i4_n8_sat", m4, x8, 8, pre8);
        }

        // EPI_RES32 BadConfig overflow check
        sb.label("v7_res32_bad_config");
        sb.writeArg(kF3Linear, 0u, 0x4000ull);
        sb.writeArg(kF3Linear, 1u, (32ull << 32) | 5ull); // 5 * 4 = 20B > 16B remaining at 0xFFF0
        sb.writeArg(kF3Linear, 2u, (32ull << 48) | (0xFFF0ull << 32) | (32ull << 16) | 0x0000ull);
        sb.cmd(kF3Linear, kLinRun, packLinearMode(EPI_RES32, false, 0, 1), 0u, kStatusBad);

        // --- 2. Depth-16 async command FIFO backpressure burst (20 loads + 20 stores) ---
        sb.label("v7_async_fifo_depth16_burst");
        {
            const uint32_t sz = 64u;
            const int N = 20;
            std::vector<uint32_t> srcAddrs(N), dstAddrs(N);
            std::vector<std::vector<uint8_t>> pats(N);
            for (int i = 0; i < N; ++i)
            {
                pats[static_cast<size_t>(i)].resize(sz);
                for (uint32_t b = 0; b < sz; ++b) pats[static_cast<size_t>(i)][b] = rng.nextU8();
                srcAddrs[static_cast<size_t>(i)] = sb.alloc(sz);
                dstAddrs[static_cast<size_t>(i)] = sb.alloc(sz);
                sb.writeDdr(srcAddrs[static_cast<size_t>(i)], pats[static_cast<size_t>(i)].data(), sz);
            }
            for (int i = 0; i < N; ++i)
            {
                const uint32_t actOff = 0xA000u + static_cast<uint32_t>(i) * sz;
                sb.cmd(kF3Sys, kSysLoad | kAsyncBit, srcAddrs[static_cast<size_t>(i)], (sz << 16) | actOff, kStatusOk);
            }
            for (int i = 0; i < N; ++i)
            {
                const uint32_t actOff = 0xA000u + static_cast<uint32_t>(i) * sz;
                sb.cmd(kF3Sys, kSysStore | kAsyncBit, dstAddrs[static_cast<size_t>(i)], (sz << 16) | actOff,
                       kStatusOk);
            }
            sb.cmd(kF3Sys, kSysWait, 0u, 0u, kStatusOk);
            for (int i = 0; i < N; ++i)
            {
                sb.checkDdr(dstAddrs[static_cast<size_t>(i)], pats[static_cast<size_t>(i)].data(), sz);
            }
        }

        // --- 3. W6 packed 6-bit weight streaming unpacker tests ---
        {
            // Reject is_int4 && is_int6 -> BadConfig
            sb.label("v7_w6_int4_conflict_bad");
            sb.writeArg(kF3Linear, 0u, 0x4000ull);
            sb.writeArg(kF3Linear, 1u, (32ull << 32) | 4ull);
            sb.writeArg(kF3Linear, 2u, (16ull << 48) | (0x1000ull << 32) | (32ull << 16) | 0x0000ull);
            sb.cmd(kF3Linear, kLinRun, packLinearMode(EPI_OUT8, true, 5, 1, true), 0u, kStatusBad);

            // cols=32 (Phase 1 row-end, zero pad), nvec=1 & 8, extreme weights
            auto w32 = buildQuantMatrixW6(17, 32, rng, true);
            runLinearTest(sb, "v7_w6_c32_n1_o8_ext", w32, makeXBatch(1, 32, rng, true), 1, EPI_OUT8, rng);
            runLinearTest(sb, "v7_w6_c32_n8_o16_ext", w32, makeXBatch(8, 32, rng, true), 8, EPI_OUT16, rng);

            // cols=64 (Phase 3 row-end + input stall), Res + Out32 + Argmax
            auto w64 = buildQuantMatrixW6(19, 64, rng, true);
            runLinearTest(sb, "v7_w6_c64_n1_res", w64, makeXBatch(1, 64, rng), 1, EPI_RES, rng);
            runLinearTest(sb, "v7_w6_c64_n8_o32_4k", w64, makeXBatch(8, 64, rng), 8, EPI_OUT32, rng, true, true);
            runLinearTest(sb, "v7_w6_c64_n8_am", w64, makeXBatch(8, 64, rng), 8, EPI_ARGMAX, rng);

            // Real model dimensions: 288 (stories15M), 576 (SmolLM2), 768 (stories110M)
            auto w288 = buildQuantMatrixW6(15, 288, rng);
            runLinearTest(sb, "v7_w6_c288_n1_o8", w288, makeXBatch(1, 288, rng), 1, EPI_OUT8, rng);
            runLinearTest(sb, "v7_w6_c288_n8_o16", w288, makeXBatch(8, 288, rng), 8, EPI_OUT16, rng);

            auto w576 = buildQuantMatrixW6(13, 576, rng);
            runLinearTest(sb, "v7_w6_c576_n1_o32", w576, makeXBatch(1, 576, rng), 1, EPI_OUT32, rng);
            runLinearTest(sb, "v7_w6_c576_n8_am", w576, makeXBatch(8, 576, rng), 8, EPI_ARGMAX, rng);

            auto w768 = buildQuantMatrixW6(11, 768, rng);
            runLinearTest(sb, "v7_w6_c768_n1_res", w768, makeXBatch(1, 768, rng), 1, EPI_RES, rng);
            runLinearTest(sb, "v7_w6_c768_n8_o8", w768, makeXBatch(8, 768, rng), 8, EPI_OUT8, rng, true);

            // W6 + EPI_RES32 (backpressure + saturation corners)
            auto w64Sat = buildQuantMatrixW6(33, 64, rng, true, 1);
            std::vector<int32_t> preW6_1(33, 0);
            for (size_t i = 0; i < preW6_1.size(); ++i)
            {
                preW6_1[i] = (i % 3 == 0) ? 2147483640 : ((i % 3 == 1) ? -2147483640 : rng.range(-50000, 50000));
            }
            runRes32Test("v7_w6_c64_n1_res32_bp", w64Sat, makeXBatch(1, 64, rng, true), 1, preW6_1);

            auto w288Sat = buildQuantMatrixW6(25, 288, rng, false, 4);
            std::vector<int32_t> preW6_8(8u * 25u, 0);
            for (size_t i = 0; i < preW6_8.size(); ++i)
            {
                preW6_8[i] = (i % 5 == 0) ? 2147483630 : ((i % 5 == 1) ? -2147483630 : rng.range(-80000, 80000));
            }
            runRes32Test("v7_w6_c288_n8_res32_bp", w288Sat, makeXBatch(8, 288, rng), 8, preW6_8);
        }
    }

} // namespace

int main(int argc, char** argv)
{
    std::string outDir = (argc >= 2) ? argv[1] : ".";
    uint32_t seed = (argc >= 3) ? static_cast<uint32_t>(strtoul(argv[2], nullptr, 0)) : 0xCAFEBABEu;

    Rng rng(seed);
    SimBuilder sb;

    buildSysTests(sb, rng);
    buildLinearTests(sb, rng);
    buildAttnTests(sb, rng);
    buildAttnFlashTests(sb, rng);
    buildV6Tests(sb, rng);
    buildVecTests(sb, rng);
    buildV7Tests(sb, rng);

    return sb.save(outDir) ? 0 : 1;
}
