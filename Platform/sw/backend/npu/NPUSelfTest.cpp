#include "backend/npu/NPUSelfTest.hpp"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "backend/cpu/CPUGemm.hpp"
#include "backend/cpu/CPUGemv.hpp"
#include "backend/cpu/CPUVectorOps.hpp"
#include "backend/npu/NPUBackend.hpp"
#include "common/AlignedBuffer.hpp"
#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "model/ModelWeights.hpp"

namespace
{

    bool fail(const char* reason)
    {
        printf("[NPU] self-test FAILED: %s\n", reason);
        return false;
    }

    void writeRequant(uint8_t* record, Requant rq)
    {
        memcpy(record, &rq, sizeof(Requant));
    }

    bool testScalarAndDma()
    {
        if (!NPUDriver::isPresent())
        {
            return fail("NPU not present");
        }
        if (NPUDriver::maxVectors() < 1 || NPUDriver::actBytes() < 1024)
        {
            return fail("invalid INFO capabilities");
        }

        const uint32_t s = NPUDriver::scalarTest(0x12345678u, 0x00001111u);
        if (s != (0x12345678u + 0x00001111u))
        {
            return fail("scalarTest mismatch");
        }

        AlignedBuffer<uint8_t> src(64u);
        AlignedBuffer<uint8_t> dst(64u);
        for (size_t i = 0; i < 64u; ++i)
        {
            src[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        }

        CacheOps::cleanRange(src.data(), 64u);
        if (!NPUDriver::dmaLoad(0u, src.data(), 64u).ok())
        {
            return fail("dmaLoad failed");
        }
        CacheOps::cleanRange(dst.data(), 64u);
        if (!NPUDriver::dmaStore(dst.data(), 0u, 64u).ok())
        {
            return fail("dmaStore failed");
        }
        CacheOps::invalidateRange(dst.data(), 64u);

        for (size_t i = 0; i < 64u; ++i)
        {
            if (dst[i] != src[i])
            {
                return fail("DMA round-trip mismatch");
            }
        }
        return true;
    }

    bool testLinearInt8(NPUBackend& npu)
    {
        constexpr int ROWS = 6;
        constexpr int COLS = 32;
        constexpr int REC_BYTES = 16 + COLS;

        AlignedBuffer<uint8_t> wBuf(static_cast<size_t>(ROWS * REC_BYTES));
        for (int r = 0; r < ROWS; ++r)
        {
            uint8_t* rec = wBuf.data() + static_cast<size_t>(r * REC_BYTES);
            writeRequant(rec, {1024 + r * 17, 14});
            for (int c = 0; c < COLS; ++c)
            {
                rec[16 + c] = static_cast<uint8_t>(static_cast<int8_t>(((r * 13 + c * 7) % 31) - 15));
            }
        }
        CacheOps::cleanRange(wBuf.data(), wBuf.byteSize());

        QuantMatrix w = {};
        w.data = wBuf.asSpan();
        w.rows = ROWS;
        w.cols = COLS;
        w.wbits = 8;
        w.gshift = 0;
        w.recordBytes = REC_BYTES;

        AlignedBuffer<int8_t> x(2u * COLS);
        for (int j = 0; j < 2; ++j)
        {
            for (int c = 0; c < COLS; ++c)
            {
                x[static_cast<size_t>(j * COLS + c)] = static_cast<int8_t>(((j * 19 + c * 5) % 29) - 14);
            }
        }

        // nvec = 1: Out8, Out16, Residual, Out32, Argmax
        AlignedBuffer<int8_t> got8(ROWS);
        AlignedBuffer<int8_t> ref8(ROWS);
        npu.gemvOut8(w, x.asSpan().subspan(0u, COLS), got8.asSpan());
        CPUGemv::gemvOut8(w, x.asSpan().subspan(0u, COLS), ref8.asSpan());
        if (memcmp(got8.data(), ref8.data(), ROWS) != 0)
        {
            return fail("int8 gemvOut8 mismatch");
        }

        AlignedBuffer<int16_t> got16(ROWS);
        AlignedBuffer<int16_t> ref16(ROWS);
        npu.gemvOut16(w, x.asSpan().subspan(0u, COLS), got16.asSpan());
        CPUGemv::gemvOut16(w, x.asSpan().subspan(0u, COLS), ref16.asSpan());
        if (memcmp(got16.data(), ref16.data(), ROWS * sizeof(int16_t)) != 0)
        {
            return fail("int8 gemvOut16 mismatch");
        }

        for (int r = 0; r < ROWS; ++r)
        {
            got16[static_cast<size_t>(r)] = static_cast<int16_t>(r * 100 - 200);
            ref16[static_cast<size_t>(r)] = got16[static_cast<size_t>(r)];
        }
        npu.gemvResidual(w, x.asSpan().subspan(0u, COLS), got16.asSpan());
        CPUGemv::gemvResidual(w, x.asSpan().subspan(0u, COLS), ref16.asSpan());
        if (memcmp(got16.data(), ref16.data(), ROWS * sizeof(int16_t)) != 0)
        {
            return fail("int8 gemvResidual mismatch");
        }

        AlignedBuffer<int32_t> got32(ROWS);
        AlignedBuffer<int32_t> ref32(ROWS);
        npu.gemvOut32(w, x.asSpan().subspan(0u, COLS), got32.asSpan());
        CPUGemv::gemvOut32(w, x.asSpan().subspan(0u, COLS), ref32.asSpan());
        if (memcmp(got32.data(), ref32.data(), ROWS * sizeof(int32_t)) != 0)
        {
            return fail("int8 gemvOut32 mismatch");
        }

        if (npu.gemvArgmax(w, x.asSpan().subspan(0u, COLS)) != CPUGemv::gemvArgmax(w, x.asSpan().subspan(0u, COLS)))
        {
            return fail("int8 gemvArgmax mismatch");
        }

        // nvec = 2: GEMM Out8, Out32
        MatrixView<const int8_t> xMat = x.asMatrix(2u, COLS);
        AlignedBuffer<int8_t> g8(2u * ROWS);
        AlignedBuffer<int8_t> r8(2u * ROWS);
        npu.gemmOut8(w, xMat, g8.asMatrix(2u, ROWS));
        CPUGemm::gemmOut8(w, xMat, r8.asMatrix(2u, ROWS));
        if (memcmp(g8.data(), r8.data(), 2u * ROWS) != 0)
        {
            return fail("int8 gemmOut8 (nvec=2) mismatch");
        }

        AlignedBuffer<int32_t> g32(2u * ROWS);
        AlignedBuffer<int32_t> r32(2u * ROWS);
        npu.gemmOut32(w, xMat, g32.asMatrix(2u, ROWS));
        CPUGemm::gemmOut32(w, xMat, r32.asMatrix(2u, ROWS));
        if (memcmp(g32.data(), r32.data(), 2u * ROWS * sizeof(int32_t)) != 0)
        {
            return fail("int8 gemmOut32 (nvec=2) mismatch");
        }

        return true;
    }

    bool testLinearInt4(NPUBackend& npu)
    {
        constexpr int ROWS = 4;
        constexpr int COLS = 64;
        constexpr int GSHIFT = 5;
        constexpr int SCALE_BYTES = 16; // ceil((64 >> 5) / 16) * 16
        constexpr int W_BYTES = COLS / 2;
        constexpr int REC_BYTES = 16 + SCALE_BYTES + W_BYTES;

        AlignedBuffer<uint8_t> wBuf(static_cast<size_t>(ROWS * REC_BYTES));
        for (int r = 0; r < ROWS; ++r)
        {
            uint8_t* rec = wBuf.data() + static_cast<size_t>(r * REC_BYTES);
            writeRequant(rec, {512 + r * 23, 15});
            rec[16] = static_cast<uint8_t>(3 + r);
            rec[17] = static_cast<uint8_t>(5 + r);
            for (int b = 0; b < W_BYTES; ++b)
            {
                const int lo = ((r * 3 + b * 5) % 15) - 7;
                const int hi = ((r * 7 + b * 2) % 15) - 7;
                rec[16 + SCALE_BYTES + b] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
        CacheOps::cleanRange(wBuf.data(), wBuf.byteSize());

        QuantMatrix w = {};
        w.data = wBuf.asSpan();
        w.rows = ROWS;
        w.cols = COLS;
        w.wbits = 4;
        w.gshift = GSHIFT;
        w.recordBytes = REC_BYTES;

        AlignedBuffer<int8_t> x(2u * COLS);
        for (int j = 0; j < 2; ++j)
        {
            for (int c = 0; c < COLS; ++c)
            {
                x[static_cast<size_t>(j * COLS + c)] = static_cast<int8_t>(((j * 11 + c * 3) % 27) - 13);
            }
        }

        AlignedBuffer<int32_t> g32(2u * ROWS);
        AlignedBuffer<int32_t> r32(2u * ROWS);
        npu.gemmOut32(w, x.asMatrix(2u, COLS), g32.asMatrix(2u, ROWS));
        CPUGemm::gemmOut32(w, x.asMatrix(2u, COLS), r32.asMatrix(2u, ROWS));
        if (memcmp(g32.data(), r32.data(), 2u * ROWS * sizeof(int32_t)) != 0)
        {
            return fail("int4 gemmOut32 (nvec=2) mismatch");
        }

        return true;
    }

    bool testAttentionGqa()
    {
        constexpr int NUM_HEADS = 4;
        constexpr int KV_MUL = 2;
        constexpr int NUM_KV_HEADS = NUM_HEADS / KV_MUL;
        constexpr int HEAD_SIZE = 8;
        constexpr int DIM = NUM_HEADS * HEAD_SIZE;       // 32
        constexpr int KV_DIM = NUM_KV_HEADS * HEAD_SIZE; // 16
        constexpr int BLOCK_LEN = 4;
        constexpr int SCORE_ROW_INTS = 4;

        AlignedBuffer<int8_t> q(DIM);
        AlignedBuffer<int8_t> k(BLOCK_LEN * KV_DIM);
        AlignedBuffer<int8_t> v(BLOCK_LEN * KV_DIM);
        AlignedBuffer<int32_t> scores(BLOCK_LEN * SCORE_ROW_INTS);
        AlignedBuffer<int32_t> probs(BLOCK_LEN * SCORE_ROW_INTS);
        AlignedBuffer<int32_t> acc(DIM);

        for (int i = 0; i < DIM; ++i) q[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 7) % 23) - 11);
        for (int i = 0; i < BLOCK_LEN * KV_DIM; ++i)
        {
            k[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 5 + 3) % 19) - 9);
            v[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 11 + 1) % 21) - 10);
        }
        for (int t = 0; t < BLOCK_LEN; ++t)
        {
            for (int h = 0; h < NUM_HEADS; ++h)
            {
                probs[static_cast<size_t>(t * SCORE_ROW_INTS + h)] = (t * 3 + h * 7 + 1) * 1024;
            }
        }

        CacheOps::cleanRange(q.data(), DIM);
        CacheOps::cleanRange(k.data(), BLOCK_LEN * KV_DIM);
        CacheOps::cleanRange(v.data(), BLOCK_LEN * KV_DIM);
        CacheOps::cleanRange(scores.data(), BLOCK_LEN * SCORE_ROW_INTS * sizeof(int32_t));
        if (!NPUDriver::dmaLoad(0u, q.data(), DIM).ok())
        {
            return fail("attn q dmaLoad failed");
        }

        NPUDriver::AttnScoresCmd sCmd = {0u, k.data(), scores.data(), BLOCK_LEN, NUM_HEADS, KV_MUL, HEAD_SIZE};
        if (!NPUDriver::attnScores(sCmd).ok())
        {
            return fail("attnScores failed");
        }
        CacheOps::invalidateRange(scores.data(), BLOCK_LEN * SCORE_ROW_INTS * sizeof(int32_t));

        for (int t = 0; t < BLOCK_LEN; ++t)
        {
            for (int h = 0; h < NUM_HEADS; ++h)
            {
                const int kh = h / KV_MUL;
                int32_t ref = 0;
                for (int i = 0; i < HEAD_SIZE; ++i)
                {
                    ref += static_cast<int32_t>(q[static_cast<size_t>(h * HEAD_SIZE + i)]) *
                           static_cast<int32_t>(k[static_cast<size_t>(t * KV_DIM + kh * HEAD_SIZE + i)]);
                }
                if (scores[static_cast<size_t>(t * SCORE_ROW_INTS + h)] != ref)
                {
                    return fail("attnScores GQA mismatch");
                }
            }
        }

        // Split BLOCK_LEN=4 into two 2-row chunks to test accumulate=true.
        constexpr uint16_t ACC_ACT = 0u;
        constexpr uint16_t PROBS_ACT = DIM * sizeof(int32_t);
        constexpr uint16_t CHUNK_PROBS_BYTES = 2 * SCORE_ROW_INTS * sizeof(int32_t);

        CacheOps::cleanRange(probs.data(), BLOCK_LEN * SCORE_ROW_INTS * sizeof(int32_t));
        if (!NPUDriver::dmaLoad(PROBS_ACT, probs.data(), CHUNK_PROBS_BYTES).ok())
        {
            return fail("attn probs chunk0 dmaLoad failed");
        }
        NPUDriver::AttnValuesCmd vCmd0 = {PROBS_ACT, ACC_ACT, v.data(), 2, NUM_HEADS, KV_MUL, HEAD_SIZE, false};
        if (!NPUDriver::attnValues(vCmd0).ok())
        {
            return fail("attnValues chunk0 failed");
        }

        if (!NPUDriver::dmaLoad(PROBS_ACT, probs.data() + 2 * SCORE_ROW_INTS, CHUNK_PROBS_BYTES).ok())
        {
            return fail("attn probs chunk1 dmaLoad failed");
        }
        NPUDriver::AttnValuesCmd vCmd1 = {PROBS_ACT, ACC_ACT, v.data() + 2 * KV_DIM, 2, NUM_HEADS, KV_MUL, HEAD_SIZE, true};
        if (!NPUDriver::attnValues(vCmd1).ok())
        {
            return fail("attnValues chunk1 accumulate failed");
        }

        CacheOps::cleanRange(acc.data(), DIM * sizeof(int32_t));
        if (!NPUDriver::dmaStore(acc.data(), ACC_ACT, DIM * sizeof(int32_t)).ok())
        {
            return fail("attn acc dmaStore failed");
        }
        CacheOps::invalidateRange(acc.data(), DIM * sizeof(int32_t));

        for (int h = 0; h < NUM_HEADS; ++h)
        {
            const int kh = h / KV_MUL;
            for (int i = 0; i < HEAD_SIZE; ++i)
            {
                int32_t ref = 0;
                for (int t = 0; t < BLOCK_LEN; ++t)
                {
                    ref += probs[static_cast<size_t>(t * SCORE_ROW_INTS + h)] *
                           static_cast<int32_t>(v[static_cast<size_t>(t * KV_DIM + kh * HEAD_SIZE + i)]);
                }
                if (acc[static_cast<size_t>(h * HEAD_SIZE + i)] != ref)
                {
                    return fail("attnValues GQA accumulate mismatch");
                }
            }
        }

        return true;
    }

    bool testV6Nvec8AndAsync(NPUBackend& npu)
    {
        constexpr int NVEC = 8;
        constexpr int ROWS = 6;
        constexpr int COLS = 32;
        constexpr int REC_BYTES = 16 + COLS;

        AlignedBuffer<uint8_t> wBuf(static_cast<size_t>(ROWS * REC_BYTES));
        for (int r = 0; r < ROWS; ++r)
        {
            uint8_t* rec = wBuf.data() + static_cast<size_t>(r * REC_BYTES);
            writeRequant(rec, {768 + r * 31, 14});
            for (int c = 0; c < COLS; ++c)
            {
                rec[16 + c] = static_cast<uint8_t>(static_cast<int8_t>(((r * 9 + c * 11) % 31) - 15));
            }
        }
        CacheOps::cleanRange(wBuf.data(), wBuf.byteSize());

        QuantMatrix w = {};
        w.data = wBuf.asSpan();
        w.rows = ROWS;
        w.cols = COLS;
        w.wbits = 8;
        w.gshift = 0;
        w.recordBytes = REC_BYTES;

        AlignedBuffer<int8_t> x(static_cast<size_t>(NVEC * COLS));
        for (int j = 0; j < NVEC; ++j)
        {
            for (int c = 0; c < COLS; ++c)
            {
                x[static_cast<size_t>(j * COLS + c)] = static_cast<int8_t>(((j * 17 + c * 7) % 29) - 14);
            }
        }

        // Verify NVEC=8 Out8 GEMM
        AlignedBuffer<int8_t> got8(static_cast<size_t>(NVEC * ROWS));
        AlignedBuffer<int8_t> ref8(static_cast<size_t>(NVEC * ROWS));
        npu.gemmOut8(w, x.asMatrix(NVEC, COLS), got8.asMatrix(NVEC, ROWS));
        CPUGemm::gemmOut8(w, x.asMatrix(NVEC, COLS), ref8.asMatrix(NVEC, ROWS));
        if (memcmp(got8.data(), ref8.data(), static_cast<size_t>(NVEC * ROWS)) != 0)
        {
            return fail("v6 int8 gemmOut8 (nvec=8) mismatch");
        }

        // Verify async DMA load + async linear + async DMA store + wait()
        AlignedBuffer<int8_t> out8(16u);
        CacheOps::cleanRange(x.data(), COLS);
        CacheOps::cleanRange(out8.data(), 16u);
        NPUDriver::LinearCmd cmd = {};
        cmd.matrix = &w;
        cmd.xAct = 0u;
        cmd.xStride = COLS;
        cmd.numVecs = 1;
        cmd.epilogue = Epilogue::Out8;
        cmd.outAct = 0x8000u; // >32 KiB confirms 64 KiB act_sram
        cmd.outStride = 16u;
        cmd.ddrOut = nullptr;

        if (!NPUDriver::dmaLoadAsync(0u, x.data(), COLS).ok() || !NPUDriver::linearAsync(cmd).ok() ||
            !NPUDriver::dmaStoreAsync(out8.data(), 0x8000u, 16u).ok())
        {
            return fail("v6 async enqueue failed");
        }
        if (!NPUDriver::wait().ok())
        {
            return fail("v6 wait() reported error");
        }
        CacheOps::invalidateRange(out8.data(), 16u);
        if (memcmp(out8.data(), ref8.data(), ROWS) != 0)
        {
            return fail("v6 async pipeline result mismatch");
        }

        return true;
    }

    bool testV6VecUnit(NPUBackend& npu)
    {
        // 1. VEC_RMSNORM (int16 & int32 HDR)
        constexpr int NRM_SZ = 64;
        AlignedBuffer<int16_t> x16(NRM_SZ);
        AlignedBuffer<int32_t> x32(NRM_SZ);
        AlignedBuffer<Requant> nrmRq(NRM_SZ);
        AlignedBuffer<int8_t> got8(NRM_SZ);
        AlignedBuffer<int8_t> ref8(NRM_SZ);
        for (int i = 0; i < NRM_SZ; ++i)
        {
            x16[static_cast<size_t>(i)] = static_cast<int16_t>(((i * 971) % 30001) - 15000);
            x32[static_cast<size_t>(i)] = ((i * 65521) % 2000000) - 1000000;
            nrmRq[static_cast<size_t>(i)] = {2048 + i * 13, 18};
        }
        NormWeights nw = {nrmRq.asSpan()};
        npu.rmsNorm(x16.asSpan(), nw, 1024, got8.asSpan());
        CPUVectorOps::rmsNorm(x16.asSpan(), nw, 1024, ref8.asSpan());
        if (memcmp(got8.data(), ref8.data(), NRM_SZ) != 0)
        {
            return fail("v6 VEC_RMSNORM (int16) mismatch");
        }
        npu.rmsNorm32(x32.asSpan(), nw, 1024, got8.asSpan());
        CPUVectorOps::rmsNorm32(x32.asSpan(), nw, 1024, ref8.asSpan());
        if (memcmp(got8.data(), ref8.data(), NRM_SZ) != 0)
        {
            return fail("v6 VEC_RMSNORM (int32 HDR) mismatch");
        }

        // 2. VEC_ROPE
        constexpr int ROPE_HS = 16;
        AlignedBuffer<int16_t> cs(ROPE_HS);
        for (int f = 0; f < ROPE_HS / 2; ++f)
        {
            cs[static_cast<size_t>(f)] = static_cast<int16_t>(16384 - f * 1500);
            cs[static_cast<size_t>(ROPE_HS / 2 + f)] = static_cast<int16_t>(f * 1700 - 4000);
        }
        const Requant ropeRq = {1024, 18};
        npu.ropeRotate(x16.asSpan(), cs.asSpan(), ROPE_HS, ropeRq, got8.asSpan());
        CPUVectorOps::ropeRotate(x16.asSpan(), cs.asSpan(), ROPE_HS, ropeRq, ref8.asSpan());
        if (memcmp(got8.data(), ref8.data(), NRM_SZ) != 0)
        {
            return fail("v6 VEC_ROPE mismatch");
        }

        // 3. VEC_SWIGLU8 (non-multiple-of-16 size = 172!)
        constexpr int SW_SZ = 172;
        AlignedBuffer<int8_t> h1_8(SW_SZ);
        AlignedBuffer<int8_t> h3_8(SW_SZ);
        AlignedBuffer<int8_t> swGot(SW_SZ);
        AlignedBuffer<int8_t> swRef(SW_SZ);
        AlignedBuffer<int16_t> lut257(272u); // 16B padded
        for (int i = 0; i < 257; ++i)
        {
            lut257[static_cast<size_t>(i)] = static_cast<int16_t>((i - 128) * 120);
        }
        for (int i = 0; i < SW_SZ; ++i)
        {
            h1_8[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 37) % 255) - 127);
            h3_8[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 53) % 255) - 127);
        }
        const Requant swRq = {1500, 16};
        npu.swiglu(h1_8.asSpan(), h3_8.asSpan(), lut257.asSpan().subspan(0u, 256u), swRq, swGot.asSpan());
        CPUVectorOps::swiglu(h1_8.asSpan(), h3_8.asSpan(), lut257.asSpan().subspan(0u, 256u), swRq, swRef.asSpan());
        if (memcmp(swGot.data(), swRef.data(), SW_SZ) != 0)
        {
            return fail("v6 VEC_SWIGLU8 mismatch");
        }

        // 4. VEC_SWIGLU16_DYN
        AlignedBuffer<int16_t> h1_16(SW_SZ);
        AlignedBuffer<int16_t> h3_16(SW_SZ);
        AlignedBuffer<int32_t> tmp32(SW_SZ);
        for (int i = 0; i < SW_SZ; ++i)
        {
            h1_16[static_cast<size_t>(i)] = static_cast<int16_t>(((i * 4099) % 60001) - 30000);
            h3_16[static_cast<size_t>(i)] = static_cast<int16_t>(((i * 3001) % 60001) - 30000);
        }
        const Requant sw16Rq = {1200, 20};
        const int gotK = npu.swiglu16Dyn(h1_16.asSpan(), h3_16.asSpan(), lut257.asSpan().subspan(0u, 257u), sw16Rq,
                                         tmp32.asSpan(), swGot.asSpan());
        const int refK = CPUVectorOps::swiglu16Dyn(h1_16.asSpan(), h3_16.asSpan(), lut257.asSpan().subspan(0u, 257u),
                                                   sw16Rq, tmp32.asSpan(), swRef.asSpan());
        if (gotK != refK || memcmp(swGot.data(), swRef.data(), SW_SZ) != 0)
        {
            return fail("v6 VEC_SWIGLU16_DYN mismatch");
        }

        // 5. VEC_RES_ADD32 (SRAM + shiftK=-2)
        constexpr int RA_SZ = 16;
        AlignedBuffer<int32_t> raX(RA_SZ);
        AlignedBuffer<int32_t> raD(RA_SZ);
        AlignedBuffer<int32_t> raOut(RA_SZ);
        for (int i = 0; i < RA_SZ; ++i)
        {
            raX[static_cast<size_t>(i)] = (i % 2 == 0) ? 2147483000 : -100000;
            raD[static_cast<size_t>(i)] = (i % 2 == 0) ? 1000 : -500;
        }
        CacheOps::cleanRange(raX.data(), RA_SZ * sizeof(int32_t));
        CacheOps::cleanRange(raD.data(), RA_SZ * sizeof(int32_t));
        NPUDriver::VecResAdd32Cmd raCmd = {};
        raCmd.x32Act = 0u;
        raCmd.deltaAct = 64u;
        raCmd.size = RA_SZ;
        raCmd.shiftK = -2;
        if (!NPUDriver::dmaLoad(0u, raX.data(), RA_SZ * sizeof(int32_t)).ok() ||
            !NPUDriver::dmaLoad(64u, raD.data(), RA_SZ * sizeof(int32_t)).ok() ||
            !NPUDriver::vecResAdd32(raCmd).ok() ||
            !NPUDriver::dmaStore(raOut.data(), 0u, RA_SZ * sizeof(int32_t)).ok())
        {
            return fail("v6 VEC_RES_ADD32 exec failed");
        }
        CacheOps::invalidateRange(raOut.data(), RA_SZ * sizeof(int32_t));
        for (int i = 0; i < RA_SZ; ++i)
        {
            const int32_t exp = sat32(static_cast<int64_t>(raX[static_cast<size_t>(i)]) +
                                      static_cast<int64_t>(raD[static_cast<size_t>(i)]) * 4);
            if (raOut[static_cast<size_t>(i)] != exp)
            {
                return fail("v6 VEC_RES_ADD32 mismatch");
            }
        }

        // 6. VEC_REQUANT
        AlignedBuffer<int8_t> rqGot(RA_SZ);
        AlignedBuffer<int8_t> rqRef(RA_SZ);
        const Requant rqCfg = {1024, 15};
        NPUDriver::VecRequantCmd rqCmd = {};
        rqCmd.in32Act = 0u;
        rqCmd.out8Act = 64u;
        rqCmd.size = RA_SZ;
        rqCmd.rq = rqCfg;
        if (!NPUDriver::dmaLoad(0u, raD.data(), RA_SZ * sizeof(int32_t)).ok() ||
            !NPUDriver::vecRequant(rqCmd).ok() ||
            !NPUDriver::dmaStore(rqGot.data(), 64u, RA_SZ).ok())
        {
            return fail("v6 VEC_REQUANT exec failed");
        }
        CacheOps::invalidateRange(rqGot.data(), RA_SZ);
        CPUVectorOps::requantizeAll(raD.asSpan(), rqCfg, rqRef.asSpan());
        if (memcmp(rqGot.data(), rqRef.data(), RA_SZ) != 0)
        {
            return fail("v6 VEC_REQUANT mismatch");
        }

        return true;
    }

    bool testV6AttnFlash()
    {
        constexpr int NUM_HEADS = 4;
        constexpr int KV_MUL = 2;
        constexpr int NUM_KV_HEADS = NUM_HEADS / KV_MUL;
        constexpr int HEAD_SIZE = 16;
        constexpr int DIM = NUM_HEADS * HEAD_SIZE;       // 64
        constexpr int KV_DIM = NUM_KV_HEADS * HEAD_SIZE; // 32
        constexpr int TOTAL_LEN = 80;                    // >64 forces multi-tile online rescale
        constexpr int SPLIT_POS = 40;                    // splits into 2 separate calls (multi-block state)

        AlignedBuffer<int8_t> q(DIM);
        AlignedBuffer<int8_t> k(TOTAL_LEN * KV_DIM);
        AlignedBuffer<int8_t> v(TOTAL_LEN * KV_DIM);
        AlignedBuffer<int32_t> expLut(1024u);
        AlignedBuffer<int8_t> outSingle(DIM);
        AlignedBuffer<int8_t> outMulti(DIM);

        for (int i = 0; i < DIM; ++i)
        {
            q[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 9 + 5) % 31) - 15);
        }
        for (int i = 0; i < TOTAL_LEN * KV_DIM; ++i)
        {
            k[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 7 + 3) % 29) - 14);
            v[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 11 + 1) % 27) - 13);
        }
        // Monotonically decaying Q15 exp table with exp[0] = 32768
        expLut[0] = 32768;
        for (int i = 1; i < 1024; ++i)
        {
            expLut[static_cast<size_t>(i)] = static_cast<int32_t>(32768 / (1 + (i >> 3)));
        }

        const Requant scoreRq = {2048, 12};
        const Requant attendRq = {1024, 15};

        CacheOps::cleanRange(q.data(), DIM);
        CacheOps::cleanRange(k.data(), TOTAL_LEN * KV_DIM);
        CacheOps::cleanRange(v.data(), TOTAL_LEN * KV_DIM);
        CacheOps::cleanRange(expLut.data(), 1024u * sizeof(int32_t));

        if (!NPUDriver::dmaLoad(0u, q.data(), DIM).ok())
        {
            return fail("v6 ATTN_FLASH q dmaLoad failed");
        }

        // Single call covering all 80 positions (2 internal tiles)
        NPUDriver::AttnFlashCmd fAll = {};
        fAll.qAct = 0u;
        fAll.outAct = DIM;
        fAll.keysDdr = k.data();
        fAll.valuesDdr = v.data();
        fAll.expLutDdr = expLut.data();
        fAll.blockLen = TOTAL_LEN;
        fAll.numHeads = NUM_HEADS;
        fAll.kvMul = KV_MUL;
        fAll.headSize = HEAD_SIZE;
        fAll.firstBlock = true;
        fAll.lastBlock = true;
        fAll.scoreRq = scoreRq;
        fAll.attendRq = attendRq;

        CacheOps::cleanRange(outSingle.data(), DIM);
        if (!NPUDriver::attnFlash(fAll).ok() || !NPUDriver::dmaStore(outSingle.data(), DIM, DIM).ok())
        {
            return fail("v6 ATTN_FLASH single call failed");
        }
        CacheOps::invalidateRange(outSingle.data(), DIM);

        // Two-block call (40 + 40) verifying persistent m/l/acc across commands
        NPUDriver::AttnFlashCmd f0 = fAll;
        f0.blockLen = SPLIT_POS;
        f0.lastBlock = false;
        NPUDriver::AttnFlashCmd f1 = fAll;
        f1.keysDdr = k.data() + SPLIT_POS * KV_DIM;
        f1.valuesDdr = v.data() + SPLIT_POS * KV_DIM;
        f1.blockLen = TOTAL_LEN - SPLIT_POS;
        f1.firstBlock = false;
        f1.lastBlock = true;

        CacheOps::cleanRange(outMulti.data(), DIM);
        if (!NPUDriver::attnFlash(f0).ok() || !NPUDriver::attnFlash(f1).ok() ||
            !NPUDriver::dmaStore(outMulti.data(), DIM, DIM).ok())
        {
            return fail("v6 ATTN_FLASH multi-block call failed");
        }
        CacheOps::invalidateRange(outMulti.data(), DIM);

        // Compare BOTH single-call (64+16 tiles) and multi-block (40+40) bit-exact against online-softmax model
        auto checkExact = [&](const int* blockLens, int numBlocks, const AlignedBuffer<int8_t>& got, const char* msg) -> bool
        {
            int32_t mReg[NUM_HEADS] = {};
            bool mValid[NUM_HEADS] = {};
            uint32_t lReg[NUM_HEADS] = {};
            int64_t accMem[DIM] = {};
            int posBase = 0;
            for (int bi = 0; bi < numBlocks; ++bi)
            {
                const int blen = blockLens[bi];
                for (int ts = 0; ts < blen; ts += 64)
                {
                    const int tlen = (blen - ts > 64) ? 64 : (blen - ts);
                    int32_t scoreTile[64][NUM_HEADS];
                    int32_t tileMax[NUM_HEADS] = {};
                    for (int t = 0; t < tlen; ++t)
                    {
                        const int pos = posBase + ts + t;
                        for (int h = 0; h < NUM_HEADS; ++h)
                        {
                            const int kh = h / KV_MUL;
                            int32_t s = 0;
                            for (int d = 0; d < HEAD_SIZE; ++d)
                            {
                                s += static_cast<int32_t>(q[static_cast<size_t>(h * HEAD_SIZE + d)]) *
                                     static_cast<int32_t>(k[static_cast<size_t>(pos * KV_DIM + kh * HEAD_SIZE + d)]);
                            }
                            scoreTile[t][h] = s;
                            if (t == 0 || s > tileMax[h]) tileMax[h] = s;
                        }
                    }
                    for (int h = 0; h < NUM_HEADS; ++h)
                    {
                        if (!mValid[h])
                        {
                            mReg[h] = tileMax[h];
                            mValid[h] = true;
                        }
                        else if (tileMax[h] > mReg[h])
                        {
                            int32_t idx = requantize(tileMax[h] - mReg[h], scoreRq);
                            if (idx < 0) idx = 0;
                            const uint16_t alpha = (idx < 1024) ? static_cast<uint16_t>(expLut[static_cast<size_t>(idx)] & 0xFFFFu) : 0u;
                            lReg[h] = static_cast<uint32_t>((static_cast<uint64_t>(lReg[h]) * alpha + 16384ull) >> 15u);
                            for (int d = 0; d < HEAD_SIZE; ++d)
                            {
                                const size_t ai = static_cast<size_t>(h * HEAD_SIZE + d);
                                accMem[ai] = (accMem[ai] * static_cast<int64_t>(alpha) + 16384ll) >> 15;
                            }
                            mReg[h] = tileMax[h];
                        }
                    }
                    for (int t = 0; t < tlen; ++t)
                    {
                        const int pos = posBase + ts + t;
                        for (int h = 0; h < NUM_HEADS; ++h)
                        {
                            int32_t idx = requantize(mReg[h] - scoreTile[t][h], scoreRq);
                            if (idx < 0) idx = 0;
                            const uint16_t p = (idx < 1024) ? static_cast<uint16_t>(expLut[static_cast<size_t>(idx)] & 0xFFFFu) : 0u;
                            lReg[h] += p;
                            const int kh = h / KV_MUL;
                            for (int d = 0; d < HEAD_SIZE; ++d)
                            {
                                accMem[static_cast<size_t>(h * HEAD_SIZE + d)] +=
                                    static_cast<int64_t>(p) *
                                    static_cast<int64_t>(v[static_cast<size_t>(pos * KV_DIM + kh * HEAD_SIZE + d)]);
                            }
                        }
                    }
                }
                posBase += blen;
            }
            for (int h = 0; h < NUM_HEADS; ++h)
            {
                const uint64_t invL = (lReg[h] > 0u) ? ((uint64_t{1} << 47u) / lReg[h]) : 0ull;
                for (int d = 0; d < HEAD_SIZE; ++d)
                {
                    const int64_t prod = static_cast<int64_t>(static_cast<uint64_t>(accMem[static_cast<size_t>(h * HEAD_SIZE + d)]) * invL);
                    const int32_t norm32 = static_cast<int32_t>((prod + (int64_t{1} << 31)) >> 32);
                    const int8_t ref = sat8(requantize(norm32, attendRq));
                    if (got[static_cast<size_t>(h * HEAD_SIZE + d)] != ref)
                    {
                        return fail(msg);
                    }
                }
            }
            return true;
        };

        const int singleBlocks[1] = {TOTAL_LEN};
        const int multiBlocks[2] = {SPLIT_POS, TOTAL_LEN - SPLIT_POS};
        if (!checkExact(singleBlocks, 1, outSingle, "v6 ATTN_FLASH single mismatch") ||
            !checkExact(multiBlocks, 2, outMulti, "v6 ATTN_FLASH multi-block mismatch"))
        {
            return false;
        }

        return true;
    }

    bool testV8Features()
    {
        // 1. Upper 64 KiB act_sram DMA round-trip (0x10000..0x1003F)
        AlignedBuffer<uint8_t> src(64u);
        AlignedBuffer<uint8_t> dst(64u);
        for (size_t i = 0; i < 64u; ++i) src[i] = static_cast<uint8_t>(i * 19u + 7u);
        CacheOps::cleanRange(src.data(), 64u);
        CacheOps::cleanRange(dst.data(), 64u);
        if (!NPUDriver::dmaLoad(0x10000u, src.data(), 64u).ok() ||
            !NPUDriver::dmaStore(dst.data(), 0x10000u, 64u).ok())
        {
            return fail("v8 upper-bank DMA failed");
        }
        CacheOps::invalidateRange(dst.data(), 64u);
        if (memcmp(dst.data(), src.data(), 64u) != 0)
        {
            return fail("v8 upper-bank DMA mismatch");
        }

        // 2. VEC_EMBED (int32 HDR, upper bank)
        constexpr int DIM = 64;
        AlignedBuffer<int8_t> embRow(DIM);
        AlignedBuffer<int32_t> embGot(DIM);
        AlignedBuffer<int32_t> embRef(DIM);
        for (int i = 0; i < DIM; ++i) embRow[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 13) % 255) - 127);
        const Requant embRq = {1234, 8};
        CacheOps::cleanRange(embRow.data(), DIM);
        CacheOps::cleanRange(embGot.data(), DIM * sizeof(int32_t));
        NPUDriver::VecEmbedCmd embCmd = {0x10000u, DIM, true, embRow.data(), embRq};
        if (!NPUDriver::vecEmbed(embCmd).ok() ||
            !NPUDriver::dmaStore(embGot.data(), 0x10000u, DIM * sizeof(int32_t)).ok())
        {
            return fail("v8 VEC_EMBED failed");
        }
        CacheOps::invalidateRange(embGot.data(), DIM * sizeof(int32_t));
        CPUVectorOps::embed32(embRow.asSpan(), embRq, embRef.asSpan());
        if (memcmp(embGot.data(), embRef.data(), DIM * sizeof(int32_t)) != 0)
        {
            return fail("v8 VEC_EMBED int32 mismatch");
        }

        // 3. ATTN_FLASH_MQ: Causal NQ=4 + Paged KV page_len=16
        {
            constexpr int NUM_HEADS = 4;
            constexpr int KV_MUL = 2;
            constexpr int NUM_KV_HEADS = NUM_HEADS / KV_MUL;
            constexpr int HEAD_SIZE = 16;
            constexpr int ADIM = NUM_HEADS * HEAD_SIZE;       // 64
            constexpr int KV_DIM = NUM_KV_HEADS * HEAD_SIZE;  // 32
            constexpr int NQ = 4;
            constexpr int TOTAL_LEN = 36;
            constexpr int PAGE_LEN = 16;
            constexpr int NUM_PAGES = (TOTAL_LEN + PAGE_LEN - 1) / PAGE_LEN; // 3

            AlignedBuffer<int8_t> q(static_cast<size_t>(NQ * ADIM));
            AlignedBuffer<int8_t> k(static_cast<size_t>(TOTAL_LEN * KV_DIM));
            AlignedBuffer<int8_t> v(static_cast<size_t>(TOTAL_LEN * KV_DIM));
            AlignedBuffer<int32_t> expLut(1024u);
            AlignedBuffer<int8_t> outCausal(static_cast<size_t>(NQ * ADIM));
            AlignedBuffer<int8_t> outPaged(static_cast<size_t>(NQ * ADIM));

            for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int8_t>(((i * 9 + 3) % 31) - 15);
            for (size_t i = 0; i < k.size(); ++i)
            {
                k[i] = static_cast<int8_t>(((i * 7 + 5) % 29) - 14);
                v[i] = static_cast<int8_t>(((i * 11 + 1) % 27) - 13);
            }
            expLut[0] = 32768;
            for (int i = 1; i < 1024; ++i) expLut[static_cast<size_t>(i)] = static_cast<int32_t>(32768 / (1 + (i >> 3)));

            const Requant scoreRq = {2048, 12};
            const Requant attendRq = {1024, 15};

            CacheOps::cleanRange(q.data(), q.byteSize());
            CacheOps::cleanRange(k.data(), k.byteSize());
            CacheOps::cleanRange(v.data(), v.byteSize());
            CacheOps::cleanRange(expLut.data(), expLut.byteSize());
            if (!NPUDriver::dmaLoad(0u, q.data(), static_cast<uint16_t>(q.byteSize())).ok())
            {
                return fail("v8 ATTN_FLASH_MQ q dmaLoad failed");
            }

            // 3a. Contiguous Causal NQ=4
            NPUDriver::AttnFlashMqCmd cCmd = {};
            cCmd.qAct = 0u;
            cCmd.outAct = 0x10000u;
            cCmd.keysDdr = k.data();
            cCmd.valuesDdr = v.data();
            cCmd.expLutDdr = expLut.data();
            cCmd.blockLen = TOTAL_LEN;
            cCmd.numHeads = NUM_HEADS;
            cCmd.kvMul = KV_MUL;
            cCmd.headSize = HEAD_SIZE;
            cCmd.numQueries = NQ;
            cCmd.causalTail = true;
            cCmd.pagedMode = false;
            cCmd.firstBlock = true;
            cCmd.lastBlock = true;
            cCmd.scoreRq = scoreRq;
            cCmd.attendRq = attendRq;

            CacheOps::cleanRange(outCausal.data(), outCausal.byteSize());
            if (!NPUDriver::attnFlashMq(cCmd).ok() ||
                !NPUDriver::dmaStore(outCausal.data(), 0x10000u, static_cast<uint16_t>(outCausal.byteSize())).ok())
            {
                return fail("v8 ATTN_FLASH_MQ causal failed");
            }
            CacheOps::invalidateRange(outCausal.data(), outCausal.byteSize());

            // 3b. Paged KV (page_len=16, reversed page order!)
            AlignedBuffer<int8_t> kPages[NUM_PAGES];
            AlignedBuffer<int8_t> vPages[NUM_PAGES];
            AlignedBuffer<uint32_t> kTab(4u); // 16B aligned
            AlignedBuffer<uint32_t> vTab(4u);
            for (int p = 0; p < NUM_PAGES; ++p)
            {
                const int slot = NUM_PAGES - 1 - p;
                const size_t pBytes = static_cast<size_t>(PAGE_LEN * KV_DIM);
                kPages[slot].resize(pBytes);
                vPages[slot].resize(pBytes);
                const int rowOff = p * PAGE_LEN;
                const int copyRows = (TOTAL_LEN - rowOff < PAGE_LEN) ? (TOTAL_LEN - rowOff) : PAGE_LEN;
                memcpy(kPages[slot].data(), k.data() + static_cast<size_t>(rowOff * KV_DIM),
                       static_cast<size_t>(copyRows * KV_DIM));
                memcpy(vPages[slot].data(), v.data() + static_cast<size_t>(rowOff * KV_DIM),
                       static_cast<size_t>(copyRows * KV_DIM));
                CacheOps::cleanRange(kPages[slot].data(), pBytes);
                CacheOps::cleanRange(vPages[slot].data(), pBytes);
#if defined(__riscv)
                kTab[static_cast<size_t>(p)] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(kPages[slot].data()));
                vTab[static_cast<size_t>(p)] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(vPages[slot].data()));
#else
                kTab[static_cast<size_t>(p)] = NPUDriver::encodeHostPtr(kPages[slot].data());
                vTab[static_cast<size_t>(p)] = NPUDriver::encodeHostPtr(vPages[slot].data());
#endif
            }
            CacheOps::cleanRange(kTab.data(), 16u);
            CacheOps::cleanRange(vTab.data(), 16u);
            if (!NPUDriver::dmaLoad(0x2000u, kTab.data(), 16u).ok() ||
                !NPUDriver::dmaLoad(0x2100u, vTab.data(), 16u).ok())
            {
                return fail("v8 ATTN_FLASH_MQ page table dmaLoad failed");
            }

            NPUDriver::AttnFlashMqCmd pCmd = cCmd;
            pCmd.pagedMode = true;
            pCmd.pageLenCode = 0u; // 16
            pCmd.kPtabAct = 0x2000u;
            pCmd.vPtabAct = 0x2100u;
            pCmd.outAct = 0x11000u;

            CacheOps::cleanRange(outPaged.data(), outPaged.byteSize());
            if (!NPUDriver::attnFlashMq(pCmd).ok() ||
                !NPUDriver::dmaStore(outPaged.data(), 0x11000u, static_cast<uint16_t>(outPaged.byteSize())).ok())
            {
                return fail("v8 ATTN_FLASH_MQ paged failed");
            }
            CacheOps::invalidateRange(outPaged.data(), outPaged.byteSize());

            // Since TILE_LEN_MQ=16 divides page_len=16, contiguous and paged outputs MUST be bit-identical!
            if (memcmp(outCausal.data(), outPaged.data(), outCausal.byteSize()) != 0)
            {
                return fail("v8 ATTN_FLASH_MQ causal vs paged mismatch");
            }
        }
        return true;
    }

} // namespace

bool NPUSelfTest::run()
{
    NPUBackend npu;
    if (!testScalarAndDma() || !testLinearInt8(npu) || !testLinearInt4(npu) || !testAttentionGqa())
    {
        return false;
    }

    const bool v6 = NPUDriver::isV6();
    const bool v7 = NPUDriver::isV7();
    const bool v8 = NPUDriver::isV8();
    if (v6 && (!testV6Nvec8AndAsync(npu) || !testV6VecUnit(npu) || !testV6AttnFlash()))
    {
        return false;
    }
    if (v8 && !testV8Features())
    {
        return false;
    }

    printf("[NPU] self-test passed (%s, NVEC=%d, ACT=%d KiB)\n",
           v8 ? "v8" : (v7 ? "v7" : (v6 ? "v6" : "v5")), NPUDriver::maxVectors(), NPUDriver::actBytes() / 1024);
    return true;
}
