#include "backend/npu/NPUSelfTest.hpp"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "backend/cpu/CPUGemm.hpp"
#include "backend/cpu/CPUGemv.hpp"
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

} // namespace

bool NPUSelfTest::run()
{
    NPUBackend npu;
    if (!testScalarAndDma() || !testLinearInt8(npu) || !testLinearInt4(npu) || !testAttentionGqa())
    {
        return false;
    }

    printf("[NPU] self-test passed (v5, NVEC=%d, ACT=%d KiB)\n", NPUDriver::maxVectors(), NPUDriver::actBytes() / 1024);
    return true;
}
