#include "engine/FlashAttention.hpp"

#include <string.h>

#include "common/Types.hpp"
#include "hal/CacheOps.hpp"
#include "hal/NPUDriver.hpp"
#include "profiling/ScopedProfile.hpp"

namespace
{

    constexpr int MAX_ATTN_HEADS = 16;
    constexpr int MAX_ATTN_HEAD_SIZE = 128;
    constexpr int MAX_ATTN_DIM = 1024;
    constexpr int MAX_MQ_QUERIES = 8;

    bool isAligned16(const void* ptr)
    {
        return (reinterpret_cast<uintptr_t>(ptr) & (DMA_ALIGNMENT - 1u)) == 0u;
    }

    int64_t signExtend40(int64_t v)
    {
        const uint64_t u = static_cast<uint64_t>(v) & 0xFFFFFFFFFFull;
        return (u & (1ull << 39u)) != 0ull ? static_cast<int64_t>(u | 0xFFFFFF0000000000ull) : static_cast<int64_t>(u);
    }

    uint16_t expLookup(const int32_t* expPtr, int32_t tableSize, int32_t idx)
    {
        if (idx < 0)
        {
            idx = 0;
        }
        return (idx < tableSize) ? static_cast<uint16_t>(static_cast<uint32_t>(expPtr[idx]) & 0xFFFFu) : 0u;
    }

    int32_t dotInt8(Span<const int8_t> a, Span<const int8_t> b)
    {
        int32_t sum = 0;
        for (size_t k = 0; k < a.size(); ++k)
        {
            sum += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
        }
        return sum;
    }

} // namespace

bool FlashAttention::init(int numHeads, int seqLen, int dim, bool npuEnabled)
{
    if (numHeads <= 0 || seqLen <= 0 || dim <= 0)
    {
        return false;
    }

    if (!this->accBuf.resize(static_cast<size_t>(dim)) || !this->qBuf.resize(static_cast<size_t>(dim)))
    {
        this->maxHeads = 0;
        this->maxSeqLen = 0;
        this->maxDim = 0;
        this->useNpu = false;
        return false;
    }

    this->maxHeads = numHeads;
    this->maxSeqLen = seqLen;
    this->maxDim = dim;
    this->useNpu = npuEnabled;
    return true;
}

bool FlashAttention::canAccelerateFlash(const AttentionParams& params, int numPositions) const
{
    if (numPositions <= 0 || numPositions > this->maxSeqLen)
    {
        return false;
    }
    if (params.numHeads < 1 || params.numHeads > MAX_ATTN_HEADS || params.numHeads > this->maxHeads)
    {
        return false;
    }
    if (params.numKvHeads < 1 || (params.numHeads % params.numKvHeads) != 0)
    {
        return false;
    }
    const int kvMul = params.numHeads / params.numKvHeads;
    if (kvMul < 1 || kvMul > MAX_ATTN_HEADS)
    {
        return false;
    }
    if (params.headSize < 8 || params.headSize > MAX_ATTN_HEAD_SIZE || (params.headSize % 8) != 0)
    {
        return false;
    }
    const int dim = params.numHeads * params.headSize;
    const int kvDim = params.numKvHeads * params.headSize;
    if (dim <= 0 || dim > MAX_ATTN_DIM || dim > this->maxDim)
    {
        return false;
    }
    if (kvDim <= 0 || kvDim > MAX_ATTN_DIM || (kvDim % 16) != 0)
    {
        return false;
    }
    if (params.softmaxTable.exp.size() != 1024u || !isAligned16(params.softmaxTable.exp.data()))
    {
        return false;
    }
    return params.scoreRq.s >= 1 && params.scoreRq.s <= 62 && params.attendRq.s >= 1 && params.attendRq.s <= 62;
}

bool FlashAttention::decodeResident(uint32_t qAct, uint32_t outAct, const KVCache& kvCache, int layer, int pos,
                                    const AttentionParams& params)
{
    const int totalPos = pos + 1;
    if (!this->canAccelerateFlash(params, totalPos))
    {
        return false;
    }

    const int kvMul = params.numHeads / params.numKvHeads;
    const size_t kvDim = static_cast<size_t>(params.numKvHeads * params.headSize);
    const int8_t* keysBase = kvCache.keyRow(layer, 0);
    const int8_t* valsBase = kvCache.valRow(layer, 0);
    if (!isAligned16(keysBase) || !isAligned16(valsBase) || (qAct & 0xFu) != 0u || (outAct & 0xFu) != 0u)
    {
        return false;
    }

    // 1. Load Q from act_sram, cache exp_lut, zero online-softmax state (m, l, acc).
    NPUDriver::AttnTileInitCmd initCmd = {qAct, params.softmaxTable.exp.data(), params.numHeads, kvMul, params.headSize,
                                          1};
    bool ok = NPUDriver::attnTileInitAsync(initCmd).ok();

    // 2. Single-query FlashAttention outer loop (TILE_K = 64).
    for (int tileStart = 0; ok && tileStart < totalPos; tileStart += TILE_K)
    {
        const int tileLen = (totalPos - tileStart < TILE_K) ? (totalPos - tileStart) : TILE_K;
        const int8_t* kTile = keysBase + static_cast<size_t>(tileStart) * kvDim;
        const int8_t* vTile = valsBase + static_cast<size_t>(tileStart) * kvDim;

        // S = Q * K_tile^T
        NPUDriver::AttnTileScoreCmd scoreCmd = {kTile, tileLen, false, 0, true, true};
        ok = ok && NPUDriver::attnTileScoreAsync(scoreCmd).ok();

        // Online softmax + 4-lane DSP rescale: m_new, alpha, acc *= alpha, P = exp(m_new - S), l = l*alpha + sum(P)
        NPUDriver::AttnTileSoftmaxCmd smCmd = {tileLen, params.scoreRq, false, 0, true};
        ok = ok && NPUDriver::attnTileSoftmaxAsync(smCmd).ok();

        // acc += P * V_tile
        NPUDriver::AttnTileValueCmd valCmd = {vTile, tileLen};
        ok = ok && NPUDriver::attnTileValueAsync(valCmd).ok();
    }

    // 3. Finalize: out = sat8(requant(acc / l, attendRq)) -> act_sram[outAct].
    NPUDriver::AttnTileFinalizeCmd finCmd = {outAct, params.attendRq};
    return ok && NPUDriver::attnTileFinalizeAsync(finCmd).ok();
}

bool FlashAttention::prefillResident(uint32_t qAct, uint32_t outAct, const KVCache& kvCache, int layer, int startPos,
                                     int numTokens, const AttentionParams& params)
{
    if (numTokens == 1)
    {
        return this->decodeResident(qAct, outAct, kvCache, layer, startPos, params);
    }

    const int totalPos = startPos + numTokens;
    if (numTokens < 2 || numTokens > MAX_MQ_QUERIES || !this->canAccelerateFlash(params, totalPos))
    {
        return false;
    }

    const int kvMul = params.numHeads / params.numKvHeads;
    const size_t kvDim = static_cast<size_t>(params.numKvHeads * params.headSize);
    const int8_t* keysBase = kvCache.keyRow(layer, 0);
    const int8_t* valsBase = kvCache.valRow(layer, 0);
    if (!isAligned16(keysBase) || !isAligned16(valsBase) || (qAct & 0xFu) != 0u || (outAct & 0xFu) != 0u)
    {
        return false;
    }

    const int causalStart = totalPos - numTokens;

    // 1. Load Q[0..NQ-1] from act_sram, cache exp_lut, zero online-softmax state.
    NPUDriver::AttnTileInitCmd initCmd = {qAct, params.softmaxTable.exp.data(), params.numHeads, kvMul, params.headSize,
                                          numTokens};
    bool ok = NPUDriver::attnTileInitAsync(initCmd).ok();

    // 2. Causal MQ FlashAttention loop using 64-row macro-tiles for GEMM == GEMV bit-exactness.
    for (int macroStart = 0; ok && macroStart < totalPos; macroStart += TILE_K)
    {
        const int macroLen = (totalPos - macroStart < TILE_K) ? (totalPos - macroStart) : TILE_K;

        if (macroLen <= MQ_SUB_TILE)
        {
            // Single sub-tile macro: 1x K read, 1x V read.
            const bool tileCausal = (macroStart + macroLen > causalStart);
            const int16_t causalOff = static_cast<int16_t>(causalStart - macroStart);
            const int8_t* kSub = keysBase + static_cast<size_t>(macroStart) * kvDim;
            const int8_t* vSub = valsBase + static_cast<size_t>(macroStart) * kvDim;

            NPUDriver::AttnTileScoreCmd scoreCmd = {kSub, macroLen, tileCausal, causalOff, true, true};
            NPUDriver::AttnTileSoftmaxCmd smCmd = {macroLen, params.scoreRq, tileCausal, causalOff, true};
            NPUDriver::AttnTileValueCmd valCmd = {vSub, macroLen};
            ok = ok && NPUDriver::attnTileScoreAsync(scoreCmd).ok() && NPUDriver::attnTileSoftmaxAsync(smCmd).ok() &&
                 NPUDriver::attnTileValueAsync(valCmd).ok();
        }
        else
        {
            // Multi sub-tile macro: pass 1 computes 64-row macro max, pass 2 rescales once on sub 0.
            for (int sub = 0; ok && sub < macroLen; sub += MQ_SUB_TILE)
            {
                const int subLen = (macroLen - sub < MQ_SUB_TILE) ? (macroLen - sub) : MQ_SUB_TILE;
                const int subStart = macroStart + sub;
                const bool tileCausal = (subStart + subLen > causalStart);
                const int16_t causalOff = static_cast<int16_t>(causalStart - subStart);
                const int8_t* kSub = keysBase + static_cast<size_t>(subStart) * kvDim;

                NPUDriver::AttnTileScoreCmd maxCmd = {kSub, subLen, tileCausal, causalOff, true, (sub == 0)};
                ok = ok && NPUDriver::attnTileScoreAsync(maxCmd).ok();
            }

            for (int sub = 0; ok && sub < macroLen; sub += MQ_SUB_TILE)
            {
                const int subLen = (macroLen - sub < MQ_SUB_TILE) ? (macroLen - sub) : MQ_SUB_TILE;
                const int subStart = macroStart + sub;
                const bool tileCausal = (subStart + subLen > causalStart);
                const int16_t causalOff = static_cast<int16_t>(causalStart - subStart);
                const int8_t* kSub = keysBase + static_cast<size_t>(subStart) * kvDim;
                const int8_t* vSub = valsBase + static_cast<size_t>(subStart) * kvDim;

                NPUDriver::AttnTileScoreCmd scoreCmd = {kSub, subLen, tileCausal, causalOff, false, false};
                NPUDriver::AttnTileSoftmaxCmd smCmd = {subLen, params.scoreRq, tileCausal, causalOff, (sub == 0)};
                NPUDriver::AttnTileValueCmd valCmd = {vSub, subLen};
                ok = ok && NPUDriver::attnTileScoreAsync(scoreCmd).ok() && NPUDriver::attnTileSoftmaxAsync(smCmd).ok() &&
                     NPUDriver::attnTileValueAsync(valCmd).ok();
            }
        }
    }

    // 3. Finalize Q[0..NQ-1] -> act_sram[outAct].
    NPUDriver::AttnTileFinalizeCmd finCmd = {outAct, params.attendRq};
    return ok && NPUDriver::attnTileFinalizeAsync(finCmd).ok();
}

bool FlashAttention::tryDecodeNpu(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos,
                                  const AttentionParams& params, Span<int8_t> out)
{
    const int totalPos = pos + 1;
    if (!this->canAccelerateFlash(params, totalPos))
    {
        return false;
    }

    const size_t dim = static_cast<size_t>(params.numHeads * params.headSize);
    const size_t kvDim = static_cast<size_t>(params.numKvHeads * params.headSize);
    const MatrixView<const int8_t> keys = kvCache.keys(layer);
    const MatrixView<const int8_t> values = kvCache.values(layer);
    if (keys.stride() != kvDim || values.stride() != kvDim || !isAligned16(keys.data()) || !isAligned16(values.data()))
    {
        return false;
    }

    const void* qPtr = q.data();
    if (!isAligned16(qPtr))
    {
        memcpy(this->qBuf.data(), q.data(), dim);
        qPtr = this->qBuf.data();
    }
    int8_t* outDst = out.data();
    int8_t* dmaDst = isAligned16(outDst) ? outDst : this->qBuf.data();

    ScopedProfile profile(ProfileOp::AttnScores);
    CacheOps::cleanRange(qPtr, dim);
    if (!NPUDriver::dmaLoad(0u, qPtr, static_cast<uint16_t>(dim)).ok())
    {
        return false;
    }

    const uint32_t outAct = static_cast<uint32_t>(dim);
    if (!this->decodeResident(0u, outAct, kvCache, layer, pos, params) || !NPUDriver::wait().ok())
    {
        return false;
    }

    CacheOps::cleanRange(dmaDst, dim);
    if (!NPUDriver::dmaStore(dmaDst, outAct, static_cast<uint16_t>(dim)).ok())
    {
        return false;
    }
    CacheOps::invalidateRange(dmaDst, dim);
    if (dmaDst != outDst)
    {
        memcpy(outDst, dmaDst, dim);
    }
    return true;
}

bool FlashAttention::tryPrefillNpu(MatrixView<const int8_t> qBatch, const KVCache& kvCache, int layer, int startPos,
                                   const AttentionParams& params, MatrixView<int8_t> outBatch)
{
    const int numTokens = static_cast<int>(qBatch.rows());
    const int totalPos = startPos + numTokens;
    const size_t dim = static_cast<size_t>(params.numHeads * params.headSize);
    const size_t kvDim = static_cast<size_t>(params.numKvHeads * params.headSize);
    const size_t batchBytes = static_cast<size_t>(numTokens) * dim;

    if (numTokens < 2 || numTokens > MAX_MQ_QUERIES || !this->canAccelerateFlash(params, totalPos) ||
        (dim % 16u) != 0u || (2u * batchBytes > static_cast<size_t>(NPUDriver::actBytes())))
    {
        return false;
    }

    const MatrixView<const int8_t> keys = kvCache.keys(layer);
    const MatrixView<const int8_t> values = kvCache.values(layer);
    if (keys.stride() != kvDim || values.stride() != kvDim || !isAligned16(keys.data()) || !isAligned16(values.data()))
    {
        return false;
    }

    const uint32_t qAct = 0u;
    const uint32_t outAct = static_cast<uint32_t>(batchBytes);

    ScopedProfile profile(ProfileOp::AttnScores);
    for (int t = 0; t < numTokens; ++t)
    {
        const void* qPtr = qBatch[static_cast<size_t>(t)].data();
        if (!isAligned16(qPtr))
        {
            memcpy(this->qBuf.data(), qPtr, dim);
            qPtr = this->qBuf.data();
        }
        CacheOps::cleanRange(qPtr, dim);
        if (!NPUDriver::dmaLoad(qAct + static_cast<uint32_t>(static_cast<size_t>(t) * dim), qPtr,
                                static_cast<uint16_t>(dim))
                 .ok())
        {
            return false;
        }
    }

    if (!this->prefillResident(qAct, outAct, kvCache, layer, startPos, numTokens, params) || !NPUDriver::wait().ok())
    {
        return false;
    }

    for (int t = 0; t < numTokens; ++t)
    {
        int8_t* outDst = outBatch[static_cast<size_t>(t)].data();
        int8_t* dmaDst = isAligned16(outDst) ? outDst : this->qBuf.data();
        CacheOps::cleanRange(dmaDst, dim);
        if (!NPUDriver::dmaStore(dmaDst, outAct + static_cast<uint32_t>(static_cast<size_t>(t) * dim),
                                 static_cast<uint16_t>(dim))
                 .ok())
        {
            return false;
        }
        CacheOps::invalidateRange(dmaDst, dim);
        if (dmaDst != outDst)
        {
            memcpy(outDst, dmaDst, dim);
        }
    }
    return true;
}

void FlashAttention::decodeCpu(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos,
                               const AttentionParams& params, Span<int8_t> out)
{
    const int numPositions = pos + 1;
    const int numHeads = params.numHeads;
    const int kvGroupSize = numHeads / params.numKvHeads;
    const size_t headDim = static_cast<size_t>(params.headSize);
    const size_t dim = static_cast<size_t>(numHeads) * headDim;

    if (numPositions <= 0 || numPositions > this->maxSeqLen || numHeads > this->maxHeads || numHeads > MAX_ATTN_HEADS ||
        static_cast<int>(dim) > this->maxDim)
    {
        return;
    }

    const MatrixView<const int8_t> keys = kvCache.keys(layer);
    const MatrixView<const int8_t> values = kvCache.values(layer);
    const int32_t* expPtr = params.softmaxTable.exp.data();
    const int32_t tableSize = static_cast<int32_t>(params.softmaxTable.exp.size());

    int64_t* acc = this->accBuf.data();
    memset(acc, 0, dim * sizeof(int64_t));

    int32_t mReg[MAX_ATTN_HEADS] = {};
    bool mValid[MAX_ATTN_HEADS] = {};
    uint32_t lReg[MAX_ATTN_HEADS] = {};
    int32_t scoreTile[TILE_K * MAX_ATTN_HEADS];
    uint16_t pTile[TILE_K * MAX_ATTN_HEADS];

    ScopedProfile profile(ProfileOp::AttnScores);
    for (int tileStart = 0; tileStart < numPositions; tileStart += TILE_K)
    {
        const int tileLen = (numPositions - tileStart < TILE_K) ? (numPositions - tileStart) : TILE_K;
        int32_t tileMax[MAX_ATTN_HEADS] = {};

        // Step 1: Tile K dot products and per-head max.
        for (int t = 0; t < tileLen; ++t)
        {
            const Span<const int8_t> kRow = keys[static_cast<size_t>(tileStart + t)];
            for (int h = 0; h < numHeads; ++h)
            {
                const Span<const int8_t> qHead = q.subspan(static_cast<size_t>(h) * headDim, headDim);
                const Span<const int8_t> kHead = kRow.subspan(static_cast<size_t>(h / kvGroupSize) * headDim, headDim);
                const int32_t sum = dotInt8(qHead, kHead);
                scoreTile[t * MAX_ATTN_HEADS + h] = sum;
                if (t == 0 || sum > tileMax[h])
                {
                    tileMax[h] = sum;
                }
            }
        }

        // Step 2: Online max update and 40-bit accumulator rescale.
        for (int h = 0; h < numHeads; ++h)
        {
            if (!mValid[h])
            {
                mReg[h] = tileMax[h];
                mValid[h] = true;
            }
            else if (tileMax[h] > mReg[h])
            {
                const int32_t idx = requantize(tileMax[h] - mReg[h], params.scoreRq);
                const uint16_t alpha = expLookup(expPtr, tableSize, idx);
                lReg[h] = static_cast<uint32_t>(
                    (static_cast<uint64_t>(lReg[h]) * static_cast<uint64_t>(alpha) + 16384ull) >> 15u);
                int64_t* accHead = acc + static_cast<size_t>(h) * headDim;
                for (size_t d = 0; d < headDim; ++d)
                {
                    accHead[d] = signExtend40((accHead[d] * static_cast<int64_t>(alpha) + 16384ll) >> 15);
                }
                mReg[h] = tileMax[h];
            }
        }

        // Step 3: P = exp(m_new - S) and denominator update.
        for (int t = 0; t < tileLen; ++t)
        {
            for (int h = 0; h < numHeads; ++h)
            {
                const int32_t diff = mReg[h] - scoreTile[t * MAX_ATTN_HEADS + h];
                const uint16_t p = expLookup(expPtr, tableSize, requantize(diff, params.scoreRq));
                pTile[t * MAX_ATTN_HEADS + h] = p;
                lReg[h] += static_cast<uint32_t>(p);
            }
        }

        // Step 4: Accumulate O += P * V.
        for (int t = 0; t < tileLen; ++t)
        {
            const Span<const int8_t> vRow = values[static_cast<size_t>(tileStart + t)];
            for (int h = 0; h < numHeads; ++h)
            {
                const int64_t p = static_cast<int64_t>(pTile[t * MAX_ATTN_HEADS + h]);
                const Span<const int8_t> vHead = vRow.subspan(static_cast<size_t>(h / kvGroupSize) * headDim, headDim);
                int64_t* accHead = acc + static_cast<size_t>(h) * headDim;
                for (size_t d = 0; d < headDim; ++d)
                {
                    accHead[d] = signExtend40(accHead[d] + p * static_cast<int64_t>(vHead[d]));
                }
            }
        }
    }

    // Step 5: Normalize and requantize (matches hardware divider inv_l = 2^47 / l).
    for (int h = 0; h < numHeads; ++h)
    {
        const uint64_t invL = (lReg[h] > 0u) ? ((uint64_t{1} << 47u) / static_cast<uint64_t>(lReg[h])) : 0ull;
        const int64_t* accHead = acc + static_cast<size_t>(h) * headDim;
        int8_t* outHead = out.data() + static_cast<size_t>(h) * headDim;
        for (size_t d = 0; d < headDim; ++d)
        {
            const uint64_t prodU = static_cast<uint64_t>(accHead[d]) * invL;
            const int32_t norm32 = static_cast<int32_t>((static_cast<int64_t>(prodU) + (int64_t{1} << 31)) >> 32);
            outHead[d] = sat8(requantize(norm32, params.attendRq));
        }
    }
}

void FlashAttention::decode(Span<const int8_t> q, const KVCache& kvCache, int layer, int pos,
                            const AttentionParams& params, Span<int8_t> out)
{
    if (this->useNpu && this->tryDecodeNpu(q, kvCache, layer, pos, params, out))
    {
        return;
    }
    this->decodeCpu(q, kvCache, layer, pos, params, out);
}

void FlashAttention::prefill(MatrixView<const int8_t> qBatch, const KVCache& kvCache, int layer, int startPos,
                             const AttentionParams& params, MatrixView<int8_t> outBatch)
{
    if (this->useNpu && this->tryPrefillNpu(qBatch, kvCache, layer, startPos, params, outBatch))
    {
        return;
    }
    const size_t numTokens = qBatch.rows();
    for (size_t t = 0; t < numTokens; ++t)
    {
        this->decode(qBatch[t], kvCache, layer, startPos + static_cast<int>(t), params, outBatch[t]);
    }
}
