#include "kvcache/KVCache.hpp"

#include <string.h>

#include "hal/CacheOps.hpp"

bool KVCache::init(int layers, int maxLen, int dim)
{
    if (layers <= 0 || maxLen <= 0 || dim <= 0)
    {
        return false;
    }

    const size_t totalElements = static_cast<size_t>(layers) * static_cast<size_t>(maxLen) * static_cast<size_t>(dim);
    if (!this->keyBuf.resize(totalElements) || !this->valueBuf.resize(totalElements))
    {
        this->numLayers = 0;
        this->maxSeqLen = 0;
        this->kvDim = 0;
        this->seqLen = 0;
        return false;
    }

    this->numLayers = layers;
    this->maxSeqLen = maxLen;
    this->kvDim = dim;
    this->seqLen = 0;
    return true;
}

void KVCache::reset()
{
    this->seqLen = 0;
}

void KVCache::append(int layer, int pos, Span<const int8_t> k, Span<const int8_t> v)
{
    if (layer < 0 || layer >= this->numLayers || pos < 0 || pos >= this->maxSeqLen)
    {
        return;
    }

    const size_t copyBytes = static_cast<size_t>(this->kvDim);
    int8_t* keyDst = this->keyRow(layer, pos);
    int8_t* valDst = this->valRow(layer, pos);
    memcpy(keyDst, k.data(), copyBytes);
    memcpy(valDst, v.data(), copyBytes);
    CacheOps::cleanRange(keyDst, copyBytes);
    CacheOps::cleanRange(valDst, copyBytes);

    if (pos + 1 > this->seqLen)
    {
        this->seqLen = pos + 1;
    }
}

void KVCache::appendBatch(int layer, int startPos, MatrixView<const int8_t> kBatch, MatrixView<const int8_t> vBatch)
{
    if (layer < 0 || layer >= this->numLayers || startPos < 0)
    {
        return;
    }

    const int count = static_cast<int>(kBatch.rows());
    if (count <= 0 || startPos + count > this->maxSeqLen)
    {
        return;
    }

    const size_t copyBytes = static_cast<size_t>(this->kvDim);
    for (int t = 0; t < count; ++t)
    {
        const int pos = startPos + t;
        memcpy(this->keyRow(layer, pos), kBatch[static_cast<size_t>(t)].data(), copyBytes);
        memcpy(this->valRow(layer, pos), vBatch[static_cast<size_t>(t)].data(), copyBytes);
    }

    const size_t totalBytes = static_cast<size_t>(count) * copyBytes;
    CacheOps::cleanRange(this->keyRow(layer, startPos), totalBytes);
    CacheOps::cleanRange(this->valRow(layer, startPos), totalBytes);

    if (startPos + count > this->seqLen)
    {
        this->seqLen = startPos + count;
    }
}

void KVCache::advanceTo(int endPos)
{
    if (endPos > this->seqLen && endPos <= this->maxSeqLen)
    {
        this->seqLen = endPos;
    }
}

int8_t* KVCache::keyRow(int layer, int pos)
{
    return this->keyBuf.data() + this->rowOffset(layer, pos);
}

int8_t* KVCache::valRow(int layer, int pos)
{
    return this->valueBuf.data() + this->rowOffset(layer, pos);
}

const int8_t* KVCache::keyRow(int layer, int pos) const
{
    return this->keyBuf.data() + this->rowOffset(layer, pos);
}

const int8_t* KVCache::valRow(int layer, int pos) const
{
    return this->valueBuf.data() + this->rowOffset(layer, pos);
}

MatrixView<int8_t> KVCache::keysSlice(int layer, int startPos, size_t count)
{
    return MatrixView<int8_t>(this->keyRow(layer, startPos), count, static_cast<size_t>(this->kvDim));
}

MatrixView<int8_t> KVCache::valuesSlice(int layer, int startPos, size_t count)
{
    return MatrixView<int8_t>(this->valRow(layer, startPos), count, static_cast<size_t>(this->kvDim));
}

MatrixView<const int8_t> KVCache::keys(int layer) const
{
    return MatrixView<const int8_t>(this->keyRow(layer, 0), static_cast<size_t>(this->maxSeqLen),
                                    static_cast<size_t>(this->kvDim));
}

MatrixView<const int8_t> KVCache::values(int layer) const
{
    return MatrixView<const int8_t>(this->valRow(layer, 0), static_cast<size_t>(this->maxSeqLen),
                                    static_cast<size_t>(this->kvDim));
}
