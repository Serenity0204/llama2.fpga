#include "kvcache/ContiguousKVCache.hpp"

#include <string.h>

#include "hal/CacheOps.hpp"

ContiguousKVCache::ContiguousKVCache()
    : numLayers(0), maxSeqLen(0), kvDim(0), activeSeqId(-1), allocatedLen(0), seqLen(0), allocated(false)
{
}

ContiguousKVCache::ContiguousKVCache(int layers, int maxLen, int dim)
    : numLayers(0), maxSeqLen(0), kvDim(0), activeSeqId(-1), allocatedLen(0), seqLen(0), allocated(false)
{
    this->configure(layers, maxLen, dim);
}

bool ContiguousKVCache::configure(int layers, int maxLen, int dim)
{
    if (layers <= 0 || maxLen <= 0 || dim <= 0)
    {
        return false;
    }

    const size_t totalElements =
        static_cast<size_t>(layers) * static_cast<size_t>(maxLen) * static_cast<size_t>(dim);
    if (!this->keyBuf.resize(totalElements) || !this->valueBuf.resize(totalElements))
    {
        this->numLayers = 0;
        this->maxSeqLen = 0;
        this->kvDim = 0;
        this->allocated = false;
        return false;
    }

    this->numLayers = layers;
    this->maxSeqLen = maxLen;
    this->kvDim = dim;
    this->activeSeqId = -1;
    this->allocatedLen = 0;
    this->seqLen = 0;
    this->allocated = false;
    return true;
}

bool ContiguousKVCache::isActive(int seqId) const
{
    return this->allocated && this->activeSeqId == seqId;
}

MatrixView<int8_t> ContiguousKVCache::layerKeys(int layer)
{
    const size_t totalRows = static_cast<size_t>(this->numLayers) * static_cast<size_t>(this->maxSeqLen);
    return this->keyBuf.asMatrix(totalRows, static_cast<size_t>(this->kvDim))
        .subRows(static_cast<size_t>(layer) * static_cast<size_t>(this->maxSeqLen),
                 static_cast<size_t>(this->maxSeqLen));
}

MatrixView<const int8_t> ContiguousKVCache::layerKeys(int layer) const
{
    const size_t totalRows = static_cast<size_t>(this->numLayers) * static_cast<size_t>(this->maxSeqLen);
    return this->keyBuf.asMatrix(totalRows, static_cast<size_t>(this->kvDim))
        .subRows(static_cast<size_t>(layer) * static_cast<size_t>(this->maxSeqLen),
                 static_cast<size_t>(this->maxSeqLen));
}

MatrixView<int8_t> ContiguousKVCache::layerValues(int layer)
{
    const size_t totalRows = static_cast<size_t>(this->numLayers) * static_cast<size_t>(this->maxSeqLen);
    return this->valueBuf.asMatrix(totalRows, static_cast<size_t>(this->kvDim))
        .subRows(static_cast<size_t>(layer) * static_cast<size_t>(this->maxSeqLen),
                 static_cast<size_t>(this->maxSeqLen));
}

MatrixView<const int8_t> ContiguousKVCache::layerValues(int layer) const
{
    const size_t totalRows = static_cast<size_t>(this->numLayers) * static_cast<size_t>(this->maxSeqLen);
    return this->valueBuf.asMatrix(totalRows, static_cast<size_t>(this->kvDim))
        .subRows(static_cast<size_t>(layer) * static_cast<size_t>(this->maxSeqLen),
                 static_cast<size_t>(this->maxSeqLen));
}

bool ContiguousKVCache::allocate(int seqId, int maxLen)
{
    if (this->keyBuf.empty() || this->valueBuf.empty())
    {
        return false;
    }
    if (this->allocated || maxLen <= 0 || maxLen > this->maxSeqLen)
    {
        return false;
    }

    this->activeSeqId = seqId;
    this->allocatedLen = maxLen;
    this->seqLen = 0;
    this->allocated = true;
    return true;
}

void ContiguousKVCache::free(int seqId)
{
    if (!this->isActive(seqId))
    {
        return;
    }

    this->activeSeqId = -1;
    this->allocatedLen = 0;
    this->seqLen = 0;
    this->allocated = false;
}

void ContiguousKVCache::append(int seqId, int layer, int pos, Span<const int8_t> k, Span<const int8_t> v)
{
    if (!this->isActive(seqId) || layer < 0 || layer >= this->numLayers || pos < 0 || pos >= this->allocatedLen)
    {
        return;
    }

    const size_t copyBytes = static_cast<size_t>(this->kvDim);
    int8_t* keyDst = this->layerKeys(layer)[static_cast<size_t>(pos)].data();
    int8_t* valDst = this->layerValues(layer)[static_cast<size_t>(pos)].data();
    memcpy(keyDst, k.data(), copyBytes);
    memcpy(valDst, v.data(), copyBytes);
    CacheOps::cleanRange(keyDst, copyBytes);
    CacheOps::cleanRange(valDst, copyBytes);

    if (pos + 1 > this->seqLen)
    {
        this->seqLen = pos + 1;
    }
}

void ContiguousKVCache::appendBatch(int seqId, int layer, int startPos, MatrixView<const int8_t> kBatch,
                                    MatrixView<const int8_t> vBatch)
{
    if (!this->isActive(seqId) || layer < 0 || layer >= this->numLayers || startPos < 0)
    {
        return;
    }

    const int count = static_cast<int>(kBatch.rows());
    if (count <= 0 || startPos + count > this->allocatedLen)
    {
        return;
    }

    MatrixView<int8_t> keys = this->layerKeys(layer);
    MatrixView<int8_t> values = this->layerValues(layer);
    const size_t copyBytes = static_cast<size_t>(this->kvDim);

    for (int t = 0; t < count; ++t)
    {
        const size_t dstRow = static_cast<size_t>(startPos + t);
        memcpy(keys[dstRow].data(), kBatch[static_cast<size_t>(t)].data(), copyBytes);
        memcpy(values[dstRow].data(), vBatch[static_cast<size_t>(t)].data(), copyBytes);
    }

    const size_t totalBytes = static_cast<size_t>(count) * copyBytes;
    CacheOps::cleanRange(keys[static_cast<size_t>(startPos)].data(), totalBytes);
    CacheOps::cleanRange(values[static_cast<size_t>(startPos)].data(), totalBytes);

    if (startPos + count > this->seqLen)
    {
        this->seqLen = startPos + count;
    }
}

bool ContiguousKVCache::directAppendPtrs(int seqId, int layer, int pos, int8_t** kOut, int8_t** vOut)
{
    if (!this->isActive(seqId) || layer < 0 || layer >= this->numLayers || pos < 0 || pos >= this->allocatedLen ||
        kOut == nullptr || vOut == nullptr)
    {
        return false;
    }

    *kOut = this->layerKeys(layer)[static_cast<size_t>(pos)].data();
    *vOut = this->layerValues(layer)[static_cast<size_t>(pos)].data();

    if (pos + 1 > this->seqLen)
    {
        this->seqLen = pos + 1;
    }
    return true;
}

void ContiguousKVCache::visitBlocks(int seqId, int layer, int posCount, KVBlockVisitor visitor, void* userData) const
{
    if (!this->isActive(seqId) || layer < 0 || layer >= this->numLayers || visitor == nullptr || posCount <= 0)
    {
        return;
    }

    const int clampedCount = posCount <= this->allocatedLen ? posCount : this->allocatedLen;
    const KVBlock block = {
        this->layerKeys(layer).subRows(0u, static_cast<size_t>(clampedCount)),
        this->layerValues(layer).subRows(0u, static_cast<size_t>(clampedCount)),
        0,
    };
    visitor(block, userData);
}

void ContiguousKVCache::rollback(int seqId, int newLen)
{
    if (!this->isActive(seqId) || newLen < 0 || newLen >= this->seqLen)
    {
        return;
    }

    this->seqLen = newLen;
}

int ContiguousKVCache::getLength(int seqId) const
{
    return this->isActive(seqId) ? this->seqLen : 0;
}

int ContiguousKVCache::getKvDim() const
{
    return this->kvDim;
}

int ContiguousKVCache::getNumLayers() const
{
    return this->numLayers;
}

int ContiguousKVCache::getMaxSeqLen() const
{
    return this->maxSeqLen;
}

MatrixView<int8_t> ContiguousKVCache::getRawKeys(int layer)
{
    return this->layerKeys(layer);
}

MatrixView<const int8_t> ContiguousKVCache::getRawKeys(int layer) const
{
    return this->layerKeys(layer);
}

MatrixView<int8_t> ContiguousKVCache::getRawValues(int layer)
{
    return this->layerValues(layer);
}

MatrixView<const int8_t> ContiguousKVCache::getRawValues(int layer) const
{
    return this->layerValues(layer);
}
