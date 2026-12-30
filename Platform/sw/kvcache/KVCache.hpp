#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"

// Single-sequence contiguous KV cache laid out as [numLayers][maxSeqLen][kvDim].
class KVCache
{
public:
    KVCache() = default;

    bool init(int numLayers, int maxSeqLen, int kvDim);
    void reset();

    void append(int layer, int pos, Span<const int8_t> k, Span<const int8_t> v);
    void appendBatch(int layer, int startPos, MatrixView<const int8_t> kBatch, MatrixView<const int8_t> vBatch);
    void advanceTo(int endPos);

    int8_t* keyRow(int layer, int pos);
    int8_t* valRow(int layer, int pos);
    const int8_t* keyRow(int layer, int pos) const;
    const int8_t* valRow(int layer, int pos) const;

    MatrixView<int8_t> keysSlice(int layer, int startPos, size_t count);
    MatrixView<int8_t> valuesSlice(int layer, int startPos, size_t count);
    MatrixView<const int8_t> keys(int layer) const;
    MatrixView<const int8_t> values(int layer) const;

    int getNumLayers() const { return this->numLayers; }
    int getMaxSeqLen() const { return this->maxSeqLen; }
    int getKvDim() const { return this->kvDim; }
    int getLength() const { return this->seqLen; }

private:
    size_t rowOffset(int layer, int pos) const
    {
        return (static_cast<size_t>(layer) * static_cast<size_t>(this->maxSeqLen) + static_cast<size_t>(pos)) *
               static_cast<size_t>(this->kvDim);
    }

    AlignedBuffer<int8_t> keyBuf;
    AlignedBuffer<int8_t> valueBuf;
    int numLayers = 0;
    int maxSeqLen = 0;
    int kvDim = 0;
    int seqLen = 0;
};
