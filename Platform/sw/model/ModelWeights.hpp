#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "common/AlignedBuffer.hpp"
#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"

// ============================================================================
// QuantMatrix
// ============================================================================
// Weight matrix stored as NPU row records (tools/quantize_llama2.py).
// Row r starts at offset r * recordBytes (multiple of 16 bytes) and holds:
//   [int32 m, int32 s, 8 zero bytes]            row requantizer
//   [uint8 scale per 2^gshift weights, pad 16]  int4 only
//   [cols int8 | cols*3/4 int6 (pad 16) | cols/2 int4 (even index low nibble)]
struct QuantMatrix
{
    Span<const uint8_t> data;
    int rows;
    int cols;
    int wbits;  // 8, 6, or 4
    int gshift; // int4: log2 of weights per group scale (5..7)
    int recordBytes;

    Span<const uint8_t> record(int r) const
    {
        return this->data.subspan(static_cast<size_t>(r) * static_cast<size_t>(this->recordBytes),
                                  static_cast<size_t>(this->recordBytes));
    }

    Requant rowRequant(int r) const
    {
        Requant rq = {0, 0};
        memcpy(&rq, this->record(r).data(), sizeof(Requant));
        return rq;
    }

    int scaleBytes() const
    {
        return this->wbits == 4 ? (((this->cols >> this->gshift) + 15) & ~15) : 0;
    }

    int weightBytes() const
    {
        if (this->wbits == 6)
        {
            return ((this->cols * 6) / 8 + 15) & ~15;
        }
        return (this->cols * this->wbits) / 8;
    }

    Span<const uint8_t> rowScales(int r) const
    {
        return this->record(r).subspan(16u, static_cast<size_t>(this->scaleBytes()));
    }

    Span<const uint8_t> rowWeights(int r) const
    {
        const size_t offset = 16u + static_cast<size_t>(this->scaleBytes());
        return this->record(r).subspan(offset, static_cast<size_t>(this->weightBytes()));
    }
};

// ============================================================================
// NormWeights & SoftmaxTable
// ============================================================================
struct NormWeights
{
    Span<const Requant> rq;
};

struct SoftmaxTable
{
    Span<const int32_t> exp;
};

// ============================================================================
// LayerWeights
// ============================================================================
struct LayerWeights
{
    NormWeights rmsAtt;
    QuantMatrix wq;
    QuantMatrix wk;
    QuantMatrix wv;
    Requant ropeQ;
    Requant ropeK;
    Requant scoreRq;
    Requant attendRq;
    QuantMatrix wo;
    NormWeights rmsFfn;
    QuantMatrix w1;
    QuantMatrix w3;
    Span<const int16_t> silu;
    Requant swigluRq;
    QuantMatrix w2;
};

// ============================================================================
// ModelWeights
// ============================================================================
struct ModelWeights
{
    SoftmaxTable softmax;
    // Rows = seqLen, cols = headSize, stride = ropeStride (padded to 16 bytes).
    // Each row stores headSize/2 cos values followed by headSize/2 sin values (Q14).
    MatrixView<const int16_t> rope;
    // Rows = vocabSize, cols = dim.
    MatrixView<const int8_t> tokenTable;
    Span<const Requant> tokenRq;
    AlignedBuffer<LayerWeights> layers;
    NormWeights rmsFinal;
    QuantMatrix wcls;
};
