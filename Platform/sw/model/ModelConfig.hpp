#pragma once

#include <stdint.h>

#include "common/Types.hpp"

// ============================================================================
// ModelConfig
// ============================================================================
// Architectural hyperparameters loaded from an LQI8 v4/v5 model asset.
struct ModelConfig
{
    int dim;
    int hiddenDim;
    int numLayers;
    int numHeads;
    int numKvHeads;
    int vocabSize;
    int seqLen;
    int bosTokenId = TOKEN_BOS;
    int eosTokenId = TOKEN_EOS;
    int altEosTokenId = -1;
    bool highDynamicRange = false;
    int32_t normEps;

    int headSize() const { return this->dim / this->numHeads; }
    int kvDim() const { return this->headSize() * this->numKvHeads; }
    int kvGroupSize() const { return this->numHeads / this->numKvHeads; }
    int paddedHiddenDim() const { return (this->hiddenDim + 31) & ~31; }
};
