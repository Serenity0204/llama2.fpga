#ifndef PLATFORM_SW_LLAMA2_OPS_H_
#define PLATFORM_SW_LLAMA2_OPS_H_

#include "llama2/model.h"

void embedding(const Config& c, const Weights& w, int token, RunState& s);

void qkv_projection(const Config& c, const LayerWeights& lw, RunState& s);

void rope_angles(const Config& c, int pos, RunState& s);
void rope(const Config& c, RunState& s);

void kv_cache_store(const Config& c, RunState& s, int layer, int pos);

void attention(const Config& c, RunState& s, int layer, int pos);

void output_projection(const Config& c, const LayerWeights& lw, RunState& s);

void ffn(const Config& c, const LayerWeights& lw, RunState& s);

void classifier(const Config& c, const Weights& w, RunState& s);

#endif
