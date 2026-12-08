#ifndef PLATFORM_SW_LLAMA2_MODEL_H_
#define PLATFORM_SW_LLAMA2_MODEL_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "llama2/kernels.h"

constexpr int kBos = 1;
constexpr int kEos = 2;

struct Config
{
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
    int group_size;

    int head_size() const { return dim / n_heads; }
    int kv_dim() const { return head_size() * n_kv_heads; }
};

struct LayerWeights
{
    const float* rms_att;
    const float* rms_ffn;
    QTensor wq;
    QTensor wk;
    QTensor wv;
    QTensor wo;
    QTensor w1;
    QTensor w2;
    QTensor w3;
};

struct Weights
{
    std::vector<float> token_embedding;
    std::vector<LayerWeights> layers;
    const float* rms_final;
    QTensor wcls;
};

struct RunState
{
    std::vector<float> x;
    std::vector<float> xb, xb2;
    std::vector<float> hb, hb2;
    std::vector<float> q, k, v;
    std::vector<float> att;
    std::vector<float> logits;
    std::vector<float> key_cache;
    std::vector<float> value_cache;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
    std::vector<int8_t> xq_q, hq_q;
    std::vector<float> xq_s, hq_s;
    QActivation xq;
    QActivation hq;

    void allocate(const Config& c);
};

void load_model(const uint8_t* data, size_t size, Config& config, Weights& weights);

#endif
