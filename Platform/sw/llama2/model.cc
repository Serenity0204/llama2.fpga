#include "llama2/model.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

static void fail(const char* reason)
{
    printf("Llama2 error: %s\n", reason);
    fflush(stdout);
    exit(EXIT_FAILURE);
}

static uint32_t read_u32(const uint8_t* p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
           (uint32_t)p[3] << 24;
}

static int model_count(uint64_t count)
{
    if (count > INT_MAX / sizeof(float)) fail("model dimensions too large");
    return (int)count;
}

static int model_dimension(const uint8_t* p)
{
    uint32_t size = read_u32(p);
    if (!size) fail("zero model dimension or group size");
    return model_count(size);
}

struct Blob
{
    const uint8_t* data;
    size_t remaining;

    const uint8_t* take(size_t size)
    {
        if (size > remaining) fail("truncated model asset");
        const uint8_t* p = data;
        data += size;
        remaining -= size;
        return p;
    }

    const float* floats(int count)
    {
        return reinterpret_cast<const float*>(take((size_t)count * sizeof(float)));
    }

    QTensor tensor(int size, int group_size)
    {
        QTensor t;
        t.q = reinterpret_cast<const int8_t*>(take(size));
        t.s = floats(size / group_size);
        return t;
    }
};

static Config read_config(const uint8_t* header, bool* shared_classifier)
{
    if (read_u32(header) != 0x616b3432 || read_u32(header + 4) != 2)
        fail("expected a llama2.c Q8_0 v2 model");

    Config p;
    p.dim = model_dimension(header + 8);
    p.hidden_dim = model_dimension(header + 12);
    p.n_layers = model_dimension(header + 16);
    p.n_heads = model_dimension(header + 20);
    p.n_kv_heads = model_dimension(header + 24);
    p.vocab_size = model_dimension(header + 28);
    p.seq_len = model_dimension(header + 32);
    uint8_t shared = header[36];
    p.group_size = model_dimension(header + 37);
    const int gs = p.group_size;
    if (shared > 1 || p.vocab_size <= kEos || p.dim % 4 ||
        p.dim % p.n_heads || p.n_heads % p.n_kv_heads || p.head_size() % 2)
        fail("invalid model dimensions or classifier flag");
    if (p.dim % gs || p.hidden_dim % gs || gs > INT_MAX / (128 * 128))
        fail("Q8_0 group size must divide dim and hidden_dim");

    model_count((uint64_t)p.n_layers * p.dim);
    model_count((uint64_t)p.dim * p.vocab_size);
    model_count((uint64_t)p.dim * p.dim);
    model_count((uint64_t)p.dim * p.kv_dim());
    model_count((uint64_t)p.dim * p.hidden_dim);
    model_count((uint64_t)model_count((uint64_t)p.n_layers * p.seq_len) * p.kv_dim());
    model_count((uint64_t)p.n_heads * p.seq_len);
    *shared_classifier = shared;
    return p;
}

void load_model(const uint8_t* data, size_t size, Config& config, Weights& w)
{
    if ((uintptr_t)data % alignof(float)) fail("unaligned model asset");
    Blob blob = {data, size};
    bool shared_classifier;
    config = read_config(blob.take(256), &shared_classifier);
    const Config& p = config;
    const int gs = p.group_size;
    const int embed_len = p.dim * p.vocab_size;
    const int query_len = p.dim * p.dim;
    const int kv_len = p.dim * p.kv_dim();
    const int ffn_len = p.dim * p.hidden_dim;

    if ((size_t)p.n_layers > blob.remaining / (2 * (size_t)p.dim * sizeof(float)))
        fail("truncated model asset");

    w.layers.resize(p.n_layers);
    for (LayerWeights& l : w.layers) l.rms_att = blob.floats(p.dim);
    for (LayerWeights& l : w.layers) l.rms_ffn = blob.floats(p.dim);
    w.rms_final = blob.floats(p.dim);
    QTensor tokens = blob.tensor(embed_len, gs);
    for (LayerWeights& l : w.layers) l.wq = blob.tensor(query_len, gs);
    for (LayerWeights& l : w.layers) l.wk = blob.tensor(kv_len, gs);
    for (LayerWeights& l : w.layers) l.wv = blob.tensor(kv_len, gs);
    for (LayerWeights& l : w.layers) l.wo = blob.tensor(query_len, gs);
    for (LayerWeights& l : w.layers) l.w1 = blob.tensor(ffn_len, gs);
    for (LayerWeights& l : w.layers) l.w2 = blob.tensor(ffn_len, gs);
    for (LayerWeights& l : w.layers) l.w3 = blob.tensor(ffn_len, gs);
    w.wcls = shared_classifier ? tokens : blob.tensor(embed_len, gs);
    if (blob.remaining) fail("unexpected trailing model bytes");

    w.token_embedding.resize(embed_len);
    for (int i = 0; i < embed_len; i++)
        w.token_embedding[i] = tokens.q[i] * tokens.s[i / gs];
}

void RunState::allocate(const Config& c)
{
    int cache_len = c.n_layers * c.seq_len * c.kv_dim();
    x.resize(c.dim);
    xb.resize(c.dim);
    xb2.resize(c.dim);
    hb.resize(c.hidden_dim);
    hb2.resize(c.hidden_dim);
    q.resize(c.dim);
    k.resize(c.kv_dim());
    v.resize(c.kv_dim());
    att.resize(c.n_heads * c.seq_len);
    logits.resize(c.vocab_size);
    key_cache.resize(cache_len);
    value_cache.resize(cache_len);
    rope_cos.resize(c.head_size() / 2);
    rope_sin.resize(c.head_size() / 2);
    xq_q.resize(c.dim);
    xq_s.resize(c.dim / c.group_size);
    hq_q.resize(c.hidden_dim);
    hq_s.resize(c.hidden_dim / c.group_size);
    xq.q = xq_q.data();
    xq.s = xq_s.data();
    hq.q = hq_q.data();
    hq.s = hq_s.data();
}
