#include "llama2/ops.h"

#include <math.h>
#include <string.h>

void embedding(const Config& c, const Weights& w, int token, RunState& s)
{
    memcpy(s.x.data(), &w.token_embedding[(size_t)token * c.dim], c.dim * sizeof(float));
}

void qkv_projection(const Config& c, const LayerWeights& lw, RunState& s)
{
    const int gs = c.group_size;
    quantize(s.xq, s.xb.data(), c.dim, gs);
    matmul(s.q.data(), s.xq, lw.wq, c.dim, c.dim, gs);
    matmul(s.k.data(), s.xq, lw.wk, c.dim, c.kv_dim(), gs);
    matmul(s.v.data(), s.xq, lw.wv, c.dim, c.kv_dim(), gs);
}

void rope_angles(const Config& c, int pos, RunState& s)
{
    const int head_size = c.head_size();
    for (int i = 0; i < head_size; i += 2)
    {
        float freq = 1.0f / powf(10000.0f, i / (float)head_size);
        float val = pos * freq;
        s.rope_cos[i / 2] = cosf(val);
        s.rope_sin[i / 2] = sinf(val);
    }
}

void rope(const Config& c, RunState& s)
{
    const int head_size = c.head_size();
    const int kv_dim = c.kv_dim();
    for (int i = 0; i < c.dim; i += 2)
    {
        float fcr = s.rope_cos[(i % head_size) / 2];
        float fci = s.rope_sin[(i % head_size) / 2];
        int rotn = i < kv_dim ? 2 : 1;
        for (int r = 0; r < rotn; r++)
        {
            float* vec = r == 0 ? s.q.data() : s.k.data();
            float v0 = vec[i];
            float v1 = vec[i + 1];
            vec[i] = v0 * fcr - v1 * fci;
            vec[i + 1] = v0 * fci + v1 * fcr;
        }
    }
}

void kv_cache_store(const Config& c, RunState& s, int layer, int pos)
{
    const int kv_dim = c.kv_dim();
    size_t row = ((size_t)layer * c.seq_len + pos) * kv_dim;
    memcpy(&s.key_cache[row], s.k.data(), kv_dim * sizeof(float));
    memcpy(&s.value_cache[row], s.v.data(), kv_dim * sizeof(float));
}

void attention(const Config& c, RunState& s, int layer, int pos)
{
    const int head_size = c.head_size();
    const int kv_dim = c.kv_dim();
    const int kv_mul = c.n_heads / c.n_kv_heads;
    const size_t loff = (size_t)layer * c.seq_len * kv_dim;

    for (int h = 0; h < c.n_heads; h++)
    {
        const float* q = &s.q[h * head_size];
        float* att = &s.att[h * c.seq_len];
        int kv_off = (h / kv_mul) * head_size;

        for (int t = 0; t <= pos; t++)
        {
            const float* k = &s.key_cache[loff + t * kv_dim + kv_off];
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) score += q[i] * k[i];
            att[t] = score / sqrtf(head_size);
        }
        softmax(att, pos + 1);

        float* xb = &s.xb[h * head_size];
        memset(xb, 0, head_size * sizeof(float));
        for (int t = 0; t <= pos; t++)
        {
            const float* v = &s.value_cache[loff + t * kv_dim + kv_off];
            float a = att[t];
            for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
        }
    }
}

void output_projection(const Config& c, const LayerWeights& lw, RunState& s)
{
    quantize(s.xq, s.xb.data(), c.dim, c.group_size);
    matmul(s.xb2.data(), s.xq, lw.wo, c.dim, c.dim, c.group_size);
}

void ffn(const Config& c, const LayerWeights& lw, RunState& s)
{
    const int gs = c.group_size;
    quantize(s.xq, s.xb.data(), c.dim, gs);
    matmul(s.hb.data(), s.xq, lw.w1, c.dim, c.hidden_dim, gs);
    matmul(s.hb2.data(), s.xq, lw.w3, c.dim, c.hidden_dim, gs);
    swiglu(s.hb.data(), s.hb2.data(), c.hidden_dim);
    quantize(s.hq, s.hb.data(), c.hidden_dim, gs);
    matmul(s.xb.data(), s.hq, lw.w2, c.hidden_dim, c.dim, gs);
}

void classifier(const Config& c, const Weights& w, RunState& s)
{
    quantize(s.xq, s.x.data(), c.dim, c.group_size);
    matmul(s.logits.data(), s.xq, w.wcls, c.dim, c.vocab_size, c.group_size);
}
