#include "llama2/transformer.h"

#include "llama2/ops.h"

void Transformer::load(const uint8_t* data, size_t size)
{
    load_model(data, size, c_, w_);
    s_.allocate(c_);
}

const float* Transformer::forward(int token, int pos)
{
    RunState& s = s_;
    float* x = s.x.data();
    const int dim = c_.dim;

    embedding(c_, w_, token, s);
    rope_angles(c_, pos, s);

    for (int l = 0; l < c_.n_layers; l++)
    {
        const LayerWeights& lw = w_.layers[l];

        rmsnorm(s.xb.data(), x, lw.rms_att, dim);
        qkv_projection(c_, lw, s);
        rope(c_, s);
        kv_cache_store(c_, s, l, pos);
        attention(c_, s, l, pos);
        output_projection(c_, lw, s);
        residual_add(x, s.xb2.data(), dim);

        rmsnorm(s.xb.data(), x, lw.rms_ffn, dim);
        ffn(c_, lw, s);
        residual_add(x, s.xb.data(), dim);
    }

    rmsnorm(x, x, w_.rms_final, dim);
    classifier(c_, w_, s);
    return s.logits.data();
}

static int argmax(const float* x, int n)
{
    int max_i = 0;
    for (int i = 1; i < n; i++)
    {
        if (x[i] > x[max_i]) max_i = i;
    }
    return max_i;
}

int generate(Transformer& model, const int* tokens, size_t count,
             void (*emit)(int token, void* user), void* user)
{
    const Config& p = model.config();
    if (!count || count > (size_t)p.seq_len || tokens[0] != kBos) return -1;
    for (size_t i = 0; i < count; i++)
    {
        if (tokens[i] < 0 || tokens[i] >= p.vocab_size) return -1;
    }

    int generated = 0;
    int token = tokens[0];
    for (int pos = 0; pos < p.seq_len && generated < kMaxNewTokens; pos++)
    {
        const float* logits = model.forward(token, pos);
        if ((size_t)pos + 1 < count)
        {
            token = tokens[pos + 1];
            continue;
        }
        token = argmax(logits, p.vocab_size);
        if (token == kBos || token == kEos) break;
        emit(token, user);
        ++generated;
    }
    return generated;
}
