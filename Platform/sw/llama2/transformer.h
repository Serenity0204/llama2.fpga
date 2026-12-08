#ifndef PLATFORM_SW_LLAMA2_TRANSFORMER_H_
#define PLATFORM_SW_LLAMA2_TRANSFORMER_H_

#include <stddef.h>
#include <stdint.h>

#include "llama2/model.h"

constexpr int kMaxNewTokens = 128;

class Transformer
{
public:
    void load(const uint8_t* data, size_t size);
    const float* forward(int token, int pos);
    const Config& config() const { return c_; }

private:
    Config c_;
    Weights w_;
    RunState s_;
};

int generate(Transformer& model, const int* tokens, size_t count,
             void (*emit)(int token, void* user), void* user);

#endif
