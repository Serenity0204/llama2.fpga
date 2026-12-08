#ifndef PLATFORM_SW_LLAMA2_KERNELS_H_
#define PLATFORM_SW_LLAMA2_KERNELS_H_

#include <stdint.h>

struct QTensor
{
    const int8_t* q;
    const float* s;
};

struct QActivation
{
    int8_t* q;
    float* s;
};

void rmsnorm(float* out, const float* x, const float* weight, int size);
void softmax(float* x, int size);
void residual_add(float* x, const float* y, int size);
void swiglu(float* h, const float* gate, int size);
void quantize(QActivation& out, const float* x, int n, int group_size);

void matmul(float* out, const QActivation& x, const QTensor& w, int n, int d,
            int group_size);

#endif
