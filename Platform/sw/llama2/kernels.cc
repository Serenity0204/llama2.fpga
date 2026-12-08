#include "llama2/kernels.h"

#include <math.h>
#include <string.h>

void rmsnorm(float* out, const float* x, const float* weight, int size)
{
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) out[j] = weight[j] * (ss * x[j]);
}

void softmax(float* x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; i++)
    {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++)
    {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

void residual_add(float* x, const float* y, int size)
{
    for (int i = 0; i < size; i++) x[i] += y[i];
}

void swiglu(float* h, const float* gate, int size)
{
    for (int i = 0; i < size; i++)
    {
        float val = h[i];
        val *= 1.0f / (1.0f + expf(-val));
        h[i] = val * gate[i];
    }
}

void quantize(QActivation& out, const float* x, int n, int group_size)
{
    const float kQMax = 127.0f;
    for (int group = 0; group < n / group_size; group++)
    {
        const float* in = x + group * group_size;
        int8_t* q = out.q + group * group_size;

        float wmax = 0.0f;
        for (int i = 0; i < group_size; i++)
        {
            float val = fabsf(in[i]);
            if (val > wmax) wmax = val;
        }

        float scale = wmax / kQMax;
        out.s[group] = scale;
        if (scale == 0.0f)
        {
            memset(q, 0, group_size);
            continue;
        }
        for (int i = 0; i < group_size; i++) q[i] = (int8_t)roundf(in[i] / scale);
    }
}

void matmul(float* out, const QActivation& x, const QTensor& w, int n, int d,
            int group_size)
{
    for (int i = 0; i < d; i++)
    {
        const int8_t* row = w.q + i * n;
        const float* row_scales = w.s + i * n / group_size;
        float val = 0.0f;
        for (int j = 0; j <= n - group_size; j += group_size)
        {
            int32_t ival = 0;
            for (int k = 0; k < group_size; k++)
            {
                ival += (int32_t)x.q[j + k] * (int32_t)row[j + k];
            }
            val += (float)ival * row_scales[j / group_size] * x.s[j / group_size];
        }
        out[i] = val;
    }
}
