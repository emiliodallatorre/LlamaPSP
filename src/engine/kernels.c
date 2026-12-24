#include "kernels.h"

#include <math.h>

void lpsp_matvec_q8_ref(float *out, const int8_t *w, const float *scale,
                        const float *x, int rows, int cols)
{
    for (int r = 0; r < rows; r += 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < cols; c++, w += 4)
            for (int k = 0; k < 4; k++)
                acc[k] += (float)w[k] * x[c];
        for (int k = 0; k < 4; k++)
            out[r + k] = acc[k] * scale[r + k];
    }
}

float lpsp_dot_ref(const float *a, const float *b, int n)
{
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n; i += 4)
        for (int k = 0; k < 4; k++)
            acc[k] += a[i + k] * b[i + k];
    return acc[0] + acc[1] + acc[2] + acc[3];
}

void lpsp_axpy_ref(float *y, float a, const float *x, int n)
{
    for (int i = 0; i < n; i++)
        y[i] += a * x[i];
}

void lpsp_softmax_ref(float *x, int n)
{
    float max = x[0], sum = 0.0f;
    for (int i = 1; i < n; i++)
        if (x[i] > max)
            max = x[i];
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++)
        x[i] *= inv;
}

void lpsp_silu_mul_ref(float *a, const float *b, int n)
{
    for (int i = 0; i < n; i++)
        a[i] *= b[i] / (1.0f + expf(-a[i]));
}

#ifndef LPSP_CUSTOM_KERNELS
void lpsp_matvec_q8(float *out, const int8_t *w, const float *scale,
                    const float *x, int rows, int cols)
{
    lpsp_matvec_q8_ref(out, w, scale, x, rows, cols);
}

float lpsp_dot(const float *a, const float *b, int n)
{
    return lpsp_dot_ref(a, b, n);
}

void lpsp_axpy(float *y, float a, const float *x, int n)
{
    lpsp_axpy_ref(y, a, x, n);
}

void lpsp_softmax(float *x, int n) { lpsp_softmax_ref(x, n); }

void lpsp_silu_mul(float *a, const float *b, int n)
{
    lpsp_silu_mul_ref(a, b, n);
}
#endif
