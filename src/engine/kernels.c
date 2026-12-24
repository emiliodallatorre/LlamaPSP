#include "kernels.h"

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
#endif
