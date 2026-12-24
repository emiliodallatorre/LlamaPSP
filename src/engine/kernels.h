/* Hot loops of the engine. The portable versions live in kernels.c; a platform
 * can supply its own by defining LPSP_CUSTOM_KERNELS and linking replacements
 * for the lpsp_* functions. The *_ref versions are always available, so tests
 * can compare the two. */
#ifndef LPSP_KERNELS_H
#define LPSP_KERNELS_H

#include <stdint.h>

/* out[r] = scale[r] * sum_c(w[r][c] * x[c])
 *
 * Weights are int8 in 4x4 blocks. Blocks run along the columns of a group of
 * four rows, then on to the next group; inside a block, byte 4*c+r holds row r,
 * column c. rows and cols are multiples of 4; w, scale, x and out are 16-byte
 * aligned. */
void lpsp_matvec_q8(float *out, const int8_t *w, const float *scale,
                    const float *x, int rows, int cols);

/* sum(a[i] * b[i]); n is a multiple of 4, pointers are 16-byte aligned. */
float lpsp_dot(const float *a, const float *b, int n);

/* y[i] += a * x[i]; same requirements as lpsp_dot. */
void lpsp_axpy(float *y, float a, const float *x, int n);

/* Softmax in place. x is 16-byte aligned, with room for n rounded up to 4. */
void lpsp_softmax(float *x, int n);

/* a[i] = silu(a[i]) * b[i]; n is a multiple of 4, pointers are aligned. */
void lpsp_silu_mul(float *a, const float *b, int n);

void lpsp_matvec_q8_ref(float *out, const int8_t *w, const float *scale,
                        const float *x, int rows, int cols);
float lpsp_dot_ref(const float *a, const float *b, int n);
void lpsp_axpy_ref(float *y, float a, const float *x, int n);
void lpsp_softmax_ref(float *x, int n);
void lpsp_silu_mul_ref(float *a, const float *b, int n);

#endif
