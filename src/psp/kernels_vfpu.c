/* Engine kernels for the PSP's vector unit (VFPU).
 *
 * The VFPU has 128 float registers seen as eight 4x4 matrices. Cxy0 names a
 * column of matrix x, Mx00 a whole matrix, Sxcr one element. */
#include "kernels.h"

/* Turns the 16 packed weights in row vector `raw` into a 4x4 float matrix.
 * vc2i puts each byte at the top of a 32-bit integer, hence the 2^-24 scale. */
#define UNPACK(m, r)                                                           \
    "vc2i.s C" #m "00, S6" #r "0\n"                                            \
    "vc2i.s C" #m "10, S6" #r "1\n"                                            \
    "vc2i.s C" #m "20, S6" #r "2\n"                                            \
    "vc2i.s C" #m "30, S6" #r "3\n"                                            \
    "vi2f.q C" #m "00, C" #m "00, 24\n"                                        \
    "vi2f.q C" #m "10, C" #m "10, 24\n"                                        \
    "vi2f.q C" #m "20, C" #m "20, 24\n"                                        \
    "vi2f.q C" #m "30, C" #m "30, 24\n"

void lpsp_matvec_q8(float *out, const int8_t *w, const float *scale,
                    const float *x, int rows, int cols)
{
    for (int r = 0; r < rows; r += 4) {
        const float *px = x;
        int wide = cols / 16, narrow = cols % 16 / 4;
        __asm__ volatile(
            ".set push\n"
            ".set noreorder\n"
            "vzero.q C700\n"
            "beqz %[wide], 2f\n"
            "nop\n"
            /* 64 weights (one cache line) per iteration */
            "1:\n"
            "lv.q C600, 0(%[w])\n"
            "lv.q C610, 16(%[w])\n"
            "lv.q C620, 32(%[w])\n"
            "lv.q C630, 48(%[w])\n"
            UNPACK(0, 0)
            "lv.q C400, 0(%[x])\n"
            UNPACK(1, 1)
            "lv.q C410, 16(%[x])\n"
            UNPACK(2, 2)
            "lv.q C420, 32(%[x])\n"
            UNPACK(3, 3)
            "lv.q C430, 48(%[x])\n"
            "vtfm4.q C500, E000, C400\n"
            "vtfm4.q C510, E100, C410\n"
            "vtfm4.q C520, E200, C420\n"
            "vtfm4.q C530, E300, C430\n"
            "addiu %[w], %[w], 64\n"
            "addiu %[x], %[x], 64\n"
            "vadd.q C500, C500, C510\n"
            "addiu %[wide], %[wide], -1\n"
            "vadd.q C520, C520, C530\n"
            "vadd.q C700, C700, C500\n"
            "bnez %[wide], 1b\n"
            "vadd.q C700, C700, C520\n"
            "2:\n"
            "beqz %[narrow], 4f\n"
            "nop\n"
            "3:\n"
            "lv.q C600, 0(%[w])\n"
            "lv.q C400, 0(%[x])\n"
            UNPACK(0, 0)
            "vtfm4.q C500, E000, C400\n"
            "addiu %[w], %[w], 16\n"
            "addiu %[x], %[x], 16\n"
            "addiu %[narrow], %[narrow], -1\n"
            "bnez %[narrow], 3b\n"
            "vadd.q C700, C700, C500\n"
            "4:\n"
            "lv.q C710, 0(%[scale])\n"
            "vmul.q C700, C700, C710\n"
            "sv.q C700, 0(%[out])\n"
            ".set pop\n"
            : [w] "+r"(w), [x] "+r"(px), [wide] "+r"(wide), [narrow] "+r"(narrow)
            : [scale] "r"(scale + r), [out] "r"(out + r)
            : "memory");
    }
}

float lpsp_dot(const float *a, const float *b, int n)
{
    float out;
    __asm__ volatile(
        ".set push\n"
        ".set noreorder\n"
        "vzero.q C000\n"
        "1:\n"
        "lv.q C010, 0(%[a])\n"
        "lv.q C020, 0(%[b])\n"
        "vmul.q C010, C010, C020\n"
        "addiu %[a], %[a], 16\n"
        "addiu %[b], %[b], 16\n"
        "addiu %[n], %[n], -4\n"
        "bgtz %[n], 1b\n"
        "vadd.q C000, C000, C010\n"
        "vfad.q S000, C000\n"
        "mfv %[out], S000\n"
        ".set pop\n"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n), [out] "=r"(out)
        :
        : "memory");
    return out;
}

void lpsp_axpy(float *y, float a, const float *x, int n)
{
    __asm__ volatile(
        ".set push\n"
        ".set noreorder\n"
        "mtv %[a], S000\n"
        "1:\n"
        "lv.q C010, 0(%[x])\n"
        "lv.q C020, 0(%[y])\n"
        "vscl.q C010, C010, S000\n"
        "addiu %[x], %[x], 16\n"
        "addiu %[n], %[n], -4\n"
        "vadd.q C020, C020, C010\n"
        "sv.q C020, 0(%[y])\n"
        "bgtz %[n], 1b\n"
        "addiu %[y], %[y], 16\n"
        ".set pop\n"
        : [y] "+r"(y), [x] "+r"(x), [n] "+r"(n)
        : [a] "r"(a)
        : "memory");
}

/* exp(x) is computed as 2^(x * log2 e), which vexp2 does in hardware. */
#define LOG2E 1.44269504f

void lpsp_softmax(float *x, int n)
{
    float max = x[0], inv;
    for (int i = 1; i < n; i++)
        if (x[i] > max)
            max = x[i];
    for (int i = n; i & 3; i++) /* padding that comes out as zero */
        x[i] = max - 80.0f;
    float *p = x;
    int left = n;
    __asm__ volatile(
        ".set push\n"
        ".set noreorder\n"
        "mtv %[log2e], S030\n"
        "mtv %[max], S031\n"
        "vzero.q C000\n"
        "vone.q C020\n"
        "vscl.q C020, C020, S031\n" /* four copies of max */
        "1:\n"
        "lv.q C010, 0(%[p])\n"
        "vsub.q C010, C010, C020\n"
        "vscl.q C010, C010, S030\n"
        "vexp2.q C010, C010\n"
        "addiu %[left], %[left], -4\n"
        "sv.q C010, 0(%[p])\n"
        "vadd.q C000, C000, C010\n"
        "bgtz %[left], 1b\n"
        "addiu %[p], %[p], 16\n"
        "vfad.q S000, C000\n"
        "vrcp.s S000, S000\n"
        "mfv %[inv], S000\n"
        ".set pop\n"
        : [p] "+r"(p), [left] "+r"(left), [inv] "=r"(inv)
        : [log2e] "r"(LOG2E), [max] "r"(max)
        : "memory");
    for (int i = 0; i < n; i++)
        x[i] *= inv;
}

void lpsp_silu_mul(float *a, const float *b, int n)
{
    __asm__ volatile(
        ".set push\n"
        ".set noreorder\n"
        "mtv %[mlog2e], S030\n"
        "vone.q C000\n"
        "1:\n"
        "lv.q C010, 0(%[a])\n"
        "lv.q C020, 0(%[b])\n"
        "vscl.q C100, C010, S030\n"
        "vexp2.q C100, C100\n"
        "vmul.q C020, C020, C010\n"
        "vadd.q C100, C100, C000\n"
        "vrcp.q C100, C100\n"
        "vmul.q C020, C020, C100\n"
        "addiu %[b], %[b], 16\n"
        "addiu %[n], %[n], -4\n"
        "sv.q C020, 0(%[a])\n"
        "bgtz %[n], 1b\n"
        "addiu %[a], %[a], 16\n"
        ".set pop\n"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n)
        : [mlog2e] "r"(-LOG2E)
        : "memory");
}
