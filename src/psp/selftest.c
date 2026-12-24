/* Runs without a screen, inside the PPSSPP emulator, as part of CI: compares the
 * VFPU kernels with the portable ones, then answers a question. */
#include "kernels.h"
#include "lpsp.h"

#include <math.h>
#include <pspiofilemgr.h>
#include <pspkernel.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

PSP_MODULE_INFO("LlamaPSP selftest", 0, 1, 0);
PSP_MAIN_THREAD_ATTR(THREAD_ATTR_USER | THREAD_ATTR_VFPU);
PSP_MAIN_THREAD_STACK_SIZE_KB(256);
PSP_HEAP_SIZE_KB(-1024);

#define ANSWER_TOKENS 24 /* as in tools/selftest.sh */

static void say(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    sceIoDevctl("emulator:", 2, buf, n, NULL, 0); /* PPSSPP: send output */
}

static int failures;

static void check(const char *name, const float *got, const float *want, int n, float tol)
{
    float worst = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(got[i] - want[i]);
        if (!(d <= worst))
            worst = d;
    }
    int ok = worst <= tol;
    failures += !ok;
    say("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok)
        say("  worst error %g, got[0] %g, want[0] %g\n", (double)worst,
            (double)got[0], (double)want[0]);
}

static float noise(void) { return (float)(rand() % 2001 - 1000) * 0.001f; }

static void test_kernels(void)
{
    enum { ROWS = 12, COLS = 88 };
    static int8_t w[ROWS * COLS] __attribute__((aligned(64)));
    static float x[COLS] __attribute__((aligned(16)));
    static float y[COLS] __attribute__((aligned(16)));
    static float a[COLS] __attribute__((aligned(16)));
    static float b[COLS] __attribute__((aligned(16)));
    for (int i = 0; i < ROWS * COLS; i++)
        w[i] = (int8_t)(rand() % 255 - 127);
    for (int i = 0; i < COLS; i++) {
        x[i] = noise();
        y[i] = noise();
    }
    lpsp_matvec_q8(a, w, y, x, ROWS, COLS);
    lpsp_matvec_q8_ref(b, w, y, x, ROWS, COLS);
    check("matvec_q8", a, b, ROWS, 1e-2f);

    a[0] = lpsp_dot(x, y, COLS);
    b[0] = lpsp_dot_ref(x, y, COLS);
    check("dot", a, b, 1, 1e-4f);

    memcpy(a, y, sizeof a);
    memcpy(b, y, sizeof b);
    lpsp_axpy(a, 0.37f, x, COLS);
    lpsp_axpy_ref(b, 0.37f, x, COLS);
    check("axpy", a, b, COLS, 1e-5f);

    for (int i = 0; i < COLS; i++)
        a[i] = b[i] = x[i] * 12.0f;
    lpsp_softmax(a, COLS - 3);
    lpsp_softmax_ref(b, COLS - 3);
    check("softmax", a, b, COLS - 3, 1e-4f);

    for (int i = 0; i < COLS; i++)
        a[i] = b[i] = x[i] * 30.0f;
    lpsp_silu_mul(a, y, COLS);
    lpsp_silu_mul_ref(b, y, COLS);
    check("silu_mul", a, b, COLS, 1e-3f);
}

static void test_answer(void)
{
    lpsp_model m;
    int err = lpsp_load(&m, "model.lpsp", 64, NULL, NULL);
    if (err) {
        say("FAIL load: %s\n", lpsp_strerror(err));
        failures++;
        return;
    }
    char buf[256];
    int ids[32], n = lpsp_encode_chat(&m.tok, "What is the capital of Italy?", 1, ids, 32);
    int token = ids[0];
    lpsp_sampler greedy = {0.0f, 1.0f, 1};
    say("ANSWER ");
    for (int pos = 0; pos < n - 1 + ANSWER_TOKENS; pos++) {
        float *logits = lpsp_forward(&m, token, pos, pos + 1 >= n);
        token = logits ? lpsp_sample(&greedy, logits, m.cfg.vocab_size) : ids[pos + 1];
        if (logits) {
            lpsp_decode(&m.tok, token, buf);
            say("%s", buf);
        }
    }
    say("\n");
    lpsp_free(&m);
}

int main(void)
{
    test_kernels();
    test_answer();
    say("%s\n", failures ? "SELFTEST FAILED" : "SELFTEST OK");
    sceKernelExitGame();
    return 0;
}
