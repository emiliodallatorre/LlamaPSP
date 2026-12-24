#include "story.h"
#include "kernels.h"

#include <pspkernel.h>
#include <psppower.h>
#include <stdio.h>
#include <string.h>

#define LOG_FILE "benchmark.txt"
#define MAX_PROMPT 128

static struct {
    story *s;
    lpsp_model *m;
    char prompt[256];
    lpsp_sampler sampler;
} job;
static SceUID thread = -1;
static volatile int stop;

static void append(story *s, const char *text, int n)
{
    if (s->length + n >= STORY_MAX)
        return;
    memcpy(s->text + s->length, text, (size_t)n);
    s->text[s->length + n] = '\0';
    s->length += n; /* last, so the screen never reads past the terminator */
}

static int run(SceSize size, void *args)
{
    (void)size, (void)args;
    story *s = job.s;
    lpsp_model *m = job.m;
    int ids[MAX_PROMPT], seq = m->cfg.seq_len, pos = 0;
    char buf[256];
    int limit = seq / 2 < MAX_PROMPT ? seq / 2 : MAX_PROMPT;
    int n = lpsp_encode(&m->tok, job.prompt, ids, limit), token = ids[0];
    unsigned start = sceKernelGetSystemTimeLow();
    s->prompt_tokens = n;

    for (; pos < seq && !stop; pos++) {
        int in_prompt = pos + 1 < n, next;
        float *logits = lpsp_forward(m, token, pos, !in_prompt);
        next = in_prompt ? ids[pos + 1]
                         : lpsp_sample(&job.sampler, logits, m->cfg.vocab_size);
        unsigned now = sceKernelGetSystemTimeLow();
        if (pos + 1 == n) { /* the prompt has been read: start the writing clock */
            s->prompt_us = now - start;
            start = now;
            s->phase = STORY_WRITING;
        } else if (!in_prompt) {
            s->tokens++;
            s->write_us = now - start;
        }
        if (next == LPSP_BOS || next == LPSP_EOS)
            break;
        append(s, buf, lpsp_decode(&m->tok, token, next, buf));
        token = next;
        scePowerTick(PSP_POWER_TICK_ALL); /* don't dim or sleep mid-story */
    }
    s->cut_short = pos >= seq;
    s->phase = STORY_DONE;
    return 0;
}

int story_start(story *s, lpsp_model *m, const char *prompt, float temperature,
                unsigned seed)
{
    memset(s, 0, sizeof *s);
    job.s = s;
    job.m = m;
    snprintf(job.prompt, sizeof job.prompt, "%s", prompt);
    job.sampler = (lpsp_sampler){temperature, 0.9f, seed | 1u};
    stop = 0;
    /* Lower priority than the main thread, which sleeps between frames. */
    thread = sceKernelCreateThread("story", run, 0x30, 64 * 1024,
                                   PSP_THREAD_ATTR_USER | PSP_THREAD_ATTR_VFPU, NULL);
    if (thread < 0)
        return thread;
    return sceKernelStartThread(thread, 0, NULL);
}

void story_stop(void)
{
    if (thread < 0)
        return;
    stop = 1;
    sceKernelWaitThreadEnd(thread, NULL);
    sceKernelDeleteThread(thread);
    thread = -1;
}

static void log_line(const char *text)
{
    FILE *f = fopen(LOG_FILE, "a");
    if (!f)
        return;
    fputs(text, f);
    fclose(f);
}

static float per_second(int count, unsigned us)
{
    return us ? (float)count * 1e6f / (float)us : 0.0f;
}

void story_log(const story *s)
{
    char line[160];
    snprintf(line, sizeof line,
             "story: read %d tokens at %.2f/s, wrote %d tokens at %.2f/s\n",
             s->prompt_tokens, (double)per_second(s->prompt_tokens, s->prompt_us),
             s->tokens, (double)per_second(s->tokens, s->write_us));
    log_line(line);
}

void benchmark(lpsp_model *m, char *report, int size)
{
    enum { STEPS = 32 };
    unsigned t0 = sceKernelGetSystemTimeLow();
    for (int i = 0; i < STEPS; i++)
        lpsp_forward(m, LPSP_BOS, i, 0);
    unsigned layers = sceKernelGetSystemTimeLow() - t0;

    const lpsp_qmat *c = &m->classifier;
    t0 = sceKernelGetSystemTimeLow();
    lpsp_matvec_q8(m->logits, c->data, c->scale, m->x, c->rows, c->cols);
    unsigned fast = sceKernelGetSystemTimeLow() - t0;
    int rows = c->rows / 32 * 4; /* the portable version is slow: do an eighth */
    t0 = sceKernelGetSystemTimeLow();
    lpsp_matvec_q8_ref(m->logits, c->data, c->scale, m->x, rows, c->cols);
    unsigned slow = sceKernelGetSystemTimeLow() - t0;

    lpsp_sampler sampler = {0.8f, 0.9f, 1};
    t0 = sceKernelGetSystemTimeLow();
    lpsp_sample(&sampler, m->logits, m->cfg.vocab_size);
    unsigned sampling = sceKernelGetSystemTimeLow() - t0;

    float weights = (float)c->rows * (float)c->cols;
    snprintf(report, (size_t)size,
             "LlamaPSP " APP_VERSION "\n"
             "CPU clock: %d MHz\n"
             "Layers: %.1f ms per token\n"
             "Word scores: %.1f ms per token\n"
             "Sampling: %.1f ms per token\n"
             "VFPU: %.1f million weights/s\n"
             "Plain C: %.1f million weights/s\n",
             scePowerGetCpuClockFrequencyInt(), (double)((float)layers / STEPS / 1e3f),
             (double)((float)fast / 1e3f), (double)((float)sampling / 1e3f),
             (double)(weights / (float)fast),
             (double)((float)rows * (float)c->cols / (float)slow));
    log_line(report);
}
