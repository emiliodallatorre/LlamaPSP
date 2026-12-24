#include "mind.h"
#include "kernels.h"

#include <malloc.h>
#include <math.h>
#include <pspkernel.h>
#include <psppower.h>
#include <stdio.h>
#include <string.h>

#define LOG_FILE "benchmark.txt"

typedef enum { ASK, TAKE, UNDO, RUN, WEIGH, LOOK } command;

mind mind_now;
static mind *const s = &mind_now;

static SceUID wake;
static command order;      /* what to do when woken up */
static int order_id;
static volatile int running, aborting, lens_on;
static volatile float heat = 0.7f;
static float weighed_at, looked_at; /* the heat top and lens were made with */
static lpsp_sampler sampler;
static float *states; /* [layer][dim]: what each layer handed on */
static float *scores; /* the logits of the next token */
static float *work;
static float attention[MIND_SEQ];

/* ---- watching ---- */

static void look(int l, const float *x)
{
    lpsp_model *m = s->model;
    int id;
    float p;
    lpsp_top(lpsp_lens(m, x), m->cfg.vocab_size, looked_at, 1, &id, &p, work);
    s->lens[l] = (guess){id, p};
    s->lens_layers = l + 1;
}

static void on_layer(lpsp_model *m, int l, void *user)
{
    (void)user;
    int dim = m->cfg.dim, pos = s->done, per = m->cfg.hidden_dim / MIND_COLS;
    if (l >= MIND_LAYERS)
        return;
    memcpy(states + l * dim, m->x, (size_t)dim * sizeof(float));

    float sum[MIND_COLS], most = 0.0f, least = 1e9f;
    for (int c = 0; c < MIND_COLS; c++) {
        const float *a = m->h1 + c * per;
        float t = 0.0f;
        for (int i = 0; i < per; i++)
            t += fabsf(a[i]);
        sum[c] = t;
        most = t > most ? t : most;
        least = t < least ? t : least;
    }
    for (int c = 0; c < MIND_COLS; c++)
        s->neurons[l][c] = (sum[c] - least) / (most - least + 1e-9f);

    if (!l)
        memset(attention, 0, (size_t)(pos + 1) * sizeof(float));
    for (int i = 0; i <= pos; i++)
        attention[i] += m->att_mean[i];
    if (l == m->cfg.n_layers - 1) {
        /* Most of it goes to the chat format, which isn't on screen. */
        float best = 1e-9f, total = 0.0f;
        for (int i = 0; i <= pos; i++) {
            if (s->kinds[i] == FORMAT)
                attention[i] = 0.0f;
            total += attention[i];
            if (attention[i] > best)
                best = attention[i];
        }
        for (int i = 0; i <= pos; i++)
            s->focus[i] = attention[i] / best;
        s->focus_sum = total / best;
    }
    /* Switched on halfway through a token, it waits for the next one. */
    if (lens_on && s->state == THINKING && pos == s->count - 1 &&
        (!l || s->lens_layers == l)) {
        if (!l)
            looked_at = heat;
        look(l, m->x);
    } else {
        s->lens_layers = 0;
    }
    s->layer = l;
    s->beats++;
}

/* ---- thinking ---- */

/* Works out the next token's probabilities. keep: the token to choose, or -1. */
static void weigh(int keep)
{
    int n = s->model->cfg.vocab_size, ids[MIND_TOP], pick = -1;
    float p[MIND_TOP];
    weighed_at = sampler.temperature = heat;
    lpsp_top(scores, n, weighed_at, MIND_TOP, ids, p, work);
    int id = keep >= 0 ? keep : lpsp_sample(&sampler, scores, n);
    for (int i = 0; i < MIND_TOP; i++)
        if (ids[i] == id)
            pick = i;
    if (pick < 0) { /* an unlikely choice still gets a place in the list */
        pick = MIND_TOP - 1;
        ids[pick] = id;
        p[pick] = work[id];
    }
    for (int i = 0; i < MIND_TOP; i++)
        s->top[i] = (guess){ids[i], p[i]};
    s->pick = pick;
}

static int is_end(int id) { return id < LPSP_SPECIALS; }

/* Reads the tokens it hasn't read yet, then weighs up the next one. */
static void read_on(int keep)
{
    lpsp_model *m = s->model;
    while (s->done < s->count && !aborting) {
        int last = s->done == s->count - 1;
        unsigned start = sceKernelGetSystemTimeLow();
        float *logits = lpsp_forward(m, s->ids[s->done], s->done, last);
        if (last) {
            memcpy(scores, logits, (size_t)m->cfg.vocab_size * sizeof(float));
            weigh(keep);
        }
        unsigned us = sceKernelGetSystemTimeLow() - start;
        if (s->state == READING) {
            s->read_tokens++;
            s->read_us += us;
        } else if (!s->lens_layers) {
            s->write_tokens++;
            s->write_us += us;
        }
        s->done++;
        scePowerTick(PSP_POWER_TICK_ALL); /* don't dim or sleep meanwhile */
    }
    if (aborting)
        return;
    s->end = s->count >= m->cfg.seq_len ? FULL
             : is_end(s->top[s->pick].id) ? FINISHED : NOT_ENDED;
}

static void append(int id, int kind)
{
    s->sure[s->count] = 0.0f;
    for (int i = 0; i < MIND_TOP; i++)
        if (s->top[i].id == id)
            s->sure[s->count] = s->top[i].p;
    s->ids[s->count] = id;
    s->kinds[s->count] = (unsigned char)kind;
    s->count++; /* last, so the screen never sees half a token */
}

static void obey(void)
{
    lpsp_model *m = s->model;
    int keep;
    switch (order) {
    case ASK:
        break; /* the tokens are already there */
    case TAKE:
        if (s->count < m->cfg.seq_len && !is_end(order_id))
            append(order_id, order_id == s->top[s->pick].id ? MODEL : FORCED);
        break;
    case UNDO:
        keep = s->ids[--s->count];
        s->done = s->count - 1;
        read_on(keep);
        return;
    case WEIGH:
        weigh(-1);
        s->end = s->count >= m->cfg.seq_len ? FULL
                 : is_end(s->top[s->pick].id) ? FINISHED : NOT_ENDED;
        return;
    case LOOK:
        looked_at = heat;
        s->lens_layers = 0;
        for (int l = 0; l < m->cfg.n_layers && l < MIND_LAYERS && !aborting; l++)
            look(l, states + l * m->cfg.dim);
        return;
    case RUN:
        break;
    }
    read_on(-1);
    s->state = THINKING;
    while (running && !aborting && !s->end) {
        append(s->top[s->pick].id, MODEL);
        read_on(-1);
    }
}

static int loop(SceSize size, void *args)
{
    (void)size, (void)args;
    for (;;) {
        sceKernelWaitSema(wake, 1, NULL);
        obey();
        running = 0;
        s->state = WAITING;
    }
    return 0;
}

static void give(command c, mind_state state)
{
    order = c;
    s->state = state;
    sceKernelSignalSema(wake, 1);
}

/* ---- called from the main thread ---- */

int mind_init(lpsp_model *m)
{
    size_t dim = (size_t)m->cfg.dim, vocab = ((size_t)m->cfg.vocab_size + 15) & ~(size_t)15;
    s->model = m;
    m->on_layer = on_layer;
    states = memalign(64, dim * MIND_LAYERS * sizeof(float));
    scores = memalign(64, 2 * vocab * sizeof(float));
    if (!states || !scores)
        return LPSP_ERR_MEMORY;
    work = scores + vocab;
    sampler = (lpsp_sampler){heat, 0.9f, sceKernelGetSystemTimeLow() * 2654435761u | 1u};
    wake = sceKernelCreateSema("mind", 0, 0, 1, NULL);
    /* Lower priority than the main thread, which sleeps between frames. */
    int th = sceKernelCreateThread("mind", loop, 0x30, 64 * 1024,
                                   PSP_THREAD_ATTR_USER | PSP_THREAD_ATTR_VFPU, NULL);
    if (wake < 0 || th < 0 || sceKernelStartThread(th, 0, NULL) < 0)
        return LPSP_ERR_MEMORY;
    s->state = WAITING;
    mind_reset();
    return LPSP_OK;
}

void mind_reset(void)
{
    aborting = 1;
    while (s->state != WAITING)
        sceKernelDelayThread(5000);
    aborting = 0;
    s->count = s->done = s->lens_layers = 0;
    s->pick = -1;
    s->end = NOT_ENDED;
    s->read_tokens = s->write_tokens = 0;
    s->read_us = s->write_us = 0;
}

void mind_ask(const char *text)
{
    lpsp_model *m = s->model;
    int name[8], from, to, at = s->count, room = m->cfg.seq_len - at;
    if (s->state != WAITING)
        return;
    int n = lpsp_encode_chat(&m->tok, text, !at, s->ids + at, room);
    if (n < 1) {
        s->end = FULL;
        return;
    }
    /* What the user wrote is after "<start>user\n" and before "<end>". */
    for (from = 0; s->ids[at + from] != LPSP_START; from++)
        ;
    from += 1 + lpsp_encode(&m->tok, "user\n", name, 8);
    for (to = n - 1; s->ids[at + to] != LPSP_END; to--)
        ;
    for (int i = 0; i < n; i++)
        s->kinds[at + i] = i >= from && i < to ? USER : FORMAT;
    s->pick = -1;
    s->end = NOT_ENDED;
    s->count = at + n;
    running = 1;
    give(ASK, READING);
}

void mind_take(int id)
{
    if (s->state != WAITING || s->pick < 0)
        return;
    order_id = id;
    give(TAKE, THINKING);
}

void mind_undo(void)
{
    if (s->state == WAITING && s->count &&
        (s->kinds[s->count - 1] == MODEL || s->kinds[s->count - 1] == FORCED))
        give(UNDO, THINKING);
}

void mind_run(void)
{
    if (s->state != WAITING || s->end || s->pick < 0)
        return;
    running = 1;
    give(RUN, THINKING);
}

void mind_pause(void) { running = 0; }

void mind_heat(float temperature)
{
    heat = temperature;
    if (s->state == WAITING && s->pick >= 0 && weighed_at != temperature)
        give(WEIGH, THINKING);
}

void mind_lens(int on)
{
    lens_on = on;
    if (on && s->state == WAITING && s->pick >= 0 &&
        (!s->lens_layers || looked_at != heat))
        give(LOOK, THINKING);
}

/* ---- measuring ---- */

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

void mind_log(void)
{
    char line[160];
    if (!s->write_tokens)
        return;
    snprintf(line, sizeof line,
             "conversation: read %d tokens at %.2f/s, wrote %d tokens at %.2f/s\n",
             s->read_tokens, (double)per_second(s->read_tokens, s->read_us),
             s->write_tokens, (double)per_second(s->write_tokens, s->write_us));
    log_line(line);
}

static float ms(unsigned from, int times)
{
    return (float)(sceKernelGetSystemTimeLow() - from) / (float)times / 1e3f;
}

void benchmark(char *report, int size)
{
    enum { STEPS = 16, LATE = 256 };
    lpsp_model *m = s->model;
    m->on_layer = NULL;
    unsigned t = sceKernelGetSystemTimeLow();
    for (int i = 0; i < STEPS; i++)
        lpsp_forward(m, LPSP_START, i, 0);
    float early = ms(t, STEPS);
    t = sceKernelGetSystemTimeLow();
    for (int i = 0; i < STEPS; i++)
        lpsp_forward(m, LPSP_START, LATE + i, 0);
    float late = ms(t, STEPS);
    m->on_layer = on_layer;
    t = sceKernelGetSystemTimeLow();
    for (int i = 0; i < STEPS; i++)
        lpsp_forward(m, LPSP_START, i, 0);
    float watched = ms(t, STEPS);
    s->lens_layers = 0;

    const lpsp_qmat *c = &m->classifier;
    t = sceKernelGetSystemTimeLow();
    lpsp_matvec_q8(m->logits, c->data, c->scale, m->x, c->rows, c->cols);
    float words = ms(t, 1);
    int rows = c->rows / 32 * 4; /* the portable version is slow: do an eighth */
    t = sceKernelGetSystemTimeLow();
    lpsp_matvec_q8_ref(m->logits, c->data, c->scale, m->x, rows, c->cols);
    float slow = ms(t, 1);
    int id;
    float p;
    t = sceKernelGetSystemTimeLow();
    lpsp_top(m->logits, m->cfg.vocab_size, 1.0f, 1, &id, &p, work);
    lpsp_sample(&sampler, m->logits, m->cfg.vocab_size);
    float choosing = ms(t, 1);

    float weights = (float)c->rows * (float)c->cols / 1e3f;
    snprintf(report, (size_t)size,
             "LlamaPSP " APP_VERSION " at %d MHz\n"
             "Layers, first words    %7.1f ms\n"
             "Layers, after 256      %7.1f ms\n"
             "Watching the layers    %7.1f ms\n"
             "Scoring 8192 words     %7.1f ms\n"
             "Choosing one           %7.1f ms\n"
             "Vector unit   %7.1f M weights/s\n"
             "Plain C       %7.1f M weights/s\n",
             scePowerGetCpuClockFrequencyInt(), (double)early, (double)late,
             (double)(watched - early), (double)words, (double)choosing,
             (double)(weights / words), (double)(weights * (float)rows / (float)c->rows / slow));
    log_line(report);
}
