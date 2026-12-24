#include "lpsp.h"
#include "kernels.h"

#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define READ_CHUNK (256 * 1024)

const char *lpsp_strerror(int err)
{
    switch (err) {
    case LPSP_OK: return "ok";
    case LPSP_ERR_OPEN: return "cannot open the model file";
    case LPSP_ERR_FORMAT: return "not a compatible .lpsp model";
    case LPSP_ERR_TRUNCATED: return "the model file is incomplete";
    case LPSP_ERR_MEMORY: return "not enough memory";
    default: return "unknown error";
    }
}

static size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
static int pad4(int n) { return (n + 3) & ~3; }

/* ---- loading ---- */

typedef struct {
    const uint8_t *base;
    size_t pos, size;
    int ok;
} cursor;

static const void *take(cursor *c, size_t bytes)
{
    c->pos = align_up(c->pos, LPSP_ALIGN);
    if (!c->ok || c->pos > c->size || bytes > c->size - c->pos) {
        c->ok = 0;
        return NULL;
    }
    const void *p = c->base + c->pos;
    c->pos += bytes;
    return p;
}

static lpsp_qmat take_qmat(cursor *c, int rows, int cols)
{
    lpsp_qmat m;
    m.rows = pad4(rows);
    m.cols = pad4(cols);
    m.scale = take(c, (size_t)m.rows * sizeof(float));
    m.data = take(c, (size_t)m.rows * (size_t)m.cols);
    return m;
}

static int in_range(int v, int lo, int hi) { return v >= lo && v <= hi; }

static int parse(lpsp_model *m, size_t size, int max_seq)
{
    uint32_t h[LPSP_HEADER_SIZE / 4];
    memcpy(h, m->blob, sizeof h);
    if (h[0] != LPSP_MAGIC || h[1] != LPSP_VERSION)
        return LPSP_ERR_FORMAT;
    if (h[12] != size)
        return LPSP_ERR_TRUNCATED;

    lpsp_config *c = &m->cfg;
    c->dim = (int)h[2];
    c->hidden_dim = (int)h[3];
    c->n_layers = (int)h[4];
    c->n_heads = (int)h[5];
    c->n_kv_heads = (int)h[6];
    c->vocab_size = (int)h[7];
    c->seq_len = (int)h[8];
    c->max_token_len = (int)h[9];
    int shared = (int)h[10];
    uint32_t token_bytes = h[11];
    memcpy(&c->rope_theta, &h[13], 4);
    memcpy(&c->norm_eps, &h[14], 4);

    if (!in_range(c->dim, 4, 4096) || !in_range(c->hidden_dim, 4, 16384) ||
        !in_range(c->n_layers, 1, 64) || !in_range(c->n_heads, 1, 64) ||
        !in_range(c->n_kv_heads, 1, c->n_heads) ||
        !in_range(c->vocab_size, 260, 1 << 17) ||
        !in_range(c->seq_len, 1, 1 << 14) ||
        !in_range(c->max_token_len, 1, 1024) || c->dim % c->n_heads ||
        c->n_heads % c->n_kv_heads || (c->dim / c->n_heads) % 2 ||
        token_bytes > size || !(c->rope_theta >= 1.0f) || !(c->norm_eps > 0.0f))
        return LPSP_ERR_FORMAT;

    int head_dim = c->dim / c->n_heads;
    int kv_dim = head_dim * c->n_kv_heads;
    cursor cur = {m->blob, LPSP_HEADER_SIZE, size, 1};

    lpsp_tokenizer *t = &m->tok;
    size_t vocab = (size_t)c->vocab_size;
    t->vocab_size = c->vocab_size;
    t->max_token_len = c->max_token_len;
    t->offsets = take(&cur, (vocab + 1) * 4);
    t->sorted = take(&cur, vocab * 4);
    t->merges = take(&cur, vocab * 8);
    t->bytes = take(&cur, token_bytes);
    if (!cur.ok)
        return LPSP_ERR_FORMAT;
    for (size_t i = 0; i < vocab; i++)
        if (t->offsets[i] > t->offsets[i + 1] || t->sorted[i] >= vocab ||
            t->offsets[i + 1] - t->offsets[i] > (uint32_t)c->max_token_len)
            return LPSP_ERR_FORMAT;
    if (t->offsets[vocab] > token_bytes)
        return LPSP_ERR_FORMAT;

    m->layers = calloc((size_t)c->n_layers, sizeof *m->layers);
    if (!m->layers)
        return LPSP_ERR_MEMORY;
    m->embedding = take_qmat(&cur, c->vocab_size, c->dim);
    for (int l = 0; l < c->n_layers; l++) {
        lpsp_layer *y = &m->layers[l];
        y->att_norm = take(&cur, (size_t)c->dim * 4);
        y->wq = take_qmat(&cur, c->dim, c->dim);
        y->wk = take_qmat(&cur, kv_dim, c->dim);
        y->wv = take_qmat(&cur, kv_dim, c->dim);
        y->wo = take_qmat(&cur, c->dim, c->dim);
        y->ffn_norm = take(&cur, (size_t)c->dim * 4);
        y->w1 = take_qmat(&cur, c->hidden_dim, c->dim);
        y->w2 = take_qmat(&cur, c->dim, c->hidden_dim);
        y->w3 = take_qmat(&cur, c->hidden_dim, c->dim);
    }
    m->final_norm = take(&cur, (size_t)c->dim * 4);
    m->classifier = shared ? m->embedding : take_qmat(&cur, c->vocab_size, c->dim);
    if (!cur.ok)
        return LPSP_ERR_FORMAT;

    if (max_seq > 0 && max_seq < c->seq_len)
        c->seq_len = max_seq;
    return LPSP_OK;
}

/* Every buffer is padded to 16 floats so kernels can work on whole quads. The
 * heads are stored with a padded stride, so each one starts aligned. */
static int head_stride(const lpsp_config *c) { return pad4(c->dim / c->n_heads); }

static int alloc_state(lpsp_model *m)
{
    const lpsp_config *c = &m->cfg;
    size_t dim = align_up((size_t)c->dim, 16);
    size_t hidden = align_up((size_t)c->hidden_dim, 16);
    size_t stride = (size_t)head_stride(c);
    size_t heads = align_up(stride * (size_t)c->n_heads, 16);
    size_t half = (size_t)(c->dim / c->n_heads / 2);
    size_t seq = (size_t)c->seq_len;
    size_t rope = align_up(seq * half * 2, 16);
    size_t cache = align_up((size_t)c->n_layers * seq * stride *
                            (size_t)c->n_kv_heads, 16);
    size_t vocab = align_up((size_t)c->vocab_size, 16);
    size_t total = 2 * dim + 2 * hidden + 2 * heads + 2 * align_up(seq, 16) +
                   vocab + rope + 2 * cache;

    float *p = m->state = memalign(LPSP_ALIGN, total * sizeof(float));
    if (!p)
        return LPSP_ERR_MEMORY;
    memset(p, 0, total * sizeof(float));
    m->x = p; p += dim;
    m->xb = p; p += dim;
    m->h1 = p; p += hidden;
    m->h2 = p; p += hidden;
    m->q = p; p += heads;
    m->xb2 = p; p += heads;
    m->att = p; p += align_up(seq, 16);
    m->att_mean = p; p += align_up(seq, 16);
    m->logits = p; p += vocab;
    m->rope = p; p += rope;
    m->k_cache = p; p += cache;
    m->v_cache = p;

    for (size_t i = 0; i < half; i++) {
        /* Single precision throughout: the PSP emulates doubles in software. */
        float freq = powf(c->rope_theta, -(float)i / (float)half);
        for (size_t pos = 0; pos < seq; pos++) {
            float a = (float)pos * freq;
            m->rope[(pos * half + i) * 2] = cosf(a);
            m->rope[(pos * half + i) * 2 + 1] = sinf(a);
        }
    }
    return LPSP_OK;
}

int lpsp_load(lpsp_model *m, const char *path, int max_seq,
              void (*progress)(size_t, size_t, void *), void *user)
{
    memset(m, 0, sizeof *m);
    FILE *f = fopen(path, "rb");
    if (!f)
        return LPSP_ERR_OPEN;
    fseek(f, 0, SEEK_END);
    long end = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (end < LPSP_HEADER_SIZE) {
        fclose(f);
        return LPSP_ERR_FORMAT;
    }
    size_t size = (size_t)end, done = 0;
    m->blob = memalign(LPSP_ALIGN, align_up(size, LPSP_ALIGN));
    if (!m->blob) {
        fclose(f);
        return LPSP_ERR_MEMORY;
    }
    while (done < size) {
        size_t n = size - done < READ_CHUNK ? size - done : READ_CHUNK;
        if (fread((char *)m->blob + done, 1, n, f) != n)
            break;
        done += n;
        if (progress)
            progress(done, size, user);
    }
    fclose(f);

    int err = done == size ? parse(m, size, max_seq) : LPSP_ERR_TRUNCATED;
    if (!err)
        err = alloc_state(m);
    if (err)
        lpsp_free(m);
    return err;
}

void lpsp_free(lpsp_model *m)
{
    free(m->layers);
    free(m->blob);
    free(m->state);
    memset(m, 0, sizeof *m);
}

/* ---- forward pass ---- */

static void rmsnorm(float *out, const float *x, const float *weight, int n, float eps)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++)
        ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++)
        out[i] = weight[i] * x[i] * s;
}

static void matvec(float *out, const lpsp_qmat *w, const float *x)
{
    lpsp_matvec_q8(out, w->data, w->scale, x, w->rows, w->cols);
}

static void embed(float *out, const lpsp_qmat *w, int row)
{
    const int8_t *src = w->data + (size_t)(row & ~3) * (size_t)w->cols + (row & 3);
    float s = w->scale[row];
    for (int c = 0; c < w->cols; c++)
        out[c] = (float)src[4 * c] * s;
}

/* Spreads packed heads out to their padded stride, last head first. */
static void split_heads(float *x, int heads, int head_dim, int stride)
{
    if (stride == head_dim)
        return;
    for (int h = heads - 1; h >= 0; h--) {
        memmove(x + h * stride, x + h * head_dim, (size_t)head_dim * sizeof *x);
        for (int i = head_dim; i < stride; i++)
            x[h * stride + i] = 0.0f;
    }
}

static void rotate(float *x, const float *rope, int heads, int head_dim, int stride)
{
    for (int h = 0; h < heads; h++, x += stride)
        for (int i = 0; i < head_dim; i += 2) {
            float a = x[i], b = x[i + 1], co = rope[i], si = rope[i + 1];
            x[i] = a * co - b * si;
            x[i + 1] = a * si + b * co;
        }
}

static void attention(lpsp_model *m, int l, int pos)
{
    const lpsp_config *c = &m->cfg;
    const lpsp_layer *y = &m->layers[l];
    int head_dim = c->dim / c->n_heads, stride = head_stride(c);
    int kv_stride = stride * c->n_kv_heads, rep = c->n_heads / c->n_kv_heads;
    size_t base = (size_t)l * (size_t)c->seq_len * (size_t)kv_stride;
    float *keys = m->k_cache + base, *values = m->v_cache + base;
    float *k = keys + pos * kv_stride, *v = values + pos * kv_stride;
    const float *rope = m->rope + pos * head_dim;
    float norm = 1.0f / sqrtf((float)head_dim);
    float share = 1.0f / (float)c->n_heads;

    /* xb2 has room for the padded rows of every head, the caches may not. */
    matvec(m->xb2, &y->wk, m->xb);
    split_heads(m->xb2, c->n_kv_heads, head_dim, stride);
    rotate(m->xb2, rope, c->n_kv_heads, head_dim, stride);
    memcpy(k, m->xb2, (size_t)kv_stride * sizeof *k);
    matvec(m->xb2, &y->wv, m->xb);
    split_heads(m->xb2, c->n_kv_heads, head_dim, stride);
    memcpy(v, m->xb2, (size_t)kv_stride * sizeof *v);
    matvec(m->q, &y->wq, m->xb);
    split_heads(m->q, c->n_heads, head_dim, stride);
    rotate(m->q, rope, c->n_heads, head_dim, stride);

    if (m->on_layer)
        memset(m->att_mean, 0, (size_t)(pos + 1) * sizeof(float));
    for (int h = 0; h < c->n_heads; h++) {
        const float *q = m->q + h * stride;
        float *out = m->xb2 + h * stride;
        int off = h / rep * stride;
        for (int t = 0; t <= pos; t++)
            m->att[t] = lpsp_dot(q, keys + t * kv_stride + off, stride) * norm;
        lpsp_softmax(m->att, pos + 1);
        if (m->on_layer)
            lpsp_axpy(m->att_mean, share, m->att, pad4(pos + 1));
        memset(out, 0, (size_t)stride * sizeof *out);
        for (int t = 0; t <= pos; t++)
            lpsp_axpy(out, m->att[t], values + t * kv_stride + off, stride);
    }
    if (stride != head_dim)
        for (int h = 1; h < c->n_heads; h++)
            memmove(m->xb2 + h * head_dim, m->xb2 + h * stride,
                    (size_t)head_dim * sizeof(float));
    matvec(m->xb, &y->wo, m->xb2);
}

static void feed_forward(lpsp_model *m, int l)
{
    const lpsp_layer *y = &m->layers[l];
    matvec(m->h1, &y->w1, m->xb);
    matvec(m->h2, &y->w3, m->xb);
    lpsp_silu_mul(m->h1, m->h2, y->w1.rows);
    matvec(m->xb, &y->w2, m->h1);
}

float *lpsp_lens(lpsp_model *m, const float *x)
{
    rmsnorm(m->xb, x, m->final_norm, m->cfg.dim, m->cfg.norm_eps);
    matvec(m->logits, &m->classifier, m->xb);
    return m->logits;
}

float *lpsp_forward(lpsp_model *m, int token, int pos, int want_logits)
{
    int dim = m->cfg.dim;
    float eps = m->cfg.norm_eps;
    embed(m->x, &m->embedding, token);
    for (int l = 0; l < m->cfg.n_layers; l++) {
        rmsnorm(m->xb, m->x, m->layers[l].att_norm, dim, eps);
        attention(m, l, pos);
        for (int i = 0; i < dim; i++)
            m->x[i] += m->xb[i];
        rmsnorm(m->xb, m->x, m->layers[l].ffn_norm, dim, eps);
        feed_forward(m, l);
        for (int i = 0; i < dim; i++)
            m->x[i] += m->xb[i];
        if (m->on_layer)
            m->on_layer(m, l, m->user);
    }
    return want_logits ? lpsp_lens(m, m->x) : NULL;
}
