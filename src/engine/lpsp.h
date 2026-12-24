/* LlamaPSP inference engine: Llama-architecture models with int8 weights. */
#ifndef LPSP_H
#define LPSP_H

#include <stddef.h>
#include <stdint.h>

#define LPSP_MAGIC 0x5053504cu /* "LPSP" */
#define LPSP_VERSION 1u
#define LPSP_HEADER_SIZE 64
#define LPSP_ALIGN 64

#define LPSP_BOS 1
#define LPSP_EOS 2

enum {
    LPSP_OK = 0,
    LPSP_ERR_OPEN = -1,
    LPSP_ERR_FORMAT = -2,
    LPSP_ERR_TRUNCATED = -3,
    LPSP_ERR_MEMORY = -4
};

const char *lpsp_strerror(int err);

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads;
    int vocab_size, seq_len, max_token_len;
} lpsp_config;

/* An int8 matrix in the block layout described in kernels.h. */
typedef struct {
    const float *scale;
    const int8_t *data;
    int rows, cols; /* padded to multiples of 4 */
} lpsp_qmat;

typedef struct {
    const float *att_norm, *ffn_norm;
    lpsp_qmat wq, wk, wv, wo, w1, w2, w3;
} lpsp_layer;

typedef struct {
    const float *scores;
    const uint32_t *offsets; /* vocab_size + 1 entries into bytes */
    const uint32_t *sorted;  /* token ids ordered by their bytes */
    const char *bytes;
    int vocab_size, max_token_len;
} lpsp_tokenizer;

typedef struct {
    lpsp_config cfg; /* seq_len may be lowered by the max_seq argument */
    lpsp_tokenizer tok;
    lpsp_qmat embedding, classifier; /* the same matrix when shared */
    const float *final_norm;
    lpsp_layer *layers;
    void *blob;  /* the whole model file */
    void *state; /* one allocation behind every pointer below */
    float *x, *xb, *xb2, *h1, *h2, *q, *att, *logits;
    float *rope;            /* [seq][head_dim/2][cos, sin] */
    float *k_cache, *v_cache; /* [layer][seq][kv_dim] */
} lpsp_model;

/* Loads a .lpsp file. max_seq caps the context length (0 = model default). */
int lpsp_load(lpsp_model *m, const char *path, int max_seq,
              void (*progress)(size_t done, size_t total, void *user),
              void *user);
void lpsp_free(lpsp_model *m);

/* Runs one token at position pos. Returns the logits, or NULL if want_logits is
 * 0, which skips the classifier (over half the work for small models). */
float *lpsp_forward(lpsp_model *m, int token, int pos, int want_logits);

/* Encodes text, writing at most max tokens including BOS. Returns the count. */
int lpsp_encode(const lpsp_tokenizer *t, const char *text, int *out, int max);

/* Returns the bytes of a token, NUL-terminated in buf (at least
 * max_token_len + 1 bytes), and their count. prev is the token before it. */
int lpsp_decode(const lpsp_tokenizer *t, int prev, int token, char *buf);

typedef struct {
    float temperature; /* 0 = greedy */
    float top_p;       /* 1 = off */
    uint32_t rng;      /* must not be 0 */
} lpsp_sampler;

/* Picks a token. Overwrites the logits. */
int lpsp_sample(lpsp_sampler *s, float *logits, int n);

#endif
