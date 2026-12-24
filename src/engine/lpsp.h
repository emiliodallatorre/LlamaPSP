/* LlamaPSP inference engine: Llama-architecture models with int8 weights. */
#ifndef LPSP_H
#define LPSP_H

#include <stddef.h>
#include <stdint.h>

#define LPSP_MAGIC 0x5053504cu /* "LPSP" */
#define LPSP_VERSION 2u
#define LPSP_HEADER_SIZE 64
#define LPSP_ALIGN 64

/* The special tokens. Any other id stands for a piece of text. */
#define LPSP_EOT 0   /* end of text */
#define LPSP_START 1 /* opens a chat message */
#define LPSP_END 2   /* closes it */
#define LPSP_PAD 3
#define LPSP_SPECIALS 4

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
    float rope_theta, norm_eps;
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

/* Byte-level BPE. Tokens are numbered in the order they were learned, so a
 * lower id also means that its merge comes first. */
typedef struct {
    const uint32_t *offsets; /* vocab_size + 1 entries into bytes */
    const uint32_t *sorted;  /* token ids ordered by their bytes */
    const uint32_t *merges;  /* the two tokens each one is made of, or ~0 */
    const char *bytes;
    int vocab_size, max_token_len;
} lpsp_tokenizer;

typedef struct lpsp_model {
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

    /* Optional: called after every layer of lpsp_forward, to watch the model
     * think. At that point x is the state the layer hands on, h1 the output of
     * its hidden_dim neurons, and att_mean[0..pos] how much attention it paid to
     * each token (averaged over its heads). xb and logits are free to use. */
    void (*on_layer)(struct lpsp_model *m, int layer, void *user);
    void *user;
    float *att_mean;
} lpsp_model;

/* Loads a .lpsp file. max_seq caps the context length (0 = model default). */
int lpsp_load(lpsp_model *m, const char *path, int max_seq,
              void (*progress)(size_t done, size_t total, void *user),
              void *user);
void lpsp_free(lpsp_model *m);

/* Runs one token at position pos. Returns the logits, or NULL if want_logits is
 * 0, which skips the classifier (over half the work for small models). */
float *lpsp_forward(lpsp_model *m, int token, int pos, int want_logits);

/* What the model would say if it stopped thinking at state x (dim floats): the
 * logits for the next token, in m->logits. */
float *lpsp_lens(lpsp_model *m, const float *x);

/* Encodes text, writing at most max tokens. Returns the count. */
int lpsp_encode(const lpsp_tokenizer *t, const char *text, int *out, int max);

/* Encodes a user message in the model's chat format, up to where its answer
 * starts. For a follow-up, pass first = 0: this also closes the last answer. A
 * message that doesn't fit is cut short. Returns the count, 0 if max is too
 * small for even an empty message. */
int lpsp_encode_chat(const lpsp_tokenizer *t, const char *text, int first,
                     int *out, int max);

/* Returns the bytes of a token, NUL-terminated in buf (at least
 * max_token_len + 1 bytes), and their count: 0 for special tokens. A character
 * outside ASCII can be split between tokens. */
int lpsp_decode(const lpsp_tokenizer *t, int token, char *buf);

typedef struct {
    float temperature; /* 0 = greedy */
    float top_p;       /* 1 = off */
    uint32_t rng;      /* must not be 0 */
} lpsp_sampler;

/* Picks a token. */
int lpsp_sample(lpsp_sampler *s, const float *logits, int n);

/* Finds the k most likely tokens, best first, and their exact probabilities.
 * work has room for n floats (rounded up to 4) and is 16-byte aligned. */
void lpsp_top(const float *logits, int n, float temperature, int k, int *ids,
              float *probs, float *work);

#endif
