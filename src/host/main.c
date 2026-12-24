/* Command-line story generator for development machines. */
#define _POSIX_C_SOURCE 200809L
#include "lpsp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const char *prompt = "Once upon a time";
    int steps = 256;
    lpsp_sampler sampler = {0.8f, 0.9f, 1};
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [-p PROMPT] [-n TOKENS] [-t TEMPERATURE]"
                        " [-k TOP_P] [-s SEED]\n", argv[0]);
        return 1;
    }
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-p")) prompt = argv[i + 1];
        else if (!strcmp(argv[i], "-n")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-t")) sampler.temperature = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-k")) sampler.top_p = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-s")) sampler.rng = (uint32_t)atoi(argv[i + 1]) | 1u;
    }

    lpsp_model m;
    int err = lpsp_load(&m, argv[1], 0, NULL, NULL);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], lpsp_strerror(err));
        return 1;
    }
    int seq = m.cfg.seq_len;
    int *prompt_ids = malloc((size_t)seq * sizeof *prompt_ids);
    char *buf = malloc((size_t)m.cfg.max_token_len + 1);
    int n = lpsp_encode(&m.tok, prompt, prompt_ids, seq);
    int token = prompt_ids[0], pos = 0;
    double start = now();
    if (steps > seq)
        steps = seq;
    for (; pos < steps; pos++) {
        float *logits = lpsp_forward(&m, token, pos, pos + 1 >= n);
        int next = logits ? lpsp_sample(&sampler, logits, m.cfg.vocab_size)
                          : prompt_ids[pos + 1];
        if (next == LPSP_BOS || next == LPSP_EOS)
            break;
        fwrite(buf, 1, (size_t)lpsp_decode(&m.tok, token, next, buf), stdout);
        fflush(stdout);
        token = next;
    }
    fprintf(stderr, "\n%.1f tokens/s\n", (double)pos / (now() - start));
    free(buf);
    free(prompt_ids);
    lpsp_free(&m);
    return 0;
}
