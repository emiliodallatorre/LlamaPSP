/* Command-line version for development machines: asks the model one question, or
 * lets it continue a text. */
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
    const char *prompt = "What are you?", *text = NULL;
    int steps = 256;
    lpsp_sampler sampler = {0.7f, 0.9f, 1};
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [-p QUESTION | -c TEXT TO CONTINUE] [-n TOKENS]"
                        " [-t TEMPERATURE] [-k TOP_P] [-s SEED]\n", argv[0]);
        return 1;
    }
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-p")) prompt = argv[i + 1];
        else if (!strcmp(argv[i], "-c")) text = argv[i + 1];
        else if (!strcmp(argv[i], "-n")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-t")) sampler.temperature = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-k")) sampler.top_p = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-s")) sampler.rng = (uint32_t)atoi(argv[i + 1]) | 1u;
    }

    lpsp_model m;
    int err = lpsp_load(&m, argv[1], 2048, NULL, NULL);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], lpsp_strerror(err));
        return 1;
    }
    int seq = m.cfg.seq_len, ids[1024];
    char *buf = malloc((size_t)m.cfg.max_token_len + 1);
    int n = text ? lpsp_encode(&m.tok, text, ids, 1024)
                 : lpsp_encode_chat(&m.tok, prompt, 1, ids, 1024);
    if (!n)
        return 1;
    int token = ids[0], pos = 0;
    double start = now();
    for (; pos < seq && pos < n - 1 + steps; pos++) {
        float *logits = lpsp_forward(&m, token, pos, pos + 1 >= n);
        token = logits ? lpsp_sample(&sampler, logits, m.cfg.vocab_size) : ids[pos + 1];
        if (logits && (token == LPSP_END || token == LPSP_EOT))
            break;
        if (logits)
            fwrite(buf, 1, (size_t)lpsp_decode(&m.tok, token, buf), stdout);
        fflush(stdout);
    }
    fprintf(stderr, "\n%.1f tokens/s\n", (double)pos / (now() - start));
    free(buf);
    lpsp_free(&m);
    return 0;
}
