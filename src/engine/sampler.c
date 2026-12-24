#include "lpsp.h"
#include "kernels.h"

#include <math.h>

/* Tokens this far below the best one (in nats, after temperature) get no
 * chance at all: their combined probability is negligible. */
#define CUTOFF 20.0f
#define MAX_CANDIDATES 256

static float random01(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return (float)(*s >> 8) / 16777216.0f;
}

int lpsp_sample(lpsp_sampler *s, const float *logits, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (logits[i] > logits[best])
            best = i;
    if (s->temperature <= 0.0f)
        return best;

    /* Keep the most likely tokens, sorted. Almost every logit fails the first
     * comparison, so this is one cheap pass over the vocabulary. */
    int id[MAX_CANDIDATES], count = 0;
    float p[MAX_CANDIDATES], sum = 0.0f;
    float floor = logits[best] - CUTOFF * s->temperature;
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (v < floor || (count == MAX_CANDIDATES && v <= p[count - 1]))
            continue;
        int j = count < MAX_CANDIDATES ? count++ : count - 1;
        for (; j > 0 && p[j - 1] < v; j--) {
            p[j] = p[j - 1];
            id[j] = id[j - 1];
        }
        p[j] = v;
        id[j] = i;
    }

    float top = p[0], inv = 1.0f / s->temperature;
    for (int i = 0; i < count; i++)
        sum += p[i] = expf((p[i] - top) * inv);
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        float limit = s->top_p * sum, acc = 0.0f;
        for (int i = 0; i < count; i++) {
            acc += p[i];
            if (acc > limit) {
                count = i + 1;
                sum = acc;
                break;
            }
        }
    }
    float r = random01(&s->rng) * sum;
    for (int i = 0; i < count; i++) {
        r -= p[i];
        if (r < 0.0f)
            return id[i];
    }
    return id[count - 1];
}

void lpsp_top(const float *logits, int n, float temperature, int k, int *ids,
              float *probs, float *work)
{
    /* Greedy is the limit of a very low temperature. */
    float inv = 1.0f / (temperature > 0.02f ? temperature : 0.02f);
    for (int i = 0; i < n; i++)
        work[i] = logits[i] * inv;
    lpsp_softmax(work, n);
    int count = 0;
    for (int i = 0; i < n; i++) {
        float v = work[i];
        if (count == k && v <= probs[k - 1])
            continue;
        int j = count < k ? count++ : k - 1;
        for (; j > 0 && probs[j - 1] < v; j--) {
            probs[j] = probs[j - 1];
            ids[j] = ids[j - 1];
        }
        probs[j] = v;
        ids[j] = i;
    }
}
