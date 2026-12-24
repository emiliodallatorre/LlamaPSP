#include "lpsp.h"

#include <string.h>

static int token_len(const lpsp_tokenizer *t, int id)
{
    return (int)(t->offsets[id + 1] - t->offsets[id]);
}

/* Finds the token spelled a followed by b, or -1. */
static int find(const lpsp_tokenizer *t, const char *a, int na, const char *b, int nb)
{
    int lo = 0, hi = t->vocab_size - 1, n = na + nb;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, id = (int)t->sorted[mid];
        const char *s = t->bytes + t->offsets[id];
        int len = token_len(t, id), cmp;
        cmp = memcmp(a, s, (size_t)(na < len ? na : len));
        if (!cmp && len > na) {
            int rest = len - na;
            cmp = memcmp(b, s + na, (size_t)(nb < rest ? nb : rest));
        }
        if (!cmp)
            cmp = n - len;
        if (!cmp)
            return id;
        if (cmp < 0)
            hi = mid - 1;
        else
            lo = mid + 1;
    }
    return -1;
}

static int utf8_len(const char *s)
{
    unsigned char c = (unsigned char)*s;
    int n = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
    for (int i = 1; i < n; i++)
        if (((unsigned char)s[i] & 0xc0) != 0x80)
            return i;
    return n;
}

int lpsp_encode(const lpsp_tokenizer *t, const char *text, int *out, int max)
{
    int n = 0;
    if (max < 1)
        return 0;
    out[n++] = LPSP_BOS;
    if (!*text)
        return n;
    int space = find(t, " ", 1, "", 0);
    if (space >= 0 && n < max)
        out[n++] = space;

    while (*text && n < max) {
        int len = utf8_len(text);
        int id = find(t, text, len, "", 0);
        if (id >= 0)
            out[n++] = id;
        else /* bytes with no token of their own follow the 3 special tokens */
            for (int i = 0; i < len && n < max; i++)
                out[n++] = (unsigned char)text[i] + 3;
        text += len;
    }

    for (;;) {
        int best = -1, at = -1;
        float score = -1e10f;
        for (int i = 1; i + 1 < n; i++) {
            int a = out[i], b = out[i + 1];
            int id = find(t, t->bytes + t->offsets[a], token_len(t, a),
                          t->bytes + t->offsets[b], token_len(t, b));
            if (id >= 0 && t->scores[id] > score) {
                score = t->scores[id];
                best = id;
                at = i;
            }
        }
        if (at < 0)
            return n;
        out[at] = best;
        memmove(out + at + 1, out + at + 2, (size_t)(n - at - 2) * sizeof *out);
        n--;
    }
}

static int hex(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

int lpsp_decode(const lpsp_tokenizer *t, int prev, int token, char *buf)
{
    const char *s = t->bytes + t->offsets[token];
    int len = token_len(t, token);
    if (token == LPSP_BOS || token == LPSP_EOS)
        len = 0;
    if (prev == LPSP_BOS && len && *s == ' ') {
        s++;
        len--;
    }
    if (len == 6 && !memcmp(s, "<0x", 3) && s[5] == '>' && hex(s[3]) >= 0 &&
        hex(s[4]) >= 0) {
        buf[0] = (char)(hex(s[3]) * 16 + hex(s[4]));
        len = 1;
    } else {
        memcpy(buf, s, (size_t)len);
    }
    buf[len] = '\0';
    return len;
}
