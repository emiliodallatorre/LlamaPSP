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

/* ---- splitting text into words, as GPT-2 does ---- */

typedef enum { NOTHING, SPACE, LETTER, DIGIT, OTHER } kind;

/* Classifies the character at s, and gives its length. */
static kind classify(const char *s, int *len)
{
    unsigned c = (unsigned char)*s;
    *len = 1;
    if (!c)
        return NOTHING;
    if (c == ' ' || (c >= '\t' && c <= '\r'))
        return SPACE;
    if (c >= '0' && c <= '9')
        return DIGIT;
    if ((c | 32) >= 'a' && (c | 32) <= 'z')
        return LETTER;
    if (c < 0xc0)
        return OTHER;
    int n = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : 2;
    unsigned code = c & (0x7fu >> n);
    for (int i = 1; i < n; i++) {
        if (((unsigned char)s[i] & 0xc0) != 0x80)
            return OTHER;
        code = code << 6 | ((unsigned char)s[i] & 0x3fu);
    }
    *len = n;
    /* Not the whole of Unicode, but enough for European text. */
    if (code == 0xa0 || (code >= 0x2000 && code <= 0x200a) || code == 0x3000)
        return SPACE;
    if ((code < 0xc0 && code != 0xaa && code != 0xb5 && code != 0xba) ||
        code == 0xd7 || code == 0xf7 || (code >= 0x2000 && code < 0x2c00) ||
        (code >= 0x3001 && code <= 0x3004) || code >= 0x1f000)
        return OTHER;
    return LETTER;
}

/* The length of an ending like 's or 'll, or 0. */
static int contraction(const char *s)
{
    static const char *const endings[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    for (size_t i = 0; i < sizeof endings / sizeof *endings; i++)
        if (!strncmp(s, endings[i], strlen(endings[i])))
            return (int)strlen(endings[i]);
    return 0;
}

/* The length of the first word of a non-empty text. */
static int word_len(const char *s)
{
    int len, n = 0, last = 0;
    kind k = classify(s, &len);
    if (k == SPACE) {
        while (classify(s + n, &len) == SPACE) {
            last = len;
            n += len;
        }
        if (!s[n])
            return n;
        if (n > last) /* the last space belongs to the next word */
            return n - last;
        if (*s != ' ')
            return n;
        k = classify(s + 1, &len);
        if (k == DIGIT) /* digits are always on their own */
            return 1;
        n = 1;
    } else if (k == DIGIT) {
        return 1;
    } else if (contraction(s)) {
        return contraction(s);
    }
    while (classify(s + n, &len) == k)
        n += len;
    return n;
}

/* Writes the tokens of one word to out. */
static int encode_word(const lpsp_tokenizer *t, const char *s, int len, int *out, int max)
{
    int n = 0;
    for (; n < len && n < max; n++) {
        int id = find(t, s + n, 1, "", 0);
        out[n] = id < 0 ? LPSP_PAD : id;
    }
    for (;;) {
        int best = t->vocab_size, at = -1;
        for (int i = 0; i + 1 < n; i++) {
            int a = out[i], b = out[i + 1];
            int id = find(t, t->bytes + t->offsets[a], token_len(t, a),
                          t->bytes + t->offsets[b], token_len(t, b));
            if (id >= 0 && id < best && t->merges[2 * id] == (uint32_t)a &&
                t->merges[2 * id + 1] == (uint32_t)b) {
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

int lpsp_encode(const lpsp_tokenizer *t, const char *text, int *out, int max)
{
    int word[256], n = 0;
    while (*text && n < max) {
        int len = word_len(text);
        if (len > 256)
            len = 256;
        /* Merged before it is cut to size: a word starts out as one per byte. */
        int count = encode_word(t, text, len, word, 256);
        if (count > max - n)
            count = max - n;
        memcpy(out + n, word, (size_t)count * sizeof *out);
        n += count;
        text += len;
    }
    return n;
}

int lpsp_encode_chat(const lpsp_tokenizer *t, const char *text, int first,
                     int *out, int max)
{
    int head[24], tail[24], h = 0, e = 0;
    if (!first) {
        head[h++] = LPSP_END;
        h += lpsp_encode(t, "\n", head + h, 4);
    }
    head[h++] = LPSP_START;
    h += lpsp_encode(t, "user\n", head + h, 8);
    tail[e++] = LPSP_END;
    e += lpsp_encode(t, "\n", tail + e, 4);
    tail[e++] = LPSP_START;
    e += lpsp_encode(t, "assistant\n", tail + e, 12);
    if (h + e > max)
        return 0;
    memcpy(out, head, (size_t)h * sizeof *out);
    h += lpsp_encode(t, text, out + h, max - h - e);
    memcpy(out + h, tail, (size_t)e * sizeof *out);
    return h + e;
}

int lpsp_decode(const lpsp_tokenizer *t, int token, char *buf)
{
    int len = token < LPSP_SPECIALS ? 0 : token_len(t, token);
    memcpy(buf, t->bytes + t->offsets[token], (size_t)len);
    buf[len] = '\0';
    return len;
}
