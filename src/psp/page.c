#include "page.h"

#include <string.h>

int page_char(const char *s, int n, unsigned char *code)
{
    static const struct { unsigned from; unsigned char to; } alike[] = {
        {0x2010, '-'}, {0x2011, '-'}, {0x2012, '-'}, {0x2013, '-'}, {0x2014, '-'},
        {0x2018, '\''}, {0x2019, '\''}, {0x201c, '"'}, {0x201d, '"'}, {0x2022, 0xb7},
        {0x2026, 0xb7}, {0x2212, '-'}, {0x202f, ' '}, {0x2009, ' '}};
    unsigned c = (unsigned char)*s;
    if (c < 0x80) {
        *code = (unsigned char)(c == '\t' ? ' ' : c);
        return 1;
    }
    int len = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
    *code = '?';
    if (len == 1)
        return 1;
    c &= 0x7fu >> len;
    for (int i = 1; i < len; i++) {
        if (i == n)
            return 0;
        if (((unsigned char)s[i] & 0xc0) != 0x80)
            return i;
        c = c << 6 | ((unsigned char)s[i] & 0x3fu);
    }
    if (c >= 0xa0 && c <= 0xff)
        *code = (unsigned char)(c == 0xa0 ? ' ' : c);
    for (size_t i = 0; i < sizeof alike / sizeof *alike; i++)
        if (alike[i].from == c)
            *code = alike[i].to;
    return len;
}

static void put(page *p, unsigned char code, int owner)
{
    if (p->length < PAGE_CHARS) {
        p->code[p->length] = code;
        p->owner[p->length++] = (short)owner;
    }
}

static void wrap(page *p, int width)
{
    int line = 0, space = -1; /* where this line starts, and could be broken */
    p->lines = 0;
    p->start[p->lines++] = 0;
    for (int i = 0; i < p->length && p->lines < PAGE_LINES; i++) {
        if (p->code[i] == '\n') {
            p->start[p->lines++] = (short)(line = i + 1);
            space = -1;
        } else if (p->code[i] == ' ') {
            space = i; /* may hang over the edge */
        } else if (i - line >= width) {
            line = space >= line ? space + 1 : i;
            p->start[p->lines++] = (short)line;
            space = -1;
        }
    }
    p->start[p->lines] = (short)p->length;
}

void page_build(page *p, const lpsp_tokenizer *t, const int *ids,
                const unsigned char *kinds, int count, int width)
{
    char bytes[8 + 256];
    int n = 0, last = FORMAT;
    p->length = 0;
    for (int i = 0; i < count; i++) {
        int kind = kinds[i];
        if (kind != FORMAT && last == FORMAT) {
            if (p->length) {
                put(p, '\n', -1);
                put(p, '\n', -1);
            }
            if (kind == USER) {
                put(p, '>', -1);
                put(p, ' ', -1);
            }
            n = 0;
        }
        last = kind;
        if (kind == FORMAT || t->offsets[ids[i] + 1] - t->offsets[ids[i]] > 255)
            continue;
        n += lpsp_decode(t, ids[i], bytes + n);
        int at = 0, len;
        unsigned char code;
        while (at < n && (len = page_char(bytes + at, n - at, &code)) > 0) {
            put(p, code, i);
            at += len;
        }
        n -= at; /* the start of a character that the next token finishes */
        memmove(bytes, bytes + at, (size_t)n);
    }
    wrap(p, width);
}

int page_letter(const page *p, int from, int to)
{
    for (int c = to - 1; c >= from; c--)
        if (p->owner[c] >= 0 && p->code[c] != ' ' && p->code[c] != '\n')
            return p->owner[c];
    return -1;
}

void page_label(const lpsp_tokenizer *t, int id, char *out, int max,
                char space, char newline)
{
    if (id < LPSP_SPECIALS) {
        strncpy(out, "[END]", (size_t)max);
        out[max - 1] = '\0';
        return;
    }
    const char *s = t->bytes + t->offsets[id];
    int n = (int)(t->offsets[id + 1] - t->offsets[id]), i = 0, len;
    unsigned char code;
    for (; n > 0 && i < max - 1; s += len, n -= len) {
        len = page_char(s, n, &code);
        if (!len)
            len = n;
        out[i++] = (char)(code == ' ' ? space : code == '\n' ? newline : code);
    }
    out[i] = '\0';
}
