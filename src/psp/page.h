/* Turns the conversation's tokens into lines of characters. Plain C, so the
 * tests can run it on a computer. */
#ifndef PAGE_H
#define PAGE_H

#include "lpsp.h"

/* What a token in the conversation is. */
enum { FORMAT, USER, MODEL, FORCED };

#define PAGE_CHARS 8192
#define PAGE_LINES 1024

typedef struct {
    unsigned char code[PAGE_CHARS]; /* Latin-1 */
    short owner[PAGE_CHARS];        /* the token it came from, or -1 */
    short start[PAGE_LINES + 1];    /* line i is start[i] up to start[i + 1] */
    int length, lines;
} page;

void page_build(page *p, const lpsp_tokenizer *t, const int *ids,
                const unsigned char *kinds, int count, int width);

/* The token of the last letter from position from up to to, or -1 if there are
 * only spaces and the app's own marks. */
int page_letter(const page *p, int from, int to);

/* Reads one character of UTF-8 as Latin-1, or a lookalike. Returns its length,
 * or 0 if the text ends in the middle of it. */
int page_char(const char *s, int n, unsigned char *code);

/* A token as a label of at most max - 1 characters: a dot stands for the space
 * before a word, and an arrow for a new line. codes: how to draw the two. */
void page_label(const lpsp_tokenizer *t, int id, char *out, int max,
                char space, char newline);

#endif
