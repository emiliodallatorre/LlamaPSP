/* Runs the model on its own thread, so the screen stays responsive. */
#ifndef STORY_H
#define STORY_H

#include "lpsp.h"

#define STORY_MAX 8192

typedef enum { STORY_READING, STORY_WRITING, STORY_DONE } story_phase;

typedef struct {
    char text[STORY_MAX];
    volatile int length;
    volatile story_phase phase;
    volatile int tokens;        /* generated so far, not counting the prompt */
    volatile unsigned write_us; /* time spent generating them */
    volatile int prompt_tokens;
    volatile unsigned prompt_us;
    volatile int cut_short; /* ran out of context before the story ended */
} story;

/* Starts a story; any previous one must have been stopped. 0 on success. */
int story_start(story *s, lpsp_model *m, const char *prompt, float temperature,
                unsigned seed);
void story_stop(void); /* waits for the thread to finish */

/* Appends the speed of a finished story to benchmark.txt. */
void story_log(const story *s);

/* Times the engine and its main kernel, writing the report to benchmark.txt. */
void benchmark(lpsp_model *m, char *report, int size);

#endif
