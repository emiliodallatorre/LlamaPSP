/* The model at work, on a thread of its own, leaving everything it thinks where
 * the screen can see it. */
#ifndef MIND_H
#define MIND_H

#include "lpsp.h"
#include "page.h"

#define MIND_SEQ 768   /* the most tokens a conversation can have */
#define MIND_LAYERS 32
#define MIND_COLS 48   /* the neurons of a layer are shown in this many groups */
#define MIND_TOP 8

typedef struct {
    int id;
    float p;
} guess;

typedef enum { READING, THINKING, WAITING } mind_state;
typedef enum { NOT_ENDED, FINISHED, FULL } mind_end;

/* Written by the thread, read by the screen. */
typedef struct {
    lpsp_model *model;
    volatile mind_state state;
    volatile mind_end end; /* why it can't go on, if it can't */

    int ids[MIND_SEQ]; /* the conversation */
    unsigned char kinds[MIND_SEQ];
    float sure[MIND_SEQ]; /* how likely it found the tokens of its answers */
    volatile int count;
    volatile int done; /* how many of them it has read */

    guess top[MIND_TOP]; /* the most likely next tokens */
    volatile int pick;   /* which of them it chose, or -1 before the first */

    /* From the token it read last, updated layer by layer. */
    volatile int layer;                       /* the last layer to finish */
    volatile unsigned beats;                  /* goes up with every layer */
    float neurons[MIND_LAYERS][MIND_COLS];    /* activity, 0 (least) to 1 (most) */
    float focus[MIND_SEQ];   /* attention to each token, 0 to 1; needs no reset */
    float focus_sum;         /* what focus adds up to */
    guess lens[MIND_LAYERS]; /* what it would say if it stopped at a layer */
    volatile int lens_layers; /* how many of those are up to date */

    int read_tokens, write_tokens;
    unsigned read_us, write_us;
} mind;
extern mind mind_now;

int mind_init(lpsp_model *m); /* 0 on success */
void mind_reset(void);        /* forgets the conversation */

/* These work while it is WAITING, and are ignored otherwise. */
void mind_ask(const char *text);
void mind_take(int id); /* puts a token in its mouth */
void mind_undo(void);   /* takes the last token back */
void mind_run(void);    /* lets it go on by itself */

void mind_pause(void);
void mind_heat(float temperature);
void mind_lens(int on); /* also keep lens up to date; makes it slower */

/* Adds a line about the conversation's speed to benchmark.txt. */
void mind_log(void);
/* Times the engine. The report is also added to benchmark.txt. */
void benchmark(char *report, int size);

#endif
