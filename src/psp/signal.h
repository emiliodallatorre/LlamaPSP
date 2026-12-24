/* The full-screen view of the neurons: a row for each of 16 layers, and in every
 * row 48 glyphs that each stand for a group of neurons, as bright as they are
 * active. */
#ifndef SIGNAL_H
#define SIGNAL_H

#define SIGNAL_ROWS 16
#define SIGNAL_ROW_H 15 /* leaves room for a line of text below */

/* Takes in what the model did since the last call, dt seconds ago. */
void signal_update(float dt);
void signal_draw(void);

#endif
