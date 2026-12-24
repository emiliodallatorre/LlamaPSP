/* Code rain made of what goes on in the model: 16 rows by 48 columns, where every
 * glyph is a group of neurons and is as bright as they are active. */
#ifndef RAIN_H
#define RAIN_H

#define RAIN_ROWS 16
#define RAIN_COLS 48

/* Moves on by dt seconds. energy: 0 to 1, how much rain falls. */
void rain_fall(float dt, float energy);

/* Instead of falling, shows the signal itself pass through the layers. */
void rain_signal(float dt);

/* Feeds it from raw bytes, before there is a model to look at. */
void rain_bytes(const signed char *bytes, int n);

/* row_h: the height of a row in pixels. */
void rain_draw(float brightness, int row_h);

#endif
