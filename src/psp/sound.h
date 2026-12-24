/* The chirp of a letter being typed. */
#ifndef SOUND_H
#define SOUND_H

void sound_init(void); /* without a free sound channel, chirps are silent */

/* sure: 0 to 1. The surer, the higher the pitch. */
void sound_chirp(float sure);

#endif
