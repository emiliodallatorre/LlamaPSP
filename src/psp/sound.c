#include "sound.h"

#include <math.h>
#include <pspaudio.h>
#include <stdlib.h>

#define RATE 44100
#define SAMPLES 768 /* 17 ms; the hardware wants a multiple of 64 */
#define NOTES 8
#define CHANNELS 2 /* so that a chirp can start before the last one ends */

static short __attribute__((aligned(64))) notes[NOTES][SAMPLES];
static int channels[CHANNELS];

void sound_init(void)
{
    /* A pentatonic scale: no two chirps in a row sound wrong together. */
    static const float scale[NOTES] = {1.0f, 1.125f, 1.25f, 1.5f, 1.667f, 2.0f, 2.25f, 2.5f};
    for (int i = 0; i < NOTES; i++) {
        float phase = 0.0f;
        for (int k = 0; k < SAMPLES; k++) {
            float t = (float)k / RATE;
            float attack = t < 0.0005f ? t / 0.0005f : 1.0f;
            float end = (float)(SAMPLES - 1 - k) / (SAMPLES - 1); /* down to exactly 0 */
            float fall = expf(-t / 0.0045f) * end;
            float click = expf(-t / 0.0008f) * ((float)(rand() % 2001 - 1000) / 1000.0f);
            /* The pitch drops a little, like a bird's. */
            phase += 880.0f * scale[i] * (1.0f + 0.35f * expf(-t / 0.003f)) / RATE;
            phase -= (float)(int)phase;
            notes[i][k] = (short)(attack * (sinf(6.2831853f * phase) * fall + 0.35f * click * end) *
                                  9000.0f);
        }
    }
    for (int i = 0; i < CHANNELS; i++)
        channels[i] = sceAudioChReserve(PSP_AUDIO_NEXT_CHANNEL, SAMPLES, PSP_AUDIO_FORMAT_MONO);
}

void sound_chirp(float sure)
{
    static int next;
    int note = (int)(sure * NOTES);
    note = note < 0 ? 0 : note >= NOTES ? NOTES - 1 : note;
    if (channels[next] >= 0) /* returns at once; a busy channel just skips it */
        sceAudioOutput(channels[next], PSP_AUDIO_VOLUME_MAX, notes[note]);
    next = (next + 1) % CHANNELS;
}
