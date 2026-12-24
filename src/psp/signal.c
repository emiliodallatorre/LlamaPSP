#include "signal.h"
#include "gfx.h"
#include "mind.h"

#define CELL_W (SCREEN_W / MIND_COLS)

static float light[SIGNAL_ROWS][MIND_COLS]; /* fades like an old screen */
static float flash[SIGNAL_ROWS];            /* white as the signal passes */
static unsigned char glyph[SIGNAL_ROWS][MIND_COLS];

static float fade(float dt, float seconds)
{
    return dt < seconds ? 1.0f - dt / seconds : 0.0f;
}

void signal_update(float dt)
{
    static unsigned seen;
    unsigned beats = mind_now.beats;
    int layers = mind_now.model->cfg.n_layers, news = (int)(beats - seen);
    int newest = mind_now.layer;
    seen = beats;
    if (news > layers)
        news = layers;
    for (int r = 0; r < SIGNAL_ROWS; r++) {
        int l = r * layers / SIGNAL_ROWS;
        flash[r] *= fade(dt, 0.12f);
        for (int c = 0; c < MIND_COLS; c++)
            light[r][c] *= fade(dt, 6.0f);
        if ((newest - l + layers) % layers >= news || l >= MIND_LAYERS)
            continue;
        flash[r] = 1.0f;
        for (int c = 0; c < MIND_COLS; c++) {
            float v = mind_now.neurons[l][c];
            light[r][c] = 0.05f + 0.95f * v * v;
            /* The glyph follows the number, so a steady neuron looks steady. */
            glyph[r][c] = (unsigned char)(((int)(v * 97.0f) + r * 7 + c * 13) % KANA);
        }
    }
}

void signal_draw(void)
{
    for (int r = 0; r < SIGNAL_ROWS; r++)
        for (int c = 0; c < MIND_COLS; c++) {
            float v = light[r][c];
            if (v < 0.04f)
                continue;
            unsigned color = v < 0.5f ? gfx_mix(DIM, GREEN, v * 2.0f)
                                      : gfx_mix(GREEN, WHITE, (v - 0.5f) * 0.8f);
            color = gfx_mix(color, WHITE, flash[r] * 0.8f);
            gfx_kana(c * CELL_W + 1, r * SIGNAL_ROW_H, glyph[r][c],
                     gfx_alpha(color, 0.45f + 0.55f * v));
        }
}
