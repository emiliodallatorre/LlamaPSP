#include "rain.h"
#include "gfx.h"
#include "mind.h"

#include <stdlib.h>

#define CELL_W (SCREEN_W / RAIN_COLS)

static float light[RAIN_ROWS][RAIN_COLS]; /* fades like an old screen */
static float flash[RAIN_ROWS][RAIN_COLS]; /* the white head of a drop */
static unsigned char glyph[RAIN_ROWS][RAIN_COLS];
static float value[RAIN_ROWS][RAIN_COLS]; /* the last activity seen */
static struct {
    float y, speed;
} drops[RAIN_COLS];

static float chance(void) { return (float)(rand() % 1024) / 1024.0f; }

static void hit(int r, int c, float v)
{
    /* The glyph changes with the number, so a steady neuron looks steady. */
    glyph[r][c] = (unsigned char)(((int)(v * 97.0f) + r * 7 + c * 13) % KANA);
    light[r][c] = v;
    flash[r][c] = 1.0f;
}

static void refresh(void)
{
    int layers = mind_now.model ? mind_now.model->cfg.n_layers : 0;
    if (layers > MIND_LAYERS)
        layers = MIND_LAYERS;
    for (int r = 0; r < RAIN_ROWS && layers; r++)
        for (int c = 0; c < RAIN_COLS; c++)
            value[r][c] = mind_now.neurons[r * layers / RAIN_ROWS][c];
}

static void fade(float dt, float seconds)
{
    float k = 1.0f - dt / seconds, f = 1.0f - dt / 0.12f;
    k = k < 0.0f ? 0.0f : k;
    f = f < 0.0f ? 0.0f : f;
    for (int r = 0; r < RAIN_ROWS; r++)
        for (int c = 0; c < RAIN_COLS; c++) {
            light[r][c] *= k;
            flash[r][c] *= f;
        }
}

void rain_bytes(const signed char *bytes, int n)
{
    for (int r = 0; r < RAIN_ROWS; r++)
        for (int c = 0; c < RAIN_COLS; c++) {
            int b = bytes[(r * RAIN_COLS + c) * 5 % n];
            value[r][c] = (float)(b < 0 ? -b : b) / 128.0f;
        }
}

void rain_fall(float dt, float energy)
{
    refresh();
    fade(dt, 1.3f);
    for (int c = 0; c < RAIN_COLS; c++) {
        if (drops[c].speed <= 0.0f) {
            if (chance() < energy * dt * 2.5f) {
                drops[c].y = 0.0f;
                drops[c].speed = 9.0f + 16.0f * chance();
                hit(0, c, 0.2f + 0.8f * value[0][c]);
            }
            continue;
        }
        int before = (int)drops[c].y;
        drops[c].y += drops[c].speed * dt;
        for (int r = before + 1; r <= (int)drops[c].y && r < RAIN_ROWS; r++)
            hit(r, c, 0.2f + 0.8f * value[r][c]);
        if (drops[c].y >= RAIN_ROWS)
            drops[c].speed = 0.0f;
    }
}

void rain_signal(float dt)
{
    static unsigned seen;
    unsigned beats = mind_now.beats;
    int layers = mind_now.model->cfg.n_layers, news = (int)(beats - seen);
    fade(dt, 6.0f);
    if (news > layers)
        news = layers;
    seen = beats;
    if (news)
        refresh();
    for (int i = 0; i < news; i++) {
        int l = (mind_now.layer - i + layers) % layers;
        for (int r = 0; r < RAIN_ROWS; r++)
            if (r * layers / RAIN_ROWS == l)
                for (int c = 0; c < RAIN_COLS; c++)
                    hit(r, c, 0.05f + 0.95f * value[r][c] * value[r][c]);
    }
}

void rain_draw(float brightness, int row_h)
{
    for (int r = 0; r < RAIN_ROWS; r++)
        for (int c = 0; c < RAIN_COLS; c++) {
            float v = light[r][c];
            if (v < 0.04f)
                continue;
            unsigned color = v < 0.5f ? gfx_mix(DIM, GREEN, v * 2.0f)
                                      : gfx_mix(GREEN, WHITE, (v - 0.5f) * 0.8f);
            color = gfx_mix(color, WHITE, flash[r][c] * 0.8f);
            gfx_kana(c * CELL_W + 1, r * row_h, glyph[r][c],
                     gfx_alpha(color, brightness * (0.45f + 0.55f * v)));
        }
}
