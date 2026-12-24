#include "gfx.h"
#include "font.h"

#include <pspdisplay.h>
#include <pspge.h>
#include <pspgu.h>
#include <pspkernel.h>
#include <string.h>

/* Where things are in the 2 MB of video memory. */
#define BUF_W 512
#define FRAME_BYTES (BUF_W * SCREEN_H * 4)
#define HALF 0x110000    /* 240x136 copy of the screen, for the glow */
#define QUARTER 0x132000  /* 120x68 */
#define SHEET 0x13c000   /* the font, 256x256 with 4 bits per pixel */
#define DEPTH 0x150000

typedef struct {
    unsigned short u, v;
    unsigned color;
    short x, y, z, pad;
} vertex;
#define FORMAT (GU_TEXTURE_16BIT | GU_COLOR_8888 | GU_VERTEX_16BIT | GU_TRANSFORM_2D)

static unsigned __attribute__((aligned(64))) list[16 * 1024];
static unsigned __attribute__((aligned(64))) palette[16];

/* Everything is drawn as sprites from this buffer. Neighbours that use the same
 * texture go to the graphics chip together. */
#define MAX_SPRITES 4096
static vertex __attribute__((aligned(64))) sprites[MAX_SPRITES * 2];
static int used, sent;
static int back; /* which of the two frames is being drawn */

static void *vram(unsigned offset) { return (char *)sceGeEdramGetAddr() + offset; }

static void flush(void)
{
    if (used == sent)
        return;
    sceKernelDcacheWritebackRange(sprites + sent * 2,
                                  (unsigned)(used - sent) * 2 * sizeof *sprites);
    sceGuDrawArray(GU_SPRITES, FORMAT, (used - sent) * 2, NULL, sprites + sent * 2);
    sent = used;
}

static void sprite(int u, int v, int uw, int vh, int x, int y, int w, int h, unsigned color)
{
    if (used == MAX_SPRITES)
        return;
    vertex *p = sprites + 2 * used++;
    p[0] = (vertex){(unsigned short)u, (unsigned short)v, color, (short)x, (short)y, 0, 0};
    p[1] = (vertex){(unsigned short)(u + uw), (unsigned short)(v + vh), color,
                    (short)(x + w), (short)(y + h), 0, 0};
}

static void use_sheet(void)
{
    sceGuClutMode(GU_PSM_8888, 0, 15, 0);
    sceGuClutLoad(2, palette);
    sceGuTexMode(GU_PSM_T4, 0, 0, GU_FALSE);
    sceGuTexImage(0, 256, 256, 256, vram(SHEET));
    sceGuTexFunc(GU_TFX_MODULATE, GU_TCC_RGBA);
    sceGuTexFilter(GU_NEAREST, GU_NEAREST);
    sceGuTexWrap(GU_REPEAT, GU_REPEAT);
    sceGuBlendFunc(GU_ADD, GU_SRC_ALPHA, GU_ONE_MINUS_SRC_ALPHA, 0, 0);
}

static void set_state(void)
{
    sceGuDrawBufferList(GU_PSM_8888, (void *)(back * FRAME_BYTES), BUF_W);
    sceGuDepthBuffer((void *)DEPTH, BUF_W);
    sceGuOffset(2048 - SCREEN_W / 2, 2048 - SCREEN_H / 2);
    sceGuViewport(2048, 2048, SCREEN_W, SCREEN_H);
    sceGuDepthRange(65535, 0);
    sceGuDepthMask(GU_TRUE);
    sceGuScissor(0, 0, SCREEN_W, SCREEN_H);
    sceGuEnable(GU_SCISSOR_TEST);
    sceGuDisable(GU_DEPTH_TEST);
    sceGuDisable(GU_CULL_FACE);
    sceGuDisable(GU_ALPHA_TEST);
    sceGuShadeModel(GU_FLAT);
    sceGuEnable(GU_TEXTURE_2D);
    sceGuEnable(GU_BLEND);
}

void gfx_init(void)
{
    sceGuInit();
    sceGuStart(GU_DIRECT, list);
    sceGuDrawBuffer(GU_PSM_8888, (void *)0, BUF_W);
    sceGuDispBuffer(SCREEN_W, SCREEN_H, (void *)FRAME_BYTES, BUF_W);
    set_state();
    sceGuClearColor(BLACK);
    sceGuClear(GU_COLOR_BUFFER_BIT);
    sceGuFinish();
    sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);

    unsigned char *to = (unsigned char *)vram(SHEET);
    for (int i = 0; i < 256 * 32; i++) /* 1 to 4 bits, leftmost pixel in the low bits */
        for (int b = 0; b < 8; b += 2)
            *to++ = (unsigned char)((font_sheet[i] << b & 0x80 ? 15 : 0) |
                                    (font_sheet[i] << b & 0x40 ? 0xf0 : 0));
    /* The bottom rows are solid, to draw rectangles with. */
    memset((char *)vram(SHEET) + 240 * 128, 0xff, 16 * 128);
    for (int i = 0; i < 16; i++)
        palette[i] = 0x00ffffffu | (unsigned)i * 0x11000000u;
    /* The glow's filter reads just past the edges of its pictures. */
    memset(vram(HALF), 0, SHEET - HALF);
    sceKernelDcacheWritebackAll();

    sceDisplayWaitVblankStart();
    sceGuDisplay(GU_TRUE);
}

static void present(void)
{
    sceGuFinish();
    sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
    sceDisplayWaitVblankStart();
    sceGuSwapBuffers();
    back ^= 1;
}

void gfx_begin(void)
{
    sceGuStart(GU_DIRECT, list);
    set_state();
    sceGuClearColor(BLACK);
    sceGuClear(GU_COLOR_BUFFER_BIT);
    use_sheet();
    used = sent = 0;
}

/* Copies a picture onto another, scaled. It goes in strips as wide as the
 * graphics chip's texture cache can take. */
static void copy(int from, int stride, int w, int h, int tw, int th, unsigned color)
{
    sceGuTexFlush();
    sceGuTexMode(GU_PSM_8888, 0, 0, GU_FALSE);
    sceGuTexImage(0, stride, stride, stride, vram((unsigned)from));
    sceGuTexFilter(GU_LINEAR, GU_LINEAR);
    sceGuTexWrap(GU_CLAMP, GU_CLAMP);
    for (int x = 0; x < tw; x += 32) {
        int n = tw - x < 32 ? tw - x : 32;
        sprite(x * w / tw, 0, n * w / tw, h, x, 0, n, th, color);
    }
    flush();
}

void gfx_end(void)
{
    flush();
    /* The glow: shrink the screen twice, then add both back on top. */
    sceGuDisable(GU_BLEND);
    sceGuTexFunc(GU_TFX_MODULATE, GU_TCC_RGB);
    sceGuDrawBufferList(GU_PSM_8888, (void *)HALF, 256);
    copy(back * FRAME_BYTES, BUF_W, SCREEN_W, SCREEN_H, SCREEN_W / 2, SCREEN_H / 2, 0xffffffff);
    sceGuDrawBufferList(GU_PSM_8888, (void *)QUARTER, 128);
    copy(HALF, 256, SCREEN_W / 2, SCREEN_H / 2, SCREEN_W / 4, SCREEN_H / 4, 0xffffffff);
    sceGuDrawBufferList(GU_PSM_8888, (void *)(back * FRAME_BYTES), BUF_W);
    sceGuEnable(GU_BLEND);
    sceGuBlendFunc(GU_ADD, GU_FIX, GU_FIX, 0xffffff, 0xffffff);
    copy(HALF, 256, SCREEN_W / 2, SCREEN_H / 2, SCREEN_W, SCREEN_H, 0xff484848);
    copy(QUARTER, 128, SCREEN_W / 4, SCREEN_H / 4, SCREEN_W, SCREEN_H, 0xff707070);

    /* Scanlines. */
    sceGuDisable(GU_TEXTURE_2D);
    sceGuBlendFunc(GU_ADD, GU_SRC_ALPHA, GU_ONE_MINUS_SRC_ALPHA, 0, 0);
    for (int y = 1; y < SCREEN_H; y += 2)
        sprite(0, 0, 0, 0, 0, y, SCREEN_W, 1, 0x4c000000);
    flush();
    sceGuEnable(GU_TEXTURE_2D);
    present();
}

void gfx_begin_dialog(void)
{
    gfx_begin();
    sceGuFinish();
    sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
}

void gfx_end_dialog(void)
{
    sceDisplayWaitVblankStart();
    sceGuSwapBuffers();
    back ^= 1;
}

void gfx_rect(int x, int y, int w, int h, unsigned color)
{
    if (w > 0 && h > 0)
        sprite(244, 244, 8, 8, x, y, w, h, color);
}

void gfx_char(font f, int x, int y, int code, unsigned color)
{
    int w = f == TEXT ? 8 : 6, h = f == TEXT ? 16 : 12;
    int slot = code < 128 ? code : code - 32;
    if (code == ' ' || slot < 0 || slot >= 224)
        return;
    sprite(slot % 32 * 8, (f == TEXT ? 0 : 112) + slot / 32 * h, w, h, x, y, w, h, color);
}

void gfx_kana(int x, int y, int glyph, unsigned color)
{
    sprite(glyph % 32 * 8, 196 + glyph / 32 * 16, 8, 16, x, y, 8, 16, color);
}

int gfx_text(font f, int x, int y, unsigned color, const char *text)
{
    for (; *text; text++, x += f == TEXT ? 8 : 6)
        gfx_char(f, x, y, (unsigned char)*text, color);
    return x;
}

int gfx_right(font f, int right, int y, unsigned color, const char *text)
{
    return gfx_text(f, right - (int)strlen(text) * (f == TEXT ? 8 : 6), y, color, text);
}

int gfx_center(font f, int y, unsigned color, const char *text)
{
    int w = (int)strlen(text) * (f == TEXT ? 8 : 6);
    return gfx_text(f, (SCREEN_W - w) / 2, y, color, text);
}

unsigned gfx_mix(unsigned a, unsigned b, float t)
{
    unsigned out = 0;
    int k = t <= 0.0f ? 0 : t >= 1.0f ? 256 : (int)(t * 256.0f);
    for (int s = 0; s < 32; s += 8) {
        int p = (int)(a >> s & 255), q = (int)(b >> s & 255);
        out |= (unsigned)(p + (q - p) * k / 256) << s;
    }
    return out;
}

unsigned gfx_alpha(unsigned color, float alpha)
{
    int a = alpha <= 0.0f ? 0 : alpha >= 1.0f ? 255 : (int)(alpha * 255.0f);
    return (color & 0xffffff) | (unsigned)a << 24;
}
