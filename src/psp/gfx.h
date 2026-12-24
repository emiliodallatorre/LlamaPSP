/* Drawing: a black screen, sharp text and rectangles, and a CRT-like glow. */
#ifndef GFX_H
#define GFX_H

#define SCREEN_W 480
#define SCREEN_H 272

/* Colors are ABGR. */
#define RGB(r, g, b) (0xff000000u | (unsigned)(b) << 16 | (unsigned)(g) << 8 | (unsigned)(r))
#define GREEN RGB(60, 235, 105)
#define DIM RGB(28, 130, 58)
#define DARK RGB(10, 56, 26)
#define WHITE RGB(214, 255, 224)
#define AMBER RGB(255, 176, 40)
#define BLACK RGB(0, 0, 0)

typedef enum { TEXT, SMALL } font; /* 8x16 and 6x12 pixels per character */

/* Character codes are Latin-1; these are extra. */
enum { G_CROSS = 1, G_CIRCLE, G_SQUARE, G_TRIANGLE, G_LEFT, G_RIGHT, G_UPDOWN,
       G_BLOCK, G_RETURN, G_DASH };
#define KANA 56 /* how many different glyphs gfx_kana can draw */

void gfx_init(void);
void gfx_begin(void);
void gfx_end(void);
/* Starts and ends a frame that a system dialog is drawn over. */
void gfx_begin_dialog(void);
void gfx_end_dialog(void);

void gfx_rect(int x, int y, int w, int h, unsigned color);
void gfx_char(font f, int x, int y, int code, unsigned color);
void gfx_kana(int x, int y, int glyph, unsigned color);
/* y is the top of the text. Both return the x where it ends. */
int gfx_text(font f, int x, int y, unsigned color, const char *text);
int gfx_right(font f, int right, int y, unsigned color, const char *text);
int gfx_center(font f, int y, unsigned color, const char *text);

unsigned gfx_mix(unsigned a, unsigned b, float t); /* t = 0 gives a, 1 gives b */
unsigned gfx_alpha(unsigned color, float alpha);

#endif
