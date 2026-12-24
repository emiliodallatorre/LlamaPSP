/* Drawing, input and system plumbing for the PSP app. */
#ifndef UI_H
#define UI_H

#define SCREEN_W 480
#define SCREEN_H 272

/* Colors are ABGR. */
#define INK 0xff2b3a4a
#define FADED 0xff7a92a6
#define ACCENT 0xff3c4fb5
#define PAPER_TOP 0xffe6f4fb
#define PAPER_BOTTOM 0xffc4dcec

typedef enum { FONT_TITLE, FONT_BODY, FONT_SMALL } ui_font;

int ui_init(void); /* 0 on success */
int ui_exiting(void); /* the user chose to quit from the HOME menu */

void ui_begin(void); /* starts a frame with an empty page on it */
void ui_end(void);
void ui_rect(float x, float y, float w, float h, unsigned color);
/* align: -1 left, 0 center, 1 right. y is the baseline. Returns the width. */
float ui_text(ui_font font, float x, float y, unsigned color, int align,
              const char *text);
float ui_text_n(ui_font font, float x, float y, unsigned color,
                const char *text, int n);
float ui_measure(ui_font font, const char *text, int n);

void ui_poll(void);
int ui_pressed(unsigned buttons); /* went down since the last poll */
int ui_held(unsigned buttons);

/* Opens the on-screen keyboard. Returns 1 if the user entered some text. */
int ui_keyboard(const char *title, char *text, int size);

#endif
