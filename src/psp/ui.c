#include "ui.h"

#include <intraFont.h>
#include <pspctrl.h>
#include <pspdisplay.h>
#include <pspgu.h>
#include <pspkernel.h>
#include <psputility.h>
#include <string.h>

#define BUF_W 512
#define FRAME_BYTES (BUF_W * SCREEN_H * 4)

typedef struct {
    unsigned color;
    short x, y, z, pad;
} vertex;

static unsigned __attribute__((aligned(64))) list[64 * 1024];
static intraFont *fonts[3];
static const float sizes[3] = {1.25f, 0.85f, 0.65f};
static volatile int exiting;
static unsigned held, pressed;

static int on_exit(int a, int b, void *c)
{
    (void)a, (void)b, (void)c;
    exiting = 1;
    return 0;
}

static int exit_thread(SceSize size, void *args)
{
    (void)size, (void)args;
    sceKernelRegisterExitCallback(sceKernelCreateCallback("exit", on_exit, NULL));
    sceKernelSleepThreadCB();
    return 0;
}

int ui_exiting(void) { return exiting; }

int ui_init(void)
{
    int th = sceKernelCreateThread("exit", exit_thread, 0x11, 0x1000,
                                   PSP_THREAD_ATTR_USER, NULL);
    if (th >= 0)
        sceKernelStartThread(th, 0, NULL);

    sceGuInit();
    sceGuStart(GU_DIRECT, list);
    sceGuDrawBuffer(GU_PSM_8888, (void *)0, BUF_W);
    sceGuDispBuffer(SCREEN_W, SCREEN_H, (void *)FRAME_BYTES, BUF_W);
    sceGuDepthBuffer((void *)(FRAME_BYTES * 2), BUF_W);
    sceGuOffset(2048 - SCREEN_W / 2, 2048 - SCREEN_H / 2);
    sceGuViewport(2048, 2048, SCREEN_W, SCREEN_H);
    sceGuDepthRange(65535, 0);
    sceGuScissor(0, 0, SCREEN_W, SCREEN_H);
    sceGuEnable(GU_SCISSOR_TEST);
    sceGuDisable(GU_DEPTH_TEST);
    sceGuShadeModel(GU_SMOOTH);
    sceGuEnable(GU_BLEND);
    sceGuBlendFunc(GU_ADD, GU_SRC_ALPHA, GU_ONE_MINUS_SRC_ALPHA, 0, 0);
    sceGuFinish();
    sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
    sceDisplayWaitVblankStart();
    sceGuDisplay(GU_TRUE);

    sceCtrlSetSamplingCycle(0);
    sceCtrlSetSamplingMode(PSP_CTRL_MODE_ANALOG);

    /* The console's own serif and sans-serif fonts. */
    intraFontInit();
    unsigned opt = INTRAFONT_CACHE_ASCII | INTRAFONT_STRING_UTF8;
    fonts[FONT_TITLE] = fonts[FONT_BODY] = intraFontLoad("flash0:/font/ltn1.pgf", opt);
    fonts[FONT_SMALL] = intraFontLoad("flash0:/font/ltn0.pgf", opt);
    return fonts[FONT_BODY] && fonts[FONT_SMALL] ? 0 : -1;
}

static void quad(float x, float y, float w, float h, unsigned top, unsigned bottom)
{
    vertex *v = sceGuGetMemory(4 * sizeof *v);
    for (int i = 0; i < 4; i++) {
        v[i].color = i < 2 ? top : bottom;
        v[i].x = (short)(i & 1 ? x + w : x);
        v[i].y = (short)(i < 2 ? y : y + h);
        v[i].z = 0;
    }
    sceGuDisable(GU_DEPTH_TEST); /* intraFont turns it on after drawing text */
    sceGuDisable(GU_TEXTURE_2D);
    sceGuDrawArray(GU_TRIANGLE_STRIP,
                   GU_COLOR_8888 | GU_VERTEX_16BIT | GU_TRANSFORM_2D, 4, NULL, v);
    sceGuEnable(GU_TEXTURE_2D);
}

void ui_rect(float x, float y, float w, float h, unsigned color)
{
    quad(x, y, w, h, color, color);
}

void ui_begin(void)
{
    sceGuStart(GU_DIRECT, list);
    sceGuDisable(GU_CULL_FACE);
    quad(0, 0, SCREEN_W, SCREEN_H, PAPER_TOP, PAPER_BOTTOM);
}

void ui_end(void)
{
    sceGuFinish();
    sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
    sceDisplayWaitVblankStart();
    sceGuSwapBuffers();
}

static intraFont *use(ui_font f, unsigned color, unsigned align)
{
    intraFontSetStyle(fonts[f], sizes[f], color, 0, 0.0f,
                      align | INTRAFONT_STRING_UTF8);
    return fonts[f];
}

float ui_text(ui_font f, float x, float y, unsigned color, int align, const char *text)
{
    unsigned a = align < 0 ? INTRAFONT_ALIGN_LEFT
                           : align ? INTRAFONT_ALIGN_RIGHT : INTRAFONT_ALIGN_CENTER;
    return intraFontPrint(use(f, color, a), x, y, text) - x;
}

float ui_text_n(ui_font f, float x, float y, unsigned color, const char *text, int n)
{
    return intraFontPrintEx(use(f, color, INTRAFONT_ALIGN_LEFT), x, y, text, n) - x;
}

float ui_measure(ui_font f, const char *text, int n)
{
    return intraFontMeasureTextEx(use(f, INK, INTRAFONT_ALIGN_LEFT), text, n);
}

void ui_poll(void)
{
    SceCtrlData pad;
    sceCtrlPeekBufferPositive(&pad, 1);
    pressed = pad.Buttons & ~held;
    held = pad.Buttons;
}

int ui_pressed(unsigned buttons) { return (pressed & buttons) != 0; }
int ui_held(unsigned buttons) { return (held & buttons) != 0; }

static void widen(unsigned short *out, const char *in, int max)
{
    int i = 0;
    for (; in[i] && i < max - 1; i++)
        out[i] = (unsigned char)in[i];
    out[i] = 0;
}

int ui_keyboard(const char *title, char *text, int size)
{
    static unsigned short desc[64], in[128], out[128];
    SceUtilityOskData data;
    SceUtilityOskParams params;
    int limit = size - 1 < 127 ? size - 1 : 127;
    widen(desc, title, 64);
    widen(in, text, 128);
    memset(out, 0, sizeof out);
    memset(&data, 0, sizeof data);
    memset(&params, 0, sizeof params);
    data.language = PSP_UTILITY_OSK_LANGUAGE_ENGLISH;
    data.lines = 1;
    data.unk_24 = 1;
    data.inputtype = PSP_UTILITY_OSK_INPUTTYPE_LATIN_LOWERCASE |
                     PSP_UTILITY_OSK_INPUTTYPE_LATIN_UPPERCASE |
                     PSP_UTILITY_OSK_INPUTTYPE_LATIN_DIGIT |
                     PSP_UTILITY_OSK_INPUTTYPE_LATIN_SYMBOL;
    data.desc = desc;
    data.intext = in;
    data.outtext = out;
    data.outtextlength = 128;
    data.outtextlimit = limit;
    params.base.size = sizeof params;
    sceUtilityGetSystemParamInt(PSP_SYSTEMPARAM_ID_INT_LANGUAGE, &params.base.language);
    sceUtilityGetSystemParamInt(PSP_SYSTEMPARAM_ID_INT_BUTTON_SWAP,
                                &params.base.buttonSwap);
    params.base.graphicsThread = 17;
    params.base.accessThread = 19;
    params.base.fontThread = 18;
    params.base.soundThread = 16;
    params.datacount = 1;
    params.data = &data;
    if (sceUtilityOskInitStart(&params) < 0)
        return 0;

    for (int open = 1; open;) {
        if (exiting)
            sceKernelExitGame();
        ui_begin();
        sceGuFinish();
        sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
        switch (sceUtilityOskGetStatus()) {
        case PSP_UTILITY_DIALOG_VISIBLE: sceUtilityOskUpdate(1); break;
        case PSP_UTILITY_DIALOG_QUIT: sceUtilityOskShutdownStart(); break;
        case PSP_UTILITY_DIALOG_NONE: open = 0; break;
        default: break;
        }
        sceDisplayWaitVblankStart();
        sceGuSwapBuffers();
    }
    ui_poll(); /* swallow the button that closed the keyboard */

    if (data.result == PSP_UTILITY_OSK_RESULT_CANCELLED || !out[0])
        return 0;
    int i = 0;
    for (; out[i] && i < limit; i++)
        text[i] = out[i] < 128 ? (char)out[i] : ' ';
    text[i] = '\0';
    return 1;
}
