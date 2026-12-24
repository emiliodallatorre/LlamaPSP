#include "sys.h"
#include "gfx.h"

#include <pspctrl.h>
#include <pspkernel.h>
#include <psputility.h>
#include <string.h>

#define REPEAT_DELAY 350000 /* microseconds */
#define REPEAT_EVERY 110000

static volatile int exiting;
static unsigned held, pressed, repeated, repeat_at;
static float stick_x, stick_y;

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

int sys_exiting(void) { return exiting; }

void sys_init(void)
{
    int th = sceKernelCreateThread("exit", exit_thread, 0x11, 0x1000,
                                   PSP_THREAD_ATTR_USER, NULL);
    if (th >= 0)
        sceKernelStartThread(th, 0, NULL);
    sceCtrlSetSamplingCycle(0);
    sceCtrlSetSamplingMode(PSP_CTRL_MODE_ANALOG);
}

static float stick(int v) /* sticks rarely rest in the exact middle */
{
    v -= 128;
    return v > 40 ? (float)(v - 40) / 87.0f : v < -40 ? (float)(v + 40) / 88.0f : 0.0f;
}

void pad_poll(void)
{
    SceCtrlData pad;
    unsigned now = sceKernelGetSystemTimeLow();
    sceCtrlPeekBufferPositive(&pad, 1);
    pressed = repeated = pad.Buttons & ~held;
    if (pad.Buttons != held)
        repeat_at = now + REPEAT_DELAY;
    else if ((int)(now - repeat_at) >= 0) {
        repeated = pad.Buttons;
        repeat_at = now + REPEAT_EVERY;
    }
    held = pad.Buttons;
    stick_x = stick(pad.Lx);
    stick_y = stick(pad.Ly);
}

int pad_pressed(unsigned buttons) { return (pressed & buttons) != 0; }
int pad_repeat(unsigned buttons) { return (repeated & buttons) != 0; }
float pad_x(void) { return stick_x; }
float pad_y(void) { return stick_y; }

static void widen(unsigned short *out, const char *in, int max)
{
    int i = 0;
    for (; in[i] && i < max - 1; i++)
        out[i] = (unsigned char)in[i];
    out[i] = 0;
}

int sys_keyboard(const char *title, char *text, int size)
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
        gfx_begin_dialog();
        switch (sceUtilityOskGetStatus()) {
        case PSP_UTILITY_DIALOG_VISIBLE: sceUtilityOskUpdate(1); break;
        case PSP_UTILITY_DIALOG_QUIT: sceUtilityOskShutdownStart(); break;
        case PSP_UTILITY_DIALOG_NONE: open = 0; break;
        default: break;
        }
        gfx_end_dialog();
    }
    pad_poll(); /* swallow the button that closed the keyboard */

    if (data.result == PSP_UTILITY_OSK_RESULT_CANCELLED || !out[0])
        return 0;
    int i = 0;
    for (; out[i] && i < limit; i++)
        text[i] = out[i] < 128 ? (char)out[i] : ' ';
    text[i] = '\0';
    return 1;
}
