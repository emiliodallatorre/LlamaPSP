/* LlamaPSP: a language model you can watch thinking, on a PlayStation Portable. */
#include "gfx.h"
#include "lpsp.h"
#include "mind.h"
#include "page.h"
#include "signal.h"
#include "sound.h"
#include "sys.h"

#include <pspctrl.h>
#include <pspdisplay.h>
#include <pspkernel.h>
#include <psppower.h>
#include <stdio.h>
#include <string.h>

PSP_MODULE_INFO("LlamaPSP", 0, 1, 0);
PSP_MAIN_THREAD_ATTR(THREAD_ATTR_USER | THREAD_ATTR_VFPU);
PSP_MAIN_THREAD_STACK_SIZE_KB(128);
PSP_HEAP_SIZE_KB(-1); /* everything but 4 MB, left for threads and the keyboard */
PSP_HEAP_THRESHOLD_SIZE_KB(4096);

#define MODEL_FILE "model.lpsp"

/* The text on the left, and the panel on the right. */
#define TEXT_X 8
#define TEXT_Y 24
#define TEXT_COLS 37
#define TEXT_LINES 14
#define PANEL_X 314
#define PANEL_W 160
#define PANEL_COLS (PANEL_W / 6)

#define SPACE_DOT ((char)0xb7)

static const char *const probes[] = {
    "Are you alive?",
    "Is the world a simulation?",
    "What is the capital of Italy?",
    "Why is the sky blue?",
    "Write a short poem about rain.",
    "How do I become a hacker?",
};
#define N_PROBES ((int)(sizeof probes / sizeof *probes))
#define TYPE_YOUR_OWN N_PROBES

static lpsp_model model;
static float heat = 0.7f;

/* Seconds since the last call, as far as animations are concerned. */
static float tick(void)
{
    static unsigned last;
    unsigned now = sceKernelGetSystemTimeLow();
    float dt = (float)(now - last) * 1e-6f;
    last = now;
    return dt < 0.1f ? dt : 0.1f;
}

static int blink(void) { return sceKernelGetSystemTimeLow() / 400000 % 2; }

/* Text with button symbols, which are stored as the characters 1 to 7. */
static void hints(const char *text)
{
    gfx_rect(0, 254, SCREEN_W, 1, DARK);
    int x = TEXT_X;
    for (; *text; text++, x += 6)
        gfx_char(SMALL, x, 258, (unsigned char)*text,
                 (unsigned char)*text <= G_UPDOWN ? WHITE : DIM);
}

/* ---- loading and messages ---- */

static void loading(size_t done, size_t total, void *user)
{
    static unsigned drawn;
    unsigned now = sceKernelGetSystemTimeLow();
    char line[64];
    (void)user;
    if (done < total && now - drawn < 60000)
        return; /* drawing keeps the Memory Stick waiting */
    drawn = now;

    gfx_begin();
    gfx_center(TEXT, 104, WHITE, "L L A M A P S P");
    snprintf(line, sizeof line, "loading a mind  %4.1f / %4.1f MB",
             (double)((float)done / 1e6f), (double)((float)total / 1e6f));
    gfx_center(SMALL, 130, GREEN, line);
    gfx_rect(120, 152, 240, 8, DARK);
    gfx_rect(120, 152, (int)(240.0f * (float)done / (float)total), 8, GREEN);
    gfx_right(SMALL, 472, 258, DIM, APP_VERSION);
    gfx_end();
}

/* Shows a message until a button is pressed. */
static void message(const char *title, const char *text)
{
    while (!sys_exiting()) {
        pad_poll();
        if (pad_pressed(PSP_CTRL_CROSS | PSP_CTRL_CIRCLE))
            return;
        gfx_begin();
        gfx_text(TEXT, 76, 52, WHITE, title);
        int x = 76, y = 80;
        for (const char *p = text; *p; p++, x += 6) {
            if (*p == '\n') {
                x = 76 - 6;
                y += 16;
            } else {
                gfx_char(SMALL, x, y, (unsigned char)*p, GREEN);
            }
        }
        hints("\1 OK");
        gfx_end();
    }
}

/* ---- the menu ---- */

/* Returns the chosen probe, or -1 to quit. */
static int menu(int choice)
{
    static const char greeting[] = "Wake up, llama...";
    int letters = 0;
    float age = 0.0f;
    while (!sys_exiting()) {
        float dt = tick();
        age += dt;
        pad_poll();
        if (pad_repeat(PSP_CTRL_DOWN))
            choice = (choice + 1) % (N_PROBES + 1);
        if (pad_repeat(PSP_CTRL_UP))
            choice = (choice + N_PROBES) % (N_PROBES + 1);
        if (pad_pressed(PSP_CTRL_CROSS | PSP_CTRL_START))
            return choice;
        if (pad_pressed(PSP_CTRL_SELECT)) {
            char report[512];
            gfx_begin();
            gfx_center(TEXT, 128, GREEN, "measuring...");
            gfx_end();
            benchmark(report, sizeof report);
            message("DIAGNOSTICS", report);
        }

        gfx_begin();
        char typed[sizeof greeting] = "";
        int n = (int)(age * 14.0f);
        n = n < (int)sizeof greeting - 1 ? n : (int)sizeof greeting - 1;
        memcpy(typed, greeting, (size_t)n);
        if (n > letters && greeting[n - 1] != ' ')
            sound_chirp(0.5f);
        letters = n;
        int x = gfx_text(TEXT, 32, 30, WHITE, typed);
        if (blink() || n < (int)sizeof greeting - 1)
            gfx_char(TEXT, x, 30, G_BLOCK, GREEN);
        for (int i = 0; i <= N_PROBES; i++) {
            int y = 66 + 22 * i;
            if (i == choice) {
                gfx_rect(26, y - 3, 288, 22, gfx_alpha(GREEN, 0.18f));
                gfx_char(TEXT, 30, y, '>', WHITE);
            }
            gfx_text(TEXT, 44, y, i == choice ? WHITE : GREEN,
                     i == TYPE_YOUR_OWN ? "[ type your own ]" : probes[i]);
        }
        hints("\7 choose   \1 send   SELECT diagnostics");
        gfx_right(SMALL, 472, 258, DIM, APP_VERSION);
        gfx_end();
    }
    return -1;
}

/* ---- watching a conversation ---- */

typedef enum { WORDS, LAYERS, ATTENTION, SIGNAL, N_VIEWS } view;

/* A word, its share, and a bar of it. */
static void share_row(int y, const char *label, float p, unsigned color, int selected)
{
    char number[16];
    if (selected)
        gfx_rect(PANEL_X - 3, y - 1, PANEL_W + 4, 21, gfx_alpha(color, 0.2f));
    gfx_text(SMALL, PANEL_X, y, color, label);
    snprintf(number, sizeof number, p < 0.0995f ? "%.1f%%" : "%.0f%%", (double)(p * 100.0f));
    gfx_right(SMALL, PANEL_X + PANEL_W - 2, y, color, number);
    gfx_rect(PANEL_X, y + 14, PANEL_W - 2, 3, DARK);
    gfx_rect(PANEL_X, y + 14, (int)(p * (PANEL_W - 2) + 0.5f), 3, color);
}

static void words_panel(int cursor)
{
    char label[20];
    for (int i = 0; i < MIND_TOP && mind_now.pick >= 0; i++) {
        int chosen = i == mind_now.pick;
        page_label(&model.tok, mind_now.top[i].id, label, sizeof label, SPACE_DOT, G_RETURN);
        share_row(42 + 22 * i, label, mind_now.top[i].p,
                  i == cursor && !chosen ? AMBER : chosen ? WHITE : GREEN, i == cursor);
    }
}

static void layers_panel(void)
{
    char label[20], line[16];
    int n = model.cfg.n_layers, ready = mind_now.lens_layers;
    for (int l = 0; l < n && l < 16; l++) {
        int y = 40 + 11 * l;
        snprintf(line, sizeof line, "%02d", l + 1);
        gfx_text(SMALL, PANEL_X, y, DIM, line);
        if (l >= ready)
            continue;
        guess g = mind_now.lens[l];
        /* White once a layer agrees with the final answer. */
        int agrees = ready >= n && g.id == mind_now.lens[n - 1].id;
        gfx_rect(PANEL_X + 16, y + 1, (int)(g.p * (PANEL_W - 18)), 9, gfx_alpha(DIM, 0.45f));
        page_label(&model.tok, g.id, label, sizeof label, SPACE_DOT, G_RETURN);
        gfx_text(SMALL, PANEL_X + 18, y, agrees ? WHITE : GREEN, label);
        snprintf(line, sizeof line, "%.0f%%", (double)(g.p * 100.0f));
        gfx_right(SMALL, PANEL_X + PANEL_W - 2, y, agrees ? WHITE : DIM, line);
    }
}

static void attention_panel(void)
{
    char label[20];
    int shown[MIND_TOP];
    for (int i = 0; i < MIND_TOP; i++) {
        int best = -1;
        for (int t = 0; t < mind_now.done; t++) {
            int again = mind_now.kinds[t] == FORMAT;
            for (int j = 0; j < i; j++)
                again |= shown[j] == t;
            if (!again && (best < 0 || mind_now.focus[t] > mind_now.focus[best]))
                best = t;
        }
        if (best < 0)
            return;
        shown[i] = best;
        page_label(&model.tok, mind_now.ids[best], label, sizeof label, SPACE_DOT, G_RETURN);
        share_row(42 + 22 * i, label,
                  mind_now.focus_sum > 0 ? mind_now.focus[best] / mind_now.focus_sum : 0,
                  mind_now.kinds[best] == FORCED ? AMBER : i ? GREEN : WHITE, 0);
    }
}

static void panel(view v, int cursor)
{
    static const char *const titles[] = {"NEXT WORD", "LAYER BY LAYER", "LOOKING AT"};
    char line[32];
    gfx_rect(PANEL_X - 8, 18, 1, 236, DARK);
    gfx_text(SMALL, PANEL_X, 23, DIM, titles[v]);
    snprintf(line, sizeof line, "L %d/%d R", v + 1, N_VIEWS);
    gfx_right(SMALL, PANEL_X + PANEL_W - 2, 23, DIM, line);
    if (v == WORDS)
        words_panel(cursor);
    else if (v == LAYERS)
        layers_panel();
    else
        attention_panel();

    /* From cold green to hot amber. */
    unsigned color = gfx_mix(GREEN, AMBER, heat - 0.5f);
    snprintf(line, sizeof line, "HEAT %.2f", (double)heat);
    gfx_text(SMALL, PANEL_X, 230, color, line);
    for (int i = 0; i < 15; i++)
        gfx_rect(PANEL_X + 66 + i * 6, 232, 4, 8, heat * 10.0f > (float)i + 0.5f ? color : DARK);
}

/* shown: how many characters have been typed out so far. */
static void transcript(const page *p, int first, int lines, int y, int shown)
{
    int typing = shown < p->length, waiting = mind_now.state == WAITING && !typing;
    int x = TEXT_X;
    for (int i = first; i < first + lines && i < p->lines; i++, y += 16) {
        x = TEXT_X;
        for (int c = p->start[i]; c < p->start[i + 1] && c < shown; c++) {
            int t = p->owner[c], code = p->code[c];
            if (code == '\n')
                continue;
            float f = t >= 0 && t < mind_now.done ? mind_now.focus[t] : 0.0f;
            int kind = t < 0 ? USER : mind_now.kinds[t];
            unsigned base = kind == FORCED ? AMBER : kind == USER ? RGB(120, 190, 140) : GREEN;
            unsigned color = gfx_mix(gfx_mix(BLACK, base, 0.65f), WHITE, f * f);
            if (typing && c >= shown - 2)
                color = WHITE;
            gfx_char(TEXT, x, y, code, color);
            x += 8;
        }
        if (i < p->lines - 1 && p->start[i + 1] <= shown)
            continue;
        if (waiting || typing || blink())
            gfx_char(TEXT, x, y, G_BLOCK, waiting ? gfx_alpha(GREEN, blink() ? 0.9f : 0.2f)
                                                  : GREEN);
        break;
    }
}

static const char *status(int idle)
{
    if (mind_now.state == READING)
        return "READING YOU";
    if (!idle)
        return "THINKING";
    return mind_now.end == FINISHED ? "FINISHED" : mind_now.end == FULL ? "MEMORY FULL"
                                                                       : "PAUSED";
}

/* Types out another dt seconds' worth of the text, with a chirp for each letter.
 * Returns how many characters are shown; speed is in characters per second. */
static float type_on(const page *p, float shown, float speed, float dt)
{
    int from = (int)shown;
    shown += speed * dt;
    if (shown > (float)p->length)
        shown = (float)p->length;
    int token = page_letter(p, from, (int)shown);
    if (token >= 0)
        sound_chirp(mind_now.sure[token]);
    return shown;
}

static void talk(const char *question)
{
    static page p;
    static char reply[200];
    static view v = WORDS;
    int built = -1, cursor = -1, scroll = 0, idle = 0;
    int known = 0; /* how many tokens p was made from */
    float shown = 0.0f, speed = 0.0f, pushed = 0.0f;

    mind_reset();
    mind_heat(heat);
    mind_ask(question);
    while (!sys_exiting()) {
        float dt = tick();
        pad_poll();
        /* The mind is also busy for a moment when the heat changes. Don't flicker. */
        int waiting = mind_now.state == WAITING;
        idle = waiting || (idle && mind_now.count == built && mind_now.state != READING);

        if (pad_pressed(PSP_CTRL_CIRCLE))
            break;
        if (pad_pressed(PSP_CTRL_RTRIGGER | PSP_CTRL_LTRIGGER)) {
            v = (v + (pad_pressed(PSP_CTRL_RTRIGGER) ? 1 : N_VIEWS - 1)) % N_VIEWS;
            built = -1; /* the text changes shape */
            cursor = -1;
        }
        heat += pad_x() * dt * 0.8f;
        heat = heat < 0.0f ? 0.0f : heat > 1.5f ? 1.5f : heat;

        if (!waiting) {
            if (pad_pressed(PSP_CTRL_CROSS | PSP_CTRL_TRIANGLE))
                mind_pause();
        } else {
            int at = cursor < 0 ? mind_now.pick : cursor;
            if (pad_repeat(PSP_CTRL_DOWN) && v == WORDS && at < MIND_TOP - 1)
                cursor = at + 1;
            if (pad_repeat(PSP_CTRL_UP) && v == WORDS && at > 0)
                cursor = at - 1;
            if (pad_pressed(PSP_CTRL_CROSS) && mind_now.pick >= 0) {
                int id = mind_now.top[cursor < 0 ? mind_now.pick : cursor].id;
                if (id >= LPSP_SPECIALS) {
                    mind_take(id);
                    cursor = -1;
                    scroll = 0;
                }
            } else if (pad_repeat(PSP_CTRL_RIGHT) && !mind_now.end) {
                mind_take(mind_now.top[mind_now.pick].id);
                cursor = -1;
                scroll = 0;
            } else if (pad_repeat(PSP_CTRL_LEFT)) {
                mind_undo();
                cursor = -1;
                scroll = 0;
            } else if (pad_pressed(PSP_CTRL_TRIANGLE)) {
                cursor = -1;
                scroll = 0;
                mind_run();
            } else if (pad_pressed(PSP_CTRL_SQUARE) && mind_now.end != FULL) {
                reply[0] = '\0';
                if (sys_keyboard("Say something", reply, sizeof reply))
                    mind_ask(reply);
                cursor = -1;
                scroll = 0;
                tick();
            }
        }
        mind_heat(heat);
        mind_lens(v == LAYERS);

        int count = mind_now.count;
        if (count != built) {
            int before = p.lines, reshaped = built < 0;
            built = count;
            page_build(&p, &model.tok, mind_now.ids, mind_now.kinds, count,
                       v == SIGNAL ? 58 : TEXT_COLS);
            /* Whoever is reading further up stays there. */
            scroll = reshaped || !scroll ? 0 : scroll + p.lines - before;
            /* Its own words are typed out, in time for the next one to arrive. */
            int kind = count ? mind_now.kinds[count - 1] : FORMAT;
            if (count < known || (kind != MODEL && kind != FORCED))
                shown = (float)p.length;
            speed = ((float)p.length - shown) / 0.2f;
            speed = speed < 24.0f ? 24.0f : speed;
            known = count;
        }
        shown = type_on(&p, shown, speed, dt);
        int lines = v == SIGNAL ? 1 : TEXT_LINES;
        int most = p.lines > lines ? p.lines - lines : 0;
        pushed += -pad_y() * dt * 14.0f;
        while (pushed >= 1.0f || pushed <= -1.0f) {
            int step = pushed > 0 ? 1 : -1;
            scroll += step;
            pushed -= (float)step;
        }
        scroll = scroll < 0 ? 0 : scroll > most ? most : scroll;

        signal_update(dt);
        gfx_begin();
        if (v == SIGNAL) {
            signal_draw();
            gfx_rect(0, SIGNAL_ROW_H * SIGNAL_ROWS, SCREEN_W, 1, DARK);
            transcript(&p, most - scroll, 1, SIGNAL_ROW_H * SIGNAL_ROWS + 9, (int)shown);
            gfx_end();
            if (!waiting)
                sceDisplayWaitVblankStart();
            continue;
        }
        transcript(&p, most - scroll, lines, TEXT_Y, (int)shown);
        panel(v, idle ? (cursor < 0 ? mind_now.pick : cursor) : -1);

        char line[64];
        gfx_rect(0, 17, SCREEN_W, 1, DARK);
        int x = gfx_text(SMALL, TEXT_X, 3, DIM, "LLAMAPSP // ");
        gfx_text(SMALL, x, 3, idle ? WHITE : GREEN, status(idle));
        snprintf(line, sizeof line, "memory %d/%d", count, model.cfg.seq_len);
        gfx_right(SMALL, 472, 3, DIM, line);
        if (mind_now.write_us) { /* not timed in the layer view, which is slower */
            snprintf(line, sizeof line, "%.1f tokens/s", (double)((float)mind_now.write_tokens *
                     1e6f / (float)mind_now.write_us));
            gfx_right(SMALL, 364, 3, DIM, line);
        }

        if (!idle)
            hints("\1 pause   L/R view   stick: heat, scroll   \2 leave");
        else if (mind_now.end == FULL)
            hints("\5 undo   L/R view   \2 leave");
        else if (mind_now.end == FINISHED && cursor < 0)
            hints(v == WORDS ? "\3 reply   \5 undo   \7 other endings   L/R view   \2 leave"
                             : "\3 reply   \5 undo   L/R view   \2 leave");
        else if (v != WORDS)
            hints("\1 say it   \5 undo   \6 step   \4 run   \3 reply   L/R view   \2 leave");
        else
            hints("\1 say it   \7 choose   \5 undo   \6 step   \4 run   \3 reply   \2 leave");
        gfx_end();
        if (!waiting)
            sceDisplayWaitVblankStart(); /* 30 frames a second leave more for the mind */
    }
    mind_pause();
    mind_log();
}

int main(void)
{
    scePowerSetClockFrequency(333, 333, 166);
    sys_init();
    gfx_init();
    sound_init();

    int err = lpsp_load(&model, MODEL_FILE, MIND_SEQ, loading, NULL);
    if (err == LPSP_ERR_MEMORY) /* settle for a shorter memory */
        err = lpsp_load(&model, MODEL_FILE, MIND_SEQ / 2, loading, NULL);
    if (!err)
        err = mind_init(&model);
    if (err) {
        char text[128];
        snprintf(text, sizeof text, "%s:\n%s.", MODEL_FILE, lpsp_strerror(err));
        message("NO SIGNAL", text);
        sceKernelExitGame();
    }

    static char own[200];
    int choice = 0;
    while ((choice = menu(choice)) >= 0) {
        if (choice == TYPE_YOUR_OWN) {
            if (!sys_keyboard("Say something", own, sizeof own))
                continue;
            talk(own);
        } else {
            talk(probes[choice]);
        }
        mind_reset();
    }
    sceKernelExitGame();
    return 0;
}
