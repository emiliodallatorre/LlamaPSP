/* LlamaPSP: a language model writing bedtime stories on a PlayStation Portable. */
#include "lpsp.h"
#include "story.h"
#include "ui.h"

#include <pspctrl.h>
#include <pspkernel.h>
#include <psppower.h>
#include <pspthreadman.h>
#include <stdio.h>
#include <string.h>

PSP_MODULE_INFO("LlamaPSP", 0, 1, 0);
PSP_MAIN_THREAD_ATTR(THREAD_ATTR_USER | THREAD_ATTR_VFPU);
PSP_MAIN_THREAD_STACK_SIZE_KB(128);
PSP_HEAP_SIZE_KB(-1); /* everything but 4 MB, left for threads and the keyboard */
PSP_HEAP_THRESHOLD_SIZE_KB(4096);

#define MODEL_FILE "model.lpsp"
#define MARGIN 28
#define LINE_H 18
#define LINES 11
#define MAX_LINES 512

static const char *const openings[] = {
    "Once upon a time",
    "The little dragon was afraid of the dark",
    "Lily found a strange key in the garden",
    "One day, a robot came to the village",
    "Deep in the forest, a bear had a secret",
};
#define N_OPENINGS ((int)(sizeof openings / sizeof *openings))
#define WRITE_YOUR_OWN N_OPENINGS

static const struct {
    const char *name;
    float temperature;
} moods[] = {{"Calm", 0.5f}, {"Playful", 0.8f}, {"Wild", 1.1f}};
#define N_MOODS ((int)(sizeof moods / sizeof *moods))

static lpsp_model model;
static story tale;

static void footer(const char *left, const char *right)
{
    ui_rect(MARGIN, 246, SCREEN_W - 2 * MARGIN, 1, FADED);
    ui_text(FONT_SMALL, MARGIN, 262, FADED, -1, left);
    ui_text(FONT_SMALL, SCREEN_W - MARGIN, 262, FADED, 1, right);
}

static void loading(size_t done, size_t total, void *user)
{
    (void)user;
    float w = 240.0f, x = (SCREEN_W - w) / 2;
    ui_begin();
    ui_text(FONT_TITLE, SCREEN_W / 2, 120, INK, 0, "LlamaPSP");
    ui_text(FONT_SMALL, SCREEN_W / 2, 142, FADED, 0, "Opening the storybook...");
    ui_rect(x, 160, w, 4, 0x40000000 | (FADED & 0xffffff));
    ui_rect(x, 160, w * (float)done / (float)total, 4, ACCENT);
    ui_text(FONT_SMALL, SCREEN_W - MARGIN, 262, FADED, 1, APP_VERSION);
    ui_end();
}

/* Shows a message until a button is pressed. */
static void message(const char *title, const char *text)
{
    char copy[512];
    snprintf(copy, sizeof copy, "%s", text);
    while (!ui_exiting()) {
        ui_poll();
        if (ui_pressed(PSP_CTRL_CROSS | PSP_CTRL_CIRCLE))
            return;
        ui_begin();
        ui_text(FONT_TITLE, SCREEN_W / 2, 56, ACCENT, 0, title);
        float y = 90;
        char *line = copy;
        for (char *p = copy;; p++) {
            char c = *p;
            if (c && c != '\n')
                continue;
            *p = '\0';
            ui_text(FONT_BODY, SCREEN_W / 2, y, INK, 0, line);
            *p = c;
            y += LINE_H + 2;
            line = p + 1;
            if (!c)
                break;
        }
        footer("X  OK", "");
        ui_end();
    }
}

/* Returns the chosen opening, or -1 to quit. */
static int menu(int choice, int *mood)
{
    while (!ui_exiting()) {
        ui_poll();
        if (ui_pressed(PSP_CTRL_DOWN))
            choice = (choice + 1) % (N_OPENINGS + 1);
        if (ui_pressed(PSP_CTRL_UP))
            choice = (choice + N_OPENINGS) % (N_OPENINGS + 1);
        if (ui_pressed(PSP_CTRL_RIGHT) && *mood < N_MOODS - 1)
            ++*mood;
        if (ui_pressed(PSP_CTRL_LEFT) && *mood > 0)
            --*mood;
        if (ui_pressed(PSP_CTRL_CROSS | PSP_CTRL_START))
            return choice;
        if (ui_pressed(PSP_CTRL_SELECT)) {
            char report[400];
            ui_begin();
            ui_text(FONT_BODY, SCREEN_W / 2, 136, INK, 0, "Measuring...");
            ui_end();
            benchmark(&model, report, sizeof report);
            message("Benchmark", report);
        }

        ui_begin();
        ui_text(FONT_TITLE, MARGIN, 42, ACCENT, -1, "Tell me a story");
        for (int i = 0; i <= N_OPENINGS; i++) {
            float y = 74 + 22 * (float)i;
            char line[96];
            if (i == WRITE_YOUR_OWN)
                snprintf(line, sizeof line, "Write your own opening");
            else
                snprintf(line, sizeof line, "%s...", openings[i]);
            if (i == choice)
                ui_rect(MARGIN - 8, y - 15, SCREEN_W - 2 * MARGIN + 16, 21, 0x283c4fb5);
            ui_text(FONT_BODY, MARGIN, y, i == choice ? ACCENT : INK, -1, line);
        }
        float x = MARGIN + ui_text(FONT_SMALL, MARGIN, 222, FADED, -1, "Mood:") + 10;
        for (int i = 0; i < N_MOODS; i++)
            x += ui_text(FONT_SMALL, x, 222, i == *mood ? ACCENT : FADED, -1,
                         moods[i].name) + 14;
        footer("X  Begin     Left/Right  Mood", "SELECT  Benchmark");
        ui_end();
    }
    return -1;
}

/* Splits text into lines that fit the page. Returns how many; line i spans
 * starts[i] up to starts[i + 1]. */
static int wrap(const char *text, int length, int *starts)
{
    const float width = SCREEN_W - 2 * MARGIN;
    int n = 0, line = 0, space = -1;
    starts[n++] = 0;
    for (int i = 0; i < length && n < MAX_LINES; i++) {
        if (text[i] == '\n') {
            line = starts[n++] = i + 1;
            space = -1;
        } else if (text[i] == ' ') {
            space = i;
        } else if ((i + 1 == length || text[i + 1] == ' ' || text[i + 1] == '\n') &&
                   space >= line &&
                   ui_measure(FONT_BODY, text + line, i + 1 - line) > width) {
            line = starts[n++] = space + 1;
            space = -1;
        }
    }
    return n;
}

/* Returns 1 to write another version of the same story, 0 to go to the menu. */
static int read_story(const char *prompt, float temperature)
{
    static int starts[MAX_LINES + 1];
    int first = 0, follow = 1, drawn = -1, n = 1, again = 0, logged = 0;
    char status[96];
    if (story_start(&tale, &model, prompt, temperature,
                    sceKernelGetSystemTimeLow() * 2654435761u) < 0) {
        message("Oh no", "The story could not be started.");
        return 0;
    }
    while (!ui_exiting()) {
        story_phase phase = tale.phase;
        int length = tale.length;
        ui_poll();
        if (ui_pressed(PSP_CTRL_CIRCLE))
            break;
        if (phase == STORY_DONE && ui_pressed(PSP_CTRL_CROSS)) {
            again = 1;
            break;
        }
        int redraw = length != drawn || (phase == STORY_DONE && !logged);
        if (phase == STORY_DONE && !logged) {
            story_log(&tale);
            logged = 1;
        }
        if (length != drawn)
            n = wrap(tale.text, length, starts);
        int last = n > LINES ? n - LINES : 0;
        if (ui_pressed(PSP_CTRL_UP) && (follow ? last : first) > 0) {
            first = (follow ? last : first) - 1;
            follow = 0;
            redraw = 1;
        }
        if (ui_pressed(PSP_CTRL_DOWN) && !follow) {
            if (++first >= last)
                follow = 1;
            redraw = 1;
        }
        if (follow)
            first = last;
        /* Drawing takes time away from the model, so only do it on changes. */
        if (!redraw) {
            sceKernelDelayThread(16000);
            continue;
        }
        drawn = length;
        starts[n] = length;

        ui_begin();
        for (int i = first; i < n && i < first + LINES; i++) {
            int len = starts[i + 1] - starts[i];
            while (len && (tale.text[starts[i] + len - 1] == '\n' ||
                           tale.text[starts[i] + len - 1] == ' '))
                len--;
            if (len)
                ui_text_n(FONT_BODY, MARGIN, 34 + LINE_H * (float)(i - first), INK,
                          tale.text + starts[i], len);
        }
        float speed = tale.write_us ? (float)tale.tokens * 1e6f / (float)tale.write_us : 0;
        snprintf(status, sizeof status, "%d tokens   %.1f tokens/s", tale.tokens,
                 (double)speed);
        footer(phase == STORY_READING ? "Thinking...     O  Stop"
               : phase == STORY_WRITING ? "Writing...     O  Stop"
               : tale.cut_short ? "To be continued!     X  Another     O  Menu"
                                : "The end.     X  Another     O  Menu", status);
        ui_end();
    }
    story_stop();
    return again;
}

int main(void)
{
    scePowerSetClockFrequency(333, 333, 166);
    if (ui_init() < 0)
        sceKernelExitGame();

    int err = lpsp_load(&model, MODEL_FILE, 256, loading, NULL);
    if (err) {
        char text[128];
        snprintf(text, sizeof text, "%s:\n%s.", MODEL_FILE, lpsp_strerror(err));
        message("No storybook", text);
        sceKernelExitGame();
    }

    static char own[100];
    int choice = 0, mood = 1;
    while ((choice = menu(choice, &mood)) >= 0) {
        const char *prompt = own;
        if (choice != WRITE_YOUR_OWN)
            prompt = openings[choice];
        else if (!ui_keyboard("How does the story begin?", own, sizeof own))
            continue;
        while (read_story(prompt, moods[mood].temperature))
            ;
    }
    sceKernelExitGame();
    return 0;
}
