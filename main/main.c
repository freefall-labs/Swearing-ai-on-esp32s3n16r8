/* Gaali bot on the ESP32-S3: one screen shows the chat, the other a keyboard driven by the
 * joystick. Typing over USB serial works too. All drawing happens in bot_task. */
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "gbot.h"
#include "joystick.h"
#include "keyboard.h"
#include "lcd.h"
#include "pins.h"
#include "splash.h"

#define COLS (LCD_W / FONT_W)           /* 26 */
#define ROWS (LCD_H / FONT_H - 1)       /* 15, below the title bar */
#define WHITE RGB(255, 255, 255)
#define C_YOU RGB(90, 220, 255)
#define C_BOT RGB(255, 225, 90)
#define C_BAR RGB(0, 60, 130)
#define C_ERR RGB(255, 80, 80)

static lcd_t scr = {.look = 1}, keys = {.look = 1};     /* chat and keyboard screens */

/* ------------------------------------------------ scrolling chat text */

static char cell[ROWS][COLS];           /* 0 = blank */
static uint16_t row_color[ROWS];
static int cur_r, cur_c;

static void draw_row(int r) { lcd_text(&scr, 0, (r + 1) * FONT_H, cell[r], COLS, row_color[r], 0); }

static void draw_chat(void)
{
    lcd_fill(&scr, 0, 0, LCD_W, LCD_H, 0);
    for (int r = 0; r < ROWS; r++) draw_row(r);
}

static void chat_newline(void)
{
    uint16_t color = row_color[cur_r];
    cur_c = 0;
    if (cur_r < ROWS - 1) {
        row_color[++cur_r] = color;
        return;
    }
    memmove(cell[0], cell[1], sizeof cell - COLS);
    memmove(row_color, row_color + 1, sizeof row_color - sizeof row_color[0]);
    memset(cell[ROWS - 1], 0, COLS);
    for (int r = 0; r < ROWS; r++) draw_row(r);
}

static void chat_putc(char ch)
{
    if (cur_c == COLS) {                /* line full: move the unfinished word down */
        char tail[COLS];
        int n = 0, sp = COLS - 1, r = cur_r;
        if (ch == ' ') { chat_newline(); return; }
        while (sp > 0 && cell[r][sp] != ' ') sp--;
        if (sp > 0) {
            n = COLS - 1 - sp;
            memcpy(tail, &cell[r][sp + 1], n);
            memset(&cell[r][sp], 0, COLS - sp);
            draw_row(r);
        }
        chat_newline();
        memcpy(cell[cur_r], tail, n);
        cur_c = n;
    }
    cell[cur_r][cur_c++] = ch;
    draw_row(cur_r);
}

static void chat_start(uint16_t color)
{
    if (cur_c) chat_newline();
    row_color[cur_r] = color;
}

static void chat_line(uint16_t color, const char *s)
{
    chat_start(color);
    while (*s) chat_putc(*s++);
}

static void title(const char *s)
{
    lcd_fill(&scr, 0, 0, LCD_W, FONT_H, C_BAR);
    lcd_text(&scr, 2, 0, s, strlen(s), WHITE, C_BAR);
}

/* A white frame on the outermost pixels shows shifted screens; labels show swapped colours. */
static void test_screen(lcd_t *d)
{
    static const struct { const char *name; uint16_t c; } bar[] = {
        {"RED", RGB(255, 0, 0)}, {"GREEN", RGB(0, 255, 0)}, {"BLUE", RGB(0, 0, 255)}};
    lcd_fill(d, 0, 0, LCD_W, LCD_H, WHITE);
    lcd_fill(d, 1, 1, LCD_W - 2, LCD_H - 2, 0);
    for (int i = 0; i < 3; i++) {
        lcd_fill(d, 8, 10 + i * 26, 144, 22, bar[i].c);
        lcd_text(d, 12, 17 + i * 26, bar[i].name, strlen(bar[i].name), i == 1 ? 0 : WHITE, bar[i].c);
    }
    char label[] = "look 0  black here";
    label[5] = '0' + d->look;
    lcd_text(d, 12, 94, label, sizeof label - 1, WHITE, 0);
    lcd_text(d, 12, 106, "abcdef 0123456789 ?!", 20, C_BOT, 0);
}

/* ------------------------------------------------ model and serial */

static void fail(const char *why)
{
    printf("ERROR: %s\n", why);
    chat_line(C_ERR, why);
    for (;;) vTaskDelay(portMAX_DELAY);
}

/* Second core: a helper task on core 0 does the upper half of each job. */
static TaskHandle_t helper;
static struct { void (*fn)(void *, int, int); void *arg; int from, to; } job;
static atomic_bool job_done;

static void helper_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        job.fn(job.arg, job.from, job.to);
        atomic_store(&job_done, true);
    }
}

static void both_cores(void (*fn)(void *, int, int), void *arg, int n)
{
    job.fn = fn; job.arg = arg; job.from = n / 2; job.to = n;
    atomic_store(&job_done, false);
    xTaskNotifyGive(helper);
    fn(arg, 0, n / 2);
    while (!atomic_load(&job_done)) { }     /* the halves are equal, so this is short */
}

static GbModel m;
static GbState s;
static size_t model_size;

/* Copy the model from its flash partition to PSRAM, which is faster to read, and set it up.
 * Returns NULL or what went wrong. Memory-mapped, so the animation keeps running meanwhile. */
static const char *load_model(void)
{
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    uint32_t h[16];
    if (!p || esp_partition_read(p, 0, h, sizeof h) != ESP_OK) return "no model partition";
    if (memcmp(h, "GBOT", 4) || h[13] > p->size) return "no model in flash";
    if (h[1] < 2) return "old .bin, export again";
    model_size = h[13];
    void *data = heap_caps_aligned_alloc(64, model_size, MALLOC_CAP_SPIRAM);
    if (!data) return "model too big for psram";
    const void *flash;
    esp_partition_mmap_handle_t map;
    if (esp_partition_mmap(p, 0, model_size, ESP_PARTITION_MMAP_DATA, &flash, &map) != ESP_OK)
        return "model read failed";
    memcpy(data, flash, model_size);
    esp_partition_munmap(map);
    if (gb_load(&m, data, model_size)) return "bad model file";
    if (gb_state_init(&s, &m)) return "not enough memory";
    return NULL;
}

static const char *load_error;
static int load_ms;
static atomic_bool load_done;

static void load_task(void *arg)
{
    (void)arg;
    int64_t t0 = esp_timer_get_time();
    load_error = load_model();
    load_ms = (esp_timer_get_time() - t0) / 1000;
    atomic_store(&load_done, true);
    vTaskDelete(NULL);
}

/* Play the boot animation until the model is loaded, and at least once through. */
static void splash(void)
{
    static lcd_t *const both[] = {&scr, &keys};
    splash_begin(both, 2);
    int64_t t0 = esp_timer_get_time();
    int ms = 0, frames = 0;
    while (ms < SPLASH_MIN_MS || !atomic_load(&load_done)) {
        splash_draw(ms);
        frames++;
        vTaskDelay(1);
        ms = (esp_timer_get_time() - t0) / 1000;
    }
    printf("boot animation: %d ms, %d frames per second\n", ms, frames * 1000 / ms);
}

/* Collect typed characters without waiting. True when a whole line is ready. */
static bool poll_line(char *line, int cap)
{
    static int n;
    char c;
    while (usb_serial_jtag_read_bytes(&c, 1, 0) == 1) {
        if (c == '\r' || c == '\n') {
            if (!n) continue;           /* also skips the second half of \r\n */
            line[n] = 0;
            n = 0;
            printf("\n");
            return true;
        }
        if (c == 8 || c == 127) {
            if (n) { n--; printf("\b \b"); }
        } else if (c >= 32 && c < 127 && n < cap - 1) {
            line[n++] = c;
            putchar(c);
        }
        fflush(stdout);
    }
    return false;
}

static void on_char(char c, void *user)
{
    (void)user;
    putchar(c);
    fflush(stdout);
    chat_putc(c);
}

static void help(void)
{
    printf("Commands: /0 polite, /1 taunts, /2 gaali, /temp 0.7 (0 = not random)\n"
           "Screen:   /screen 1 (chat) or /screen 2 (keyboard) picks one for these:\n"
           "          /test  /flip  /bgr (swap red and blue)  /shift X Y  /look 1 to 5\n"
           "Joystick: /joy (show readings)  /joyx  /joyy (reverse)  /joyswap\n"
           "          /keys lrudch  acts like moves, click and hold\n"
           "/redraw restores both screens, /boot plays the boot animation\n");
}

static GbSampler sp = {0.7f, 12, 1};
static int mode = 2;

static void draw_title(void)
{
    char bar[32];
    snprintf(bar, sizeof bar, "gaali bot  mode %d", mode);
    title(bar);
}

static void redraw(void)
{
    draw_chat();
    draw_title();
    kb_draw(mode);
}

static void ask(const char *text)
{
    static char out[200];
    draw_chat();                        /* also clears a test picture */
    draw_title();
    chat_line(C_YOU, "> ");
    for (const char *p = text; *p; p++) chat_putc(*p);
    chat_start(C_BOT);
    kb_status("wait...");
    printf("bot: ");
    int ids[GB_MAX_INPUT + 2], prompt = gb_encode_prompt(&m, mode, text, ids);
    int64_t t0 = esp_timer_get_time();
    int n = gb_reply(&m, &s, &sp, mode, text, out, sizeof out, on_char, NULL);
    float sec = (esp_timer_get_time() - t0) / 1e6f;
    printf("\n[%d + %d chars in %.2f s, %.1f per second]\nyou: ", prompt, n, sec, (prompt + n) / sec);
    fflush(stdout);
    kb_status(NULL);
    joy_ignore_press();
}

static void joy_event(joy_event_t e)
{
    if (e == JOY_NONE) return;
    switch (kb_event(e)) {
    case KB_MODE:
        mode = (mode + 1) % 3;
        draw_title();
        kb_draw(mode);
        break;
    case KB_SEND: {
        const char *t = kb_text();
        if (!t[strspn(t, " ")]) break;  /* nothing typed */
        char msg[GB_MAX_INPUT + 1];
        strlcpy(msg, t, sizeof msg);
        kb_clear();
        printf("%s\n", msg);
        ask(msg);
        break;
    }
    default: break;
    }
}

static void command(const char *line)
{
    static lcd_t *d = &scr;
    int x, y;
    if (line[1] >= '0' && line[1] <= '2' && !line[2]) {
        mode = line[1] - '0';
        redraw();
    } else if (!strncmp(line, "/temp ", 6)) {
        sp.temperature = strtof(line + 6, NULL);
    } else if (!strcmp(line, "/screen 1")) {
        d = &scr;
    } else if (!strcmp(line, "/screen 2")) {
        d = &keys;
    } else if (!strcmp(line, "/test")) {
        test_screen(d);
    } else if (!strcmp(line, "/flip")) {
        d->flip = !d->flip; lcd_apply(d); test_screen(d);
    } else if (!strcmp(line, "/bgr")) {
        d->bgr = !d->bgr; lcd_apply(d); test_screen(d);
    } else if (!strncmp(line, "/look ", 6) && line[6] >= '1' && line[6] <= '5' && !line[7]) {
        d->look = line[6] - '0'; lcd_setup(d); test_screen(d);
    } else if (sscanf(line, "/shift %d %d", &x, &y) == 2 && x >= 0 && x <= 4 && y >= 0 && y <= 4) {
        d->xoff = x; d->yoff = y; test_screen(d);
    } else if (!strcmp(line, "/boot")) {
        splash();
        redraw();
    } else if (!strcmp(line, "/redraw")) {
        redraw();
    } else if (!strcmp(line, "/joy")) {
        for (int i = 0; i < 25; i++) {
            bool down;
            joy_raw(&x, &y, &down);
            printf("x %4d  y %4d  %s\n", x, y, down ? "pressed" : "");
            vTaskDelay(pdMS_TO_TICKS(200));
        }
        joy_ignore_press();
    } else if (!strcmp(line, "/joyx")) {
        joy_flip_x = !joy_flip_x;
    } else if (!strcmp(line, "/joyy")) {
        joy_flip_y = !joy_flip_y;
    } else if (!strcmp(line, "/joyswap")) {
        joy_swap = !joy_swap;
    } else if (!strncmp(line, "/keys ", 6)) {
        static const char code[] = " lrudch";       /* same order as joy_event_t */
        for (const char *p = line + 6; *p; p++) {
            const char *q = strchr(code, *p);
            if (q) joy_event((joy_event_t)(q - code));
        }
        printf("typed: \"%s\"\n", kb_text());
    } else {
        help();
    }
}

static void bot_task(void *arg)
{
    (void)arg;
    static char line[128];
    sp.rng = esp_random() | 1;

    lcd_bus_init();
    lcd_init(&scr, PIN_CS_CHAT);
    lcd_init(&keys, PIN_CS_KEYS);
    kb_init(&keys, GB_MAX_INPUT);
    joy_init();
    xTaskCreatePinnedToCore(load_task, "load", 6144, NULL, 4, NULL, 0);
    splash();
    redraw();
    if (load_error) fail(load_error);
    xTaskCreatePinnedToCore(helper_task, "helper", 4096, NULL, 5, &helper, 0);
    s.parallel = both_cores;
    printf("\nModel ready in %d ms: dim %d, %d layers, %u KB. PSRAM free %u KB, internal free %u KB\n",
           load_ms, m.dim, m.n_layers, (unsigned)(model_size / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    help();
    chat_line(WHITE, "move the stick, press to type, hold to send");
    printf("you: ");
    fflush(stdout);

    for (;;) {
        joy_event(joy_poll());
        if (poll_line(line, sizeof line)) {
            if (line[0] == '/') {
                command(line);
                printf("you: ");
                fflush(stdout);
            } else {
                ask(line);
            }
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

void app_main(void)
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    usb_serial_jtag_vfs_use_driver();
    xTaskCreatePinnedToCore(bot_task, "bot", 16 * 1024, NULL, 5, NULL, 1);
}
