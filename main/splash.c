#include "splash.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

#define PI 3.14159265f
#define LOGO   64                       /* logo size in pixels */
#define LOGO_X ((LCD_W - LOGO) / 2)
#define LOGO_Y 8
#define TEXT   "dimag kharab na kar"
#define TEXT_N ((int)sizeof TEXT - 1)
#define FACE   16
#define TEXT_X ((LCD_W - TEXT_N * FONT_W - 4 - FACE) / 2)
#define TEXT_Y 81
#define SPIN   28                       /* loading circle size */
#define SPIN_X ((LCD_W - SPIN) / 2)
#define SPIN_Y 98

/* Timeline in ms */
#define T_BOLT 700
#define T_TEXT 1000
#define T_FACE (T_TEXT + TEXT_N * 35)

static const char *const face[FACE] = {     /* Y yellow, K dark, T tongue */
    ".....YYYYYY.....",
    "...YYYYYYYYYY...",
    "..YYYYYYYYYYYY..",
    ".YYYYYYYYYYYYYY.",
    ".YYKYYYYYYYYKYY.",
    "YYYYKYYYYYYKYYYY",
    "YYYYYKYYYYKYYYYY",
    "YYYYKYYYYYYKYYYY",
    "YYYKYYYYYYYYKYYY",
    "YYYYYYYYYYYYYYYY",
    "YYYKKKKKKKKKKYYY",
    ".YYKKKTTTTKKKYY.",
    ".YYYKKTTTTKKYYY.",
    "..YYYYTTTTYYYY..",
    "...YYYTTTTYYY...",
    ".....YTTTTY.....",
};

static lcd_t *const *scr;
static int n_scr, text_drawn;
static bool face_drawn;
static uint8_t g_cover[LOGO][LOGO], g_when[LOGO][LOGO], bolt[LOGO][LOGO];   /* smooth shapes */
static uint16_t img[LOGO * LOGO];

static void show(int x, int y, int w, int h)
{
    for (int i = 0; i < n_scr; i++) lcd_image(scr[i], x, y, w, h, img);
}

/* Position along the pen stroke of the G, 0..1, or -1 outside it. Origin is the logo centre. */
static float g_stroke(float x, float y)
{
    if (x >= 12 && x <= 29 && y >= 0 && y <= 9 && x * x + y * y <= 29 * 29) return 1.0f;    /* bar */
    float r2 = x * x + y * y;
    if (r2 < 20 * 20 || r2 > 29 * 29) return -1;
    float a = atan2f(-y, x) * (180 / PI);       /* 0 = right, 90 = up */
    if (a < 0) a += 360;
    return a < 38 ? -1 : (a - 38) / 322 * 0.95f;
}

static bool in_bolt(float x, float y)
{
    static const float p[][2] = {{4, -18}, {-10, 3}, {-2, 3}, {-5, 18}, {9, -4}, {1, -4}};
    bool in = false;
    for (int i = 0, j = 5; i < 6; j = i++)
        if ((p[i][1] > y) != (p[j][1] > y) &&
            x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) in = !in;
    return in;
}

void splash_begin(lcd_t *const *screens, int n)
{
    scr = screens; n_scr = n; text_drawn = 0; face_drawn = false;
    for (int i = 0; i < n; i++) lcd_fill(scr[i], 0, 0, LCD_W, LCD_H, 0);
    for (int y = 0; y < LOGO; y++)
        for (int x = 0; x < LOGO; x++) {
            int g = 0, b = 0;
            float when = 0;
            for (int s = 0; s < 16; s++) {      /* 4x4 samples per pixel for smooth edges */
                float sx = x - LOGO / 2 + (s % 4 + 0.5f) / 4, sy = y - LOGO / 2 + (s / 4 + 0.5f) / 4;
                float t = g_stroke(sx, sy);
                if (t >= 0) { g++; if (t > when) when = t; }
                b += in_bolt(sx, sy);
            }
            g_cover[y][x] = g * 255 / 16;
            g_when[y][x] = when * 255;
            bolt[y][x] = b * 255 / 16;
        }
}

static int mix(int a, int b, int t) { return a + (b - a) * t / 255; }

static void draw_logo(int ms)
{
    int pen = ms >= T_BOLT ? 255 : ms * 255 / T_BOLT;
    int strike = ms < T_BOLT ? 0 : (ms - T_BOLT) * LOGO / 120;                      /* top to bottom */
    int flash = ms < T_BOLT + 120 ? 0 : 255 - (ms - T_BOLT - 120) * 255 / 350;      /* fades out */
    if (flash < 0) flash = 0;
    int glow = 222 + 33 * cosf((ms - T_BOLT) * 2 * PI / 1200);                      /* bolt pulses */
    for (int y = 0; y < LOGO; y++)
        for (int x = 0; x < LOGO; x++) {
            int c = g_when[y][x] <= pen ? g_cover[y][x] : 0, t = y * 255 / LOGO;
            int r = mix(0, 150, t) * c / 255, g = mix(220, 60, t) * c / 255, b = 255 * c / 255;
            int k = y < strike ? bolt[y][x] : 0;
            r = mix(r, 255 * glow / 255, k); g = mix(g, 215 * glow / 255, k); b = mix(b, 0, k);
            int f = flash * (c > k ? c : k) / 255;
            img[y * LOGO + x] = RGB(mix(r, 255, f), mix(g, 255, f), mix(b, 255, f));
        }
    show(LOGO_X, LOGO_Y, LOGO, LOGO);
}

/* Dots chasing each other around a circle: bunching up at the top, quick at the bottom. */
static void draw_spinner(int ms)
{
    float dx[6], dy[6];
    for (int i = 0; i < 6; i++) {
        float u = ms / 1600.0f - i * 0.055f;
        u -= floorf(u);
        float a = 2 * PI * (u + 0.11f * sinf(2 * PI * u));      /* clockwise */
        a += PI;
        dx[i] = SPIN / 2 + 10.5f * sinf(a);
        dy[i] = SPIN / 2 - 10.5f * cosf(a);
    }
    for (int y = 0; y < SPIN; y++)
        for (int x = 0; x < SPIN; x++) {
            float best = 0;
            for (int i = 0; i < 6; i++) {
                float ex = x + 0.5f - dx[i], ey = y + 0.5f - dy[i];
                float c = 2.1f - sqrtf(ex * ex + ey * ey);      /* dot radius about 1.6 */
                if (c > best) best = c;
            }
            int v = best >= 1 ? 255 : best * 255;
            img[y * SPIN + x] = RGB(v, v, v);
        }
    show(SPIN_X, SPIN_Y, SPIN, SPIN);
}

static void draw_face(void)
{
    for (int y = 0; y < FACE; y++)
        for (int x = 0; x < FACE; x++) {
            char c = face[y][x];
            img[y * FACE + x] = c == 'Y' ? RGB(255, 205, 40) : c == 'K' ? RGB(70, 35, 0)
                              : c == 'T' ? RGB(255, 80, 120) : 0;
        }
    show(TEXT_X + TEXT_N * FONT_W + 4, TEXT_Y - 4, FACE, FACE);
}

void splash_draw(int ms)
{
    draw_logo(ms);
    if (ms < T_TEXT) return;
    int n = (ms - T_TEXT) / 35 + 1;
    if (n > TEXT_N) n = TEXT_N;
    if (n != text_drawn) {
        for (int i = 0; i < n_scr; i++) lcd_text(scr[i], TEXT_X, TEXT_Y, TEXT, n, RGB(255, 255, 255), 0);
        text_drawn = n;
    }
    if (ms >= T_FACE && !face_drawn) {
        draw_face();
        face_drawn = true;
    }
    draw_spinner(ms - T_TEXT);
}
