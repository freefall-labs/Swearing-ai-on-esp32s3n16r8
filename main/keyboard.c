#include "keyboard.h"

#include <stdio.h>
#include <string.h>

#define COLS  10
#define ROWS  5             /* the last row is the action keys */
#define KEY_W 16
#define KEY_H 18
#define TOP   36
#define LINE  (LCD_W / FONT_W)

#define WHITE  RGB(255, 255, 255)
#define C_KEY  RGB(40, 48, 64)
#define C_ACT  RGB(0, 70, 130)
#define C_SEL  RGB(255, 200, 0)
#define C_TEXT RGB(0, 24, 48)

static const char *const chars[ROWS - 1] = {"1234567890", "qwertyuiop", "asdfghjkl'", "zxcvbnm,.?"};
enum { K_MODE, K_BANG, K_SPACE, K_DEL, K_SEND, N_ACT };
static const struct { const char *label; int col, width; } act[N_ACT] = {
    {"mode", 0, 2}, {"!", 2, 1}, {"space", 3, 3}, {"del", 6, 2}, {"send", 8, 2}};

static lcd_t *scr;
static char text[128];
static int len, max_len, row = 1, col, cur_mode;

static int act_at(int c)
{
    int k = N_ACT - 1;
    while (act[k].col > c) k--;
    return k;
}

static void draw_key(int r, int c, bool selected)
{
    char one[8] = {0};
    const char *label = one;
    int c0 = c, w = 1;
    if (r < ROWS - 1) {
        one[0] = chars[r][c];
    } else {
        int k = act_at(c);
        c0 = act[k].col; w = act[k].width; label = act[k].label;
        if (k == K_MODE) { snprintf(one, sizeof one, "mode%d", cur_mode); label = one; }
    }
    uint16_t bg = selected ? C_SEL : r < ROWS - 1 ? C_KEY : C_ACT;
    int x = c0 * KEY_W, y = TOP + r * KEY_H, n = strlen(label);
    lcd_fill(scr, x + 1, y + 1, w * KEY_W - 2, KEY_H - 2, bg);
    lcd_text(scr, x + (w * KEY_W - n * FONT_W + 1) / 2, y + 5, label, n, selected ? 0 : WHITE, bg);
}

static void draw_text(const char *s, bool cursor)
{
    char line[3 * LINE + 1] = {0};
    snprintf(line, sizeof line, "%s%s", s, cursor ? "_" : "");
    for (int i = 0; i < 3; i++) lcd_text(scr, 2, 4 + i * 9, line + i * LINE, LINE, WHITE, C_TEXT);
}

void kb_init(lcd_t *screen, int max_chars)
{
    scr = screen;
    max_len = max_chars < (int)sizeof text - 1 ? max_chars : (int)sizeof text - 1;
}

void kb_draw(int mode)
{
    cur_mode = mode;
    lcd_fill(scr, 0, 0, LCD_W, LCD_H, 0);
    lcd_fill(scr, 0, 0, LCD_W, TOP - 3, C_TEXT);
    draw_text(text, true);
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c += r < ROWS - 1 ? 1 : act[act_at(c)].width)
            draw_key(r, c, r == row && (r < ROWS - 1 ? c == col : act_at(c) == act_at(col)));
}

const char *kb_text(void) { return text; }
void kb_clear(void) { len = 0; text[0] = 0; draw_text(text, true); }
void kb_status(const char *s) { draw_text(s ? s : text, !s); }

static void add(char c)
{
    if (len >= max_len) return;
    text[len++] = c;
    text[len] = 0;
    draw_text(text, true);
}

kb_action_t kb_event(joy_event_t e)
{
    int r0 = row, c0 = col;
    switch (e) {
    case JOY_UP:   row = (row + ROWS - 1) % ROWS; break;
    case JOY_DOWN: row = (row + 1) % ROWS; break;
    case JOY_LEFT:
        if (row < ROWS - 1) col = (col + COLS - 1) % COLS;
        else col = act[(act_at(col) + N_ACT - 1) % N_ACT].col;
        break;
    case JOY_RIGHT:
        if (row < ROWS - 1) col = (col + 1) % COLS;
        else col = act[(act_at(col) + 1) % N_ACT].col;
        break;
    case JOY_HOLD: return KB_SEND;
    case JOY_CLICK:
        if (row < ROWS - 1) { add(chars[row][col]); break; }
        switch (act_at(col)) {
        case K_MODE:  return KB_MODE;
        case K_BANG:  add('!'); break;
        case K_SPACE: add(' '); break;
        case K_DEL:   if (len) { text[--len] = 0; draw_text(text, true); } break;
        case K_SEND:  return KB_SEND;
        }
        break;
    default: break;
    }
    if (row != r0 || col != c0) {
        draw_key(r0, c0, false);
        draw_key(row, col, true);
    }
    return KB_NONE;
}
