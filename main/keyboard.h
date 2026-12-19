#pragma once
/* On-screen keyboard: the typed text on top, then 4 rows of characters and a row of actions. */
#include "joystick.h"
#include "lcd.h"

typedef enum { KB_NONE, KB_SEND, KB_MODE } kb_action_t;

void kb_init(lcd_t *screen, int max_chars);
void kb_draw(int mode);                     /* redraw everything */
kb_action_t kb_event(joy_event_t e);        /* move, type or delete */
const char *kb_text(void);
void kb_clear(void);
void kb_status(const char *s);              /* show a message in place of the text; NULL = text again */
