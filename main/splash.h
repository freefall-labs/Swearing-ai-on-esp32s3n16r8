#pragma once
/* Boot animation: a G with a lightning bolt, a line of text and a loading circle. */
#include "lcd.h"

#define SPLASH_MIN_MS 8000      /* long enough to see all of it */

void splash_begin(lcd_t *const *screens, int n);    /* clears the screens */
void splash_draw(int ms);                           /* draw the frame for this time */
