#pragma once
/* Analog joystick with a push button. */
#include <stdbool.h>

typedef enum { JOY_NONE, JOY_LEFT, JOY_RIGHT, JOY_UP, JOY_DOWN, JOY_CLICK, JOY_HOLD } joy_event_t;

extern bool joy_flip_x, joy_flip_y, joy_swap;   /* depends on how the joystick is mounted */

void joy_init(void);                            /* leave the stick alone: learns its centre */
joy_event_t joy_poll(void);                     /* call about every 10 ms */
void joy_ignore_press(void);                    /* drop a press that is still held down */
void joy_raw(int *x, int *y, bool *pressed);    /* 0..4095 */
