#pragma once
/* Wiring. VCC and LED go to 3V3, GND to GND. */
#define PIN_SCK       12
#define PIN_SDA       11
#define PIN_A0         9   /* data/command, shared by both screens */
#define PIN_RESET      8   /* shared by both screens */
#define PIN_CS_CHAT   10
#define PIN_CS_KEYS   14
/* Joystick: its "+5V" pin goes to 3V3 */
#define PIN_JOY_X      1
#define PIN_JOY_Y      2
#define PIN_JOY_SW     4
