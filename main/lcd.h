#pragma once
/* Small ST7735 driver for 1.8" 128x160 SPI screens, used sideways (160x128). */
#include <stdbool.h>
#include <stdint.h>
#include "driver/spi_master.h"

#define LCD_W 160
#define LCD_H 128
#define FONT_W 6
#define FONT_H 8

#define RGB(r, g, b) ((uint16_t)((((r) & 0xF8) << 8) | (((g) & 0xFC) << 3) | ((b) >> 3)))

typedef struct {
    spi_device_handle_t dev;
    bool flip;          /* rotate by 180 degrees */
    bool bgr;           /* swap red and blue (depends on the module) */
    int look;           /* panel settings 1-5, see lcd_setup */
    int xoff, yoff;     /* some modules are shifted by 1-2 pixels */
} lcd_t;

void lcd_bus_init(void);                   /* once: shared SPI bus, A0 and RESET */
void lcd_init(lcd_t *d, int pin_cs);       /* once per screen */
void lcd_setup(lcd_t *d);                  /* after changing look: restarts and clears the screen */
void lcd_apply(lcd_t *d);                  /* after changing flip or bgr */
void lcd_fill(lcd_t *d, int x, int y, int w, int h, uint16_t color);
/* Draw a picture of w x h RGB() pixels. */
void lcd_image(lcd_t *d, int x, int y, int w, int h, const uint16_t *px);
/* Draw n characters (0 = blank) in one line. */
void lcd_text(lcd_t *d, int x, int y, const char *s, int n, uint16_t fg, uint16_t bg);
