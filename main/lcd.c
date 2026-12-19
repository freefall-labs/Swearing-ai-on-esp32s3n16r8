#include "lcd.h"

#include <string.h>
#include "driver/gpio.h"
#include "esp_attr.h"
#include "esp_check.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "font5x7.h"
#include "pins.h"

#define LCD_HZ (20 * 1000 * 1000)

static DMA_ATTR uint16_t buf[LCD_W * FONT_H];

static void send(lcd_t *d, int is_data, const void *p, size_t n)
{
    if (!n) return;
    spi_transaction_t t = {.length = n * 8, .tx_buffer = p};
    gpio_set_level(PIN_A0, is_data);
    ESP_ERROR_CHECK(spi_device_polling_transmit(d->dev, &t));
}

static void cmd(lcd_t *d, uint8_t c, const uint8_t *args, size_t n)
{
    static DMA_ATTR uint8_t small[16];
    small[0] = c;
    send(d, 0, small, 1);
    if (n) {
        memcpy(small, args, n);
        send(d, 1, small, n);
    }
}
#define CMD(d, c, ...) do { const uint8_t a_[] = {__VA_ARGS__}; cmd(d, c, a_, sizeof a_); } while (0)

void lcd_bus_init(void)
{
    gpio_config_t io = {.pin_bit_mask = (1ULL << PIN_A0) | (1ULL << PIN_RESET), .mode = GPIO_MODE_OUTPUT};
    ESP_ERROR_CHECK(gpio_config(&io));
    spi_bus_config_t bus = {.sclk_io_num = PIN_SCK, .mosi_io_num = PIN_SDA, .miso_io_num = -1,
                            .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = sizeof buf};
    ESP_ERROR_CHECK(spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO));
    gpio_set_level(PIN_RESET, 1); vTaskDelay(pdMS_TO_TICKS(20));
    gpio_set_level(PIN_RESET, 0); vTaskDelay(pdMS_TO_TICKS(20));
    gpio_set_level(PIN_RESET, 1); vTaskDelay(pdMS_TO_TICKS(150));
}

void lcd_apply(lcd_t *d)
{
    uint8_t m = d->flip ? 0xA0 : 0x60;      /* sideways: MV plus MY or MX */
    CMD(d, 0x36, m | (d->bgr ? 0x08 : 0));
}

/* Panel voltages and colour curves. 1.8" modules come with different panels, so
 * d->look picks a set: 1 ST7735R, 2 the chip's own defaults, 3 ST7735S,
 * 4 and 5 ST7735R with a lower and a higher common voltage (contrast). */
void lcd_setup(lcd_t *d)
{
    cmd(d, 0x01, NULL, 0); vTaskDelay(pdMS_TO_TICKS(150));      /* software reset */
    cmd(d, 0x11, NULL, 0); vTaskDelay(pdMS_TO_TICKS(150));      /* sleep out */
    if (d->look == 3) {
        CMD(d, 0xB1, 0x05, 0x3C, 0x3C);                         /* frame rate */
        CMD(d, 0xB4, 0x03);                                     /* inversion */
        CMD(d, 0xC0, 0x28, 0x08, 0x04);                         /* power */
        CMD(d, 0xC1, 0xC0);
        CMD(d, 0xC2, 0x0D, 0x00);
        CMD(d, 0xC5, 0x1A);                                     /* common voltage */
        CMD(d, 0xE0, 0x04, 0x22, 0x07, 0x0A, 0x2E, 0x30, 0x25, 0x2A,    /* gamma */
                     0x28, 0x26, 0x2E, 0x3A, 0x00, 0x01, 0x03, 0x13);
        CMD(d, 0xE1, 0x04, 0x16, 0x06, 0x0D, 0x2D, 0x26, 0x23, 0x27,
                     0x27, 0x25, 0x2D, 0x3B, 0x00, 0x01, 0x04, 0x13);
    } else if (d->look != 2) {
        CMD(d, 0xB1, 0x01, 0x2C, 0x2D);
        CMD(d, 0xB4, 0x07);
        CMD(d, 0xC0, 0xA2, 0x02, 0x84);
        CMD(d, 0xC1, 0xC5);
        CMD(d, 0xC2, 0x0A, 0x00);
        CMD(d, 0xC5, d->look == 4 ? 0x04 : d->look == 5 ? 0x1C : 0x0E);
        CMD(d, 0xE0, 0x02, 0x1C, 0x07, 0x12, 0x37, 0x32, 0x29, 0x2D,
                     0x29, 0x25, 0x2B, 0x39, 0x00, 0x01, 0x03, 0x10);
        CMD(d, 0xE1, 0x03, 0x1D, 0x07, 0x06, 0x2E, 0x2C, 0x29, 0x2D,
                     0x2E, 0x2E, 0x37, 0x3F, 0x00, 0x00, 0x02, 0x10);
    }
    cmd(d, 0x20, NULL, 0);                                      /* colours not inverted */
    CMD(d, 0x3A, 0x05);                                         /* 16-bit colour */
    lcd_apply(d);
    cmd(d, 0x13, NULL, 0); vTaskDelay(pdMS_TO_TICKS(10));
    lcd_fill(d, 0, 0, LCD_W, LCD_H, 0);
    cmd(d, 0x29, NULL, 0); vTaskDelay(pdMS_TO_TICKS(50));       /* display on */
}

void lcd_init(lcd_t *d, int pin_cs)
{
    spi_device_interface_config_t cfg = {.clock_speed_hz = LCD_HZ, .mode = 0, .spics_io_num = pin_cs, .queue_size = 1};
    ESP_ERROR_CHECK(spi_bus_add_device(SPI2_HOST, &cfg, &d->dev));
    lcd_setup(d);
}

static void window(lcd_t *d, int x, int y, int w, int h)
{
    int x0 = x + d->xoff, x1 = x0 + w - 1, y0 = y + d->yoff, y1 = y0 + h - 1;
    CMD(d, 0x2A, x0 >> 8, x0, x1 >> 8, x1);
    CMD(d, 0x2B, y0 >> 8, y0, y1 >> 8, y1);
    cmd(d, 0x2C, NULL, 0);
}

static inline uint16_t be(uint16_t c) { return (uint16_t)(c << 8 | c >> 8); }

void lcd_fill(lcd_t *d, int x, int y, int w, int h, uint16_t color)
{
    if (w <= 0 || h <= 0) return;
    window(d, x, y, w, h);
    int total = w * h, cap = sizeof buf / 2;
    for (int i = 0; i < cap && i < total; i++) buf[i] = be(color);
    for (; total > 0; total -= cap) send(d, 1, buf, (total < cap ? total : cap) * 2);
}

void lcd_image(lcd_t *d, int x, int y, int w, int h, const uint16_t *px)
{
    window(d, x, y, w, h);
    int total = w * h, cap = sizeof buf / 2;
    while (total > 0) {
        int n = total < cap ? total : cap;
        for (int i = 0; i < n; i++) buf[i] = be(px[i]);
        send(d, 1, buf, n * 2);
        px += n; total -= n;
    }
}

void lcd_text(lcd_t *d, int x, int y, const char *s, int n, uint16_t fg, uint16_t bg)
{
    if (n > (LCD_W - x) / FONT_W) n = (LCD_W - x) / FONT_W;
    if (n <= 0) return;
    int w = n * FONT_W;
    fg = be(fg); bg = be(bg);
    for (int i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const uint8_t *g = font5x7[c >= 32 && c < 127 ? c - 32 : (c ? '?' - 32 : 0)];
        for (int col = 0; col < FONT_W; col++) {
            uint8_t bits = col < 5 ? g[col] : 0;
            for (int row = 0; row < FONT_H; row++)
                buf[row * w + i * FONT_W + col] = bits >> row & 1 ? fg : bg;
        }
    }
    window(d, x, y, w, FONT_H);
    send(d, 1, buf, w * FONT_H * 2);
}
