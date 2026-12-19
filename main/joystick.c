#include "joystick.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "driver/gpio.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "pins.h"

#define PUSHED      900     /* this far from the centre counts as a move */
#define RELEASED    600
#define REPEAT_1_MS 350     /* holding the stick repeats the move */
#define REPEAT_MS   130
#define DEBOUNCE_MS 25
#define HOLD_MS     700

bool joy_flip_x, joy_flip_y, joy_swap;

static adc_oneshot_unit_handle_t adc;
static adc_channel_t chan[2];
static int centre[2];
static bool axis_ok[2];
static joy_event_t dir;
static int64_t next_ms, press_ms;
static bool pressed, handled;

static int64_t now_ms(void) { return esp_timer_get_time() / 1000; }

static int read_axis(int a)
{
    int sum = 0, v = 0;
    for (int i = 0; i < 4; i++) {
        if (adc_oneshot_read(adc, chan[a], &v) != ESP_OK) v = centre[a];
        sum += v;
    }
    return sum / 4;
}

void joy_raw(int *x, int *y, bool *down)
{
    *x = read_axis(0);
    *y = read_axis(1);
    *down = gpio_get_level(PIN_JOY_SW) == 0;
}

void joy_init(void)
{
    static const int pin[2] = {PIN_JOY_X, PIN_JOY_Y};
    gpio_config_t io = {.pin_bit_mask = 1ULL << PIN_JOY_SW, .mode = GPIO_MODE_INPUT, .pull_up_en = GPIO_PULLUP_ENABLE};
    ESP_ERROR_CHECK(gpio_config(&io));
    adc_oneshot_unit_init_cfg_t unit = {.unit_id = ADC_UNIT_1};
    adc_oneshot_chan_cfg_t cfg = {.atten = ADC_ATTEN_DB_12, .bitwidth = ADC_BITWIDTH_12};
    ESP_ERROR_CHECK(adc_oneshot_new_unit(&unit, &adc));
    for (int a = 0; a < 2; a++) {
        adc_unit_t u;
        ESP_ERROR_CHECK(adc_oneshot_io_to_channel(pin[a], &u, &chan[a]));
        ESP_ERROR_CHECK(adc_oneshot_config_channel(adc, chan[a], &cfg));
        int sum = 0;
        for (int i = 0; i < 16; i++) sum += read_axis(a);
        centre[a] = sum / 16;
        /* A resting stick sits near the middle. If not, ignore it rather than move by itself. */
        axis_ok[a] = centre[a] > 1200 && centre[a] < 2900;
        printf("joystick %c: centre %d%s\n", 'X' + a, centre[a], axis_ok[a] ? "" : "  <- IGNORED, check the wiring");
    }
}

void joy_ignore_press(void)
{
    pressed = handled = gpio_get_level(PIN_JOY_SW) == 0;
    press_ms = now_ms();
}

joy_event_t joy_poll(void)
{
    int64_t t = now_ms();

    bool down = gpio_get_level(PIN_JOY_SW) == 0;
    if (down && !pressed) {
        pressed = true; handled = false; press_ms = t;
    } else if (down && !handled && t - press_ms >= HOLD_MS) {
        handled = true;
        return JOY_HOLD;
    } else if (!down && pressed) {
        pressed = false;
        if (!handled && t - press_ms >= DEBOUNCE_MS) return JOY_CLICK;
    }
    if (pressed) return JOY_NONE;       /* pressing often nudges the stick */

    int v[2];
    for (int a = 0; a < 2; a++) v[a] = axis_ok[a] ? read_axis(a) - centre[a] : 0;
    int x = joy_swap ? v[1] : v[0], y = joy_swap ? v[0] : v[1];
    if (joy_flip_x) x = -x;
    if (joy_flip_y) y = -y;
    int big = abs(x) > abs(y) ? abs(x) : abs(y);
    if (big < (dir ? RELEASED : PUSHED)) { dir = JOY_NONE; return JOY_NONE; }
    joy_event_t d = abs(x) > abs(y) ? (x < 0 ? JOY_LEFT : JOY_RIGHT) : (y < 0 ? JOY_UP : JOY_DOWN);
    if (d != dir) {
        dir = d; next_ms = t + REPEAT_1_MS;
        return d;
    }
    if (t < next_ms) return JOY_NONE;
    next_ms = t + REPEAT_MS;
    return d;
}
