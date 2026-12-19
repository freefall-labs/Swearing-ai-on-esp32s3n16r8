#pragma once
/* Included before llm/gbot.c on the ESP32-S3 (see CMakeLists.txt): fast memory and SIMD. */
#include <stdint.h>
#include "esp_heap_caps.h"

/* Small buffers go in the fast internal RAM, big ones (the KV cache) in PSRAM. */
static inline void *gb_port_malloc(size_t n)
{
    void *p = n <= 16384 ? heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : NULL;
    return p ? p : heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}
#define GB_MALLOC(n) gb_port_malloc(n)
#define GB_FREE(p) heap_caps_free(p)

/* int8 dot product, 16 at a time. Both pointers 16-byte aligned, n a multiple of 16. */
static inline int32_t gb_port_dot(const int8_t *a, const int8_t *b, int n)
{
    int32_t sum = 0, r;
    for (; n >= 32; n -= 32) {
        __asm__ volatile("ee.zero.accx\n"
                         "ee.vld.128.ip q0, %1, 16\n"
                         "ee.vld.128.ip q1, %2, 16\n"
                         "ee.vld.128.ip q2, %1, 16\n"
                         "ee.vld.128.ip q3, %2, 16\n"
                         "ee.vmulas.s8.accx q0, q1\n"
                         "ee.vmulas.s8.accx q2, q3\n"
                         "rur.accx_0 %0\n" : "=&r"(r), "+r"(a), "+r"(b) : : "memory");
        sum += r;
    }
    if (n) {
        __asm__ volatile("ee.zero.accx\n"
                         "ee.vld.128.ip q0, %1, 16\n"
                         "ee.vld.128.ip q1, %2, 16\n"
                         "ee.vmulas.s8.accx q0, q1\n"
                         "rur.accx_0 %0\n" : "=&r"(r), "+r"(a), "+r"(b) : : "memory");
        sum += r;
    }
    return sum;
}
#define GB_DOT(a, b, n) gb_port_dot(a, b, n)
