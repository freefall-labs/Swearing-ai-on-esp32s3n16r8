/* gbot: tiny character-level transformer (llama2.c style), int8 weights.
 *
 * Portable C99: uses only <stdint.h>, <string.h>, <math.h> and GB_MALLOC/GB_FREE
 * (default malloc/free; define them before compiling gbot.c to use e.g. PSRAM on ESP32).
 * GB_DOT(a, b, n) can also be defined to replace the int8 dot product with a faster one; its
 * inputs are 16-byte aligned if the .bin (version 2) and GB_MALLOC are, and n is the group size.
 * No file or console I/O: the caller loads the .bin (made by training/export.py) into
 * memory, or memory-maps it, and passes a pointer. The buffer must stay valid and be
 * 4-byte aligned.
 */
#ifndef GBOT_H
#define GBOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GB_MAX_INPUT 60   /* user characters kept, same as train.py ask() */

typedef struct { const int8_t *q; const float *s; } GbQTensor;   /* int8 values + one scale per group */

typedef struct { GbQTensor wq, wk, wv, wo, w1, w2, w3; } GbLayer;

typedef struct {
    int dim, hidden, n_layers, n_heads, head_dim, vocab, ctx, group_size;
    float norm_eps, rope_theta;
    const char *chars;          /* token i is chars[i]; token 0 is '\n' */
    int16_t stoi[256];          /* byte -> token, -1 if not in the vocabulary */
    const float *rms_att, *rms_ffn, *rms_final;
    GbQTensor emb;              /* [vocab][dim], also the output layer */
    GbLayer *layers;
} GbModel;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    /* KV cache in 16 bits, half the size of float: [n_layers][ctx][dim], plus one scale
     * per head: [n_layers][ctx][n_heads] */
    int16_t *key_cache, *value_cache;
    float *key_scale, *value_scale;
    float *rope_cos, *rope_sin;         /* [ctx][head_dim/2] */
    int8_t *aq; float *as;              /* activations quantized for int8 matmuls */
    /* Optional, set after gb_state_init: run fn over 0..n split across CPU cores, and
     * return when all of it is done. NULL = one core. */
    void (*parallel)(void (*fn)(void *arg, int from, int to), void *arg, int n);
} GbState;

typedef struct {
    float temperature;   /* <= 0: always pick the most likely character (no randomness) */
    int top_k;           /* only sample among this many most likely characters */
    uint32_t rng;        /* random state, any nonzero seed */
} GbSampler;

enum { GB_OK = 0, GB_ERR_FORMAT = -1, GB_ERR_SIZE = -2, GB_ERR_ALIGN = -3, GB_ERR_NOMEM = -4 };

int  gb_load(GbModel *m, const void *data, size_t size);
void gb_unload(GbModel *m);
int  gb_state_init(GbState *s, const GbModel *m);
void gb_state_free(GbState *s);

/* Run one token at position pos (0..ctx-1); returns logits[vocab]. Fills the KV cache. */
float *gb_forward(const GbModel *m, GbState *s, int token, int pos);
int    gb_sample(const GbModel *m, const float *logits, GbSampler *sp);

/* Build the prompt exactly like train.py: mode digit + lower(strip(text)) known chars, max 60, + '\n'.
 * ids must hold GB_MAX_INPUT + 2 entries. Returns the count, or -1 for a bad mode. */
int gb_encode_prompt(const GbModel *m, int mode, const char *text, int *ids);

/* Generate a reply until '\n' or ctx is full. Writes a 0-terminated string to out
 * (truncated to out_size-1) and calls on_char for each character if given.
 * Returns the reply length, or -1 for a bad mode. */
int gb_reply(const GbModel *m, GbState *s, GbSampler *sp, int mode, const char *text,
             char *out, int out_size, void (*on_char)(char c, void *user), void *user);

#ifdef __cplusplus
}
#endif
#endif
