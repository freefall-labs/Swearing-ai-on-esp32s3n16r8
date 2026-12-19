/* gbot: see gbot.h. Mirrors GaaliBot in training/train.py. */
#include "gbot.h"

#include <math.h>
#include <string.h>

#ifndef GB_MALLOC
#include <stdlib.h>
#define GB_MALLOC(n) malloc(n)
#define GB_FREE(p) free(p)
#endif

#define GB_MAGIC 0x544F4247u   /* "GBOT" little-endian */
#define GB_VERSION 2        /* 1 is the same without padding */

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static float rdf(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

/* ---------------------------------------------------------------- loading */

int gb_load(GbModel *m, const void *data, size_t size)
{
    const uint8_t *b = (const uint8_t *)data;
    memset(m, 0, sizeof *m);
    if (((uintptr_t)b & 3) != 0) return GB_ERR_ALIGN;
    if (size < 64 || rd32(b) != GB_MAGIC || rd32(b + 4) < 1 || rd32(b + 4) > GB_VERSION) return GB_ERR_FORMAT;

    m->dim = (int)rd32(b + 8);
    m->hidden = (int)rd32(b + 12);
    m->n_layers = (int)rd32(b + 16);
    m->n_heads = (int)rd32(b + 20);
    m->vocab = (int)rd32(b + 24);
    m->ctx = (int)rd32(b + 28);
    m->group_size = (int)rd32(b + 32);
    int n_chars = (int)rd32(b + 36);
    m->norm_eps = rdf(b + 40);
    m->rope_theta = rdf(b + 44);
    uint32_t off = rd32(b + 48), file_size = rd32(b + 52);

    int gs = m->group_size;
    if (m->dim <= 0 || m->hidden <= 0 || m->n_layers <= 0 || m->n_heads <= 0 || m->ctx <= 0 ||
        m->vocab <= 0 || m->vocab > 256 || n_chars != m->vocab || gs < 4 || gs % 4 ||
        m->dim % m->n_heads || (m->dim / m->n_heads) % 2 || m->dim % gs || m->hidden % gs ||
        m->ctx < GB_MAX_INPUT + 2 || off % 4 || off < 64u + (uint32_t)n_chars)
        return GB_ERR_FORMAT;
    if (file_size > size) return GB_ERR_SIZE;
    m->head_dim = m->dim / m->n_heads;

    m->chars = (const char *)(b + 64);
    for (int i = 0; i < 256; i++) m->stoi[i] = -1;
    for (int i = 0; i < m->vocab; i++) m->stoi[(uint8_t)m->chars[i]] = (int16_t)i;

    size_t p = off, d = (size_t)m->dim, L = (size_t)m->n_layers, h = (size_t)m->hidden;
    m->rms_att = (const float *)(b + p);   p += L * d * 4;
    m->rms_ffn = (const float *)(b + p);   p += L * d * 4;
    m->rms_final = (const float *)(b + p); p += d * 4;

    size_t pad = rd32(b + 4) >= 2 ? 15 : 0;
#define TAKE(t, n) do { (t).q = (const int8_t *)(b + p); p += (n); \
                        (t).s = (const float *)(b + p); p += (n) / gs * 4; \
                        p = (p + pad) & ~pad; } while (0)
    TAKE(m->emb, (size_t)m->vocab * d);
    m->layers = (GbLayer *)GB_MALLOC(L * sizeof(GbLayer));
    if (!m->layers) return GB_ERR_NOMEM;
    for (size_t l = 0; l < L; l++) {
        GbLayer *ly = &m->layers[l];
        TAKE(ly->wq, d * d); TAKE(ly->wk, d * d); TAKE(ly->wv, d * d); TAKE(ly->wo, d * d);
        TAKE(ly->w1, h * d); TAKE(ly->w2, d * h); TAKE(ly->w3, h * d);
    }
#undef TAKE
    if (p != file_size) { gb_unload(m); return GB_ERR_SIZE; }
    return GB_OK;
}

void gb_unload(GbModel *m)
{
    if (m->layers) GB_FREE(m->layers);
    m->layers = NULL;
}

int gb_state_init(GbState *s, const GbModel *m)
{
    size_t d = (size_t)m->dim, h = (size_t)m->hidden, c = (size_t)m->ctx, half = (size_t)m->head_dim / 2;
    size_t big = h > d ? h : d;
    memset(s, 0, sizeof *s);
    s->x = GB_MALLOC(d * 4);   s->xb = GB_MALLOC(d * 4);  s->xb2 = GB_MALLOC(d * 4);
    s->hb = GB_MALLOC(h * 4);  s->hb2 = GB_MALLOC(h * 4); s->q = GB_MALLOC(d * 4);
    s->att = GB_MALLOC((size_t)m->n_heads * c * 4); s->logits = GB_MALLOC((size_t)m->vocab * 4);
    s->k = GB_MALLOC(d * 4);   s->v = GB_MALLOC(d * 4);
    size_t slots = (size_t)m->n_layers * c;
    s->key_cache = GB_MALLOC(slots * d * 2);
    s->value_cache = GB_MALLOC(slots * d * 2);
    s->key_scale = GB_MALLOC(slots * (size_t)m->n_heads * 4);
    s->value_scale = GB_MALLOC(slots * (size_t)m->n_heads * 4);
    s->rope_cos = GB_MALLOC(c * half * 4); s->rope_sin = GB_MALLOC(c * half * 4);
    s->aq = GB_MALLOC(big); s->as = GB_MALLOC(big / (size_t)m->group_size * 4);
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->att || !s->logits ||
        !s->k || !s->v || !s->key_cache || !s->value_cache || !s->key_scale || !s->value_scale || !s->rope_cos || !s->rope_sin || !s->aq || !s->as) {
        gb_state_free(s);
        return GB_ERR_NOMEM;
    }
    /* Same as train.py: angle = pos * theta^(-2j/head_dim), in float32 */
    for (size_t pos = 0; pos < c; pos++)
        for (size_t j = 0; j < half; j++) {
            float freq = powf(m->rope_theta, -(float)(2 * j) / (float)m->head_dim);
            float ang = (float)pos * freq;
            s->rope_cos[pos * half + j] = cosf(ang);
            s->rope_sin[pos * half + j] = sinf(ang);
        }
    return GB_OK;
}

void gb_state_free(GbState *s)
{
    void *all[] = {s->x, s->xb, s->xb2, s->hb, s->hb2, s->q, s->att, s->logits, s->key_cache,
                   s->value_cache, s->k, s->v, s->key_scale, s->value_scale, s->rope_cos, s->rope_sin, s->aq, s->as};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        if (all[i]) GB_FREE(all[i]);
    memset(s, 0, sizeof *s);
}

/* ---------------------------------------------------------------- math */

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
}

/* Quantize activations to int8, one scale per group (llama2.c runq style). */
static void quantize(int8_t *q, float *sc, const float *x, int n, int gs)
{
    for (int g = 0; g < n / gs; g++) {
        float mx = 0.0f;
        for (int i = 0; i < gs; i++) {
            float a = fabsf(x[g * gs + i]);
            if (a > mx) mx = a;
        }
        float s = mx / 127.0f;
        sc[g] = s;
        for (int i = 0; i < gs; i++)
            q[g * gs + i] = s > 0.0f ? (int8_t)roundf(x[g * gs + i] / s) : 0;
    }
}

#ifndef GB_DOT
static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int n)
{
    int32_t acc = 0;
    for (int k = 0; k < n; k++) acc += (int32_t)a[k] * (int32_t)b[k];
    return acc;
}
#define GB_DOT(a, b, n) dot_i8(a, b, n)
#endif

static void run(const GbState *s, void (*fn)(void *, int, int), void *arg, int n)
{
    if (s->parallel) s->parallel(fn, arg, n);
    else fn(arg, 0, n);
}

typedef struct { float *out; const int8_t *xq; const float *xs; GbQTensor w; int n_in, gs; } MatJob;

static void matmul_rows(void *arg, int from, int to)
{
    const MatJob *j = (const MatJob *)arg;
    int gs = j->gs, groups = j->n_in / gs;
    const float *xs = j->xs;
    for (int i = from; i < to; i++) {
        const int8_t *a = j->xq, *b = j->w.q + (size_t)i * j->n_in;
        const float *ws = j->w.s + (size_t)i * groups;
        float val = 0.0f;
        for (int g = 0; g < groups; g++, a += gs, b += gs)
            val += (float)GB_DOT(a, b, gs) * ws[g] * xs[g];
        j->out[i] = val;
    }
}

/* out[n_out] = W[n_out][n_in] @ activations, with int8 x int8 products summed in int32 per group. */
static void matmul(GbState *s, float *out, GbQTensor w, int n_in, int n_out, int gs)
{
    MatJob j = {out, s->aq, s->as, w, n_in, gs};
    run(s, matmul_rows, &j, n_out);
}

static void rope(float *v, int dim, int head_dim, const float *cs, const float *sn)
{
    for (int i = 0; i < dim; i += 2) {
        int j = (i % head_dim) / 2;
        float a = v[i], b = v[i + 1];
        v[i] = a * cs[j] - b * sn[j];
        v[i + 1] = a * sn[j] + b * cs[j];
    }
}

/* Store one position in the KV cache: 16-bit values, one scale per head. */
static void cache_store(int16_t *q, float *sc, const float *x, int heads, int hd)
{
    for (int h = 0; h < heads; h++, q += hd, x += hd) {
        float mx = 0.0f;
        for (int i = 0; i < hd; i++) {
            float a = fabsf(x[i]);
            if (a > mx) mx = a;
        }
        sc[h] = mx / 32767.0f;
        float inv = mx > 0.0f ? 32767.0f / mx : 0.0f;
        for (int i = 0; i < hd; i++) {
            float a = x[i] * inv;
            q[i] = (int16_t)(a + (a >= 0.0f ? 0.5f : -0.5f));
        }
    }
}

typedef struct {
    const GbModel *m; GbState *s;
    const int16_t *kc, *vc; const float *ks, *vs;
    int pos;
} AttJob;

static void attend_heads(void *arg, int from, int to)
{
    const AttJob *j = (const AttJob *)arg;
    int d = j->m->dim, hd = j->m->head_dim, nh = j->m->n_heads, pos = j->pos;
    float scale = 1.0f / sqrtf((float)hd);
    for (int hh = from; hh < to; hh++) {
        const float *qh = j->s->q + hh * hd;
        float *att = j->s->att + hh * j->m->ctx, mx = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            const int16_t *kt = j->kc + (size_t)t * d + hh * hd;
            float sc = 0.0f;
            for (int i = 0; i < hd; i++) sc += qh[i] * (float)kt[i];
            sc *= scale * j->ks[t * nh + hh];
            att[t] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
        float *o = j->s->xb + hh * hd;
        for (int i = 0; i < hd; i++) o[i] = 0.0f;
        for (int t = 0; t <= pos; t++) {
            const int16_t *vt = j->vc + (size_t)t * d + hh * hd;
            float a = att[t] / sum * j->vs[t * nh + hh];
            for (int i = 0; i < hd; i++) o[i] += a * (float)vt[i];
        }
    }
}

float *gb_forward(const GbModel *m, GbState *s, int token, int pos)
{
    int d = m->dim, h = m->hidden, hd = m->head_dim, gs = m->group_size, half = hd / 2;
    const float *cs = s->rope_cos + pos * half, *sn = s->rope_sin + pos * half;
    float *x = s->x;

    for (int i = 0; i < d; i++)    /* embedding row, dequantized */
        x[i] = (float)m->emb.q[(size_t)token * d + i] * m->emb.s[((size_t)token * d + i) / gs];

    for (int l = 0; l < m->n_layers; l++) {
        const GbLayer *ly = &m->layers[l];
        int nh = m->n_heads;
        int16_t *kc = s->key_cache + (size_t)l * m->ctx * d, *vc = s->value_cache + (size_t)l * m->ctx * d;
        float *ks = s->key_scale + (size_t)l * m->ctx * nh, *vs = s->value_scale + (size_t)l * m->ctx * nh;

        /* attention: look back */
        rmsnorm(s->xb, x, m->rms_att + l * d, d, m->norm_eps);
        quantize(s->aq, s->as, s->xb, d, gs);
        matmul(s, s->q, ly->wq, d, d, gs);
        matmul(s, s->k, ly->wk, d, d, gs);
        matmul(s, s->v, ly->wv, d, d, gs);
        rope(s->q, d, hd, cs, sn);
        rope(s->k, d, hd, cs, sn);
        cache_store(kc + (size_t)pos * d, ks + (size_t)pos * nh, s->k, nh, hd);
        cache_store(vc + (size_t)pos * d, vs + (size_t)pos * nh, s->v, nh, hd);

        AttJob j = {m, s, kc, vc, ks, vs, pos};
        run(s, attend_heads, &j, m->n_heads);
        quantize(s->aq, s->as, s->xb, d, gs);
        matmul(s, s->xb2, ly->wo, d, d, gs);
        for (int i = 0; i < d; i++) x[i] += s->xb2[i];

        /* feed-forward: w2(silu(w1 y) * w3 y) */
        rmsnorm(s->xb, x, m->rms_ffn + l * d, d, m->norm_eps);
        quantize(s->aq, s->as, s->xb, d, gs);
        matmul(s, s->hb, ly->w1, d, h, gs);
        matmul(s, s->hb2, ly->w3, d, h, gs);
        for (int i = 0; i < h; i++) {
            float a = s->hb[i];
            s->hb[i] = a / (1.0f + expf(-a)) * s->hb2[i];
        }
        quantize(s->aq, s->as, s->hb, h, gs);
        matmul(s, s->xb, ly->w2, h, d, gs);
        for (int i = 0; i < d; i++) x[i] += s->xb[i];
    }

    rmsnorm(s->xb, x, m->rms_final, d, m->norm_eps);
    quantize(s->aq, s->as, s->xb, d, gs);
    matmul(s, s->logits, m->emb, d, m->vocab, gs);
    return s->logits;
}

/* ---------------------------------------------------------------- sampling and chat */

static uint32_t rng_next(uint32_t *st)   /* xorshift32 */
{
    uint32_t x = *st ? *st : 0x9E3779B9u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *st = x;
}

int gb_sample(const GbModel *m, const float *logits, GbSampler *sp)
{
    int n = m->vocab, best = 0;
    for (int i = 1; i < n; i++)
        if (logits[i] > logits[best]) best = i;
    if (sp->temperature <= 0.0f) return best;

    /* Same as ask(): divide by temperature, keep the top_k, softmax, draw one. */
    int k = sp->top_k > 0 && sp->top_k < n ? sp->top_k : n;
    float kth = -INFINITY;            /* value of the k-th largest logit */
    {
        int taken[256] = {0};
        for (int r = 0; r < k; r++) {
            int bi = -1;
            for (int i = 0; i < n; i++)
                if (!taken[i] && (bi < 0 || logits[i] > logits[bi])) bi = i;
            taken[bi] = 1;
            kth = logits[bi];
        }
    }
    float mx = logits[best] / sp->temperature, sum = 0.0f, p[256];
    for (int i = 0; i < n; i++) {
        p[i] = logits[i] < kth ? 0.0f : expf(logits[i] / sp->temperature - mx);
        sum += p[i];
    }
    float r = (float)(rng_next(&sp->rng) >> 8) / 16777216.0f * sum, c = 0.0f;
    for (int i = 0; i < n; i++) {
        c += p[i];
        if (r < c) return i;
    }
    return best;
}

static int is_space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

int gb_encode_prompt(const GbModel *m, int mode, const char *text, int *ids)
{
    if (mode < 0 || mode > 9 || m->stoi['0' + mode] < 0) return -1;
    int n = 0;
    ids[n++] = m->stoi['0' + mode];
    const unsigned char *a = (const unsigned char *)text, *e = a + strlen(text);
    while (a < e && is_space(*a)) a++;          /* strip() */
    while (e > a && is_space(e[-1])) e--;
    for (; a < e && n < 1 + GB_MAX_INPUT; a++) {
        unsigned char c = *a;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');   /* lower() */
        if (m->stoi[c] >= 0) ids[n++] = m->stoi[c];                     /* unknown chars dropped */
    }
    ids[n++] = 0;                               /* '\n' ends the user's line */
    return n;
}

int gb_reply(const GbModel *m, GbState *s, GbSampler *sp, int mode, const char *text,
             char *out, int out_size, void (*on_char)(char c, void *user), void *user)
{
    int ids[GB_MAX_INPUT + 2];
    int n = gb_encode_prompt(m, mode, text, ids), len = 0;
    if (n < 0) return -1;
    float *logits = NULL;
    for (int i = 0; i < n; i++) logits = gb_forward(m, s, ids[i], i);
    while (n < m->ctx) {
        int t = gb_sample(m, logits, sp);
        if (t == 0) break;
        if (len < out_size - 1) out[len] = m->chars[t];
        len++;
        if (on_char) on_char(m->chars[t], user);
        n++;
        if (n >= m->ctx) break;
        logits = gb_forward(m, s, t, n - 1);
    }
    if (out_size > 0) out[len < out_size ? len : out_size - 1] = 0;
    return len;
}
