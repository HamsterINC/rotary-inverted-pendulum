/* policy_core.c - see policy_core.h. Pure C99 + libm: float32, plus the PL's
 * int16 fixed point for C_FIXED_FRAC. */
#include "policy_core.h"
#include "rpu_shared.h"
#include "pl_luts.h"

#include <math.h>

#define PI_F      3.14159265358979323846f
#define TWO_PI_F  6.28318530717958647692f

uint32_t net_words(const net_dims_t *d)
{
    return (uint32_t)(d->h1 * d->n_in + d->h1
                      + d->h2 * d->h1 + d->h2
                      + d->n_out * d->h2 + d->n_out);
}

/* y[r] = act(b[r] + W[r][:] . x), rows of W contiguous (torch layout). */
static void dense(const float *W, const float *b, const float *x, float *y,
                  int n_out, int n_in, int relu)
{
    for (int r = 0; r < n_out; ++r) {
        const float *wr = W + (uint32_t)r * (uint32_t)n_in;
        /* 4 partial sums: keeps the FPU pipeline busy (no fused dependency chain) */
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int c = 0;
        for (; c + 3 < n_in; c += 4) {
            a0 += wr[c]     * x[c];
            a1 += wr[c + 1] * x[c + 1];
            a2 += wr[c + 2] * x[c + 2];
            a3 += wr[c + 3] * x[c + 3];
        }
        for (; c < n_in; ++c)
            a0 += wr[c] * x[c];
        float acc = b[r] + ((a0 + a1) + (a2 + a3));
        y[r] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

void mlp_forward(const float *w, const net_dims_t *d, const float *x,
                 float *h1buf, float *h2buf, float *out)
{
    const float *W1 = w;
    const float *b1 = W1 + d->h1 * d->n_in;
    const float *W2 = b1 + d->h1;
    const float *b2 = W2 + d->h2 * d->h1;
    const float *W3 = b2 + d->h2;
    const float *b3 = W3 + d->n_out * d->h2;
    dense(W1, b1, x, h1buf, d->h1, d->n_in, 1);
    dense(W2, b2, h1buf, h2buf, d->h2, d->h1, 1);
    dense(W3, b3, h2buf, out, d->n_out, d->h2, 0);
}

float wrap_pi(float x)
{
    float t = fmodf(x + PI_F, TWO_PI_F);   /* C fmod keeps the sign of x */
    if (t < 0.0f)
        t += TWO_PI_F;                     /* -> Python's floored modulo */
    return t - PI_F;
}

static float clip1(float x)
{
    return x > 1.0f ? 1.0f : (x < -1.0f ? -1.0f : x);
}

float apply_norm(int kind, float p1, float p2, float x)
{
    switch (kind) {
    case NORM_DIV:     return x / p1;
    case NORM_CLIPDIV: return clip1(x / p1);
    case NORM_GAIN:    return x * p1;
    case NORM_ASINH:   return clip1(asinhf(x / p1) / p2);
    default:           return x;
    }
}

static uint32_t splitmix32(uint32_t *z)
{
    uint32_t v = (*z += 0x9E3779B9u);
    v = (v ^ (v >> 16)) * 0x85EBCA6Bu;
    v = (v ^ (v >> 13)) * 0xC2B2AE35u;
    return v ^ (v >> 16);
}

void rng_seed(rng_t *r, uint32_t seed)
{
    uint32_t z = seed ? seed : 1u;
    for (int i = 0; i < 4; ++i)
        r->s[i] = splitmix32(&z);
    if (!(r->s[0] | r->s[1] | r->s[2] | r->s[3]))
        r->s[0] = 1u;
    r->has_spare = 0;
    r->spare = 0.0f;
}

/* xoshiro128+ */
uint32_t rng_u32(rng_t *r)
{
    uint32_t *s = r->s;
    uint32_t result = s[0] + s[3];
    uint32_t t = s[1] << 9;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 11) | (s[3] >> 21);
    return result;
}

float rng_uniform(rng_t *r)
{
    /* 24 random bits, offset by half an LSB: strictly inside (0, 1) */
    return ((float)(rng_u32(r) >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

float rng_normal(rng_t *r)
{
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    float u1 = rng_uniform(r), u2 = rng_uniform(r);
    float rad = sqrtf(-2.0f * logf(u1));
    float ang = TWO_PI_F * u2;
    r->spare = rad * sinf(ang);
    r->has_spare = 1;
    return rad * cosf(ang);
}

float sac_action(float mu, float log_std, float ls_min, float ls_max, int explore,
                 rng_t *r, float *eps_out, float *ls_out)
{
    float ls = log_std < ls_min ? ls_min : (log_std > ls_max ? ls_max : log_std);
    float eps = explore ? rng_normal(r) : 0.0f;
    *ls_out = ls;
    *eps_out = eps;
    return tanhf(mu + expf(ls) * eps);
}

/* ---- PL fixed point ------------------------------------------------------ */

static inline int32_t sat16(int32_t x)
{
    return x > 32767 ? 32767 : (x < -32768 ? -32768 : x);
}

/* Arithmetic right shift (floor), written out so it does not rely on how the
 * compiler shifts negative numbers (numpy's >> floors). */
static inline int32_t asr(int32_t x, int n)
{
    return x >= 0 ? (x >> n) : -(int32_t)((((uint32_t)-(int64_t)x) + ((1u << n) - 1u)) >> n);
}

int32_t q_from_float(float x, int frac)
{
    float v = rintf(ldexpf(x, frac));      /* default rounding mode: half to even */
    if (v > 32767.0f)
        return 32767;
    if (v < -32768.0f)
        return -32768;
    return (int32_t)v;
}

static void dense_q(const int32_t *W, const int32_t *b, const int32_t *x, int32_t *y,
                    int n_out, int n_in, int frac, int relu)
{
    for (int r = 0; r < n_out; ++r) {
        const int32_t *wr = W + (uint32_t)r * (uint32_t)n_in;
        uint32_t acc = (uint32_t)b[r] << frac;            /* wraps like the PL's 32-bit adder */
        for (int c = 0; c < n_in; ++c)
            acc += (uint32_t)(wr[c] * x[c]);              /* |int16 * int16| < 2^31 */
        int32_t a = (int32_t)acc;
        y[r] = (relu && a < 0) ? 0 : sat16(asr(a, frac));
    }
}

void mlp_forward_q(const int32_t *w, const net_dims_t *d, const int32_t *x, int frac,
                   int32_t *h1buf, int32_t *h2buf, int32_t *out)
{
    const int32_t *W1 = w;
    const int32_t *b1 = W1 + d->h1 * d->n_in;
    const int32_t *W2 = b1 + d->h1;
    const int32_t *b2 = W2 + d->h2 * d->h1;
    const int32_t *W3 = b2 + d->h2;
    const int32_t *b3 = W3 + d->n_out * d->h2;
    dense_q(W1, b1, x, h1buf, d->h1, d->n_in, frac, 1);
    dense_q(W2, b2, h1buf, h2buf, d->h2, d->h1, frac, 1);
    dense_q(W3, b3, h2buf, out, d->n_out, d->h2, frac, 0);
}

int32_t sac_action_q(int32_t mean, int32_t log_std, int frac, int explore, rng_t *r,
                     int32_t *eps_out, int32_t *ls_out)
{
    int32_t lo = PL_LOG_STD_MIN * (1 << frac), hi = PL_LOG_STD_MAX * (1 << frac);
    int32_t ls = log_std < lo ? lo : (log_std > hi ? hi : log_std);
    int32_t eps = 0;
    if (explore) {
        float e = rintf(rng_normal(r) * (float)(1 << PL_EPS_FRAC));
        eps = e > 32767.0f ? 32767 : (e < -32768.0f ? -32768 : (int32_t)e);
    }
    int32_t std = PL_EXP_LUT[(ls + (8 << frac)) >> (frac - 5)];   /* Q4.12, index >= 0 */
    int psh = 24 - frac;
    int32_t u = asr(std * eps + (1 << (psh - 1)), psh) + mean;   /* std < 2^15: no overflow */
    int32_t mag_u = u < 0 ? -u : u;
    int32_t idx = mag_u >> (frac - 7);
    if (idx > 511)
        idx = 511;
    int tsh = 15 - frac;
    int32_t mag = tsh ? (PL_TANH_LUT[idx] + (1 << (tsh - 1))) >> tsh : PL_TANH_LUT[idx];
    *eps_out = eps;
    *ls_out = ls;
    return u < 0 ? -mag : mag;
}
