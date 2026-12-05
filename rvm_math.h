#ifndef RVM_MATH_H
#define RVM_MATH_H
/* Freestanding fp32 math for the generated code (the bare-metal link has no libm).
 * Accuracy: exp/log/sin/cos/tanh ~1-3 ulp, erf 1.5e-7 abs.  Same code on host and target. */
#include <stdint.h>

static inline float rvm_expf(float x) {
    if (x > 88.0f) x = 88.0f;
    if (x < -87.0f) return 0.0f;
    float t = x * 1.44269504089f;
    float n = (float)(int)(t + (t >= 0.0f ? 0.5f : -0.5f));
    float r = x - n * 0.693145751953125f - n * 1.428606765330187e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6 + r * (1.0f / 24 + r * (1.0f / 120 +
              r * (1.0f / 720 + r * (1.0f / 5040)))))));
    union { float f; uint32_t u; } s;
    s.u = (uint32_t)((int)n + 127) << 23;
    return p * s.f;
}

static inline float rvm_logf(float x) {
    if (!(x > 0.0f)) return x == 0.0f ? -__builtin_inff() : __builtin_nanf("");
    union { float f; uint32_t u; } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 255) - 127;
    v.u = (v.u & 0x7FFFFFu) | 0x3F800000u;
    float m = v.f;
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float f = m - 1.0f, s = f / (2.0f + f), z = s * s;
    float l = 2.0f * s * (1.0f + z * (1.0f / 3 + z * (1.0f / 5 + z * (1.0f / 7 + z * (1.0f / 9 + z * (1.0f / 11))))));
    return (float)e * 0.693147180559945f + l;
}

static inline float rvm_erff(float x) {
    float a = x < 0 ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) *
                         t * rvm_expf(-a * a);
    return x < 0 ? -y : y;
}

static inline float rvm_tanhf(float x) {
    float a = x < 0 ? -x : x;
    if (a < 1e-4f) return x;
    if (a > 9.0f) return x < 0 ? -1.0f : 1.0f;
    float e = rvm_expf(2.0f * a);
    float y = (e - 1.0f) / (e + 1.0f);
    return x < 0 ? -y : y;
}

/* sin/cos: Cody-Waite reduction by pi/2 (good for |x| < ~1e4), then minimax-free Taylor on [-pi/4, pi/4] */
static inline float rvm_sincos_(float x, int want_cos) {
    float k = (float)(int)(x * 0.63661977236758f + (x >= 0.0f ? 0.5f : -0.5f));
    float r = x - k * 1.5703125f - k * 0.0004837512969970703f - k * 7.549789954891882e-08f;
    int q = ((int)k + (want_cos ? 1 : 0)) & 3;      /* cos(x) = sin(x + pi/2) */
    float r2 = r * r, y;
    if (q & 1)  /* cos branch */
        y = 1.0f + r2 * (-0.5f + r2 * (1.0f / 24 + r2 * (-1.0f / 720 + r2 * (1.0f / 40320 + r2 * (-1.0f / 3628800 + r2 * (1.0f / 479001600))))));
    else
        y = r * (1.0f + r2 * (-1.0f / 6 + r2 * (1.0f / 120 + r2 * (-1.0f / 5040 + r2 * (1.0f / 362880 + r2 * (-1.0f / 39916800))))));
    return (q & 2) ? -y : y;
}
static inline float rvm_sinf(float x) { return rvm_sincos_(x, 0); }
static inline float rvm_cosf(float x) { return rvm_sincos_(x, 1); }
#endif
