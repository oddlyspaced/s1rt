#include "kernels.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace s1rt {
Isa best_isa() {
#if defined(__linux__)
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) ? Isa::I8MM : Isa::DOTPROD;
#elif defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &n, nullptr, 0) == 0 && v ? Isa::I8MM : Isa::DOTPROD;
#else
    return Isa::DOTPROD;
#endif
}

PackedMat pack(const float *scales, const int8_t *w, int out, int in, Isa isa) {
    PackedMat m;
    m.out = out, m.in = in, m.isa = isa;
    const int blocks = in / BLK, g = isa == Isa::I8MM ? 8 : 4;  // inputs that go together
    m.data = alloc<uint8_t>((size_t)m.panels() * m.panel_bytes());
    for (int p = 0; p < m.panels(); ++p) {
        uint8_t *d = m.data.get() + (size_t)p * m.panel_bytes();
        for (int b = 0; b < blocks; ++b, d += PANEL_BLOCK) {
            float s[NR];
            for (int r = 0; r < NR; ++r) s[r] = p * NR + r < out ? scales[(size_t)(p * NR + r) * blocks + b] : 0.0f;
            std::memcpy(d, s, sizeof s);
            uint8_t *q = d + sizeof s;
            for (int i = 0; i < BLK; i += g)
                for (int r = 0; r < NR; ++r, q += g) {
                    if (p * NR + r < out) std::memcpy(q, w + (size_t)(p * NR + r) * in + b * BLK + i, g);
                    else std::memset(q, 0, g);
                }
        }
    }
    return m;
}

void quantize_row(const float *x, int n, int8_t *q, float *scales) {
    for (int b = 0; b < n / BLK; ++b, x += BLK, q += BLK) {
        float32x4_t v[8], m = vdupq_n_f32(0);
        for (int i = 0; i < 8; ++i) m = vmaxq_f32(m, vabsq_f32(v[i] = vld1q_f32(x + 4 * i)));
        const float s = vmaxvq_f32(m) / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
        scales[b] = s;
        int16x8_t h[4];
        for (int i = 0; i < 4; ++i)
            h[i] = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2 * i], inv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2 * i + 1], inv))));
        vst1q_s8(q, vcombine_s8(vqmovn_s16(h[0]), vqmovn_s16(h[1])));
        vst1q_s8(q + 16, vcombine_s8(vqmovn_s16(h[2]), vqmovn_s16(h[3])));
    }
}

template <int M>
static void dotprod_kernel(const uint8_t *d, int blocks, const int8_t *const *x, const float *const *xs, float (*y)[NR]) {
    float32x4_t f[M][2];
    for (int t = 0; t < M; ++t) f[t][0] = f[t][1] = vdupq_n_f32(0);
    for (int b = 0; b < blocks; ++b, d += PANEL_BLOCK) {
        const float32x4_t s0 = vld1q_f32((const float *)d), s1 = vld1q_f32((const float *)d + 4);
        const int8_t *w = (const int8_t *)d + NR * sizeof(float);
        int32x4_t a[M][2];
        for (int t = 0; t < M; ++t) a[t][0] = a[t][1] = vdupq_n_s32(0);
        for (int h = 0; h < 2; ++h) {  // 16 inputs each
            int8x16_t xv[M];
            for (int t = 0; t < M; ++t) xv[t] = vld1q_s8(x[t] + b * BLK + 16 * h);
#define S1_STEP(L)                                                 \
    {                                                              \
        const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16);   \
        w += 32;                                                   \
        for (int t = 0; t < M; ++t) {                              \
            a[t][0] = vdotq_laneq_s32(a[t][0], w0, xv[t], L);      \
            a[t][1] = vdotq_laneq_s32(a[t][1], w1, xv[t], L);      \
        }                                                          \
    }
            S1_STEP(0) S1_STEP(1) S1_STEP(2) S1_STEP(3)
#undef S1_STEP
        }
        for (int t = 0; t < M; ++t) {
            f[t][0] = vfmaq_f32(f[t][0], vcvtq_f32_s32(a[t][0]), vmulq_n_f32(s0, xs[t][b]));
            f[t][1] = vfmaq_f32(f[t][1], vcvtq_f32_s32(a[t][1]), vmulq_n_f32(s1, xs[t][b]));
        }
    }
    for (int t = 0; t < M; ++t) vst1q_f32(y[t], f[t][0]), vst1q_f32(y[t] + 4, f[t][1]);
}

void panel_dotprod(const uint8_t *p, int blocks, const int8_t *const *x, const float *const *xs, int mr, float (*y)[NR]) {
    switch (mr) {
        case 4: return dotprod_kernel<4>(p, blocks, x, xs, y);
        case 3: return dotprod_kernel<3>(p, blocks, x, xs, y);
        case 2: return dotprod_kernel<2>(p, blocks, x, xs, y);
        default: return dotprod_kernel<1>(p, blocks, x, xs, y);
    }
}

float dot(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

void axpy(float a, const float *x, float *y, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
}

void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    const float r = 1.0f / std::sqrt(dot(x, x, n) / (float)n + eps);
    for (int i = 0; i < n; i += 4) vst1q_f32(y + i, vmulq_n_f32(vmulq_f32(vld1q_f32(x + i), vld1q_f32(w + i)), r));
}

// e^x: split into 2^n * e^r with |r| <= ln2/2, then a degree-6 Taylor polynomial. Relative error < 2e-7.
static inline float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
    const int32x4_t n = vcvtnq_s32_f32(vmulq_n_f32(x, 1.44269504088896341f));
    const float32x4_t nf = vcvtq_f32_s32(n);
    float32x4_t r = vfmsq_n_f32(x, nf, 0.693145751953125f);
    r = vfmsq_n_f32(r, nf, 1.42860682030941723e-6f);
    float32x4_t p = vdupq_n_f32(1.0f / 720);
    for (float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(n, 23)));
}

void softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    float sum = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t e = exp4(vsubq_f32(vld1q_f32(x + i), vdupq_n_f32(m)));
        vst1q_f32(x + i, e);
        sum += vaddvq_f32(e);
    }
    for (; i < n; ++i) sum += x[i] = std::exp(x[i] - m);
    const float r = 1.0f / sum;
    for (i = 0; i < n; ++i) x[i] *= r;
}

void silu_mul(const float *g, const float *u, int n, float *y) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int i = 0; i < n; i += 4) {
        const float32x4_t v = vld1q_f32(g + i);
        vst1q_f32(y + i, vmulq_f32(vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v)))), vld1q_f32(u + i)));
    }
}
}  // namespace s1rt
