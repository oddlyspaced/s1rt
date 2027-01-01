// Built with +i8mm. Call only when best_isa() == Isa::I8MM.
#include <arm_neon.h>

#include "kernels.h"

namespace s1rt {
// vmmlaq_s32(acc, X, W) with X = tokens (t, t+1) x 8 inputs and W = rows (r, r+1) x 8 inputs adds
// [t.r, t.(r+1), (t+1).r, (t+1).(r+1)]. P = token pairs.
template <int P>
static void i8mm_kernel(const uint8_t *d, int blocks, const int8_t *const *x, const float *const *xs, float (*y)[NR]) {
    float32x4_t f[P][4];
    for (int p = 0; p < P; ++p)
        for (int r = 0; r < 4; ++r) f[p][r] = vdupq_n_f32(0);
    for (int b = 0; b < blocks; ++b, d += PANEL_BLOCK) {
        const float *s = (const float *)d;
        const int8_t *w = (const int8_t *)d + NR * sizeof(float);
        int32x4_t a[P][4];
        for (int p = 0; p < P; ++p)
            for (int r = 0; r < 4; ++r) a[p][r] = vdupq_n_s32(0);
        for (int i = 0; i < BLK; i += 8, w += 64) {
            const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16), w2 = vld1q_s8(w + 32), w3 = vld1q_s8(w + 48);
            for (int p = 0; p < P; ++p) {
                const int8x16_t v = vcombine_s8(vld1_s8(x[2 * p] + b * BLK + i), vld1_s8(x[2 * p + 1] + b * BLK + i));
                a[p][0] = vmmlaq_s32(a[p][0], v, w0);
                a[p][1] = vmmlaq_s32(a[p][1], v, w1);
                a[p][2] = vmmlaq_s32(a[p][2], v, w2);
                a[p][3] = vmmlaq_s32(a[p][3], v, w3);
            }
        }
        for (int p = 0; p < P; ++p) {
            const float32x4_t xv = vcombine_f32(vdup_n_f32(xs[2 * p][b]), vdup_n_f32(xs[2 * p + 1][b]));
            for (int r = 0; r < 4; ++r) {
                const float32x2_t sr = vld1_f32(s + 2 * r);
                f[p][r] = vfmaq_f32(f[p][r], vcvtq_f32_s32(a[p][r]), vmulq_f32(vcombine_f32(sr, sr), xv));
            }
        }
    }
    for (int p = 0; p < P; ++p)
        for (int r = 0; r < 4; ++r) {
            vst1_f32(y[2 * p] + 2 * r, vget_low_f32(f[p][r]));
            vst1_f32(y[2 * p + 1] + 2 * r, vget_high_f32(f[p][r]));
        }
}

void panel_i8mm(const uint8_t *panel, int blocks, const int8_t *const *x, const float *const *xs, int mr, float (*y)[NR]) {
    if (mr == 4) return i8mm_kernel<2>(panel, blocks, x, xs, y);
    if (mr == 2) return i8mm_kernel<1>(panel, blocks, x, xs, y);
    // Odd count: repeat the last token, drop its copy.
    const int8_t *x2[4] = {x[0], x[mr > 1 ? 1 : 0], x[mr - 1], x[mr - 1]};
    const float *s2[4] = {xs[0], xs[mr > 1 ? 1 : 0], xs[mr - 1], xs[mr - 1]};
    float tmp[4][NR];
    if (mr == 3) i8mm_kernel<2>(panel, blocks, x2, s2, tmp);
    else i8mm_kernel<1>(panel, blocks, x2, s2, tmp);
    for (int t = 0; t < mr; ++t)
        for (int r = 0; r < NR; ++r) y[t][r] = tmp[t][r];
}
}  // namespace s1rt
