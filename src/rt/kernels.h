// 8-bit matrix kernels and small vector math for ARM CPUs.
//
// Weights and activations are signed 8-bit with one float scale per 32 values, the same math as
// GGUF Q8_0. Weights are packed in panels of 8 output rows. Two kernels exist: dot-product
// (ARMv8.2) and i8mm (ARMv8.6). The CPU picks one at load time.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

namespace s1rt {
constexpr int BLK = 32;  // values per scale
constexpr int NR = 8;    // output rows per panel
constexpr int MR = 4;    // tokens per kernel call

enum class Isa { DOTPROD, I8MM };
Isa best_isa();

struct Free { void operator()(void *p) const { std::free(p); } };
template <class T> using Aligned = std::unique_ptr<T[], Free>;
template <class T> Aligned<T> alloc(size_t n) {
    size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
    return Aligned<T>(static_cast<T *>(std::aligned_alloc(64, bytes ? bytes : 64)));
}

// One panel: per block of 32 inputs, 8 row scales, then 8 x 32 weights in the order the kernel reads.
constexpr size_t PANEL_BLOCK = NR * sizeof(float) + NR * BLK;

struct PackedMat {
    int out = 0, in = 0;
    Isa isa = Isa::DOTPROD;
    Aligned<uint8_t> data;
    int panels() const { return (out + NR - 1) / NR; }
    size_t panel_bytes() const { return (size_t)(in / BLK) * PANEL_BLOCK; }
    const uint8_t *panel(int p) const { return data.get() + (size_t)p * panel_bytes(); }
};

// scales [out][in/32], w [out][in]; in must be a multiple of 32.
PackedMat pack(const float *scales, const int8_t *w, int out, int in, Isa isa);

// x [n] -> int8 q [n] and one scale per 32 values.
void quantize_row(const float *x, int n, int8_t *q, float *scales);

// y[t][0..7] = panel * x[t], for mr tokens (1..MR). x and xs are the quantized rows and their scales.
void panel_dotprod(const uint8_t *panel, int blocks, const int8_t *const *x, const float *const *xs, int mr, float (*y)[NR]);
void panel_i8mm(const uint8_t *panel, int blocks, const int8_t *const *x, const float *const *xs, int mr, float (*y)[NR]);

float dot(const float *a, const float *b, int n);
void axpy(float a, const float *x, float *y, int n);              // y += a * x
void rms_norm(const float *x, const float *w, int n, float eps, float *y);
void softmax(float *x, int n);
void silu_mul(const float *gate, const float *up, int n, float *y);  // y = silu(gate) * up
}  // namespace s1rt
