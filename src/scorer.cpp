#include "scorer.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace s1 {
bool Scorer::load(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    uint32_t hdr[3];
    float vals[4];
    if (!f.read(magic, 4) || std::memcmp(magic, "S1SC", 4) != 0) return false;
    if (!f.read((char *)hdr, sizeof hdr) || hdr[0] < 1 || hdr[0] > 3) return false;
    uint32_t sp = 0;
    if (hdr[0] >= 2 && (!f.read((char *)&sp, sizeof sp) || (hdr[0] == 2 && sp == 0))) return false;
    split = (int)sp;
    if (!f.read((char *)vals, sizeof vals)) return false;
    yes_shift = 0;
    if (hdr[0] == 3 && !f.read((char *)&yes_shift, sizeof yes_shift)) return false;
    hidden = (int)hdr[1];
    inner = (int)hdr[2];
    eps = vals[0];
    T[0] = vals[1], T[1] = vals[2], T[2] = vals[3];
    norm_w.resize(hidden), w1.resize((size_t)inner * hidden), b1.resize(inner), w2.resize(inner);
    auto rd = [&](std::vector<float> &v) { return (bool)f.read((char *)v.data(), v.size() * sizeof(float)); };
    if (!rd(norm_w) || !rd(w1) || !rd(b1) || !rd(w2) || !f.read((char *)&b2, sizeof b2)) return false;
    f.peek();
    return f.eof();  // no trailing bytes
}

bool Heads::load(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    uint32_t h[4];  // version, hidden, n_out, marker bytes
    if (!f || !f.read(magic, 4) || std::memcmp(magic, "S1HD", 4) != 0) return false;
    if (!f.read((char *)h, sizeof h) || h[0] != 1 || !h[1] || h[1] > 65536 || !h[2] || h[2] > 1024 || !h[3] || h[3] > 256) return false;
    hidden = (int)h[1], n_out = (int)h[2];
    marker.resize(h[3]);
    norm_w.resize(hidden), w.resize((size_t)n_out * hidden), b.resize(n_out);
    if (!f.read((char *)&eps, 4) || !f.read(&marker[0], h[3])) return false;
    for (auto *v : {&norm_w, &w, &b})
        if (!f.read((char *)v->data(), (std::streamsize)(v->size() * 4))) return false;
    f.peek();
    return f.eof();
}

void Heads::apply(const float *h, float *out) const {
    double ss = 0;
    for (int i = 0; i < hidden; ++i) ss += (double)h[i] * h[i];
    const float r = 1.0f / std::sqrt((float)(ss / hidden) + eps);
    for (int o = 0; o < n_out; ++o) {
        const float *row = &w[(size_t)o * hidden];
        out[o] = b[o];
        for (int i = 0; i < hidden; ++i) out[o] += row[i] * h[i] * r * norm_w[i];
    }
}

int yes_option(const char *const *options, int n) {
    if (n != 2) return -1;
    auto word = [](const char *s) {
        std::string w;
        for (; *s; ++s)
            if (!std::isspace((unsigned char)*s)) w += (char)std::tolower((unsigned char)*s);
        return w;
    };
    const std::string a = word(options[0]), b = word(options[1]);
    return a == "yes" && b == "no" ? 0 : a == "no" && b == "yes" ? 1 : -1;
}

float Scorer::score(const float *h) const {
    double ss = 0;
    for (int i = 0; i < hidden; ++i) ss += (double)h[i] * h[i];
    const float r = 1.0f / std::sqrt((float)(ss / hidden) + eps);
    std::vector<float> x(hidden);
    for (int i = 0; i < hidden; ++i) x[i] = h[i] * r * norm_w[i];
    float out = b2;
    for (int o = 0; o < inner; ++o) {
        const float *row = &w1[(size_t)o * hidden];
        float a = b1[o];
        for (int i = 0; i < hidden; ++i) a += row[i] * x[i];
        a = a / (1.0f + std::exp(-a));  // SiLU
        out += w2[o] * a;
    }
    return out;
}
}  // namespace s1
