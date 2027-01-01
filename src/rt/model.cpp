#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace s1rt {
// Quantized activations of the tokens of one pass.
struct Model::Rows {
    int in = 0;
    std::vector<int8_t> q;
    std::vector<float> s;
    void resize(int n, int width) { in = width, q.resize((size_t)n * width), s.resize((size_t)n * (width / BLK)); }
    void set(int t, const float *x) { quantize_row(x, in, &q[(size_t)t * in], &s[(size_t)t * (in / BLK)]); }
};

namespace {
class Reader {
public:
    explicit Reader(const std::string &path) : f_(path, std::ios::binary) {}
    bool ok() const { return (bool)f_; }
    template <class T> void read(T *p, size_t n) {
        const size_t at = (size_t)f_.tellg(), pad = (64 - at % 64) % 64;
        if (pad) f_.seekg((std::streamoff)pad, std::ios::cur);
        f_.read(reinterpret_cast<char *>(p), (std::streamsize)(n * sizeof(T)));
    }
    std::vector<float> floats(size_t n) { std::vector<float> v(n); read(v.data(), n); return v; }
    PackedMat mat(int out, int in, Isa isa) {
        auto s = floats((size_t)out * (in / BLK));
        std::vector<int8_t> w((size_t)out * in);
        read(w.data(), w.size());
        return pack(s.data(), w.data(), out, in, isa);
    }
    bool at_end() { return f_ && f_.peek() == EOF; }

private:
    std::ifstream f_;
};
}  // namespace

std::unique_ptr<Model> Model::load(const std::string &path, int n_threads) {
    Reader r(path);
    char magic[4] = {};
    uint32_t h[11] = {};
    float fl[2] = {};
    struct { char magic[4]; uint32_t h[11]; float f[2]; } head{};
    if (!r.ok()) return nullptr;
    r.read(&head, 1);
    std::memcpy(magic, head.magic, 4), std::memcpy(h, head.h, sizeof h), std::memcpy(fl, head.f, sizeof fl);
    if (!r.ok() || std::memcmp(magic, "S1RT", 4) != 0 || h[0] != 1) return nullptr;
    auto m = std::make_unique<Model>();
    Config &c = m->cfg_;
    int *dst[] = {&c.arch, &c.n_layer, &c.hidden, &c.ffn, &c.n_head, &c.n_kv, &c.head_dim, &c.vocab, &c.qk_norm, &c.question_pos};
    for (int i = 0; i < 10; ++i) {
        if (h[i + 1] > 1u << 24) return nullptr;
        *dst[i] = (int)h[i + 1];
    }
    c.eps = fl[0], c.rope_theta = fl[1];
    if (c.arch > 2 || !c.n_layer || !c.hidden || !c.ffn || !c.n_head || !c.n_kv || !c.head_dim || !c.vocab || c.n_head % c.n_kv ||
        c.hidden % BLK || c.ffn % BLK || c.head_dim % 16 || c.n_head * c.head_dim % BLK)
        return nullptr;
    m->isa_ = best_isa();
    const int qd = c.n_head * c.head_dim, kd = c.n_kv * c.head_dim;
    m->embed_scale_ = r.floats((size_t)c.vocab * (c.hidden / BLK));
    m->embed_.resize((size_t)c.vocab * c.hidden);
    r.read(m->embed_.data(), m->embed_.size());
    for (int i = 0; i < c.n_layer && r.ok(); ++i) {
        Layer l;
        l.attn_norm = r.floats(c.hidden);
        l.q = r.mat(qd, c.hidden, m->isa_), l.k = r.mat(kd, c.hidden, m->isa_), l.v = r.mat(kd, c.hidden, m->isa_);
        if (c.qk_norm) l.q_norm = r.floats(c.head_dim), l.k_norm = r.floats(c.head_dim);
        l.o = r.mat(c.hidden, qd, m->isa_);
        l.ffn_norm = r.floats(c.hidden);
        l.gate = r.mat(c.ffn, c.hidden, m->isa_), l.up = r.mat(c.ffn, c.hidden, m->isa_), l.down = r.mat(c.hidden, c.ffn, m->isa_);
        m->layers_.push_back(std::move(l));
    }
    m->norm_ = r.floats(c.hidden);
    if (!r.at_end()) return nullptr;
    const int half = c.head_dim / 2;
    m->cos_.resize((size_t)MAX_POS * half), m->sin_.resize((size_t)MAX_POS * half);
    for (int p = 0; p < MAX_POS; ++p)
        for (int i = 0; i < half; ++i) {
            const double a = p * std::pow((double)c.rope_theta, -2.0 * i / c.head_dim);
            m->cos_[(size_t)p * half + i] = (float)std::cos(a), m->sin_[(size_t)p * half + i] = (float)std::sin(a);
        }
    m->pool_ = std::make_unique<Pool>(n_threads);
    return m;
}

void Model::init(Segment &s, int cap) const {
    s.cap = cap;
    s.k.resize((size_t)cfg_.n_layer * cfg_.n_kv * cap * cfg_.head_dim);
    s.v.resize(s.k.size());
    s.live.assign(cap, 0);
}

// All products of one input in one parallel region.
void Model::mul(const Rows &x, int n, std::initializer_list<Mul> ms) {
    int total = 0;
    for (auto &m : ms) total += m.m->panels();
    const auto kernel = isa_ == Isa::I8MM ? panel_i8mm : panel_dotprod;
    const int blocks = x.in / BLK;
    pool_->run(total, std::max(1, total / 24), [&](int a, int b) {
        for (int i = a; i < b; ++i) {
            int p = i;
            const Mul *m = ms.begin();
            while (p >= m->m->panels()) p -= m->m->panels(), ++m;
            const int rows = std::min(NR, m->m->out - p * NR);
            for (int t = 0; t < n; t += MR) {
                const int mr = std::min(MR, n - t);
                const int8_t *xp[MR];
                const float *sp[MR];
                for (int j = 0; j < mr; ++j) xp[j] = &x.q[(size_t)(t + j) * x.in], sp[j] = &x.s[(size_t)(t + j) * blocks];
                float y[MR][NR];
                kernel(m->m->panel(p), blocks, xp, sp, mr, y);
                for (int j = 0; j < mr; ++j) std::memcpy(m->y + (size_t)(t + j) * m->stride + p * NR, y[j], rows * sizeof(float));
            }
        }
    });
}

void Model::attend(const Token &t, const Segment &text, int layer, const float *q, float *y, std::vector<float> &w) const {
    const int d = cfg_.head_dim, rep = cfg_.n_head / cfg_.n_kv;
    const bool is_text = t.seg == &text;
    const int n_text = is_text ? t.index + 1 : t.text_len, n_own = is_text ? 0 : t.index + 1;
    const bool body = !is_text && t.text_len == 0;  // never sees live tokens
    const float scale = 1.0f / std::sqrt((float)d);
    w.resize(n_text + n_own);
    for (int h = 0; h < cfg_.n_head; ++h) {
        const size_t slot = (size_t)layer * cfg_.n_kv + h / rep;
        const float *qh = q + h * d, *tk = &text.k[slot * text.cap * d], *tv = &text.v[slot * text.cap * d];
        const float *sk = &t.seg->k[slot * t.seg->cap * d], *sv = &t.seg->v[slot * t.seg->cap * d];
        for (int i = 0; i < n_text; ++i) w[i] = dot(qh, tk + (size_t)i * d, d) * scale;
        for (int i = 0; i < n_own; ++i) w[n_text + i] = body && t.seg->live[i] ? -1e30f : dot(qh, sk + (size_t)i * d, d) * scale;
        softmax(w.data(), n_text + n_own);
        float *yh = y + h * d;
        std::memset(yh, 0, d * sizeof(float));
        for (int i = 0; i < n_text; ++i) axpy(w[i], tv + (size_t)i * d, yh, d);
        for (int i = 0; i < n_own; ++i) axpy(w[n_text + i], sv + (size_t)i * d, yh, d);
    }
}

void Model::forward(const std::vector<Token> &toks, const Segment &text, std::vector<float> &out) {
    const int n = (int)toks.size(), H = cfg_.hidden, F = cfg_.ffn, d = cfg_.head_dim, half = d / 2;
    const int qd = cfg_.n_head * d, kd = cfg_.n_kv * d;
    out.clear();
    if (!n) return;
    std::vector<float> x((size_t)n * H), y((size_t)n * std::max(H, qd)), q((size_t)n * qd), k((size_t)n * kd), v((size_t)n * kd),
        g((size_t)n * F), u((size_t)n * F);
    Rows rh, ro, rf;
    rh.resize(n, H), ro.resize(n, qd), rf.resize(n, F);
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < H; ++i)
            x[(size_t)t * H + i] = embed_[(size_t)toks[t].id * H + i] * embed_scale_[(size_t)toks[t].id * (H / BLK) + i / BLK];

    auto rope = [&](float *a, int pos) {
        const float *c = &cos_[(size_t)pos * half], *s = &sin_[(size_t)pos * half];
        for (int i = 0; i < half; ++i) {
            const float p = a[i], r = a[i + half];
            a[i] = p * c[i] - r * s[i], a[i + half] = r * c[i] + p * s[i];
        }
    };
    pool_->begin();
    const int few = std::max(1, n / 16);  // tokens per chunk of cheap per-token work
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const Layer &L = layers_[l];
        pool_->run(n, few, [&](int a, int b) {
            std::vector<float> tmp(H);
            for (int t = a; t < b; ++t) rms_norm(&x[(size_t)t * H], L.attn_norm.data(), H, cfg_.eps, tmp.data()), rh.set(t, tmp.data());
        });
        mul(rh, n, {{&L.q, q.data(), qd}, {&L.k, k.data(), kd}, {&L.v, v.data(), kd}});
        pool_->run(n, few, [&](int a, int b) {
            std::vector<float> tmp(d);
            auto prep = [&](float *p, const std::vector<float> &w, int pos) {
                if (cfg_.qk_norm) rms_norm(p, w.data(), d, cfg_.eps, tmp.data()), std::memcpy(p, tmp.data(), d * sizeof(float));
                rope(p, pos);
            };
            for (int t = a; t < b; ++t) {
                const Token &T = toks[t];
                for (int h = 0; h < cfg_.n_head; ++h) prep(&q[(size_t)t * qd + h * d], L.q_norm, T.pos);
                for (int h = 0; h < cfg_.n_kv; ++h) {
                    float *kh = &k[(size_t)t * kd + h * d];
                    prep(kh, L.k_norm, T.pos);
                    const size_t at = (((size_t)l * cfg_.n_kv + h) * T.seg->cap + T.index) * d;
                    std::memcpy(&T.seg->k[at], kh, d * sizeof(float));
                    std::memcpy(&T.seg->v[at], &v[(size_t)t * kd + h * d], d * sizeof(float));
                }
            }
        });
        pool_->run(n, 1, [&](int a, int b) {
            std::vector<float> w;
            for (int t = a; t < b; ++t) attend(toks[t], text, l, &q[(size_t)t * qd], &y[(size_t)t * qd], w), ro.set(t, &y[(size_t)t * qd]);
        });
        mul(ro, n, {{&L.o, y.data(), H}});
        pool_->run(n, few, [&](int a, int b) {
            std::vector<float> tmp(H);
            for (int t = a; t < b; ++t) {
                axpy(1.0f, &y[(size_t)t * H], &x[(size_t)t * H], H);
                rms_norm(&x[(size_t)t * H], L.ffn_norm.data(), H, cfg_.eps, tmp.data()), rh.set(t, tmp.data());
            }
        });
        mul(rh, n, {{&L.gate, g.data(), F}, {&L.up, u.data(), F}});
        pool_->run(n, few, [&](int a, int b) {
            for (int t = a; t < b; ++t) {
                float *gt = &g[(size_t)t * F];
                silu_mul(gt, &u[(size_t)t * F], F, gt), rf.set(t, gt);
            }
        });
        mul(rf, n, {{&L.down, y.data(), H}});
        for (int t = 0; t < n; ++t) axpy(1.0f, &y[(size_t)t * H], &x[(size_t)t * H], H);
    }
    pool_->end();
    for (int t = 0; t < n; ++t)
        if (toks[t].out) {
            out.resize(out.size() + H);
            rms_norm(&x[(size_t)t * H], norm_.data(), H, cfg_.eps, &out[out.size() - H]);
        }
}
}  // namespace s1rt
