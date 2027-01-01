#include <atomic>
#include <cmath>
#include <random>
#include <vector>

#include "../src/rt/kernels.h"
#include "../src/rt/pool.h"
#include "doctest.h"

using namespace s1rt;

TEST_CASE("packed kernels equal plain 8-bit math for every token count and ragged output size") {
    std::mt19937 g(0);
    std::normal_distribution<float> nd;
    const int in = 96, out = 21, blocks = in / BLK;
    std::vector<int8_t> w(out * in);
    std::vector<float> ws(out * blocks);
    for (auto &v : w) v = (int8_t)((int)(g() % 255) - 127);
    for (auto &v : ws) v = std::abs(nd(g)) * 0.01f;
    std::vector<Isa> isas = {Isa::DOTPROD};
    if (best_isa() == Isa::I8MM) isas.push_back(Isa::I8MM);
    for (Isa isa : isas) {
        auto m = pack(ws.data(), w.data(), out, in, isa);
        for (int mr = 1; mr <= MR; ++mr) {
            std::vector<int8_t> q(mr * in);
            std::vector<float> xs(mr * blocks);
            const int8_t *xp[MR];
            const float *sp[MR];
            for (int t = 0; t < mr; ++t) {
                std::vector<float> x(in);
                for (auto &v : x) v = nd(g);
                quantize_row(x.data(), in, &q[t * in], &xs[t * blocks]);
                for (int i = 0; i < in; ++i) REQUIRE(std::abs(q[t * in + i] * xs[t * blocks + i / BLK] - x[i]) <= 0.51f * xs[t * blocks + i / BLK]);
                xp[t] = &q[t * in], sp[t] = &xs[t * blocks];
            }
            for (int p = 0; p < m.panels(); ++p) {
                float y[MR][NR];
                (isa == Isa::I8MM ? panel_i8mm : panel_dotprod)(m.panel(p), blocks, xp, sp, mr, y);
                for (int t = 0; t < mr; ++t)
                    for (int r = 0; r < NR; ++r) {
                        double ref = 0;
                        if (p * NR + r < out)
                            for (int i = 0; i < in; ++i) ref += (double)w[(p * NR + r) * in + i] * ws[(p * NR + r) * blocks + i / BLK] * q[t * in + i] * xs[t * blocks + i / BLK];
                        CHECK(y[t][r] == doctest::Approx(ref).epsilon(1e-4).scale(1.0));
                    }
            }
        }
    }
}

TEST_CASE("vector math equals the C library") {
    std::vector<float> x(33), g(32), u(32), y(32);
    for (int i = 0; i < 33; ++i) x[i] = (float)(i * 7 % 33) - 40.0f * (i % 3);
    auto s = x;
    softmax(s.data(), 33);
    double z = 0, m = -1e9;
    for (float v : x) m = std::max(m, (double)v);
    for (float v : x) z += std::exp(v - m);
    for (int i = 0; i < 33; ++i) CHECK(s[i] == doctest::Approx(std::exp(x[i] - m) / z).epsilon(1e-5).scale(1e-6));
    for (int i = 0; i < 32; ++i) g[i] = (float)(i - 16) * 6.5f, u[i] = 0.1f * (float)i;
    silu_mul(g.data(), u.data(), 32, y.data());
    for (int i = 0; i < 32; ++i) CHECK(y[i] == doctest::Approx(g[i] / (1 + std::exp(-(double)g[i])) * u[i]).epsilon(1e-5).scale(1e-6));
}

TEST_CASE("the pool runs every item once, over many short regions and sleeps") {
    Pool p(4);
    for (int round = 0; round < 50; ++round) {
        p.begin();
        for (int rep = 0; rep < 200; ++rep) {
            const int n = 1 + (rep * 13) % 70;
            std::vector<std::atomic<int>> hit(n);
            p.run(n, 1 + rep % 5, [&](int a, int b) { for (int i = a; i < b; ++i) hit[i]++; });
            int bad = 0;
            for (auto &h : hit) bad += h != 1;
            REQUIRE(bad == 0);
        }
        p.end();
    }
}
