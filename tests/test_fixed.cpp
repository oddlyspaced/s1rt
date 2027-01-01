// Fixed outputs: a model with a "S1HD" head file answers a fixed set of outputs from one marker after the text.
#include "doctest.h"
#include "s1core.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
// A head file with 2 outputs for any backbone of this width: weights that depend on the state, and a bias.
std::string write_heads(int hidden) {
    const char *tmp = std::getenv("TMPDIR");
    std::string path = std::string(tmp ? tmp : "/tmp") + "/s1_test_heads.bin", marker = "\n[ANSWER]";
    std::ofstream f(path, std::ios::binary);
    uint32_t h[4] = {1, (uint32_t)hidden, 2, (uint32_t)marker.size()};
    float eps = 1e-6f, b[2] = {0.5f, -0.5f};
    std::vector<float> norm(hidden, 1.0f), w(2 * (size_t)hidden, 0.0f);
    w[0] = 1, w[1] = -2, w[hidden + 2] = 3;
    f.write("S1HD", 4).write((char *)h, sizeof h).write((char *)&eps, 4).write(marker.data(), (long)marker.size());
    f.write((char *)norm.data(), hidden * 4L).write((char *)w.data(), (long)w.size() * 4).write((char *)b, 8);
    return path;
}
// The hidden size from the header of an .s1rt file: the 4th number after the magic.
int hidden_size(const std::string &model) {
    uint32_t h[5] = {};
    std::ifstream(model, std::ios::binary).read((char *)h, sizeof h);
    return (int)h[4];
}
}  // namespace

TEST_CASE("fixed outputs: typing gives the same result as a fresh text") {
    const char *dir = std::getenv("S1_TEST_MODEL_DIR"), *file = std::getenv("S1_TEST_GGUF");
    if (!dir || !file || std::string(file).find(".s1rt") == std::string::npos) { MESSAGE("needs an .s1rt model: skipped"); return; }
    const std::string model = std::string(dir) + "/" + file, heads = write_heads(hidden_size(model));
    auto *a = s1_open(model.c_str(), heads.c_str(), 2, 0), *b = s1_open(model.c_str(), heads.c_str(), 2, 0);
    REQUIRE(a);
    REQUIRE(b);
    CHECK(s1_fixed_count(a) == 2);
    float x[2], y[2], z[2];
    CHECK(s1_analyze_fixed(a, x, nullptr) == S1_ERR_EMPTY_TEXT);
    s1_timing t{};
    for (const char *s : {"the parcel", "the parcel has arrived", "the parcel was"}) {
        s1_set_text(a, s);
        REQUIRE(s1_analyze_fixed(a, x, &t) == S1_OK);
        CHECK(t.question_tokens > 0);
    }
    s1_set_text(b, "the parcel was");
    REQUIRE(s1_analyze_fixed(b, y, nullptr) == S1_OK);
    s1_set_text(b, "a very different text");
    REQUIRE(s1_analyze_fixed(b, z, nullptr) == S1_OK);
    CHECK(x[0] == y[0]);
    CHECK(x[1] == y[1]);
    CHECK(y[0] != z[0]);

    const char *opts[] = {"yes", "no"};
    s1_question q{"Is it late?", opts, 2, S1_BOOLEAN};
    float p[S1_MAX_OPTIONS];
    CHECK(s1_analyze(b, &q, 1, p, nullptr) == S1_ERR_BAD_QUESTION);  // this model has no free questions
    s1_close(a);
    s1_close(b);
}
