#pragma once
#include <string>
#include <vector>

namespace s1 {
// Option scorer: RMSNorm -> Linear(hidden, inner) -> SiLU -> Linear(inner, 1). Loads scorer.bin.
struct Scorer {
    int hidden = 0, inner = 0;
    int split = 0;  // > 0: layers below this read the question without the text (needs the lower GGUF)
    float eps = 1e-6f;
    float T[3] = {1, 1, 1};  // choice, boolean, score
    float yes_shift = 0;     // added to the "yes" logit of plain yes/no questions
    std::vector<float> norm_w, w1, b1, w2;
    float b2 = 0;
    bool load(const std::string &path);  // false on a bad file
    float score(const float *h) const;   // h has `hidden` floats
};
// Fixed outputs: RMSNorm -> Linear(hidden, n_out), read after `marker`. Loads a "S1HD" file.
struct Heads {
    int hidden = 0, n_out = 0;
    float eps = 1e-6f;
    std::string marker;
    std::vector<float> norm_w, w, b;
    bool load(const std::string &path);  // false on a bad file or another format
    void apply(const float *h, float *out) const;
};
// Index of "yes" when the options are exactly yes and no (any case, any order), else -1.
int yes_option(const char *const *options, int n);
}  // namespace s1
