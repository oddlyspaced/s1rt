// The System 1 runtime: Llama and Qwen3 style decoders, on the CPU, with no text generation.
//
// Tokens live in segments: one for the text, one per question. A segment owns its keys and values, so
// a question body is computed once and kept for as long as the question exists.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "pool.h"

namespace s1rt {
struct Config {
    // Which question tokens see the text: all, the last token of each option, or all from "[OPTIONS]" on.
    enum Arch { JOINT = 0, READOUT = 1, TAIL = 2 };
    int arch = 0, n_layer = 0, hidden = 0, ffn = 0, n_head = 0, n_kv = 0, head_dim = 0, vocab = 0, qk_norm = 0, question_pos = 0;
    float eps = 0, rope_theta = 0;
};

// Keys and values of one run of tokens. Layout: [layer][kv head][token][head_dim].
struct Segment {
    int cap = 0;
    std::vector<float> k, v;
    std::vector<uint8_t> live;  // question segments: 1 for tokens that see the text
};

struct Token {
    int id;
    Segment *seg;
    int index;     // slot in seg
    int pos;       // rotary position
    int text_len;  // number of text tokens it sees (0 for a question body); unused for text tokens
    bool out;      // the caller wants its final state
};

class Model {
public:
    static std::unique_ptr<Model> load(const std::string &path, int n_threads);
    const Config &config() const { return cfg_; }
    static constexpr int MAX_POS = 4096;

    void init(Segment &s, int cap) const;
    // Run all tokens through all layers in one pass. A token may use keys from tokens of the same pass.
    // States of `out` tokens go to `out`, in order.
    void forward(const std::vector<Token> &toks, const Segment &text, std::vector<float> &out);

private:
    struct Layer { std::vector<float> attn_norm, ffn_norm, q_norm, k_norm; PackedMat q, k, v, o, gate, up, down; };
    struct Rows;
    struct Mul { const PackedMat *m; float *y; int stride; };

    void mul(const Rows &x, int n, std::initializer_list<Mul> ms);
    void attend(const Token &t, const Segment &text, int layer, const float *q, float *y, std::vector<float> &w) const;

    Config cfg_;
    Isa isa_ = Isa::DOTPROD;
    std::vector<int8_t> embed_;
    std::vector<float> embed_scale_, norm_, cos_, sin_;
    std::vector<Layer> layers_;
    std::unique_ptr<Pool> pool_;
};
}  // namespace s1rt
