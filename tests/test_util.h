#pragma once
#include "s1core.h"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// A question that owns its strings.
struct Q {
    std::string question;
    std::vector<std::string> options;
    std::vector<const char *> ptrs;
    s1_question q;
    Q(std::string qs, std::vector<std::string> os, s1_qtype t) : question(std::move(qs)), options(std::move(os)) {
        for (auto &o : options) ptrs.push_back(o.c_str());
        q = {question.c_str(), ptrs.data(), (int)options.size(), t};
    }
    Q(const Q &o) : Q(o.question, o.options, o.q.qtype) {}
};

inline Q yes_no() { return Q("Is the writer angry?", {"yes", "no"}, S1_BOOLEAN); }
inline Q q_with_options(int n) {
    std::vector<std::string> o;
    for (int i = 0; i < n; ++i) o.push_back("option " + std::to_string(i));
    return Q("Which category fits this text best?", o, S1_CHOICE);
}

struct Result { int rc; std::vector<float> probs; s1_timing t; };

inline std::string model_dir() { const char *d = std::getenv("S1_TEST_MODEL_DIR"); return d ? d : ""; }
inline std::string gguf_name() { const char *g = std::getenv("S1_TEST_GGUF"); return g ? g : "model-q8_0.gguf"; }

inline s1_engine *new_engine() {
    if (model_dir().empty()) return nullptr;
    s1_engine *e = s1_open((model_dir() + "/" + gguf_name()).c_str(), (model_dir() + "/scorer.bin").c_str(), 4, 0);
    if (!e) throw std::runtime_error("model in S1_TEST_MODEL_DIR does not load");
    return e;
}

// One shared engine for tests that do not depend on its history.
inline s1_engine *test_engine() { static s1_engine *e = new_engine(); return e; }

inline Result analyze(s1_engine *e, const std::vector<Q> &qs) {
    std::vector<s1_question> v;
    for (auto &q : qs) v.push_back(q.q);
    Result r{0, std::vector<float>(qs.size() * S1_MAX_OPTIONS, -1.0f), {}};
    r.rc = s1_analyze(e, v.data(), (int)v.size(), r.probs.data(), &r.t);
    return r;
}

inline Result analyze_with_text(s1_engine *e, const std::string &text, const std::vector<Q> &qs) {
    s1_set_text(e, text.c_str());
    return analyze(e, qs);
}

inline float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    float m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}
