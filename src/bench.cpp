// Speed benchmark shared by s1cli and the phone apps.
#include "s1bench.h"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "s1core.h"

using json = nlohmann::json;

namespace s1 {
namespace {
double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct OwnedQ {
    std::string q;
    std::vector<std::string> opts;
    std::vector<const char *> ptrs;
    s1_question c{};
    OwnedQ(std::string question, std::vector<std::string> options, s1_qtype t) : q(std::move(question)), opts(std::move(options)) {
        for (auto &o : opts) ptrs.push_back(o.c_str());
        c = {q.c_str(), ptrs.data(), (int)opts.size(), t};
    }
    OwnedQ(const OwnedQ &) = delete;  // c holds pointers into this object
};

double peak_rss_mb() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return u.ru_maxrss / 1048576.0;  // bytes
#else
    return u.ru_maxrss / 1024.0;     // kilobytes
#endif
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)std::floor(p * (v.size() - 1) + 0.5))];
}

const char *SENT = "The delivery was late again and the food was cold when it arrived, so I am not happy. ";

std::string text_of_tokens(s1_engine *e, int target) {
    // Grow the text sentence by sentence, then word by word, until it has about `target` tokens.
    std::string t;
    std::vector<int> ids(8192);
    int n = 0, n_text = 0, ends[S1_MAX_OPTIONS];
    const char *opts[] = {"yes", "no"};
    s1_question q{"q?", opts, 2, S1_BOOLEAN};
    std::string words = SENT;
    size_t pos = 0;
    while (true) {
        s1_tokenize_format(e, t.c_str(), &q, ids.data(), 8192, &n, &n_text, ends);
        if (n_text - 3 >= target) return t;  // 3 = tokens of "[TEXT] "
        size_t sp = words.find(' ', pos);
        if (sp == std::string::npos) { pos = 0; continue; }
        t += words.substr(pos, sp - pos + 1);
        pos = sp + 1;
    }
}

std::deque<OwnedQ> question_pool() {
    std::deque<OwnedQ> v;  // deque: elements never move, so the c_str() pointers stay valid
    v.emplace_back("What is the sentiment of this text?", std::vector<std::string>{"negative", "neutral", "positive"}, S1_CHOICE);
    v.emplace_back("Is the writer angry?", std::vector<std::string>{"yes", "no"}, S1_BOOLEAN);
    v.emplace_back("Is this a complaint?", std::vector<std::string>{"yes", "no"}, S1_BOOLEAN);
    v.emplace_back("Is this text sarcastic or ironic?", std::vector<std::string>{"yes", "no"}, S1_BOOLEAN);
    v.emplace_back("Rate the sentiment from 1 (very negative) to 5 (very positive).", std::vector<std::string>{"1", "2", "3", "4", "5"}, S1_SCORE);
    v.emplace_back("What is this text about?", std::vector<std::string>{"food", "delivery", "price", "staff", "app"}, S1_CHOICE);
    v.emplace_back("Does the writer feel disappointment?", std::vector<std::string>{"yes", "no"}, S1_BOOLEAN);
    v.emplace_back("Is the writer asking for a refund?", std::vector<std::string>{"yes", "no"}, S1_BOOLEAN);
    v.emplace_back("Which emotion does the writer express?", std::vector<std::string>{"anger", "joy", "optimism", "sadness"}, S1_CHOICE);
    v.emplace_back("How urgent is this message?", std::vector<std::string>{"low", "medium", "high"}, S1_CHOICE);
    return v;
}

std::string run_bench_impl(const BenchOptions &o, const std::function<void(int, int)> &progress) {
    int threads = o.threads, gpu = o.gpu, runs = o.runs, warm = o.warmup;
    double t0 = now_ms();
    s1_engine *e = s1_open(o.model.c_str(), o.scorer.c_str(), threads, gpu);
    if (!e) return "";
    const int total = 11;
    int done = 0;
    double load_ms = now_ms() - t0;
    auto pool = question_pool();
    auto qs_of = [&](int n) { std::vector<s1_question> v; for (int i = 0; i < n; ++i) v.push_back(pool[i].c); return v; };
    std::vector<float> probs(S1_MAX_QUESTIONS * S1_MAX_OPTIONS);
    s1_timing t{};

    auto q5 = qs_of(5);
    std::string t60 = text_of_tokens(e, 60);
    t0 = now_ms();
    s1_set_text(e, t60.c_str());
    s1_analyze(e, q5.data(), 5, probs.data(), &t);
    double first_ms = now_ms() - t0;

    json cases = json::array();
    for (int tokens : {20, 60, 150}) {
        std::string text = text_of_tokens(e, tokens);
        for (int nq : {1, 5, 10}) {
            auto qs = qs_of(nq);
            std::vector<double> ms;
            for (int r = 0; r < warm + runs; ++r) {
                s1_set_text(e, "x");  // forces a full re-analysis of `text`
                double s = now_ms();
                s1_set_text(e, text.c_str());
                s1_analyze(e, qs.data(), nq, probs.data(), &t);
                if (r >= warm) ms.push_back(now_ms() - s);
            }
            cases.push_back({{"name", "full_" + std::to_string(tokens) + "tok_" + std::to_string(nq) + "q"},
                             {"text_tokens", t.kept_text_tokens}, {"n_questions", nq}, {"mode", "full"},
                             {"p50_ms", pct(ms, 0.5)}, {"p90_ms", pct(ms, 0.9)}});
            if (progress) progress(++done, total);
        }
    }
    {   // incremental: append about 3 tokens at the end of a 60-token text, 5 questions
        std::string extra = t60 + "Really bad.";
        std::vector<double> ms;
        int added = 0;
        for (int r = 0; r < warm + runs; ++r) {
            s1_set_text(e, t60.c_str());
            double s = now_ms();
            added = s1_set_text(e, extra.c_str());
            s1_analyze(e, q5.data(), 5, probs.data(), &t);
            if (r >= warm) ms.push_back(now_ms() - s);
        }
        cases.push_back({{"name", "append_60tok_5q"}, {"text_tokens", t.kept_text_tokens}, {"n_questions", 5},
                         {"mode", "incremental"}, {"appended_tokens", added}, {"p50_ms", pct(ms, 0.5)}, {"p90_ms", pct(ms, 0.9)}});
        if (progress) progress(++done, total);
    }
    {   // the user adds one question that the engine has not seen, on a 60-token text
        s1_set_text(e, t60.c_str());
        std::vector<double> ms;
        for (int r = 0; r < warm + runs; ++r) {
            OwnedQ q("Does message " + std::to_string(r) + " ask for a refund?", {"yes", "no"}, S1_BOOLEAN);
            double s = now_ms();
            s1_analyze(e, &q.c, 1, probs.data(), &t);
            if (r >= warm) ms.push_back(now_ms() - s);
        }
        cases.push_back({{"name", "new_question_60tok"}, {"text_tokens", t.kept_text_tokens}, {"n_questions", 1},
                         {"mode", "new_question"}, {"p50_ms", pct(ms, 0.5)}, {"p90_ms", pct(ms, 0.9)}});
        if (progress) progress(++done, total);
    }
    json out = {{"device", o.device}, {"runtime", o.model.size() > 5 && o.model.compare(o.model.size() - 5, 5, ".s1rt") == 0 ? "s1rt" : "llama.cpp@50283ac"}, {"model", o.model},
                {"quant", o.quant}, {"threads", threads}, {"gpu", gpu}, {"cases", cases},
                {"load_ms", load_ms}, {"first_ms", first_ms}, {"peak_rss_mb", peak_rss_mb()}};
    s1_close(e);
    return out.dump(1);
}
}  // namespace

std::string run_bench(const BenchOptions &o, const std::function<void(int, int)> &progress) {
    return run_bench_impl(o, progress);
}
}  // namespace s1
