// s1cli: compare with PyTorch reference outputs, and measure speed. A .s1rt model runs on s1rt, a .gguf model on llama.cpp.
//
//   s1cli parity --model m.s1rt --scorer scorer.bin --ref reference.jsonl --out parity.json
//                [--dump-probs probs.json] [--threads N] [--gpu 0|1]
//   s1cli bench  --model m.s1rt --scorer scorer.bin --out bench.json [--threads N] [--gpu 0|1]
//                [--device NAME] [--runs 50]
//   s1cli fixed  --model m.s1rt --scorer scorer.bin --texts texts.jsonl --out fixed.json [--threads N]
#include "s1bench.h"
#include "s1core.h"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {
double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::map<std::string, std::string> parse_args(int argc, char **argv, int from) {
    std::map<std::string, std::string> a;
    for (int i = from; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    return a;
}

std::string get(const std::map<std::string, std::string> &a, const std::string &k, const std::string &d = "") {
    auto it = a.find(k);
    return it == a.end() ? d : it->second;
}

s1_qtype qtype_of(const std::string &s) { return s == "boolean" ? S1_BOOLEAN : s == "score" ? S1_SCORE : S1_CHOICE; }

struct OwnedQ {
    std::string q;
    std::vector<std::string> opts;
    std::vector<const char *> ptrs;
    s1_question c{};
    OwnedQ(std::string question, std::vector<std::string> options, s1_qtype t) : q(std::move(question)), opts(std::move(options)) {
        for (auto &o : opts) ptrs.push_back(o.c_str());
        c = {q.c_str(), ptrs.data(), (int)opts.size(), t};
    }
};

int cmd_parity(const std::map<std::string, std::string> &a) {
    int threads = std::stoi(get(a, "--threads", "4")), gpu = std::stoi(get(a, "--gpu", "0"));
    s1_engine *e = s1_open(get(a, "--model").c_str(), get(a, "--scorer").c_str(), threads, gpu);
    if (!e) { std::cerr << "load failed\n"; return 1; }
    std::ifstream f(get(a, "--ref"));
    std::string line;
    double sum = 0, mx = 0;
    long n_vals = 0, n = 0, changed = 0, compared = 0;
    json dump = json::array();
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        json r = json::parse(line);
        OwnedQ q(r["question"], r["options"].get<std::vector<std::string>>(), qtype_of(r["qtype"]));
        s1_set_text(e, r["text"].get<std::string>().c_str());
        std::vector<float> p(S1_MAX_OPTIONS);
        int rc = s1_analyze(e, &q.c, 1, p.data(), nullptr);
        if (rc != S1_OK) { std::cerr << "analyze failed rc=" << rc << " at row " << n << "\n"; return 1; }
        int k = (int)q.opts.size();
        std::vector<float> mine(p.begin(), p.begin() + k);
        dump.push_back(mine);
        if (r.contains("probs")) {
            auto ref = r["probs"].get<std::vector<float>>();
            for (int j = 0; j < k; ++j) {
                double d = std::abs(mine[j] - ref[j]);
                sum += d, mx = std::max(mx, d), ++n_vals;
            }
            changed += std::max_element(mine.begin(), mine.end()) - mine.begin() !=
                       std::max_element(ref.begin(), ref.end()) - ref.begin();
            ++compared;
        }
        ++n;
    }
    json out = {{"n", n}, {"compared", compared}, {"mean_abs_diff", n_vals ? sum / n_vals : 0.0}, {"max_abs_diff", mx},
                {"changed_top_share", compared ? (double)changed / compared : 0.0}, {"model", get(a, "--model")}};
    std::ofstream(get(a, "--out")) << out.dump(1);
    if (!get(a, "--dump-probs").empty()) std::ofstream(get(a, "--dump-probs")) << dump.dump();
    std::cout << out.dump() << "\n";
    s1_close(e);
    return 0;
}

}  // namespace

int cmd_bench(const std::map<std::string, std::string> &a) {
    s1::BenchOptions o;
    o.model = get(a, "--model"); o.scorer = get(a, "--scorer"); o.device = get(a, "--device", "mac");
    o.quant = get(a, "--quant", ""); o.threads = std::stoi(get(a, "--threads", "4"));
    o.gpu = std::stoi(get(a, "--gpu", "0")); o.runs = std::stoi(get(a, "--runs", "50"));
    std::string out = s1::run_bench(o, [](int d, int t) { std::cerr << "case " << d << "/" << t << "\n"; });
    if (out.empty()) { std::cerr << "load failed\n"; return 1; }
    std::ofstream(get(a, "--out")) << out;
    std::cout << out << "\n";
    return 0;
}

// Fixed-output models: --texts file.jsonl ({"text": ...} per line). Writes the raw outputs per text and the time to read
// a whole new text and to add its last word, as in live typing.
int cmd_fixed(const std::map<std::string, std::string> &a) {
    s1_engine *e = s1_open(get(a, "--model").c_str(), get(a, "--scorer").c_str(), std::stoi(get(a, "--threads", "4")), 0);
    if (!e || s1_fixed_count(e) <= 0) { std::cerr << "not a fixed-output model\n"; return 1; }
    std::ifstream f(get(a, "--texts"));
    std::string line;
    std::vector<double> full, word;
    json rows = json::array();
    std::vector<float> o(s1_fixed_count(e));
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::string text = json::parse(line)["text"];
        s1_set_text(e, "0");  // forget the previous text (an empty text cannot be analyzed)
        if (int rc = s1_analyze_fixed(e, o.data(), nullptr); rc != S1_OK) { std::cerr << "analyze failed rc=" << rc << "\n"; return 1; }
        double t0 = now_ms();
        s1_set_text(e, text.c_str());
        if (int rc = s1_analyze_fixed(e, o.data(), nullptr); rc != S1_OK) { std::cerr << "analyze failed rc=" << rc << "\n"; return 1; }
        full.push_back(now_ms() - t0);
        rows.push_back(o);
        size_t cut = text.rfind(' ');
        if (cut == std::string::npos) continue;
        s1_set_text(e, text.substr(0, cut).c_str());
        if (int rc = s1_analyze_fixed(e, o.data(), nullptr); rc != S1_OK) { std::cerr << "analyze failed rc=" << rc << "\n"; return 1; }
        t0 = now_ms();
        s1_set_text(e, text.c_str());
        if (int rc = s1_analyze_fixed(e, o.data(), nullptr); rc != S1_OK) { std::cerr << "analyze failed rc=" << rc << "\n"; return 1; }
        word.push_back(now_ms() - t0);
    }
    auto pct = [](std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)(q * (v.size() - 1))]; };
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    json r = {{"n", rows.size()}, {"full_ms_p50", pct(full, .5)}, {"full_ms_p90", pct(full, .9)}, {"word_ms_p50", pct(word, .5)}, {"word_ms_p90", pct(word, .9)}, {"maxrss", u.ru_maxrss}};
    std::cout << r.dump() << "\n";
    r["outputs"] = rows;
    std::ofstream(get(a, "--out")) << r.dump();
    s1_close(e);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { std::cerr << "usage: s1cli parity|bench|fixed --model ... --scorer ... --out ...\n"; return 2; }
    std::string cmd = argv[1];
    auto a = parse_args(argc, argv, 2);
    if (cmd == "parity") return cmd_parity(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "fixed") return cmd_fixed(a);
    std::cerr << "unknown command " << cmd << "\n";
    return 2;
}
