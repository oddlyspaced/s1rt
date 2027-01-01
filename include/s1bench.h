// Speed benchmark shared by s1cli (Mac) and the phone apps. Same cases, same JSON schema.
#pragma once
#include <functional>
#include <string>

namespace s1 {
struct BenchOptions {
    std::string model, scorer, device = "mac", quant;
    int threads = 4, gpu = 0, runs = 50, warmup = 5;
};
// Returns the result JSON: {device, runtime, model, quant, threads, gpu, cases[], load_ms, first_ms, peak_rss_mb}.
// On load failure returns "" . progress(done, total) is called after each case.
std::string run_bench(const BenchOptions &o, const std::function<void(int, int)> &progress = nullptr);
}  // namespace s1
