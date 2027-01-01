#include <nlohmann/json.hpp>

#include "doctest.h"
#include "s1bench.h"
#include "test_util.h"

TEST_CASE("bench returns every case with positive timings") {
    const char *dir = getenv("S1_TEST_MODEL_DIR");
    if (!dir) return;
    s1::BenchOptions o;
    o.model = std::string(dir) + "/" + gguf_name();
    o.scorer = std::string(dir) + "/scorer.bin";
    o.runs = 1;
    o.warmup = 0;
    int calls = 0;
    auto out = nlohmann::json::parse(s1::run_bench(o, [&](int, int) { ++calls; }));
    CHECK(out["cases"].size() == 11);
    CHECK(calls == 11);
    for (auto &c : out["cases"]) CHECK(c["p50_ms"].get<double>() > 0);
    CHECK(out["cases"][9]["appended_tokens"].get<int>() > 0);
}
