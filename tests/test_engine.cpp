#include "doctest.h"
#include "test_util.h"

#include <nlohmann/json.hpp>
#include <cstdio>
#include <fstream>
#include <iterator>

using json = nlohmann::json;

// The fixtures hold SmolLM2 token ids. "[TEXT] " alone tells the tokenizers apart.
static bool other_tokenizer(s1_engine *e) {
    std::ifstream f(S1_FIXTURES_DIR "/format_cases.json");
    int first = json::parse(f)[0]["ids"][0], n = 0, nt = 0, ends[S1_MAX_OPTIONS];
    std::vector<int> ids(4096);
    Q q = yes_no();
    s1_tokenize_format(e, "a", &q.q, ids.data(), 4096, &n, &nt, ends);
    return ids[0] != first;
}

TEST_CASE("tokenizer parity with Python fixtures") {
    auto *e = test_engine();
    if (!e) { MESSAGE("S1_TEST_MODEL_DIR unset: skipped"); return; }
    std::ifstream f(S1_FIXTURES_DIR "/format_cases.json");
    if (other_tokenizer(e)) { MESSAGE("the fixtures are for the SmolLM2 tokenizer: skipped"); return; }
    REQUIRE(f.good());
    json cases = json::parse(f);
    REQUIRE(cases.size() >= 20);
    for (auto &c : cases) {
        Q q(c["question"].get<std::string>(), c["options"].get<std::vector<std::string>>(), S1_CHOICE);
        std::vector<int> ids(4096);
        int n = 0, n_text = 0, ends[S1_MAX_OPTIONS];
        REQUIRE(s1_tokenize_format(e, c["text"].get<std::string>().c_str(), &q.q, ids.data(), 4096, &n, &n_text, ends) == S1_OK);
        ids.resize(n);
        INFO("text: " << c["text"].get<std::string>().substr(0, 60));
        CHECK(ids == c["ids"].get<std::vector<int>>());
        CHECK(n_text == c["n_text"].get<int>());
        auto exp = c["option_ends"].get<std::vector<int>>();
        CHECK(std::vector<int>(ends, ends + exp.size()) == exp);
    }
}

TEST_CASE("invalid input codes") {
    auto *e = test_engine();
    if (!e) return;
    CHECK(analyze_with_text(e, "   ", {yes_no()}).rc == S1_ERR_EMPTY_TEXT);
    CHECK(analyze_with_text(e, "", {yes_no()}).rc == S1_ERR_EMPTY_TEXT);
    CHECK(analyze_with_text(e, "ok", {q_with_options(1)}).rc == S1_ERR_BAD_QUESTION);
    CHECK(analyze_with_text(e, "ok", {q_with_options(11)}).rc == S1_ERR_BAD_QUESTION);
    CHECK(analyze_with_text(e, "ok", {Q("q?", {"yes", ""}, S1_BOOLEAN)}).rc == S1_ERR_BAD_QUESTION);
    CHECK(analyze_with_text(e, "ok", {Q("  ", {"yes", "no"}, S1_BOOLEAN)}).rc == S1_ERR_BAD_QUESTION);
    std::vector<Q> many(17, yes_no());
    CHECK(analyze_with_text(e, "ok", many).rc == S1_ERR_BAD_QUESTION);
    CHECK(analyze_with_text(e, "ok", {Q("q?", {"yes", "yes"}, S1_BOOLEAN)}).rc == S1_OK);
}

TEST_CASE("probabilities sum to one per question, unused slots zero") {
    auto *e = test_engine();
    if (!e) return;
    auto r = analyze_with_text(e, "The delivery was late and the food was cold",
                               {yes_no(), Q("Sentiment?", {"negative", "neutral", "positive"}, S1_CHOICE), q_with_options(5)});
    REQUIRE(r.rc == S1_OK);
    int k[3] = {2, 3, 5};
    for (int q = 0; q < 3; ++q) {
        double s = 0;
        for (int j = 0; j < S1_MAX_OPTIONS; ++j) {
            float p = r.probs[q * S1_MAX_OPTIONS + j];
            if (j < k[q]) { CHECK(p >= 0.0f); s += p; } else CHECK(p == 0.0f);
        }
        CHECK(s == doctest::Approx(1.0).epsilon(1e-5));
    }
}

TEST_CASE("probabilities match the PyTorch reference") {
    auto *e = test_engine();
    if (!e) return;
    std::ifstream f(model_dir() + "/reference.jsonl");
    REQUIRE(f.good());
    std::string line;
    double sum = 0;
    int n = 0, rows = 0;
    while (std::getline(f, line) && rows++ < 100) {
        json r = json::parse(line);
        std::string t = r["qtype"];
        Q q(r["question"], r["options"].get<std::vector<std::string>>(), t == "boolean" ? S1_BOOLEAN : t == "score" ? S1_SCORE : S1_CHOICE);
        auto res = analyze_with_text(e, r["text"], {q});
        REQUIRE(res.rc == S1_OK);
        for (size_t j = 0; j < r["probs"].size(); ++j, ++n) sum += std::abs(res.probs[j] - r["probs"][j].get<float>());
    }
    CHECK(sum / n < 0.02);
}

TEST_CASE("a split model without its lower file does not load") {
    if (model_dir().empty()) return;
    std::ifstream f(model_dir() + "/scorer.bin", std::ios::binary);
    char h[8];
    f.read(h, 8);
    if (h[4] != 2) return;  // joint model
    std::string alone = model_dir() + "/model-does-not-pair.gguf";
    std::ofstream(alone, std::ios::binary) << std::ifstream(model_dir() + "/" + gguf_name(), std::ios::binary).rdbuf();
    CHECK(s1_open(alone.c_str(), (model_dir() + "/scorer.bin").c_str(), 4, 0) == nullptr);
    std::remove(alone.c_str());
}

TEST_CASE("a damaged custom-runtime model does not load") {
    const std::string name = gguf_name();
    if (model_dir().empty() || name.size() < 5 || name.substr(name.size() - 5) != ".s1rt") return;
    std::ifstream f(model_dir() + "/" + name, std::ios::binary);
    std::string all((std::istreambuf_iterator<char>(f)), {});
    const std::string bad = model_dir() + "/model-damaged-test.s1rt", sc = model_dir() + "/scorer.bin";
    auto loads = [&](const std::string &bytes) {
        std::ofstream(bad, std::ios::binary) << bytes;
        s1_engine *e = s1_open(bad.c_str(), sc.c_str(), 2, 0);
        const bool ok = e != nullptr;
        s1_close(e);
        std::remove(bad.c_str());
        return ok;
    };
    CHECK(loads(all));
    CHECK_FALSE(loads(""));
    CHECK_FALSE(loads(all.substr(0, 30)));
    CHECK_FALSE(loads(all.substr(0, all.size() / 2)));
    CHECK_FALSE(loads(all.substr(0, all.size() - 4)));
    CHECK_FALSE(loads(all + "x"));
    auto magic = all;
    magic[0] = 'X';
    CHECK_FALSE(loads(magic));
}
