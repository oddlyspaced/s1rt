#include "doctest.h"
#include "test_util.h"

static std::vector<Q> five_questions() {
    return {Q("What is the sentiment of this text?", {"negative", "neutral", "positive"}, S1_CHOICE),
            Q("Is the writer angry?", {"yes", "no"}, S1_BOOLEAN),
            Q("Is this a complaint?", {"yes", "no"}, S1_BOOLEAN),
            Q("Is this text sarcastic or ironic?", {"yes", "no"}, S1_BOOLEAN),
            Q("Rate the sentiment from 1 (very negative) to 5 (very positive).", {"1", "2", "3", "4", "5"}, S1_SCORE)};
}

// Analysis of `text` on a brand-new engine (no cached state).
static Result fresh(const std::string &text) {
    s1_engine *e = new_engine();
    auto r = analyze_with_text(e, text, five_questions());
    s1_close(e);
    return r;
}

TEST_CASE("typing char by char equals one-shot analysis") {
    s1_engine *e = new_engine();
    if (!e) return;
    std::string s = "The delivery was late again and the food was cold";
    for (size_t i = 1; i <= s.size(); ++i) s1_set_text(e, s.substr(0, i).c_str());
    auto inc = analyze(e, five_questions());
    REQUIRE(inc.rc == S1_OK);
    CHECK(max_abs_diff(inc.probs, fresh(s).probs) < 1e-3f);
    s1_close(e);
}

TEST_CASE("edit inside, delete, paste-replace equal recompute") {
    s1_engine *e = new_engine();
    if (!e) return;
    for (std::string t : {"food was cold", "food was very cold", "food was", "Great service, thanks!",
                          "Great service, thanks! 😡 bhai khana thanda tha"}) {
        auto r = analyze_with_text(e, t, five_questions());
        REQUIRE(r.rc == S1_OK);
        INFO("text: " << t);
        CHECK(max_abs_diff(r.probs, fresh(t).probs) < 1e-3f);
    }
    s1_close(e);
}

TEST_CASE("changed, repeated and reordered questions equal a fresh engine") {
    s1_engine *e = new_engine();
    if (!e) return;
    auto five = five_questions();
    analyze_with_text(e, "Great service", five);
    std::vector<Q> qs = {five[4], Q("Is the writer asking for a refund?", {"yes", "no"}, S1_BOOLEAN), five[0], five[0],
                         Q("Is the writer angry?", {"no", "yes"}, S1_BOOLEAN)};
    auto r = analyze_with_text(e, "The food was cold, I want my money back", qs);
    REQUIRE(r.rc == S1_OK);
    s1_engine *f = new_engine();
    auto g = analyze_with_text(f, "The food was cold, I want my money back", qs);
    CHECK(max_abs_diff(r.probs, g.probs) < 1e-3f);
    CHECK(std::abs(r.probs[2 * S1_MAX_OPTIONS] - r.probs[3 * S1_MAX_OPTIONS]) < 1e-5f);  // same question twice
    s1_close(e);
    s1_close(f);
}

TEST_CASE("more distinct questions than the question cache holds") {
    s1_engine *e = new_engine();
    if (!e) return;
    auto first = analyze_with_text(e, "food was cold", five_questions());
    for (int i = 0; i < 80; ++i)
        REQUIRE(analyze(e, {Q("Is this message number " + std::to_string(i) + "?", {"yes", "no"}, S1_BOOLEAN)}).rc == S1_OK);
    CHECK(max_abs_diff(analyze(e, five_questions()).probs, first.probs) < 1e-3f);
    s1_close(e);
}

TEST_CASE("repeated analyze on the same text is stable") {
    s1_engine *e = new_engine();
    if (!e) return;
    auto a = analyze_with_text(e, "food was cold", five_questions());
    auto b = analyze(e, five_questions());
    CHECK(max_abs_diff(a.probs, b.probs) < 1e-5f);
    s1_close(e);
}

TEST_CASE("long text uses the last 384 tokens and sets truncated") {
    s1_engine *e = new_engine();
    if (!e) return;
    std::string head;
    for (int i = 0; i < 600; ++i) head += "word ";
    std::string text = head + "the food was cold";
    auto r = analyze_with_text(e, text, five_questions());
    REQUIRE(r.rc == S1_OK);
    CHECK(r.t.truncated == 1);
    CHECK(r.t.kept_text_tokens == 384);
    // Appending a word shifts the window; the result must still equal a fresh analysis.
    auto r2 = analyze_with_text(e, text + " again", five_questions());
    CHECK(max_abs_diff(r2.probs, fresh(text + " again").probs) < 1e-3f);
    s1_close(e);
}
