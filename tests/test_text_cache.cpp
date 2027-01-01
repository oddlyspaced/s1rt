#include "doctest.h"
#include "../src/text_cache.h"

#include <numeric>

static std::vector<int> range(int a, int b) { std::vector<int> v(b - a); std::iota(v.begin(), v.end(), a); return v; }

TEST_CASE("common_prefix") {
    CHECK(s1::common_prefix({1, 2, 3, 4}, {1, 2, 9}) == 2);
    CHECK(s1::common_prefix({}, {1}) == 0);
    CHECK(s1::common_prefix({1, 2}, {1, 2}) == 2);
    CHECK(s1::common_prefix({1, 2, 3}, {1, 2}) == 2);
}

TEST_CASE("window_last") {
    auto w = s1::window_last(range(0, 500), 384);
    CHECK(w.size() == 384);
    CHECK(w.front() == 116);
    CHECK(w.back() == 499);
    CHECK(s1::window_last(range(0, 10), 384).size() == 10);
}

TEST_CASE("is_blank") {
    CHECK(s1::is_blank(""));
    CHECK(s1::is_blank(" \t\n "));
    CHECK_FALSE(s1::is_blank(" a "));
}
