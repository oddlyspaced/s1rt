#include <cstdint>
#include <cstdio>
#include <fstream>

#include "../src/scorer.h"
#include "doctest.h"

static std::string write(uint32_t version, bool tail) {
    const std::string p = "scorer-shift-test.bin";
    std::ofstream f(p, std::ios::binary);
    auto u = [&](uint32_t v) { f.write((char *)&v, 4); };
    auto r = [&](float v) { f.write((char *)&v, 4); };
    f.write("S1SC", 4);
    u(version), u(2), u(1);
    if (version >= 2) u(0);
    r(1e-6f), r(1), r(2), r(3);
    if (version == 3) r(0.7f);
    for (int i = 0; i < 2 + 2 + 1 + 1 + 1; ++i) r(1);
    if (tail) r(0);
    return p;
}

TEST_CASE("scorer.bin version 3 holds the yes shift") {
    s1::Scorer s;
    REQUIRE(s.load(write(3, false)));
    CHECK(s.yes_shift == doctest::Approx(0.7f));
    CHECK(s.split == 0);
    CHECK(s.T[1] == 2);
    CHECK_FALSE(s1::Scorer().load(write(3, true)));
    CHECK_FALSE(s1::Scorer().load(write(4, false)));
    s1::Scorer old;
    REQUIRE(old.load(write(1, false)));
    CHECK(old.yes_shift == 0);
    std::remove("scorer-shift-test.bin");
}

TEST_CASE("the shift applies to the yes option of plain yes/no questions only") {
    const char *yn[] = {"yes", "no"}, *ny[] = {"No", " Yes "}, *tf[] = {"true", "false"}, *yy[] = {"yes", "yes"}, *three[] = {"yes", "no", "maybe"};
    CHECK(s1::yes_option(yn, 2) == 0);
    CHECK(s1::yes_option(ny, 2) == 1);
    CHECK(s1::yes_option(tf, 2) == -1);
    CHECK(s1::yes_option(yy, 2) == -1);
    CHECK(s1::yes_option(three, 3) == -1);
}
