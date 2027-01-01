#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace s1 {
// Length of the common leading run of two token sequences.
size_t common_prefix(const std::vector<int> &a, const std::vector<int> &b);
// The last n ids (all of them if there are fewer).
std::vector<int> window_last(const std::vector<int> &ids, size_t n);
// True if s is empty or only ASCII whitespace.
bool is_blank(const std::string &s);
}  // namespace s1
