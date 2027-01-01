#include "text_cache.h"

namespace s1 {
size_t common_prefix(const std::vector<int> &a, const std::vector<int> &b) {
    size_t n = a.size() < b.size() ? a.size() : b.size(), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::vector<int> window_last(const std::vector<int> &ids, size_t n) {
    if (ids.size() <= n) return ids;
    return std::vector<int>(ids.end() - (long)n, ids.end());
}

bool is_blank(const std::string &s) {
    for (char c : s)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\v' && c != '\f') return false;
    return true;
}
}  // namespace s1
