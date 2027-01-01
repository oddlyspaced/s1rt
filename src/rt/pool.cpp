#include "pool.h"

namespace s1rt {
namespace {
inline void relax() {
#if defined(__aarch64__)
    __asm__ __volatile__("isb");
#else
    std::this_thread::yield();
#endif
}
}  // namespace

Pool::Pool(int n_threads) {
    for (int i = 1; i < n_threads; ++i) threads_.emplace_back([this] { worker(); });
}

Pool::~Pool() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        active_ = true;
    }
    cv_.notify_all();
    for (auto &t : threads_) t.join();
}

void Pool::begin() {
    if (threads_.empty()) return;
    {
        std::lock_guard<std::mutex> l(m_);
        active_ = true;
    }
    cv_.notify_all();
}

void Pool::end() { active_ = false; }

bool Pool::work_once() {
    uint64_t h = head_.load(std::memory_order_acquire);
    while (true) {
        Region &r = ring_[(h >> 32) % RING];
        const int next = (int)(uint32_t)h, n = r.n.load(std::memory_order_relaxed), chunk = r.chunk.load(std::memory_order_relaxed);
        const Fn fn = r.fn.load(std::memory_order_relaxed);
        const void *ctx = r.ctx.load(std::memory_order_relaxed);
        if (next >= n) return false;
        const int last = next + chunk < n ? next + chunk : n;
        // Success means the region is still the current one, so the fields above belong to it.
        if (head_.compare_exchange_weak(h, (h & 0xffffffff00000000ull) | (uint32_t)last, std::memory_order_acq_rel, std::memory_order_acquire)) {
            fn(ctx, next, last);
            done_.fetch_add(last - next, std::memory_order_acq_rel);
            return true;
        }
    }
}

void Pool::run_raw(int n, int chunk, Fn fn, const void *ctx) {
    if (n <= 0) return;
    if (threads_.empty()) return fn(ctx, 0, n);
    const uint64_t id = (head_.load(std::memory_order_relaxed) >> 32) + 1;
    Region &r = ring_[(uint32_t)id % RING];
    done_.store(0, std::memory_order_relaxed);  // the last region is complete, so nobody adds to it now
    r.fn.store(fn, std::memory_order_relaxed);
    r.ctx.store(ctx, std::memory_order_relaxed);
    r.n.store(n, std::memory_order_relaxed);
    r.chunk.store(chunk, std::memory_order_relaxed);
    head_.store(id << 32, std::memory_order_release);
    while (work_once()) {}
    while (done_.load(std::memory_order_acquire) < n) relax();
}

void Pool::worker() {
    while (true) {
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [this] { return active_.load(); });
            if (stop_) return;
        }
        while (active_.load(std::memory_order_acquire) && !stop_.load(std::memory_order_relaxed))
            if (!work_once()) relax();
    }
}
}  // namespace s1rt
