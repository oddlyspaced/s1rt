// Thread pool for many very short parallel regions (about 300 per update).
//
// Threads sleep between updates. During an update they spin, so a region costs microseconds.
// A region is complete when its ITEMS are done, not when every thread has joined: a worker that the
// OS paused outside a chunk delays nothing.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace s1rt {
class Pool {
public:
    explicit Pool(int n_threads);  // the caller is one of them
    ~Pool();
    void begin();  // wake the workers for a run of regions
    void end();    // let them sleep

    // Call f(first, last) over [0, n) in chunks. Returns when all items are done.
    template <class F>
    void run(int n, int chunk, const F &f) {
        run_raw(n, chunk, [](const void *c, int a, int b) { (*static_cast<const F *>(c))(a, b); }, &f);
    }

private:
    using Fn = void (*)(const void *, int, int);
    struct Region { std::atomic<Fn> fn{}; std::atomic<const void *> ctx{}; std::atomic<int> n{0}, chunk{1}; };
    static constexpr int RING = 64;

    void run_raw(int n, int chunk, Fn fn, const void *ctx);
    bool work_once();  // take one chunk of the current region
    void worker();

    Region ring_[RING];
    alignas(64) std::atomic<uint64_t> head_{0};  // region number << 32 | next item
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<bool> active_{false};
    std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<std::thread> threads_;
};
}  // namespace s1rt
