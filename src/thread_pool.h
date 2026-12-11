// Persistent fork-join thread pool used by the multithreaded backend.
//
// The pool is created once. The calling thread is worker 0 and executes its
// share of every region itself; T-1 background threads are workers 1..T-1.
// run(f) executes f(tid) for every tid in [0, T) and returns when all are done.
// The forward pass opens ~50 such regions per token, so a region must cost
// little: no heap allocation, no std::function, no syscalls on the Spin path.
//
// Two hand-off mechanisms are selectable at construction (SyncMode):
//   Spin  workers busy-wait on an atomic epoch counter (lowest latency, burns
//         a core per worker while idle).
//   Cv    workers sleep on a condition variable (kernel wake-ups cost
//         microseconds, but idle workers use no CPU).
#pragma once

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "common.h"

namespace llama {

// Static partition of [0, n) into `parts` contiguous blocks; block `idx` is
// [begin, end). Block sizes differ by at most one.
//
// Granularity is deliberately single rows/heads, not cache-line multiples:
// every output element is written exactly once, after an n-element dot
// product, so two threads sharing a cache line at a block boundary costs one
// extra line transfer per boundary, which is negligible. Rounding blocks up to
// 16 floats (64 bytes) would instead leave some threads with up to 33% more
// work on the small dim=288 matrices and hurt load balance far more.
inline void split_range(int n, int parts, int idx, int& begin, int& end) {
    begin = static_cast<int>(static_cast<long long>(n) * idx / parts);
    end = static_cast<int>(static_cast<long long>(n) * (idx + 1) / parts);
}

class ThreadPool {
public:
    ThreadPool(int threads, bool pin, SyncMode mode)
        : nthreads_(threads < 1 ? 1 : threads), mode_(mode) {
        std::vector<int> cpus;
        if (pin) {
            cpus = allowed_cpus();
            if (cpus.empty()) {
                fprintf(stderr, "warning: cannot read CPU affinity, --pin ignored\n");
                pin = false;
            } else if (nthreads_ > static_cast<int>(cpus.size())) {
                fprintf(stderr, "warning: %d threads but only %zu allowed CPUs, some will share a CPU\n",
                        nthreads_, cpus.size());
            }
        }
        if (pin) pin_to(pthread_self(), cpus[0]);

        workers_.reserve(nthreads_ - 1);
        for (int tid = 1; tid < nthreads_; tid++) {
            workers_.emplace_back([this, tid] { worker_loop(tid); });
            if (pin) pin_to(workers_.back().native_handle(), cpus[tid % cpus.size()]);
        }
    }

    ~ThreadPool() {
        if (workers_.empty()) return;
        if (mode_ == SyncMode::Spin) {
            // stop_ is published by the same release increment that wakes the
            // workers, so a worker that sees the new epoch also sees stop_.
            stop_.store(true, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
        } else {
            {
                std::lock_guard<std::mutex> lock(mu_);
                stop_.store(true, std::memory_order_relaxed);
                generation_++;
            }
            cv_start_.notify_all();
        }
        for (std::thread& w : workers_) w.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return nthreads_; }

    // Fork-join region: f(tid) for every tid in [0, size()); returns when all
    // have finished. f lives on the caller's stack and is only used until
    // run() returns, so it is passed type-erased as (function pointer, void*).
    // Not reentrant and must be called from the constructing thread only.
    template <class F>
    void run(F&& f) {
        using Fn = typename std::remove_reference<F>::type;
        if (nthreads_ == 1) {
            f(0);
            return;
        }
        fn_ = &call<Fn>;
        ctx_ = const_cast<void*>(static_cast<const void*>(&f));
        if (mode_ == SyncMode::Spin) {
            // The plain stores to fn_/ctx_ (and everything the caller wrote
            // before run(), e.g. the activations) are ordered before the
            // release increment of epoch_; a worker's acquire load that
            // observes the new value therefore sees all of them.
            pending_.store(nthreads_ - 1, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
            f(0);
            // Acquire pairs with each worker's release fetch_sub: once we see
            // 0, every worker's writes in this region happen-before our reads.
            // It also guarantees no worker still reads fn_/ctx_, so the next
            // run() may overwrite them.
            unsigned spins = 0;
            while (pending_.load(std::memory_order_acquire) != 0) spin_wait(spins);
        } else {
            {
                std::lock_guard<std::mutex> lock(mu_);
                remaining_ = nthreads_ - 1;
                generation_++;
            }
            cv_start_.notify_all();
            f(0);
            std::unique_lock<std::mutex> lock(mu_);
            cv_done_.wait(lock, [this] { return remaining_ == 0; });
        }
    }

private:
    template <class Fn>
    static void call(void* ctx, int tid) {
        (*static_cast<Fn*>(ctx))(tid);
    }

    // One iteration of a busy-wait. Pause keeps the sibling hyperthread and the
    // memory pipeline happy; every kSpinsPerYield iterations we also yield so
    // an oversubscribed run (more threads than CPUs) still makes progress
    // instead of burning whole time slices waiting for a descheduled peer.
    static void spin_wait(unsigned& spins) {
        constexpr unsigned kSpinsPerYield = 4096;
        if (++spins % kSpinsPerYield == 0) {
            std::this_thread::yield();
            return;
        }
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void worker_loop(int tid) {
        if (mode_ == SyncMode::Spin) {
            uint64_t seen = 0;
            for (;;) {
                unsigned spins = 0;
                while (epoch_.load(std::memory_order_acquire) == seen) spin_wait(spins);
                seen++;  // main bumps epoch_ once per region and waits for us, so never skipped
                if (stop_.load(std::memory_order_relaxed)) return;
                fn_(ctx_, tid);
                pending_.fetch_sub(1, std::memory_order_release);
            }
        } else {
            uint64_t seen = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lock(mu_);
                    cv_start_.wait(lock, [&] { return generation_ != seen; });  // spurious-wakeup safe
                    seen = generation_;
                }
                if (stop_.load(std::memory_order_relaxed)) return;
                fn_(ctx_, tid);
                bool last;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    last = --remaining_ == 0;
                }
                if (last) cv_done_.notify_one();
            }
        }
    }

    // CPUs this process may run on (respects taskset / Slurm cgroups), ascending.
    static std::vector<int> allowed_cpus() {
        std::vector<int> cpus;
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) != 0) return cpus;
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        return cpus;
    }

    static void pin_to(pthread_t thread, int cpu) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        int rc = pthread_setaffinity_np(thread, sizeof(set), &set);
        if (rc != 0) {
            static std::once_flag warned;
            std::call_once(warned, [rc] {
                fprintf(stderr, "warning: pinning failed (error %d), continuing unpinned\n", rc);
            });
        }
    }

    const int nthreads_;
    const SyncMode mode_;
    std::vector<std::thread> workers_;

    // Current region. Written by the caller only while all workers are idle;
    // published to them by the release operation that starts the region.
    void (*fn_)(void*, int) = nullptr;
    void* ctx_ = nullptr;
    std::atomic<bool> stop_{false};

    // Spin mode. Separate cache lines: workers poll epoch_ continuously while
    // they update pending_, and sharing a line would make every poll miss.
    alignas(64) std::atomic<uint64_t> epoch_{0};    // incremented to start a region
    alignas(64) std::atomic<int> pending_{0};       // workers still running the region
    char pad_[64 - sizeof(std::atomic<int>)];       // keep pending_ alone on its line

    // Cv mode.
    std::mutex mu_;
    std::condition_variable cv_start_;  // main -> workers: new generation
    std::condition_variable cv_done_;   // last worker -> main: remaining_ == 0
    uint64_t generation_ = 0;
    int remaining_ = 0;
};

}  // namespace llama
