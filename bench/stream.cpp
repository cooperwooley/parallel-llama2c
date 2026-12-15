// STREAM-style memory-bandwidth microbenchmark (multi-threaded, std::thread).
//
// Purpose: measure sustained DRAM bandwidth versus thread count for a roofline
// analysis of LLM decode, which streams every fp32 weight once per token.
//
// Kernels (double precision, arrays a, b, c of N elements, 64-byte aligned):
//   triad: a[i] = b[i] + s*c[i]   bytes counted = 3 * 8 * N
//          (STREAM convention: the write-allocate read of `a` is NOT counted.)
//   read:  sum += b[i]            bytes counted = 8 * N
//          A pure read stream, the closest match to weight streaming in decode.
//
// Methodology:
//   * For each thread count, the arrays are freshly allocated and the worker
//     threads are created once. Each thread first-touches (initializes) its own
//     contiguous block, so pages are placed on the NUMA node of the thread
//     that later streams them.
//   * Every repetition is bracketed by two barrier crossings. The coordinator
//     (main thread) takes its timestamps around those crossings, so thread
//     creation and initialization are excluded from the timings.
//   * "best" is the STREAM convention (minimum time over all repetitions);
//     "median" is the median time. No repetition is discarded.
//   * Without -ffast-math the compiler will not reassociate a reduction, so the
//     read kernel uses 8 independent accumulators by hand; otherwise it would
//     be bound by FP-add latency instead of memory bandwidth.
//
// Output: stdout carries only CSV lines "threads,kernel,best_gbs,median_gbs"
// (GB/s = 1e9 bytes/s). Diagnostics go to stderr.
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra -pthread -o stream stream.cpp

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../src/affinity.h"

namespace {

constexpr std::size_t kAlign = 64;         // cache-line / block alignment (bytes)
constexpr std::size_t kBlockQuantum = 8;   // doubles per 64-byte line
constexpr double kScalar = 3.0;
constexpr double kInitA = 0.0, kInitB = 2.0, kInitC = 0.5;
constexpr double kTriadExpected = kInitB + kScalar * kInitC;  // a[i] after any triad run
constexpr double kTol = 1e-12;

// Reusable counting barrier (std::barrier is C++20).
class Barrier {
public:
    explicit Barrier(int parties) : parties_(parties), waiting_(0), generation_(0) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(m_);
        const unsigned long gen = generation_;
        if (++waiting_ == parties_) {
            waiting_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return gen != generation_; });
        }
    }

private:
    const int parties_;
    int waiting_;
    unsigned long generation_;
    std::mutex m_;
    std::condition_variable cv_;
};

// Per-thread result slot, padded to its own cache line to avoid false sharing.
struct alignas(kAlign) Slot {
    double read_sum = 0.0;
    std::size_t bad = 0;  // triad validation failures in this thread's block
};

struct Arrays {
    double *a = nullptr, *b = nullptr, *c = nullptr;
    explicit Arrays(std::size_t n) {
        const std::size_t bytes = (n * sizeof(double) + kAlign - 1) / kAlign * kAlign;
        if (posix_memalign(reinterpret_cast<void **>(&a), kAlign, bytes) ||
            posix_memalign(reinterpret_cast<void **>(&b), kAlign, bytes) ||
            posix_memalign(reinterpret_cast<void **>(&c), kAlign, bytes)) {
            std::fprintf(stderr, "error: allocation of 3 x %zu bytes failed\n", bytes);
            std::exit(1);
        }
    }
    ~Arrays() { std::free(a); std::free(b); std::free(c); }
    Arrays(const Arrays &) = delete;
    Arrays &operator=(const Arrays &) = delete;
};

void triad_kernel(double *__restrict a, const double *__restrict b,
                  const double *__restrict c, std::size_t lo, std::size_t hi, double s) {
    for (std::size_t i = lo; i < hi; ++i) a[i] = b[i] + s * c[i];
}

double read_kernel(const double *__restrict b, std::size_t lo, std::size_t hi) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    std::size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
        s0 += b[i];     s1 += b[i + 1]; s2 += b[i + 2]; s3 += b[i + 3];
        s4 += b[i + 4]; s5 += b[i + 5]; s6 += b[i + 6]; s7 += b[i + 7];
    }
    for (; i < hi; ++i) s0 += b[i];
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

// Static contiguous block for thread t; boundaries are multiples of 8 doubles.
void block_range(std::size_t n, int threads, int t, std::size_t &lo, std::size_t &hi) {
    std::size_t chunk = (n + threads - 1) / threads;
    chunk = (chunk + kBlockQuantum - 1) / kBlockQuantum * kBlockQuantum;
    lo = std::min(n, chunk * static_cast<std::size_t>(t));
    hi = std::min(n, lo + chunk);
}

enum class Kernel { Triad, Read };
const Kernel kKernels[] = {Kernel::Triad, Kernel::Read};
const char *kernel_name(Kernel k) { return k == Kernel::Triad ? "triad" : "read"; }
double kernel_bytes(Kernel k, std::size_t n) {
    return (k == Kernel::Triad ? 3.0 : 1.0) * sizeof(double) * static_cast<double>(n);
}

// Pin the calling thread to one CPU; returns false on failure.
bool pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

// Worker script (mirrored step for step by the coordinator in run_config):
//   [barrier] first-touch init [barrier]
//   for each kernel, for each rep: [barrier] kernel [barrier]
//   [barrier] validate [barrier]
void worker(int t, int threads, std::size_t n, int reps, int pin_cpu, const Arrays &arr,
            Barrier &bar, Slot &slot) {
    if (pin_cpu >= 0 && !pin_to_cpu(pin_cpu))
        std::fprintf(stderr, "warning: could not pin thread %d to CPU %d\n", t, pin_cpu);
    std::size_t lo, hi;
    block_range(n, threads, t, lo, hi);
    double *a = arr.a, *b = arr.b, *c = arr.c;

    bar.arrive_and_wait();
    for (std::size_t i = lo; i < hi; ++i) { a[i] = kInitA; b[i] = kInitB; c[i] = kInitC; }
    bar.arrive_and_wait();

    for (Kernel k : kKernels) {
        for (int r = 0; r < reps; ++r) {
            bar.arrive_and_wait();
            if (k == Kernel::Triad) triad_kernel(a, b, c, lo, hi, kScalar);
            else slot.read_sum = read_kernel(b, lo, hi);  // kept: reported and checked
            bar.arrive_and_wait();
        }
    }

    bar.arrive_and_wait();
    for (std::size_t i = lo; i < hi; ++i)
        if (std::fabs(a[i] - kTriadExpected) > kTol * kTriadExpected) ++slot.bad;
    bar.arrive_and_wait();
}

struct Result { double best_gbs, median_gbs; };

// Runs the full benchmark for one thread count. Returns false on validation failure.
bool run_config(int threads, std::size_t n, int reps, const std::vector<int> &pin_cpus,
                std::vector<std::pair<Kernel, Result>> &out) {
    using clock = std::chrono::steady_clock;
    Arrays arr(n);
    Barrier bar(threads + 1);  // workers + coordinator
    std::vector<Slot> slots(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        const int cpu = pin_cpus.empty() ? -1 : pin_cpus[t % pin_cpus.size()];
        pool.emplace_back(worker, t, threads, n, reps, cpu, std::cref(arr), std::ref(bar),
                          std::ref(slots[t]));
    }

    bar.arrive_and_wait();  // release workers (pinning done) into first-touch
    bar.arrive_and_wait();  // first-touch complete

    for (Kernel k : kKernels) {
        std::vector<double> secs;
        for (int r = 0; r < reps; ++r) {
            // The coordinator is the last party to arrive, so t0 is taken
            // just before the barrier releases the workers.
            const auto t0 = clock::now();
            bar.arrive_and_wait();
            bar.arrive_and_wait();  // returns once every worker has finished the kernel
            secs.push_back(std::chrono::duration<double>(clock::now() - t0).count());
        }
        std::sort(secs.begin(), secs.end());
        const std::size_t m = secs.size();
        const double med = (m % 2) ? secs[m / 2] : 0.5 * (secs[m / 2 - 1] + secs[m / 2]);
        const double bytes = kernel_bytes(k, n);
        out.push_back({k, {bytes / secs.front() / 1e9, bytes / med / 1e9}});
    }

    bar.arrive_and_wait();
    bar.arrive_and_wait();
    for (auto &th : pool) th.join();

    // Validation: triad block values (checked by workers) and the read sums,
    // which are exact because every element of b is 2.0.
    bool ok = true;
    double total = 0.0;
    std::size_t bad = 0;
    for (const Slot &s : slots) { total += s.read_sum; bad += s.bad; }
    const double expect = kInitB * static_cast<double>(n);
    if (bad != 0) {
        std::fprintf(stderr, "FAIL: threads=%d triad: %zu elements differ from %g\n",
                     threads, bad, kTriadExpected);
        ok = false;
    }
    if (std::fabs(total - expect) > 1e-9 * expect) {
        std::fprintf(stderr, "FAIL: threads=%d read: sum %.17g, expected %.17g\n",
                     threads, total, expect);
        ok = false;
    }
    return ok;
}

// Allowed CPUs in placement order (one per physical core first, SMT siblings
// last), the same order the inference thread pool pins to.
std::vector<int> allowed_cpus() {
    std::vector<int> cpus = llama::placement_order();
    if (cpus.empty()) {
        const unsigned hc = std::thread::hardware_concurrency();
        for (unsigned i = 0; i < (hc ? hc : 1); ++i) cpus.push_back(static_cast<int>(i));
    }
    return cpus;
}

bool parse_positive(const char *s, long long &v) {
    char *end = nullptr;
    v = std::strtoll(s, &end, 10);
    return end != s && *end == '\0' && v > 0;
}

bool parse_threads_list(const char *s, std::vector<int> &out) {
    out.clear();
    std::string str(s);
    std::size_t pos = 0;
    while (pos <= str.size()) {
        std::size_t comma = str.find(',', pos);
        if (comma == std::string::npos) comma = str.size();
        long long v;
        if (!parse_positive(str.substr(pos, comma - pos).c_str(), v) || v > 4096) return false;
        out.push_back(static_cast<int>(v));
        pos = comma + 1;
    }
    return !out.empty();
}

void usage(const char *prog, FILE *f) {
    std::fprintf(f,
                 "usage: %s [--threads-list 1,2,4,8] [--n ELEMENTS] [--reps R] [--pin] [-h]\n"
                 "  --threads-list  thread counts to sweep (default: powers of two up to the\n"
                 "                  number of allowed CPUs, plus that maximum)\n"
                 "  --n             doubles per array (default 67108864 = 512 MiB per array)\n"
                 "  --reps          repetitions per kernel (default 10)\n"
                 "  --pin           pin thread i to the i-th allowed CPU (physical cores first, then SMT siblings)\n"
                 "stdout: CSV lines threads,kernel,best_gbs,median_gbs (GB/s = 1e9 bytes/s)\n",
                 prog);
}

}  // namespace

int main(int argc, char **argv) {
    const std::vector<int> cpus = allowed_cpus();
    std::vector<int> thread_list;
    std::size_t n = std::size_t{1} << 26;
    int reps = 10;
    bool pin = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        long long v;
        if (arg == "-h" || arg == "--help") {
            usage(argv[0], stdout);
            return 0;
        } else if (arg == "--pin") {
            pin = true;
        } else if (arg == "--threads-list" && i + 1 < argc) {
            if (!parse_threads_list(argv[++i], thread_list)) {
                std::fprintf(stderr, "error: bad --threads-list '%s'\n", argv[i]);
                return 2;
            }
        } else if (arg == "--n" && i + 1 < argc) {
            if (!parse_positive(argv[++i], v)) { std::fprintf(stderr, "error: bad --n\n"); return 2; }
            n = static_cast<std::size_t>(v);
        } else if (arg == "--reps" && i + 1 < argc) {
            if (!parse_positive(argv[++i], v) || v > 100000) {
                std::fprintf(stderr, "error: bad --reps\n");
                return 2;
            }
            reps = static_cast<int>(v);
        } else {
            std::fprintf(stderr, "error: unknown or incomplete argument '%s'\n", arg.c_str());
            usage(argv[0], stderr);
            return 2;
        }
    }

    const int max_threads = static_cast<int>(cpus.size());
    if (thread_list.empty()) {
        for (int t = 1; t < max_threads; t *= 2) thread_list.push_back(t);
        thread_list.push_back(max_threads);
    }
    std::sort(thread_list.begin(), thread_list.end());
    thread_list.erase(std::unique(thread_list.begin(), thread_list.end()), thread_list.end());

    std::fprintf(stderr, "N = %zu doubles/array (%.1f MiB each, %.1f MiB total), reps = %d\n", n,
                 n * 8.0 / (1 << 20), 3 * n * 8.0 / (1 << 20), reps);
    std::fprintf(stderr, "allowed CPUs (%zu):", cpus.size());
    for (int c : cpus) std::fprintf(stderr, " %d", c);
    std::fprintf(stderr, "\npinning: %s\n", pin ? "on" : "off");

    bool ok = true;
    for (int t : thread_list) {
        if (pin && t > max_threads)
            std::fprintf(stderr, "warning: %d threads > %d allowed CPUs; pinning wraps around\n",
                         t, max_threads);
        std::vector<std::pair<Kernel, Result>> res;
        ok &= run_config(t, n, reps, pin ? cpus : std::vector<int>{}, res);
        for (const auto &r : res)
            std::printf("%d,%s,%.3f,%.3f\n", t, kernel_name(r.first), r.second.best_gbs,
                        r.second.median_gbs);
        std::fflush(stdout);
    }
    std::fprintf(stderr, "validation: %s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
