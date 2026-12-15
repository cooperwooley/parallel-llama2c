// CPU placement for pinned threads, shared by the thread pool and the STREAM
// benchmark.
//
// Pinned thread i runs on placement_order()[i]. The order fills one hardware
// thread per physical core before any SMT sibling: with siblings numbered
// adjacently (CPUs 0 and 1 on the same core, as on many AMD systems), naive
// ascending order would put threads 0 and 1 on one core, and a "4-thread" run
// would really use 2 cores. Within each tier CPUs stay in ascending order, so
// cores fill socket by socket (compact placement).
#pragma once
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace llama {

// Position of `cpu` among its SMT siblings (0 = first hardware thread of the
// core), read from sysfs. Unknown topology counts as 0.
inline int smt_rank(int cpu) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                    "/topology/thread_siblings_list");
    std::string list;
    if (!std::getline(f, list)) return 0;
    // Format: comma-separated CPUs or ranges, e.g. "0-1", "3,67", "5".
    std::vector<int> siblings;
    std::stringstream ss(list);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t dash = item.find('-');
        int lo = std::stoi(item.substr(0, dash));
        int hi = dash == std::string::npos ? lo : std::stoi(item.substr(dash + 1));
        for (int c = lo; c <= hi; c++) siblings.push_back(c);
    }
    std::sort(siblings.begin(), siblings.end());
    auto it = std::find(siblings.begin(), siblings.end(), cpu);
    return it == siblings.end() ? 0 : static_cast<int>(it - siblings.begin());
}

// CPUs this process may run on (respects taskset and Slurm cgroups), in
// placement order: first SMT thread of every core, then second, and so on.
// Empty if the affinity mask cannot be read.
inline std::vector<int> placement_order() {
    std::vector<int> cpus;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return cpus;
    std::vector<std::pair<int, int>> ranked;  // (smt rank, cpu)
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (CPU_ISSET(c, &set)) ranked.emplace_back(smt_rank(c), c);
    }
    std::sort(ranked.begin(), ranked.end());
    for (const auto& rc : ranked) cpus.push_back(rc.second);
    return cpus;
}

// Pins `thread` to a single CPU. Returns the pthread error code (0 = success).
inline int pin_thread(pthread_t thread, int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(thread, sizeof(set), &set);
}

}  // namespace llama
