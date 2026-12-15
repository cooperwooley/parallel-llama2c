// NUMA helpers built on raw Linux syscalls (libnuma is not required).
//
// Self-contained on purpose: common.h includes this header, not the other way
// round, so nothing here may depend on it.
#pragma once

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace llama {
namespace numa {

constexpr size_t kPageSize = 4096;

// Zero-filled anonymous read/write memory, or nullptr on failure.
//
// Transparent huge pages are switched off for it: the page cache that backs the
// mmap baseline uses 4 KiB pages, so this keeps the placement granularity
// identical (only the NUMA node differs), and a single 2 MiB huge page would
// span the matrix rows of several threads, defeating first-touch.
inline void* alloc_anonymous(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (madvise(p, bytes, MADV_NOHUGEPAGE) != 0) {
        fprintf(stderr, "warning: madvise(MADV_NOHUGEPAGE) failed: %s\n", strerror(errno));
    }
    return p;
}

// Binds not-yet-touched pages of [addr, addr+bytes) to round-robin over the
// NUMA nodes this process may allocate from. Must run before the first write.
// On any failure prints a one-line warning and leaves the default policy.
inline void interleave(void* addr, size_t bytes) {
    // get_mempolicy needs maxnode >= the kernel's node count (else EINVAL), so
    // retry with a doubling mask until it fits.
    std::vector<unsigned long> mask;
    long rc = -1;
    for (size_t bits = 64; bits <= (1u << 15); bits *= 2) {
        mask.assign(bits / 64, 0);
        rc = syscall(SYS_get_mempolicy, nullptr, mask.data(), bits, nullptr, MPOL_F_MEMS_ALLOWED);
        if (rc == 0 || errno != EINVAL) break;
    }
    if (rc != 0) {
        fprintf(stderr, "warning: get_mempolicy failed (%s), keeping the default memory policy\n",
                strerror(errno));
        return;
    }
    bool any = false;
    for (unsigned long w : mask) any |= w != 0;
    if (!any) {
        fprintf(stderr, "warning: no NUMA node is allowed for allocation, keeping the default memory policy\n");
        return;
    }
    // The kernel reads maxnode-1 bits of the mask (a historical off-by-one that
    // libnuma also works around), so pass one more than the mask really holds.
    unsigned long maxnode = mask.size() * 64 + 1;
    if (syscall(SYS_mbind, addr, bytes, MPOL_INTERLEAVE, mask.data(), maxnode, 0) != 0) {
        fprintf(stderr, "warning: mbind(MPOL_INTERLEAVE) failed (%s), keeping the default memory policy\n",
                strerror(errno));
    }
}

// Number of 4 KiB pages of [addr, addr+bytes) per NUMA node, by querying the
// kernel with move_pages (nodes == NULL means "report, do not move"). Node -1
// collects pages whose node is unknown: not resident, or the query failed.
inline std::map<int, size_t> page_histogram(const void* addr, size_t bytes) {
    std::map<int, size_t> hist;
    uintptr_t begin = reinterpret_cast<uintptr_t>(addr) & ~(kPageSize - 1);
    uintptr_t end = reinterpret_cast<uintptr_t>(addr) + bytes;
    constexpr size_t kChunk = 64 * 1024;  // pages per syscall
    std::vector<void*> pages;
    std::vector<int> status;
    for (uintptr_t chunk = begin; chunk < end; chunk += kChunk * kPageSize) {
        size_t count = std::min<size_t>(kChunk, (end - chunk + kPageSize - 1) / kPageSize);
        pages.resize(count);
        status.assign(count, 0);
        for (size_t i = 0; i < count; i++) pages[i] = reinterpret_cast<void*>(chunk + i * kPageSize);
        if (syscall(SYS_move_pages, 0, count, pages.data(), nullptr, status.data(), 0) != 0) {
            hist[-1] += count;
            continue;
        }
        for (int s : status) hist[s < 0 ? -1 : s]++;
    }
    return hist;
}

}  // namespace numa
}  // namespace llama
