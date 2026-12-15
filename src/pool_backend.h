// Multithreaded backend shared by the "thr" and "simd" implementations: matmul
// rows and attention heads are statically partitioned over a persistent
// ThreadPool. RowKernel supplies the per-row dot-product kernel as
//   static void rows(float* xout, const float* x, const float* w, int n, int begin, int end);
// Every output element is still computed by one thread with a fixed operation
// order, so results do not depend on the thread count. With the scalar kernel
// they are also bit-identical to the sequential backend.
#pragma once

#include <cstdio>

#include "common.h"
#include "thread_pool.h"

namespace llama {

template <class RowKernel>
struct PoolBackend {
    PoolBackend(const Options& opts, const Config& p) : pool_(opts.threads, opts.pin, opts.sync) {
        // attention_head writes s.att + h*seq_len and s.xb + h*head_size. RunState
        // buffers are 64-byte aligned, so if a head's slice is a whole number of
        // cache lines, different heads never share one (false sharing).
        // Only a performance property, so warn instead of refusing the model.
        int head_size = p.dim / p.n_heads;
        if ((head_size * sizeof(float)) % 64 != 0 || (p.seq_len * sizeof(float)) % 64 != 0) {
            fprintf(stderr, "note: attention head slices are not whole cache lines; "
                            "neighbouring heads may falsely share\n");
        }
    }

    int threads() const { return pool_.size(); }

    // Runs f(tid) once on every worker. These are the same pinned threads that
    // compute the matmul rows, which is what makes first-touch placement local.
    template <class F>
    void parallel(F&& f) {
        pool_.run(f);
    }

    void matmul(float* xout, const float* x, const float* w, int n, int d) {
        pool_.run([=](int tid) {
            int begin, end;
            split_range(d, pool_.size(), tid, begin, end);
            RowKernel::rows(xout, x, w, n, begin, end);
        });
    }

    void attention(RunState& s, const Config& p, int loff, int pos) {
        // Workers with tid >= n_heads get an empty range and simply idle.
        pool_.run([&](int tid) {
            int begin, end;
            split_range(p.n_heads, pool_.size(), tid, begin, end);
            for (int h = begin; h < end; h++) attention_head(s, p, loff, pos, h);
        });
    }

private:
    ThreadPool pool_;
};

}  // namespace llama
