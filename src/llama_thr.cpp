// Multithreaded backend: matmul rows and attention heads are statically
// partitioned over a persistent ThreadPool. Results are bit-identical to the
// sequential backend because every output element is still computed by one
// thread with the same operation order.
#include <cassert>

#include "common.h"
#include "thread_pool.h"

namespace llama {

struct ThrBackend {
    ThrBackend(const Options& opts, const Config& p) : pool_(opts.threads, opts.pin, opts.sync) {
        // attention_head writes s.att + h*seq_len and s.xb + h*head_size. RunState
        // buffers are 64-byte aligned, so if a head's slice is a whole number of
        // cache lines, different heads never share one (false sharing).
        int head_size = p.dim / p.n_heads;
        assert((head_size * sizeof(float)) % 64 == 0 && (p.seq_len * sizeof(float)) % 64 == 0 &&
               "attention heads would share cache lines");
        (void)head_size;
    }

    int threads() const { return pool_.size(); }

    void matmul(float* xout, const float* x, const float* w, int n, int d) {
        pool_.run([=](int tid) {
            int begin, end;
            split_range(d, pool_.size(), tid, begin, end);
            matmul_rows(xout, x, w, n, begin, end);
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

int main(int argc, char** argv) {
    return llama::run_main<llama::ThrBackend>(argc, argv, "thr");
}
