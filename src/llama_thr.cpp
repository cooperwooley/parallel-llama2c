// Multithreaded backend: matmul rows and attention heads are statically
// partitioned over a persistent ThreadPool (see pool_backend.h). Results are
// bit-identical to the sequential backend because every output element is
// still computed by one thread with the same operation order.
#include "pool_backend.h"

namespace llama {

struct ScalarRows {
    static void rows(float* xout, const float* x, const float* w, int n, int begin, int end) {
        matmul_rows(xout, x, w, n, begin, end);
    }
};

}  // namespace llama

int main(int argc, char** argv) {
    return llama::run_main<llama::PoolBackend<llama::ScalarRows>>(argc, argv, "thr");
}
