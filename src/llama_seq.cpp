// Sequential baseline: every kernel runs on the calling thread.
#include "common.h"

namespace llama {

struct SeqBackend {
    SeqBackend(const Options&, const Config&) {}

    int threads() const { return 1; }

    void matmul(float* xout, const float* x, const float* w, int n, int d) {
        matmul_rows(xout, x, w, n, 0, d);
    }

    void attention(RunState& s, const Config& p, int loff, int pos) {
        for (int h = 0; h < p.n_heads; h++) {
            attention_head(s, p, loff, pos, h);
        }
    }
};

}  // namespace llama

int main(int argc, char** argv) {
    return llama::run_main<llama::SeqBackend>(argc, argv, "seq");
}
