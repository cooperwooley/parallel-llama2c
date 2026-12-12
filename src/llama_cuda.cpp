// CUDA backend: the whole decode step runs on the GPU (see cuda_kernels.cu).
// Weights are copied to the device once at start-up; per token only the token id
// goes in and the logits come back, and sampling stays on the host. It supplies
// its own forward() (the hook in common.h), so there is no matmul()/attention().
#include <cstdio>

#include "common.h"
#include "cuda_kernels.h"

namespace llama {

struct CudaBackend {
    CudaBackend(const Options& opts, const Config&) {
        if (opts.profile) {
            fprintf(stderr, "note: --profile is not supported for cuda; matmul/attention times read 0\n");
        }
    }
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;
    ~CudaBackend() { cuda_model_destroy(model_); }

    // --threads has no meaning on the GPU; reported as 1 in the CSV.
    int threads() const { return 1; }

    // Called once by run_main before any forward(): uploads the weights.
    void attach(Transformer& t) {
        const Config& c = t.config;
        const TransformerWeights& w = t.weights;
        CudaDims dims = {c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len};
        CudaHostWeights hw = {w.token_embedding_table, w.rms_att_weight, w.rms_ffn_weight, w.wq,
                              w.wk, w.wv, w.wo, w.w1, w.w2, w.w3, w.rms_final_weight, w.wcls};
        model_ = cuda_model_create(&dims, &hw, t.state.logits);
    }

    float* forward(Transformer& t, int token, int pos, Profile*) {
        cuda_model_forward(model_, token, pos);
        return t.state.logits;
    }

private:
    CudaModel* model_ = nullptr;
};

}  // namespace llama

int main(int argc, char** argv) {
    return llama::run_main<llama::CudaBackend>(argc, argv, "cuda");
}
