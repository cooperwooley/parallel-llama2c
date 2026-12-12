// C-style interface to the CUDA decode step (cuda_kernels.cu).
//
// Derived from the llama2.c forward pass (MIT License, Copyright (c) 2023
// Andrej Karpathy). The interface deliberately uses no CUDA types, so the C++
// host code (llama_cuda.cpp) is compiled by the ordinary host compiler and only
// the .cu file needs nvcc.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CudaModel CudaModel;

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} CudaDims;

// Host pointers into the checkpoint, laid out as in llama2.c (see common.h).
typedef struct {
    const float* token_embedding_table;
    const float* rms_att_weight;
    const float* rms_ffn_weight;
    const float* wq;
    const float* wk;
    const float* wv;
    const float* wo;
    const float* w1;
    const float* w2;
    const float* w3;
    const float* rms_final_weight;
    const float* wcls;  // may equal token_embedding_table (shared classifier)
} CudaHostWeights;

// Selects the device, prints its name to stderr, and copies every weight tensor
// to its own device buffer once. host_logits (vocab_size floats) receives the
// logits of every cuda_model_forward call. Exits with a message on any error.
CudaModel* cuda_model_create(const CudaDims* dims, const CudaHostWeights* weights,
                             float* host_logits);

// One decode step for `token` at position `pos`; the logits are in host_logits
// when it returns (the copy is synchronous, so the GPU work has finished).
void cuda_model_forward(CudaModel* m, int token, int pos);

void cuda_model_destroy(CudaModel* m);

#ifdef __cplusplus
}
#endif
