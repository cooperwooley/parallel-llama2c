// CUDA implementation of the LLaMA-2 decode step: weights, activations and the
// KV cache live on the device, and one token is a single chain of kernels
// (replayed as a CUDA graph) followed by one device-to-host copy of the logits.
//
// Derived from the llama2.c forward pass (MIT License, Copyright (c) 2023
// Andrej Karpathy). Same operations and formulas as forward() in common.h; only
// the summation order differs (warp-parallel dot products), so logits agree with
// the CPU backends up to rounding error.
//
// The token and position are read from a small device buffer instead of being
// kernel arguments, so the captured graph is identical for every token.
//
// Set LLAMA_CUDA_NO_GRAPH=1 to launch the kernels one by one instead.
#include "cuda_kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err_), #call);                                 \
            exit(EXIT_FAILURE);                                                       \
        }                                                                             \
    } while (0)

namespace {

constexpr int kWarp = 32;
constexpr int kMatmulRowsPerBlock = 4;  // one warp per output row
constexpr int kNormThreads = 256;
constexpr int kAttnThreads = 256;
constexpr int kEltThreads = 256;

// ----------------------------------------------------------------------------
// Device helpers

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = kWarp / 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = kWarp / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Block-wide reductions; every thread gets the result. `scratch` holds one float
// per warp plus one for the broadcast, and may be reused after a __syncthreads().
template <bool kMax>
__device__ float block_reduce(float v, float* scratch) {
    v = kMax ? warp_max(v) : warp_sum(v);
    int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    int nwarps = (blockDim.x + kWarp - 1) / kWarp;
    __syncthreads();  // scratch may still be read by a previous reduction
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float r = lane < nwarps ? scratch[lane] : (kMax ? -INFINITY : 0.0f);
        r = kMax ? warp_max(r) : warp_sum(r);
        if (lane == 0) scratch[kWarp] = r;
    }
    __syncthreads();
    return scratch[kWarp];
}

// Partial dot product of w[0..n) and x[0..n) for lane `lane` of a warp (not yet
// reduced across the warp). float4 loads when n % 4 == 0: device buffers are
// 256-byte aligned and rows are n floats long, so every row start is 16-byte aligned.
__device__ __forceinline__ float row_dot(const float* __restrict__ w, const float* __restrict__ x,
                                         int n, int lane) {
    float acc = 0.0f;
    if ((n & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int n4 = n >> 2;
#pragma unroll 4
        for (int j = lane; j < n4; j += kWarp) {
            float4 a = __ldg(w4 + j);
            float4 b = __ldg(x4 + j);
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int j = lane; j < n; j += kWarp) acc += w[j] * x[j];
    }
    return acc;
}

// ----------------------------------------------------------------------------
// Kernels

// x = token_embedding_table[token]; args = {token, pos}
__global__ void embed_kernel(float* __restrict__ x, const float* __restrict__ table,
                             const int* __restrict__ args, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] = table[(size_t)args[0] * dim + i];
}

// o = weight * (x / rms(x)); one block, o may alias x.
__global__ void rmsnorm_kernel(float* o, const float* x, const float* __restrict__ weight, int size) {
    __shared__ float scratch[kWarp + 1];
    float ss = 0.0f;
    for (int j = threadIdx.x; j < size; j += blockDim.x) ss += x[j] * x[j];
    ss = block_reduce<false>(ss, scratch);
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = threadIdx.x; j < size; j += blockDim.x) o[j] = weight[j] * (ss * x[j]);
}

// out (d,) = W (d,n) @ x (n,), one warp per row. With kAccumulate the result is
// added to out, which fuses the residual connection. out must not alias x.
template <bool kAccumulate>
__global__ void matmul_kernel(float* __restrict__ out, const float* __restrict__ x,
                              const float* __restrict__ w, int n, int d) {
    int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    int lane = threadIdx.x % kWarp;
    if (row >= d) return;  // the whole warp leaves together
    float acc = warp_sum(row_dot(w + (size_t)row * n, x, n, lane));
    if (lane == 0) out[row] = kAccumulate ? out[row] + acc : acc;
}

// The q, k and v projections in one launch: out = [q (dim) | k (kv_dim) | v (kv_dim)].
__global__ void matmul_qkv_kernel(float* __restrict__ out, const float* __restrict__ x,
                                  const float* __restrict__ wq, const float* __restrict__ wk,
                                  const float* __restrict__ wv, int n, int dim, int kv_dim) {
    int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    int lane = threadIdx.x % kWarp;
    if (row >= dim + 2 * kv_dim) return;
    const float* w = row < dim            ? wq + (size_t)row * n
                     : row < dim + kv_dim ? wk + (size_t)(row - dim) * n
                                          : wv + (size_t)(row - dim - kv_dim) * n;
    float acc = warp_sum(row_dot(w, x, n, lane));
    if (lane == 0) out[row] = acc;
}

// hb = silu(W1 @ x) * (W3 @ x): both matmuls of the FFN and SwiGLU in one pass.
__global__ void matmul_swiglu_kernel(float* __restrict__ hb, const float* __restrict__ x,
                                     const float* __restrict__ w1, const float* __restrict__ w3,
                                     int n, int d) {
    int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    int lane = threadIdx.x % kWarp;
    if (row >= d) return;
    float a = warp_sum(row_dot(w1 + (size_t)row * n, x, n, lane));
    float b = warp_sum(row_dot(w3 + (size_t)row * n, x, n, lane));
    if (lane == 0) {
        a *= (1.0f / (1.0f + expf(-a)));  // silu(a) = a * sigmoid(a)
        hb[row] = a * b;
    }
}

// RoPE on q (in place) and on this position's k, which is stored together with v
// into the KV cache (layer-offset pointers). One thread per (even, odd) pair.
__global__ void rope_kernel(float* __restrict__ q, const float* __restrict__ k,
                            const float* __restrict__ v, float* __restrict__ key_cache,
                            float* __restrict__ value_cache, const int* __restrict__ args, int dim,
                            int kv_dim, int head_size) {
    int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= dim) return;
    int pos = args[1];
    int head_dim = i % head_size;
    float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
    float val = pos * freq;
    float fcr = cosf(val);
    float fci = sinf(val);
    float q0 = q[i], q1 = q[i + 1];
    q[i] = q0 * fcr - q1 * fci;
    q[i + 1] = q0 * fci + q1 * fcr;
    if (i < kv_dim) {  // k and v have kv_dim entries
        size_t at = (size_t)pos * kv_dim + i;
        float k0 = k[i], k1 = k[i + 1];
        key_cache[at] = k0 * fcr - k1 * fci;
        key_cache[at + 1] = k0 * fci + k1 * fcr;
        value_cache[at] = v[i];
        value_cache[at + 1] = v[i + 1];
    }
}

// Multi-head attention, one block per query head. Dynamic shared memory holds the
// scores (seq_len floats, rounded up to 4), the head's query (head_size) and partial sums for the
// value reduction (blockDim.x floats). key_cache/value_cache point at the layer.
__global__ void attention_kernel(float* __restrict__ out, const float* __restrict__ q,
                                 const float* __restrict__ key_cache,
                                 const float* __restrict__ value_cache,
                                 const int* __restrict__ args, int head_size, int kv_dim,
                                 int kv_mul, int seq_len) {
    extern __shared__ __align__(16) float smem[];
    __shared__ float scratch[kWarp + 1];
    float* att = smem;
    float* qs = att + ((seq_len + 3) & ~3);  // 16-byte aligned for float4
    float* part = qs + head_size;

    const int h = blockIdx.x;
    const int pos = args[1];
    const int tid = threadIdx.x;
    const size_t head_off = (size_t)(h / kv_mul) * head_size;

    for (int i = tid; i < head_size; i += blockDim.x) qs[i] = q[h * head_size + i];
    __syncthreads();

    // scores: one thread per cached position, each walking its own key row (rows
    // are kv_dim apart, but every thread uses all sectors it touches)
    const float inv_scale = 1.0f / sqrtf((float)head_size);
    for (int t = tid; t <= pos; t += blockDim.x) {
        const float* k = key_cache + (size_t)t * kv_dim + head_off;
        float s = 0.0f;
        if ((head_size & 3) == 0 && (kv_dim & 3) == 0) {
            const float4* k4 = reinterpret_cast<const float4*>(k);
            const float4* q4 = reinterpret_cast<const float4*>(qs);
#pragma unroll 4
            for (int i = 0; i < head_size / 4; i++) {
                float4 a = k4[i], b = q4[i];
                s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int i = 0; i < head_size; i++) s += qs[i] * k[i];
        }
        att[t] = s * inv_scale;
    }
    __syncthreads();

    // softmax over att[0..pos]
    float m = -INFINITY;
    for (int t = tid; t <= pos; t += blockDim.x) m = fmaxf(m, att[t]);
    m = block_reduce<true>(m, scratch);
    float sum = 0.0f;
    for (int t = tid; t <= pos; t += blockDim.x) {
        float e = expf(att[t] - m);
        att[t] = e;
        sum += e;
    }
    sum = block_reduce<false>(sum, scratch);
    for (int t = tid; t <= pos; t += blockDim.x) att[t] /= sum;
    __syncthreads();

    // weighted sum of values. With head_size < blockDim, several thread groups
    // split the positions and their partial sums are combined below.
    const int groups = blockDim.x >= head_size ? blockDim.x / head_size : 1;
    const int stride = groups > 1 ? head_size : blockDim.x;
    const int g = tid / stride;
    if (g < groups) {
        for (int i = tid % stride; i < head_size; i += stride) {
            float acc = 0.0f;
#pragma unroll 4
            for (int t = g; t <= pos; t += groups) {
                acc += att[t] * value_cache[(size_t)t * kv_dim + head_off + i];
            }
            if (groups > 1) part[g * head_size + i] = acc;
            else out[h * head_size + i] = acc;
        }
    }
    if (groups > 1) {
        __syncthreads();
        for (int i = tid; i < head_size; i += blockDim.x) {
            float acc = 0.0f;
            for (int gg = 0; gg < groups; gg++) acc += part[gg * head_size + i];
            out[h * head_size + i] = acc;
        }
    }
}

// ----------------------------------------------------------------------------
// Model

struct DeviceWeights {
    float *emb, *rms_att, *rms_ffn, *wq, *wk, *wv, *wo, *w1, *w2, *w3, *rms_final, *wcls;
};

struct DeviceState {
    float *x, *xb, *qkv, *hb, *logits, *key_cache, *value_cache;
    int* args;  // {token, pos}
};

}  // namespace

struct CudaModel {
    CudaDims p;
    int kv_dim, head_size, kv_mul;
    DeviceWeights w;
    DeviceState s;
    bool shared_cls;
    float* host_logits;
    bool logits_pinned;
    int* host_args;  // pinned staging for {token, pos}
    cudaStream_t stream;
    bool use_graph;
    cudaGraphExec_t graph_exec;
    size_t attn_smem;
};

namespace {

float* device_copy(const float* host, size_t count) {
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, host, count * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

float* device_zeros(size_t count) {
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, count * sizeof(float)));
    CUDA_CHECK(cudaMemset(d, 0, count * sizeof(float)));
    return d;
}

int blocks_for(int n, int per_block) { return (n + per_block - 1) / per_block; }

template <bool kAccumulate>
void matmul(cudaStream_t stream, float* out, const float* x, const float* w, int n, int d) {
    matmul_kernel<kAccumulate>
        <<<blocks_for(d, kMatmulRowsPerBlock), kMatmulRowsPerBlock * kWarp, 0, stream>>>(out, x, w, n, d);
    CUDA_CHECK(cudaGetLastError());
}

// Queues the whole decode step; token and position come from s.args.
void enqueue_forward(CudaModel* m) {
    const CudaDims& p = m->p;
    const DeviceWeights& w = m->w;
    const DeviceState& s = m->s;
    cudaStream_t st = m->stream;
    const size_t dim = p.dim, hidden = p.hidden_dim, kv_dim = m->kv_dim;

    embed_kernel<<<blocks_for(p.dim, kEltThreads), kEltThreads, 0, st>>>(s.x, w.emb, s.args, p.dim);
    CUDA_CHECK(cudaGetLastError());

    for (size_t l = 0; l < (size_t)p.n_layers; l++) {
        float* kc = s.key_cache + l * p.seq_len * kv_dim;
        float* vc = s.value_cache + l * p.seq_len * kv_dim;

        rmsnorm_kernel<<<1, kNormThreads, 0, st>>>(s.xb, s.x, w.rms_att + l * dim, p.dim);
        CUDA_CHECK(cudaGetLastError());
        float* q = s.qkv;
        matmul_qkv_kernel<<<blocks_for(p.dim + 2 * m->kv_dim, kMatmulRowsPerBlock),
                            kMatmulRowsPerBlock * kWarp, 0, st>>>(
            s.qkv, s.xb, w.wq + l * dim * dim, w.wk + l * dim * kv_dim, w.wv + l * dim * kv_dim, p.dim,
            p.dim, m->kv_dim);
        CUDA_CHECK(cudaGetLastError());

        rope_kernel<<<blocks_for(p.dim / 2, kEltThreads), kEltThreads, 0, st>>>(
            q, q + p.dim, q + p.dim + m->kv_dim, kc, vc, s.args, p.dim, m->kv_dim, m->head_size);
        CUDA_CHECK(cudaGetLastError());

        attention_kernel<<<p.n_heads, kAttnThreads, m->attn_smem, st>>>(
            s.xb, q, kc, vc, s.args, m->head_size, m->kv_dim, m->kv_mul, p.seq_len);
        CUDA_CHECK(cudaGetLastError());

        matmul<true>(st, s.x, s.xb, w.wo + l * dim * dim, p.dim, p.dim);  // x += wo @ xb

        rmsnorm_kernel<<<1, kNormThreads, 0, st>>>(s.xb, s.x, w.rms_ffn + l * dim, p.dim);
        CUDA_CHECK(cudaGetLastError());
        matmul_swiglu_kernel<<<blocks_for(p.hidden_dim, kMatmulRowsPerBlock), kMatmulRowsPerBlock * kWarp,
                               0, st>>>(s.hb, s.xb, w.w1 + l * dim * hidden, w.w3 + l * dim * hidden,
                                        p.dim, p.hidden_dim);
        CUDA_CHECK(cudaGetLastError());
        matmul<true>(st, s.x, s.hb, w.w2 + l * dim * hidden, p.hidden_dim, p.dim);  // x += w2 @ hb
    }

    rmsnorm_kernel<<<1, kNormThreads, 0, st>>>(s.x, s.x, w.rms_final, p.dim);
    CUDA_CHECK(cudaGetLastError());
    matmul<false>(st, s.logits, s.x, w.wcls, p.dim, p.vocab_size);
}

void capture_graph(CudaModel* m) {
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal));
    enqueue_forward(m);
    CUDA_CHECK(cudaStreamEndCapture(m->stream, &graph));
#if CUDART_VERSION >= 12000
    CUDA_CHECK(cudaGraphInstantiate(&m->graph_exec, graph, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&m->graph_exec, graph, nullptr, nullptr, 0));
#endif
    CUDA_CHECK(cudaGraphDestroy(graph));
}

}  // namespace

CudaModel* cuda_model_create(const CudaDims* dims, const CudaHostWeights* hw, float* host_logits) {
    CudaModel* m = new CudaModel();
    m->p = *dims;
    const CudaDims& p = m->p;
    m->head_size = p.dim / p.n_heads;
    m->kv_dim = p.dim * p.n_kv_heads / p.n_heads;
    m->kv_mul = p.n_heads / p.n_kv_heads;
    m->host_logits = host_logits;

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    fprintf(stderr, "cuda device: %s (sm_%d%d, %.1f GiB)\n", prop.name, prop.major, prop.minor,
            prop.totalGlobalMem / 1073741824.0);

    m->attn_smem = ((size_t)((p.seq_len + 3) & ~3) + m->head_size + kAttnThreads) * sizeof(float);
    if (m->attn_smem > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)m->attn_smem));
    }

    // Weights: one device buffer per tensor, copied once. The mmapped host data
    // is misaligned by the checkpoint header; cudaMalloc returns 256-byte aligned memory.
    const size_t L = p.n_layers, dim = p.dim, hidden = p.hidden_dim, kv_dim = m->kv_dim;
    DeviceWeights& w = m->w;
    w.emb = device_copy(hw->token_embedding_table, (size_t)p.vocab_size * dim);
    w.rms_att = device_copy(hw->rms_att_weight, L * dim);
    w.rms_ffn = device_copy(hw->rms_ffn_weight, L * dim);
    w.wq = device_copy(hw->wq, L * dim * dim);
    w.wk = device_copy(hw->wk, L * dim * kv_dim);
    w.wv = device_copy(hw->wv, L * dim * kv_dim);
    w.wo = device_copy(hw->wo, L * dim * dim);
    w.w1 = device_copy(hw->w1, L * dim * hidden);
    w.w2 = device_copy(hw->w2, L * hidden * dim);
    w.w3 = device_copy(hw->w3, L * dim * hidden);
    w.rms_final = device_copy(hw->rms_final_weight, dim);
    m->shared_cls = hw->wcls == hw->token_embedding_table;
    w.wcls = m->shared_cls ? w.emb : device_copy(hw->wcls, (size_t)p.vocab_size * dim);

    DeviceState& s = m->s;
    s.x = device_zeros(dim);
    s.xb = device_zeros(dim);
    s.qkv = device_zeros(dim + 2 * kv_dim);
    s.hb = device_zeros(hidden);
    s.logits = device_zeros(p.vocab_size);
    s.key_cache = device_zeros(L * p.seq_len * kv_dim);
    s.value_cache = device_zeros(L * p.seq_len * kv_dim);
    CUDA_CHECK(cudaMalloc(&s.args, 2 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&m->host_args, 2 * sizeof(int)));

    // Pin the caller's logits buffer so the per-token copy is a direct DMA. Not
    // fatal if it fails: the copy then goes through the driver's staging buffer.
    m->logits_pinned = cudaHostRegister(host_logits, (size_t)p.vocab_size * sizeof(float),
                                        cudaHostRegisterDefault) == cudaSuccess;
    if (!m->logits_pinned) (void)cudaGetLastError();

    CUDA_CHECK(cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking));
    const char* no_graph = getenv("LLAMA_CUDA_NO_GRAPH");
    m->use_graph = !(no_graph && no_graph[0] == '1');
    m->graph_exec = nullptr;
    CUDA_CHECK(cudaDeviceSynchronize());  // weight uploads done before the first token
    return m;
}

void cuda_model_forward(CudaModel* m, int token, int pos) {
    m->host_args[0] = token;
    m->host_args[1] = pos;
    CUDA_CHECK(cudaMemcpyAsync(m->s.args, m->host_args, 2 * sizeof(int), cudaMemcpyHostToDevice, m->stream));
    if (m->use_graph) {
        if (!m->graph_exec) capture_graph(m);
        CUDA_CHECK(cudaGraphLaunch(m->graph_exec, m->stream));
    } else {
        enqueue_forward(m);
    }
    CUDA_CHECK(cudaMemcpyAsync(m->host_logits, m->s.logits, (size_t)m->p.vocab_size * sizeof(float),
                               cudaMemcpyDeviceToHost, m->stream));
    CUDA_CHECK(cudaStreamSynchronize(m->stream));
}

void cuda_model_destroy(CudaModel* m) {
    if (!m) return;
    CUDA_CHECK(cudaDeviceSynchronize());
    if (m->graph_exec) CUDA_CHECK(cudaGraphExecDestroy(m->graph_exec));
    CUDA_CHECK(cudaStreamDestroy(m->stream));
    if (m->logits_pinned) CUDA_CHECK(cudaHostUnregister(m->host_logits));
    CUDA_CHECK(cudaFreeHost(m->host_args));
    CUDA_CHECK(cudaFree(m->s.args));
    for (float* buf : {m->s.x, m->s.xb, m->s.qkv, m->s.hb, m->s.logits, m->s.key_cache,
                       m->s.value_cache, m->w.emb, m->w.rms_att, m->w.rms_ffn, m->w.wq, m->w.wk, m->w.wv,
                       m->w.wo, m->w.w1, m->w.w2, m->w.w3, m->w.rms_final}) {
        CUDA_CHECK(cudaFree(buf));
    }
    if (!m->shared_cls) CUDA_CHECK(cudaFree(m->w.wcls));
    delete m;
}
