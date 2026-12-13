// Shared code for all LLaMA-2 inference backends.
//
// Ported from llama2.c run.c (MIT License, Copyright (c) 2023 Andrej Karpathy).
//
// Everything that does not depend on how the work is parallelised lives here:
// checkpoint loading, tokenizer, sampler, the transformer forward pass, the
// scalar kernels and the command-line driver. A backend only supplies the two
// parallelisable operations (matmul and multi-head attention); see
// llama_seq.cpp for the minimal example.
//
// Numerics are kept identical to run.c (same loop order, same float ops), so
// greedy output of every backend is bit-for-bit comparable.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "numa.h"

namespace llama {

[[noreturn]] inline void die(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(EXIT_FAILURE);
}

// Static partition of [0, n) into `parts` contiguous blocks; block `idx` is
// [begin, end). Block sizes differ by at most one.
//
// Granularity is deliberately single rows/heads, not cache-line multiples:
// every output element is written exactly once, after an n-element dot
// product, so two threads sharing a cache line at a block boundary costs one
// extra line transfer per boundary, which is negligible. Rounding blocks up to
// 16 floats (64 bytes) would instead leave some threads with up to 33% more
// work on the small dim=288 matrices and hurt load balance far more.
inline void split_range(int n, int parts, int idx, int& begin, int& end) {
    begin = static_cast<int>(static_cast<long long>(n) * idx / parts);
    end = static_cast<int>(static_cast<long long>(n) * (idx + 1) / parts);
}

// ----------------------------------------------------------------------------
// Transformer model

struct Config {
    int dim;         // transformer dimension
    int hidden_dim;  // for ffn layers
    int n_layers;    // number of layers
    int n_heads;     // number of query heads
    int n_kv_heads;  // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size;  // vocabulary size, usually 256 (byte-level)
    int seq_len;     // max sequence length
};

struct TransformerWeights {
    const float* token_embedding_table;  // (vocab_size, dim)
    const float* rms_att_weight;         // (layer, dim)
    const float* rms_ffn_weight;         // (layer, dim)
    // matmul weights; note dim == n_heads * head_size
    const float* wq;  // (layer, dim, n_heads * head_size)
    const float* wk;  // (layer, dim, n_kv_heads * head_size)
    const float* wv;  // (layer, dim, n_kv_heads * head_size)
    const float* wo;  // (layer, n_heads * head_size, dim)
    // ffn weights
    const float* w1;  // (layer, hidden_dim, dim)
    const float* w2;  // (layer, dim, hidden_dim)
    const float* w3;  // (layer, hidden_dim, dim)
    const float* rms_final_weight;  // (dim,)
    const float* wcls;              // classifier weights for the logits
};

// Activation buffers and the KV cache. All 64-byte aligned (cache line, and
// enough for AVX-512 loads) and zero-initialised.
struct RunState {
    float* x;       // activation at current time stamp (dim,)
    float* xb;      // same, but inside a residual branch (dim,)
    float* xb2;     // an additional buffer just for convenience (dim,)
    float* hb;      // buffer for hidden dimension in the ffn (hidden_dim,)
    float* hb2;     // buffer for hidden dimension in the ffn (hidden_dim,)
    float* q;       // query (dim,)
    float* att;     // scores/attention values (n_heads, seq_len)
    float* logits;  // output logits (vocab_size,)
    float* key_cache;    // (layer, seq_len, kv_dim)
    float* value_cache;  // (layer, seq_len, kv_dim)
};

inline float* alloc_floats(size_t n) {
    size_t bytes = std::max<size_t>((n * sizeof(float) + 63) & ~size_t(63), 64);
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes) != 0) die("malloc failed!");
    memset(p, 0, bytes);
    return static_cast<float*>(p);
}

inline void malloc_run_state(RunState& s, const Config& p) {
    size_t kv_dim = (size_t)p.dim * p.n_kv_heads / p.n_heads;
    size_t cache = (size_t)p.n_layers * p.seq_len * kv_dim;
    s.x = alloc_floats(p.dim);
    s.xb = alloc_floats(p.dim);
    s.xb2 = alloc_floats(p.dim);
    s.hb = alloc_floats(p.hidden_dim);
    s.hb2 = alloc_floats(p.hidden_dim);
    s.q = alloc_floats(p.dim);
    s.att = alloc_floats((size_t)p.n_heads * p.seq_len);
    s.logits = alloc_floats(p.vocab_size);
    s.key_cache = alloc_floats(cache);
    s.value_cache = alloc_floats(cache);
}

inline void free_run_state(RunState& s) {
    for (float* buf : {s.x, s.xb, s.xb2, s.hb, s.hb2, s.q, s.att, s.logits, s.key_cache,
                       s.value_cache}) {
        free(buf);
    }
}

inline void memory_map_weights(TransformerWeights& w, const Config& p, const float* ptr,
                               bool shared_weights) {
    int head_size = p.dim / p.n_heads;
    // 64-bit arithmetic so the parameter counts of large models do not overflow
    unsigned long long n_layers = p.n_layers;
    w.token_embedding_table = ptr;
    ptr += (size_t)p.vocab_size * p.dim;
    w.rms_att_weight = ptr;
    ptr += n_layers * p.dim;
    w.wq = ptr;
    ptr += n_layers * p.dim * (p.n_heads * head_size);
    w.wk = ptr;
    ptr += n_layers * p.dim * (p.n_kv_heads * head_size);
    w.wv = ptr;
    ptr += n_layers * p.dim * (p.n_kv_heads * head_size);
    w.wo = ptr;
    ptr += n_layers * (p.n_heads * head_size) * p.dim;
    w.rms_ffn_weight = ptr;
    ptr += n_layers * p.dim;
    w.w1 = ptr;
    ptr += n_layers * p.dim * p.hidden_dim;
    w.w2 = ptr;
    ptr += n_layers * p.hidden_dim * p.dim;
    w.w3 = ptr;
    ptr += n_layers * p.dim * p.hidden_dim;
    w.rms_final_weight = ptr;
    ptr += p.dim;
    ptr += p.seq_len * head_size / 2;  // skip the legacy RoPE tables (real part)
    ptr += p.seq_len * head_size / 2;  // ... and imaginary part
    w.wcls = shared_weights ? w.token_embedding_table : ptr;
}

// A llama2.c checkpoint, memory-mapped read-only. place_weights() can later
// re-point `weights` at a private copy in anonymous memory (`placed`).
struct Transformer {
    Config config;
    TransformerWeights weights;
    RunState state;
    int fd = -1;
    float* data = nullptr;
    size_t file_size = 0;
    bool shared_weights = false;  // classifier shares the token embedding table
    void* placed = nullptr;       // same layout as the file, file_size bytes; owned

    explicit Transformer(const char* checkpoint) {
        FILE* file = fopen(checkpoint, "rb");
        if (!file) die("Couldn't open file %s", checkpoint);
        if (fread(&config, sizeof(Config), 1, file) != 1) die("Couldn't read config of %s", checkpoint);
        // a negative vocab size signals unshared classifier weights
        shared_weights = config.vocab_size > 0;
        config.vocab_size = abs(config.vocab_size);
        fseek(file, 0, SEEK_END);
        file_size = ftell(file);
        fclose(file);

        fd = open(checkpoint, O_RDONLY);
        if (fd == -1) die("open failed!");
        void* map = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) die("mmap failed!");
        data = static_cast<float*>(map);
        memory_map_weights(weights, config, data + sizeof(Config) / sizeof(float), shared_weights);
        malloc_run_state(state, config);
    }
    Transformer(const Transformer&) = delete;
    Transformer& operator=(const Transformer&) = delete;

    // The memory the weights currently live in: the file mapping or the placed copy.
    const void* weights_region() const { return placed ? placed : data; }
    ~Transformer() {
        if (placed) munmap(placed, file_size);
        munmap(data, file_size);
        close(fd);
        free_run_state(state);
    }
};

// ----------------------------------------------------------------------------
// Neural net blocks

inline void rmsnorm(float* o, const float* x, const float* weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

inline void softmax(float* x, int size) {
    float max_val = x[0];  // subtract the max for numerical stability
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

// Rows [row_begin, row_end) of W (d,n) @ x (n,) -> xout (d,). Rows are
// independent, so a parallel backend just hands each worker a row range.
inline void matmul_rows(float* xout, const float* x, const float* w, int n, int row_begin,
                        int row_end) {
    for (int i = row_begin; i < row_end; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

// Attention for head h of the current layer: scores against the cached keys of
// positions 0..pos, softmax, then the weighted sum of cached values into s.xb.
// Heads touch disjoint slices of s.att and s.xb, so they can run concurrently.
inline void attention_head(RunState& s, const Config& p, int loff, int pos, int h) {
    int kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
    int kv_mul = p.n_heads / p.n_kv_heads;  // kv sharing factor of multiquery
    int head_size = p.dim / p.n_heads;

    const float* q = s.q + h * head_size;
    float* att = s.att + h * p.seq_len;
    for (int t = 0; t <= pos; t++) {
        const float* k = s.key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        float score = 0.0f;
        for (int i = 0; i < head_size; i++) {
            score += q[i] * k[i];
        }
        score /= sqrtf(head_size);
        att[t] = score;
    }

    softmax(att, pos + 1);

    float* xb = s.xb + h * head_size;
    memset(xb, 0, head_size * sizeof(float));
    for (int t = 0; t <= pos; t++) {
        const float* v = s.value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        float a = att[t];
        for (int i = 0; i < head_size; i++) {
            xb[i] += a * v[i];
        }
    }
}

// ----------------------------------------------------------------------------
// Profiling

// Wall-clock split of the decode loop: the parallelisable parts (matmul,
// attention) versus everything else (serial = total - matmul - attn), which
// includes RMSNorm, RoPE, residuals, SwiGLU and sampling.
struct Profile {
    double matmul_s = 0.0;
    double attn_s = 0.0;
    double total_s = 0.0;
    long steps = 0;
};

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Runs f, adding its wall time to *acc; with acc == nullptr it is a plain call.
template <class F>
inline void timed(double* acc, F&& f) {
    if (!acc) {
        f();
        return;
    }
    auto t0 = Clock::now();
    f();
    *acc += seconds_since(t0);
}

// ----------------------------------------------------------------------------
// Forward pass

// Backend interface:
//   void be.matmul(float* xout, const float* x, const float* w, int n, int d);
//   void be.attention(RunState& s, const Config& p, int loff, int pos);
// Matmul computes W (d,n) @ x (n,) -> xout (d,); attention fills s.xb for all
// heads of the layer whose KV-cache offset is loff.
template <class Backend>
float* forward_host(Transformer& t, Backend& be, int token, int pos, Profile* prof) {
    const Config& p = t.config;
    const TransformerWeights& w = t.weights;
    RunState& s = t.state;
    float* x = s.x;
    int dim = p.dim;
    int kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
    int hidden_dim = p.hidden_dim;
    int head_size = dim / p.n_heads;

    double* matmul_acc = prof ? &prof->matmul_s : nullptr;
    double* attn_acc = prof ? &prof->attn_s : nullptr;

    auto matmul = [&](float* xout, const float* in, const float* weight, int n, int d) {
        timed(matmul_acc, [&] { be.matmul(xout, in, weight, n, d); });
    };

    // copy the token embedding into x
    memcpy(x, w.token_embedding_table + (size_t)token * dim, dim * sizeof(*x));

    for (unsigned long long l = 0; l < (unsigned long long)p.n_layers; l++) {
        rmsnorm(s.xb, x, w.rms_att_weight + l * dim, dim);

        // key and value of this position are written straight into the kv cache
        int loff = l * p.seq_len * kv_dim;  // kv cache layer offset for convenience
        float* k = s.key_cache + loff + pos * kv_dim;
        float* v = s.value_cache + loff + pos * kv_dim;

        matmul(s.q, s.xb, w.wq + l * dim * dim, dim, dim);
        matmul(k, s.xb, w.wk + l * dim * kv_dim, dim, kv_dim);
        matmul(v, s.xb, w.wv + l * dim * kv_dim, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;  // 2 = rotate q and k, 1 = q only
            for (int r = 0; r < rotn; r++) {
                float* vec = r == 0 ? s.q : k;
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        timed(attn_acc, [&] { be.attention(s, p, loff, pos); });

        matmul(s.xb2, s.xb, w.wo + l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) {
            x[i] += s.xb2[i];
        }

        // ffn: w2(silu(w1(x)) * w3(x))
        rmsnorm(s.xb, x, w.rms_ffn_weight + l * dim, dim);
        matmul(s.hb, s.xb, w.w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s.hb2, s.xb, w.w3 + l * dim * hidden_dim, dim, hidden_dim);

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s.hb[i];
            val *= (1.0f / (1.0f + expf(-val)));  // silu(x) = x * sigmoid(x)
            val *= s.hb2[i];
            s.hb[i] = val;
        }

        matmul(s.xb, s.hb, w.w2 + l * dim * hidden_dim, hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            x[i] += s.xb[i];
        }
    }

    rmsnorm(x, x, w.rms_final_weight, dim);
    matmul(s.logits, x, w.wcls, p.dim, p.vocab_size);
    return s.logits;
}

// A backend that runs the whole decode step itself (e.g. on a GPU) instead of
// supplying matmul()/attention() provides
//   float* be.forward(Transformer& t, int token, int pos, Profile* prof);  // logits
//   void be.attach(Transformer& t);  // called once by run_main before any forward()
template <class Backend, class = void>
struct has_device_forward : std::false_type {};
template <class Backend>
struct has_device_forward<Backend, std::void_t<decltype(std::declval<Backend&>().forward(
                                       std::declval<Transformer&>(), 0, 0, (Profile*)nullptr))>>
    : std::true_type {};

template <class Backend>
float* forward(Transformer& t, Backend& be, int token, int pos, Profile* prof) {
    if constexpr (has_device_forward<Backend>::value) {
        return be.forward(t, token, pos, prof);
    } else {
        return forward_host(t, be, token, pos, prof);
    }
}

// ----------------------------------------------------------------------------
// Byte Pair Encoding (BPE) tokenizer

struct TokenIndex {
    const char* str;
    int id;
};

inline int compare_tokens(const void* a, const void* b) {
    return strcmp(static_cast<const TokenIndex*>(a)->str, static_cast<const TokenIndex*>(b)->str);
}

class Tokenizer {
public:
    Tokenizer(const char* path, int vocab_size) : vocab_(vocab_size), scores_(vocab_size) {
        for (int i = 0; i < 256; i++) {
            byte_pieces_[i * 2] = (unsigned char)i;
            byte_pieces_[i * 2 + 1] = '\0';
        }
        FILE* file = fopen(path, "rb");
        if (!file) die("couldn't load %s", path);
        if (fread(&max_token_length_, sizeof(int), 1, file) != 1) die("failed read");
        for (int i = 0; i < vocab_size; i++) {
            int len;
            if (fread(&scores_[i], sizeof(float), 1, file) != 1) die("failed read");
            if (fread(&len, sizeof(int), 1, file) != 1) die("failed read");
            vocab_[i].resize(len);
            if (len > 0 && fread(&vocab_[i][0], len, 1, file) != 1) die("failed read");
        }
        fclose(file);

        sorted_.resize(vocab_size);
        for (int i = 0; i < vocab_size; i++) {
            sorted_[i] = {vocab_[i].c_str(), i};
        }
        qsort(sorted_.data(), sorted_.size(), sizeof(TokenIndex), compare_tokens);
    }

    const char* decode(int prev_token, int token) const {
        const char* piece = vocab_[token].c_str();
        // following BOS (1), the sentencepiece decoder strips leading whitespace
        if (prev_token == 1 && piece[0] == ' ') piece++;
        // raw byte tokens look like '<0x01>'; return the actual byte
        unsigned char byte_val;
        if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
            piece = reinterpret_cast<const char*>(byte_pieces_) + byte_val * 2;
        }
        return piece;
    }

    // Encodes text; bos/eos prepend token 1 / append token 2.
    std::vector<int> encode(const char* text, bool bos, bool eos) const {
        std::vector<int> tokens;
        // *2 for concat, +1 for null terminator, +2 for UTF-8 (in case max_token_length is 1)
        std::vector<char> str_buffer(max_token_length_ * 2 + 1 + 2);
        size_t str_len = 0;

        if (bos) tokens.push_back(1);

        // sentencepiece adds a dummy prefix space, but only for non-empty text
        if (text[0] != '\0') tokens.push_back(lookup(" "));

        // Split into UTF-8 code points and look each one up in the vocab.
        for (const char* c = text; *c != '\0'; c++) {
            // a byte that is not a continuation byte (10xxxxxx) starts a new code point
            if ((*c & 0xC0) != 0x80) str_len = 0;
            str_buffer[str_len++] = *c;
            str_buffer[str_len] = '\0';

            // keep appending while continuation bytes follow (at most 4 bytes in total)
            if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;

            int id = lookup(str_buffer.data());
            if (id != -1) {
                tokens.push_back(id);
            } else {
                // byte fallback: the first 3 vocab entries are <unk>, <s>, </s>, so raw
                // bytes start at index 3
                for (size_t i = 0; i < str_len; i++) {
                    tokens.push_back((unsigned char)str_buffer[i] + 3);
                }
            }
            str_len = 0;  // protect against a sequence of stray UTF-8 continuation bytes
        }

        // repeatedly merge the best-scoring consecutive pair present in the vocab
        while (true) {
            float best_score = -1e10;
            int best_id = -1;
            int best_idx = -1;
            for (int i = 0; i < (int)tokens.size() - 1; i++) {
                snprintf(str_buffer.data(), str_buffer.size(), "%s%s", vocab_[tokens[i]].c_str(),
                         vocab_[tokens[i + 1]].c_str());
                int id = lookup(str_buffer.data());
                if (id != -1 && scores_[id] > best_score) {
                    best_score = scores_[id];
                    best_id = id;
                    best_idx = i;
                }
            }
            if (best_idx == -1) break;
            tokens[best_idx] = best_id;
            tokens.erase(tokens.begin() + best_idx + 1);
        }

        if (eos) tokens.push_back(2);
        return tokens;
    }

private:
    // vocab index of an exact string match, or -1
    int lookup(const char* str) const {
        TokenIndex key = {str, 0};
        auto* res = static_cast<const TokenIndex*>(
            bsearch(&key, sorted_.data(), sorted_.size(), sizeof(TokenIndex), compare_tokens));
        return res ? res->id : -1;
    }

    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::vector<TokenIndex> sorted_;  // vocab sorted by string, for lookup()
    unsigned int max_token_length_ = 0;
    unsigned char byte_pieces_[512];  // all single-byte strings
};

// Prints a piece unless it is a lone unprintable byte (control codes etc.).
inline void safe_printf(const char* piece) {
    if (piece == nullptr || piece[0] == '\0') return;
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    fputs(piece, stdout);
}

// ----------------------------------------------------------------------------
// Sampler: greedy argmax, multinomial or top-p sampling of the next token

struct ProbIndex {
    float prob;
    int index;
};

inline int compare_probindex(const void* a, const void* b) {
    const ProbIndex* a_ = static_cast<const ProbIndex*>(a);
    const ProbIndex* b_ = static_cast<const ProbIndex*>(b);
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

class Sampler {
public:
    Sampler(int vocab_size, float temperature, float topp, unsigned long long seed)
        : vocab_size_(vocab_size), temperature_(temperature), topp_(topp), rng_state_(seed),
          probindex_(vocab_size) {}

    void reseed(unsigned long long seed) { rng_state_ = seed; }

    int sample(float* logits) {
        if (temperature_ == 0.0f) {
            return sample_argmax(logits, vocab_size_);
        }
        for (int q = 0; q < vocab_size_; q++) {
            logits[q] /= temperature_;
        }
        softmax(logits, vocab_size_);
        float coin = random_f32();  // the source of entropy for sampling
        if (topp_ <= 0 || topp_ >= 1) {
            return sample_mult(logits, vocab_size_, coin);
        }
        return sample_topp(logits, vocab_size_, topp_, coin);
    }

private:
    static int sample_argmax(const float* probabilities, int n) {
        int max_i = 0;
        float max_p = probabilities[0];
        for (int i = 1; i < n; i++) {
            if (probabilities[i] > max_p) {
                max_i = i;
                max_p = probabilities[i];
            }
        }
        return max_i;
    }

    // probabilities must sum to 1; coin is uniform in [0, 1)
    static int sample_mult(const float* probabilities, int n, float coin) {
        float cdf = 0.0f;
        for (int i = 0; i < n; i++) {
            cdf += probabilities[i];
            if (coin < cdf) return i;
        }
        return n - 1;  // in case of rounding errors
    }

    // Nucleus sampling: sample from the smallest set of tokens whose cumulative
    // probability exceeds topp, so very unlikely tokens are never picked.
    int sample_topp(const float* probabilities, int n, float topp, float coin) {
        int n0 = 0;
        // tokens below (1 - topp) / (n - 1) cannot be in the nucleus; crop them before sorting
        const float cutoff = (1.0f - topp) / (n - 1);
        for (int i = 0; i < n; i++) {
            if (probabilities[i] >= cutoff) {
                probindex_[n0].index = i;
                probindex_[n0].prob = probabilities[i];
                n0++;
            }
        }
        qsort(probindex_.data(), n0, sizeof(ProbIndex), compare_probindex);

        float cumulative_prob = 0.0f;
        int last_idx = n0 - 1;  // in case of rounding errors consider all elements
        for (int i = 0; i < n0; i++) {
            cumulative_prob += probindex_[i].prob;
            if (cumulative_prob > topp) {
                last_idx = i;
                break;
            }
        }

        float r = coin * cumulative_prob;
        float cdf = 0.0f;
        for (int i = 0; i <= last_idx; i++) {
            cdf += probindex_[i].prob;
            if (r < cdf) return probindex_[i].index;
        }
        return probindex_[last_idx].index;  // in case of rounding errors
    }

    unsigned int random_u32() {  // xorshift*: https://en.wikipedia.org/wiki/Xorshift
        rng_state_ ^= rng_state_ >> 12;
        rng_state_ ^= rng_state_ << 25;
        rng_state_ ^= rng_state_ >> 27;
        return (rng_state_ * 0x2545F4914F6CDD1Dull) >> 32;
    }
    float random_f32() { return (random_u32() >> 8) / 16777216.0f; }  // in [0, 1)

    int vocab_size_;
    float temperature_;
    float topp_;
    unsigned long long rng_state_;
    std::vector<ProbIndex> probindex_;  // scratch buffer for top-p sampling
};

// ----------------------------------------------------------------------------
// Options and command line

enum class SyncMode { Spin, Cv };

// Where the weights live: the file mapping (page cache), or a private copy in
// anonymous memory whose pages are interleaved over all NUMA nodes or placed on
// the node of the thread that first writes them (see place_weights).
enum class WeightPlacement { Mmap, Interleave, FirstTouch };

inline const char* placement_name(WeightPlacement m) {
    switch (m) {
        case WeightPlacement::Interleave: return "interleave";
        case WeightPlacement::FirstTouch: return "first-touch";
        default: return "mmap";
    }
}

struct Options {
    const char* checkpoint = nullptr;
    const char* tokenizer = "models/tokenizer.bin";
    const char* prompt = nullptr;
    float temperature = 1.0f;  // 0.0 = greedy deterministic
    float topp = 0.9f;         // 1.0 = off
    unsigned long long seed = 0;
    int steps = 256;  // 0 = max sequence length
    // parallel backends
    int threads = 1;
    bool pin = false;  // pin worker threads to cores
    SyncMode sync = SyncMode::Spin;
    WeightPlacement weights = WeightPlacement::Mmap;
    const char* numa_report = nullptr;  // append per-node weight page counts to this CSV
    // modes
    bool bench = false;
    int runs = 5;
    int warmup = 1;
    bool profile = false;
    bool tokens = false;  // print token ids instead of text
};

inline void usage(FILE* out, const char* prog) {
    fprintf(out, "Usage:   %s <checkpoint> [options]\n", prog);
    fprintf(out, "Example: %s models/stories15M.bin -n 256 -i \"Once upon a time\"\n", prog);
    fprintf(out, "Options:\n");
    fprintf(out, "  -t <float>     temperature in [0,inf], default 1.0\n");
    fprintf(out, "  -p <float>     p value in top-p (nucleus) sampling in [0,1], default 0.9\n");
    fprintf(out, "  -s <int>       random seed, default time(NULL)\n");
    fprintf(out, "  -n <int>       number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(out, "  -i <string>    input prompt\n");
    fprintf(out, "  -z <string>    path to tokenizer, default models/tokenizer.bin\n");
    fprintf(out, "  --threads N    number of worker threads, default 1 (alias -T)\n");
    fprintf(out, "  --pin          pin worker threads to cores\n");
    fprintf(out, "  --sync spin|cv thread synchronisation primitive, default spin\n");
    fprintf(out, "  --weights mmap|interleave|first-touch\n");
    fprintf(out, "                 weight placement: the mapped file (default), or a copy with pages\n");
    fprintf(out, "                 interleaved over NUMA nodes / first touched by the owning thread\n");
    fprintf(out, "                 (interleave and first-touch need the thr or simd backend)\n");
    fprintf(out, "  --numa-report FILE  append the NUMA node page counts of the weights to FILE (CSV)\n");
    fprintf(out, "  --bench        time exactly -n steps per run; CSV output, no text\n");
    fprintf(out, "  --runs N       timed runs in --bench mode, default 5\n");
    fprintf(out, "  --warmup N     untimed runs before the timed ones, default 1\n");
    fprintf(out, "  --profile      with --bench: print the matmul/attention/serial time split\n");
    fprintf(out, "  --tokens       print generated token ids, one per line, instead of text\n");
    fprintf(out, "  -h, --help     show this help\n");
}

inline Options parse_options(int argc, char** argv) {
    Options o;
    const char* prog = argv[0];
    auto fail = [&]() {
        usage(stderr, prog);
        exit(EXIT_FAILURE);
    };

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        // flags that take a value
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) fail();
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            usage(stdout, prog);
            exit(EXIT_SUCCESS);
        } else if (a == "-t") o.temperature = atof(value());
        else if (a == "-p") o.topp = atof(value());
        else if (a == "-s") o.seed = atoi(value());
        else if (a == "-n") o.steps = atoi(value());
        else if (a == "-i") o.prompt = value();
        else if (a == "-z") o.tokenizer = value();
        else if (a == "-T" || a == "--threads") o.threads = atoi(value());
        else if (a == "--runs") o.runs = atoi(value());
        else if (a == "--warmup") o.warmup = atoi(value());
        else if (a == "--sync") {
            std::string m = value();
            if (m == "spin") o.sync = SyncMode::Spin;
            else if (m == "cv") o.sync = SyncMode::Cv;
            else fail();
        } else if (a == "--weights") {
            std::string m = value();
            if (m == "mmap") o.weights = WeightPlacement::Mmap;
            else if (m == "interleave") o.weights = WeightPlacement::Interleave;
            else if (m == "first-touch") o.weights = WeightPlacement::FirstTouch;
            else fail();
        } else if (a == "--numa-report") o.numa_report = value();
        else if (a == "--pin") o.pin = true;
        else if (a == "--bench") o.bench = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--tokens") o.tokens = true;
        else if (a[0] != '-' && !o.checkpoint) o.checkpoint = argv[i];
        else fail();
    }
    if (!o.checkpoint || o.threads < 1 || o.runs < 1 || o.warmup < 0) fail();

    // parameter validation/overrides, as in run.c
    if (o.seed == 0) o.seed = (unsigned int)time(nullptr);
    if (o.temperature < 0.0f) o.temperature = 0.0f;
    if (o.topp < 0.0f || 1.0f < o.topp) o.topp = 0.9f;
    if (o.steps < 0) o.steps = 0;
    return o;
}

// ----------------------------------------------------------------------------
// Generation and benchmark loops

inline std::vector<int> encode_prompt(const Tokenizer& tokenizer, const char* prompt) {
    std::vector<int> tokens = tokenizer.encode(prompt ? prompt : "", true, false);
    if (tokens.empty()) die("something is wrong, expected at least 1 prompt token");
    return tokens;
}

// Generates up to `steps` tokens, stopping early at BOS. Prints the decoded text,
// or with tokens_only the id of every token of the sequence (one per line).
template <class Backend>
void generate(Transformer& t, Backend& be, const Tokenizer& tokenizer, Sampler& sampler,
              const std::vector<int>& prompt_tokens, int steps, bool tokens_only) {
    const int num_prompt_tokens = (int)prompt_tokens.size();
    long start = 0;  // only set after the first iteration, which can be slower
    int token = prompt_tokens[0];
    int pos = 0;
    if (tokens_only) printf("%d\n", token);
    while (pos < steps) {
        float* logits = forward(t, be, token, pos, nullptr);

        // force the prompt tokens, then sample
        int next = pos < num_prompt_tokens - 1 ? prompt_tokens[pos + 1] : sampler.sample(logits);
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) break;

        if (tokens_only) {
            printf("%d\n", next);
        } else {
            safe_printf(tokenizer.decode(token, next));
            fflush(stdout);
        }
        token = next;

        if (start == 0) {
            start = std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now().time_since_epoch()).count();
        }
    }
    if (!tokens_only) printf("\n");

    // pos - 1 because the timer starts after the first iteration
    if (pos > 1) {
        long end = std::chrono::duration_cast<std::chrono::milliseconds>(
                       Clock::now().time_since_epoch()).count();
        fprintf(stderr, "achieved tok/s: %f\n", (pos - 1) / (double)(end - start) * 1000);
    }
}

// One benchmark run: exactly `steps` forward passes from position 0 (no early
// stop at BOS, no output). Returns the wall time in seconds.
template <class Backend>
double bench_run(Transformer& t, Backend& be, Sampler& sampler, const std::vector<int>& prompt_tokens,
                 int steps, unsigned long long seed, Profile* prof) {
    sampler.reseed(seed);
    const int num_prompt_tokens = (int)prompt_tokens.size();
    int token = prompt_tokens[0];
    auto t0 = Clock::now();
    for (int pos = 0; pos < steps; pos++) {
        float* logits = forward(t, be, token, pos, prof);
        token = pos < num_prompt_tokens - 1 ? prompt_tokens[pos + 1] : sampler.sample(logits);
    }
    double secs = seconds_since(t0);
    if (prof) {
        prof->total_s += secs;
        prof->steps += steps;
    }
    return secs;
}

// checkpoint basename without directory and ".bin"
inline std::string model_name(const char* checkpoint) {
    std::string name = checkpoint;
    size_t slash = name.find_last_of('/');
    if (slash != std::string::npos) name.erase(0, slash + 1);
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0) name.resize(name.size() - 4);
    return name;
}

template <class Backend>
void run_bench(const Options& o, Transformer& t, Backend& be, Sampler& sampler,
               const std::vector<int>& prompt_tokens, int steps, const char* impl_name) {
    const std::string model = model_name(o.checkpoint);
    for (int i = 0; i < o.warmup; i++) {
        bench_run(t, be, sampler, prompt_tokens, steps, o.seed, nullptr);
    }

    Profile prof;
    for (int run = 1; run <= o.runs; run++) {
        double secs = bench_run(t, be, sampler, prompt_tokens, steps, o.seed, o.profile ? &prof : nullptr);
        if (!o.profile) {
            printf("%s,%s,%d,%d,%.3f\n", impl_name, model.c_str(), be.threads(), run, steps / secs);
        }
    }
    if (o.profile) {
        double serial_s = prof.total_s - prof.matmul_s - prof.attn_s;
        printf("%s,%s,%d,%.6f,%.6f,%.6f,%.6f,%ld\n", impl_name, model.c_str(), be.threads(),
               prof.matmul_s, prof.attn_s, serial_s, prof.total_s, prof.steps);
    }
}

// Backends whose threads can run a region in parallel provide
//   void be.parallel(F&& f);  // runs f(tid) once on each of be.threads() workers
// (the same pinned workers that later compute the matmul rows).
struct NoopRegion {
    void operator()(int) const {}
};
template <class Backend, class = void>
struct has_parallel : std::false_type {};
template <class Backend>
struct has_parallel<Backend,
                    std::void_t<decltype(std::declval<Backend&>().parallel(std::declval<NoopRegion>()))>>
    : std::true_type {};

// Copies the checkpoint into anonymous memory and re-points t.weights at it.
//
// The copy keeps the file layout byte for byte (header included), so every row
// has the same alignment as in the mapping; only the NUMA node of its pages
// differs. With first-touch each matmul weight matrix is copied by the thread
// that computes those rows in matmul (same split_range), so the kernel backs
// each row with memory local to the thread that will read it on every token:
// owner-computes = owner-places. With interleave the pages are spread round
// robin over all nodes instead, whoever writes them.
template <class Backend>
void place_weights(Transformer& t, Backend& be, WeightPlacement mode, bool pinned) {
    auto t0 = Clock::now();
    const Config& p = t.config;
    const TransformerWeights& w = t.weights;
    const size_t bytes = t.file_size;
    const char* src = reinterpret_cast<const char*>(t.data);

    char* dst = static_cast<char*>(numa::alloc_anonymous(bytes));
    if (!dst) die("cannot allocate %zu bytes for the weights copy", bytes);
    if (mode == WeightPlacement::Interleave) numa::interleave(dst, bytes);

    // Every matmul forward_host issues: W (d,n), rows [0,d) split over threads.
    struct Matrix {
        const float* w;
        int n, d;
    };
    const int dim = p.dim;
    const int kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
    const int hidden_dim = p.hidden_dim;
    std::vector<Matrix> mats;
    for (unsigned long long l = 0; l < (unsigned long long)p.n_layers; l++) {
        mats.push_back({w.wq + l * dim * dim, dim, dim});
        mats.push_back({w.wk + l * dim * kv_dim, dim, kv_dim});
        mats.push_back({w.wv + l * dim * kv_dim, dim, kv_dim});
        mats.push_back({w.wo + l * dim * dim, dim, dim});
        mats.push_back({w.w1 + l * dim * hidden_dim, dim, hidden_dim});
        mats.push_back({w.w3 + l * dim * hidden_dim, dim, hidden_dim});
        mats.push_back({w.w2 + l * dim * hidden_dim, hidden_dim, dim});
    }
    mats.push_back({w.wcls, dim, p.vocab_size});

    // Byte range [begin, end) of rows [row_begin, row_end) of a matrix, as file offsets.
    auto span = [&](const Matrix& m, int row_begin, int row_end) {
        size_t base = reinterpret_cast<const char*>(m.w) - src;
        return std::make_pair(base + (size_t)row_begin * m.n * sizeof(float),
                              base + (size_t)row_end * m.n * sizeof(float));
    };

    const int threads = be.threads();
    be.parallel([&](int tid) {
        for (const Matrix& m : mats) {
            int begin, end;
            split_range(m.d, threads, tid, begin, end);
            auto r = span(m, begin, end);
            memcpy(dst + r.first, src + r.first, r.second - r.first);
        }
    });

    // Everything the rows above do not cover (header, embedding table when it is
    // not the classifier, RMS weights, legacy RoPE tables, tail) is read serially.
    std::vector<std::pair<size_t, size_t>> covered;
    for (const Matrix& m : mats) {
        for (int tid = 0; tid < threads; tid++) {
            int begin, end;
            split_range(m.d, threads, tid, begin, end);
            if (begin < end) covered.push_back(span(m, begin, end));
        }
    }
    std::sort(covered.begin(), covered.end());
    size_t cursor = 0;
    for (const auto& iv : covered) {
        if (iv.first < cursor) die("internal error: overlapping weight rows");
        memcpy(dst + cursor, src + cursor, iv.first - cursor);
        cursor = iv.second;
    }
    memcpy(dst + cursor, src + cursor, bytes - cursor);

    if (memcmp(dst, src, bytes) != 0) die("weights copy does not match the checkpoint");

    t.placed = dst;
    memory_map_weights(t.weights, t.config, reinterpret_cast<const float*>(dst) + sizeof(Config) / sizeof(float),
                       t.shared_weights);

    if (mode == WeightPlacement::FirstTouch && !pinned) {
        fprintf(stderr, "warning: --weights first-touch without --pin: threads may migrate, "
                        "so placement is not guaranteed\n");
    }
    fprintf(stderr, "weights: %s copy, %.1f MiB, %d threads, %.2f s\n", placement_name(mode),
            bytes / (1024.0 * 1024.0), threads, seconds_since(t0));
}

// Appends one CSV row per NUMA node that holds pages of the weights in use.
inline void write_numa_report(const char* path, const Options& o, const Transformer& t,
                              const char* impl_name, int threads) {
    FILE* f = fopen(path, "a");
    if (!f) die("cannot open %s for appending", path);
    const std::string model = model_name(o.checkpoint);
    for (const auto& kv : numa::page_histogram(t.weights_region(), t.file_size)) {
        fprintf(f, "%s,%s,%s,%d,%d,%zu\n", placement_name(o.weights), impl_name, model.c_str(), threads,
                kv.first, kv.second);
    }
    fclose(f);
}

// Entry point shared by every backend executable. Backend must be constructible
// as Backend(const Options&, const Config&) and provide threads(), matmul() and
// attention() (see forward_host()), or the device hook described at forward().
template <class Backend>
int run_main(int argc, char** argv, const char* impl_name) {
    Options opts = parse_options(argc, argv);

    Transformer transformer(opts.checkpoint);
    int steps = opts.steps;
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;

    Tokenizer tokenizer(opts.tokenizer, transformer.config.vocab_size);
    Sampler sampler(transformer.config.vocab_size, opts.temperature, opts.topp, opts.seed);
    Backend be(opts, transformer.config);
    if constexpr (has_device_forward<Backend>::value) be.attach(transformer);
    if (opts.weights != WeightPlacement::Mmap) {
        if constexpr (has_parallel<Backend>::value) {
            place_weights(transformer, be, opts.weights, opts.pin);
        } else {
            die("--weights %s needs a backend with a thread pool (llama_thr or llama_simd)",
                placement_name(opts.weights));
        }
    }

    std::vector<int> prompt_tokens = encode_prompt(tokenizer, opts.prompt);
    if (opts.bench) {
        run_bench(opts, transformer, be, sampler, prompt_tokens, steps, impl_name);
    } else {
        generate(transformer, be, tokenizer, sampler, prompt_tokens, steps, opts.tokens);
    }
    if (opts.numa_report) write_numa_report(opts.numa_report, opts, transformer, impl_name, be.threads());
    return 0;
}

}  // namespace llama
