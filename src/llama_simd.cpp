// AVX2/FMA backend: the thr partitioning (see pool_backend.h) with a vectorized
// matmul row kernel. Only the matmul dot products use intrinsics; attention
// stays scalar because it is ~2% of runtime. The vector kernel sums each dot
// product in a different order than the scalar one, so logits differ from the
// sequential backend by rounding error. Each row is still computed by a single
// thread in a fixed order, so results do not depend on the thread count.
#include <immintrin.h>

#include <cstddef>

#include "pool_backend.h"

namespace llama {

struct Avx2Rows {
    static void rows(float* xout, const float* x, const float* w, int n, int begin, int end) {
        for (int i = begin; i < end; i++) {
            // The checkpoint header is 28 bytes, so weight rows are not 32-byte
            // aligned: unaligned loads throughout.
            const float* wr = w + static_cast<size_t>(i) * n;
            // Four independent accumulators: an FMA has ~4 cycles of latency and
            // the core can start 2 per cycle, so one dependent chain would run
            // at a fraction of peak. Four chains keep enough FMAs in flight to
            // be limited by load throughput (2 loads/cycle) rather than latency.
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            int j = 0;
            for (; j + 32 <= n; j += 32) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j), _mm256_loadu_ps(x + j), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j + 8), _mm256_loadu_ps(x + j + 8), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j + 16), _mm256_loadu_ps(x + j + 16), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j + 24), _mm256_loadu_ps(x + j + 24), acc3);
            }
            for (; j + 8 <= n; j += 8) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j), _mm256_loadu_ps(x + j), acc0);
            }
            __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            // Horizontal sum of the 8 lanes.
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 0x55));
            float val = _mm_cvtss_f32(s4);
            for (; j < n; j++) val += wr[j] * x[j];  // n % 8 tail
            xout[i] = val;
        }
    }
};

}  // namespace llama

int main(int argc, char** argv) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        llama::die("llama_simd requires a CPU with AVX2 and FMA support");
    }
    return llama::run_main<llama::PoolBackend<llama::Avx2Rows>>(argc, argv, "simd");
}
