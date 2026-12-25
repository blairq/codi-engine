// src/engine_cpu.cpp — Backend CPU ultra-rápido (AVX-512 + AVX2/F16C + escalar portable)
// Zero-copy mmap sobre .bacodi, thread pool persistente spin/sleep, paridad bit-exacta Qwen3.5 + CODI K=4.

#include "engine_cpu.hpp"
#include "bacodi_mmap.hpp"
#include "codi/toolpack.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512VL__)
#define CODI_ISA_AVX512 1
#define CODI_ISA_NAME "AVX-512"
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define CODI_ISA_AVX2 1
#define CODI_ISA_NAME "AVX2+F16C"
#else
#define CODI_ISA_SCALAR 1
#define CODI_ISA_NAME "SCALAR"
#endif

namespace codi::cpu {
namespace {

// ---------------------------------------------------------------------------
// Utilidades FP16 <-> FP32 y matemáticas deterministas
// ---------------------------------------------------------------------------

inline float fp16_to_f32_scalar(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f_bits;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

inline uint16_t f32_to_fp16_scalar(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - new_exp);
        uint32_t round_bit = 0x00001000u;
        if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
            mant += (round_bit << 1);
        }
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    uint32_t round_bit = 0x00001000u;
    if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
        mant += (round_bit << 1);
        if (mant & 0x00800000u) {
            mant = 0;
            new_exp++;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13));
}

inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32_scalar(h);
#endif
}

inline float dot_fp16_f32(const uint16_t* __restrict__ w, const float* __restrict__ x, uint32_t n) noexcept {
    uint32_t k = 0;
#if defined(CODI_ISA_AVX512)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; k + 32 <= n; k += 32) {
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k)));
        __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k + 16)));
        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + k), acc0);
        acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + k + 16), acc1);
    }
    __m512 acc = _mm512_add_ps(acc0, acc1);
    for (; k + 16 <= n; k += 16) {
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k)));
        acc = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + k), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; k < n; ++k) sum += fp16_to_f32(w[k]) * x[k];
    return sum;
#elif defined(CODI_ISA_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; k + 16 <= n; k += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 8)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; k + 8 <= n; k += 8) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k)));
        acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s128 = _mm_add_ps(lo, hi);
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    float sum = _mm_cvtss_f32(s128);
    for (; k < n; ++k) sum += fp16_to_f32(w[k]) * x[k];
    return sum;
#else
    float sum = 0.0f;
    for (; k < n; ++k) sum += fp16_to_f32_scalar(w[k]) * x[k];
    return sum;
#endif
}

inline uint16_t f32_to_fp16(float f) noexcept {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    return f32_to_fp16_scalar(f);
#endif
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

// ---------------------------------------------------------------------------
// Tablas canónicas Lloyd-Max (2b/3b) y E8P (256 x 8 FP32 en L1 cache = 8 KB)
// ---------------------------------------------------------------------------

alignas(64) constexpr float kLloyd2b[8] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f,
     0.0f,        0.0f,       0.0f,       0.0f
};

alignas(64) constexpr float kLloyd3b[16] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f,
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

alignas(64) float    g_e8_cb_f32[256][8];
alignas(64) uint32_t g_e8_sign_xor[256][8];
std::once_flag       g_e8_init_once;

void init_e8_tables() {
    std::call_once(g_e8_init_once, []() {
        int idx = 0;
        auto push = [&](const float v[8]) {
            for (int k = 0; k < 8; ++k) g_e8_cb_f32[idx][k] = v[k];
            ++idx;
        };
        float v[8];
        // 1: [0]*8
        for (int k = 0; k < 8; ++k) v[k] = 0.0f;
        push(v);
        // 28: two 1.0s
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int k = 0; k < 8; ++k) v[k] = 0.0f;
                v[i] = 1.0f; v[j] = 1.0f;
                push(v);
            }
        }
        // 1: [0.5]*8
        for (int k = 0; k < 8; ++k) v[k] = 0.5f;
        push(v);
        // 8: one 1.5
        for (int i = 0; i < 8; ++i) {
            for (int k = 0; k < 8; ++k) v[k] = 0.5f;
            v[i] = 1.5f;
            push(v);
        }
        // 28: two 1.5s
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int k = 0; k < 8; ++k) v[k] = 0.5f;
                v[i] = 1.5f; v[j] = 1.5f;
                push(v);
            }
        }
        // 56: three 1.5s
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int l = j + 1; l < 8; ++l) {
                    for (int k = 0; k < 8; ++k) v[k] = 0.5f;
                    v[i] = 1.5f; v[j] = 1.5f; v[l] = 1.5f;
                    push(v);
                }
            }
        }
        // 8: one 2.5
        for (int i = 0; i < 8; ++i) {
            for (int k = 0; k < 8; ++k) v[k] = 0.5f;
            v[i] = 2.5f;
            push(v);
        }
        // 70: four 1.5s
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int l = j + 1; l < 8; ++l) {
                    for (int m = l + 1; m < 8; ++m) {
                        for (int k = 0; k < 8; ++k) v[k] = 0.5f;
                        v[i] = 1.5f; v[j] = 1.5f; v[l] = 1.5f; v[m] = 1.5f;
                        push(v);
                    }
                }
            }
        }
        // 56: one 2.5 + one 1.5
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                if (i == j) continue;
                for (int k = 0; k < 8; ++k) v[k] = 0.5f;
                v[i] = 2.5f; v[j] = 1.5f;
                push(v);
            }
        }

        for (int s = 0; s < 256; ++s) {
            for (int k = 0; k < 8; ++k) {
                g_e8_sign_xor[s][k] = ((s >> k) & 1) ? 0x80000000u : 0x00000000u;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Thread Pool persistente spin-then-sleep (cero fork/join por capa)
// ---------------------------------------------------------------------------

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

class ThreadPool {
public:
    using TaskFn = void (*)(void* ctx, uint32_t tid, uint32_t n_threads);

    explicit ThreadPool(uint32_t n_threads = 1) {
        resize(n_threads);
    }

    ~ThreadPool() {
        shutdown();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t num_threads() const noexcept { return num_threads_; }

    void resize(uint32_t n_threads) {
        if (n_threads < 1) n_threads = 1;
        if (n_threads == num_threads_ && workers_.size() == (n_threads - 1)) return;
        shutdown();
        num_threads_ = n_threads;
        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        sleeping_.store(0, std::memory_order_relaxed);
        workers_.reserve(num_threads_ - 1);
        pin_current_thread(0);
        for (uint32_t tid = 1; tid < num_threads_; ++tid) {
            workers_.emplace_back(&ThreadPool::worker_loop, this, tid);
        }
    }

    template <typename Fn>
    void dispatch(uint32_t max_threads, Fn&& fn) {
        uint32_t n = std::min(num_threads_, std::max(1u, max_threads));
        if (n <= 1) {
            fn(0u, 1u);
            return;
        }
        auto thunk = [](void* ctx, uint32_t tid, uint32_t nt) {
            (*static_cast<Fn*>(ctx))(tid, nt);
        };
        run_parallel(n, thunk, &fn);
    }

private:
    void shutdown() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
            }
            cv_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
        }
        num_threads_ = 1;
    }

    void run_parallel(uint32_t n_active, TaskFn fn, void* ctx) {
        task_fn_ = fn;
        task_ctx_ = ctx;
        active_threads_.store(n_active, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        // Publicar trabajo a workers
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        // Hilo principal ejecuta tid = 0
        fn(ctx, 0u, n_active);

        // Esperar a los (num_threads_ - 1) workers (los inactivos marcan done al instante)
        const uint32_t expected = num_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < expected) {
            cpu_pause();
        }
    }

    static void pin_current_thread(uint32_t tid) noexcept {
#if defined(__linux__)
        unsigned hw = std::thread::hardware_concurrency();
        if (hw > 1 && tid < hw) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(static_cast<int>(tid), &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
        }
#else
        (void)tid;
#endif
    }

    void worker_loop(uint32_t tid) {
        pin_current_thread(tid);
        uint64_t my_gen = 0;
        constexpr uint32_t kSpinIters = 150000;
        while (true) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                uint32_t spins = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == my_gen) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    if (++spins >= kSpinIters) {
                        std::unique_lock<std::mutex> lk(mu_);
                        sleeping_.fetch_add(1, std::memory_order_release);
                        cv_.wait(lk, [&]() {
                            return gen_.load(std::memory_order_acquire) != my_gen ||
                                   stop_.load(std::memory_order_acquire);
                        });
                        sleeping_.fetch_sub(1, std::memory_order_relaxed);
                        g = gen_.load(std::memory_order_acquire);
                        break;
                    }
                    cpu_pause();
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = g;

            uint32_t n_act = active_threads_.load(std::memory_order_relaxed);
            if (tid < n_act) {
                task_fn_(task_ctx_, tid, n_act);
            }
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    uint32_t num_threads_ = 1;
    std::vector<std::thread> workers_;

    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<uint32_t> done_count_{0};
    alignas(64) std::atomic<uint32_t> active_threads_{1};
    alignas(64) std::atomic<uint32_t> sleeping_{0};
    alignas(64) std::atomic<bool>     stop_{false};

    TaskFn task_fn_ = nullptr;
    void*  task_ctx_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
};

// ---------------------------------------------------------------------------
// Helpers SIMD horizontales
// ---------------------------------------------------------------------------

#if defined(CODI_ISA_AVX2)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

// ---------------------------------------------------------------------------
// Fast Walsh-Hadamard Transform ortonormal H_n (n potencia de 2)
// ---------------------------------------------------------------------------

inline void fwht_inplace_norm(float* data, uint32_t n) noexcept {
    if (n <= 1) return;
    for (uint32_t len = 1; len < n; len <<= 1) {
        const uint32_t step = len << 1;
#if defined(CODI_ISA_AVX512)
        if (len >= 16) {
            for (uint32_t i = 0; i < n; i += step) {
                for (uint32_t j = 0; j < len; j += 16) {
                    __m512 a = _mm512_loadu_ps(data + i + j);
                    __m512 b = _mm512_loadu_ps(data + i + j + len);
                    _mm512_storeu_ps(data + i + j,       _mm512_add_ps(a, b));
                    _mm512_storeu_ps(data + i + j + len, _mm512_sub_ps(a, b));
                }
            }
            continue;
        }
#elif defined(CODI_ISA_AVX2)
        if (len >= 8) {
            for (uint32_t i = 0; i < n; i += step) {
                for (uint32_t j = 0; j < len; j += 8) {
                    __m256 a = _mm256_loadu_ps(data + i + j);
                    __m256 b = _mm256_loadu_ps(data + i + j + len);
                    _mm256_storeu_ps(data + i + j,       _mm256_add_ps(a, b));
                    _mm256_storeu_ps(data + i + j + len, _mm256_sub_ps(a, b));
                }
            }
            continue;
        }
#endif
        for (uint32_t i = 0; i < n; i += step) {
            for (uint32_t j = 0; j < len; ++j) {
                float a = data[i + j];
                float b = data[i + j + len];
                data[i + j]       = a + b;
                data[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    uint32_t i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 vs = _mm512_set1_ps(inv_sqrt_n);
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(data + i, _mm512_mul_ps(_mm512_loadu_ps(data + i), vs));
    }
#elif defined(CODI_ISA_AVX2)
    __m256 vs = _mm256_set1_ps(inv_sqrt_n);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_loadu_ps(data + i), vs));
    }
#endif
    for (; i < n; ++i) data[i] *= inv_sqrt_n;
}

inline void rmsnorm_f32(const float* x, const float* w, float* out, uint32_t n, float eps) noexcept {
    float sum_sq = 0.0f;
    uint32_t i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    sum_sq = _mm512_reduce_add_ps(acc);
#elif defined(CODI_ISA_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    sum_sq = hsum256_ps(acc);
#endif
    for (; i < n; ++i) sum_sq += x[i] * x[i];

    const float rrms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 vr = _mm512_set1_ps(rrms);
    if (w) {
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + i), vr);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(v, _mm512_loadu_ps(w + i)));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vr));
        }
    }
#elif defined(CODI_ISA_AVX2)
    __m256 vr = _mm256_set1_ps(rrms);
    if (w) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vr);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vr));
        }
    }
#endif
    if (w) {
        for (; i < n; ++i) out[i] = x[i] * rrms * w[i];
    } else {
        for (; i < n; ++i) out[i] = x[i] * rrms;
    }
}

// ---------------------------------------------------------------------------
// Kernels GEMV vectorizados por rango de filas [r0, r1) (4 filas por iter)
// ---------------------------------------------------------------------------

struct CpuTensor {
    const uint8_t*  data   = nullptr;
    const uint16_t* scales = nullptr; // FP16
    const float*    bias   = nullptr;
    fmt::Dtype      dtype  = fmt::Dtype::FP32;
    uint32_t        out_f  = 0;
    uint32_t        in_f   = 0;
    uint64_t        bytes  = 0;
};

// --- W4_SYM_G32 (16 bytes/grupo -> 16 lo + 16 hi) ---
void gemv_w4_g32_rows(const float* __restrict__ x,
                      const uint8_t* __restrict__ w_base,
                      const uint16_t* __restrict__ s_base,
                      const float* __restrict__ bias,
                      float* __restrict__ out,
                      uint32_t r0, uint32_t r1, uint32_t in_f,
                      bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 5; // in_f / 32
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 16;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8  = _mm512_set1_epi32(8);

    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* w0 = w_base + static_cast<size_t>(r + 0) * row_w_stride;
        const uint8_t* w1 = w_base + static_cast<size_t>(r + 1) * row_w_stride;
        const uint8_t* w2 = w_base + static_cast<size_t>(r + 2) * row_w_stride;
        const uint8_t* w3 = w_base + static_cast<size_t>(r + 3) * row_w_stride;
        const uint16_t* s0 = s_base + static_cast<size_t>(r + 0) * row_s_stride;
        const uint16_t* s1 = s_base + static_cast<size_t>(r + 1) * row_s_stride;
        const uint16_t* s2 = s_base + static_cast<size_t>(r + 2) * row_s_stride;
        const uint16_t* s3 = s_base + static_cast<size_t>(r + 3) * row_s_stride;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        for (uint32_t g = 0; g < n_groups; ++g) {
            __m512 xl = _mm512_loadu_ps(x + (g << 5));
            __m512 xh = _mm512_loadu_ps(x + (g << 5) + 16);

            auto proc = [&](const uint8_t* wp, uint16_t sh, __m512& acc) {
                __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + g * 16)));
                __m512 vs = _mm512_set1_ps(fp16_to_f32(sh));
                __m512 lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b, mask0f), bias8)), vs);
                __m512 hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b, 4), bias8)), vs);
                acc = _mm512_fmadd_ps(lo, xl, acc);
                acc = _mm512_fmadd_ps(hi, xh, acc);
            };
            proc(w0, s0[g], a0);
            proc(w1, s1[g], a1);
            proc(w2, s2[g], a2);
            proc(w3, s3[g], a3);
        }
        float v0 = _mm512_reduce_add_ps(a0) + (bias ? bias[r + 0] : 0.0f);
        float v1 = _mm512_reduce_add_ps(a1) + (bias ? bias[r + 1] : 0.0f);
        float v2 = _mm512_reduce_add_ps(a2) + (bias ? bias[r + 2] : 0.0f);
        float v3 = _mm512_reduce_add_ps(a3) + (bias ? bias[r + 3] : 0.0f);
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            __m512 xl = _mm512_loadu_ps(x + (g << 5));
            __m512 xh = _mm512_loadu_ps(x + (g << 5) + 16);
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + g * 16)));
            __m512 lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b, mask0f), bias8));
            __m512 hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b, 4), bias8));
            __m512 d  = _mm512_fmadd_ps(lo, xl, _mm512_mul_ps(hi, xh));
            acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = _mm512_reduce_add_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#elif defined(CODI_ISA_AVX2)
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bias8  = _mm256_set1_epi32(8);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 5);
            const uint8_t* wg = wp + g * 16;
            __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wg)));
            __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wg + 8)));
            __m256 lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b0, mask0f), bias8));
            __m256 hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b0, 4), bias8));
            __m256 lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b1, mask0f), bias8));
            __m256 hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b1, 4), bias8));
            __m256 d = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(xg),      _mm256_mul_ps(hi0, _mm256_loadu_ps(xg + 16)));
            d        = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(xg + 8),  d);
            d        = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(xg + 24), d);
            acc      = _mm256_fmadd_ps(d, _mm256_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = hsum256_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 5);
            const uint8_t* wg = wp + g * 16;
            float gdot = 0.0f;
            for (uint32_t b = 0; b < 16; ++b) {
                uint8_t byte = wg[b];
                float lo = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                float hi = static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8);
                gdot += lo * xg[b] + hi * xg[b + 16];
            }
            acc += gdot * fp16_to_f32(sp[g]);
        }
        float v = acc + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#endif
}

// --- W4_SYM_G64 (32 bytes/grupo -> 32 lo + 32 hi) ---
void gemv_w4_g64_rows(const float* __restrict__ x,
                      const uint8_t* __restrict__ w_base,
                      const uint16_t* __restrict__ s_base,
                      const float* __restrict__ bias,
                      float* __restrict__ out,
                      uint32_t r0, uint32_t r1, uint32_t in_f,
                      bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6; // in_f / 64
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 32;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8  = _mm512_set1_epi32(8);

    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* w0 = w_base + static_cast<size_t>(r + 0) * row_w_stride;
        const uint8_t* w1 = w_base + static_cast<size_t>(r + 1) * row_w_stride;
        const uint8_t* w2 = w_base + static_cast<size_t>(r + 2) * row_w_stride;
        const uint8_t* w3 = w_base + static_cast<size_t>(r + 3) * row_w_stride;
        const uint16_t* s0 = s_base + static_cast<size_t>(r + 0) * row_s_stride;
        const uint16_t* s1 = s_base + static_cast<size_t>(r + 1) * row_s_stride;
        const uint16_t* s2 = s_base + static_cast<size_t>(r + 2) * row_s_stride;
        const uint16_t* s3 = s_base + static_cast<size_t>(r + 3) * row_s_stride;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            __m512 x0 = _mm512_loadu_ps(xg);
            __m512 x1 = _mm512_loadu_ps(xg + 16);
            __m512 x2 = _mm512_loadu_ps(xg + 32);
            __m512 x3 = _mm512_loadu_ps(xg + 48);

            auto proc = [&](const uint8_t* wp, uint16_t sh, __m512& acc) {
                const uint8_t* wg = wp + g * 32;
                __m512 vs  = _mm512_set1_ps(fp16_to_f32(sh));
                __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg)));
                __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg + 16)));
                __m512 lo0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b0, mask0f), bias8)), vs);
                __m512 hi0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b0, 4), bias8)), vs);
                __m512 lo1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b1, mask0f), bias8)), vs);
                __m512 hi1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b1, 4), bias8)), vs);
                acc = _mm512_fmadd_ps(lo0, x0, acc);
                acc = _mm512_fmadd_ps(lo1, x1, acc);
                acc = _mm512_fmadd_ps(hi0, x2, acc);
                acc = _mm512_fmadd_ps(hi1, x3, acc);
            };
            proc(w0, s0[g], a0);
            proc(w1, s1[g], a1);
            proc(w2, s2[g], a2);
            proc(w3, s3[g], a3);
        }
        float v0 = _mm512_reduce_add_ps(a0) + (bias ? bias[r + 0] : 0.0f);
        float v1 = _mm512_reduce_add_ps(a1) + (bias ? bias[r + 1] : 0.0f);
        float v2 = _mm512_reduce_add_ps(a2) + (bias ? bias[r + 2] : 0.0f);
        float v3 = _mm512_reduce_add_ps(a3) + (bias ? bias[r + 3] : 0.0f);
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint8_t* wg = wp + g * 32;
            __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg)));
            __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg + 16)));
            __m512 lo0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b0, mask0f), bias8));
            __m512 hi0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b0, 4), bias8));
            __m512 lo1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b1, mask0f), bias8));
            __m512 hi1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b1, 4), bias8));
            __m512 d = _mm512_fmadd_ps(lo0, _mm512_loadu_ps(xg),      _mm512_mul_ps(hi0, _mm512_loadu_ps(xg + 32)));
            d        = _mm512_fmadd_ps(lo1, _mm512_loadu_ps(xg + 16), d);
            d        = _mm512_fmadd_ps(hi1, _mm512_loadu_ps(xg + 48), d);
            acc      = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = _mm512_reduce_add_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#elif defined(CODI_ISA_AVX2)
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bias8  = _mm256_set1_epi32(8);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint8_t* wg = wp + g * 32;
            __m256 d = _mm256_setzero_ps();
            for (uint32_t q = 0; q < 4; ++q) {
                __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wg + q * 8)));
                __m256 lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b, mask0f), bias8));
                __m256 hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b, 4), bias8));
                d = _mm256_fmadd_ps(lo, _mm256_loadu_ps(xg + q * 8),      d);
                d = _mm256_fmadd_ps(hi, _mm256_loadu_ps(xg + 32 + q * 8), d);
            }
            acc = _mm256_fmadd_ps(d, _mm256_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = hsum256_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint8_t* wg = wp + g * 32;
            float gdot = 0.0f;
            for (uint32_t b = 0; b < 32; ++b) {
                uint8_t byte = wg[b];
                float lo = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                float hi = static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8);
                gdot += lo * xg[b] + hi * xg[b + 32];
            }
            acc += gdot * fp16_to_f32(sp[g]);
        }
        float v = acc + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#endif
}

// --- W2_E8_G64 (8 uint16_t por grupo de 64 pesos, LUT L1 8 KB + signos XOR vectorizados) ---
void gemv_w2_e8_g64_rows(const float* __restrict__ x,
                         const uint8_t* __restrict__ w_base,
                         const uint16_t* __restrict__ s_base,
                         const float* __restrict__ bias,
                         float* __restrict__ out,
                         uint32_t r0, uint32_t r1, uint32_t in_f,
                         bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6; // in_f / 64
    const uint16_t* codes_base = reinterpret_cast<const uint16_t*>(w_base);
    const size_t row_c_stride = static_cast<size_t>(n_groups) * 8;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));

    auto decode16 = [&](uint16_t c0, uint16_t c1) noexcept -> __m512 {
        __m256 v0 = _mm256_load_ps(g_e8_cb_f32[c0 & 0xFFu]);
        __m256 v1 = _mm256_load_ps(g_e8_cb_f32[c1 & 0xFFu]);
        __m512 v  = _mm512_insertf32x8(_mm512_castps256_ps512(v0), v1, 1);
        __mmask16 m = static_cast<__mmask16>((c0 >> 8) | ((c1 >> 8) << 8));
        __m512i vi = _mm512_castps_si512(v);
        vi = _mm512_mask_xor_epi32(vi, m, vi, sign_bit);
        return _mm512_castsi512_ps(vi);
    };

    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t* c0p = codes_base + static_cast<size_t>(r + 0) * row_c_stride;
        const uint16_t* c1p = codes_base + static_cast<size_t>(r + 1) * row_c_stride;
        const uint16_t* c2p = codes_base + static_cast<size_t>(r + 2) * row_c_stride;
        const uint16_t* c3p = codes_base + static_cast<size_t>(r + 3) * row_c_stride;
        const uint16_t* s0 = s_base + static_cast<size_t>(r + 0) * row_s_stride;
        const uint16_t* s1 = s_base + static_cast<size_t>(r + 1) * row_s_stride;
        const uint16_t* s2 = s_base + static_cast<size_t>(r + 2) * row_s_stride;
        const uint16_t* s3 = s_base + static_cast<size_t>(r + 3) * row_s_stride;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            __m512 x0 = _mm512_loadu_ps(xg);
            __m512 x1 = _mm512_loadu_ps(xg + 16);
            __m512 x2 = _mm512_loadu_ps(xg + 32);
            __m512 x3 = _mm512_loadu_ps(xg + 48);

            auto proc = [&](const uint16_t* cp, uint16_t sh, __m512& acc) {
                const uint16_t* cg = cp + g * 8;
                __m512 vs = _mm512_set1_ps(fp16_to_f32(sh));
                acc = _mm512_fmadd_ps(_mm512_mul_ps(decode16(cg[0], cg[1]), vs), x0, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(decode16(cg[2], cg[3]), vs), x1, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(decode16(cg[4], cg[5]), vs), x2, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(decode16(cg[6], cg[7]), vs), x3, acc);
            };
            proc(c0p, s0[g], a0);
            proc(c1p, s1[g], a1);
            proc(c2p, s2[g], a2);
            proc(c3p, s3[g], a3);
        }
        float v0 = _mm512_reduce_add_ps(a0) + (bias ? bias[r + 0] : 0.0f);
        float v1 = _mm512_reduce_add_ps(a1) + (bias ? bias[r + 1] : 0.0f);
        float v2 = _mm512_reduce_add_ps(a2) + (bias ? bias[r + 2] : 0.0f);
        float v3 = _mm512_reduce_add_ps(a3) + (bias ? bias[r + 3] : 0.0f);
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const uint16_t* cp = codes_base + static_cast<size_t>(r) * row_c_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint16_t* cg = cp + g * 8;
            __m512 d = _mm512_mul_ps(decode16(cg[0], cg[1]), _mm512_loadu_ps(xg));
            d = _mm512_fmadd_ps(decode16(cg[2], cg[3]), _mm512_loadu_ps(xg + 16), d);
            d = _mm512_fmadd_ps(decode16(cg[4], cg[5]), _mm512_loadu_ps(xg + 32), d);
            d = _mm512_fmadd_ps(decode16(cg[6], cg[7]), _mm512_loadu_ps(xg + 48), d);
            acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = _mm512_reduce_add_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#elif defined(CODI_ISA_AVX2)
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* cp = codes_base + static_cast<size_t>(r) * row_c_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint16_t* cg = cp + g * 8;
            __m256 d = _mm256_setzero_ps();
            for (uint32_t b = 0; b < 8; ++b) {
                uint16_t code = cg[b];
                __m256 w = _mm256_load_ps(g_e8_cb_f32[code & 0xFFu]);
                __m256 sm = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(g_e8_sign_xor[code >> 8])));
                w = _mm256_xor_ps(w, sm);
                d = _mm256_fmadd_ps(w, _mm256_loadu_ps(xg + b * 8), d);
            }
            acc = _mm256_fmadd_ps(d, _mm256_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = hsum256_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* cp = codes_base + static_cast<size_t>(r) * row_c_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint16_t* cg = cp + g * 8;
            float gdot = 0.0f;
            for (uint32_t b = 0; b < 8; ++b) {
                uint16_t code = cg[b];
                const float* cb = g_e8_cb_f32[code & 0xFFu];
                uint32_t sm = code >> 8;
                for (uint32_t k = 0; k < 8; ++k) {
                    float w = ((sm >> k) & 1u) ? -cb[k] : cb[k];
                    gdot += w * xg[b * 8 + k];
                }
            }
            acc += gdot * fp16_to_f32(sp[g]);
        }
        float v = acc + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#endif
}

// --- W3_LLOYD_G64 (24 bytes/grupo: 16B lo2 + 8B hi1, vpermps en AVX-512/AVX2) ---
void gemv_w3_lloyd_g64_rows(const float* __restrict__ x,
                            const uint8_t* __restrict__ w_base,
                            const uint16_t* __restrict__ s_base,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            uint32_t r0, uint32_t r1, uint32_t in_f,
                            bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6;
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 24;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    const __m512  lut3  = _mm512_load_ps(kLloyd3b);
    const __m512i mask3 = _mm512_set1_epi32(0x03);
    const __m512i bit4  = _mm512_set1_epi32(0x04);

    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* w0 = w_base + static_cast<size_t>(r + 0) * row_w_stride;
        const uint8_t* w1 = w_base + static_cast<size_t>(r + 1) * row_w_stride;
        const uint8_t* w2 = w_base + static_cast<size_t>(r + 2) * row_w_stride;
        const uint8_t* w3 = w_base + static_cast<size_t>(r + 3) * row_w_stride;
        const uint16_t* s0 = s_base + static_cast<size_t>(r + 0) * row_s_stride;
        const uint16_t* s1 = s_base + static_cast<size_t>(r + 1) * row_s_stride;
        const uint16_t* s2 = s_base + static_cast<size_t>(r + 2) * row_s_stride;
        const uint16_t* s3 = s_base + static_cast<size_t>(r + 3) * row_s_stride;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            __m512 x0 = _mm512_loadu_ps(xg);
            __m512 x1 = _mm512_loadu_ps(xg + 16);
            __m512 x2 = _mm512_loadu_ps(xg + 32);
            __m512 x3 = _mm512_loadu_ps(xg + 48);

            auto proc = [&](const uint8_t* wp, uint16_t sh, __m512& acc) {
                const uint8_t* wg = wp + g * 24;
                __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg)));
                uint64_t hi;
                std::memcpy(&hi, wg + 16, sizeof(uint64_t));

                __m512i i0 = _mm512_and_si512(b, mask3);
                i0 = _mm512_mask_or_epi32(i0, static_cast<__mmask16>(hi), i0, bit4);
                __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(b, 2), mask3);
                i1 = _mm512_mask_or_epi32(i1, static_cast<__mmask16>(hi >> 16), i1, bit4);
                __m512i i2 = _mm512_and_si512(_mm512_srli_epi32(b, 4), mask3);
                i2 = _mm512_mask_or_epi32(i2, static_cast<__mmask16>(hi >> 32), i2, bit4);
                __m512i i3 = _mm512_srli_epi32(b, 6);
                i3 = _mm512_mask_or_epi32(i3, static_cast<__mmask16>(hi >> 48), i3, bit4);

                __m512 vs = _mm512_set1_ps(fp16_to_f32(sh));
                acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_permutexvar_ps(i0, lut3), vs), x0, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_permutexvar_ps(i1, lut3), vs), x1, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_permutexvar_ps(i2, lut3), vs), x2, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_permutexvar_ps(i3, lut3), vs), x3, acc);
            };
            proc(w0, s0[g], a0);
            proc(w1, s1[g], a1);
            proc(w2, s2[g], a2);
            proc(w3, s3[g], a3);
        }
        float v0 = _mm512_reduce_add_ps(a0) + (bias ? bias[r + 0] : 0.0f);
        float v1 = _mm512_reduce_add_ps(a1) + (bias ? bias[r + 1] : 0.0f);
        float v2 = _mm512_reduce_add_ps(a2) + (bias ? bias[r + 2] : 0.0f);
        float v3 = _mm512_reduce_add_ps(a3) + (bias ? bias[r + 3] : 0.0f);
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint8_t* wg = wp + g * 24;
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg)));
            uint64_t hi;
            std::memcpy(&hi, wg + 16, sizeof(uint64_t));

            __m512i i0 = _mm512_and_si512(b, mask3);
            i0 = _mm512_mask_or_epi32(i0, static_cast<__mmask16>(hi), i0, bit4);
            __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(b, 2), mask3);
            i1 = _mm512_mask_or_epi32(i1, static_cast<__mmask16>(hi >> 16), i1, bit4);
            __m512i i2 = _mm512_and_si512(_mm512_srli_epi32(b, 4), mask3);
            i2 = _mm512_mask_or_epi32(i2, static_cast<__mmask16>(hi >> 32), i2, bit4);
            __m512i i3 = _mm512_srli_epi32(b, 6);
            i3 = _mm512_mask_or_epi32(i3, static_cast<__mmask16>(hi >> 48), i3, bit4);

            __m512 d = _mm512_mul_ps(_mm512_permutexvar_ps(i0, lut3), _mm512_loadu_ps(xg));
            d = _mm512_fmadd_ps(_mm512_permutexvar_ps(i1, lut3), _mm512_loadu_ps(xg + 16), d);
            d = _mm512_fmadd_ps(_mm512_permutexvar_ps(i2, lut3), _mm512_loadu_ps(xg + 32), d);
            d = _mm512_fmadd_ps(_mm512_permutexvar_ps(i3, lut3), _mm512_loadu_ps(xg + 48), d);
            acc = _mm512_fmadd_ps(d, _mm512_set1_ps(fp16_to_f32(sp[g])), acc);
        }
        float v = _mm512_reduce_add_ps(acc) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint8_t* wg = wp + g * 24;
            uint64_t hi;
            std::memcpy(&hi, wg + 16, sizeof(uint64_t));
            float gdot = 0.0f;
            for (uint32_t b = 0; b < 16; ++b) {
                uint8_t p = wg[b];
                uint32_t i0 = (p & 3u) | (static_cast<uint32_t>((hi >> b) & 1u) << 2);
                uint32_t i1 = ((p >> 2) & 3u) | (static_cast<uint32_t>((hi >> (b + 16)) & 1u) << 2);
                uint32_t i2 = ((p >> 4) & 3u) | (static_cast<uint32_t>((hi >> (b + 32)) & 1u) << 2);
                uint32_t i3 = ((p >> 6) & 3u) | (static_cast<uint32_t>((hi >> (b + 48)) & 1u) << 2);
                gdot += kLloyd3b[i0] * xg[b]
                      + kLloyd3b[i1] * xg[b + 16]
                      + kLloyd3b[i2] * xg[b + 32]
                      + kLloyd3b[i3] * xg[b + 48];
            }
            acc += gdot * fp16_to_f32(sp[g]);
        }
        float v = acc + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#endif
}

// --- W2_LLOYD_G64 (16 bytes/grupo) ---
void gemv_w2_lloyd_g64_rows(const float* __restrict__ x,
                            const uint8_t* __restrict__ w_base,
                            const uint16_t* __restrict__ s_base,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            uint32_t r0, uint32_t r1, uint32_t in_f,
                            bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6;
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 16;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const float* xg = x + (g << 6);
            const uint8_t* wg = wp + g * 16;
            float gdot = 0.0f;
            for (uint32_t b = 0; b < 16; ++b) {
                uint8_t p = wg[b];
                gdot += kLloyd2b[p & 3u] * xg[b]
                      + kLloyd2b[(p >> 2) & 3u] * xg[b + 16]
                      + kLloyd2b[(p >> 4) & 3u] * xg[b + 32]
                      + kLloyd2b[(p >> 6) & 3u] * xg[b + 48];
            }
            acc += gdot * fp16_to_f32(sp[g]);
        }
        float v = acc + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
}

// --- W8_SYM_PC (lm_head [V_act, D] + general per-channel INT8) ---
void gemv_w8_pc_rows(const float* __restrict__ x,
                     const uint8_t* __restrict__ w_base,
                     const uint16_t* __restrict__ s_base,
                     const float* __restrict__ bias,
                     float* __restrict__ out,
                     uint32_t r0, uint32_t r1, uint32_t in_f,
                     bool accumulate) noexcept {
    const int8_t* wi = reinterpret_cast<const int8_t*>(w_base);
#if defined(CODI_ISA_AVX512)
    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const int8_t* w0 = wi + static_cast<size_t>(r + 0) * in_f;
        const int8_t* w1 = wi + static_cast<size_t>(r + 1) * in_f;
        const int8_t* w2 = wi + static_cast<size_t>(r + 2) * in_f;
        const int8_t* w3 = wi + static_cast<size_t>(r + 3) * in_f;

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        uint32_t k = 0;
        for (; k + 16 <= in_f; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k)))), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k)))), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k)))), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k)))), xv, a3);
        }
        float v0 = _mm512_reduce_add_ps(a0);
        float v1 = _mm512_reduce_add_ps(a1);
        float v2 = _mm512_reduce_add_ps(a2);
        float v3 = _mm512_reduce_add_ps(a3);
        for (; k < in_f; ++k) {
            float xv = x[k];
            v0 += w0[k] * xv; v1 += w1[k] * xv; v2 += w2[k] * xv; v3 += w3[k] * xv;
        }
        v0 = v0 * fp16_to_f32(s_base[r + 0]) + (bias ? bias[r + 0] : 0.0f);
        v1 = v1 * fp16_to_f32(s_base[r + 1]) + (bias ? bias[r + 1] : 0.0f);
        v2 = v2 * fp16_to_f32(s_base[r + 2]) + (bias ? bias[r + 2] : 0.0f);
        v3 = v3 * fp16_to_f32(s_base[r + 3]) + (bias ? bias[r + 3] : 0.0f);
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const int8_t* wp = wi + static_cast<size_t>(r) * in_f;
        __m512 acc = _mm512_setzero_ps();
        uint32_t k = 0;
        for (; k + 16 <= in_f; k += 16) {
            __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k))));
            acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + k), acc);
        }
        float v = _mm512_reduce_add_ps(acc);
        for (; k < in_f; ++k) v += wp[k] * x[k];
        v = v * fp16_to_f32(s_base[r]) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#elif defined(CODI_ISA_AVX2)
    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const int8_t* w0 = wi + static_cast<size_t>(r + 0) * in_f;
        const int8_t* w1 = wi + static_cast<size_t>(r + 1) * in_f;
        const int8_t* w2 = wi + static_cast<size_t>(r + 2) * in_f;
        const int8_t* w3 = wi + static_cast<size_t>(r + 3) * in_f;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t k = 0;
        for (; k + 8 <= in_f; k += 8) {
            __m256 xv = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + k)))), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + k)))), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w2 + k)))), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w3 + k)))), xv, a3);
        }
        float v0 = hsum256_ps(a0), v1 = hsum256_ps(a1), v2 = hsum256_ps(a2), v3 = hsum256_ps(a3);
        for (; k < in_f; ++k) {
            float xv = x[k];
            v0 += w0[k] * xv; v1 += w1[k] * xv; v2 += w2[k] * xv; v3 += w3[k] * xv;
        }
        v0 = v0 * fp16_to_f32(s_base[r + 0]) + (bias ? bias[r + 0] : 0.0f);
        v1 = v1 * fp16_to_f32(s_base[r + 1]) + (bias ? bias[r + 1] : 0.0f);
        v2 = v2 * fp16_to_f32(s_base[r + 2]) + (bias ? bias[r + 2] : 0.0f);
        v3 = v3 * fp16_to_f32(s_base[r + 3]) + (bias ? bias[r + 3] : 0.0f);
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const int8_t* wp = wi + static_cast<size_t>(r) * in_f;
        __m256 acc = _mm256_setzero_ps();
        uint32_t k = 0;
        for (; k + 8 <= in_f; k += 8) {
            __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + k))));
            acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + k), acc);
        }
        float v = hsum256_ps(acc);
        for (; k < in_f; ++k) v += wp[k] * x[k];
        v = v * fp16_to_f32(s_base[r]) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const int8_t* wp = wi + static_cast<size_t>(r) * in_f;
        float acc = 0.0f;
        for (uint32_t k = 0; k < in_f; ++k) acc += static_cast<float>(wp[k]) * x[k];
        float v = acc * fp16_to_f32(s_base[r]) + (bias ? bias[r] : 0.0f);
        if (accumulate) out[r] += v; else out[r] = v;
    }
#endif
}

// --- W16_FP16 / FP16 ---
void gemv_fp16_rows(const float* __restrict__ x,
                    const uint8_t* __restrict__ w_base,
                    const float* __restrict__ bias,
                    float* __restrict__ out,
                    uint32_t r0, uint32_t r1, uint32_t in_f,
                    bool accumulate) noexcept {
    const uint16_t* wh = reinterpret_cast<const uint16_t*>(w_base);
#if defined(CODI_ISA_AVX512)
    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t* w0 = wh + static_cast<size_t>(r + 0) * in_f;
        const uint16_t* w1 = wh + static_cast<size_t>(r + 1) * in_f;
        const uint16_t* w2 = wh + static_cast<size_t>(r + 2) * in_f;
        const uint16_t* w3 = wh + static_cast<size_t>(r + 3) * in_f;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        uint32_t k = 0;
        for (; k + 16 <= in_f; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), xv, a3);
        }
        float v0 = _mm512_reduce_add_ps(a0), v1 = _mm512_reduce_add_ps(a1);
        float v2 = _mm512_reduce_add_ps(a2), v3 = _mm512_reduce_add_ps(a3);
        for (; k < in_f; ++k) {
            float xv = x[k];
            v0 += fp16_to_f32(w0[k]) * xv; v1 += fp16_to_f32(w1[k]) * xv;
            v2 += fp16_to_f32(w2[k]) * xv; v3 += fp16_to_f32(w3[k]) * xv;
        }
        if (bias) { v0 += bias[r + 0]; v1 += bias[r + 1]; v2 += bias[r + 2]; v3 += bias[r + 3]; }
        if (accumulate) {
            out[r + 0] += v0; out[r + 1] += v1; out[r + 2] += v2; out[r + 3] += v3;
        } else {
            out[r + 0] = v0;  out[r + 1] = v1;  out[r + 2] = v2;  out[r + 3] = v3;
        }
    }
    for (; r < r1; ++r) {
        const uint16_t* wp = wh + static_cast<size_t>(r) * in_f;
        __m512 acc = _mm512_setzero_ps();
        uint32_t k = 0;
        for (; k + 16 <= in_f; k += 16) {
            acc = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + k))), _mm512_loadu_ps(x + k), acc);
        }
        float v = _mm512_reduce_add_ps(acc);
        for (; k < in_f; ++k) v += fp16_to_f32(wp[k]) * x[k];
        if (bias) v += bias[r];
        if (accumulate) out[r] += v; else out[r] = v;
    }
#elif defined(CODI_ISA_AVX2)
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* wp = wh + static_cast<size_t>(r) * in_f;
        __m256 acc = _mm256_setzero_ps();
        uint32_t k = 0;
        for (; k + 8 <= in_f; k += 8) {
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k))), _mm256_loadu_ps(x + k), acc);
        }
        float v = hsum256_ps(acc);
        for (; k < in_f; ++k) v += fp16_to_f32(wp[k]) * x[k];
        if (bias) v += bias[r];
        if (accumulate) out[r] += v; else out[r] = v;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* wp = wh + static_cast<size_t>(r) * in_f;
        float acc = 0.0f;
        for (uint32_t k = 0; k < in_f; ++k) acc += fp16_to_f32(wp[k]) * x[k];
        if (bias) acc += bias[r];
        if (accumulate) out[r] += acc; else out[r] = acc;
    }
#endif
}

// --- FP32 ---
void gemv_fp32_rows(const float* __restrict__ x,
                    const uint8_t* __restrict__ w_base,
                    const float* __restrict__ bias,
                    float* __restrict__ out,
                    uint32_t r0, uint32_t r1, uint32_t in_f,
                    bool accumulate) noexcept {
    const float* wf = reinterpret_cast<const float*>(w_base);
    for (uint32_t r = r0; r < r1; ++r) {
        const float* wp = wf + static_cast<size_t>(r) * in_f;
        uint32_t k = 0;
        float v = 0.0f;
#if defined(CODI_ISA_AVX512)
        __m512 acc = _mm512_setzero_ps();
        for (; k + 16 <= in_f; k += 16) {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(wp + k), _mm512_loadu_ps(x + k), acc);
        }
        v = _mm512_reduce_add_ps(acc);
#elif defined(CODI_ISA_AVX2)
        __m256 acc = _mm256_setzero_ps();
        for (; k + 8 <= in_f; k += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp + k), _mm256_loadu_ps(x + k), acc);
        }
        v = hsum256_ps(acc);
#endif
        for (; k < in_f; ++k) v += wp[k] * x[k];
        if (bias) v += bias[r];
        if (accumulate) out[r] += v; else out[r] = v;
    }
}

void dispatch_gemv(ThreadPool& pool,
                   const float* x,
                   const CpuTensor& w,
                   float* out,
                   bool accumulate) {
    const uint32_t out_f = w.out_f;
    const uint32_t in_f  = w.in_f;
    // Para matrices muy pequeñas (p.ej. w_ab [64, 2560]), evitar sobrecarga de hilos o limitar hilos
    const uint32_t max_t = (out_f < 64) ? 1u : std::min(pool.num_threads(), (out_f + 3u) / 4u);

    pool.dispatch(max_t, [&](uint32_t tid, uint32_t nt) {
        // Partición contigua alineada a 4 filas para maximizar unroll x4
        const uint32_t blocks = (out_f + 3u) / 4u;
        const uint32_t b0 = (blocks * tid) / nt;
        const uint32_t b1 = (blocks * (tid + 1)) / nt;
        const uint32_t r0 = std::min(b0 * 4u, out_f);
        const uint32_t r1 = std::min(b1 * 4u, out_f);
        if (r0 >= r1) return;

        switch (w.dtype) {
            case fmt::Dtype::W4_SYM_G32:
                gemv_w4_g32_rows(x, w.data, w.scales, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::W4_SYM_G64:
                gemv_w4_g64_rows(x, w.data, w.scales, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::W2_E8_G64:
                gemv_w2_e8_g64_rows(x, w.data, w.scales, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::W3_LLOYD_G64:
                gemv_w3_lloyd_g64_rows(x, w.data, w.scales, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::W2_LLOYD_G64:
                gemv_w2_lloyd_g64_rows(x, w.data, w.scales, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::W8_SYM_PC:
                gemv_w8_pc_rows(x, w.data, w.scales, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::W16_FP16:
            case fmt::Dtype::FP16:
                gemv_fp16_rows(x, w.data, w.bias, out, r0, r1, in_f, accumulate);
                break;
            case fmt::Dtype::FP32:
            default:
                gemv_fp32_rows(x, w.data, w.bias, out, r0, r1, in_f, accumulate);
                break;
        }
    });
}

// ---------------------------------------------------------------------------
// Kernels GEMM batcheados para Prefill (M <= 32 tokens, lee pesos 1 SOLA VEZ!)
// ---------------------------------------------------------------------------

constexpr uint32_t kCpuPrefillTile = 32;

inline void store_row_m(float* __restrict__ out, uint32_t r, uint32_t out_f,
                        uint32_t m0, uint32_t mc, const float* vals,
                        float bval, bool accumulate) noexcept {
    if (accumulate) {
        for (uint32_t t = 0; t < mc; ++t) {
            out[static_cast<size_t>(m0 + t) * out_f + r] += vals[t] + bval;
        }
    } else {
        for (uint32_t t = 0; t < mc; ++t) {
            out[static_cast<size_t>(m0 + t) * out_f + r] = vals[t] + bval;
        }
    }
}

#if defined(CODI_ISA_AVX512)
// Pack X[M, in_f] -> X_pack[in_f / 16, M, 16] para eliminar 4KB L1d aliasing y spills de GPRs!
void pack_x_k16(const float* __restrict__ X, float* __restrict__ X_pack, uint32_t M, uint32_t in_f) noexcept {
    const uint32_t nk = in_f >> 4;
    for (uint32_t k = 0; k < nk; ++k) {
        float* dst = X_pack + static_cast<size_t>(k) * M * 16;
        const uint32_t off = k << 4;
        for (uint32_t t = 0; t < M; ++t) {
            std::memcpy(dst + static_cast<size_t>(t) * 16, X + static_cast<size_t>(t) * in_f + off, 16 * sizeof(float));
        }
    }
}
#endif

// --- GEMM W4_SYM_G32 (X_pack layout [in_f/16, M, 16] en AVX-512) ---
void gemm_w4_g32_rows(const float* __restrict__ X,
                      const float* __restrict__ X_pack,
                      const uint8_t* __restrict__ w_base,
                      const uint16_t* __restrict__ s_base,
                      const float* __restrict__ bias,
                      float* __restrict__ out,
                      uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                      uint32_t M, bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 5;
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 16;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    (void)X;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8  = _mm512_set1_epi32(8);
    const size_t k_stride = static_cast<size_t>(M) * 16;

    auto run_mc = [&](auto mc_tag, uint32_t r, const uint8_t* wp, const uint16_t* sp,
                      uint32_t m0, uint32_t mc_dyn, float bval) {
        constexpr uint32_t MC = decltype(mc_tag)::value;
        const uint32_t mc = (MC > 0) ? MC : mc_dyn;
        constexpr uint32_t CAP = (MC > 0) ? MC : 16u;
        __m512 acc[CAP];
        for (uint32_t t = 0; t < mc; ++t) acc[t] = _mm512_setzero_ps();
        const float* xk0 = X_pack + static_cast<size_t>(m0) * 16;
        for (uint32_t g = 0; g < n_groups; ++g) {
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + g * 16)));
            __m512 vs = _mm512_set1_ps(fp16_to_f32(sp[g]));
            __m512 lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b, mask0f), bias8)), vs);
            __m512 hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b, 4), bias8)), vs);
            const float* xl = xk0 + static_cast<size_t>(g * 2) * k_stride;
            const float* xh = xl + k_stride;
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xl + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xh + t * 16), acc[t]);
            }
        }
        float vals[CAP];
        for (uint32_t t = 0; t < mc; ++t) vals[t] = _mm512_reduce_add_ps(acc[t]);
        store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
    };

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        uint32_t m0 = 0;
        while (m0 + 16 <= M) { run_mc(std::integral_constant<uint32_t, 16>{}, r, wp, sp, m0, 16, bval); m0 += 16; }
        while (m0 + 8  <= M) { run_mc(std::integral_constant<uint32_t, 8>{},  r, wp, sp, m0, 8,  bval); m0 += 8;  }
        if (m0 < M)          { run_mc(std::integral_constant<uint32_t, 0>{},  r, wp, sp, m0, M - m0, bval); }
    }
#elif defined(CODI_ISA_AVX2)
    (void)X_pack;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bias8  = _mm256_set1_epi32(8);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            const uint32_t mc = std::min(8u, M - m0);
            __m256 acc[8];
            const float* xp[8];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm256_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint8_t* wg = wp + g * 16;
                __m256 vs  = _mm256_set1_ps(fp16_to_f32(sp[g]));
                __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wg)));
                __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wg + 8)));
                __m256 lo0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b0, mask0f), bias8)), vs);
                __m256 hi0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b0, 4), bias8)), vs);
                __m256 lo1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b1, mask0f), bias8)), vs);
                __m256 hi1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b1, 4), bias8)), vs);
                const uint32_t off = g << 5;
                for (uint32_t t = 0; t < mc; ++t) {
                    const float* xg = xp[t] + off;
                    acc[t] = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(xg),      acc[t]);
                    acc[t] = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(xg + 8),  acc[t]);
                    acc[t] = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(xg + 16), acc[t]);
                    acc[t] = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(xg + 24), acc[t]);
                }
            }
            float vals[8];
            for (uint32_t t = 0; t < mc; ++t) vals[t] = hsum256_ps(acc[t]);
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
    }
#else
    (void)X_pack;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        float vals[kCpuPrefillTile] = {};
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wp + g * 16;
            const float sc = fp16_to_f32(sp[g]);
            float wf[32];
            for (uint32_t b = 0; b < 16; ++b) {
                uint8_t byte = wg[b];
                wf[b]      = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * sc;
                wf[b + 16] = static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8) * sc;
            }
            const uint32_t off = g << 5;
            for (uint32_t t = 0; t < M; ++t) {
                const float* xg = X + static_cast<size_t>(t) * in_f + off;
                float s = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) s += wf[k] * xg[k];
                vals[t] += s;
            }
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
    }
#endif
}

// --- GEMM W4_SYM_G64 ---
void gemm_w4_g64_rows(const float* __restrict__ X,
                      const float* __restrict__ X_pack,
                      const uint8_t* __restrict__ w_base,
                      const uint16_t* __restrict__ s_base,
                      const float* __restrict__ bias,
                      float* __restrict__ out,
                      uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                      uint32_t M, bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6;
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 32;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    (void)X;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias8  = _mm512_set1_epi32(8);
    const size_t k_stride = static_cast<size_t>(M) * 16;

    auto run_mc = [&](auto mc_tag, uint32_t r, const uint8_t* wp, const uint16_t* sp,
                      uint32_t m0, uint32_t mc_dyn, float bval) {
        constexpr uint32_t MC = decltype(mc_tag)::value;
        const uint32_t mc = (MC > 0) ? MC : mc_dyn;
        constexpr uint32_t CAP = (MC > 0) ? MC : 16u;
        __m512 acc[CAP];
        for (uint32_t t = 0; t < mc; ++t) acc[t] = _mm512_setzero_ps();
        const float* xk0 = X_pack + static_cast<size_t>(m0) * 16;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wp + g * 32;
            __m512 vs  = _mm512_set1_ps(fp16_to_f32(sp[g]));
            __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg)));
            __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg + 16)));
            __m512 lo0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b0, mask0f), bias8)), vs);
            __m512 hi0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b0, 4), bias8)), vs);
            __m512 lo1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b1, mask0f), bias8)), vs);
            __m512 hi1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b1, 4), bias8)), vs);
            const float* x0 = xk0 + static_cast<size_t>(g * 4) * k_stride;
            const float* x1 = x0 + k_stride;
            const float* x2 = x1 + k_stride;
            const float* x3 = x2 + k_stride;
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_fmadd_ps(lo0, _mm512_loadu_ps(x0 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(lo1, _mm512_loadu_ps(x1 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(hi0, _mm512_loadu_ps(x2 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(hi1, _mm512_loadu_ps(x3 + t * 16), acc[t]);
            }
        }
        float vals[CAP];
        for (uint32_t t = 0; t < mc; ++t) vals[t] = _mm512_reduce_add_ps(acc[t]);
        store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
    };

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        uint32_t m0 = 0;
        while (m0 + 16 <= M) { run_mc(std::integral_constant<uint32_t, 16>{}, r, wp, sp, m0, 16, bval); m0 += 16; }
        while (m0 + 8  <= M) { run_mc(std::integral_constant<uint32_t, 8>{},  r, wp, sp, m0, 8,  bval); m0 += 8;  }
        if (m0 < M)          { run_mc(std::integral_constant<uint32_t, 0>{},  r, wp, sp, m0, M - m0, bval); }
    }
#elif defined(CODI_ISA_AVX2)
    (void)X_pack;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bias8  = _mm256_set1_epi32(8);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            const uint32_t mc = std::min(8u, M - m0);
            __m256 acc[8];
            const float* xp[8];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm256_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint8_t* wg = wp + g * 32;
                __m256 vs = _mm256_set1_ps(fp16_to_f32(sp[g]));
                const uint32_t off = g << 6;
                for (uint32_t q = 0; q < 4; ++q) {
                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wg + q * 8)));
                    __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b, mask0f), bias8)), vs);
                    __m256 hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b, 4), bias8)), vs);
                    for (uint32_t t = 0; t < mc; ++t) {
                        const float* xg = xp[t] + off;
                        acc[t] = _mm256_fmadd_ps(lo, _mm256_loadu_ps(xg + q * 8),      acc[t]);
                        acc[t] = _mm256_fmadd_ps(hi, _mm256_loadu_ps(xg + 32 + q * 8), acc[t]);
                    }
                }
            }
            float vals[8];
            for (uint32_t t = 0; t < mc; ++t) vals[t] = hsum256_ps(acc[t]);
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
    }
#else
    (void)X_pack;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        float vals[kCpuPrefillTile] = {};
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wp + g * 32;
            const float sc = fp16_to_f32(sp[g]);
            float wf[64];
            for (uint32_t b = 0; b < 32; ++b) {
                uint8_t byte = wg[b];
                wf[b]      = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * sc;
                wf[b + 32] = static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8) * sc;
            }
            const uint32_t off = g << 6;
            for (uint32_t t = 0; t < M; ++t) {
                const float* xg = X + static_cast<size_t>(t) * in_f + off;
                float s = 0.0f;
                for (uint32_t k = 0; k < 64; ++k) s += wf[k] * xg[k];
                vals[t] += s;
            }
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
    }
#endif
}

// --- GEMM W2_E8_G64 ---
void gemm_w2_e8_g64_rows(const float* __restrict__ X,
                         const float* __restrict__ X_pack,
                         const uint8_t* __restrict__ w_base,
                         const uint16_t* __restrict__ s_base,
                         const float* __restrict__ bias,
                         float* __restrict__ out,
                         uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                         uint32_t M, bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6;
    const uint16_t* codes_base = reinterpret_cast<const uint16_t*>(w_base);
    const size_t row_c_stride = static_cast<size_t>(n_groups) * 8;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    (void)X;
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const size_t k_stride = static_cast<size_t>(M) * 16;
    auto decode16 = [&](uint16_t c0, uint16_t c1, __m512 vs) noexcept -> __m512 {
        __m256 v0 = _mm256_load_ps(g_e8_cb_f32[c0 & 0xFFu]);
        __m256 v1 = _mm256_load_ps(g_e8_cb_f32[c1 & 0xFFu]);
        __m512 v  = _mm512_insertf32x8(_mm512_castps256_ps512(v0), v1, 1);
        __mmask16 m = static_cast<__mmask16>((c0 >> 8) | ((c1 >> 8) << 8));
        __m512i vi = _mm512_castps_si512(v);
        vi = _mm512_mask_xor_epi32(vi, m, vi, sign_bit);
        return _mm512_mul_ps(_mm512_castsi512_ps(vi), vs);
    };

    auto run_mc = [&](auto mc_tag, uint32_t r, const uint16_t* cp, const uint16_t* sp,
                      uint32_t m0, uint32_t mc_dyn, float bval) {
        constexpr uint32_t MC = decltype(mc_tag)::value;
        const uint32_t mc = (MC > 0) ? MC : mc_dyn;
        constexpr uint32_t CAP = (MC > 0) ? MC : 16u;
        __m512 acc[CAP];
        for (uint32_t t = 0; t < mc; ++t) acc[t] = _mm512_setzero_ps();
        const float* xk0 = X_pack + static_cast<size_t>(m0) * 16;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint16_t* cg = cp + g * 8;
            __m512 vs = _mm512_set1_ps(fp16_to_f32(sp[g]));
            __m512 w0 = decode16(cg[0], cg[1], vs);
            __m512 w1 = decode16(cg[2], cg[3], vs);
            __m512 w2 = decode16(cg[4], cg[5], vs);
            __m512 w3 = decode16(cg[6], cg[7], vs);
            const float* x0 = xk0 + static_cast<size_t>(g * 4) * k_stride;
            const float* x1 = x0 + k_stride;
            const float* x2 = x1 + k_stride;
            const float* x3 = x2 + k_stride;
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x0 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x1 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(x2 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(x3 + t * 16), acc[t]);
            }
        }
        float vals[CAP];
        for (uint32_t t = 0; t < mc; ++t) vals[t] = _mm512_reduce_add_ps(acc[t]);
        store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
    };

    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* cp = codes_base + static_cast<size_t>(r) * row_c_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        uint32_t m0 = 0;
        while (m0 + 16 <= M) { run_mc(std::integral_constant<uint32_t, 16>{}, r, cp, sp, m0, 16, bval); m0 += 16; }
        while (m0 + 8  <= M) { run_mc(std::integral_constant<uint32_t, 8>{},  r, cp, sp, m0, 8,  bval); m0 += 8;  }
        if (m0 < M)          { run_mc(std::integral_constant<uint32_t, 0>{},  r, cp, sp, m0, M - m0, bval); }
    }
#elif defined(CODI_ISA_AVX2)
    (void)X_pack;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* cp = codes_base + static_cast<size_t>(r) * row_c_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            const uint32_t mc = std::min(8u, M - m0);
            __m256 acc[8];
            const float* xp[8];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm256_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint16_t* cg = cp + g * 8;
                __m256 vs = _mm256_set1_ps(fp16_to_f32(sp[g]));
                const uint32_t off = g << 6;
                for (uint32_t b = 0; b < 8; ++b) {
                    uint16_t code = cg[b];
                    __m256 w = _mm256_load_ps(g_e8_cb_f32[code & 0xFFu]);
                    __m256 sm = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(g_e8_sign_xor[code >> 8])));
                    w = _mm256_mul_ps(_mm256_xor_ps(w, sm), vs);
                    for (uint32_t t = 0; t < mc; ++t) {
                        acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp[t] + off + b * 8), acc[t]);
                    }
                }
            }
            float vals[8];
            for (uint32_t t = 0; t < mc; ++t) vals[t] = hsum256_ps(acc[t]);
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
    }
#else
    (void)X_pack;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* cp = codes_base + static_cast<size_t>(r) * row_c_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        float vals[kCpuPrefillTile] = {};
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint16_t* cg = cp + g * 8;
            const float sc = fp16_to_f32(sp[g]);
            float wf[64];
            for (uint32_t b = 0; b < 8; ++b) {
                uint16_t code = cg[b];
                const float* cb = g_e8_cb_f32[code & 0xFFu];
                uint32_t sm = code >> 8;
                for (uint32_t k = 0; k < 8; ++k) {
                    wf[b * 8 + k] = (((sm >> k) & 1u) ? -cb[k] : cb[k]) * sc;
                }
            }
            const uint32_t off = g << 6;
            for (uint32_t t = 0; t < M; ++t) {
                const float* xg = X + static_cast<size_t>(t) * in_f + off;
                float s = 0.0f;
                for (uint32_t k = 0; k < 64; ++k) s += wf[k] * xg[k];
                vals[t] += s;
            }
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
    }
#endif
}

// --- GEMM W3_LLOYD_G64 ---
void gemm_w3_lloyd_g64_rows(const float* __restrict__ X,
                            const float* __restrict__ X_pack,
                            const uint8_t* __restrict__ w_base,
                            const uint16_t* __restrict__ s_base,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                            uint32_t M, bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6;
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 24;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

#if defined(CODI_ISA_AVX512)
    (void)X;
    const __m512  lut3  = _mm512_load_ps(kLloyd3b);
    const __m512i mask3 = _mm512_set1_epi32(0x03);
    const __m512i bit4  = _mm512_set1_epi32(0x04);
    const size_t k_stride = static_cast<size_t>(M) * 16;

    auto run_mc = [&](auto mc_tag, uint32_t r, const uint8_t* wp, const uint16_t* sp,
                      uint32_t m0, uint32_t mc_dyn, float bval) {
        constexpr uint32_t MC = decltype(mc_tag)::value;
        const uint32_t mc = (MC > 0) ? MC : mc_dyn;
        constexpr uint32_t CAP = (MC > 0) ? MC : 16u;
        __m512 acc[CAP];
        for (uint32_t t = 0; t < mc; ++t) acc[t] = _mm512_setzero_ps();
        const float* xk0 = X_pack + static_cast<size_t>(m0) * 16;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wp + g * 24;
            __m512 vs = _mm512_set1_ps(fp16_to_f32(sp[g]));
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg)));
            uint64_t hi;
            std::memcpy(&hi, wg + 16, sizeof(uint64_t));

            __m512i i0 = _mm512_and_si512(b, mask3);
            i0 = _mm512_mask_or_epi32(i0, static_cast<__mmask16>(hi), i0, bit4);
            __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(b, 2), mask3);
            i1 = _mm512_mask_or_epi32(i1, static_cast<__mmask16>(hi >> 16), i1, bit4);
            __m512i i2 = _mm512_and_si512(_mm512_srli_epi32(b, 4), mask3);
            i2 = _mm512_mask_or_epi32(i2, static_cast<__mmask16>(hi >> 32), i2, bit4);
            __m512i i3 = _mm512_srli_epi32(b, 6);
            i3 = _mm512_mask_or_epi32(i3, static_cast<__mmask16>(hi >> 48), i3, bit4);

            __m512 w0 = _mm512_mul_ps(_mm512_permutexvar_ps(i0, lut3), vs);
            __m512 w1 = _mm512_mul_ps(_mm512_permutexvar_ps(i1, lut3), vs);
            __m512 w2 = _mm512_mul_ps(_mm512_permutexvar_ps(i2, lut3), vs);
            __m512 w3 = _mm512_mul_ps(_mm512_permutexvar_ps(i3, lut3), vs);
            const float* x0 = xk0 + static_cast<size_t>(g * 4) * k_stride;
            const float* x1 = x0 + k_stride;
            const float* x2 = x1 + k_stride;
            const float* x3 = x2 + k_stride;
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x0 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x1 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(x2 + t * 16), acc[t]);
                acc[t] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(x3 + t * 16), acc[t]);
            }
        }
        float vals[CAP];
        for (uint32_t t = 0; t < mc; ++t) vals[t] = _mm512_reduce_add_ps(acc[t]);
        store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
    };

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        uint32_t m0 = 0;
        while (m0 + 16 <= M) { run_mc(std::integral_constant<uint32_t, 16>{}, r, wp, sp, m0, 16, bval); m0 += 16; }
        while (m0 + 8  <= M) { run_mc(std::integral_constant<uint32_t, 8>{},  r, wp, sp, m0, 8,  bval); m0 += 8;  }
        if (m0 < M)          { run_mc(std::integral_constant<uint32_t, 0>{},  r, wp, sp, m0, M - m0, bval); }
    }
#else
    (void)X_pack;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        float vals[kCpuPrefillTile] = {};
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wp + g * 24;
            const float sc = fp16_to_f32(sp[g]);
            uint64_t hi;
            std::memcpy(&hi, wg + 16, sizeof(uint64_t));
            float wf[64];
            for (uint32_t b = 0; b < 16; ++b) {
                uint8_t p = wg[b];
                wf[b]      = kLloyd3b[(p & 3u) | (static_cast<uint32_t>((hi >> b) & 1u) << 2)] * sc;
                wf[b + 16] = kLloyd3b[((p >> 2) & 3u) | (static_cast<uint32_t>((hi >> (b + 16)) & 1u) << 2)] * sc;
                wf[b + 32] = kLloyd3b[((p >> 4) & 3u) | (static_cast<uint32_t>((hi >> (b + 32)) & 1u) << 2)] * sc;
                wf[b + 48] = kLloyd3b[((p >> 6) & 3u) | (static_cast<uint32_t>((hi >> (b + 48)) & 1u) << 2)] * sc;
            }
            const uint32_t off = g << 6;
            for (uint32_t t = 0; t < M; ++t) {
                const float* xg = X + static_cast<size_t>(t) * in_f + off;
                float s = 0.0f;
                for (uint32_t k = 0; k < 64; ++k) s += wf[k] * xg[k];
                vals[t] += s;
            }
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
    }
#endif
}

// --- GEMM W2_LLOYD_G64 ---
void gemm_w2_lloyd_g64_rows(const float* __restrict__ X,
                            const uint8_t* __restrict__ w_base,
                            const uint16_t* __restrict__ s_base,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                            uint32_t M, bool accumulate) noexcept {
    const uint32_t n_groups = in_f >> 6;
    const size_t row_w_stride = static_cast<size_t>(n_groups) * 16;
    const size_t row_s_stride = static_cast<size_t>(n_groups);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wp  = w_base + static_cast<size_t>(r) * row_w_stride;
        const uint16_t* sp = s_base + static_cast<size_t>(r) * row_s_stride;
        const float bval   = bias ? bias[r] : 0.0f;
        float vals[kCpuPrefillTile] = {};
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wp + g * 16;
            const float sc = fp16_to_f32(sp[g]);
            float wf[64];
            for (uint32_t b = 0; b < 16; ++b) {
                uint8_t p = wg[b];
                wf[b]      = kLloyd2b[p & 3u] * sc;
                wf[b + 16] = kLloyd2b[(p >> 2) & 3u] * sc;
                wf[b + 32] = kLloyd2b[(p >> 4) & 3u] * sc;
                wf[b + 48] = kLloyd2b[(p >> 6) & 3u] * sc;
            }
            const uint32_t off = g << 6;
            for (uint32_t t = 0; t < M; ++t) {
                const float* xg = X + static_cast<size_t>(t) * in_f + off;
                float s = 0.0f;
                for (uint32_t k = 0; k < 64; ++k) s += wf[k] * xg[k];
                vals[t] += s;
            }
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
    }
}

// --- GEMM W8_SYM_PC (usa X_pack en AVX-512 para lm_head batcheado ultra-rápido) ---
void gemm_w8_pc_rows(const float* __restrict__ X,
                     const float* __restrict__ X_pack,
                     const uint8_t* __restrict__ w_base,
                     const uint16_t* __restrict__ s_base,
                     const float* __restrict__ bias,
                     float* __restrict__ out,
                     uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                     uint32_t M, bool accumulate) noexcept {
    const int8_t* wi = reinterpret_cast<const int8_t*>(w_base);
#if defined(CODI_ISA_AVX512)
    if (X_pack && (in_f & 15u) == 0) {
        (void)X;
        const uint32_t nk = in_f >> 4;
        const size_t k_stride = static_cast<size_t>(M) * 16;
        for (uint32_t r = r0; r < r1; ++r) {
            const int8_t* wp = wi + static_cast<size_t>(r) * in_f;
            const float sc   = fp16_to_f32(s_base[r]);
            const float bval = bias ? bias[r] : 0.0f;
            for (uint32_t m0 = 0; m0 < M; m0 += 16) {
                const uint32_t mc = std::min(16u, M - m0);
                __m512 acc[16];
                for (uint32_t t = 0; t < mc; ++t) acc[t] = _mm512_setzero_ps();
                const float* xk0 = X_pack + static_cast<size_t>(m0) * 16;
                for (uint32_t k = 0; k < nk; ++k) {
                    __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + (k << 4)))));
                    const float* xk = xk0 + static_cast<size_t>(k) * k_stride;
                    for (uint32_t t = 0; t < mc; ++t) {
                        acc[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(xk + t * 16), acc[t]);
                    }
                }
                float vals[16];
                for (uint32_t t = 0; t < mc; ++t) vals[t] = _mm512_reduce_add_ps(acc[t]) * sc;
                store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
            }
        }
        return;
    }
#else
    (void)X_pack;
#endif
    for (uint32_t r = r0; r < r1; ++r) {
        const int8_t* wp = wi + static_cast<size_t>(r) * in_f;
        const float sc   = fp16_to_f32(s_base[r]);
        const float bval = bias ? bias[r] : 0.0f;
#if defined(CODI_ISA_AVX512)
        for (uint32_t m0 = 0; m0 < M; m0 += 16) {
            const uint32_t mc = std::min(16u, M - m0);
            __m512 acc[16];
            const float* xp[16];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            uint32_t k = 0;
            for (; k + 16 <= in_f; k += 16) {
                __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k))));
                for (uint32_t t = 0; t < mc; ++t) {
                    acc[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(xp[t] + k), acc[t]);
                }
            }
            float vals[16];
            for (uint32_t t = 0; t < mc; ++t) {
                float v = _mm512_reduce_add_ps(acc[t]);
                for (uint32_t kk = k; kk < in_f; ++kk) v += static_cast<float>(wp[kk]) * xp[t][kk];
                vals[t] = v * sc;
            }
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
#elif defined(CODI_ISA_AVX2)
        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            const uint32_t mc = std::min(8u, M - m0);
            __m256 acc[8];
            const float* xp[8];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm256_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            uint32_t k = 0;
            for (; k + 8 <= in_f; k += 8) {
                __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + k))));
                for (uint32_t t = 0; t < mc; ++t) {
                    acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp[t] + k), acc[t]);
                }
            }
            float vals[8];
            for (uint32_t t = 0; t < mc; ++t) {
                float v = hsum256_ps(acc[t]);
                for (uint32_t kk = k; kk < in_f; ++kk) v += static_cast<float>(wp[kk]) * xp[t][kk];
                vals[t] = v * sc;
            }
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
#else
        float vals[kCpuPrefillTile] = {};
        for (uint32_t k = 0; k < in_f; ++k) {
            float wv = static_cast<float>(wp[k]) * sc;
            for (uint32_t t = 0; t < M; ++t) vals[t] += wv * X[static_cast<size_t>(t) * in_f + k];
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
#endif
    }
}

// --- GEMM W16_FP16 / FP16 ---
void gemm_fp16_rows(const float* __restrict__ X,
                    const uint8_t* __restrict__ w_base,
                    const float* __restrict__ bias,
                    float* __restrict__ out,
                    uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                    uint32_t M, bool accumulate) noexcept {
    const uint16_t* wh = reinterpret_cast<const uint16_t*>(w_base);
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t* wp = wh + static_cast<size_t>(r) * in_f;
        const float bval   = bias ? bias[r] : 0.0f;
#if defined(CODI_ISA_AVX512)
        for (uint32_t m0 = 0; m0 < M; m0 += 16) {
            const uint32_t mc = std::min(16u, M - m0);
            __m512 acc[16];
            const float* xp[16];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            uint32_t k = 0;
            for (; k + 16 <= in_f; k += 16) {
                __m512 wf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + k)));
                for (uint32_t t = 0; t < mc; ++t) {
                    acc[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(xp[t] + k), acc[t]);
                }
            }
            float vals[16];
            for (uint32_t t = 0; t < mc; ++t) {
                float v = _mm512_reduce_add_ps(acc[t]);
                for (uint32_t kk = k; kk < in_f; ++kk) v += fp16_to_f32(wp[kk]) * xp[t][kk];
                vals[t] = v;
            }
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
#elif defined(CODI_ISA_AVX2)
        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            const uint32_t mc = std::min(8u, M - m0);
            __m256 acc[8];
            const float* xp[8];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm256_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            uint32_t k = 0;
            for (; k + 8 <= in_f; k += 8) {
                __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k)));
                for (uint32_t t = 0; t < mc; ++t) {
                    acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp[t] + k), acc[t]);
                }
            }
            float vals[8];
            for (uint32_t t = 0; t < mc; ++t) {
                float v = hsum256_ps(acc[t]);
                for (uint32_t kk = k; kk < in_f; ++kk) v += fp16_to_f32(wp[kk]) * xp[t][kk];
                vals[t] = v;
            }
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
#else
        float vals[kCpuPrefillTile] = {};
        for (uint32_t k = 0; k < in_f; ++k) {
            float wv = fp16_to_f32(wp[k]);
            for (uint32_t t = 0; t < M; ++t) vals[t] += wv * X[static_cast<size_t>(t) * in_f + k];
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
#endif
    }
}

// --- GEMM FP32 ---
void gemm_fp32_rows(const float* __restrict__ X,
                    const uint8_t* __restrict__ w_base,
                    const float* __restrict__ bias,
                    float* __restrict__ out,
                    uint32_t r0, uint32_t r1, uint32_t in_f, uint32_t out_f,
                    uint32_t M, bool accumulate) noexcept {
    const float* wf = reinterpret_cast<const float*>(w_base);
    for (uint32_t r = r0; r < r1; ++r) {
        const float* wp  = wf + static_cast<size_t>(r) * in_f;
        const float bval = bias ? bias[r] : 0.0f;
#if defined(CODI_ISA_AVX512)
        for (uint32_t m0 = 0; m0 < M; m0 += 16) {
            const uint32_t mc = std::min(16u, M - m0);
            __m512 acc[16];
            const float* xp[16];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm512_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            uint32_t k = 0;
            for (; k + 16 <= in_f; k += 16) {
                __m512 wv = _mm512_loadu_ps(wp + k);
                for (uint32_t t = 0; t < mc; ++t) {
                    acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xp[t] + k), acc[t]);
                }
            }
            float vals[16];
            for (uint32_t t = 0; t < mc; ++t) {
                float v = _mm512_reduce_add_ps(acc[t]);
                for (uint32_t kk = k; kk < in_f; ++kk) v += wp[kk] * xp[t][kk];
                vals[t] = v;
            }
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
#elif defined(CODI_ISA_AVX2)
        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            const uint32_t mc = std::min(8u, M - m0);
            __m256 acc[8];
            const float* xp[8];
            for (uint32_t t = 0; t < mc; ++t) {
                acc[t] = _mm256_setzero_ps();
                xp[t]  = X + static_cast<size_t>(m0 + t) * in_f;
            }
            uint32_t k = 0;
            for (; k + 8 <= in_f; k += 8) {
                __m256 wv = _mm256_loadu_ps(wp + k);
                for (uint32_t t = 0; t < mc; ++t) {
                    acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp[t] + k), acc[t]);
                }
            }
            float vals[8];
            for (uint32_t t = 0; t < mc; ++t) {
                float v = hsum256_ps(acc[t]);
                for (uint32_t kk = k; kk < in_f; ++kk) v += wp[kk] * xp[t][kk];
                vals[t] = v;
            }
            store_row_m(out, r, out_f, m0, mc, vals, bval, accumulate);
        }
#else
        float vals[kCpuPrefillTile] = {};
        for (uint32_t k = 0; k < in_f; ++k) {
            float wv = wp[k];
            for (uint32_t t = 0; t < M; ++t) vals[t] += wv * X[static_cast<size_t>(t) * in_f + k];
        }
        store_row_m(out, r, out_f, 0, M, vals, bval, accumulate);
#endif
    }
}

void dispatch_gemm_batch(ThreadPool& pool,
                         const float* X,
                         float* X_pack,
                         const CpuTensor& w,
                         float* out,
                         uint32_t M,
                         bool accumulate) {
    if (M == 1) {
        dispatch_gemv(pool, X, w, out, accumulate);
        return;
    }
    const uint32_t out_f = w.out_f;
    const uint32_t in_f  = w.in_f;
#if defined(CODI_ISA_AVX512)
    if (X_pack && (in_f & 15u) == 0 &&
        (w.dtype == fmt::Dtype::W4_SYM_G32 || w.dtype == fmt::Dtype::W4_SYM_G64 ||
         w.dtype == fmt::Dtype::W2_E8_G64 || w.dtype == fmt::Dtype::W3_LLOYD_G64 ||
         w.dtype == fmt::Dtype::W8_SYM_PC)) {
        pack_x_k16(X, X_pack, M, in_f);
    }
#else
    (void)X_pack;
#endif
    const uint32_t max_t = (out_f < 32) ? 1u : std::min(pool.num_threads(), out_f);

    pool.dispatch(max_t, [&](uint32_t tid, uint32_t nt) {
        const uint32_t r0 = (out_f * tid) / nt;
        const uint32_t r1 = (out_f * (tid + 1)) / nt;
        if (r0 >= r1) return;

        switch (w.dtype) {
            case fmt::Dtype::W4_SYM_G32:
                gemm_w4_g32_rows(X, X_pack, w.data, w.scales, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::W4_SYM_G64:
                gemm_w4_g64_rows(X, X_pack, w.data, w.scales, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::W2_E8_G64:
                gemm_w2_e8_g64_rows(X, X_pack, w.data, w.scales, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::W3_LLOYD_G64:
                gemm_w3_lloyd_g64_rows(X, X_pack, w.data, w.scales, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::W2_LLOYD_G64:
                gemm_w2_lloyd_g64_rows(X, w.data, w.scales, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::W8_SYM_PC:
                gemm_w8_pc_rows(X, X_pack, w.data, w.scales, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::W16_FP16:
            case fmt::Dtype::FP16:
                gemm_fp16_rows(X, w.data, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
            case fmt::Dtype::FP32:
            default:
                gemm_fp32_rows(X, w.data, w.bias, out, r0, r1, in_f, out_f, M, accumulate);
                break;
        }
    });
}

// ---------------------------------------------------------------------------
// Helpers SIMD para QSA (dot INT8 y acumulación V INT8)
// ---------------------------------------------------------------------------

// Helper GQA: 4 cabezas Q comparten 1 carga de K_i8 o V_i8 (4x menos ancho de banda DRAM!)
inline void dot4_f32_i8(const float* __restrict__ q0,
                        const float* __restrict__ q1,
                        const float* __restrict__ q2,
                        const float* __restrict__ q3,
                        const int8_t* __restrict__ k,
                        uint32_t d,
                        float out4[4]) noexcept {
    uint32_t i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (; i + 16 <= d; i += 16) {
        __m512 kf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + i))));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + i), kf, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + i), kf, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + i), kf, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + i), kf, a3);
    }
    out4[0] = _mm512_reduce_add_ps(a0);
    out4[1] = _mm512_reduce_add_ps(a1);
    out4[2] = _mm512_reduce_add_ps(a2);
    out4[3] = _mm512_reduce_add_ps(a3);
#elif defined(CODI_ISA_AVX2)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (; i + 8 <= d; i += 8) {
        __m256 kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + i))));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i), kf, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i), kf, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i), kf, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i), kf, a3);
    }
    out4[0] = hsum256_ps(a0); out4[1] = hsum256_ps(a1); out4[2] = hsum256_ps(a2); out4[3] = hsum256_ps(a3);
#else
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
    for (; i < d; ++i) {
        float kf = static_cast<float>(k[i]);
        out4[0] += q0[i] * kf; out4[1] += q1[i] * kf; out4[2] += q2[i] * kf; out4[3] += q3[i] * kf;
    }
}

inline void axpy4_i8(float* __restrict__ o0,
                     float* __restrict__ o1,
                     float* __restrict__ o2,
                     float* __restrict__ o3,
                     const int8_t* __restrict__ v,
                     float w0, float w1, float w2, float w3,
                     uint32_t d) noexcept {
    uint32_t i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 vw0 = _mm512_set1_ps(w0), vw1 = _mm512_set1_ps(w1), vw2 = _mm512_set1_ps(w2), vw3 = _mm512_set1_ps(w3);
    for (; i + 16 <= d; i += 16) {
        __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i))));
        _mm512_storeu_ps(o0 + i, _mm512_fmadd_ps(vw0, vf, _mm512_loadu_ps(o0 + i)));
        _mm512_storeu_ps(o1 + i, _mm512_fmadd_ps(vw1, vf, _mm512_loadu_ps(o1 + i)));
        _mm512_storeu_ps(o2 + i, _mm512_fmadd_ps(vw2, vf, _mm512_loadu_ps(o2 + i)));
        _mm512_storeu_ps(o3 + i, _mm512_fmadd_ps(vw3, vf, _mm512_loadu_ps(o3 + i)));
    }
#elif defined(CODI_ISA_AVX2)
    __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2), vw3 = _mm256_set1_ps(w3);
    for (; i + 8 <= d; i += 8) {
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v + i))));
        _mm256_storeu_ps(o0 + i, _mm256_fmadd_ps(vw0, vf, _mm256_loadu_ps(o0 + i)));
        _mm256_storeu_ps(o1 + i, _mm256_fmadd_ps(vw1, vf, _mm256_loadu_ps(o1 + i)));
        _mm256_storeu_ps(o2 + i, _mm256_fmadd_ps(vw2, vf, _mm256_loadu_ps(o2 + i)));
        _mm256_storeu_ps(o3 + i, _mm256_fmadd_ps(vw3, vf, _mm256_loadu_ps(o3 + i)));
    }
#endif
    for (; i < d; ++i) {
        float vf = static_cast<float>(v[i]);
        o0[i] += w0 * vf; o1[i] += w1 * vf; o2[i] += w2 * vf; o3[i] += w3 * vf;
    }
}

inline float dot_f32_i8(const float* __restrict__ q, const int8_t* __restrict__ k, uint32_t d) noexcept {
    uint32_t i = 0;
    float res = 0.0f;
#if defined(CODI_ISA_AVX512)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= d; i += 16) {
        __m512 kf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + i))));
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), kf, acc);
    }
    res = _mm512_reduce_add_ps(acc);
#elif defined(CODI_ISA_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= d; i += 8) {
        __m256 kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + i))));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), kf, acc);
    }
    res = hsum256_ps(acc);
#endif
    for (; i < d; ++i) res += q[i] * static_cast<float>(k[i]);
    return res;
}

inline void axpy_i8(float* __restrict__ acc, const int8_t* __restrict__ v, float w, uint32_t d) noexcept {
    uint32_t i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 vw = _mm512_set1_ps(w);
    for (; i + 16 <= d; i += 16) {
        __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i))));
        __m512 a  = _mm512_loadu_ps(acc + i);
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, vf, a));
    }
#elif defined(CODI_ISA_AVX2)
    __m256 vw = _mm256_set1_ps(w);
    for (; i + 8 <= d; i += 8) {
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v + i))));
        __m256 a  = _mm256_loadu_ps(acc + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, vf, a));
    }
#endif
    for (; i < d; ++i) acc[i] += w * static_cast<float>(v[i]);
}

inline float dot_f32_f32(const float* __restrict__ a, const float* __restrict__ b, uint32_t d) noexcept {
    uint32_t i = 0;
    float res = 0.0f;
#if defined(CODI_ISA_AVX512)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= d; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    res = _mm512_reduce_add_ps(acc);
#elif defined(CODI_ISA_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= d; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    res = hsum256_ps(acc);
#endif
    for (; i < d; ++i) res += a[i] * b[i];
    return res;
}

inline void axpy_f32(float* __restrict__ acc, const float* __restrict__ v, float w, uint32_t d) noexcept {
    uint32_t i = 0;
#if defined(CODI_ISA_AVX512)
    __m512 vw = _mm512_set1_ps(w);
    for (; i + 16 <= d; i += 16) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + i), _mm512_loadu_ps(acc + i)));
    }
#elif defined(CODI_ISA_AVX2)
    __m256 vw = _mm256_set1_ps(w);
    for (; i + 8 <= d; i += 8) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), _mm256_loadu_ps(acc + i)));
    }
#endif
    for (; i < d; ++i) acc[i] += w * v[i];
}

// ---------------------------------------------------------------------------
// Detección de nombre de CPU y núcleos físicos
// ---------------------------------------------------------------------------

std::string detect_cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string val = line.substr(pos + 1);
                while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
                return val;
            }
        }
    }
    return "x86_64 CPU";
}

uint32_t detect_default_threads() {
    if (const char* env = std::getenv("CODI_CPU_THREADS")) {
        int v = std::atoi(env);
        if (v > 0) return static_cast<uint32_t>(v);
    }
    unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 1) return 1;
    // Preferir núcleos físicos (hw / 2 en SMT) para GEMV limitado por ancho de banda DRAM
    return std::max(1u, hw / 2u);
}

// ---------------------------------------------------------------------------
// Estructuras de capa y motor CPU
// ---------------------------------------------------------------------------

struct GdnSlotState {
    std::vector<float> conv_state;      // [conv_dim * (K - 1)]
    std::vector<float> recurrent_state; // [Hv * Dk * Dv]
};

struct GdnLayerCpu {
    bool split_qkvz_ab = true;
    CpuTensor w_qkvz;
    CpuTensor w_ab;
    CpuTensor w_qkvzba;
    CpuTensor w_out;

    const float* conv_w  = nullptr; // [conv_dim, K]
    const float* conv_b  = nullptr; // [conv_dim] (opcional)
    const float* A_log   = nullptr; // [Hv]
    const float* dt_bias = nullptr; // [Hv]
    const float* norm_w  = nullptr; // [Dv]

    std::vector<GdnSlotState> slots; // [max_slots]
    size_t conv_state_elems      = 0;
    size_t recurrent_state_elems = 0;

    // Buffers pre-alocados para rollback exacto en codi_engine_verify_tokens (M <= 16)
    std::vector<float> conv_state_bak;
    std::vector<float> recurrent_state_bak;
    std::vector<float> verify_qkvz_b;   // [kMaxVerifyTokens * qkvz_out]
    std::vector<float> verify_ab_b;     // [kMaxVerifyTokens * 2 * Hv]

    const float* snap_conv_state      = nullptr; // zero-copy desde mmap
    const float* snap_recurrent_state = nullptr; // zero-copy desde mmap
};

struct AttnSlotState {
    // Layout [Hkv, max_ctx, head_dim] para lectura contigua por cabeza KV en decode!
    std::vector<int8_t>   k_cache_i8;
    std::vector<int8_t>   v_cache_i8;
    std::vector<uint16_t> k_scales; // [Hkv, max_ctx]
    std::vector<uint16_t> v_scales; // [Hkv, max_ctx]

    std::vector<float> k_cache_f32;
    std::vector<float> v_cache_f32;
};

struct AttnLayerCpu {
    CpuTensor w_qkvg;
    CpuTensor w_o;
    const float* q_norm_w = nullptr; // [head_dim]
    const float* k_norm_w = nullptr; // [head_dim]

    std::vector<AttnSlotState> slots; // [max_slots]
    size_t kv_elems = 0;
    size_t sc_elems = 0;

    // Snapshot pre-transpuesto a [Hkv, prefix, head_dim] para reset_session instantáneo
    std::vector<int8_t>   snap_k_i8;
    std::vector<int8_t>   snap_v_i8;
    std::vector<uint16_t> snap_k_scales;
    std::vector<uint16_t> snap_v_scales;
    std::vector<float>    snap_k_f32;
    std::vector<float>    snap_v_f32;
    uint32_t snap_tokens = 0;
};

struct MlpLayerCpu {
    CpuTensor w_gate_up;
    CpuTensor w_down;
};

struct LayerCpu {
    bool is_full_attn = false;
    const float* in_norm_w   = nullptr;
    const float* post_norm_w = nullptr;
    GdnLayerCpu  gdn;
    AttnLayerCpu attn;
    MlpLayerCpu  mlp;
};

struct CodiMtpHeader {
    char     magic[8];     // "CODIMTP1"
    uint32_t version;      // 1
    uint32_t hidden_size;  // D (ej. 2560)
    uint32_t inter_size;   // I (ej. 2560)
    uint32_t flags;        // 0 (pesos lineales FP16 [out, in], normas FP32 [D])
    float    rms_eps;      // 1e-6f
    uint8_t  reserved[36];
};
static_assert(sizeof(CodiMtpHeader) == 64);

struct MtpCpu {
    bool loaded = false;
    uint32_t hidden_size = 0;
    uint32_t inter_size = 0;
    float rms_eps = 1e-6f;
    std::vector<uint8_t> raw_buf;
    const float* norm_h   = nullptr;
    const float* norm_e   = nullptr;
    CpuTensor    fc_fuse;
    const float* norm_ffn = nullptr;
    CpuTensor    w_gate;
    CpuTensor    w_up;
    CpuTensor    w_down;
    const float* norm_out = nullptr;
    // Scratch exclusivo MTP (nunca modifica slot_x_res ni GDN/KV del slot 0)
    std::vector<float> h_cur;
    std::vector<float> e;
    std::vector<float> cat;
    std::vector<float> u;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> act;
    std::vector<float> logits;
};

struct CpuEngine {
    std::string model_path;
    std::string cpu_name;
    BacodiMmap file;
    ThreadPool pool;

    std::vector<LayerCpu> layers;
    CpuTensor embed_tokens;
    CpuTensor lm_head;
    const float* norm_w = nullptr;

    bool is_rotated          = false;
    bool has_pruned_lm_head  = false;
    bool has_prefix_snapshot = false;
    bool embed_is_pruned     = false;
    uint32_t embed_fallback_act_id = 0;

    uint32_t max_ctx        = 4096;
    uint32_t slot_kv_cap    = 2048;
    uint32_t had_down_block = 0;
    uint32_t had_o_block    = 0;
    uint32_t had_out_block  = 0;
    uint32_t h_outer_dim    = 0;
    uint32_t rotary_dim     = 0;
    std::vector<float> rope_inv_freq;

    uint32_t max_slots = 1;
    static constexpr uint32_t kMaxSupportedSlots = 32;
    std::vector<int32_t> slot_cur_pos;
    std::vector<int32_t> slot_prefix_len;
    std::vector<std::vector<float>> slot_x_res;
    uint64_t mapped_weights_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t slot_state_bytes = 0;
    bool hibernated = false;

    // Workspace pre-alojado (100% FP32 en residual/activaciones)
    std::vector<float> x_norm;
    std::vector<float> proj_buf;
    std::vector<float> ab_buf;
    std::vector<float> conv_out;
    std::vector<float> gdn_out;
    std::vector<float> q_work;
    std::vector<float> gate_buf;
    std::vector<float> attn_out;
    std::vector<float> attn_scores;   // [Hq * max_ctx]
    std::vector<float> attn_part_o;   // [max_splits * Hq * Dh]
    std::vector<float> attn_part_m;   // [max_splits * Hq]
    std::vector<float> attn_part_l;   // [max_splits * Hq]
    static constexpr uint32_t kMaxQsaSplits = 16;
    std::vector<float> mlp_act;
    std::vector<float> codi_a;
    std::vector<float> codi_b;
    std::vector<float> logits;

    // Buffers batcheados para Prefill (M <= kCpuPrefillTile = 32, ~6 MB totales)
    std::vector<float> x_res_b;
    std::vector<float> x_norm_b;
    std::vector<float> proj_buf_b;
    std::vector<float> ab_buf_b;
    std::vector<float> conv_out_b;
    std::vector<float> gdn_out_b;
    std::vector<float> q_work_b;
    std::vector<float> gate_buf_b;
    std::vector<float> attn_out_b;
    std::vector<float> mlp_act_b;
    std::vector<float> x_pack_b;
    std::vector<float> logits_b;
    std::vector<uint32_t> gdn_layer_idxs;
    static constexpr uint32_t kMaxVerifyTokens = 16;
    MtpCpu mtp;

    // Registro Tool Tree / Hot-Plug .toolpack (CODITP01, zero-copy mmap)
    struct LoraSiteCpu {
        const uint16_t* A = nullptr; // [rank, in_f] FP16
        const uint16_t* B = nullptr; // [out_f, rank] FP16
        uint16_t rank = 0;
        uint32_t in_f = 0;
        uint32_t out_f = 0;
    };
    struct LoadedToolpackCpu {
        bool active = false;
        uint32_t pack_id = 0;
        codi::tp::ToolpackFile file;
        std::vector<LoraSiteCpu> sites; // [num_layers * 12]
    };
    struct SlotLoraDescCpu {
        uint32_t n_packs = 0;
        uint32_t pack_slot[codi::tp::MAX_ACTIVE_PACKS_PER_SLOT]{};
        float    weight[codi::tp::MAX_ACTIVE_PACKS_PER_SLOT]{};
    };
    std::array<LoadedToolpackCpu, codi::tp::MAX_LOADED_TOOLPACKS> toolpacks{};
    uint32_t next_pack_id = 1;
    std::vector<SlotLoraDescCpu> slot_lora;
    std::vector<float> slot_last_top_conf;
    std::vector<float> slot_last_prose_score;
    std::vector<std::vector<float>> slot_x_mid;
    uint32_t slot_x_mid_layer = 0;
    codi::tp::RouterConfigInternal router_cfg{};
    codi::tp::MlpRouterTree mlp_router{};

    // Session Prefix Snapshot Cache (Host RAM LRU)
    struct HostSlotSnapshotCpu {
        uint64_t state_id = 0;
        int32_t cur_pos = 0;
        int32_t prefix_len = 0;
        int32_t kv_tokens = 0;
        std::vector<float> x_res;
        struct GdnSnap {
            std::vector<float> conv;
            std::vector<float> rec;
        };
        struct KvSnap {
            std::vector<int8_t> k_i8;
            std::vector<int8_t> v_i8;
            std::vector<uint16_t> k_sc;
            std::vector<uint16_t> v_sc;
            std::vector<float> k_f32;
            std::vector<float> v_f32;
        };
        std::vector<GdnSnap> gdn_layers;
        std::vector<KvSnap> attn_layers;
        size_t total_bytes = 0;
    };
    std::deque<HostSlotSnapshotCpu> slot_snapshots;
    uint64_t next_snapshot_id = 1;
    size_t snapshot_total_bytes = 0;
    static constexpr size_t kMaxSnapshots = 8;
    size_t max_snapshot_bytes = 512ull * 1024ull * 1024ull;

    bool bind_tensor(const std::string& name, CpuTensor& out, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (err_out) *err_out = "Missing tensor in .bacodi: " + name;
            return false;
        }
        out.data  = file.tensor_data(*te);
        out.dtype = te->dtype;
        out.out_f = te->shape[0];
        out.in_f  = (te->ndim >= 2) ? te->shape[1] : 1;
        out.bytes = te->data_bytes;
        mapped_weights_bytes += te->data_bytes;

        const auto* se = file.find_scale_tensor(*te);
        if (se) {
            out.scales = reinterpret_cast<const uint16_t*>(file.tensor_data(*se));
            mapped_weights_bytes += se->data_bytes;
        } else {
            out.scales = nullptr;
        }
        const auto* be = file.find_tensor(name + ".bias");
        if (be) {
            out.bias = reinterpret_cast<const float*>(file.tensor_data(*be));
            mapped_weights_bytes += be->data_bytes;
        } else {
            out.bias = nullptr;
        }
        return true;
    }

    const float* bind_f32_opt(const std::string& name, bool required, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (required && err_out) *err_out = "Missing f32 tensor: " + name;
            return nullptr;
        }
        mapped_weights_bytes += te->data_bytes;
        return reinterpret_cast<const float*>(file.tensor_data(*te));
    }

    bool open(const std::string& path, int32_t device_index, std::string* err_out) {
        init_e8_tables();
        model_path = path;
        cpu_name = detect_cpu_name();

        uint32_t n_threads = (device_index > 0) ? static_cast<uint32_t>(device_index) : detect_default_threads();
        pool.resize(n_threads);

        if (!file.open(path, true, err_out)) return false;
        return init_state(err_out);
    }

    void release_state() {
        layers.clear();
        slot_cur_pos.clear();
        slot_prefix_len.clear();
        slot_x_res.clear();
        x_norm.clear(); proj_buf.clear(); ab_buf.clear();
        conv_out.clear(); gdn_out.clear(); q_work.clear(); gate_buf.clear();
        attn_out.clear(); attn_scores.clear(); mlp_act.clear();
        codi_a.clear(); codi_b.clear(); logits.clear();
        x_res_b.clear(); x_norm_b.clear(); proj_buf_b.clear(); ab_buf_b.clear();
        conv_out_b.clear(); gdn_out_b.clear(); q_work_b.clear(); gate_buf_b.clear();
        attn_out_b.clear(); mlp_act_b.clear(); x_pack_b.clear(); logits_b.clear();
        gdn_layer_idxs.clear();
        mtp = MtpCpu{};
        mapped_weights_bytes = 0;
        state_bytes = 0;
        slot_state_bytes = 0;
    }

    bool init_state(std::string* err_out) {
        release_state();
        const auto& m = file.manifest();
        const uint32_t flags = file.header().flags;
        is_rotated          = (flags & fmt::FLAG_HADAMARD_ROTATED) != 0;
        has_pruned_lm_head  = (flags & fmt::FLAG_PRUNED_LM_HEAD) != 0;
        has_prefix_snapshot = (flags & fmt::FLAG_HAS_PREFIX_SNAP) != 0;

        max_ctx = std::max<uint32_t>(4096u, m.prefix_num_tokens + 4096u);
        if (max_ctx > 32768u) max_ctx = 32768u;
        // Prefix KV Zero-Copy: si existe snapshot de prefijo, cada slot solo aloja un sufijo privado de 2048 tokens!
        slot_kv_cap = (has_prefix_snapshot && m.prefix_num_tokens > 0) ? 2048u : max_ctx;

        rotary_dim = static_cast<uint32_t>(static_cast<float>(m.head_dim) * m.partial_rotary_factor + 0.5f);
        rope_inv_freq.resize(rotary_dim / 2);
        for (uint32_t i = 0; i < rotary_dim / 2; ++i) {
            rope_inv_freq[i] = 1.0f / std::pow(m.rope_theta, static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
        }

        if (file.has_hadamard()) {
            const auto& hd = file.hadamard();
            had_down_block = hd.meta.had_down_block;
            had_o_block    = hd.meta.had_o_block;
            had_out_block  = hd.meta.had_out_block;
            h_outer_dim    = hd.meta.h_outer_dim;
        }

        if (!bind_tensor("embed_tokens", embed_tokens, err_out)) return false;
        if (!bind_tensor("lm_head", lm_head, err_out)) return false;
        embed_is_pruned = file.has_vocab() && has_pruned_lm_head && (embed_tokens.out_f == m.active_vocab_size);
        if (embed_is_pruned) {
            const auto& o2a = file.vocab().orig_to_act;
            embed_fallback_act_id = (o2a.size() > 220 && o2a[220] >= 0) ? static_cast<uint32_t>(o2a[220]) : 0u;
        }
        if (!is_rotated) {
            norm_w = bind_f32_opt("norm.weight", false, err_out);
        }

        const uint32_t key_dim    = m.linear_num_key_heads * m.linear_key_head_dim;
        const uint32_t val_dim    = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t conv_dim   = 2 * key_dim + val_dim;
        const uint32_t q_dim      = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim     = m.num_key_value_heads * m.head_dim;

        layers.resize(m.num_layers);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            lg.is_full_attn = (l < m.is_full_attn.size()) ? (m.is_full_attn[l] != 0) : false;

            if (!is_rotated) {
                lg.in_norm_w   = bind_f32_opt(pfx + "input_layernorm.weight", false, err_out);
                lg.post_norm_w = bind_f32_opt(pfx + "post_attention_layernorm.weight", false, err_out);
            }

            if (!lg.is_full_attn) {
                if (file.has_tensor(pfx + "gdn.w_qkvz")) {
                    lg.gdn.split_qkvz_ab = true;
                    if (!bind_tensor(pfx + "gdn.w_qkvz", lg.gdn.w_qkvz, err_out)) return false;
                    if (!bind_tensor(pfx + "gdn.w_ab",   lg.gdn.w_ab,   err_out)) return false;
                } else {
                    lg.gdn.split_qkvz_ab = false;
                    if (!bind_tensor(pfx + "gdn.w_qkvzba", lg.gdn.w_qkvzba, err_out)) return false;
                }
                if (!bind_tensor(pfx + "gdn.out_proj", lg.gdn.w_out, err_out)) return false;
                lg.gdn.conv_w  = bind_f32_opt(pfx + "gdn.conv1d.weight", true,  err_out);
                lg.gdn.conv_b  = bind_f32_opt(pfx + "gdn.conv1d.bias",   false, err_out);
                lg.gdn.A_log   = bind_f32_opt(pfx + "gdn.A_log",         true,  err_out);
                lg.gdn.dt_bias = bind_f32_opt(pfx + "gdn.dt_bias",       true,  err_out);
                lg.gdn.norm_w  = bind_f32_opt(pfx + "gdn.norm.weight",   true,  err_out);
                if (!lg.gdn.conv_w || !lg.gdn.A_log || !lg.gdn.dt_bias || !lg.gdn.norm_w) return false;

                lg.gdn.conv_state_elems      = static_cast<size_t>(conv_dim) * (m.linear_conv_kernel_dim - 1);
                lg.gdn.recurrent_state_elems = static_cast<size_t>(m.linear_num_value_heads) * m.linear_key_head_dim * m.linear_value_head_dim;
                lg.gdn.conv_state_bak.resize(lg.gdn.conv_state_elems);
                lg.gdn.recurrent_state_bak.resize(lg.gdn.recurrent_state_elems);
                uint32_t qkvz_out_f = lg.gdn.split_qkvz_ab ? lg.gdn.w_qkvz.out_f : lg.gdn.w_qkvzba.out_f;
                lg.gdn.verify_qkvz_b.resize(static_cast<size_t>(kMaxVerifyTokens) * qkvz_out_f);
                lg.gdn.verify_ab_b.resize(static_cast<size_t>(kMaxVerifyTokens) * 2 * m.linear_num_value_heads);
                gdn_layer_idxs.push_back(l);

                if (has_prefix_snapshot) {
                    const auto* sc = file.find_tensor("snapshot." + pfx + "gdn.conv_state");
                    const auto* sr = file.find_tensor("snapshot." + pfx + "gdn.recurrent_state");
                    if (sc && sr) {
                        lg.gdn.snap_conv_state      = reinterpret_cast<const float*>(file.tensor_data(*sc));
                        lg.gdn.snap_recurrent_state = reinterpret_cast<const float*>(file.tensor_data(*sr));
                    }
                }
            } else {
                if (!bind_tensor(pfx + "attn.w_qkvg", lg.attn.w_qkvg, err_out)) return false;
                if (!bind_tensor(pfx + "attn.o_proj", lg.attn.w_o,    err_out)) return false;
                lg.attn.q_norm_w = bind_f32_opt(pfx + "attn.q_norm.weight", true, err_out);
                lg.attn.k_norm_w = bind_f32_opt(pfx + "attn.k_norm.weight", true, err_out);
                if (!lg.attn.q_norm_w || !lg.attn.k_norm_w) return false;

                lg.attn.kv_elems = static_cast<size_t>(m.num_key_value_heads) * slot_kv_cap * m.head_dim;
                lg.attn.sc_elems = static_cast<size_t>(m.num_key_value_heads) * slot_kv_cap;

                if (has_prefix_snapshot && m.prefix_num_tokens > 0) {
                    const auto* sk = file.find_tensor("snapshot." + pfx + "attn.k_cache");
                    const auto* sv = file.find_tensor("snapshot." + pfx + "attn.v_cache");
                    if (sk && sv) {
                        const uint32_t P = m.prefix_num_tokens;
                        const uint32_t Hkv = m.num_key_value_heads;
                        const uint32_t Dh  = m.head_dim;
                        lg.attn.snap_tokens = P;
                        if (m.kv_int8_hadamard) {
                            const auto* sks = file.find_tensor("snapshot." + pfx + "attn.k_scales");
                            const auto* svs = file.find_tensor("snapshot." + pfx + "attn.v_scales");
                            if (sks && svs) {
                                const int8_t* src_k = reinterpret_cast<const int8_t*>(file.tensor_data(*sk));
                                const int8_t* src_v = reinterpret_cast<const int8_t*>(file.tensor_data(*sv));
                                const uint16_t* src_ks = reinterpret_cast<const uint16_t*>(file.tensor_data(*sks));
                                const uint16_t* src_vs = reinterpret_cast<const uint16_t*>(file.tensor_data(*svs));
                                lg.attn.snap_k_i8.resize(static_cast<size_t>(Hkv) * P * Dh);
                                lg.attn.snap_v_i8.resize(static_cast<size_t>(Hkv) * P * Dh);
                                lg.attn.snap_k_scales.resize(static_cast<size_t>(Hkv) * P);
                                lg.attn.snap_v_scales.resize(static_cast<size_t>(Hkv) * P);
                                for (uint32_t t = 0; t < P; ++t) {
                                    for (uint32_t h = 0; h < Hkv; ++h) {
                                        size_t dst_off = (static_cast<size_t>(h) * P + t) * Dh;
                                        size_t src_off = (static_cast<size_t>(t) * Hkv + h) * Dh;
                                        std::memcpy(&lg.attn.snap_k_i8[dst_off], src_k + src_off, Dh);
                                        std::memcpy(&lg.attn.snap_v_i8[dst_off], src_v + src_off, Dh);
                                        lg.attn.snap_k_scales[static_cast<size_t>(h) * P + t] = src_ks[static_cast<size_t>(t) * Hkv + h];
                                        lg.attn.snap_v_scales[static_cast<size_t>(h) * P + t] = src_vs[static_cast<size_t>(t) * Hkv + h];
                                    }
                                }
                                state_bytes += 2 * lg.attn.snap_k_i8.size() + 2 * lg.attn.snap_k_scales.size() * sizeof(uint16_t);
                            }
                        } else {
                            const float* src_k = reinterpret_cast<const float*>(file.tensor_data(*sk));
                            const float* src_v = reinterpret_cast<const float*>(file.tensor_data(*sv));
                            lg.attn.snap_k_f32.resize(static_cast<size_t>(Hkv) * P * Dh);
                            lg.attn.snap_v_f32.resize(static_cast<size_t>(Hkv) * P * Dh);
                            for (uint32_t t = 0; t < P; ++t) {
                                for (uint32_t h = 0; h < Hkv; ++h) {
                                    size_t dst_off = (static_cast<size_t>(h) * P + t) * Dh;
                                    size_t src_off = (static_cast<size_t>(t) * Hkv + h) * Dh;
                                    std::memcpy(&lg.attn.snap_k_f32[dst_off], src_k + src_off, Dh * sizeof(float));
                                    std::memcpy(&lg.attn.snap_v_f32[dst_off], src_v + src_off, Dh * sizeof(float));
                                }
                            }
                            state_bytes += 2 * lg.attn.snap_k_f32.size() * sizeof(float);
                        }
                    }
                }
            }

            if (!bind_tensor(pfx + "mlp.w_gate_up", lg.mlp.w_gate_up, err_out)) return false;
            if (!bind_tensor(pfx + "mlp.down_proj", lg.mlp.w_down,    err_out)) return false;
        }

        uint32_t max_proj = std::max({
            conv_dim + val_dim + 2 * m.linear_num_value_heads,
            q_proj_out + 2 * kv_dim,
            2 * m.intermediate_size
        });
        x_norm.assign(m.hidden_size, 0.0f);
        proj_buf.assign(max_proj, 0.0f);
        ab_buf.assign(2 * m.linear_num_value_heads, 0.0f);
        conv_out.assign(conv_dim, 0.0f);
        gdn_out.assign(val_dim, 0.0f);
        q_work.assign(q_dim, 0.0f);
        gate_buf.assign(q_dim, 0.0f);
        attn_out.assign(q_dim, 0.0f);
        attn_scores.assign(static_cast<size_t>(m.num_attention_heads) * max_ctx, 0.0f);
        attn_part_o.assign(static_cast<size_t>(kMaxQsaSplits) * m.num_attention_heads * m.head_dim, 0.0f);
        attn_part_m.assign(static_cast<size_t>(kMaxQsaSplits) * m.num_attention_heads, 0.0f);
        attn_part_l.assign(static_cast<size_t>(kMaxQsaSplits) * m.num_attention_heads, 0.0f);
        mlp_act.assign(m.intermediate_size, 0.0f);
        codi_a.assign(m.hidden_size, 0.0f);
        codi_b.assign(m.hidden_size, 0.0f);
        logits.assign(m.active_vocab_size, 0.0f);

        x_res_b.assign(static_cast<size_t>(kCpuPrefillTile) * m.hidden_size, 0.0f);
        x_norm_b.assign(static_cast<size_t>(kCpuPrefillTile) * m.hidden_size, 0.0f);
        proj_buf_b.assign(static_cast<size_t>(kCpuPrefillTile) * max_proj, 0.0f);
        ab_buf_b.assign(static_cast<size_t>(kCpuPrefillTile) * 2 * m.linear_num_value_heads, 0.0f);
        conv_out_b.assign(static_cast<size_t>(kCpuPrefillTile) * conv_dim, 0.0f);
        gdn_out_b.assign(static_cast<size_t>(kCpuPrefillTile) * val_dim, 0.0f);
        q_work_b.assign(static_cast<size_t>(kCpuPrefillTile) * q_dim, 0.0f);
        gate_buf_b.assign(static_cast<size_t>(kCpuPrefillTile) * q_dim, 0.0f);
        attn_out_b.assign(static_cast<size_t>(kCpuPrefillTile) * q_dim, 0.0f);
        mlp_act_b.assign(static_cast<size_t>(kCpuPrefillTile) * m.intermediate_size, 0.0f);
        x_pack_b.assign(static_cast<size_t>(kCpuPrefillTile) * std::max({m.hidden_size, val_dim, q_dim, m.intermediate_size}), 0.0f);
        logits_b.assign(static_cast<size_t>(kCpuPrefillTile) * m.active_vocab_size, 0.0f);

        hibernated = false;
        return allocate_slot_states(max_slots);
    }

    bool allocate_slot_states(uint32_t n_slots) {
        if (n_slots < 1 || n_slots > kMaxSupportedSlots) return false;
        const auto& m = file.manifest();
        const uint32_t old_slots = static_cast<uint32_t>(slot_cur_pos.size());

        state_bytes -= slot_state_bytes;
        slot_state_bytes = 0;

        slot_cur_pos.resize(n_slots, 0);
        slot_prefix_len.resize(n_slots, 0);
        slot_x_res.resize(n_slots);
        slot_lora.resize(n_slots);
        slot_last_top_conf.resize(n_slots, 0.0f);
        slot_last_prose_score.resize(n_slots, 1.0f);
        slot_x_mid.assign(n_slots, std::vector<float>(m.hidden_size, 0.0f));
        slot_x_mid_layer = (m.num_layers >= 2) ? (m.num_layers / 2 - 1) : 0;
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (slot_x_res[s].size() != m.hidden_size) {
                slot_x_res[s].assign(m.hidden_size, 0.0f);
            }
            slot_state_bytes += slot_x_res[s].size() * sizeof(float);
        }

        for (auto& lg : layers) {
            if (!lg.is_full_attn) {
                lg.gdn.slots.resize(n_slots);
                for (uint32_t s = 0; s < n_slots; ++s) {
                    if (lg.gdn.slots[s].conv_state.size() != lg.gdn.conv_state_elems) {
                        lg.gdn.slots[s].conv_state.assign(lg.gdn.conv_state_elems, 0.0f);
                    }
                    if (lg.gdn.slots[s].recurrent_state.size() != lg.gdn.recurrent_state_elems) {
                        lg.gdn.slots[s].recurrent_state.assign(lg.gdn.recurrent_state_elems, 0.0f);
                    }
                    slot_state_bytes += (lg.gdn.conv_state_elems + lg.gdn.recurrent_state_elems) * sizeof(float);
                }
            } else {
                lg.attn.slots.resize(n_slots);
                for (uint32_t s = 0; s < n_slots; ++s) {
                    auto& st = lg.attn.slots[s];
                    if (m.kv_int8_hadamard) {
                        if (st.k_cache_i8.size() != lg.attn.kv_elems) {
                            st.k_cache_i8.assign(lg.attn.kv_elems, 0);
                            st.v_cache_i8.assign(lg.attn.kv_elems, 0);
                            st.k_scales.assign(lg.attn.sc_elems, 0);
                            st.v_scales.assign(lg.attn.sc_elems, 0);
                        }
                        slot_state_bytes += 2 * lg.attn.kv_elems * sizeof(int8_t) + 2 * lg.attn.sc_elems * sizeof(uint16_t);
                    } else {
                        if (st.k_cache_f32.size() != lg.attn.kv_elems) {
                            st.k_cache_f32.assign(lg.attn.kv_elems, 0.0f);
                            st.v_cache_f32.assign(lg.attn.kv_elems, 0.0f);
                        }
                        slot_state_bytes += 2 * lg.attn.kv_elems * sizeof(float);
                    }
                }
            }
        }
        state_bytes += slot_state_bytes;
        max_slots = n_slots;
        for (uint32_t s = old_slots; s < n_slots; ++s) {
            if (!reset_slot(s, false)) return false;
        }
        return true;
    }

    bool set_max_slots(uint32_t n_slots) {
        if (hibernated || n_slots < 1 || n_slots > kMaxSupportedSlots) return false;
        if (n_slots == max_slots && slot_cur_pos.size() == n_slots) return true;
        return allocate_slot_states(n_slots);
    }

    bool reset_slot(uint32_t slot_id, bool restore_prefix) {
        if (hibernated || slot_id >= max_slots) return false;
        const auto& m = file.manifest();
        if (restore_prefix && has_prefix_snapshot && m.prefix_num_tokens > 0) {
            slot_cur_pos[slot_id] = static_cast<int32_t>(m.prefix_num_tokens);
            slot_prefix_len[slot_id] = static_cast<int32_t>(m.prefix_num_tokens);
            // Prefix KV Zero-Copy: solo copia los 24 estados GDN (~48 MB); el KV del prefijo es 100% compartido read-only!
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    if (lg.gdn.snap_conv_state && lg.gdn.snap_recurrent_state) {
                        auto& st = lg.gdn.slots[slot_id];
                        std::memcpy(st.conv_state.data(), lg.gdn.snap_conv_state, st.conv_state.size() * sizeof(float));
                        std::memcpy(st.recurrent_state.data(), lg.gdn.snap_recurrent_state, st.recurrent_state.size() * sizeof(float));
                    }
                }
            }
        } else {
            slot_cur_pos[slot_id] = 0;
            slot_prefix_len[slot_id] = 0;
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    auto& st = lg.gdn.slots[slot_id];
                    std::fill(st.conv_state.begin(), st.conv_state.end(), 0.0f);
                    std::fill(st.recurrent_state.begin(), st.recurrent_state.end(), 0.0f);
                }
            }
        }
        if (slot_id < slot_lora.size()) {
            slot_lora[slot_id] = SlotLoraDescCpu{};
            slot_last_top_conf[slot_id] = 0.0f;
            slot_last_prose_score[slot_id] = 1.0f;
        }
        return true;
    }

    bool reset_session(bool restore_prefix) {
        return reset_slot(0, restore_prefix);
    }

    bool save_slot_state(uint32_t slot_id, uint64_t* out_state_id) {
        if (hibernated || slot_id >= max_slots || !out_state_id) return false;
        const auto& m = file.manifest();
        const int32_t cur_pos = slot_cur_pos[slot_id];
        const int32_t pfx_len = slot_prefix_len[slot_id];
        if (cur_pos < pfx_len) return false;
        const int32_t kv_tokens = cur_pos - pfx_len;
        if (static_cast<uint32_t>(kv_tokens) > slot_kv_cap) return false;

        HostSlotSnapshotCpu snap;
        snap.cur_pos = cur_pos;
        snap.prefix_len = pfx_len;
        snap.kv_tokens = kv_tokens;
        snap.x_res = slot_x_res[slot_id];
        size_t bytes = snap.x_res.size() * sizeof(float);

        const uint32_t Hkv = m.num_key_value_heads;
        const uint32_t Dh  = m.head_dim;

        for (const auto& lg : layers) {
            if (!lg.is_full_attn) {
                const auto& st = lg.gdn.slots[slot_id];
                HostSlotSnapshotCpu::GdnSnap gs;
                gs.conv = st.conv_state;
                gs.rec  = st.recurrent_state;
                bytes += (gs.conv.size() + gs.rec.size()) * sizeof(float);
                snap.gdn_layers.push_back(std::move(gs));
            } else {
                const auto& st = lg.attn.slots[slot_id];
                HostSlotSnapshotCpu::KvSnap ks;
                if (kv_tokens > 0) {
                    const size_t per_head_kv = static_cast<size_t>(kv_tokens) * Dh;
                    if (m.kv_int8_hadamard) {
                        ks.k_i8.resize(static_cast<size_t>(Hkv) * per_head_kv);
                        ks.v_i8.resize(static_cast<size_t>(Hkv) * per_head_kv);
                        ks.k_sc.resize(static_cast<size_t>(Hkv) * kv_tokens);
                        ks.v_sc.resize(static_cast<size_t>(Hkv) * kv_tokens);
                        for (uint32_t h = 0; h < Hkv; ++h) {
                            const size_t src_off = static_cast<size_t>(h) * slot_kv_cap * Dh;
                            const size_t dst_off = static_cast<size_t>(h) * per_head_kv;
                            std::memcpy(ks.k_i8.data() + dst_off, st.k_cache_i8.data() + src_off, per_head_kv * sizeof(int8_t));
                            std::memcpy(ks.v_i8.data() + dst_off, st.v_cache_i8.data() + src_off, per_head_kv * sizeof(int8_t));
                            const size_t src_sc = static_cast<size_t>(h) * slot_kv_cap;
                            const size_t dst_sc = static_cast<size_t>(h) * kv_tokens;
                            std::memcpy(ks.k_sc.data() + dst_sc, st.k_scales.data() + src_sc, static_cast<size_t>(kv_tokens) * sizeof(uint16_t));
                            std::memcpy(ks.v_sc.data() + dst_sc, st.v_scales.data() + src_sc, static_cast<size_t>(kv_tokens) * sizeof(uint16_t));
                        }
                        bytes += 2u * ks.k_i8.size() * sizeof(int8_t) + 2u * ks.k_sc.size() * sizeof(uint16_t);
                    } else {
                        ks.k_f32.resize(static_cast<size_t>(Hkv) * per_head_kv);
                        ks.v_f32.resize(static_cast<size_t>(Hkv) * per_head_kv);
                        for (uint32_t h = 0; h < Hkv; ++h) {
                            const size_t src_off = static_cast<size_t>(h) * slot_kv_cap * Dh;
                            const size_t dst_off = static_cast<size_t>(h) * per_head_kv;
                            std::memcpy(ks.k_f32.data() + dst_off, st.k_cache_f32.data() + src_off, per_head_kv * sizeof(float));
                            std::memcpy(ks.v_f32.data() + dst_off, st.v_cache_f32.data() + src_off, per_head_kv * sizeof(float));
                        }
                        bytes += 2u * ks.k_f32.size() * sizeof(float);
                    }
                }
                snap.attn_layers.push_back(std::move(ks));
            }
        }

        while (!slot_snapshots.empty() &&
               (slot_snapshots.size() >= kMaxSnapshots || snapshot_total_bytes + bytes > max_snapshot_bytes)) {
            snapshot_total_bytes -= slot_snapshots.front().total_bytes;
            slot_snapshots.pop_front();
        }
        snap.state_id = next_snapshot_id++;
        if (snap.state_id == 0) snap.state_id = next_snapshot_id++;
        snap.total_bytes = bytes;
        snapshot_total_bytes += bytes;
        const uint64_t sid_out = snap.state_id;
        slot_snapshots.push_back(std::move(snap));
        *out_state_id = sid_out;
        return true;
    }

    bool restore_slot_state(uint32_t slot_id, uint64_t state_id) {
        if (hibernated || slot_id >= max_slots || state_id == 0) return false;
        auto it = std::find_if(slot_snapshots.begin(), slot_snapshots.end(),
                               [state_id](const HostSlotSnapshotCpu& s) { return s.state_id == state_id; });
        if (it == slot_snapshots.end()) return false;
        if (static_cast<uint32_t>(it->kv_tokens) > slot_kv_cap) return false;

        HostSlotSnapshotCpu snap = std::move(*it);
        slot_snapshots.erase(it);
        slot_snapshots.push_back(std::move(snap));
        const auto& s = slot_snapshots.back();

        const auto& m = file.manifest();
        const uint32_t Hkv = m.num_key_value_heads;
        const uint32_t Dh  = m.head_dim;

        slot_cur_pos[slot_id] = s.cur_pos;
        slot_prefix_len[slot_id] = s.prefix_len;
        slot_x_res[slot_id] = s.x_res;

        size_t g_idx = 0, a_idx = 0;
        for (auto& lg : layers) {
            if (!lg.is_full_attn) {
                if (g_idx >= s.gdn_layers.size()) return false;
                const auto& gs = s.gdn_layers[g_idx++];
                auto& st = lg.gdn.slots[slot_id];
                std::memcpy(st.conv_state.data(), gs.conv.data(), st.conv_state.size() * sizeof(float));
                std::memcpy(st.recurrent_state.data(), gs.rec.data(), st.recurrent_state.size() * sizeof(float));
            } else {
                if (a_idx >= s.attn_layers.size()) return false;
                const auto& ks = s.attn_layers[a_idx++];
                auto& st = lg.attn.slots[slot_id];
                if (s.kv_tokens > 0) {
                    const size_t per_head_kv = static_cast<size_t>(s.kv_tokens) * Dh;
                    if (m.kv_int8_hadamard) {
                        for (uint32_t h = 0; h < Hkv; ++h) {
                            const size_t dst_off = static_cast<size_t>(h) * slot_kv_cap * Dh;
                            const size_t src_off = static_cast<size_t>(h) * per_head_kv;
                            std::memcpy(st.k_cache_i8.data() + dst_off, ks.k_i8.data() + src_off, per_head_kv * sizeof(int8_t));
                            std::memcpy(st.v_cache_i8.data() + dst_off, ks.v_i8.data() + src_off, per_head_kv * sizeof(int8_t));
                            const size_t dst_sc = static_cast<size_t>(h) * slot_kv_cap;
                            const size_t src_sc = static_cast<size_t>(h) * s.kv_tokens;
                            std::memcpy(st.k_scales.data() + dst_sc, ks.k_sc.data() + src_sc, static_cast<size_t>(s.kv_tokens) * sizeof(uint16_t));
                            std::memcpy(st.v_scales.data() + dst_sc, ks.v_sc.data() + src_sc, static_cast<size_t>(s.kv_tokens) * sizeof(uint16_t));
                        }
                    } else {
                        for (uint32_t h = 0; h < Hkv; ++h) {
                            const size_t dst_off = static_cast<size_t>(h) * slot_kv_cap * Dh;
                            const size_t src_off = static_cast<size_t>(h) * per_head_kv;
                            std::memcpy(st.k_cache_f32.data() + dst_off, ks.k_f32.data() + src_off, per_head_kv * sizeof(float));
                            std::memcpy(st.v_cache_f32.data() + dst_off, ks.v_f32.data() + src_off, per_head_kv * sizeof(float));
                        }
                    }
                }
            }
        }
        if (slot_id < slot_lora.size()) {
            slot_lora[slot_id] = SlotLoraDescCpu{};
            slot_last_top_conf[slot_id] = 0.0f;
            slot_last_prose_score[slot_id] = 1.0f;
        }
        return true;
    }

    bool drop_slot_state(uint64_t state_id) {
        auto it = std::find_if(slot_snapshots.begin(), slot_snapshots.end(),
                               [state_id](const HostSlotSnapshotCpu& s) { return s.state_id == state_id; });
        if (it == slot_snapshots.end()) return false;
        snapshot_total_bytes -= it->total_bytes;
        slot_snapshots.erase(it);
        return true;
    }

    void clear_slot_states() {
        slot_snapshots.clear();
        snapshot_total_bytes = 0;
    }

    // -----------------------------------------------------------------------
    // Embed lookup (soporta W8_SYM_PC podado + orig_to_act + OOB seguro, FP16, FP32)
    // -----------------------------------------------------------------------
    void embed_lookup_to(uint32_t tok_id, float* dst) noexcept {
        const auto& m = file.manifest();
        const uint32_t D = m.hidden_size;
        uint32_t row = tok_id;
        if (embed_is_pruned) {
            const auto& o2a = file.vocab().orig_to_act;
            if (tok_id < o2a.size() && o2a[tok_id] >= 0) {
                row = static_cast<uint32_t>(o2a[tok_id]);
            } else {
                row = embed_fallback_act_id;
            }
        } else if (row >= embed_tokens.out_f) {
            row = 0;
        }

        if (embed_tokens.dtype == fmt::Dtype::W8_SYM_PC) {
            const int8_t* src = reinterpret_cast<const int8_t*>(embed_tokens.data) + static_cast<size_t>(row) * D;
            const float sc = fp16_to_f32(embed_tokens.scales[row]);
            for (uint32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(src[i]) * sc;
        } else if (embed_tokens.dtype == fmt::Dtype::FP16 || embed_tokens.dtype == fmt::Dtype::W16_FP16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(embed_tokens.data) + static_cast<size_t>(row) * D;
            for (uint32_t i = 0; i < D; ++i) dst[i] = fp16_to_f32(src[i]);
        } else {
            const float* src = reinterpret_cast<const float*>(embed_tokens.data) + static_cast<size_t>(row) * D;
            std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
        }
    }

    void embed_lookup(uint32_t tok_id, uint32_t slot_id = 0) noexcept {
        embed_lookup_to(tok_id, slot_x_res[slot_id].data());
    }

    // -----------------------------------------------------------------------
    // Gated DeltaNet (conv1d + SiLU + L2-norm + delta-rule 2-pass + RMSNormGated + H_out)
    // -----------------------------------------------------------------------
    void run_gdn_core_ptrs(GdnLayerCpu& gdn, const float* qkvz_ptr, const float* ab_ptr, float* out_ptr, uint32_t slot_id = 0) {
        auto& gdn_st = gdn.slots[slot_id];
        const auto& m = file.manifest();
        const uint32_t Hk = m.linear_num_key_heads;
        const uint32_t Hv = m.linear_num_value_heads;
        const uint32_t Dk = m.linear_key_head_dim;
        const uint32_t Dv = m.linear_value_head_dim;
        const uint32_t K  = m.linear_conv_kernel_dim;
        const uint32_t key_dim  = Hk * Dk;
        const uint32_t val_dim  = Hv * Dv;
        const uint32_t conv_dim = 2 * key_dim + val_dim;

        const float* mixed_qkv = qkvz_ptr;
        const float* z_buf     = qkvz_ptr + conv_dim;
        const float* b_buf     = gdn.split_qkvz_ab ? ab_ptr : (qkvz_ptr + conv_dim + val_dim);
        const float* a_buf     = b_buf + Hv;

        // 1. Causal depthwise conv1d + SiLU (paralelizado sobre conv_dim)
        const uint32_t state_cols = K - 1;
        pool.dispatch(pool.num_threads(), [&](uint32_t tid, uint32_t nt) {
            const uint32_t c0 = (conv_dim * tid) / nt;
            const uint32_t c1 = (conv_dim * (tid + 1)) / nt;
            for (uint32_t c = c0; c < c1; ++c) {
                const float* cw = gdn.conv_w + static_cast<size_t>(c) * K;
                float* cs       = gdn_st.conv_state.data() + static_cast<size_t>(c) * state_cols;
                float x_cur     = mixed_qkv[c];
                float acc       = gdn.conv_b ? gdn.conv_b[c] : 0.0f;
                for (uint32_t k = 0; k < state_cols; ++k) {
                    acc += cw[k] * cs[k];
                }
                acc += cw[state_cols] * x_cur;
                for (uint32_t k = 0; k + 1 < state_cols; ++k) {
                    cs[k] = cs[k + 1];
                }
                cs[state_cols - 1] = x_cur;
                conv_out[c] = silu_f32(acc);
            }
        });

        // 2. L2-norm por cabeza sobre q y k (+ escala 1/sqrt(Dk) en q)
        const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(Dk));
        for (uint32_t h = 0; h < Hk; ++h) {
            float* qh = conv_out.data() + h * Dk;
            float* kh = conv_out.data() + key_dim + h * Dk;
            float q_sq = dot_f32_f32(qh, qh, Dk);
            float k_sq = dot_f32_f32(kh, kh, Dk);
            float q_inv = inv_sqrt_dk / std::sqrt(q_sq + 1e-6f);
            float k_inv = 1.0f / std::sqrt(k_sq + 1e-6f);
            for (uint32_t d = 0; d < Dk; ++d) {
                qh[d] *= q_inv;
                kh[d] *= k_inv;
            }
        }

        // 3. Delta-rule + RMSNormGated + SiLU(z) + H_out (paralelizado sobre Hv=32 cabezas!)
        const uint32_t rep = Hv / Hk;
        const bool fuse_had_out = is_rotated && (had_out_block == Dv);
        const float eps = m.rms_norm_eps;

        pool.dispatch(Hv, [&](uint32_t tid, uint32_t nt) {
            const uint32_t h0 = (Hv * tid) / nt;
            const uint32_t h1 = (Hv * (tid + 1)) / nt;
            float kv_mem[256];
            float delta[256];
            float o_vec[256];

            for (uint32_t h = h0; h < h1; ++h) {
                const uint32_t kh_idx = h / rep;
                const float* qh = conv_out.data() + kh_idx * Dk;
                const float* kh = conv_out.data() + key_dim + kh_idx * Dk;
                const float* vh = conv_out.data() + 2 * key_dim + h * Dv;
                const float* zh = z_buf + h * Dv;
                float* S = gdn_st.recurrent_state.data() + static_cast<size_t>(h) * Dk * Dv;

                const float beta  = sigmoid_f32(b_buf[h]);
                const float g     = -std::exp(gdn.A_log[h]) * softplus_f32(a_buf[h] + gdn.dt_bias[h]);
                const float decay = std::exp(g);

                // Pass 1 fusionado: S *= decay  y  kv_mem = S^T @ k
                std::memset(kv_mem, 0, Dv * sizeof(float));
                for (uint32_t dk = 0; dk < Dk; ++dk) {
                    float* s_row = S + dk * Dv;
                    const float kd = kh[dk];
                    uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                    __m512 vdec = _mm512_set1_ps(decay);
                    __m512 vkd  = _mm512_set1_ps(kd);
                    for (; dv + 16 <= Dv; dv += 16) {
                        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(s_row + dv), vdec);
                        _mm512_storeu_ps(s_row + dv, s);
                        _mm512_storeu_ps(kv_mem + dv, _mm512_fmadd_ps(s, vkd, _mm512_loadu_ps(kv_mem + dv)));
                    }
#elif defined(CODI_ISA_AVX2)
                    __m256 vdec = _mm256_set1_ps(decay);
                    __m256 vkd  = _mm256_set1_ps(kd);
                    for (; dv + 8 <= Dv; dv += 8) {
                        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(s_row + dv), vdec);
                        _mm256_storeu_ps(s_row + dv, s);
                        _mm256_storeu_ps(kv_mem + dv, _mm256_fmadd_ps(s, vkd, _mm256_loadu_ps(kv_mem + dv)));
                    }
#endif
                    for (; dv < Dv; ++dv) {
                        float s = s_row[dv] * decay;
                        s_row[dv] = s;
                        kv_mem[dv] += s * kd;
                    }
                }

                for (uint32_t dv = 0; dv < Dv; ++dv) {
                    delta[dv] = (vh[dv] - kv_mem[dv]) * beta;
                }

                // Pass 2 fusionado: S += k * delta^T  y  o = S^T @ q
                std::memset(o_vec, 0, Dv * sizeof(float));
                for (uint32_t dk = 0; dk < Dk; ++dk) {
                    float* s_row = S + dk * Dv;
                    const float kd = kh[dk];
                    const float qd = qh[dk];
                    uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                    __m512 vkd = _mm512_set1_ps(kd);
                    __m512 vqd = _mm512_set1_ps(qd);
                    for (; dv + 16 <= Dv; dv += 16) {
                        __m512 s = _mm512_fmadd_ps(vkd, _mm512_loadu_ps(delta + dv), _mm512_loadu_ps(s_row + dv));
                        _mm512_storeu_ps(s_row + dv, s);
                        _mm512_storeu_ps(o_vec + dv, _mm512_fmadd_ps(s, vqd, _mm512_loadu_ps(o_vec + dv)));
                    }
#elif defined(CODI_ISA_AVX2)
                    __m256 vkd = _mm256_set1_ps(kd);
                    __m256 vqd = _mm256_set1_ps(qd);
                    for (; dv + 8 <= Dv; dv += 8) {
                        __m256 s = _mm256_fmadd_ps(vkd, _mm256_loadu_ps(delta + dv), _mm256_loadu_ps(s_row + dv));
                        _mm256_storeu_ps(s_row + dv, s);
                        _mm256_storeu_ps(o_vec + dv, _mm256_fmadd_ps(s, vqd, _mm256_loadu_ps(o_vec + dv)));
                    }
#endif
                    for (; dv < Dv; ++dv) {
                        float s = s_row[dv] + kd * delta[dv];
                        s_row[dv] = s;
                        o_vec[dv] += s * qd;
                    }
                }

                // RMSNormGated: rms_norm_unit(o) * norm_w * silu(z)
                float* out_h = out_ptr + h * Dv;
                float sq = dot_f32_f32(o_vec, o_vec, Dv);
                float rrms = 1.0f / std::sqrt(sq / static_cast<float>(Dv) + eps);
                for (uint32_t dv = 0; dv < Dv; ++dv) {
                    out_h[dv] = (o_vec[dv] * rrms * gdn.norm_w[dv]) * silu_f32(zh[dv]);
                }
                if (fuse_had_out) {
                    fwht_inplace_norm(out_h, Dv);
                }
            }
        });

        if (is_rotated && had_out_block > 0 && !fuse_had_out && (val_dim % had_out_block == 0)) {
            for (uint32_t off = 0; off < val_dim; off += had_out_block) {
                fwht_inplace_norm(out_ptr + off, had_out_block);
            }
        }
    }

    void run_gdn_core(GdnLayerCpu& gdn, uint32_t slot_id = 0) {
        run_gdn_core_ptrs(gdn, proj_buf.data(), ab_buf.data(), gdn_out.data(), slot_id);
    }

    // GDN batcheado sobre M tokens: mantiene S_h (64 KB) residente en L2 durante los M tokens!
    void run_gdn_core_batch(GdnLayerCpu& gdn, const float* qkvz_b, uint32_t qkvz_stride,
                            const float* ab_b, uint32_t ab_stride, float* out_b, uint32_t M, uint32_t slot_id = 0) {
        auto& gdn_st = gdn.slots[slot_id];
        const auto& m = file.manifest();
        const uint32_t Hk = m.linear_num_key_heads;
        const uint32_t Hv = m.linear_num_value_heads;
        const uint32_t Dk = m.linear_key_head_dim;
        const uint32_t Dv = m.linear_value_head_dim;
        const uint32_t K  = m.linear_conv_kernel_dim;
        const uint32_t key_dim  = Hk * Dk;
        const uint32_t val_dim  = Hv * Dv;
        const uint32_t conv_dim = 2 * key_dim + val_dim;
        const uint32_t state_cols = K - 1;

        // 1. Causal depthwise conv1d + SiLU sobre los M tokens (1 sola barrera!)
        pool.dispatch(pool.num_threads(), [&](uint32_t tid, uint32_t nt) {
            const uint32_t c0 = (conv_dim * tid) / nt;
            const uint32_t c1 = (conv_dim * (tid + 1)) / nt;
            for (uint32_t c = c0; c < c1; ++c) {
                const float* cw = gdn.conv_w + static_cast<size_t>(c) * K;
                float* cs       = gdn_st.conv_state.data() + static_cast<size_t>(c) * state_cols;
                const float cb  = gdn.conv_b ? gdn.conv_b[c] : 0.0f;
                for (uint32_t t = 0; t < M; ++t) {
                    float x_cur = qkvz_b[static_cast<size_t>(t) * qkvz_stride + c];
                    float acc = cb;
                    for (uint32_t k = 0; k < state_cols; ++k) acc += cw[k] * cs[k];
                    acc += cw[state_cols] * x_cur;
                    for (uint32_t k = 0; k + 1 < state_cols; ++k) cs[k] = cs[k + 1];
                    cs[state_cols - 1] = x_cur;
                    conv_out_b[static_cast<size_t>(t) * conv_dim + c] = silu_f32(acc);
                }
            }
        });

        // 2. L2-norm por cabeza sobre q y k para los M tokens
        const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(Dk));
        for (uint32_t t = 0; t < M; ++t) {
            float* co = conv_out_b.data() + static_cast<size_t>(t) * conv_dim;
            for (uint32_t h = 0; h < Hk; ++h) {
                float* qh = co + h * Dk;
                float* kh = co + key_dim + h * Dk;
                float q_inv = inv_sqrt_dk / std::sqrt(dot_f32_f32(qh, qh, Dk) + 1e-6f);
                float k_inv = 1.0f / std::sqrt(dot_f32_f32(kh, kh, Dk) + 1e-6f);
                for (uint32_t d = 0; d < Dk; ++d) {
                    qh[d] *= q_inv;
                    kh[d] *= k_inv;
                }
            }
        }

        // 3. Delta-rule + RMSNormGated + SiLU(z) + H_out: bucle M DENTRO de cada cabeza h!
        const uint32_t rep = Hv / Hk;
        const bool fuse_had_out = is_rotated && (had_out_block == Dv);
        const float eps = m.rms_norm_eps;

        pool.dispatch(Hv, [&](uint32_t tid, uint32_t nt) {
            const uint32_t h0 = (Hv * tid) / nt;
            const uint32_t h1 = (Hv * (tid + 1)) / nt;
            float kv_mem[256];
            float delta[256];
            float o_vec[256];

            for (uint32_t h = h0; h < h1; ++h) {
                const uint32_t kh_idx = h / rep;
                float* S = gdn_st.recurrent_state.data() + static_cast<size_t>(h) * Dk * Dv;
                const float exp_A = std::exp(gdn.A_log[h]);
                const float dtb   = gdn.dt_bias[h];

                for (uint32_t t = 0; t < M; ++t) {
                    const float* co = conv_out_b.data() + static_cast<size_t>(t) * conv_dim;
                    const float* qh = co + kh_idx * Dk;
                    const float* kh = co + key_dim + kh_idx * Dk;
                    const float* vh = co + 2 * key_dim + h * Dv;
                    const float* qkvz_t = qkvz_b + static_cast<size_t>(t) * qkvz_stride;
                    const float* zh     = qkvz_t + conv_dim + h * Dv;
                    const float* b_ptr  = gdn.split_qkvz_ab ? (ab_b + static_cast<size_t>(t) * ab_stride) : (qkvz_t + conv_dim + val_dim);
                    const float* a_ptr  = b_ptr + Hv;

                    const float beta  = sigmoid_f32(b_ptr[h]);
                    const float decay = std::exp(-exp_A * softplus_f32(a_ptr[h] + dtb));

                    std::memset(kv_mem, 0, Dv * sizeof(float));
                    for (uint32_t dk = 0; dk < Dk; ++dk) {
                        float* s_row = S + dk * Dv;
                        const float kd = kh[dk];
                        uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                        __m512 vdec = _mm512_set1_ps(decay);
                        __m512 vkd  = _mm512_set1_ps(kd);
                        for (; dv + 16 <= Dv; dv += 16) {
                            __m512 s = _mm512_mul_ps(_mm512_loadu_ps(s_row + dv), vdec);
                            _mm512_storeu_ps(s_row + dv, s);
                            _mm512_storeu_ps(kv_mem + dv, _mm512_fmadd_ps(s, vkd, _mm512_loadu_ps(kv_mem + dv)));
                        }
#elif defined(CODI_ISA_AVX2)
                        __m256 vdec = _mm256_set1_ps(decay);
                        __m256 vkd  = _mm256_set1_ps(kd);
                        for (; dv + 8 <= Dv; dv += 8) {
                            __m256 s = _mm256_mul_ps(_mm256_loadu_ps(s_row + dv), vdec);
                            _mm256_storeu_ps(s_row + dv, s);
                            _mm256_storeu_ps(kv_mem + dv, _mm256_fmadd_ps(s, vkd, _mm256_loadu_ps(kv_mem + dv)));
                        }
#endif
                        for (; dv < Dv; ++dv) {
                            float s = s_row[dv] * decay;
                            s_row[dv] = s;
                            kv_mem[dv] += s * kd;
                        }
                    }

                    for (uint32_t dv = 0; dv < Dv; ++dv) delta[dv] = (vh[dv] - kv_mem[dv]) * beta;

                    std::memset(o_vec, 0, Dv * sizeof(float));
                    for (uint32_t dk = 0; dk < Dk; ++dk) {
                        float* s_row = S + dk * Dv;
                        const float kd = kh[dk];
                        const float qd = qh[dk];
                        uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                        __m512 vkd = _mm512_set1_ps(kd);
                        __m512 vqd = _mm512_set1_ps(qd);
                        for (; dv + 16 <= Dv; dv += 16) {
                            __m512 s = _mm512_fmadd_ps(vkd, _mm512_loadu_ps(delta + dv), _mm512_loadu_ps(s_row + dv));
                            _mm512_storeu_ps(s_row + dv, s);
                            _mm512_storeu_ps(o_vec + dv, _mm512_fmadd_ps(s, vqd, _mm512_loadu_ps(o_vec + dv)));
                        }
#elif defined(CODI_ISA_AVX2)
                        __m256 vkd = _mm256_set1_ps(kd);
                        __m256 vqd = _mm256_set1_ps(qd);
                        for (; dv + 8 <= Dv; dv += 8) {
                            __m256 s = _mm256_fmadd_ps(vkd, _mm256_loadu_ps(delta + dv), _mm256_loadu_ps(s_row + dv));
                            _mm256_storeu_ps(s_row + dv, s);
                            _mm256_storeu_ps(o_vec + dv, _mm256_fmadd_ps(s, vqd, _mm256_loadu_ps(o_vec + dv)));
                        }
#endif
                        for (; dv < Dv; ++dv) {
                            float s = s_row[dv] + kd * delta[dv];
                            s_row[dv] = s;
                            o_vec[dv] += s * qd;
                        }
                    }

                    float* out_h = out_b + static_cast<size_t>(t) * val_dim + h * Dv;
                    float sq = dot_f32_f32(o_vec, o_vec, Dv);
                    float rrms = 1.0f / std::sqrt(sq / static_cast<float>(Dv) + eps);
                    for (uint32_t dv = 0; dv < Dv; ++dv) {
                        out_h[dv] = (o_vec[dv] * rrms * gdn.norm_w[dv]) * silu_f32(zh[dv]);
                    }
                    if (fuse_had_out) {
                        fwht_inplace_norm(out_h, Dv);
                    }
                }
            }
        });

        if (is_rotated && had_out_block > 0 && !fuse_had_out && (val_dim % had_out_block == 0)) {
            for (uint32_t t = 0; t < M; ++t) {
                float* ot = out_b + static_cast<size_t>(t) * val_dim;
                for (uint32_t off = 0; off < val_dim; off += had_out_block) {
                    fwht_inplace_norm(ot + off, had_out_block);
                }
            }
        }
    }

    // GDN Multi-Slot: actualiza B slots independientes en paralelo sobre (B * Hv) cabezas!
    void run_gdn_core_multislot(GdnLayerCpu& gdn, const float* qkvz_b, uint32_t qkvz_stride,
                                const float* ab_b, uint32_t ab_stride, float* out_b,
                                const uint32_t* slot_ids, uint32_t B) {
        const auto& m = file.manifest();
        const uint32_t Hk = m.linear_num_key_heads;
        const uint32_t Hv = m.linear_num_value_heads;
        const uint32_t Dk = m.linear_key_head_dim;
        const uint32_t Dv = m.linear_value_head_dim;
        const uint32_t K  = m.linear_conv_kernel_dim;
        const uint32_t key_dim    = Hk * Dk;
        const uint32_t val_dim    = Hv * Dv;
        const uint32_t conv_dim   = 2 * key_dim + val_dim;
        const uint32_t state_cols = K - 1;

        // 1. Conv1d + SiLU en paralelo sobre conv_dim (cada hilo procesa los B slots para su rango de canales)
        pool.dispatch(pool.num_threads(), [&](uint32_t tid, uint32_t nt) {
            const uint32_t c0 = (conv_dim * tid) / nt;
            const uint32_t c1 = (conv_dim * (tid + 1)) / nt;
            for (uint32_t c = c0; c < c1; ++c) {
                const float* cw = gdn.conv_w + static_cast<size_t>(c) * K;
                const float cb  = gdn.conv_b ? gdn.conv_b[c] : 0.0f;
                for (uint32_t b = 0; b < B; ++b) {
                    float* cs   = gdn.slots[slot_ids[b]].conv_state.data() + static_cast<size_t>(c) * state_cols;
                    float x_cur = qkvz_b[static_cast<size_t>(b) * qkvz_stride + c];
                    float acc   = cb;
                    for (uint32_t k = 0; k < state_cols; ++k) acc += cw[k] * cs[k];
                    acc += cw[state_cols] * x_cur;
                    for (uint32_t k = 0; k + 1 < state_cols; ++k) cs[k] = cs[k + 1];
                    cs[state_cols - 1] = x_cur;
                    conv_out_b[static_cast<size_t>(b) * conv_dim + c] = silu_f32(acc);
                }
            }
        });

        // 2. L2-norm por cabeza sobre q y k para los B slots
        const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(Dk));
        for (uint32_t b = 0; b < B; ++b) {
            float* co = conv_out_b.data() + static_cast<size_t>(b) * conv_dim;
            for (uint32_t h = 0; h < Hk; ++h) {
                float* qh = co + h * Dk;
                float* kh = co + key_dim + h * Dk;
                float q_inv = inv_sqrt_dk / std::sqrt(dot_f32_f32(qh, qh, Dk) + 1e-6f);
                float k_inv = 1.0f / std::sqrt(dot_f32_f32(kh, kh, Dk) + 1e-6f);
                for (uint32_t d = 0; d < Dk; ++d) {
                    qh[d] *= q_inv;
                    kh[d] *= k_inv;
                }
            }
        }

        // 3. Delta-rule + RMSNormGated + SiLU(z) + H_out paralelizado sobre B * Hv cabezas independientes
        const uint32_t rep = Hv / Hk;
        const bool fuse_had_out = is_rotated && (had_out_block == Dv);
        const float eps = m.rms_norm_eps;
        const uint32_t total_heads = B * Hv;

        pool.dispatch(total_heads, [&](uint32_t tid, uint32_t nt) {
            const uint32_t idx0 = (total_heads * tid) / nt;
            const uint32_t idx1 = (total_heads * (tid + 1)) / nt;
            float kv_mem[256];
            float delta[256];
            float o_vec[256];

            for (uint32_t idx = idx0; idx < idx1; ++idx) {
                const uint32_t b   = idx / Hv;
                const uint32_t h   = idx % Hv;
                const uint32_t sid = slot_ids[b];
                const uint32_t kh_idx = h / rep;

                const float* co = conv_out_b.data() + static_cast<size_t>(b) * conv_dim;
                const float* qh = co + kh_idx * Dk;
                const float* kh = co + key_dim + kh_idx * Dk;
                const float* vh = co + 2 * key_dim + h * Dv;
                const float* qkvz_t = qkvz_b + static_cast<size_t>(b) * qkvz_stride;
                const float* zh     = qkvz_t + conv_dim + h * Dv;
                const float* b_ptr  = gdn.split_qkvz_ab ? (ab_b + static_cast<size_t>(b) * ab_stride) : (qkvz_t + conv_dim + val_dim);
                const float* a_ptr  = b_ptr + Hv;
                float* S = gdn.slots[sid].recurrent_state.data() + static_cast<size_t>(h) * Dk * Dv;

                const float beta  = sigmoid_f32(b_ptr[h]);
                const float decay = std::exp(-std::exp(gdn.A_log[h]) * softplus_f32(a_ptr[h] + gdn.dt_bias[h]));

                std::memset(kv_mem, 0, Dv * sizeof(float));
                for (uint32_t dk = 0; dk < Dk; ++dk) {
                    float* s_row = S + dk * Dv;
                    const float kd = kh[dk];
                    uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                    __m512 vdec = _mm512_set1_ps(decay);
                    __m512 vkd  = _mm512_set1_ps(kd);
                    for (; dv + 16 <= Dv; dv += 16) {
                        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(s_row + dv), vdec);
                        _mm512_storeu_ps(s_row + dv, s);
                        _mm512_storeu_ps(kv_mem + dv, _mm512_fmadd_ps(s, vkd, _mm512_loadu_ps(kv_mem + dv)));
                    }
#elif defined(CODI_ISA_AVX2)
                    __m256 vdec = _mm256_set1_ps(decay);
                    __m256 vkd  = _mm256_set1_ps(kd);
                    for (; dv + 8 <= Dv; dv += 8) {
                        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(s_row + dv), vdec);
                        _mm256_storeu_ps(s_row + dv, s);
                        _mm256_storeu_ps(kv_mem + dv, _mm256_fmadd_ps(s, vkd, _mm256_loadu_ps(kv_mem + dv)));
                    }
#endif
                    for (; dv < Dv; ++dv) {
                        float s = s_row[dv] * decay;
                        s_row[dv] = s;
                        kv_mem[dv] += s * kd;
                    }
                }

                for (uint32_t dv = 0; dv < Dv; ++dv) delta[dv] = (vh[dv] - kv_mem[dv]) * beta;

                std::memset(o_vec, 0, Dv * sizeof(float));
                for (uint32_t dk = 0; dk < Dk; ++dk) {
                    float* s_row = S + dk * Dv;
                    const float kd = kh[dk];
                    const float qd = qh[dk];
                    uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                    __m512 vkd = _mm512_set1_ps(kd);
                    __m512 vqd = _mm512_set1_ps(qd);
                    for (; dv + 16 <= Dv; dv += 16) {
                        __m512 s = _mm512_fmadd_ps(vkd, _mm512_loadu_ps(delta + dv), _mm512_loadu_ps(s_row + dv));
                        _mm512_storeu_ps(s_row + dv, s);
                        _mm512_storeu_ps(o_vec + dv, _mm512_fmadd_ps(s, vqd, _mm512_loadu_ps(o_vec + dv)));
                    }
#elif defined(CODI_ISA_AVX2)
                    __m256 vkd = _mm256_set1_ps(kd);
                    __m256 vqd = _mm256_set1_ps(qd);
                    for (; dv + 8 <= Dv; dv += 8) {
                        __m256 s = _mm256_fmadd_ps(vkd, _mm256_loadu_ps(delta + dv), _mm256_loadu_ps(s_row + dv));
                        _mm256_storeu_ps(s_row + dv, s);
                        _mm256_storeu_ps(o_vec + dv, _mm256_fmadd_ps(s, vqd, _mm256_loadu_ps(o_vec + dv)));
                    }
#endif
                    for (; dv < Dv; ++dv) {
                        float s = s_row[dv] + kd * delta[dv];
                        s_row[dv] = s;
                        o_vec[dv] += s * qd;
                    }
                }

                float* out_h = out_b + static_cast<size_t>(b) * val_dim + h * Dv;
                float sq = dot_f32_f32(o_vec, o_vec, Dv);
                float rrms = 1.0f / std::sqrt(sq / static_cast<float>(Dv) + eps);
                for (uint32_t dv = 0; dv < Dv; ++dv) {
                    out_h[dv] = (o_vec[dv] * rrms * gdn.norm_w[dv]) * silu_f32(zh[dv]);
                }
                if (fuse_had_out) {
                    fwht_inplace_norm(out_h, Dv);
                }
            }
        });

        if (is_rotated && had_out_block > 0 && !fuse_had_out && (val_dim % had_out_block == 0)) {
            for (uint32_t b = 0; b < B; ++b) {
                float* ot = out_b + static_cast<size_t>(b) * val_dim;
                for (uint32_t off = 0; off < val_dim; off += had_out_block) {
                    fwht_inplace_norm(ot + off, had_out_block);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Full-Attention QSA (q/k norm + mRoPE parcial + KV INT8 H_D + decode 2-pass + gate + H_o)
    // -----------------------------------------------------------------------
    void apply_rope_head(float* vec, int32_t pos) const noexcept {
        const uint32_t half = rotary_dim / 2;
        const float p = static_cast<float>(pos);
        for (uint32_t i = 0; i < half; ++i) {
            float angle = p * rope_inv_freq[i];
            float c = std::cos(angle);
            float s = std::sin(angle);
            float x1 = vec[i];
            float x2 = vec[i + half];
            vec[i]        = x1 * c - x2 * s;
            vec[i + half] = x2 * c + x1 * s;
        }
    }

    void run_qsa_core_ptrs(AttnLayerCpu& attn, const float* qkvg_ptr, float* out_ptr, int32_t token_pos, uint32_t slot_id = 0) {
        auto& attn_st = attn.slots[slot_id];
        const auto& m = file.manifest();
        const uint32_t Hq  = m.num_attention_heads;
        const uint32_t Hkv = m.num_key_value_heads;
        const uint32_t Dh  = m.head_dim;
        const uint32_t q_dim = Hq * Dh;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim = Hkv * Dh;
        const float eps = m.rms_norm_eps;
        const uint32_t pos = static_cast<uint32_t>(token_pos);
        const uint32_t pfx = static_cast<uint32_t>(slot_prefix_len[slot_id]);
        const uint32_t wpos = pos - pfx;
        const uint32_t P_snap = attn.snap_tokens;

        // 1. Preparar Q (y gate si attn_output_gate)
        for (uint32_t h = 0; h < Hq; ++h) {
            const float* src_q = qkvg_ptr + h * (m.attn_output_gate ? 2u * Dh : Dh);
            float* dst_q = q_work.data() + h * Dh;
            rmsnorm_f32(src_q, attn.q_norm_w, dst_q, Dh, eps);
            apply_rope_head(dst_q, token_pos);
            if (m.kv_int8_hadamard) {
                fwht_inplace_norm(dst_q, Dh);
            }
            if (m.attn_output_gate) {
                std::memcpy(gate_buf.data() + h * Dh, src_q + Dh, Dh * sizeof(float));
            }
        }

        // 2. Preparar K y V y escribir en el sufijo privado del slot en `wpos = pos - pfx`
        float tmp_kv[512];
        for (uint32_t h = 0; h < Hkv; ++h) {
            const float* src_k = qkvg_ptr + q_proj_out + h * Dh;
            const float* src_v = qkvg_ptr + q_proj_out + kv_dim + h * Dh;

            rmsnorm_f32(src_k, attn.k_norm_w, tmp_kv, Dh, eps);
            apply_rope_head(tmp_kv, token_pos);
            if (m.kv_int8_hadamard) {
                fwht_inplace_norm(tmp_kv, Dh);
                float amax = 0.0f;
                for (uint32_t d = 0; d < Dh; ++d) amax = std::max(amax, std::fabs(tmp_kv[d]));
                constexpr float kMinScale = 1.0f / 16384.0f;
                uint16_t sc_h = f32_to_fp16(std::max(amax / 127.0f, kMinScale));
                float sc = fp16_to_f32(sc_h);
                float inv_sc = 1.0f / sc;
                int8_t* dst_k = &attn_st.k_cache_i8[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh];
                for (uint32_t d = 0; d < Dh; ++d) {
                    int qv = static_cast<int>(std::nearbyint(tmp_kv[d] * inv_sc));
                    dst_k[d] = static_cast<int8_t>(std::clamp(qv, -127, 127));
                }
                attn_st.k_scales[static_cast<size_t>(h) * slot_kv_cap + wpos] = sc_h;

                std::memcpy(tmp_kv, src_v, Dh * sizeof(float));
                fwht_inplace_norm(tmp_kv, Dh);
                amax = 0.0f;
                for (uint32_t d = 0; d < Dh; ++d) amax = std::max(amax, std::fabs(tmp_kv[d]));
                sc_h = f32_to_fp16(std::max(amax / 127.0f, kMinScale));
                sc = fp16_to_f32(sc_h);
                inv_sc = 1.0f / sc;
                int8_t* dst_v = &attn_st.v_cache_i8[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh];
                for (uint32_t d = 0; d < Dh; ++d) {
                    int qv = static_cast<int>(std::nearbyint(tmp_kv[d] * inv_sc));
                    dst_v[d] = static_cast<int8_t>(std::clamp(qv, -127, 127));
                }
                attn_st.v_scales[static_cast<size_t>(h) * slot_kv_cap + wpos] = sc_h;
            } else {
                std::memcpy(&attn_st.k_cache_f32[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh], tmp_kv, Dh * sizeof(float));
                std::memcpy(&attn_st.v_cache_f32[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh], src_v,  Dh * sizeof(float));
            }
        }

        // 3. Atención causal sobre T = pos + 1 tokens (Prefix KV Zero-Copy: [0..pfx) compartido + [pfx..T) privado)
        const uint32_t T = pos + 1;
        const uint32_t rep = Hq / Hkv;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(Dh));
        const bool fuse_had_o = is_rotated && (had_o_block == Dh);

        if (m.kv_int8_hadamard && rep == 4) {
            const uint32_t nt_pool = pool.num_threads();
            uint32_t n_splits = (T >= 128 && nt_pool > Hkv) ? std::min(kMaxQsaSplits, (nt_pool + Hkv - 1) / Hkv) : 1u;
            const uint32_t total_tasks = Hkv * n_splits;

            pool.dispatch(total_tasks, [&](uint32_t tid, uint32_t nt) {
                for (uint32_t task = tid; task < total_tasks; task += nt) {
                    const uint32_t hkv = task / n_splits;
                    const uint32_t sp  = task % n_splits;
                    const uint32_t t0  = (T * sp) / n_splits;
                    const uint32_t t1  = (T * (sp + 1)) / n_splits;
                    const uint32_t pfx_end   = std::min(t1, pfx);
                    const uint32_t sfx_start = std::max(t0, pfx);
                    const uint32_t hq0 = hkv * 4;

                    const float* q0 = q_work.data() + (hq0 + 0) * Dh;
                    const float* q1 = q_work.data() + (hq0 + 1) * Dh;
                    const float* q2 = q_work.data() + (hq0 + 2) * Dh;
                    const float* q3 = q_work.data() + (hq0 + 3) * Dh;

                    float* sc0 = attn_scores.data() + static_cast<size_t>(hq0 + 0) * max_ctx;
                    float* sc1 = attn_scores.data() + static_cast<size_t>(hq0 + 1) * max_ctx;
                    float* sc2 = attn_scores.data() + static_cast<size_t>(hq0 + 2) * max_ctx;
                    float* sc3 = attn_scores.data() + static_cast<size_t>(hq0 + 3) * max_ctx;

                    float m0 = -std::numeric_limits<float>::infinity();
                    float m1 = m0, m2 = m0, m3 = m0;
                    float dots[4];
                    if (t0 < pfx_end) {
                        const int8_t* kc_sh   = &attn.snap_k_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                        const uint16_t* ks_sh = &attn.snap_k_scales[static_cast<size_t>(hkv) * P_snap];
                        for (uint32_t t = t0; t < pfx_end; ++t) {
                            dot4_f32_i8(q0, q1, q2, q3, kc_sh + static_cast<size_t>(t) * Dh, Dh, dots);
                            float mult = fp16_to_f32(ks_sh[t]) * inv_sqrt_d;
                            float s0 = dots[0] * mult; sc0[t] = s0; if (s0 > m0) m0 = s0;
                            float s1 = dots[1] * mult; sc1[t] = s1; if (s1 > m1) m1 = s1;
                            float s2 = dots[2] * mult; sc2[t] = s2; if (s2 > m2) m2 = s2;
                            float s3 = dots[3] * mult; sc3[t] = s3; if (s3 > m3) m3 = s3;
                        }
                    }
                    if (sfx_start < t1) {
                        const int8_t* kc   = &attn_st.k_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        const uint16_t* ks = &attn_st.k_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                        for (uint32_t t = sfx_start; t < t1; ++t) {
                            uint32_t ti = t - pfx;
                            dot4_f32_i8(q0, q1, q2, q3, kc + static_cast<size_t>(ti) * Dh, Dh, dots);
                            float mult = fp16_to_f32(ks[ti]) * inv_sqrt_d;
                            float s0 = dots[0] * mult; sc0[t] = s0; if (s0 > m0) m0 = s0;
                            float s1 = dots[1] * mult; sc1[t] = s1; if (s1 > m1) m1 = s1;
                            float s2 = dots[2] * mult; sc2[t] = s2; if (s2 > m2) m2 = s2;
                            float s3 = dots[3] * mult; sc3[t] = s3; if (s3 > m3) m3 = s3;
                        }
                    }

                    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                    for (uint32_t t = t0; t < t1; ++t) {
                        float e0 = std::exp(sc0[t] - m0); sc0[t] = e0; l0 += e0;
                        float e1 = std::exp(sc1[t] - m1); sc1[t] = e1; l1 += e1;
                        float e2 = std::exp(sc2[t] - m2); sc2[t] = e2; l2 += e2;
                        float e3 = std::exp(sc3[t] - m3); sc3[t] = e3; l3 += e3;
                    }

                    const size_t po_base = (static_cast<size_t>(sp) * Hq + hq0) * Dh;
                    float* o0 = attn_part_o.data() + po_base + 0 * Dh;
                    float* o1 = attn_part_o.data() + po_base + 1 * Dh;
                    float* o2 = attn_part_o.data() + po_base + 2 * Dh;
                    float* o3 = attn_part_o.data() + po_base + 3 * Dh;
                    std::memset(o0, 0, 4 * Dh * sizeof(float));

                    if (t0 < pfx_end) {
                        const int8_t* vc_sh   = &attn.snap_v_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                        const uint16_t* vs_sh = &attn.snap_v_scales[static_cast<size_t>(hkv) * P_snap];
                        for (uint32_t t = t0; t < pfx_end; ++t) {
                            float w0 = sc0[t], w1 = sc1[t], w2 = sc2[t], w3 = sc3[t];
                            if ((w0 + w1 + w2 + w3) > 0.0f) {
                                float vsc = fp16_to_f32(vs_sh[t]);
                                axpy4_i8(o0, o1, o2, o3, vc_sh + static_cast<size_t>(t) * Dh,
                                         w0 * vsc, w1 * vsc, w2 * vsc, w3 * vsc, Dh);
                            }
                        }
                    }
                    if (sfx_start < t1) {
                        const int8_t* vc   = &attn_st.v_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        const uint16_t* vs = &attn_st.v_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                        for (uint32_t t = sfx_start; t < t1; ++t) {
                            float w0 = sc0[t], w1 = sc1[t], w2 = sc2[t], w3 = sc3[t];
                            if ((w0 + w1 + w2 + w3) > 0.0f) {
                                uint32_t ti = t - pfx;
                                float vsc = fp16_to_f32(vs[ti]);
                                axpy4_i8(o0, o1, o2, o3, vc + static_cast<size_t>(ti) * Dh,
                                         w0 * vsc, w1 * vsc, w2 * vsc, w3 * vsc, Dh);
                            }
                        }
                    }

                    attn_part_m[sp * Hq + hq0 + 0] = m0; attn_part_l[sp * Hq + hq0 + 0] = l0;
                    attn_part_m[sp * Hq + hq0 + 1] = m1; attn_part_l[sp * Hq + hq0 + 1] = l1;
                    attn_part_m[sp * Hq + hq0 + 2] = m2; attn_part_l[sp * Hq + hq0 + 2] = l2;
                    attn_part_m[sp * Hq + hq0 + 3] = m3; attn_part_l[sp * Hq + hq0 + 3] = l3;
                }
            });

            for (uint32_t hq = 0; hq < Hq; ++hq) {
                float m_glob = -std::numeric_limits<float>::infinity();
                for (uint32_t sp = 0; sp < n_splits; ++sp) {
                    if (attn_part_l[sp * Hq + hq] > 0.0f) {
                        m_glob = std::max(m_glob, attn_part_m[sp * Hq + hq]);
                    }
                }
                float* out_h = out_ptr + hq * Dh;
                std::memset(out_h, 0, Dh * sizeof(float));
                float l_glob = 0.0f;
                for (uint32_t sp = 0; sp < n_splits; ++sp) {
                    float lsp = attn_part_l[sp * Hq + hq];
                    if (lsp <= 0.0f) continue;
                    float alpha = std::exp(attn_part_m[sp * Hq + hq] - m_glob);
                    l_glob += lsp * alpha;
                    const float* po = attn_part_o.data() + (static_cast<size_t>(sp) * Hq + hq) * Dh;
                    axpy_f32(out_h, po, alpha, Dh);
                }
                const float inv_l = 1.0f / l_glob;
                for (uint32_t d = 0; d < Dh; ++d) out_h[d] *= inv_l;

                fwht_inplace_norm(out_h, Dh);
                if (m.attn_output_gate) {
                    const float* gh = gate_buf.data() + hq * Dh;
                    for (uint32_t d = 0; d < Dh; ++d) out_h[d] *= sigmoid_f32(gh[d]);
                }
                if (fuse_had_o) {
                    fwht_inplace_norm(out_h, Dh);
                }
            }
        } else {
        pool.dispatch(Hq, [&](uint32_t tid, uint32_t nt) {
            const uint32_t h0 = (Hq * tid) / nt;
            const uint32_t h1 = (Hq * (tid + 1)) / nt;
            const uint32_t pfx_end = std::min(T, pfx);
            for (uint32_t hq = h0; hq < h1; ++hq) {
                const uint32_t hkv = hq / rep;
                const float* qh    = q_work.data() + hq * Dh;
                float* scores      = attn_scores.data() + static_cast<size_t>(hq) * max_ctx;
                float* out_h       = out_ptr + hq * Dh;
                std::memset(out_h, 0, Dh * sizeof(float));

                float max_s = -std::numeric_limits<float>::infinity();
                if (m.kv_int8_hadamard) {
                    if (pfx_end > 0) {
                        const int8_t* kc_sh   = &attn.snap_k_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                        const uint16_t* ks_sh = &attn.snap_k_scales[static_cast<size_t>(hkv) * P_snap];
                        for (uint32_t t = 0; t < pfx_end; ++t) {
                            float s = dot_f32_i8(qh, kc_sh + static_cast<size_t>(t) * Dh, Dh) * fp16_to_f32(ks_sh[t]) * inv_sqrt_d;
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                    }
                    const int8_t* kc   = &attn_st.k_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                    const uint16_t* ks = &attn_st.k_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                    for (uint32_t t = pfx_end; t < T; ++t) {
                        uint32_t ti = t - pfx;
                        float s = dot_f32_i8(qh, kc + static_cast<size_t>(ti) * Dh, Dh) * fp16_to_f32(ks[ti]) * inv_sqrt_d;
                        scores[t] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (uint32_t t = 0; t < T; ++t) {
                        float e = std::exp(scores[t] - max_s);
                        scores[t] = e;
                        sum_e += e;
                    }
                    const float inv_sum = 1.0f / sum_e;
                    if (pfx_end > 0) {
                        const int8_t* vc_sh   = &attn.snap_v_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                        const uint16_t* vs_sh = &attn.snap_v_scales[static_cast<size_t>(hkv) * P_snap];
                        for (uint32_t t = 0; t < pfx_end; ++t) {
                            float p = scores[t] * inv_sum;
                            if (p > 0.0f) axpy_i8(out_h, vc_sh + static_cast<size_t>(t) * Dh, p * fp16_to_f32(vs_sh[t]), Dh);
                        }
                    }
                    const int8_t* vc   = &attn_st.v_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                    const uint16_t* vs = &attn_st.v_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                    for (uint32_t t = pfx_end; t < T; ++t) {
                        float p = scores[t] * inv_sum;
                        if (p > 0.0f) {
                            uint32_t ti = t - pfx;
                            axpy_i8(out_h, vc + static_cast<size_t>(ti) * Dh, p * fp16_to_f32(vs[ti]), Dh);
                        }
                    }
                    fwht_inplace_norm(out_h, Dh);
                } else {
                    if (pfx_end > 0) {
                        const float* kc_sh = &attn.snap_k_f32[static_cast<size_t>(hkv) * P_snap * Dh];
                        for (uint32_t t = 0; t < pfx_end; ++t) {
                            float s = dot_f32_f32(qh, kc_sh + static_cast<size_t>(t) * Dh, Dh) * inv_sqrt_d;
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                    }
                    const float* kc = &attn_st.k_cache_f32[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                    for (uint32_t t = pfx_end; t < T; ++t) {
                        float s = dot_f32_f32(qh, kc + static_cast<size_t>(t - pfx) * Dh, Dh) * inv_sqrt_d;
                        scores[t] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (uint32_t t = 0; t < T; ++t) {
                        float e = std::exp(scores[t] - max_s);
                        scores[t] = e;
                        sum_e += e;
                    }
                    const float inv_sum = 1.0f / sum_e;
                    if (pfx_end > 0) {
                        const float* vc_sh = &attn.snap_v_f32[static_cast<size_t>(hkv) * P_snap * Dh];
                        for (uint32_t t = 0; t < pfx_end; ++t) {
                            float p = scores[t] * inv_sum;
                            if (p > 0.0f) axpy_f32(out_h, vc_sh + static_cast<size_t>(t) * Dh, p, Dh);
                        }
                    }
                    const float* vc = &attn_st.v_cache_f32[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                    for (uint32_t t = pfx_end; t < T; ++t) {
                        float p = scores[t] * inv_sum;
                        if (p > 0.0f) axpy_f32(out_h, vc + static_cast<size_t>(t - pfx) * Dh, p, Dh);
                    }
                }

                if (m.attn_output_gate) {
                    const float* gh = gate_buf.data() + hq * Dh;
                    for (uint32_t d = 0; d < Dh; ++d) {
                        out_h[d] *= sigmoid_f32(gh[d]);
                    }
                }
                if (fuse_had_o) {
                    fwht_inplace_norm(out_h, Dh);
                }
            }
        });
        }

        if (is_rotated && had_o_block > 0 && !fuse_had_o && (q_dim % had_o_block == 0)) {
            for (uint32_t off = 0; off < q_dim; off += had_o_block) {
                fwht_inplace_norm(out_ptr + off, had_o_block);
            }
        }
    }

    void run_qsa_core(AttnLayerCpu& attn, uint32_t slot_id = 0) {
        run_qsa_core_ptrs(attn, proj_buf.data(), attn_out.data(), slot_cur_pos[slot_id], slot_id);
    }

    // QSA batcheado FlashAttention-tiled sobre M tokens: lee K/V-cache 1x en vez de Mx!
    void run_qsa_core_batch(AttnLayerCpu& attn, const float* qkvg_b, uint32_t qkvg_stride,
                            float* out_b, uint32_t M, int32_t start_pos, uint32_t slot_id = 0) {
        auto& attn_st = attn.slots[slot_id];
        const auto& m = file.manifest();
        const uint32_t Hq  = m.num_attention_heads;
        const uint32_t Hkv = m.num_key_value_heads;
        const uint32_t Dh  = m.head_dim;
        const uint32_t q_dim = Hq * Dh;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim = Hkv * Dh;
        const float eps = m.rms_norm_eps;

        // 1. Preparar Q, gate, K y V para todos los M tokens y escribir en el sufijo privado del slot
        const uint32_t pfx = static_cast<uint32_t>(slot_prefix_len[slot_id]);
        const uint32_t P_snap = attn.snap_tokens;
        float tmp_kv[512];
        for (uint32_t mt = 0; mt < M; ++mt) {
            const float* qkvg_ptr = qkvg_b + static_cast<size_t>(mt) * qkvg_stride;
            const int32_t tpos    = start_pos + static_cast<int32_t>(mt);
            const uint32_t wpos   = static_cast<uint32_t>(tpos) - pfx;
            float* qw_t = q_work_b.data() + static_cast<size_t>(mt) * q_dim;
            float* gb_t = gate_buf_b.data() + static_cast<size_t>(mt) * q_dim;

            for (uint32_t h = 0; h < Hq; ++h) {
                const float* src_q = qkvg_ptr + h * (m.attn_output_gate ? 2u * Dh : Dh);
                float* dst_q = qw_t + h * Dh;
                rmsnorm_f32(src_q, attn.q_norm_w, dst_q, Dh, eps);
                apply_rope_head(dst_q, tpos);
                if (m.kv_int8_hadamard) fwht_inplace_norm(dst_q, Dh);
                if (m.attn_output_gate) std::memcpy(gb_t + h * Dh, src_q + Dh, Dh * sizeof(float));
            }
            for (uint32_t h = 0; h < Hkv; ++h) {
                const float* src_k = qkvg_ptr + q_proj_out + h * Dh;
                const float* src_v = qkvg_ptr + q_proj_out + kv_dim + h * Dh;
                rmsnorm_f32(src_k, attn.k_norm_w, tmp_kv, Dh, eps);
                apply_rope_head(tmp_kv, tpos);
                if (m.kv_int8_hadamard) {
                    fwht_inplace_norm(tmp_kv, Dh);
                    float amax = 0.0f;
                    for (uint32_t d = 0; d < Dh; ++d) amax = std::max(amax, std::fabs(tmp_kv[d]));
                    constexpr float kMinScale = 1.0f / 16384.0f;
                    uint16_t sc_h = f32_to_fp16(std::max(amax / 127.0f, kMinScale));
                    float inv_sc = 1.0f / fp16_to_f32(sc_h);
                    int8_t* dst_k = &attn_st.k_cache_i8[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh];
                    for (uint32_t d = 0; d < Dh; ++d) {
                        dst_k[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(tmp_kv[d] * inv_sc)), -127, 127));
                    }
                    attn_st.k_scales[static_cast<size_t>(h) * slot_kv_cap + wpos] = sc_h;

                    std::memcpy(tmp_kv, src_v, Dh * sizeof(float));
                    fwht_inplace_norm(tmp_kv, Dh);
                    amax = 0.0f;
                    for (uint32_t d = 0; d < Dh; ++d) amax = std::max(amax, std::fabs(tmp_kv[d]));
                    sc_h = f32_to_fp16(std::max(amax / 127.0f, kMinScale));
                    inv_sc = 1.0f / fp16_to_f32(sc_h);
                    int8_t* dst_v = &attn_st.v_cache_i8[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh];
                    for (uint32_t d = 0; d < Dh; ++d) {
                        dst_v[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(tmp_kv[d] * inv_sc)), -127, 127));
                    }
                    attn_st.v_scales[static_cast<size_t>(h) * slot_kv_cap + wpos] = sc_h;
                } else {
                    std::memcpy(&attn_st.k_cache_f32[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh], tmp_kv, Dh * sizeof(float));
                    std::memcpy(&attn_st.v_cache_f32[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh], src_v,  Dh * sizeof(float));
                }
            }
        }

        // 2. Atención FlashAttention-tiled paralelizada sobre Hq=16 cabezas (Prefix KV Zero-Copy!)
        const uint32_t T_total = static_cast<uint32_t>(start_pos) + M;
        const uint32_t rep = Hq / Hkv;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(Dh));
        const bool fuse_had_o = is_rotated && (had_o_block == Dh);
        constexpr uint32_t kTileT = 256;

        pool.dispatch(Hq, [&](uint32_t tid, uint32_t nt) {
            const uint32_t h0 = (Hq * tid) / nt;
            const uint32_t h1 = (Hq * (tid + 1)) / nt;

            std::vector<float> acc_buf(static_cast<size_t>(M) * Dh, 0.0f);
            std::vector<float> scores_tile(static_cast<size_t>(M) * kTileT, 0.0f);
            float m_cur[kCpuPrefillTile];
            float l_cur[kCpuPrefillTile];
            const float* q_ptrs[kCpuPrefillTile];

            for (uint32_t hq = h0; hq < h1; ++hq) {
                const uint32_t hkv = hq / rep;
                for (uint32_t mt = 0; mt < M; ++mt) {
                    q_ptrs[mt] = q_work_b.data() + static_cast<size_t>(mt) * q_dim + hq * Dh;
                    m_cur[mt]  = -std::numeric_limits<float>::infinity();
                    l_cur[mt]  = 0.0f;
                }
                std::fill(acc_buf.begin(), acc_buf.end(), 0.0f);

                const int8_t* sh_kc_i8   = (m.kv_int8_hadamard && P_snap > 0) ? &attn.snap_k_i8[static_cast<size_t>(hkv) * P_snap * Dh] : nullptr;
                const uint16_t* sh_ks_16 = (m.kv_int8_hadamard && P_snap > 0) ? &attn.snap_k_scales[static_cast<size_t>(hkv) * P_snap] : nullptr;
                const int8_t* sh_vc_i8   = (m.kv_int8_hadamard && P_snap > 0) ? &attn.snap_v_i8[static_cast<size_t>(hkv) * P_snap * Dh] : nullptr;
                const uint16_t* sh_vs_16 = (m.kv_int8_hadamard && P_snap > 0) ? &attn.snap_v_scales[static_cast<size_t>(hkv) * P_snap] : nullptr;
                const float* sh_kc_f32   = (!m.kv_int8_hadamard && P_snap > 0) ? &attn.snap_k_f32[static_cast<size_t>(hkv) * P_snap * Dh] : nullptr;
                const float* sh_vc_f32   = (!m.kv_int8_hadamard && P_snap > 0) ? &attn.snap_v_f32[static_cast<size_t>(hkv) * P_snap * Dh] : nullptr;

                const int8_t* kc_i8   = m.kv_int8_hadamard ? &attn_st.k_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh] : nullptr;
                const uint16_t* ks_16 = m.kv_int8_hadamard ? &attn_st.k_scales[static_cast<size_t>(hkv) * slot_kv_cap] : nullptr;
                const int8_t* vc_i8   = m.kv_int8_hadamard ? &attn_st.v_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh] : nullptr;
                const uint16_t* vs_16 = m.kv_int8_hadamard ? &attn_st.v_scales[static_cast<size_t>(hkv) * slot_kv_cap] : nullptr;
                const float* kc_f32   = m.kv_int8_hadamard ? nullptr : &attn_st.k_cache_f32[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                const float* vc_f32   = m.kv_int8_hadamard ? nullptr : &attn_st.v_cache_f32[static_cast<size_t>(hkv) * slot_kv_cap * Dh];

                for (uint32_t t0 = 0; t0 < T_total; t0 += kTileT) {
                    const uint32_t t1 = std::min(t0 + kTileT, T_total);
                    const uint32_t tlen = t1 - t0;

                    float tile_max[kCpuPrefillTile];
                    for (uint32_t mt = 0; mt < M; ++mt) tile_max[mt] = -std::numeric_limits<float>::infinity();

                    // Pass 1 del tile: cargar K[t] UNA sola vez para los M tokens!
                    for (uint32_t dt = 0; dt < tlen; ++dt) {
                        const uint32_t t = t0 + dt;
                        const bool use_sh = (t < pfx);
                        const uint32_t ti = use_sh ? t : (t - pfx);
                        if (m.kv_int8_hadamard) {
                            const int8_t* kt = (use_sh ? sh_kc_i8 : kc_i8) + static_cast<size_t>(ti) * Dh;
                            const float mult = fp16_to_f32((use_sh ? sh_ks_16 : ks_16)[ti]) * inv_sqrt_d;
                            uint32_t mt = 0;
                            for (; mt + 4 <= M; mt += 4) {
                                float d4[4];
                                dot4_f32_i8(q_ptrs[mt], q_ptrs[mt + 1], q_ptrs[mt + 2], q_ptrs[mt + 3], kt, Dh, d4);
                                for (uint32_t u = 0; u < 4; ++u) {
                                    uint32_t idx = mt + u;
                                    if (t <= static_cast<uint32_t>(start_pos) + idx) {
                                        float s = d4[u] * mult;
                                        scores_tile[static_cast<size_t>(idx) * kTileT + dt] = s;
                                        if (s > tile_max[idx]) tile_max[idx] = s;
                                    } else {
                                        scores_tile[static_cast<size_t>(idx) * kTileT + dt] = -std::numeric_limits<float>::infinity();
                                    }
                                }
                            }
                            for (; mt < M; ++mt) {
                                if (t <= static_cast<uint32_t>(start_pos) + mt) {
                                    float s = dot_f32_i8(q_ptrs[mt], kt, Dh) * mult;
                                    scores_tile[static_cast<size_t>(mt) * kTileT + dt] = s;
                                    if (s > tile_max[mt]) tile_max[mt] = s;
                                } else {
                                    scores_tile[static_cast<size_t>(mt) * kTileT + dt] = -std::numeric_limits<float>::infinity();
                                }
                            }
                        } else {
                            const float* kt = (use_sh ? sh_kc_f32 : kc_f32) + static_cast<size_t>(ti) * Dh;
                            for (uint32_t mt = 0; mt < M; ++mt) {
                                if (t <= static_cast<uint32_t>(start_pos) + mt) {
                                    float s = dot_f32_f32(q_ptrs[mt], kt, Dh) * inv_sqrt_d;
                                    scores_tile[static_cast<size_t>(mt) * kTileT + dt] = s;
                                    if (s > tile_max[mt]) tile_max[mt] = s;
                                } else {
                                    scores_tile[static_cast<size_t>(mt) * kTileT + dt] = -std::numeric_limits<float>::infinity();
                                }
                            }
                        }
                    }

                    // Online softmax update por token mt
                    for (uint32_t mt = 0; mt < M; ++mt) {
                        float* st = scores_tile.data() + static_cast<size_t>(mt) * kTileT;
                        if (tile_max[mt] == -std::numeric_limits<float>::infinity()) {
                            std::memset(st, 0, tlen * sizeof(float));
                            continue;
                        }
                        float m_new = std::max(m_cur[mt], tile_max[mt]);
                        if (l_cur[mt] > 0.0f && m_new > m_cur[mt]) {
                            float alpha = std::exp(m_cur[mt] - m_new);
                            l_cur[mt] *= alpha;
                            float* am = acc_buf.data() + static_cast<size_t>(mt) * Dh;
                            for (uint32_t d = 0; d < Dh; ++d) am[d] *= alpha;
                        }
                        m_cur[mt] = m_new;
                        float l_add = 0.0f;
                        for (uint32_t dt = 0; dt < tlen; ++dt) {
                            float s = st[dt];
                            if (s > -1e30f) {
                                float e = std::exp(s - m_new);
                                st[dt] = e;
                                l_add += e;
                            } else {
                                st[dt] = 0.0f;
                            }
                        }
                        l_cur[mt] += l_add;
                    }

                    // Pass 2 del tile: cargar V[t] UNA sola vez para los M tokens!
                    for (uint32_t dt = 0; dt < tlen; ++dt) {
                        const uint32_t t = t0 + dt;
                        const bool use_sh = (t < pfx);
                        const uint32_t ti = use_sh ? t : (t - pfx);
                        if (m.kv_int8_hadamard) {
                            const int8_t* vt = (use_sh ? sh_vc_i8 : vc_i8) + static_cast<size_t>(ti) * Dh;
                            const float vsc  = fp16_to_f32((use_sh ? sh_vs_16 : vs_16)[ti]);
                            uint32_t mt = 0;
                            for (; mt + 4 <= M; mt += 4) {
                                float w0 = scores_tile[static_cast<size_t>(mt + 0) * kTileT + dt];
                                float w1 = scores_tile[static_cast<size_t>(mt + 1) * kTileT + dt];
                                float w2 = scores_tile[static_cast<size_t>(mt + 2) * kTileT + dt];
                                float w3 = scores_tile[static_cast<size_t>(mt + 3) * kTileT + dt];
                                if ((w0 + w1 + w2 + w3) > 0.0f) {
                                    axpy4_i8(acc_buf.data() + static_cast<size_t>(mt + 0) * Dh,
                                             acc_buf.data() + static_cast<size_t>(mt + 1) * Dh,
                                             acc_buf.data() + static_cast<size_t>(mt + 2) * Dh,
                                             acc_buf.data() + static_cast<size_t>(mt + 3) * Dh,
                                             vt, w0 * vsc, w1 * vsc, w2 * vsc, w3 * vsc, Dh);
                                }
                            }
                            for (; mt < M; ++mt) {
                                float w = scores_tile[static_cast<size_t>(mt) * kTileT + dt];
                                if (w > 0.0f) axpy_i8(acc_buf.data() + static_cast<size_t>(mt) * Dh, vt, w * vsc, Dh);
                            }
                        } else {
                            const float* vt = (use_sh ? sh_vc_f32 : vc_f32) + static_cast<size_t>(ti) * Dh;
                            for (uint32_t mt = 0; mt < M; ++mt) {
                                float w = scores_tile[static_cast<size_t>(mt) * kTileT + dt];
                                if (w > 0.0f) axpy_f32(acc_buf.data() + static_cast<size_t>(mt) * Dh, vt, w, Dh);
                            }
                        }
                    }
                }

                // Finalizar cada token mt: / l_cur -> H_D unrotate -> gate -> H_o
                for (uint32_t mt = 0; mt < M; ++mt) {
                    float* out_h = out_b + static_cast<size_t>(mt) * q_dim + hq * Dh;
                    const float* am = acc_buf.data() + static_cast<size_t>(mt) * Dh;
                    const float inv_l = 1.0f / l_cur[mt];
                    for (uint32_t d = 0; d < Dh; ++d) out_h[d] = am[d] * inv_l;
                    if (m.kv_int8_hadamard) fwht_inplace_norm(out_h, Dh);
                    if (m.attn_output_gate) {
                        const float* gh = gate_buf_b.data() + static_cast<size_t>(mt) * q_dim + hq * Dh;
                        for (uint32_t d = 0; d < Dh; ++d) out_h[d] *= sigmoid_f32(gh[d]);
                    }
                    if (fuse_had_o) fwht_inplace_norm(out_h, Dh);
                }
            }
        });

        if (is_rotated && had_o_block > 0 && !fuse_had_o && (q_dim % had_o_block == 0)) {
            for (uint32_t mt = 0; mt < M; ++mt) {
                float* ot = out_b + static_cast<size_t>(mt) * q_dim;
                for (uint32_t off = 0; off < q_dim; off += had_o_block) {
                    fwht_inplace_norm(ot + off, had_o_block);
                }
            }
        }
    }

    // QSA Multi-Slot: actualiza KV-cache y calcula atención para B slots independientes en paralelo!
    void run_qsa_core_multislot(AttnLayerCpu& attn, const float* qkvg_b, uint32_t qkvg_stride,
                                float* out_b, const uint32_t* slot_ids, uint32_t B) {
        const auto& m = file.manifest();
        const uint32_t Hq  = m.num_attention_heads;
        const uint32_t Hkv = m.num_key_value_heads;
        const uint32_t Dh  = m.head_dim;
        const uint32_t q_dim = Hq * Dh;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim = Hkv * Dh;
        const float eps = m.rms_norm_eps;

        // 1. Preparar Q, gate, K, V y escribir en el sufijo privado de cada slot en paralelo
        const uint32_t P_snap = attn.snap_tokens;
        pool.dispatch(B, [&](uint32_t tid, uint32_t nt) {
            float tmp_kv[512];
            for (uint32_t b = tid; b < B; b += nt) {
                const uint32_t sid = slot_ids[b];
                auto& attn_st = attn.slots[sid];
                const int32_t tpos  = slot_cur_pos[sid];
                const uint32_t pfx  = static_cast<uint32_t>(slot_prefix_len[sid]);
                const uint32_t wpos = static_cast<uint32_t>(tpos) - pfx;
                const float* qkvg_ptr = qkvg_b + static_cast<size_t>(b) * qkvg_stride;
                float* qw_t = q_work_b.data() + static_cast<size_t>(b) * q_dim;
                float* gb_t = gate_buf_b.data() + static_cast<size_t>(b) * q_dim;

                for (uint32_t h = 0; h < Hq; ++h) {
                    const float* src_q = qkvg_ptr + h * (m.attn_output_gate ? 2u * Dh : Dh);
                    float* dst_q = qw_t + h * Dh;
                    rmsnorm_f32(src_q, attn.q_norm_w, dst_q, Dh, eps);
                    apply_rope_head(dst_q, tpos);
                    if (m.kv_int8_hadamard) fwht_inplace_norm(dst_q, Dh);
                    if (m.attn_output_gate) std::memcpy(gb_t + h * Dh, src_q + Dh, Dh * sizeof(float));
                }
                for (uint32_t h = 0; h < Hkv; ++h) {
                    const float* src_k = qkvg_ptr + q_proj_out + h * Dh;
                    const float* src_v = qkvg_ptr + q_proj_out + kv_dim + h * Dh;
                    rmsnorm_f32(src_k, attn.k_norm_w, tmp_kv, Dh, eps);
                    apply_rope_head(tmp_kv, tpos);
                    if (m.kv_int8_hadamard) {
                        fwht_inplace_norm(tmp_kv, Dh);
                        float amax = 0.0f;
                        for (uint32_t d = 0; d < Dh; ++d) amax = std::max(amax, std::fabs(tmp_kv[d]));
                        constexpr float kMinScale = 1.0f / 16384.0f;
                        uint16_t sc_h = f32_to_fp16(std::max(amax / 127.0f, kMinScale));
                        float inv_sc = 1.0f / fp16_to_f32(sc_h);
                        int8_t* dst_k = &attn_st.k_cache_i8[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh];
                        for (uint32_t d = 0; d < Dh; ++d) {
                            dst_k[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(tmp_kv[d] * inv_sc)), -127, 127));
                        }
                        attn_st.k_scales[static_cast<size_t>(h) * slot_kv_cap + wpos] = sc_h;

                        std::memcpy(tmp_kv, src_v, Dh * sizeof(float));
                        fwht_inplace_norm(tmp_kv, Dh);
                        amax = 0.0f;
                        for (uint32_t d = 0; d < Dh; ++d) amax = std::max(amax, std::fabs(tmp_kv[d]));
                        sc_h = f32_to_fp16(std::max(amax / 127.0f, kMinScale));
                        inv_sc = 1.0f / fp16_to_f32(sc_h);
                        int8_t* dst_v = &attn_st.v_cache_i8[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh];
                        for (uint32_t d = 0; d < Dh; ++d) {
                            dst_v[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(tmp_kv[d] * inv_sc)), -127, 127));
                        }
                        attn_st.v_scales[static_cast<size_t>(h) * slot_kv_cap + wpos] = sc_h;
                    } else {
                        std::memcpy(&attn_st.k_cache_f32[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh], tmp_kv, Dh * sizeof(float));
                        std::memcpy(&attn_st.v_cache_f32[(static_cast<size_t>(h) * slot_kv_cap + wpos) * Dh], src_v,  Dh * sizeof(float));
                    }
                }
            }
        });

        // 2. Atención paralelizada sobre (B * Hkv) con Prefix KV Zero-Copy (2 loops sin branches!)
        const uint32_t rep = Hq / Hkv;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(Dh));
        const bool fuse_had_o = is_rotated && (had_o_block == Dh);

        if (m.kv_int8_hadamard && rep == 4) {
            const uint32_t total_tasks = B * Hkv;
            pool.dispatch(total_tasks, [&](uint32_t tid, uint32_t nt) {
                std::vector<float> sc_buf;
                for (uint32_t task = tid; task < total_tasks; task += nt) {
                    const uint32_t b   = task / Hkv;
                    const uint32_t hkv = task % Hkv;
                    const uint32_t sid = slot_ids[b];
                    const auto& attn_st = attn.slots[sid];
                    const uint32_t T = static_cast<uint32_t>(slot_cur_pos[sid]) + 1;
                    const uint32_t pfx = static_cast<uint32_t>(slot_prefix_len[sid]);
                    const uint32_t pfx_end = std::min(T, pfx);
                    const uint32_t hq0 = hkv * 4;

                    if (sc_buf.size() < 4 * static_cast<size_t>(T)) sc_buf.resize(4 * static_cast<size_t>(T));
                    float* sc0 = sc_buf.data() + 0 * T;
                    float* sc1 = sc_buf.data() + 1 * T;
                    float* sc2 = sc_buf.data() + 2 * T;
                    float* sc3 = sc_buf.data() + 3 * T;

                    const float* qw_t = q_work_b.data() + static_cast<size_t>(b) * q_dim;
                    const float* q0 = qw_t + (hq0 + 0) * Dh;
                    const float* q1 = qw_t + (hq0 + 1) * Dh;
                    const float* q2 = qw_t + (hq0 + 2) * Dh;
                    const float* q3 = qw_t + (hq0 + 3) * Dh;

                    float m0 = -std::numeric_limits<float>::infinity();
                    float m1 = m0, m2 = m0, m3 = m0;
                    float dots[4];
                    if (pfx_end > 0) {
                        const int8_t* kc_sh   = &attn.snap_k_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                        const uint16_t* ks_sh = &attn.snap_k_scales[static_cast<size_t>(hkv) * P_snap];
                        for (uint32_t t = 0; t < pfx_end; ++t) {
                            dot4_f32_i8(q0, q1, q2, q3, kc_sh + static_cast<size_t>(t) * Dh, Dh, dots);
                            float mult = fp16_to_f32(ks_sh[t]) * inv_sqrt_d;
                            float s0 = dots[0] * mult; sc0[t] = s0; if (s0 > m0) m0 = s0;
                            float s1 = dots[1] * mult; sc1[t] = s1; if (s1 > m1) m1 = s1;
                            float s2 = dots[2] * mult; sc2[t] = s2; if (s2 > m2) m2 = s2;
                            float s3 = dots[3] * mult; sc3[t] = s3; if (s3 > m3) m3 = s3;
                        }
                    }
                    {
                        const int8_t* kc   = &attn_st.k_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        const uint16_t* ks = &attn_st.k_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                        for (uint32_t t = pfx_end; t < T; ++t) {
                            uint32_t ti = t - pfx;
                            dot4_f32_i8(q0, q1, q2, q3, kc + static_cast<size_t>(ti) * Dh, Dh, dots);
                            float mult = fp16_to_f32(ks[ti]) * inv_sqrt_d;
                            float s0 = dots[0] * mult; sc0[t] = s0; if (s0 > m0) m0 = s0;
                            float s1 = dots[1] * mult; sc1[t] = s1; if (s1 > m1) m1 = s1;
                            float s2 = dots[2] * mult; sc2[t] = s2; if (s2 > m2) m2 = s2;
                            float s3 = dots[3] * mult; sc3[t] = s3; if (s3 > m3) m3 = s3;
                        }
                    }

                    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                    for (uint32_t t = 0; t < T; ++t) {
                        float e0 = std::exp(sc0[t] - m0); sc0[t] = e0; l0 += e0;
                        float e1 = std::exp(sc1[t] - m1); sc1[t] = e1; l1 += e1;
                        float e2 = std::exp(sc2[t] - m2); sc2[t] = e2; l2 += e2;
                        float e3 = std::exp(sc3[t] - m3); sc3[t] = e3; l3 += e3;
                    }

                    float* ob = out_b + static_cast<size_t>(b) * q_dim + hq0 * Dh;
                    float* o0 = ob + 0 * Dh;
                    float* o1 = ob + 1 * Dh;
                    float* o2 = ob + 2 * Dh;
                    float* o3 = ob + 3 * Dh;
                    std::memset(o0, 0, 4 * Dh * sizeof(float));

                    if (pfx_end > 0) {
                        const int8_t* vc_sh   = &attn.snap_v_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                        const uint16_t* vs_sh = &attn.snap_v_scales[static_cast<size_t>(hkv) * P_snap];
                        for (uint32_t t = 0; t < pfx_end; ++t) {
                            float w0 = sc0[t], w1 = sc1[t], w2 = sc2[t], w3 = sc3[t];
                            if ((w0 + w1 + w2 + w3) > 0.0f) {
                                float vsc = fp16_to_f32(vs_sh[t]);
                                axpy4_i8(o0, o1, o2, o3, vc_sh + static_cast<size_t>(t) * Dh,
                                         w0 * vsc, w1 * vsc, w2 * vsc, w3 * vsc, Dh);
                            }
                        }
                    }
                    {
                        const int8_t* vc   = &attn_st.v_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        const uint16_t* vs = &attn_st.v_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                        for (uint32_t t = pfx_end; t < T; ++t) {
                            float w0 = sc0[t], w1 = sc1[t], w2 = sc2[t], w3 = sc3[t];
                            if ((w0 + w1 + w2 + w3) > 0.0f) {
                                uint32_t ti = t - pfx;
                                float vsc = fp16_to_f32(vs[ti]);
                                axpy4_i8(o0, o1, o2, o3, vc + static_cast<size_t>(ti) * Dh,
                                         w0 * vsc, w1 * vsc, w2 * vsc, w3 * vsc, Dh);
                            }
                        }
                    }

                    const float inv_l[4] = {1.0f / l0, 1.0f / l1, 1.0f / l2, 1.0f / l3};
                    for (uint32_t u = 0; u < 4; ++u) {
                        float* out_h = ob + u * Dh;
                        for (uint32_t d = 0; d < Dh; ++d) out_h[d] *= inv_l[u];
                        fwht_inplace_norm(out_h, Dh);
                        if (m.attn_output_gate) {
                            const float* gh = gate_buf_b.data() + static_cast<size_t>(b) * q_dim + (hq0 + u) * Dh;
                            for (uint32_t d = 0; d < Dh; ++d) out_h[d] *= sigmoid_f32(gh[d]);
                        }
                        if (fuse_had_o) fwht_inplace_norm(out_h, Dh);
                    }
                }
            });
        } else {
            const uint32_t total_tasks = B * Hq;
            pool.dispatch(total_tasks, [&](uint32_t tid, uint32_t nt) {
                std::vector<float> scores;
                for (uint32_t task = tid; task < total_tasks; task += nt) {
                    const uint32_t b   = task / Hq;
                    const uint32_t hq  = task % Hq;
                    const uint32_t hkv = hq / rep;
                    const uint32_t sid = slot_ids[b];
                    const auto& attn_st = attn.slots[sid];
                    const uint32_t T = static_cast<uint32_t>(slot_cur_pos[sid]) + 1;
                    const uint32_t pfx = static_cast<uint32_t>(slot_prefix_len[sid]);
                    const uint32_t pfx_end = std::min(T, pfx);
                    if (scores.size() < T) scores.resize(T);

                    const float* qh = q_work_b.data() + static_cast<size_t>(b) * q_dim + hq * Dh;
                    float* out_h = out_b + static_cast<size_t>(b) * q_dim + hq * Dh;
                    std::memset(out_h, 0, Dh * sizeof(float));

                    float max_s = -std::numeric_limits<float>::infinity();
                    if (m.kv_int8_hadamard) {
                        if (pfx_end > 0) {
                            const int8_t* kc_sh   = &attn.snap_k_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                            const uint16_t* ks_sh = &attn.snap_k_scales[static_cast<size_t>(hkv) * P_snap];
                            for (uint32_t t = 0; t < pfx_end; ++t) {
                                float s = dot_f32_i8(qh, kc_sh + static_cast<size_t>(t) * Dh, Dh) * fp16_to_f32(ks_sh[t]) * inv_sqrt_d;
                                scores[t] = s;
                                if (s > max_s) max_s = s;
                            }
                        }
                        const int8_t* kc   = &attn_st.k_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        const uint16_t* ks = &attn_st.k_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                        for (uint32_t t = pfx_end; t < T; ++t) {
                            uint32_t ti = t - pfx;
                            float s = dot_f32_i8(qh, kc + static_cast<size_t>(ti) * Dh, Dh) * fp16_to_f32(ks[ti]) * inv_sqrt_d;
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (uint32_t t = 0; t < T; ++t) { float e = std::exp(scores[t] - max_s); scores[t] = e; sum_e += e; }
                        const float inv_sum = 1.0f / sum_e;
                        if (pfx_end > 0) {
                            const int8_t* vc_sh   = &attn.snap_v_i8[static_cast<size_t>(hkv) * P_snap * Dh];
                            const uint16_t* vs_sh = &attn.snap_v_scales[static_cast<size_t>(hkv) * P_snap];
                            for (uint32_t t = 0; t < pfx_end; ++t) {
                                float p = scores[t] * inv_sum;
                                if (p > 0.0f) axpy_i8(out_h, vc_sh + static_cast<size_t>(t) * Dh, p * fp16_to_f32(vs_sh[t]), Dh);
                            }
                        }
                        const int8_t* vc   = &attn_st.v_cache_i8[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        const uint16_t* vs = &attn_st.v_scales[static_cast<size_t>(hkv) * slot_kv_cap];
                        for (uint32_t t = pfx_end; t < T; ++t) {
                            float p = scores[t] * inv_sum;
                            if (p > 0.0f) {
                                uint32_t ti = t - pfx;
                                axpy_i8(out_h, vc + static_cast<size_t>(ti) * Dh, p * fp16_to_f32(vs[ti]), Dh);
                            }
                        }
                        fwht_inplace_norm(out_h, Dh);
                    } else {
                        if (pfx_end > 0) {
                            const float* kc_sh = &attn.snap_k_f32[static_cast<size_t>(hkv) * P_snap * Dh];
                            for (uint32_t t = 0; t < pfx_end; ++t) {
                                float s = dot_f32_f32(qh, kc_sh + static_cast<size_t>(t) * Dh, Dh) * inv_sqrt_d;
                                scores[t] = s;
                                if (s > max_s) max_s = s;
                            }
                        }
                        const float* kc = &attn_st.k_cache_f32[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        for (uint32_t t = pfx_end; t < T; ++t) {
                            float s = dot_f32_f32(qh, kc + static_cast<size_t>(t - pfx) * Dh, Dh) * inv_sqrt_d;
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (uint32_t t = 0; t < T; ++t) { float e = std::exp(scores[t] - max_s); scores[t] = e; sum_e += e; }
                        const float inv_sum = 1.0f / sum_e;
                        if (pfx_end > 0) {
                            const float* vc_sh = &attn.snap_v_f32[static_cast<size_t>(hkv) * P_snap * Dh];
                            for (uint32_t t = 0; t < pfx_end; ++t) {
                                float p = scores[t] * inv_sum;
                                if (p > 0.0f) axpy_f32(out_h, vc_sh + static_cast<size_t>(t) * Dh, p, Dh);
                            }
                        }
                        const float* vc = &attn_st.v_cache_f32[static_cast<size_t>(hkv) * slot_kv_cap * Dh];
                        for (uint32_t t = pfx_end; t < T; ++t) {
                            float p = scores[t] * inv_sum;
                            if (p > 0.0f) axpy_f32(out_h, vc + static_cast<size_t>(t - pfx) * Dh, p, Dh);
                        }
                    }
                    if (m.attn_output_gate) {
                        const float* gh = gate_buf_b.data() + static_cast<size_t>(b) * q_dim + hq * Dh;
                        for (uint32_t d = 0; d < Dh; ++d) out_h[d] *= sigmoid_f32(gh[d]);
                    }
                    if (fuse_had_o) fwht_inplace_norm(out_h, Dh);
                }
            });
        }

        if (is_rotated && had_o_block > 0 && !fuse_had_o && (q_dim % had_o_block == 0)) {
            for (uint32_t b = 0; b < B; ++b) {
                float* ot = out_b + static_cast<size_t>(b) * q_dim;
                for (uint32_t off = 0; off < q_dim; off += had_o_block) {
                    fwht_inplace_norm(ot + off, had_o_block);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // MLP SwiGLU + H_down online (intercalado por bloques de had_down_block)
    // -----------------------------------------------------------------------
    void run_mlp_act_batch(const float* gu_ptr, float* act_ptr, uint32_t M) {
        const auto& m = file.manifest();
        const uint32_t inter = m.intermediate_size;
        const bool do_had = is_rotated && had_down_block > 0 && (inter % had_down_block == 0);
        const uint32_t blk = (had_down_block > 0 && (inter % had_down_block == 0)) ? had_down_block : inter;
        const uint32_t n_blk = inter / blk;
        const uint32_t total_blk = M * n_blk;

        pool.dispatch(total_blk, [&](uint32_t tid, uint32_t nt) {
            const uint32_t b0 = (total_blk * tid) / nt;
            const uint32_t b1 = (total_blk * (tid + 1)) / nt;
            for (uint32_t tb = b0; tb < b1; ++tb) {
                const uint32_t t = tb / n_blk;
                const uint32_t b = tb % n_blk;
                const float* gate = gu_ptr + (static_cast<size_t>(t) * 2 * inter) + static_cast<size_t>(b) * 2 * blk;
                const float* up   = gate + blk;
                float* dst        = act_ptr + (static_cast<size_t>(t) * inter) + static_cast<size_t>(b) * blk;
                for (uint32_t i = 0; i < blk; ++i) {
                    dst[i] = silu_f32(gate[i]) * up[i];
                }
                if (do_had) {
                    fwht_inplace_norm(dst, blk);
                }
            }
        });
    }

    void run_mlp_act() {
        run_mlp_act_batch(proj_buf.data(), mlp_act.data(), 1u);
    }

    // -----------------------------------------------------------------------
    // Puente Kronecker CODI exacto (maneja H20 Paley asimétrica!)
    // -----------------------------------------------------------------------
    void run_codi_bridge_vec(float* x_vec, float* tmp_a, float* tmp_b) {
        const auto& m = file.manifest();
        const uint32_t D = m.hidden_size;
        rmsnorm_f32(x_vec, nullptr, tmp_a, D, m.rms_norm_eps);

        if (!is_rotated) {
            if (norm_w) {
                for (uint32_t i = 0; i < D; ++i) x_vec[i] = tmp_a[i] * norm_w[i];
            } else {
                std::memcpy(x_vec, tmp_a, D * sizeof(float));
            }
            return;
        }

        const auto& hd = file.hadamard();
        const float* gamma = hd.gamma_final.data();

        if (h_outer_dim == 0) {
            fwht_inplace_norm(tmp_a, D);
            for (uint32_t i = 0; i < D; ++i) tmp_a[i] *= gamma[i];
            fwht_inplace_norm(tmp_a, D);
            std::memcpy(x_vec, tmp_a, D * sizeof(float));
            return;
        }

        const uint32_t M = h_outer_dim;
        const uint32_t N = D / M;
        const float* ho = hd.h_outer.data();

        for (uint32_t r = 0; r < M; ++r) {
            fwht_inplace_norm(tmp_a + r * N, N);
        }

        for (uint32_t r = 0; r < M; ++r) {
            float* dst = tmp_b + r * N;
            std::memset(dst, 0, N * sizeof(float));
            for (uint32_t k = 0; k < M; ++k) {
                axpy_f32(dst, tmp_a + k * N, ho[r * M + k], N);
            }
            const float* gr = gamma + r * N;
            for (uint32_t c = 0; c < N; ++c) dst[c] *= gr[c];
        }

        for (uint32_t r = 0; r < M; ++r) {
            float* dst = tmp_a + r * N;
            std::memset(dst, 0, N * sizeof(float));
            for (uint32_t k = 0; k < M; ++k) {
                axpy_f32(dst, tmp_b + k * N, ho[k * M + r], N);
            }
        }

        for (uint32_t r = 0; r < M; ++r) {
            fwht_inplace_norm(tmp_a + r * N, N);
        }
        std::memcpy(x_vec, tmp_a, D * sizeof(float));
    }

    void run_codi_bridge(uint32_t slot_id = 0) {
        run_codi_bridge_vec(slot_x_res[slot_id].data(), codi_a.data(), codi_b.data());
    }

    // -----------------------------------------------------------------------
    // Forward de todas las capas (1 token sobre slot_x_res[slot_id])
    // -----------------------------------------------------------------------
    uint32_t mlp_interleave_block_cpu() const noexcept {
        const auto& m = file.manifest();
        if (is_rotated && had_down_block > 0 && (m.intermediate_size % had_down_block) == 0) {
            return had_down_block;
        }
        return m.intermediate_size;
    }

    // Aplica suma de LoRAs activos para un slot en (layer_idx, target_id). Retorno inmediato si n_packs == 0 (0 ns en Prosa!).
    void apply_slot_lora(uint32_t slot_id,
                         uint32_t layer_idx,
                         codi::tp::LoraTargetId tid,
                         const float* x_in,
                         float* y_out,
                         uint32_t out_f,
                         uint32_t in_f,
                         uint32_t dst_off,
                         uint32_t mlp_blk) {
        if (slot_id >= slot_lora.size()) return;
        const auto& desc = slot_lora[slot_id];
        if (desc.n_packs == 0) return;

        const size_t site_idx = static_cast<size_t>(layer_idx) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT) +
                                static_cast<size_t>(tid);
        const uint16_t tid_u16 = static_cast<uint16_t>(tid);

        float mid[codi::tp::MAX_ACTIVE_PACKS_PER_SLOT][codi::tp::MAX_LORA_RANK];
        const LoraSiteCpu* active_sites[codi::tp::MAX_ACTIVE_PACKS_PER_SLOT]{};
        float active_w[codi::tp::MAX_ACTIVE_PACKS_PER_SLOT]{};
        uint32_t n_hit = 0;

        for (uint32_t p = 0; p < desc.n_packs; ++p) {
            const uint32_t pslot = desc.pack_slot[p];
            const auto& tp = toolpacks[pslot];
            if (!tp.active || site_idx >= tp.sites.size()) continue;
            const auto& s = tp.sites[site_idx];
            if (s.rank == 0 || !s.A || !s.B) continue;
            const uint32_t rmax = std::min<uint32_t>(s.rank, codi::tp::MAX_LORA_RANK);
            for (uint32_t r = 0; r < rmax; ++r) {
                mid[n_hit][r] = dot_fp16_f32(s.A + static_cast<size_t>(r) * in_f, x_in, in_f);
            }
            active_sites[n_hit] = &s;
            active_w[n_hit] = desc.weight[p];
            ++n_hit;
        }
        if (n_hit == 0) return;

        auto run_rows = [&](uint32_t r0, uint32_t r1) {
            for (uint32_t row = r0; row < r1; ++row) {
                float acc = 0.0f;
                for (uint32_t h = 0; h < n_hit; ++h) {
                    const auto* s = active_sites[h];
                    const uint16_t* b_row = s->B + static_cast<size_t>(row) * s->rank;
                    float sub = 0.0f;
                    for (uint32_t r = 0; r < s->rank; ++r) {
                        sub += fp16_to_f32(b_row[r]) * mid[h][r];
                    }
                    acc += active_w[h] * sub;
                }
                uint32_t dst_row = dst_off + row;
                if (tid_u16 == 7 && mlp_blk > 0) {
                    dst_row = (row / mlp_blk) * (2 * mlp_blk) + (row % mlp_blk);
                } else if (tid_u16 == 8 && mlp_blk > 0) {
                    dst_row = (row / mlp_blk) * (2 * mlp_blk) + mlp_blk + (row % mlp_blk);
                }
                y_out[dst_row] += acc;
            }
        };

        if (out_f >= 2048 && pool.num_threads() > 1) {
            pool.dispatch(out_f, [&](uint32_t tid_w, uint32_t nt) {
                const uint32_t chunk = (out_f + nt - 1) / nt;
                const uint32_t r0 = tid_w * chunk;
                const uint32_t r1 = std::min(r0 + chunk, out_f);
                if (r0 < r1) run_rows(r0, r1);
            });
        } else {
            run_rows(0, out_f);
        }
    }

    void run_all_layers(uint32_t slot_id = 0, uint32_t start_layer = 0, uint32_t end_layer = 0) {
        const auto& m = file.manifest();
        const uint32_t stop_layer = (end_layer > 0 && end_layer < m.num_layers) ? end_layer : m.num_layers;
        const uint32_t D = m.hidden_size;
        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t hv = m.linear_num_value_heads;
        const uint32_t q_dim = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim = m.num_key_value_heads * m.head_dim;
        const uint32_t inter = m.intermediate_size;
        const uint32_t mlp_blk = mlp_interleave_block_cpu();
        const bool has_lora = (slot_id < slot_lora.size() && slot_lora[slot_id].n_packs > 0);
        float* xr = slot_x_res[slot_id].data();

        for (uint32_t l = start_layer; l < stop_layer; ++l) {
            auto& lg = layers[l];
            rmsnorm_f32(xr, lg.in_norm_w, x_norm.data(), D, m.rms_norm_eps);

            if (!lg.is_full_attn) {
                if (lg.gdn.split_qkvz_ab) {
                    dispatch_gemv(pool, x_norm.data(), lg.gdn.w_qkvz, proj_buf.data(), false);
                    dispatch_gemv(pool, x_norm.data(), lg.gdn.w_ab,   ab_buf.data(),   false);
                    if (has_lora) {
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_QKV, x_norm.data(), proj_buf.data(), conv_dim, D, 0, 0);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_Z,   x_norm.data(), proj_buf.data(), val_dim,  D, conv_dim, 0);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_B,   x_norm.data(), ab_buf.data(),   hv,       D, 0, 0);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_A,   x_norm.data(), ab_buf.data(),   hv,       D, hv, 0);
                    }
                } else {
                    dispatch_gemv(pool, x_norm.data(), lg.gdn.w_qkvzba, proj_buf.data(), false);
                    if (has_lora) {
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_QKV, x_norm.data(), proj_buf.data(), conv_dim, D, 0, 0);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_Z,   x_norm.data(), proj_buf.data(), val_dim,  D, conv_dim, 0);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_B,   x_norm.data(), proj_buf.data(), hv,       D, conv_dim + val_dim, 0);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_A,   x_norm.data(), proj_buf.data(), hv,       D, conv_dim + val_dim + hv, 0);
                    }
                }
                run_gdn_core(lg.gdn, slot_id);
                dispatch_gemv(pool, gdn_out.data(), lg.gdn.w_out, xr, true);
                if (has_lora) {
                    apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_OUT_PROJ, gdn_out.data(), xr, D, lg.gdn.w_out.in_f, 0, 0);
                }
            } else {
                dispatch_gemv(pool, x_norm.data(), lg.attn.w_qkvg, proj_buf.data(), false);
                if (has_lora) {
                    apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_Q_PROJ, x_norm.data(), proj_buf.data(), q_proj_out, D, 0, 0);
                    apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_K_PROJ, x_norm.data(), proj_buf.data(), kv_dim,     D, q_proj_out, 0);
                    apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_V_PROJ, x_norm.data(), proj_buf.data(), kv_dim,     D, q_proj_out + kv_dim, 0);
                }
                run_qsa_core(lg.attn, slot_id);
                dispatch_gemv(pool, attn_out.data(), lg.attn.w_o, xr, true);
                if (has_lora) {
                    apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_O_PROJ, attn_out.data(), xr, D, lg.attn.w_o.in_f, 0, 0);
                }
            }

            rmsnorm_f32(xr, lg.post_norm_w, x_norm.data(), D, m.rms_norm_eps);
            dispatch_gemv(pool, x_norm.data(), lg.mlp.w_gate_up, proj_buf.data(), false);
            if (has_lora) {
                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::MLP_GATE, x_norm.data(), proj_buf.data(), inter, D, 0, mlp_blk);
                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::MLP_UP,   x_norm.data(), proj_buf.data(), inter, D, 0, mlp_blk);
            }
            run_mlp_act();
            dispatch_gemv(pool, mlp_act.data(), lg.mlp.w_down, xr, true);
            if (has_lora) {
                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::MLP_DOWN, mlp_act.data(), xr, D, lg.mlp.w_down.in_f, 0, 0);
            }
        }
        if (stop_layer == m.num_layers) {
            slot_cur_pos[slot_id] += 1;
        }
    }

    uint32_t argmax_logits(const float* lg_ptr) const noexcept {
        const uint32_t V = file.manifest().active_vocab_size;
        uint32_t best_idx = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < V; ++i) {
            if (lg_ptr[i] > best_val) {
                best_val = lg_ptr[i];
                best_idx = i;
            }
        }
        if (has_pruned_lm_head && file.has_vocab() && best_idx < file.vocab().act_to_orig.size()) {
            return file.vocab().act_to_orig[best_idx];
        }
        return best_idx;
    }

    uint32_t run_lm_head_and_argmax(uint32_t slot_id = 0) {
        const auto& m = file.manifest();
        rmsnorm_f32(slot_x_res[slot_id].data(), norm_w, x_norm.data(), m.hidden_size, m.rms_norm_eps);
        apply_slot_lora(slot_id, m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                        x_norm.data(), x_norm.data(), m.hidden_size, m.hidden_size, 0, 0);
        dispatch_gemv(pool, x_norm.data(), lm_head, logits.data(), false);
        return argmax_logits(logits.data());
    }

    // Forward multi-slot sobre B <= kCpuPrefillTile slots independientes (1 sola lectura de pesos por capa!)
    void run_all_layers_multislot(const uint32_t* slot_ids, uint32_t B) {
        const auto& m = file.manifest();
        const uint32_t D      = m.hidden_size;
        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t hv      = m.linear_num_value_heads;
        const uint32_t ab_dim  = 2 * hv;
        const uint32_t q_dim   = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim  = m.num_key_value_heads * m.head_dim;
        const uint32_t inter   = m.intermediate_size;
        const uint32_t mlp_blk = mlp_interleave_block_cpu();

        bool any_lora = false;
        for (uint32_t b = 0; b < B; ++b) {
            if (slot_ids[b] < slot_lora.size() && slot_lora[slot_ids[b]].n_packs > 0) {
                any_lora = true;
                break;
            }
        }

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            for (uint32_t b = 0; b < B; ++b) {
                rmsnorm_f32(x_res_b.data() + static_cast<size_t>(b) * D,
                            lg.in_norm_w,
                            x_norm_b.data() + static_cast<size_t>(b) * D,
                            D, m.rms_norm_eps);
            }

            if (!lg.is_full_attn) {
                uint32_t qkvz_out = 0;
                if (lg.gdn.split_qkvz_ab) {
                    qkvz_out = lg.gdn.w_qkvz.out_f;
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_qkvz, proj_buf_b.data(), B, false);
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_ab,   ab_buf_b.data(),   B, false);
                    if (any_lora) {
                        for (uint32_t b = 0; b < B; ++b) {
                            const float* xb = x_norm_b.data() + static_cast<size_t>(b) * D;
                            float* pb = proj_buf_b.data() + static_cast<size_t>(b) * qkvz_out;
                            float* ab = ab_buf_b.data() + static_cast<size_t>(b) * ab_dim;
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_QKV, xb, pb, conv_dim, D, 0, 0);
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_Z,   xb, pb, val_dim,  D, conv_dim, 0);
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_B,   xb, ab, hv,       D, 0, 0);
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_A,   xb, ab, hv,       D, hv, 0);
                        }
                    }
                } else {
                    qkvz_out = lg.gdn.w_qkvzba.out_f;
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_qkvzba, proj_buf_b.data(), B, false);
                    if (any_lora) {
                        for (uint32_t b = 0; b < B; ++b) {
                            const float* xb = x_norm_b.data() + static_cast<size_t>(b) * D;
                            float* pb = proj_buf_b.data() + static_cast<size_t>(b) * qkvz_out;
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_QKV, xb, pb, conv_dim, D, 0, 0);
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_Z,   xb, pb, val_dim,  D, conv_dim, 0);
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_B,   xb, pb, hv,       D, conv_dim + val_dim, 0);
                            apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_IN_A,   xb, pb, hv,       D, conv_dim + val_dim + hv, 0);
                        }
                    }
                }
                run_gdn_core_multislot(lg.gdn, proj_buf_b.data(), qkvz_out, ab_buf_b.data(), ab_dim, gdn_out_b.data(), slot_ids, B);
                dispatch_gemm_batch(pool, gdn_out_b.data(), x_pack_b.data(), lg.gdn.w_out, x_res_b.data(), B, true);
                if (any_lora) {
                    for (uint32_t b = 0; b < B; ++b) {
                        apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::GDN_OUT_PROJ,
                                        gdn_out_b.data() + static_cast<size_t>(b) * lg.gdn.w_out.in_f,
                                        x_res_b.data() + static_cast<size_t>(b) * D,
                                        D, lg.gdn.w_out.in_f, 0, 0);
                    }
                }
            } else {
                const uint32_t qkvg_out = lg.attn.w_qkvg.out_f;
                dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.attn.w_qkvg, proj_buf_b.data(), B, false);
                if (any_lora) {
                    for (uint32_t b = 0; b < B; ++b) {
                        const float* xb = x_norm_b.data() + static_cast<size_t>(b) * D;
                        float* pb = proj_buf_b.data() + static_cast<size_t>(b) * qkvg_out;
                        apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::ATTN_Q_PROJ, xb, pb, q_proj_out, D, 0, 0);
                        apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::ATTN_K_PROJ, xb, pb, kv_dim,     D, q_proj_out, 0);
                        apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::ATTN_V_PROJ, xb, pb, kv_dim,     D, q_proj_out + kv_dim, 0);
                    }
                }
                run_qsa_core_multislot(lg.attn, proj_buf_b.data(), qkvg_out, attn_out_b.data(), slot_ids, B);
                dispatch_gemm_batch(pool, attn_out_b.data(), x_pack_b.data(), lg.attn.w_o, x_res_b.data(), B, true);
                if (any_lora) {
                    for (uint32_t b = 0; b < B; ++b) {
                        apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::ATTN_O_PROJ,
                                        attn_out_b.data() + static_cast<size_t>(b) * lg.attn.w_o.in_f,
                                        x_res_b.data() + static_cast<size_t>(b) * D,
                                        D, lg.attn.w_o.in_f, 0, 0);
                    }
                }
            }

            for (uint32_t b = 0; b < B; ++b) {
                rmsnorm_f32(x_res_b.data() + static_cast<size_t>(b) * D,
                            lg.post_norm_w,
                            x_norm_b.data() + static_cast<size_t>(b) * D,
                            D, m.rms_norm_eps);
            }
            dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.mlp.w_gate_up, proj_buf_b.data(), B, false);
            if (any_lora) {
                for (uint32_t b = 0; b < B; ++b) {
                    const float* xb = x_norm_b.data() + static_cast<size_t>(b) * D;
                    float* pb = proj_buf_b.data() + static_cast<size_t>(b) * (2 * inter);
                    apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::MLP_GATE, xb, pb, inter, D, 0, mlp_blk);
                    apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::MLP_UP,   xb, pb, inter, D, 0, mlp_blk);
                }
            }
            run_mlp_act_batch(proj_buf_b.data(), mlp_act_b.data(), B);
            dispatch_gemm_batch(pool, mlp_act_b.data(), x_pack_b.data(), lg.mlp.w_down, x_res_b.data(), B, true);
            if (any_lora) {
                for (uint32_t b = 0; b < B; ++b) {
                    apply_slot_lora(slot_ids[b], l, codi::tp::LoraTargetId::MLP_DOWN,
                                    mlp_act_b.data() + static_cast<size_t>(b) * lg.mlp.w_down.in_f,
                                    x_res_b.data() + static_cast<size_t>(b) * D,
                                    D, lg.mlp.w_down.in_f, 0, 0);
                }
            }
        }

        for (uint32_t b = 0; b < B; ++b) {
            slot_cur_pos[slot_ids[b]] += 1;
        }
    }

    // Prefill batcheado en tiles de M <= kCpuPrefillTile (32) sobre slot_id
    bool prefill_slot(uint32_t slot_id, const uint32_t* ids, size_t n) {
        if (hibernated || slot_id >= max_slots) return false;
        if (n == 0) return true;
        if (static_cast<uint32_t>(slot_cur_pos[slot_id]) + n > static_cast<uint32_t>(slot_prefix_len[slot_id]) + slot_kv_cap) return false;
        const auto& m = file.manifest();
        const uint32_t D        = m.hidden_size;
        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim  = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t hv       = m.linear_num_value_heads;
        const uint32_t ab_dim   = 2 * hv;
        const uint32_t q_dim    = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim   = m.num_key_value_heads * m.head_dim;
        const uint32_t inter    = m.intermediate_size;
        const uint32_t mlp_blk  = mlp_interleave_block_cpu();
        const bool has_lora = (slot_id < slot_lora.size() && slot_lora[slot_id].n_packs > 0);

        size_t offset = 0;
        while (offset < n) {
            const uint32_t M = static_cast<uint32_t>(std::min<size_t>(kCpuPrefillTile, n - offset));
            if (M == 1) {
                embed_lookup(ids[offset], slot_id);
                run_all_layers(slot_id);
                offset += 1;
                continue;
            }

            for (uint32_t t = 0; t < M; ++t) {
                embed_lookup_to(ids[offset + t], x_res_b.data() + static_cast<size_t>(t) * D);
            }

            for (uint32_t l = 0; l < m.num_layers; ++l) {
                auto& lg = layers[l];
                for (uint32_t t = 0; t < M; ++t) {
                    rmsnorm_f32(x_res_b.data() + static_cast<size_t>(t) * D,
                                lg.in_norm_w,
                                x_norm_b.data() + static_cast<size_t>(t) * D,
                                D, m.rms_norm_eps);
                }

                if (!lg.is_full_attn) {
                    uint32_t qkvz_out = 0;
                    if (lg.gdn.split_qkvz_ab) {
                        qkvz_out = lg.gdn.w_qkvz.out_f;
                        dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_qkvz, proj_buf_b.data(), M, false);
                        dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_ab,   ab_buf_b.data(),   M, false);
                        if (has_lora) {
                            for (uint32_t t = 0; t < M; ++t) {
                                const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                                float* pt = proj_buf_b.data() + static_cast<size_t>(t) * qkvz_out;
                                float* at = ab_buf_b.data() + static_cast<size_t>(t) * ab_dim;
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_QKV, xt, pt, conv_dim, D, 0, 0);
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_Z,   xt, pt, val_dim,  D, conv_dim, 0);
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_B,   xt, at, hv,       D, 0, 0);
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_A,   xt, at, hv,       D, hv, 0);
                            }
                        }
                    } else {
                        qkvz_out = lg.gdn.w_qkvzba.out_f;
                        dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_qkvzba, proj_buf_b.data(), M, false);
                        if (has_lora) {
                            for (uint32_t t = 0; t < M; ++t) {
                                const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                                float* pt = proj_buf_b.data() + static_cast<size_t>(t) * qkvz_out;
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_QKV, xt, pt, conv_dim, D, 0, 0);
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_Z,   xt, pt, val_dim,  D, conv_dim, 0);
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_B,   xt, pt, hv,       D, conv_dim + val_dim, 0);
                                apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_IN_A,   xt, pt, hv,       D, conv_dim + val_dim + hv, 0);
                            }
                        }
                    }
                    run_gdn_core_batch(lg.gdn, proj_buf_b.data(), qkvz_out, ab_buf_b.data(), ab_dim, gdn_out_b.data(), M, slot_id);
                    dispatch_gemm_batch(pool, gdn_out_b.data(), x_pack_b.data(), lg.gdn.w_out, x_res_b.data(), M, true);
                    if (has_lora) {
                        for (uint32_t t = 0; t < M; ++t) {
                            apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::GDN_OUT_PROJ,
                                            gdn_out_b.data() + static_cast<size_t>(t) * lg.gdn.w_out.in_f,
                                            x_res_b.data() + static_cast<size_t>(t) * D,
                                            D, lg.gdn.w_out.in_f, 0, 0);
                        }
                    }
                } else {
                    const uint32_t qkvg_out = lg.attn.w_qkvg.out_f;
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.attn.w_qkvg, proj_buf_b.data(), M, false);
                    if (has_lora) {
                        for (uint32_t t = 0; t < M; ++t) {
                            const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                            float* pt = proj_buf_b.data() + static_cast<size_t>(t) * qkvg_out;
                            apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_Q_PROJ, xt, pt, q_proj_out, D, 0, 0);
                            apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_K_PROJ, xt, pt, kv_dim,     D, q_proj_out, 0);
                            apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_V_PROJ, xt, pt, kv_dim,     D, q_proj_out + kv_dim, 0);
                        }
                    }
                    run_qsa_core_batch(lg.attn, proj_buf_b.data(), qkvg_out, attn_out_b.data(), M, slot_cur_pos[slot_id], slot_id);
                    dispatch_gemm_batch(pool, attn_out_b.data(), x_pack_b.data(), lg.attn.w_o, x_res_b.data(), M, true);
                    if (has_lora) {
                        for (uint32_t t = 0; t < M; ++t) {
                            apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::ATTN_O_PROJ,
                                            attn_out_b.data() + static_cast<size_t>(t) * lg.attn.w_o.in_f,
                                            x_res_b.data() + static_cast<size_t>(t) * D,
                                            D, lg.attn.w_o.in_f, 0, 0);
                        }
                    }
                }

                for (uint32_t t = 0; t < M; ++t) {
                    rmsnorm_f32(x_res_b.data() + static_cast<size_t>(t) * D,
                                lg.post_norm_w,
                                x_norm_b.data() + static_cast<size_t>(t) * D,
                                D, m.rms_norm_eps);
                }
                dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.mlp.w_gate_up, proj_buf_b.data(), M, false);
                if (has_lora) {
                    for (uint32_t t = 0; t < M; ++t) {
                        const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                        float* pt = proj_buf_b.data() + static_cast<size_t>(t) * (2 * inter);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::MLP_GATE, xt, pt, inter, D, 0, mlp_blk);
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::MLP_UP,   xt, pt, inter, D, 0, mlp_blk);
                    }
                }
                run_mlp_act_batch(proj_buf_b.data(), mlp_act_b.data(), M);
                dispatch_gemm_batch(pool, mlp_act_b.data(), x_pack_b.data(), lg.mlp.w_down, x_res_b.data(), M, true);
                if (has_lora) {
                    for (uint32_t t = 0; t < M; ++t) {
                        apply_slot_lora(slot_id, l, codi::tp::LoraTargetId::MLP_DOWN,
                                        mlp_act_b.data() + static_cast<size_t>(t) * lg.mlp.w_down.in_f,
                                        x_res_b.data() + static_cast<size_t>(t) * D,
                                        D, lg.mlp.w_down.in_f, 0, 0);
                    }
                }
            }

            std::memcpy(slot_x_res[slot_id].data(),
                        x_res_b.data() + static_cast<size_t>(M - 1) * D,
                        static_cast<size_t>(D) * sizeof(float));
            slot_cur_pos[slot_id] += static_cast<int32_t>(M);
            offset += M;
        }
        return true;
    }

    bool prefill(const uint32_t* ids, size_t n) {
        return prefill_slot(0, ids, n);
    }

    bool step_codi_batch(const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps) {
        if (hibernated || !slot_ids || batch_size == 0) return false;
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
            if (static_cast<uint32_t>(slot_cur_pos[slot_ids[i]]) + num_steps > static_cast<uint32_t>(slot_prefix_len[slot_ids[i]]) + slot_kv_cap) return false;
        }
        if (num_steps == 0) return true;
        const auto& m = file.manifest();
        const uint32_t D = m.hidden_size;

        size_t off = 0;
        while (off < batch_size) {
            const uint32_t B = static_cast<uint32_t>(std::min<size_t>(kCpuPrefillTile, batch_size - off));
            const uint32_t* sids = slot_ids + off;
            if (B == 1) {
                uint32_t sid = sids[0];
                for (uint32_t s = 0; s < num_steps; ++s) {
                    run_codi_bridge(sid);
                    if (s + 1 == num_steps && slot_x_mid_layer > 0 && slot_x_mid_layer + 1 < m.num_layers && sid < slot_x_mid.size()) {
                        run_all_layers(sid, 0, slot_x_mid_layer + 1);
                        std::memcpy(slot_x_mid[sid].data(), slot_x_res[sid].data(), D * sizeof(float));
                        run_all_layers(sid, slot_x_mid_layer + 1, m.num_layers);
                    } else {
                        run_all_layers(sid);
                    }
                }
                off += 1;
                continue;
            }
            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(x_res_b.data() + static_cast<size_t>(b) * D, slot_x_res[sids[b]].data(), D * sizeof(float));
            }
            for (uint32_t step = 0; step < num_steps; ++step) {
                for (uint32_t b = 0; b < B; ++b) {
                    run_codi_bridge_vec(x_res_b.data() + static_cast<size_t>(b) * D, codi_a.data(), codi_b.data());
                }
                run_all_layers_multislot(sids, B);
            }
            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(slot_x_res[sids[b]].data(), x_res_b.data() + static_cast<size_t>(b) * D, D * sizeof(float));
            }
            off += B;
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // Tool Tree Jerárquico — Hot-Plug .toolpack (CODITP01, zero-copy mmap)
    // -------------------------------------------------------------------------
    bool load_toolpack(const char* path, uint32_t* out_pack_id, std::string* err_out) {
        if (hibernated || !path) {
            if (err_out) *err_out = "Engine hibernated or null toolpack path";
            return false;
        }
        codi::tp::ToolpackFile tf;
        if (!tf.open(path, true, err_out)) return false;

        const auto& m = file.manifest();
        const uint32_t sign_seed = file.has_hadamard() ? file.hadamard().meta.sign_seed : 0u;
        if (!tf.validate_against_model(m.hidden_size, m.intermediate_size, m.num_layers,
                                       is_rotated, sign_seed, had_down_block, had_o_block, had_out_block,
                                       nullptr, err_out)) {
            return false;
        }

        int free_slot = -1;
        for (uint32_t i = 0; i < codi::tp::MAX_LOADED_TOOLPACKS; ++i) {
            if (toolpacks[i].active) {
                if (toolpacks[i].file.branch_name() == tf.branch_name()) {
                    if (err_out) *err_out = "Toolpack branch already loaded: " + tf.branch_name();
                    return false;
                }
            } else if (free_slot < 0) {
                free_slot = static_cast<int>(i);
            }
        }
        if (free_slot < 0) {
            if (err_out) *err_out = "Maximum number of loaded toolpacks (64) reached";
            return false;
        }

        const uint32_t pslot = static_cast<uint32_t>(free_slot);
        const size_t n_sites = static_cast<size_t>(m.num_layers) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT);

        auto& tp = toolpacks[pslot];
        tp.active = true;
        tp.pack_id = next_pack_id++;
        tp.file = std::move(tf);
        tp.sites.assign(n_sites, LoraSiteCpu{});
        for (const auto& e : tp.file.entries()) {
            const size_t site = static_cast<size_t>(e.layer_idx) * static_cast<size_t>(codi::tp::LoraTargetId::COUNT) +
                                static_cast<size_t>(e.target_id);
            tp.sites[site].A = tp.file.a_ptr(e);
            tp.sites[site].B = tp.file.b_ptr(e);
            tp.sites[site].rank = e.rank;
            tp.sites[site].in_f = e.in_features;
            tp.sites[site].out_f = e.out_features;
        }

        if (out_pack_id) *out_pack_id = tp.pack_id;
        return true;
    }

    bool unload_toolpack(uint32_t pack_id) {
        if (hibernated || pack_id == 0) return false;
        int found = -1;
        for (uint32_t i = 0; i < codi::tp::MAX_LOADED_TOOLPACKS; ++i) {
            if (toolpacks[i].active && toolpacks[i].pack_id == pack_id) {
                found = static_cast<int>(i);
                break;
            }
        }
        if (found < 0) return false;
        const uint32_t pslot = static_cast<uint32_t>(found);

        for (uint32_t s = 0; s < slot_lora.size(); ++s) {
            auto& desc = slot_lora[s];
            uint32_t dst = 0;
            for (uint32_t p = 0; p < desc.n_packs; ++p) {
                if (desc.pack_slot[p] != pslot) {
                    desc.pack_slot[dst] = desc.pack_slot[p];
                    desc.weight[dst] = desc.weight[p];
                    ++dst;
                }
            }
            desc.n_packs = dst;
            for (uint32_t p = dst; p < codi::tp::MAX_ACTIVE_PACKS_PER_SLOT; ++p) {
                desc.pack_slot[p] = 0;
                desc.weight[p] = 0.0f;
            }
        }

        auto& tp = toolpacks[pslot];
        tp.sites.clear();
        tp.file.close();
        tp.active = false;
        tp.pack_id = 0;
        return true;
    }

    bool list_toolpacks(codi_toolpack_info_t* out_infos, size_t max_infos, size_t* out_count) const {
        if (!out_count) return false;
        size_t count = 0;
        for (const auto& tp : toolpacks) {
            if (!tp.active) continue;
            if (out_infos && count < max_infos) {
                codi_toolpack_info_t info{};
                const auto& h = tp.file.header();
                const auto& rm = tp.file.router_meta();
                info.pack_id = tp.pack_id;
                info.flags = h.flags;
                info.lora_rank_max = h.lora_rank_max;
                info.num_lora_entries = h.num_lora_entries;
                info.router_mode = rm.router_mode;
                info.tree_depth = rm.tree_depth;
                info.threshold_tau = rm.threshold_tau;
                info.file_bytes = tp.file.file_size();
                info.vram_bytes = tp.file.file_size();
                std::strncpy(info.branch_name, tp.file.branch_name().c_str(), sizeof(info.branch_name) - 1);
                std::strncpy(info.parent_branch, tp.file.parent_branch().c_str(), sizeof(info.parent_branch) - 1);
                std::strncpy(info.path, tp.file.path().c_str(), sizeof(info.path) - 1);
                out_infos[count] = info;
            }
            ++count;
        }
        *out_count = count;
        return true;
    }

    bool route_slot(uint32_t slot_id, uint32_t* out_pack_ids, float* out_weights,
                    size_t max_k, size_t* out_n_selected) {
        if (hibernated || slot_id >= max_slots || !out_n_selected) return false;
        const uint32_t D = file.manifest().hidden_size;

        std::vector<codi::tp::RouterCandidate> cands;
        for (const auto& tp : toolpacks) {
            if (!tp.active) continue;
            codi::tp::RouterCandidate c{};
            const auto& h = tp.file.header();
            const auto& rm = tp.file.router_meta();
            c.pack_id = tp.pack_id;
            c.flags = h.flags;
            c.router_mode = rm.router_mode;
            c.priority = rm.priority;
            c.num_lora_entries = h.num_lora_entries;
            c.threshold_tau = rm.threshold_tau;
            c.router_bias = rm.router_bias;
            c.router_temperature = rm.router_temperature;
            c.neg_weight = rm.neg_weight;
            c.branch_name = tp.file.branch_name();
            c.parent_branch = tp.file.parent_branch();
            c.prototype = tp.file.prototype().empty() ? nullptr : tp.file.prototype().data();
            c.router_w = tp.file.router_w().empty() ? nullptr : tp.file.router_w().data();
            c.neg_prototype = tp.file.neg_prototype().empty() ? nullptr : tp.file.neg_prototype().data();
            cands.push_back(std::move(c));
        }

        const uint32_t rl = mlp_router.route_layer();
        const float* x_for_route = (rl > 0 && rl < file.manifest().num_layers - 1 && slot_id < slot_x_mid.size())
            ? slot_x_mid[slot_id].data()
            : slot_x_res[slot_id].data();
        auto res = mlp_router.has_root()
            ? mlp_router.evaluate(x_for_route, D, cands, router_cfg, max_k)
            : codi::tp::evaluate_tool_tree_router(x_for_route, D, cands, router_cfg, max_k);
        slot_last_top_conf[slot_id] = res.top_confidence;
        slot_last_prose_score[slot_id] = res.prose_score;
        *out_n_selected = res.n_selected;
        for (uint32_t i = 0; i < res.n_selected && i < max_k; ++i) {
            out_pack_ids[i] = res.pack_ids[i];
            out_weights[i] = res.weights[i];
        }
        return true;
    }

    bool get_slot_route_confidence(uint32_t slot_id, float* out_top_conf, float* out_prose_score) const {
        if (slot_id >= max_slots || slot_id >= slot_last_top_conf.size()) return false;
        if (out_top_conf) *out_top_conf = slot_last_top_conf[slot_id];
        if (out_prose_score) *out_prose_score = slot_last_prose_score[slot_id];
        return true;
    }

    bool set_slot_toolpacks(uint32_t slot_id, const uint32_t* pack_ids, const float* weights, size_t n_packs) {
        if (hibernated || slot_id >= max_slots || n_packs > codi::tp::MAX_ACTIVE_PACKS_PER_SLOT) return false;
        SlotLoraDescCpu desc{};
        desc.n_packs = static_cast<uint32_t>(n_packs);
        for (size_t i = 0; i < n_packs; ++i) {
            int found = -1;
            for (uint32_t s = 0; s < codi::tp::MAX_LOADED_TOOLPACKS; ++s) {
                if (toolpacks[s].active && toolpacks[s].pack_id == pack_ids[i]) {
                    found = static_cast<int>(s);
                    break;
                }
            }
            if (found < 0) return false;
            desc.pack_slot[i] = static_cast<uint32_t>(found);
            desc.weight[i] = weights[i];
        }
        slot_lora[slot_id] = desc;
        return true;
    }

    bool set_router_config(const codi_router_config_t* cfg_in) {
        if (!cfg_in) return false;
        router_cfg.prose_threshold = cfg_in->prose_threshold;
        router_cfg.multi_branch_tau = cfg_in->multi_branch_tau;
        router_cfg.multi_branch_ratio = cfg_in->multi_branch_ratio;
        router_cfg.merge_gain = cfg_in->merge_gain;
        router_cfg.max_active_packs = std::min<uint32_t>(cfg_in->max_active_packs, codi::tp::MAX_ACTIVE_PACKS_PER_SLOT);
        router_cfg.commit_steps = cfg_in->commit_steps;
        router_cfg.disable_prose = (cfg_in->disable_prose != 0);
        return true;
    }

    bool get_router_config(codi_router_config_t* out_cfg) const {
        if (!out_cfg) return false;
        std::memset(out_cfg, 0, sizeof(*out_cfg));
        out_cfg->prose_threshold = router_cfg.prose_threshold;
        out_cfg->multi_branch_tau = router_cfg.multi_branch_tau;
        out_cfg->multi_branch_ratio = router_cfg.multi_branch_ratio;
        out_cfg->merge_gain = router_cfg.merge_gain;
        out_cfg->max_active_packs = router_cfg.max_active_packs;
        out_cfg->commit_steps = router_cfg.commit_steps;
        out_cfg->disable_prose = router_cfg.disable_prose ? 1u : 0u;
        return true;
    }

    size_t copy_slot_x_res(uint32_t slot_id, float* out_buf, size_t max_n) const {
        if (slot_id >= max_slots || slot_id >= slot_x_res.size() || !out_buf || max_n == 0) return 0;
        const size_t n = std::min<size_t>(max_n, slot_x_res[slot_id].size());
        std::memcpy(out_buf, slot_x_res[slot_id].data(), n * sizeof(float));
        return n;
    }

    size_t copy_slot_x_res_layer(uint32_t slot_id, uint32_t layer_idx, float* out_buf, size_t max_n) const {
        if (slot_id >= max_slots || !out_buf || max_n == 0) return 0;
        if (layer_idx + 1 >= file.manifest().num_layers) return copy_slot_x_res(slot_id, out_buf, max_n);
        if (slot_id >= slot_x_mid.size()) return 0;
        const size_t n = std::min<size_t>(max_n, slot_x_mid[slot_id].size());
        std::memcpy(out_buf, slot_x_mid[slot_id].data(), n * sizeof(float));
        return n;
    }

    bool step_codi_mid_route(uint32_t slot_id, uint32_t num_steps,
                             uint32_t* out_pack_ids, float* out_weights,
                             size_t max_k, size_t* out_n_selected) {
        if (hibernated || slot_id >= max_slots || !out_n_selected) return false;
        const auto& m = file.manifest();
        const uint32_t rl = mlp_router.route_layer();
        if (rl == 0 || rl + 1 >= m.num_layers || num_steps == 0) {
            if (num_steps > 0 && !step_codi_batch(&slot_id, 1, num_steps)) return false;
            if (!route_slot(slot_id, out_pack_ids, out_weights, max_k, out_n_selected)) return false;
            if (*out_n_selected > 0) {
                if (!set_slot_toolpacks(slot_id, out_pack_ids, out_weights, *out_n_selected)) return false;
                if (!step_codi_batch(&slot_id, 1, 1)) return false;
            }
            return true;
        }
        if (num_steps > 1 && !step_codi_batch(&slot_id, 1, num_steps - 1)) return false;
        run_codi_bridge(slot_id);
        run_all_layers(slot_id, 0, rl + 1);
        std::memcpy(slot_x_mid[slot_id].data(), slot_x_res[slot_id].data(), m.hidden_size * sizeof(float));
        if (!route_slot(slot_id, out_pack_ids, out_weights, max_k, out_n_selected)) return false;
        if (*out_n_selected > 0) {
            if (!set_slot_toolpacks(slot_id, out_pack_ids, out_weights, *out_n_selected)) return false;
        }
        run_all_layers(slot_id, rl + 1, m.num_layers);
        return true;
    }

    bool load_router(const char* path, std::string* err_out = nullptr) {
        if (!path || path[0] == '\0') {
            mlp_router.clear();
            return true;
        }
        const uint32_t sign_seed = file.has_hadamard() ? file.hadamard().meta.sign_seed : 0u;
        return mlp_router.load_node(path, file.manifest().hidden_size, is_rotated, sign_seed, err_out);
    }

    size_t get_toolpack_trie_json(uint32_t pack_id, char* out_buf, size_t buf_cap) const {
        for (const auto& tp : toolpacks) {
            if (tp.active && tp.pack_id == pack_id) {
                const auto& j = tp.file.trie_json();
                if (!out_buf || buf_cap == 0) return j.size();
                size_t n = std::min(j.size(), buf_cap - 1);
                if (n > 0) std::memcpy(out_buf, j.data(), n);
                out_buf[n] = '\0';
                return j.size();
            }
        }
        return 0;
    }

    bool run_codi_batch(const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps, uint32_t* out_first_tokens) {
        if (hibernated || !slot_ids || !out_first_tokens || batch_size == 0) return false;
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
            if (static_cast<uint32_t>(slot_cur_pos[slot_ids[i]]) + num_steps > static_cast<uint32_t>(slot_prefix_len[slot_ids[i]]) + slot_kv_cap) return false;
        }
        const auto& m = file.manifest();
        const uint32_t D = m.hidden_size;
        const uint32_t V = m.active_vocab_size;

        size_t off = 0;
        while (off < batch_size) {
            const uint32_t B = static_cast<uint32_t>(std::min<size_t>(kCpuPrefillTile, batch_size - off));
            const uint32_t* sids = slot_ids + off;
            if (B == 1) {
                uint32_t sid = sids[0];
                for (uint32_t s = 0; s < num_steps; ++s) {
                    run_codi_bridge(sid);
                    run_all_layers(sid);
                }
                out_first_tokens[off] = run_lm_head_and_argmax(sid);
                off += 1;
                continue;
            }

            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(x_res_b.data() + static_cast<size_t>(b) * D, slot_x_res[sids[b]].data(), D * sizeof(float));
            }
            for (uint32_t step = 0; step < num_steps; ++step) {
                for (uint32_t b = 0; b < B; ++b) {
                    run_codi_bridge_vec(x_res_b.data() + static_cast<size_t>(b) * D, codi_a.data(), codi_b.data());
                }
                run_all_layers_multislot(sids, B);
            }
            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(slot_x_res[sids[b]].data(), x_res_b.data() + static_cast<size_t>(b) * D, D * sizeof(float));
                float* xn = x_norm_b.data() + static_cast<size_t>(b) * D;
                rmsnorm_f32(x_res_b.data() + static_cast<size_t>(b) * D, norm_w, xn, D, m.rms_norm_eps);
                apply_slot_lora(sids[b], m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                                xn, xn, D, D, 0, 0);
            }
            dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lm_head, logits_b.data(), B, false);
            for (uint32_t b = 0; b < B; ++b) {
                out_first_tokens[off + b] = argmax_logits(logits_b.data() + static_cast<size_t>(b) * V);
            }
            off += B;
        }
        return true;
    }

    bool load_mtp(const char* path, std::string* err_out) {
        if (hibernated || !path) {
            if (err_out) *err_out = "Engine hibernated or null mtp_path";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err_out) *err_out = std::string("Cannot open MTP file: ") + path;
            return false;
        }
        const size_t file_sz = static_cast<size_t>(ifs.tellg());
        if (file_sz < sizeof(CodiMtpHeader)) {
            if (err_out) *err_out = "MTP file too small";
            return false;
        }
        std::vector<uint8_t> buf(file_sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_sz))) {
            if (err_out) *err_out = "Failed to read MTP file";
            return false;
        }

        CodiMtpHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        const auto& m = file.manifest();
        if (std::memcmp(hdr.magic, "CODIMTP1", 8) != 0 || hdr.version != 1 ||
            hdr.hidden_size != m.hidden_size || hdr.inter_size == 0 || hdr.flags != 0) {
            if (err_out) *err_out = "Invalid CODIMTP1 header or hidden_size mismatch";
            return false;
        }

        auto align64 = [](size_t off) -> size_t { return (off + 63u) & ~size_t(63u); };
        const size_t D = hdr.hidden_size;
        const size_t I = hdr.inter_size;
        const size_t V = m.active_vocab_size;

        size_t off = align64(sizeof(CodiMtpHeader));
        const size_t sz_norm = D * sizeof(float);
        const size_t sz_fuse = D * (2 * D) * sizeof(uint16_t);
        const size_t sz_gu   = I * D * sizeof(uint16_t);
        const size_t sz_dn   = D * I * sizeof(uint16_t);

        size_t off_norm_h   = off; off = align64(off + sz_norm);
        size_t off_norm_e   = off; off = align64(off + sz_norm);
        size_t off_fc_fuse  = off; off = align64(off + sz_fuse);
        size_t off_norm_ffn = off; off = align64(off + sz_norm);
        size_t off_w_gate   = off; off = align64(off + sz_gu);
        size_t off_w_up     = off; off = align64(off + sz_gu);
        size_t off_w_down   = off; off = align64(off + sz_dn);
        size_t off_norm_out = off; size_t end_off = off + sz_norm;
        if (end_off > file_sz) {
            if (err_out) *err_out = "Truncated CODIMTP1 file";
            return false;
        }

        mtp = MtpCpu{};
        mtp.raw_buf = std::move(buf);
        const uint8_t* base = mtp.raw_buf.data();

        auto bind_fp16 = [&](size_t offset, uint32_t out_f, uint32_t in_f, size_t bytes) -> CpuTensor {
            CpuTensor t{};
            t.data  = base + offset;
            t.dtype = fmt::Dtype::W16_FP16;
            t.out_f = out_f;
            t.in_f  = in_f;
            t.bytes = bytes;
            return t;
        };

        mtp.norm_h   = reinterpret_cast<const float*>(base + off_norm_h);
        mtp.norm_e   = reinterpret_cast<const float*>(base + off_norm_e);
        mtp.fc_fuse  = bind_fp16(off_fc_fuse, static_cast<uint32_t>(D), static_cast<uint32_t>(2 * D), sz_fuse);
        mtp.norm_ffn = reinterpret_cast<const float*>(base + off_norm_ffn);
        mtp.w_gate   = bind_fp16(off_w_gate,  static_cast<uint32_t>(I), static_cast<uint32_t>(D), sz_gu);
        mtp.w_up     = bind_fp16(off_w_up,    static_cast<uint32_t>(I), static_cast<uint32_t>(D), sz_gu);
        mtp.w_down   = bind_fp16(off_w_down,  static_cast<uint32_t>(D), static_cast<uint32_t>(I), sz_dn);
        mtp.norm_out = reinterpret_cast<const float*>(base + off_norm_out);

        mtp.hidden_size = hdr.hidden_size;
        mtp.inter_size  = hdr.inter_size;
        mtp.rms_eps     = (hdr.rms_eps > 0.0f) ? hdr.rms_eps : 1e-6f;
        mtp.h_cur.resize(D);
        mtp.e.resize(D);
        mtp.cat.resize(2 * D);
        mtp.u.resize(D);
        mtp.gate.resize(I);
        mtp.up.resize(I);
        mtp.act.resize(I);
        mtp.logits.resize(V);
        mtp.loaded = true;
        return true;
    }

    bool mtp_draft(uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens) {
        if (hibernated || !mtp.loaded || !out_draft_tokens || n_draft == 0 || n_draft > 8) return false;
        const uint32_t D = mtp.hidden_size;
        const uint32_t I = mtp.inter_size;

        std::memcpy(mtp.h_cur.data(), slot_x_res[0].data(), static_cast<size_t>(D) * sizeof(float));
        uint32_t tok = cur_token_id;

        for (uint32_t d = 0; d < n_draft; ++d) {
            embed_lookup_to(tok, mtp.e.data());
            rmsnorm_f32(mtp.h_cur.data(), mtp.norm_h, mtp.cat.data(),     D, mtp.rms_eps);
            rmsnorm_f32(mtp.e.data(),     mtp.norm_e, mtp.cat.data() + D, D, mtp.rms_eps);
            dispatch_gemv(pool, mtp.cat.data(), mtp.fc_fuse, mtp.h_cur.data(), false);
            rmsnorm_f32(mtp.h_cur.data(), mtp.norm_ffn, mtp.u.data(), D, mtp.rms_eps);
            dispatch_gemv(pool, mtp.u.data(), mtp.w_gate, mtp.gate.data(), false);
            dispatch_gemv(pool, mtp.u.data(), mtp.w_up,   mtp.up.data(),   false);
            for (uint32_t i = 0; i < I; ++i) {
                mtp.act[i] = silu_f32(mtp.gate[i]) * mtp.up[i];
            }
            dispatch_gemv(pool, mtp.act.data(), mtp.w_down, mtp.h_cur.data(), true);
            rmsnorm_f32(mtp.h_cur.data(), mtp.norm_out, mtp.u.data(), D, mtp.rms_eps);
            dispatch_gemv(pool, mtp.u.data(), lm_head, mtp.logits.data(), false);
            tok = argmax_logits(mtp.logits.data());
            out_draft_tokens[d] = tok;
        }
        return true;
    }

    bool decode_batch(const uint32_t* slot_ids, const uint32_t* in_tokens, size_t batch_size, uint32_t* out_next_tokens) {
        if (hibernated || !slot_ids || !in_tokens || !out_next_tokens || batch_size == 0) return false;
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
            if (static_cast<uint32_t>(slot_cur_pos[slot_ids[i]]) + 1 > static_cast<uint32_t>(slot_prefix_len[slot_ids[i]]) + slot_kv_cap) return false;
        }
        const auto& m = file.manifest();
        const uint32_t D = m.hidden_size;
        const uint32_t V = m.active_vocab_size;

        size_t off = 0;
        while (off < batch_size) {
            const uint32_t B = static_cast<uint32_t>(std::min<size_t>(kCpuPrefillTile, batch_size - off));
            const uint32_t* sids = slot_ids + off;
            if (B == 1) {
                uint32_t sid = sids[0];
                embed_lookup(in_tokens[off], sid);
                run_all_layers(sid);
                out_next_tokens[off] = run_lm_head_and_argmax(sid);
                off += 1;
                continue;
            }

            for (uint32_t b = 0; b < B; ++b) {
                embed_lookup_to(in_tokens[off + b], x_res_b.data() + static_cast<size_t>(b) * D);
            }
            run_all_layers_multislot(sids, B);
            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(slot_x_res[sids[b]].data(), x_res_b.data() + static_cast<size_t>(b) * D, D * sizeof(float));
                float* xn = x_norm_b.data() + static_cast<size_t>(b) * D;
                rmsnorm_f32(x_res_b.data() + static_cast<size_t>(b) * D, norm_w, xn, D, m.rms_norm_eps);
                apply_slot_lora(sids[b], m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                                xn, xn, D, D, 0, 0);
            }
            dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lm_head, logits_b.data(), B, false);
            for (uint32_t b = 0; b < B; ++b) {
                out_next_tokens[off + b] = argmax_logits(logits_b.data() + static_cast<size_t>(b) * V);
            }
            off += B;
        }
        return true;
    }

    // Rollback exacto de estado GDN para 1 capa (restaura backup y re-aplica n_acc pasos sobre verify_qkvz_b/verify_ab_b)
    void rollback_gdn_layer_state(GdnLayerCpu& gdn, uint32_t n_acc) const noexcept {
        auto& gdn_st = gdn.slots[0];
        std::memcpy(gdn_st.conv_state.data(), gdn.conv_state_bak.data(), gdn_st.conv_state.size() * sizeof(float));
        std::memcpy(gdn_st.recurrent_state.data(), gdn.recurrent_state_bak.data(), gdn_st.recurrent_state.size() * sizeof(float));
        if (n_acc == 0) return;

        const auto& m = file.manifest();
        const uint32_t Hk = m.linear_num_key_heads;
        const uint32_t Hv = m.linear_num_value_heads;
        const uint32_t Dk = m.linear_key_head_dim;
        const uint32_t Dv = m.linear_value_head_dim;
        const uint32_t K  = m.linear_conv_kernel_dim;
        const uint32_t key_dim    = Hk * Dk;
        const uint32_t val_dim    = Hv * Dv;
        const uint32_t conv_dim   = 2 * key_dim + val_dim;
        const uint32_t state_cols = K - 1;
        const uint32_t qkvz_stride = gdn.split_qkvz_ab ? gdn.w_qkvz.out_f : gdn.w_qkvzba.out_f;
        const uint32_t ab_stride   = 2 * Hv;
        const uint32_t rep         = Hv / Hk;

        std::vector<float> co_local(conv_dim);
        float kv_mem[256];
        float delta[256];

        for (uint32_t t = 0; t < n_acc; ++t) {
            const float* qkvz_t = gdn.verify_qkvz_b.data() + static_cast<size_t>(t) * qkvz_stride;
            const float* b_ptr  = gdn.split_qkvz_ab ? (gdn.verify_ab_b.data() + static_cast<size_t>(t) * ab_stride)
                                                    : (qkvz_t + conv_dim + val_dim);
            const float* a_ptr  = b_ptr + Hv;

            // 1. conv1d + SiLU
            for (uint32_t c = 0; c < conv_dim; ++c) {
                const float* cw = gdn.conv_w + static_cast<size_t>(c) * K;
                float* cs       = gdn_st.conv_state.data() + static_cast<size_t>(c) * state_cols;
                float x_cur     = qkvz_t[c];
                float acc       = gdn.conv_b ? gdn.conv_b[c] : 0.0f;
                for (uint32_t k = 0; k < state_cols; ++k) acc += cw[k] * cs[k];
                acc += cw[state_cols] * x_cur;
                for (uint32_t k = 0; k + 1 < state_cols; ++k) cs[k] = cs[k + 1];
                cs[state_cols - 1] = x_cur;
                co_local[c] = silu_f32(acc);
            }

            // 2. L2-norm en k (q no hace falta para actualizar S!)
            for (uint32_t h = 0; h < Hk; ++h) {
                float* kh = co_local.data() + key_dim + h * Dk;
                float k_inv = 1.0f / std::sqrt(dot_f32_f32(kh, kh, Dk) + 1e-6f);
                for (uint32_t d = 0; d < Dk; ++d) kh[d] *= k_inv;
            }

            // 3. Delta-rule sobre S[Hv, Dk, Dv]
            for (uint32_t h = 0; h < Hv; ++h) {
                const uint32_t kh_idx = h / rep;
                const float* kh = co_local.data() + key_dim + kh_idx * Dk;
                const float* vh = co_local.data() + 2 * key_dim + h * Dv;
                float* S = gdn_st.recurrent_state.data() + static_cast<size_t>(h) * Dk * Dv;

                const float beta  = sigmoid_f32(b_ptr[h]);
                const float decay = std::exp(-std::exp(gdn.A_log[h]) * softplus_f32(a_ptr[h] + gdn.dt_bias[h]));

                std::memset(kv_mem, 0, Dv * sizeof(float));
                for (uint32_t dk = 0; dk < Dk; ++dk) {
                    float* s_row = S + dk * Dv;
                    const float kd = kh[dk];
                    uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                    __m512 vdec = _mm512_set1_ps(decay);
                    __m512 vkd  = _mm512_set1_ps(kd);
                    for (; dv + 16 <= Dv; dv += 16) {
                        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(s_row + dv), vdec);
                        _mm512_storeu_ps(s_row + dv, s);
                        _mm512_storeu_ps(kv_mem + dv, _mm512_fmadd_ps(s, vkd, _mm512_loadu_ps(kv_mem + dv)));
                    }
#elif defined(CODI_ISA_AVX2)
                    __m256 vdec = _mm256_set1_ps(decay);
                    __m256 vkd  = _mm256_set1_ps(kd);
                    for (; dv + 8 <= Dv; dv += 8) {
                        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(s_row + dv), vdec);
                        _mm256_storeu_ps(s_row + dv, s);
                        _mm256_storeu_ps(kv_mem + dv, _mm256_fmadd_ps(s, vkd, _mm256_loadu_ps(kv_mem + dv)));
                    }
#endif
                    for (; dv < Dv; ++dv) {
                        float s = s_row[dv] * decay;
                        s_row[dv] = s;
                        kv_mem[dv] += s * kd;
                    }
                }
                for (uint32_t dv = 0; dv < Dv; ++dv) delta[dv] = (vh[dv] - kv_mem[dv]) * beta;
                for (uint32_t dk = 0; dk < Dk; ++dk) {
                    float* s_row = S + dk * Dv;
                    const float kd = kh[dk];
                    uint32_t dv = 0;
#if defined(CODI_ISA_AVX512)
                    __m512 vkd = _mm512_set1_ps(kd);
                    for (; dv + 16 <= Dv; dv += 16) {
                        _mm512_storeu_ps(s_row + dv, _mm512_fmadd_ps(vkd, _mm512_loadu_ps(delta + dv), _mm512_loadu_ps(s_row + dv)));
                    }
#elif defined(CODI_ISA_AVX2)
                    __m256 vkd = _mm256_set1_ps(kd);
                    for (; dv + 8 <= Dv; dv += 8) {
                        _mm256_storeu_ps(s_row + dv, _mm256_fmadd_ps(vkd, _mm256_loadu_ps(delta + dv), _mm256_loadu_ps(s_row + dv)));
                    }
#endif
                    for (; dv < Dv; ++dv) s_row[dv] += kd * delta[dv];
                }
            }
        }
    }

    // Verificación especulativa exacta (100% lossless greedy) de M tokens borrador [t_0, d_1, ..., d_{M-1}]
    bool verify_tokens(const uint32_t* draft_tokens, size_t n_draft, uint32_t* out_tokens, size_t* out_n_accepted) {
        if (hibernated || !draft_tokens || n_draft == 0 || !out_tokens || !out_n_accepted) return false;
        const uint32_t M_check = static_cast<uint32_t>(std::min<size_t>(n_draft, kMaxVerifyTokens));
        if (static_cast<uint32_t>(slot_cur_pos[0]) + M_check > static_cast<uint32_t>(slot_prefix_len[0]) + slot_kv_cap) return false;
        if (n_draft == 1) {
            embed_lookup(draft_tokens[0]);
            run_all_layers();
            out_tokens[0] = run_lm_head_and_argmax();
            *out_n_accepted = 1;
            return true;
        }

        const uint32_t M = static_cast<uint32_t>(std::min<size_t>(n_draft, kMaxVerifyTokens));
        const auto& m = file.manifest();
        const uint32_t D        = m.hidden_size;
        const uint32_t V        = m.active_vocab_size;
        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim  = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t hv       = m.linear_num_value_heads;
        const uint32_t ab_dim   = 2 * hv;
        const uint32_t q_dim    = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim   = m.num_key_value_heads * m.head_dim;
        const uint32_t inter    = m.intermediate_size;
        const uint32_t mlp_blk  = mlp_interleave_block_cpu();
        const bool has_lora = (!slot_lora.empty() && slot_lora[0].n_packs > 0);
        const int32_t start_pos = slot_cur_pos[0];

        // 1. Backup paralelo de estados GDN (conv_state + S) en buffers pre-alocados
        const uint32_t n_gdn = static_cast<uint32_t>(gdn_layer_idxs.size());
        if (n_gdn > 0) {
            pool.dispatch(n_gdn, [&](uint32_t tid, uint32_t nt) {
                for (uint32_t i = tid; i < n_gdn; i += nt) {
                    auto& gdn = layers[gdn_layer_idxs[i]].gdn;
                    std::memcpy(gdn.conv_state_bak.data(), gdn.slots[0].conv_state.data(), gdn.slots[0].conv_state.size() * sizeof(float));
                    std::memcpy(gdn.recurrent_state_bak.data(), gdn.slots[0].recurrent_state.data(), gdn.slots[0].recurrent_state.size() * sizeof(float));
                }
            });
        }

        // 2. Forward batcheado de los M tokens (lee los pesos 1 SOLA VEZ!)
        for (uint32_t t = 0; t < M; ++t) {
            embed_lookup_to(draft_tokens[t], x_res_b.data() + static_cast<size_t>(t) * D);
        }

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            for (uint32_t t = 0; t < M; ++t) {
                rmsnorm_f32(x_res_b.data() + static_cast<size_t>(t) * D,
                            lg.in_norm_w,
                            x_norm_b.data() + static_cast<size_t>(t) * D,
                            D, m.rms_norm_eps);
            }

            if (!lg.is_full_attn) {
                uint32_t qkvz_out = 0;
                if (lg.gdn.split_qkvz_ab) {
                    qkvz_out = lg.gdn.w_qkvz.out_f;
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_qkvz, lg.gdn.verify_qkvz_b.data(), M, false);
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_ab,   lg.gdn.verify_ab_b.data(),   M, false);
                    if (has_lora) {
                        for (uint32_t t = 0; t < M; ++t) {
                            const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                            float* pt = lg.gdn.verify_qkvz_b.data() + static_cast<size_t>(t) * qkvz_out;
                            float* at = lg.gdn.verify_ab_b.data() + static_cast<size_t>(t) * ab_dim;
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_QKV, xt, pt, conv_dim, D, 0, 0);
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_Z,   xt, pt, val_dim,  D, conv_dim, 0);
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_B,   xt, at, hv,       D, 0, 0);
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_A,   xt, at, hv,       D, hv, 0);
                        }
                    }
                } else {
                    qkvz_out = lg.gdn.w_qkvzba.out_f;
                    dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.gdn.w_qkvzba, lg.gdn.verify_qkvz_b.data(), M, false);
                    if (has_lora) {
                        for (uint32_t t = 0; t < M; ++t) {
                            const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                            float* pt = lg.gdn.verify_qkvz_b.data() + static_cast<size_t>(t) * qkvz_out;
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_QKV, xt, pt, conv_dim, D, 0, 0);
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_Z,   xt, pt, val_dim,  D, conv_dim, 0);
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_B,   xt, pt, hv,       D, conv_dim + val_dim, 0);
                            apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_IN_A,   xt, pt, hv,       D, conv_dim + val_dim + hv, 0);
                        }
                    }
                }
                run_gdn_core_batch(lg.gdn, lg.gdn.verify_qkvz_b.data(), qkvz_out,
                                   lg.gdn.verify_ab_b.data(), ab_dim, gdn_out_b.data(), M);
                dispatch_gemm_batch(pool, gdn_out_b.data(), x_pack_b.data(), lg.gdn.w_out, x_res_b.data(), M, true);
                if (has_lora) {
                    for (uint32_t t = 0; t < M; ++t) {
                        apply_slot_lora(0, l, codi::tp::LoraTargetId::GDN_OUT_PROJ,
                                        gdn_out_b.data() + static_cast<size_t>(t) * lg.gdn.w_out.in_f,
                                        x_res_b.data() + static_cast<size_t>(t) * D,
                                        D, lg.gdn.w_out.in_f, 0, 0);
                    }
                }
            } else {
                const uint32_t qkvg_out = lg.attn.w_qkvg.out_f;
                dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.attn.w_qkvg, proj_buf_b.data(), M, false);
                if (has_lora) {
                    for (uint32_t t = 0; t < M; ++t) {
                        const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                        float* pt = proj_buf_b.data() + static_cast<size_t>(t) * qkvg_out;
                        apply_slot_lora(0, l, codi::tp::LoraTargetId::ATTN_Q_PROJ, xt, pt, q_proj_out, D, 0, 0);
                        apply_slot_lora(0, l, codi::tp::LoraTargetId::ATTN_K_PROJ, xt, pt, kv_dim,     D, q_proj_out, 0);
                        apply_slot_lora(0, l, codi::tp::LoraTargetId::ATTN_V_PROJ, xt, pt, kv_dim,     D, q_proj_out + kv_dim, 0);
                    }
                }
                run_qsa_core_batch(lg.attn, proj_buf_b.data(), qkvg_out, attn_out_b.data(), M, start_pos);
                dispatch_gemm_batch(pool, attn_out_b.data(), x_pack_b.data(), lg.attn.w_o, x_res_b.data(), M, true);
                if (has_lora) {
                    for (uint32_t t = 0; t < M; ++t) {
                        apply_slot_lora(0, l, codi::tp::LoraTargetId::ATTN_O_PROJ,
                                        attn_out_b.data() + static_cast<size_t>(t) * lg.attn.w_o.in_f,
                                        x_res_b.data() + static_cast<size_t>(t) * D,
                                        D, lg.attn.w_o.in_f, 0, 0);
                    }
                }
            }

            for (uint32_t t = 0; t < M; ++t) {
                rmsnorm_f32(x_res_b.data() + static_cast<size_t>(t) * D,
                            lg.post_norm_w,
                            x_norm_b.data() + static_cast<size_t>(t) * D,
                            D, m.rms_norm_eps);
            }
            dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lg.mlp.w_gate_up, proj_buf_b.data(), M, false);
            if (has_lora) {
                for (uint32_t t = 0; t < M; ++t) {
                    const float* xt = x_norm_b.data() + static_cast<size_t>(t) * D;
                    float* pt = proj_buf_b.data() + static_cast<size_t>(t) * (2 * inter);
                    apply_slot_lora(0, l, codi::tp::LoraTargetId::MLP_GATE, xt, pt, inter, D, 0, mlp_blk);
                    apply_slot_lora(0, l, codi::tp::LoraTargetId::MLP_UP,   xt, pt, inter, D, 0, mlp_blk);
                }
            }
            run_mlp_act_batch(proj_buf_b.data(), mlp_act_b.data(), M);
            dispatch_gemm_batch(pool, mlp_act_b.data(), x_pack_b.data(), lg.mlp.w_down, x_res_b.data(), M, true);
            if (has_lora) {
                for (uint32_t t = 0; t < M; ++t) {
                    apply_slot_lora(0, l, codi::tp::LoraTargetId::MLP_DOWN,
                                    mlp_act_b.data() + static_cast<size_t>(t) * lg.mlp.w_down.in_f,
                                    x_res_b.data() + static_cast<size_t>(t) * D,
                                    D, lg.mlp.w_down.in_f, 0, 0);
                }
            }
        }

        // 3. lm_head batcheado sobre los M tokens (lee lm_head 1 SOLA VEZ!) + argmax determinista
        for (uint32_t t = 0; t < M; ++t) {
            float* xn = x_norm_b.data() + static_cast<size_t>(t) * D;
            rmsnorm_f32(x_res_b.data() + static_cast<size_t>(t) * D,
                        norm_w,
                        xn,
                        D, m.rms_norm_eps);
            if (has_lora) {
                apply_slot_lora(0, m.num_layers - 1, codi::tp::LoraTargetId::READOUT_HEAD,
                                xn, xn, D, D, 0, 0);
            }
        }
        dispatch_gemm_batch(pool, x_norm_b.data(), x_pack_b.data(), lm_head, logits_b.data(), M, false);

        uint32_t pred[kMaxVerifyTokens];
        for (uint32_t t = 0; t < M; ++t) {
            const float* lg_t = logits_b.data() + static_cast<size_t>(t) * V;
            uint32_t best_idx = 0;
            float best_val = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0; i < V; ++i) {
                if (lg_t[i] > best_val) {
                    best_val = lg_t[i];
                    best_idx = i;
                }
            }
            if (has_pruned_lm_head && file.has_vocab() && best_idx < file.vocab().act_to_orig.size()) {
                pred[t] = file.vocab().act_to_orig[best_idx];
            } else {
                pred[t] = best_idx;
            }
        }

        // 4. Aceptación greedy 100% lossless
        uint32_t n_acc = 0;
        for (uint32_t k = 0; k < M; ++k) {
            out_tokens[n_acc++] = pred[k];
            if (k + 1 < M && pred[k] != draft_tokens[k + 1]) {
                break;
            }
        }

        // 5. Rollback exacto si n_acc < M (si n_acc == M: 0 rollback!)
        slot_cur_pos[0] = start_pos + static_cast<int32_t>(n_acc);
        if (n_acc < M && n_gdn > 0) {
            pool.dispatch(n_gdn, [&](uint32_t tid, uint32_t nt) {
                for (uint32_t i = tid; i < n_gdn; i += nt) {
                    rollback_gdn_layer_state(layers[gdn_layer_idxs[i]].gdn, n_acc);
                }
            });
        }

        // Sincronizar x_res y logits del último token aceptado
        std::memcpy(slot_x_res[0].data(), x_res_b.data() + static_cast<size_t>(n_acc - 1) * D, D * sizeof(float));
        std::memcpy(logits.data(), logits_b.data() + static_cast<size_t>(n_acc - 1) * V, V * sizeof(float));

        *out_n_accepted = static_cast<size_t>(n_acc);
        return true;
    }

    bool step_codi(uint32_t k) {
        if (hibernated) return false;
        for (uint32_t s = 0; s < k; ++s) {
            run_codi_bridge();
            run_all_layers();
        }
        return true;
    }

    bool profile_one_step(codi_profile_breakdown_t* out) {
        if (hibernated) return false;
        std::memset(out, 0, sizeof(*out));
        const auto& m = file.manifest();
        const uint32_t D = m.hidden_size;

        auto measure = [](double& bucket, auto&& fn) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            auto t1 = std::chrono::steady_clock::now();
            bucket += std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        auto t_tot0 = std::chrono::steady_clock::now();
        measure(out->codi_bridge_ms, [&]() { run_codi_bridge(); });
        float* xr = slot_x_res[0].data();

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            measure(out->rmsnorm_ms, [&]() {
                rmsnorm_f32(xr, lg.in_norm_w, x_norm.data(), D, m.rms_norm_eps);
            });
            if (!lg.is_full_attn) {
                if (lg.gdn.split_qkvz_ab) {
                    measure(out->gemv_w4_ms,   [&]() { dispatch_gemv(pool, x_norm.data(), lg.gdn.w_qkvz, proj_buf.data(), false); });
                    measure(out->gemv_fp16_ms, [&]() { dispatch_gemv(pool, x_norm.data(), lg.gdn.w_ab,   ab_buf.data(),   false); });
                } else {
                    measure(out->gemv_w4_ms, [&]() { dispatch_gemv(pool, x_norm.data(), lg.gdn.w_qkvzba, proj_buf.data(), false); });
                }
                measure(out->gdn_ms,     [&]() { run_gdn_core(lg.gdn); });
                measure(out->gemv_w4_ms, [&]() { dispatch_gemv(pool, gdn_out.data(), lg.gdn.w_out, xr, true); });
            } else {
                measure(out->gemv_w4_ms, [&]() { dispatch_gemv(pool, x_norm.data(), lg.attn.w_qkvg, proj_buf.data(), false); });
                measure(out->qsa_ms,     [&]() { run_qsa_core(lg.attn); });
                measure(out->gemv_w4_ms, [&]() { dispatch_gemv(pool, attn_out.data(), lg.attn.w_o, xr, true); });
            }
            measure(out->rmsnorm_ms, [&]() {
                rmsnorm_f32(xr, lg.post_norm_w, x_norm.data(), D, m.rms_norm_eps);
            });
            measure(out->gemv_w4_ms, [&]() { dispatch_gemv(pool, x_norm.data(), lg.mlp.w_gate_up, proj_buf.data(), false); });
            measure(out->mlp_act_ms, [&]() { run_mlp_act(); });
            measure(out->gemv_w4_ms, [&]() { dispatch_gemv(pool, mlp_act.data(), lg.mlp.w_down, xr, true); });
        }
        slot_cur_pos[0] += 1;

        measure(out->rmsnorm_ms, [&]() {
            rmsnorm_f32(xr, norm_w, x_norm.data(), D, m.rms_norm_eps);
        });
        measure(out->gemv_w8_lm_ms, [&]() {
            dispatch_gemv(pool, x_norm.data(), lm_head, logits.data(), false);
        });
        auto t_tot1 = std::chrono::steady_clock::now();
        out->total_ms = std::chrono::duration<double, std::milli>(t_tot1 - t_tot0).count();
        return true;
    }
};

void copy_err(const std::string& msg, char* buf, size_t cap) {
    if (!buf || cap == 0) return;
    std::strncpy(buf, msg.c_str(), cap - 1);
    buf[cap - 1] = '\0';
}

} // namespace
} // namespace codi::cpu

// ---------------------------------------------------------------------------
// ABI C pública (include/codi/c_api.h + src/engine_cpu.hpp)
// ---------------------------------------------------------------------------

struct codi_engine_handle {
    std::unique_ptr<codi::cpu::CpuEngine> eng;
};

extern "C" {

codi_engine_t* codi_engine_open(const char* model_path, int32_t device_index, char* err_buf, size_t err_cap) {
    if (!model_path) {
        codi::cpu::copy_err("model_path is null", err_buf, err_cap);
        return nullptr;
    }
    auto handle = std::make_unique<codi_engine_handle>();
    handle->eng = std::make_unique<codi::cpu::CpuEngine>();
    std::string err;
    if (!handle->eng->open(model_path, device_index, &err)) {
        codi::cpu::copy_err(err, err_buf, err_cap);
        return nullptr;
    }
    return handle.release();
}

void codi_engine_close(codi_engine_t* eng) {
    delete eng;
}

int codi_engine_get_info(codi_engine_t* eng, codi_model_info_t* out_info) {
    if (!eng || !out_info) return -1;
    const auto& e = *eng->eng;
    const auto& m = e.file.manifest();
    out_info->hidden_size         = m.hidden_size;
    out_info->intermediate_size   = m.intermediate_size;
    out_info->num_layers          = m.num_layers;
    out_info->active_vocab_size   = m.active_vocab_size;
    out_info->full_vocab_size     = m.full_vocab_size;
    out_info->codi_k              = m.codi_k;
    out_info->has_prefix_snapshot = e.has_prefix_snapshot ? 1u : 0u;
    out_info->prefix_num_tokens   = m.prefix_num_tokens;
    out_info->mmap_bytes          = e.file.file_size();
    out_info->vram_weights_bytes  = e.mapped_weights_bytes;
    out_info->vram_state_bytes    = e.state_bytes;
    return 0;
}

int codi_engine_reset_session(codi_engine_t* eng, int restore_prefix_snapshot) {
    if (!eng) return -1;
    return eng->eng->reset_session(restore_prefix_snapshot != 0) ? 0 : -1;
}

int codi_engine_prefill(codi_engine_t* eng, const uint32_t* token_ids, size_t num_tokens) {
    if (!eng) return -1;
    return eng->eng->prefill(token_ids, num_tokens) ? 0 : -1;
}

int codi_engine_step_codi(codi_engine_t* eng, uint32_t num_steps) {
    if (!eng) return -1;
    return eng->eng->step_codi(num_steps) ? 0 : -1;
}

int codi_engine_decode_greedy(codi_engine_t* eng, uint32_t* out_token_id) {
    if (!eng || !out_token_id || eng->eng->hibernated) return -1;
    *out_token_id = eng->eng->run_lm_head_and_argmax();
    return 0;
}

size_t codi_engine_eval_logits(codi_engine_t* eng,
                               const uint32_t* prompt_ids,
                               size_t num_tokens,
                               int run_codi,
                               int use_prefix_snapshot,
                               float* out_logits,
                               size_t max_logits) {
    if (!eng || !out_logits || eng->eng->hibernated) return 0;
    auto& e = *eng->eng;
    if (!e.reset_session(use_prefix_snapshot != 0)) return 0;
    if (num_tokens > 0 && !e.prefill(prompt_ids, num_tokens)) return 0;
    if (run_codi != 0) {
        if (!e.step_codi(e.file.manifest().codi_k)) return 0;
    }
    (void)e.run_lm_head_and_argmax();
    size_t n = std::min<size_t>(max_logits, e.logits.size());
    std::memcpy(out_logits, e.logits.data(), n * sizeof(float));
    return n;
}

int codi_engine_run_codi_and_sample_graph(codi_engine_t* eng, uint32_t num_steps, uint32_t* out_token_id) {
    if (!eng || eng->eng->hibernated) return -1;
    if (!eng->eng->step_codi(num_steps)) return -1;
    uint32_t tok = eng->eng->run_lm_head_and_argmax();
    if (out_token_id) *out_token_id = tok;
    return 0;
}

int codi_engine_decode_step_graph(codi_engine_t* eng, uint32_t in_token_id, uint32_t* out_next_token_id) {
    if (!eng || eng->eng->hibernated) return -1;
    eng->eng->embed_lookup(in_token_id);
    eng->eng->run_all_layers();
    uint32_t tok = eng->eng->run_lm_head_and_argmax();
    if (out_next_token_id) *out_next_token_id = tok;
    return 0;
}

size_t codi_engine_copy_last_logits(codi_engine_t* eng, float* out_logits, size_t max_logits) {
    if (!eng || !out_logits) return 0;
    size_t n = std::min<size_t>(max_logits, eng->eng->logits.size());
    std::memcpy(out_logits, eng->eng->logits.data(), n * sizeof(float));
    return n;
}

void codi_engine_hibernate(codi_engine_t* eng) {
    if (eng && !eng->eng->hibernated) {
        eng->eng->release_state();
        eng->eng->hibernated = true;
    }
}

int codi_engine_wake(codi_engine_t* eng, char* err_buf, size_t err_cap) {
    if (!eng) return -1;
    if (!eng->eng->hibernated) return 0;
    std::string err;
    if (!eng->eng->init_state(&err)) {
        codi::cpu::copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_is_hibernated(codi_engine_t* eng) {
    return (eng && eng->eng->hibernated) ? 1 : 0;
}

int codi_engine_profile_step(codi_engine_t* eng, codi_profile_breakdown_t* out_prof) {
    if (!eng || !out_prof) return -1;
    return eng->eng->profile_one_step(out_prof) ? 0 : -1;
}

int codi_engine_verify_tokens(codi_engine_t* eng,
                              const uint32_t* draft_tokens,
                              size_t n_draft,
                              uint32_t* out_tokens,
                              size_t* out_n_accepted) {
    if (!eng || !draft_tokens || n_draft == 0 || !out_tokens || !out_n_accepted) return -1;
    return eng->eng->verify_tokens(draft_tokens, n_draft, out_tokens, out_n_accepted) ? 0 : -1;
}

int codi_engine_set_max_slots(codi_engine_t* eng, uint32_t max_slots) {
    if (!eng) return -1;
    return eng->eng->set_max_slots(max_slots) ? 0 : -1;
}

uint32_t codi_engine_get_max_slots(codi_engine_t* eng) {
    if (!eng) return 0;
    return eng->eng->max_slots;
}

int codi_engine_set_max_context(codi_engine_t* eng, uint32_t max_context) {
    if (!eng) return -1;
    uint32_t clamped = std::max<uint32_t>(512u, std::min<uint32_t>(32768u, max_context));
    eng->eng->max_ctx = clamped;
    return 0;
}

uint32_t codi_engine_get_max_context(codi_engine_t* eng) {
    if (!eng) return 0;
    return eng->eng->max_ctx;
}

int codi_engine_get_vram_info(codi_engine_t* eng, uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
    if (!eng) return -1;
    if (out_free_bytes) *out_free_bytes = 0;
    if (out_total_bytes) *out_total_bytes = 0;
    return 0;
}

int codi_engine_save_slot_state(codi_engine_t* eng, uint32_t slot_id, uint64_t* out_state_id) {
    if (!eng || !out_state_id) return -1;
    return eng->eng->save_slot_state(slot_id, out_state_id) ? 0 : -1;
}

int codi_engine_restore_slot_state(codi_engine_t* eng, uint32_t slot_id, uint64_t state_id) {
    if (!eng || state_id == 0) return -1;
    return eng->eng->restore_slot_state(slot_id, state_id) ? 0 : -1;
}

int codi_engine_drop_slot_state(codi_engine_t* eng, uint64_t state_id) {
    if (!eng || state_id == 0) return -1;
    return eng->eng->drop_slot_state(state_id) ? 0 : -1;
}

void codi_engine_clear_slot_states(codi_engine_t* eng) {
    if (eng) eng->eng->clear_slot_states();
}

int codi_engine_reset_slot(codi_engine_t* eng, uint32_t slot_id, int restore_prefix_snapshot) {
    if (!eng) return -1;
    return eng->eng->reset_slot(slot_id, restore_prefix_snapshot != 0) ? 0 : -1;
}

int codi_engine_prefill_slot(codi_engine_t* eng,
                             uint32_t slot_id,
                             const uint32_t* token_ids,
                             size_t num_tokens) {
    if (!eng) return -1;
    return eng->eng->prefill_slot(slot_id, token_ids, num_tokens) ? 0 : -1;
}

int codi_engine_run_codi_batch(codi_engine_t* eng,
                               const uint32_t* slot_ids,
                               size_t batch_size,
                               uint32_t num_steps,
                               uint32_t* out_first_tokens) {
    if (!eng || !slot_ids || !out_first_tokens || batch_size == 0) return -1;
    return eng->eng->run_codi_batch(slot_ids, batch_size, num_steps, out_first_tokens) ? 0 : -1;
}

int codi_engine_decode_batch(codi_engine_t* eng,
                             const uint32_t* slot_ids,
                             const uint32_t* in_tokens,
                             size_t batch_size,
                             uint32_t* out_next_tokens) {
    if (!eng || !slot_ids || !in_tokens || !out_next_tokens || batch_size == 0) return -1;
    return eng->eng->decode_batch(slot_ids, in_tokens, batch_size, out_next_tokens) ? 0 : -1;
}

int codi_engine_load_mtp(codi_engine_t* eng, const char* mtp_path, char* err_buf, size_t err_cap) {
    if (!eng || !mtp_path) {
        codi::cpu::copy_err("eng or mtp_path is null", err_buf, err_cap);
        return -1;
    }
    std::string err;
    if (!eng->eng->load_mtp(mtp_path, &err)) {
        codi::cpu::copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_has_mtp(codi_engine_t* eng) {
    if (!eng) return 0;
    return eng->eng->mtp.loaded ? 1 : 0;
}

int codi_engine_mtp_draft(codi_engine_t* eng,
                          uint32_t cur_token_id,
                          uint32_t n_draft,
                          uint32_t* out_draft_tokens) {
    if (!eng || !out_draft_tokens || n_draft == 0 || n_draft > 8) return -1;
    return eng->eng->mtp_draft(cur_token_id, n_draft, out_draft_tokens) ? 0 : -1;
}

int codi_engine_load_toolpack(codi_engine_t* eng,
                              const char* path,
                              uint32_t* out_pack_id,
                              char* err_buf,
                              size_t err_cap) {
    if (!eng || !path) {
        codi::cpu::copy_err("eng or path is null", err_buf, err_cap);
        return -1;
    }
    std::string err;
    if (!eng->eng->load_toolpack(path, out_pack_id, &err)) {
        codi::cpu::copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_unload_toolpack(codi_engine_t* eng, uint32_t pack_id) {
    if (!eng || pack_id == 0) return -1;
    return eng->eng->unload_toolpack(pack_id) ? 0 : -1;
}

int codi_engine_list_toolpacks(codi_engine_t* eng,
                               codi_toolpack_info_t* out_infos,
                               size_t max_infos,
                               size_t* out_count) {
    if (!eng || !out_count) return -1;
    return eng->eng->list_toolpacks(out_infos, max_infos, out_count) ? 0 : -1;
}

int codi_engine_step_codi_batch(codi_engine_t* eng,
                                const uint32_t* slot_ids,
                                size_t batch_size,
                                uint32_t num_steps) {
    if (!eng || !slot_ids || batch_size == 0) return -1;
    return eng->eng->step_codi_batch(slot_ids, batch_size, num_steps) ? 0 : -1;
}

int codi_engine_route_slot(codi_engine_t* eng,
                           uint32_t slot_id,
                           uint32_t* out_pack_ids,
                           float* out_weights,
                           size_t max_k,
                           size_t* out_n_selected) {
    if (!eng || !out_n_selected) return -1;
    if (max_k > 0 && (!out_pack_ids || !out_weights)) return -1;
    return eng->eng->route_slot(slot_id, out_pack_ids, out_weights, max_k, out_n_selected) ? 0 : -1;
}

int codi_engine_get_slot_route_confidence(codi_engine_t* eng,
                                          uint32_t slot_id,
                                          float* out_top_confidence,
                                          float* out_prose_score) {
    if (!eng) return -1;
    return eng->eng->get_slot_route_confidence(slot_id, out_top_confidence, out_prose_score) ? 0 : -1;
}

int codi_engine_set_slot_toolpacks(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   const uint32_t* pack_ids,
                                   const float* weights,
                                   size_t n_packs) {
    if (!eng || n_packs > CODI_MAX_ACTIVE_PACKS_PER_SLOT) return -1;
    if (n_packs > 0 && (!pack_ids || !weights)) return -1;
    return eng->eng->set_slot_toolpacks(slot_id, pack_ids, weights, n_packs) ? 0 : -1;
}

int codi_engine_set_router_config(codi_engine_t* eng, const codi_router_config_t* cfg) {
    if (!eng || !cfg) return -1;
    return eng->eng->set_router_config(cfg) ? 0 : -1;
}

int codi_engine_get_router_config(codi_engine_t* eng, codi_router_config_t* out_cfg) {
    if (!eng || !out_cfg) return -1;
    return eng->eng->get_router_config(out_cfg) ? 0 : -1;
}

size_t codi_engine_get_toolpack_trie_json(codi_engine_t* eng,
                                          uint32_t pack_id,
                                          char* out_buf,
                                          size_t buf_cap) {
    if (!eng || pack_id == 0) return 0;
    return eng->eng->get_toolpack_trie_json(pack_id, out_buf, buf_cap);
}

int codi_engine_load_router(codi_engine_t* eng,
                            const char* router_path,
                            char* err_buf,
                            size_t err_cap) {
    if (!eng) {
        codi::cpu::copy_err("eng is null", err_buf, err_cap);
        return -1;
    }
    std::string err;
    if (!eng->eng->load_router(router_path, &err)) {
        codi::cpu::copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

size_t codi_engine_copy_slot_x_res(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   float* out_buf,
                                   size_t max_n) {
    if (!eng || !out_buf || max_n == 0) return 0;
    return eng->eng->copy_slot_x_res(slot_id, out_buf, max_n);
}

size_t codi_engine_copy_slot_x_res_layer(codi_engine_t* eng,
                                         uint32_t slot_id,
                                         uint32_t layer_idx,
                                         float* out_buf,
                                         size_t max_n) {
    if (!eng || !out_buf || max_n == 0) return 0;
    return eng->eng->copy_slot_x_res_layer(slot_id, layer_idx, out_buf, max_n);
}

int codi_engine_step_codi_mid_route(codi_engine_t* eng,
                                    uint32_t slot_id,
                                    uint32_t num_steps,
                                    uint32_t* out_pack_ids,
                                    float* out_weights,
                                    size_t max_k,
                                    size_t* out_n_selected) {
    if (!eng || !out_n_selected) return -1;
    return eng->eng->step_codi_mid_route(slot_id, num_steps, out_pack_ids, out_weights, max_k, out_n_selected) ? 0 : -1;
}

int codi_cpu_set_threads(codi_engine_t* eng, int32_t num_threads) {
    if (!eng) return -1;
    uint32_t n = (num_threads > 0) ? static_cast<uint32_t>(num_threads) : codi::cpu::detect_default_threads();
    eng->eng->pool.resize(n);
    return static_cast<int>(eng->eng->pool.num_threads());
}

int codi_cpu_get_device_info(codi_engine_t* eng,
                             char* name_buf,
                             size_t name_cap,
                             uint32_t* out_threads,
                             char* isa_buf,
                             size_t isa_cap) {
    if (!eng) return -1;
    const auto& e = *eng->eng;
    if (name_buf && name_cap > 0) {
        std::strncpy(name_buf, e.cpu_name.c_str(), name_cap - 1);
        name_buf[name_cap - 1] = '\0';
    }
    if (out_threads) *out_threads = e.pool.num_threads();
    if (isa_buf && isa_cap > 0) {
        std::strncpy(isa_buf, CODI_ISA_NAME, isa_cap - 1);
        isa_buf[isa_cap - 1] = '\0';
    }
    return 0;
}

} // extern "C"
