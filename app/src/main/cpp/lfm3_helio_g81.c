/*
 * lfm3_helio_g81.c — Bare-metal C11 inference engine for Liquid AI LFM3-1.7B
 * (including Heretic weight-ablated variants), purpose-built for:
 *
 *   SoC : MediaTek Helio G81-Ultra (MT6769, e.g. Xiaomi POCO C85 / 25078PC3EG)
 *   CPU : 2x ARM Cortex-A75 @ 2.0 GHz + 6x ARM Cortex-A55 @ 1.7 GHz (ARMv8.2-A)
 *   RAM : 8 GB LPDDR4X (14.4 GB/s) — engine footprint ~1.02 GB total
 *   OS  : Android (Termux / NDK) or Linux/macOS host for testing
 *
 * Zero external ML libraries. Only libc, libm, and libpthread.
 *
 * Architecture implemented (exact LFM3-1.7B tri-hybrid stack):
 *   - 24 layers: [C, C, F, C, S, C, F, C, S, C, F, C, S, C, F, C, S, C, F, C, S, C, F, C]
 *     * 13x Lfm3ShortConv  (in_proj -> B,C,x -> depthwise causal conv L=7 -> out_proj)
 *     *  5x Sliding-Window GQA Attention (window=256, 16Q:4KV, QK-RMSNorm,
 *                                         per-head sigmoid gate, RoPE theta=10k)
 *     *  6x Full GQA Attention (16Q:4KV, QK-RMSNorm, per-head sigmoid gate,
 *                               partial RoPE factor=0.5, theta=1M)
 *     * 24x SwiGLU FFN (hidden=2048, intermediate=7680)
 *     * Tied embeddings / LM head (vocab=128000)
 *   - Quantization: Q4_0 weights (group=32, 4.5 bpw) x dynamic Q8_0 activations
 *   - Hardware tuning:
 *     * Auto-probes big.LITTLE topology (/sys/devices/system/cpu/.../cpuinfo_max_freq)
 *     * Pins threads and distributes matrix rows 2:1 (A75:A55) to prevent A55 tail lag
 *     * Runtime HWCAP_ASIMDDP detection (SDOT if present, else NEON vmull_s8+vpadalq_s16)
 *     * Zero-allocation ring buffers for Conv (728 KB) & SWA KV (2.6 MB) + FP16 KV cache
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <sched.h>
#include <sys/auxv.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1 << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1 << 10)
#endif
#endif

/* -------------------------------------------------------------------------- */
/* Exact LFM3-1.7B Model Constants & File Format                              */
/* -------------------------------------------------------------------------- */

#define LFM3_MAGIC            0x334D464Cu /* "LFM3" little-endian */
#define LFM3_VERSION          1u

#define LFM3_NUM_LAYERS       24
#define LFM3_HIDDEN_SIZE      2048
#define LFM3_INTER_SIZE       7680
#define LFM3_VOCAB_SIZE       128000
#define LFM3_NUM_HEADS        16
#define LFM3_NUM_KV_HEADS     4
#define LFM3_HEAD_DIM         128
#define LFM3_KV_DIM           (LFM3_NUM_KV_HEADS * LFM3_HEAD_DIM) /* 512 */
#define LFM3_CONV_L_CACHE     7
#define LFM3_SWA_WINDOW       256
#define LFM3_NORM_EPS         1e-5f
#define LFM3_ROPE_THETA_SWA   10000.0f
#define LFM3_ROPE_THETA_FULL  1000000.0f
#define LFM3_FULL_ROTARY_DIM  64  /* partial_rotary_factor = 0.5 on full_attention */
#define LFM3_SWA_ROTARY_DIM   128 /* full RoPE on sliding_attention */

#define QK4_0                 32

typedef enum {
    LAYER_CONV = 0,
    LAYER_SLIDING_ATTN = 1,
    LAYER_FULL_ATTN = 2
} LayerType;

static const LayerType LFM3_LAYER_SCHEDULE[LFM3_NUM_LAYERS] = {
    LAYER_CONV, LAYER_CONV, LAYER_FULL_ATTN,
    LAYER_CONV, LAYER_SLIDING_ATTN, LAYER_CONV,
    LAYER_FULL_ATTN, LAYER_CONV, LAYER_SLIDING_ATTN,
    LAYER_CONV, LAYER_FULL_ATTN, LAYER_CONV,
    LAYER_SLIDING_ATTN, LAYER_CONV, LAYER_FULL_ATTN,
    LAYER_CONV, LAYER_SLIDING_ATTN, LAYER_CONV,
    LAYER_FULL_ATTN, LAYER_CONV, LAYER_SLIDING_ATTN,
    LAYER_CONV, LAYER_FULL_ATTN, LAYER_CONV
};

/* Binary header at offset 0 of .lfm3 file (128 bytes, aligned) */
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t conv_l_cache;
    uint32_t swa_window;
    uint32_t tie_embeddings;
    float    norm_eps;
    float    rope_theta_swa;
    float    rope_theta_full;
    float    full_partial_rotary;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t tok_table_offset_lo;
    uint32_t tok_table_offset_hi;
    uint32_t tok_table_bytes;
    uint32_t weights_offset_lo;
    uint32_t weights_offset_hi;
    uint32_t reserved[9];
} Lfm3Header;

/* Q4_0 block: 32 weights -> 18 bytes (2-byte fp16 scale + 16 nibbles) */
typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t  qs[QK4_0 / 2];
} BlockQ4_0;

/* Dynamic Q8_0 activation block: 32 activations -> 36 bytes (aligned) */
typedef struct {
    float  d;
    int8_t qs[QK4_0];
} BlockQ8_0;

/* -------------------------------------------------------------------------- */
/* Fast IEEE-754 FP16 <-> FP32 Conversion                                     */
/* -------------------------------------------------------------------------- */

static inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 f16;
    memcpy(&f16, &h, sizeof(h));
    return (float)f16;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

static inline uint16_t fp32_to_fp16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 f16 = (__fp16)f;
    uint16_t out;
    memcpy(&out, &f16, sizeof(out));
    return out;
#else
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

/* -------------------------------------------------------------------------- */
/* Aligned Memory & Timing Helpers                                            */
/* -------------------------------------------------------------------------- */

static void *aligned_alloc64(size_t bytes) {
    void *ptr = NULL;
    size_t sz = (bytes + 63u) & ~((size_t)63u);
    if (sz == 0) sz = 64;
    if (posix_memalign(&ptr, 64, sz) != 0) {
        fprintf(stderr, "fatal: posix_memalign(%zu) failed\n", sz);
        exit(1);
    }
    memset(ptr, 0, sz);
    return ptr;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* -------------------------------------------------------------------------- */
/* Helio G81-Ultra big.LITTLE Topology & Persistent Thread Pool               */
/* -------------------------------------------------------------------------- */

#define MAX_THREADS 8

typedef struct {
    int   cpu_id;
    long  max_khz;
    int   weight; /* 2 for Cortex-A75 big cores, 1 for Cortex-A55 little cores */
} CoreSpec;

typedef void (*ParallelFn)(void *ctx, int row_start, int row_end, int tid);

typedef struct {
    int            num_threads;
    CoreSpec       cores[MAX_THREADS];
    int            total_weight;
    bool           has_asimddp;

    pthread_t      workers[MAX_THREADS];
    pthread_mutex_t lock;
    pthread_cond_t  cond_start;
    pthread_cond_t  cond_done;

    ParallelFn     fn;
    void          *ctx;
    int            total_rows;
    int            generation;
    int            active_workers;
    bool           shutdown;
} ThreadPool;

typedef struct {
    ThreadPool *pool;
    int         tid;
} WorkerArg;

static ThreadPool g_pool;

static long read_cpu_max_khz(int cpu_id) {
#if defined(__linux__)
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu_id);
    FILE *f = fopen(path, "r");
    if (!f) return 1700000;
    long khz = 1700000;
    if (fscanf(f, "%ld", &khz) != 1) khz = 1700000;
    fclose(f);
    return khz;
#else
    (void)cpu_id;
    return 2000000;
#endif
}

static int cmp_core_desc(const void *a, const void *b) {
    const CoreSpec *ca = (const CoreSpec *)a;
    const CoreSpec *cb = (const CoreSpec *)b;
    if (cb->max_khz > ca->max_khz) return 1;
    if (cb->max_khz < ca->max_khz) return -1;
    return ca->cpu_id - cb->cpu_id;
}

static void pin_current_thread(int cpu_id) {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    (void)sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
#else
    (void)cpu_id;
#endif
}

static void compute_weighted_slice(const ThreadPool *pool, int tid, int total_rows,
                                   int *row_start, int *row_end) {
    int prefix = 0;
    for (int i = 0; i < tid; i++) prefix += pool->cores[i].weight;
    int w = pool->cores[tid].weight;
    *row_start = (int)(((int64_t)total_rows * prefix) / pool->total_weight);
    *row_end   = (int)(((int64_t)total_rows * (prefix + w)) / pool->total_weight);
}

static void *worker_loop(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ThreadPool *pool = wa->pool;
    int tid = wa->tid;
    free(wa);

    pin_current_thread(pool->cores[tid].cpu_id);

    int local_gen = 0;
    for (;;) {
        pthread_mutex_lock(&pool->lock);
        while (!pool->shutdown && pool->generation == local_gen) {
            pthread_cond_wait(&pool->cond_start, &pool->lock);
        }
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->lock);
            break;
        }
        local_gen = pool->generation;
        ParallelFn fn = pool->fn;
        void *ctx = pool->ctx;
        int total_rows = pool->total_rows;
        pthread_mutex_unlock(&pool->lock);

        int rs = 0, re = 0;
        compute_weighted_slice(pool, tid, total_rows, &rs, &re);
        if (rs < re) {
            fn(ctx, rs, re, tid);
        }

        pthread_mutex_lock(&pool->lock);
        pool->active_workers--;
        if (pool->active_workers == 0) {
            pthread_cond_signal(&pool->cond_done);
        }
        pthread_mutex_unlock(&pool->lock);
    }
    return NULL;
}

static void pool_init(ThreadPool *pool, int requested_threads) {
    memset(pool, 0, sizeof(*pool));
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online < 1) online = 1;
    if (online > MAX_THREADS) online = MAX_THREADS;

    CoreSpec probed[MAX_THREADS];
    for (int i = 0; i < (int)online; i++) {
        probed[i].cpu_id = i;
        probed[i].max_khz = read_cpu_max_khz(i);
        probed[i].weight = 1;
    }
    qsort(probed, (size_t)online, sizeof(CoreSpec), cmp_core_desc);

    /* Identify big cores (Cortex-A75 @ ~2.0GHz) vs LITTLE (Cortex-A55 @ ~1.7GHz) */
    long top_khz = probed[0].max_khz;
    for (int i = 0; i < (int)online; i++) {
        probed[i].weight = (probed[i].max_khz >= (top_khz * 92) / 100) ? 2 : 1;
    }

    int n = requested_threads > 0 ? requested_threads : (int)online;
    if (n > (int)online) n = (int)online;
    if (n < 1) n = 1;

    pool->num_threads = n;
    pool->total_weight = 0;
    for (int i = 0; i < n; i++) {
        pool->cores[i] = probed[i];
        pool->total_weight += probed[i].weight;
    }

#if defined(__aarch64__) && defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    pool->has_asimddp = (hwcap & HWCAP_ASIMDDP) != 0;
#else
    pool->has_asimddp = false;
#endif

    pthread_mutex_init(&pool->lock, NULL);
    pthread_cond_init(&pool->cond_start, NULL);
    pthread_cond_init(&pool->cond_done, NULL);

    /* Pin main thread (tid=0) to fastest Cortex-A75 core */
    pin_current_thread(pool->cores[0].cpu_id);

    for (int t = 1; t < n; t++) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        wa->pool = pool;
        wa->tid = t;
        pthread_create(&pool->workers[t], NULL, worker_loop, wa);
    }
}

static void pool_run(ThreadPool *pool, ParallelFn fn, void *ctx, int total_rows) {
    if (pool->num_threads <= 1 || total_rows < 32) {
        fn(ctx, 0, total_rows, 0);
        return;
    }

    pthread_mutex_lock(&pool->lock);
    pool->fn = fn;
    pool->ctx = ctx;
    pool->total_rows = total_rows;
    pool->active_workers = pool->num_threads - 1;
    pool->generation++;
    pthread_cond_broadcast(&pool->cond_start);
    pthread_mutex_unlock(&pool->lock);

    int rs = 0, re = 0;
    compute_weighted_slice(pool, 0, total_rows, &rs, &re);
    if (rs < re) {
        fn(ctx, rs, re, 0);
    }

    pthread_mutex_lock(&pool->lock);
    while (pool->active_workers > 0) {
        pthread_cond_wait(&pool->cond_done, &pool->lock);
    }
    pthread_mutex_unlock(&pool->lock);
}

static void pool_destroy(ThreadPool *pool) {
    pthread_mutex_lock(&pool->lock);
    pool->shutdown = true;
    pool->generation++;
    pthread_cond_broadcast(&pool->cond_start);
    pthread_mutex_unlock(&pool->lock);

    for (int t = 1; t < pool->num_threads; t++) {
        pthread_join(pool->workers[t], NULL);
    }
    pthread_mutex_destroy(&pool->lock);
    pthread_cond_destroy(&pool->cond_start);
    pthread_cond_destroy(&pool->cond_done);
}

/* -------------------------------------------------------------------------- */
/* Quantization & Hand-Tuned ARMv8.2-A NEON Kernels                           */
/* -------------------------------------------------------------------------- */

static void quantize_row_q8_0(const float * restrict x, BlockQ8_0 * restrict y, int n) {
    const int nb = n / QK4_0;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * QK4_0;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < QK4_0; i += 4) {
            float32x4_t v = vabsq_f32(vld1q_f32(xb + i));
            vmax = vmaxq_f32(vmax, v);
        }
        float amax = vmaxvq_f32(vmax);
#else
        float amax = 0.0f;
        for (int i = 0; i < QK4_0; i++) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
#endif
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
        y[b].d = d;
#if defined(__aarch64__)
        float32x4_t vid = vdupq_n_f32(id);
        for (int i = 0; i < QK4_0; i += 4) {
            float32x4_t vf = vmulq_f32(vld1q_f32(xb + i), vid);
            int32x4_t vi = vcvtnq_s32_f32(vf);
            y[b].qs[i + 0] = (int8_t)vgetq_lane_s32(vi, 0);
            y[b].qs[i + 1] = (int8_t)vgetq_lane_s32(vi, 1);
            y[b].qs[i + 2] = (int8_t)vgetq_lane_s32(vi, 2);
            y[b].qs[i + 3] = (int8_t)vgetq_lane_s32(vi, 3);
        }
#else
        for (int i = 0; i < QK4_0; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[b].qs[i] = (int8_t)v;
        }
#endif
    }
}

/*
 * Q4_0 x Q8_0 block dot product:
 *   weight layout inside BlockQ4_0:
 *     qs[j] low nibble  (0..15) -> weight index j       (signed = nibble - 8)
 *     qs[j] high nibble (0..15) -> weight index j + 16  (signed = nibble - 8)
 */
static inline float vec_dot_q4_0_q8_0(int n,
                                      const BlockQ4_0 * restrict w,
                                      const BlockQ8_0 * restrict x) {
    const int nb = n / QK4_0;
    float sumf = 0.0f;

#if defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  off_8   = vdupq_n_s8(8);

    if (g_pool.has_asimddp) {
        /* Fast path if Cortex-A75/A55 revision includes ASIMDDP (SDOT) */
        for (int i = 0; i < nb; i++) {
            const uint8x16_t qx = vld1q_u8(w[i].qs);
            const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx, mask_lo)), off_8);
            const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx, 4)), off_8);
            const int8x16_t y0 = vld1q_s8(x[i].qs);
            const int8x16_t y1 = vld1q_s8(x[i].qs + 16);

            int32x4_t acc = vdupq_n_s32(0);
            /* Inline asm for sdot v0.4s, v1.16b, v2.16b so we compile without -march=+dotprod */
            __asm__ volatile(
                ".arch_extension dotprod\n\t"
                "sdot %0.4s, %1.16b, %2.16b\n\t"
                "sdot %0.4s, %3.16b, %4.16b\n\t"
                ".arch_extension nodotprod\n\t"
                : "+w"(acc)
                : "w"(q0), "w"(y0), "w"(q1), "w"(y1));
            int32_t sumi = vaddvq_s32(acc);
            sumf += (float)sumi * fp16_to_fp32(w[i].d) * x[i].d;
        }
        return sumf;
    }

    /* Universal ARMv8.2-A NEON path (zero SIGILL on MT6769 Cortex-A75 r0p2) */
    for (int i = 0; i < nb; i++) {
        __builtin_prefetch(&w[i + 4], 0, 0);
        const uint8x16_t qx = vld1q_u8(w[i].qs);
        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx, mask_lo)), off_8);
        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx, 4)), off_8);

        const int8x16_t y0 = vld1q_s8(x[i].qs);
        const int8x16_t y1 = vld1q_s8(x[i].qs + 16);

        int16x8_t p0 = vmull_s8(vget_low_s8(q0), vget_low_s8(y0));
        p0 = vmlal_s8(p0, vget_high_s8(q0), vget_high_s8(y0));

        int16x8_t p1 = vmull_s8(vget_low_s8(q1), vget_low_s8(y1));
        p1 = vmlal_s8(p1, vget_high_s8(q1), vget_high_s8(y1));

        int32x4_t acc = vpaddlq_s16(p0);
        acc = vpadalq_s16(acc, p1);
        int32_t sumi = vaddvq_s32(acc);

        sumf += (float)sumi * fp16_to_fp32(w[i].d) * x[i].d;
    }
#else
    for (int i = 0; i < nb; i++) {
        int32_t sumi = 0;
        const uint8_t *qs = w[i].qs;
        const int8_t  *ys = x[i].qs;
        for (int j = 0; j < 16; j++) {
            int8_t w0 = (int8_t)((qs[j] & 0x0Fu) - 8);
            int8_t w1 = (int8_t)((qs[j] >> 4) - 8);
            sumi += (int32_t)w0 * (int32_t)ys[j];
            sumi += (int32_t)w1 * (int32_t)ys[j + 16];
        }
        sumf += (float)sumi * fp16_to_fp32(w[i].d) * x[i].d;
    }
#endif
    return sumf;
}

typedef struct {
    float           *out;
    const BlockQ4_0 *w;
    const BlockQ8_0 *x_q8;
    int              in_dim;
    int              blocks_per_row;
} MatVecJob;

static void matvec_worker(void *vctx, int row_start, int row_end, int tid) {
    (void)tid;
    MatVecJob *j = (MatVecJob *)vctx;
    const int bpr = j->blocks_per_row;
    const int in_dim = j->in_dim;

    /* Process 2 rows at a time to reuse Q8_0 activations in L1 cache */
    int r = row_start;
    for (; r + 1 < row_end; r += 2) {
        const BlockQ4_0 *w0 = j->w + (size_t)r * (size_t)bpr;
        const BlockQ4_0 *w1 = w0 + bpr;
        j->out[r]     = vec_dot_q4_0_q8_0(in_dim, w0, j->x_q8);
        j->out[r + 1] = vec_dot_q4_0_q8_0(in_dim, w1, j->x_q8);
    }
    for (; r < row_end; r++) {
        j->out[r] = vec_dot_q4_0_q8_0(in_dim, j->w + (size_t)r * (size_t)bpr, j->x_q8);
    }
}

static void linear_q4_0(float * restrict out,
                        const BlockQ4_0 * restrict w,
                        const BlockQ8_0 * restrict x_q8,
                        int out_dim, int in_dim) {
    MatVecJob job = {
        .out = out,
        .w = w,
        .x_q8 = x_q8,
        .in_dim = in_dim,
        .blocks_per_row = in_dim / QK4_0
    };
    pool_run(&g_pool, matvec_worker, &job, out_dim);
}

/* Fused SwiGLU gate+up matvec: computes out[r] = silu(dot(w1[r], x)) * dot(w3[r], x) */
typedef struct {
    float           *out;
    const BlockQ4_0 *w1;
    const BlockQ4_0 *w3;
    const BlockQ8_0 *x_q8;
    int              in_dim;
    int              blocks_per_row;
} SwiGLUJob;

static inline float siluf(float x) {
    return x / (1.0f + expf(-x));
}

static void swiglu_worker(void *vctx, int row_start, int row_end, int tid) {
    (void)tid;
    SwiGLUJob *j = (SwiGLUJob *)vctx;
    const int bpr = j->blocks_per_row;
    const int in_dim = j->in_dim;
    for (int r = row_start; r < row_end; r++) {
        const size_t off = (size_t)r * (size_t)bpr;
        float g = vec_dot_q4_0_q8_0(in_dim, j->w1 + off, j->x_q8);
        float u = vec_dot_q4_0_q8_0(in_dim, j->w3 + off, j->x_q8);
        j->out[r] = siluf(g) * u;
    }
}

static void rmsnorm_f32(float *out,
                        const float *x,
                        const float * restrict weight,
                        int n, float eps) {
#if defined(__aarch64__)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vsum = vfmaq_f32(vsum, vx, vx);
    }
    float ss = vaddvq_f32(vsum);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
#else
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
#endif
}

/* -------------------------------------------------------------------------- */
/* Model Weights & Runtime State                                              */
/* -------------------------------------------------------------------------- */

typedef struct {
    LayerType type;
    float    *operator_norm; /* [2048] */
    float    *ffn_norm;      /* [2048] */

    /* ShortConv weights (valid if type == LAYER_CONV) */
    BlockQ4_0 *conv_in_proj;  /* [6144, 2048] -> Q4_0 */
    float     *conv_weight;   /* [2048, 7] -> F32 depthwise kernel */
    BlockQ4_0 *conv_out_proj; /* [2048, 2048] -> Q4_0 */

    /* Attention weights (valid if SLIDING_ATTN or FULL_ATTN) */
    BlockQ4_0 *q_proj;        /* [2048, 2048] */
    BlockQ4_0 *k_proj;        /* [512, 2048] */
    BlockQ4_0 *v_proj;        /* [512, 2048] */
    BlockQ4_0 *gate_proj;     /* [16, 2048] (per-head sigmoid output gate) */
    BlockQ4_0 *o_proj;        /* [2048, 2048] */
    float     *q_layernorm;   /* [128] */
    float     *k_layernorm;   /* [128] */

    /* SwiGLU FFN (all 24 layers) */
    BlockQ4_0 *w1;            /* [7680, 2048] */
    BlockQ4_0 *w3;            /* [7680, 2048] */
    BlockQ4_0 *w2;            /* [2048, 7680] */
} Lfm3LayerWeights;

typedef struct {
    char **tokens;
    float *scores;
    int    vocab_size;
    /* Sorted index for greedy longest/BPE merge lookup */
    int   *sorted_ids;
} Tokenizer;

typedef struct {
    Lfm3Header hdr;
    int        fd;
    void      *mmap_base;
    size_t     mmap_size;

    BlockQ4_0 *embed_tokens;    /* [vocab_size, hidden_size] (tied with lm_head) */
    float     *embedding_norm;  /* [hidden_size] */
    Lfm3LayerWeights layers[LFM3_NUM_LAYERS];

    /* Runtime state */
    int        max_seq_len;     /* for full_attention layers */
    float     *conv_states[LFM3_NUM_LAYERS]; /* [7, 2048] ring buffer per conv layer */
    int        conv_pos[LFM3_NUM_LAYERS];

    uint16_t  *k_cache[LFM3_NUM_LAYERS]; /* FP16 [cap, 512] */
    uint16_t  *v_cache[LFM3_NUM_LAYERS]; /* FP16 [cap, 512] */
    int        kv_cap[LFM3_NUM_LAYERS];  /* 256 for SWA, max_seq_len for FULL */

    /* Pre-computed RoPE cos/sin tables */
    float     *rope_cos_swa;  /* [max_seq_len, 64] (128/2) */
    float     *rope_sin_swa;
    float     *rope_cos_full; /* [max_seq_len, 32] (64/2, partial_rotary_factor=0.5) */
    float     *rope_sin_full;

    /* Scratch activation buffers (zero malloc during token loop) */
    float     *x;
    float     *xb;
    BlockQ8_0 *xb_q8;
    float     *conv_buf;      /* [6144] */
    float     *q_buf;         /* [2048] */
    float     *k_buf;         /* [512] */
    float     *v_buf;         /* [512] */
    float     *gate_buf;      /* [16] */
    float     *attn_out;      /* [2048] */
    float     *attn_scores;   /* [max_seq_len] */
    float     *ffn_hb;        /* [7680] */
    BlockQ8_0 *ffn_hb_q8;     /* [7680 / 32] */
    float     *logits;        /* [128000] */

    Tokenizer  tok;
    bool       is_synthetic;
} Lfm3Engine;

/* -------------------------------------------------------------------------- */
/* RoPE & Attention Helpers                                                   */
/* -------------------------------------------------------------------------- */

static void init_rope_tables(Lfm3Engine *e) {
    const int max_pos = e->max_seq_len;
    const int half_swa = LFM3_SWA_ROTARY_DIM / 2;   /* 64 */
    const int half_full = LFM3_FULL_ROTARY_DIM / 2; /* 32 */

    e->rope_cos_swa  = (float *)aligned_alloc64((size_t)max_pos * half_swa * sizeof(float));
    e->rope_sin_swa  = (float *)aligned_alloc64((size_t)max_pos * half_swa * sizeof(float));
    e->rope_cos_full = (float *)aligned_alloc64((size_t)max_pos * half_full * sizeof(float));
    e->rope_sin_full = (float *)aligned_alloc64((size_t)max_pos * half_full * sizeof(float));

    for (int pos = 0; pos < max_pos; pos++) {
        for (int i = 0; i < half_swa; i++) {
            float freq = 1.0f / powf(e->hdr.rope_theta_swa, (float)(2 * i) / (float)LFM3_SWA_ROTARY_DIM);
            float ang = (float)pos * freq;
            e->rope_cos_swa[pos * half_swa + i] = cosf(ang);
            e->rope_sin_swa[pos * half_swa + i] = sinf(ang);
        }
        for (int i = 0; i < half_full; i++) {
            float freq = 1.0f / powf(e->hdr.rope_theta_full, (float)(2 * i) / (float)LFM3_FULL_ROTARY_DIM);
            float ang = (float)pos * freq;
            e->rope_cos_full[pos * half_full + i] = cosf(ang);
            e->rope_sin_full[pos * half_full + i] = sinf(ang);
        }
    }
}

static inline void apply_rope_head(float * restrict vec, int rotary_dim,
                                   const float * restrict cos_t,
                                   const float * restrict sin_t) {
    /* Hugging Face NeoX-style split-half RoPE: (x[i], x[i + rotary_dim/2]) */
    const int half = rotary_dim / 2;
    for (int i = 0; i < half; i++) {
        float x0 = vec[i];
        float x1 = vec[i + half];
        float c = cos_t[i];
        float s = sin_t[i];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

/* -------------------------------------------------------------------------- */
/* Layer Execution: ShortConv, Attention, SwiGLU                              */
/* -------------------------------------------------------------------------- */

static void run_short_conv(Lfm3Engine *e, int l) {
    const Lfm3LayerWeights *lw = &e->layers[l];
    const int H = LFM3_HIDDEN_SIZE;
    const int L = LFM3_CONV_L_CACHE;

    rmsnorm_f32(e->xb, e->x, lw->operator_norm, H, e->hdr.norm_eps);
    quantize_row_q8_0(e->xb, e->xb_q8, H);

    /* in_proj: [6144, 2048] -> chunked as B [0..2047], C [2048..4095], x' [4096..6143] */
    linear_q4_0(e->conv_buf, lw->conv_in_proj, e->xb_q8, 3 * H, H);

    const float *B_gate = e->conv_buf;
    const float *C_gate = e->conv_buf + H;
    const float *x_in   = e->conv_buf + 2 * H;

    /* Circular buffer slot for this timestep */
    int slot = e->conv_pos[l];
    float *ring = e->conv_states[l];
    float *cur_slot = ring + (size_t)slot * (size_t)H;

#if defined(__aarch64__)
    for (int i = 0; i < H; i += 4) {
        float32x4_t vb = vld1q_f32(B_gate + i);
        float32x4_t vx = vld1q_f32(x_in + i);
        vst1q_f32(cur_slot + i, vmulq_f32(vb, vx));
    }
#else
    for (int i = 0; i < H; i++) {
        cur_slot[i] = B_gate[i] * x_in[i];
    }
#endif

    /* Depthwise causal Conv1D over last L=7 slots; conv_weight is [H, L] or [L, H] -> packed [L, H] */
    memset(e->xb, 0, (size_t)H * sizeof(float));
    for (int k = 0; k < L; k++) {
        /* k = 0 is oldest (slot + 1) % L, k = L-1 is newest (slot) */
        int idx = (slot + 1 + k) % L;
        const float *src = ring + (size_t)idx * (size_t)H;
        const float *w_k = lw->conv_weight + (size_t)k * (size_t)H;
#if defined(__aarch64__)
        for (int i = 0; i < H; i += 4) {
            float32x4_t acc = vld1q_f32(e->xb + i);
            float32x4_t vs  = vld1q_f32(src + i);
            float32x4_t vw  = vld1q_f32(w_k + i);
            vst1q_f32(e->xb + i, vfmaq_f32(acc, vs, vw));
        }
#else
        for (int i = 0; i < H; i++) {
            e->xb[i] += src[i] * w_k[i];
        }
#endif
    }

    e->conv_pos[l] = (slot + 1) % L;

    /* Output gate: y = C_gate * conv_out */
#if defined(__aarch64__)
    for (int i = 0; i < H; i += 4) {
        float32x4_t vc = vld1q_f32(C_gate + i);
        float32x4_t vy = vld1q_f32(e->xb + i);
        vst1q_f32(e->xb + i, vmulq_f32(vc, vy));
    }
#else
    for (int i = 0; i < H; i++) {
        e->xb[i] *= C_gate[i];
    }
#endif

    quantize_row_q8_0(e->xb, e->xb_q8, H);
    linear_q4_0(e->attn_out, lw->conv_out_proj, e->xb_q8, H, H);

    /* Residual add */
    for (int i = 0; i < H; i++) e->x[i] += e->attn_out[i];
}

static void run_attention(Lfm3Engine *e, int l, int pos) {
    const Lfm3LayerWeights *lw = &e->layers[l];
    const int H = LFM3_HIDDEN_SIZE;
    const int n_heads = LFM3_NUM_HEADS;
    const int n_kv = LFM3_NUM_KV_HEADS;
    const int hd = LFM3_HEAD_DIM;
    const int gqa_mul = n_heads / n_kv;
    const bool is_swa = (lw->type == LAYER_SLIDING_ATTN);

    rmsnorm_f32(e->xb, e->x, lw->operator_norm, H, e->hdr.norm_eps);
    quantize_row_q8_0(e->xb, e->xb_q8, H);

    linear_q4_0(e->q_buf,    lw->q_proj,    e->xb_q8, H,          H);
    linear_q4_0(e->k_buf,    lw->k_proj,    e->xb_q8, LFM3_KV_DIM, H);
    linear_q4_0(e->v_buf,    lw->v_proj,    e->xb_q8, LFM3_KV_DIM, H);
    linear_q4_0(e->gate_buf, lw->gate_proj, e->xb_q8, n_heads,    H);

    const int rotary_dim = is_swa ? LFM3_SWA_ROTARY_DIM : LFM3_FULL_ROTARY_DIM;
    const int half_r = rotary_dim / 2;
    const float *cos_t = (is_swa ? e->rope_cos_swa : e->rope_cos_full) + (size_t)pos * half_r;
    const float *sin_t = (is_swa ? e->rope_sin_swa : e->rope_sin_full) + (size_t)pos * half_r;

    /* Per-head QK RMSNorm + RoPE */
    for (int h = 0; h < n_heads; h++) {
        float *qh = e->q_buf + h * hd;
        rmsnorm_f32(qh, qh, lw->q_layernorm, hd, e->hdr.norm_eps);
        apply_rope_head(qh, rotary_dim, cos_t, sin_t);
    }
    for (int kvh = 0; kvh < n_kv; kvh++) {
        float *kh = e->k_buf + kvh * hd;
        rmsnorm_f32(kh, kh, lw->k_layernorm, hd, e->hdr.norm_eps);
        apply_rope_head(kh, rotary_dim, cos_t, sin_t);
    }

    /* Store K, V into FP16 cache (ring buffer for SWA, linear for FULL) */
    const int cap = e->kv_cap[l];
    const int cache_idx = is_swa ? (pos % cap) : pos;
    uint16_t *k_dst = e->k_cache[l] + (size_t)cache_idx * LFM3_KV_DIM;
    uint16_t *v_dst = e->v_cache[l] + (size_t)cache_idx * LFM3_KV_DIM;
    for (int i = 0; i < LFM3_KV_DIM; i++) {
        k_dst[i] = fp32_to_fp16(e->k_buf[i]);
        v_dst[i] = fp32_to_fp16(e->v_buf[i]);
    }

    const int start_pos = (is_swa && pos >= LFM3_SWA_WINDOW) ? (pos - LFM3_SWA_WINDOW + 1) : 0;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);

    /* Attention across 16 query heads */
    for (int h = 0; h < n_heads; h++) {
        const float *qh = e->q_buf + h * hd;
        const int kvh = h / gqa_mul;
        float *out_h = e->attn_out + h * hd;
        float *scores = e->attn_scores;

        float max_s = -1e30f;
        for (int t = start_pos; t <= pos; t++) {
            const int ti = is_swa ? (t % cap) : t;
            const uint16_t *kt = e->k_cache[l] + (size_t)ti * LFM3_KV_DIM + kvh * hd;
            float dot = 0.0f;
            for (int d = 0; d < hd; d++) {
                dot += qh[d] * fp16_to_fp32(kt[d]);
            }
            float s = dot * inv_sqrt_hd;
            scores[t - start_pos] = s;
            if (s > max_s) max_s = s;
        }

        const int len = pos - start_pos + 1;
        float sum_exp = 0.0f;
        for (int i = 0; i < len; i++) {
            float p = expf(scores[i] - max_s);
            scores[i] = p;
            sum_exp += p;
        }
        const float inv_sum = 1.0f / sum_exp;

        /* Per-head sigmoid output gate folded into normalization */
        const float gate = 1.0f / (1.0f + expf(-e->gate_buf[h]));
        const float scale = inv_sum * gate;

        memset(out_h, 0, (size_t)hd * sizeof(float));
        for (int i = 0; i < len; i++) {
            const int t = start_pos + i;
            const int ti = is_swa ? (t % cap) : t;
            const uint16_t *vt = e->v_cache[l] + (size_t)ti * LFM3_KV_DIM + kvh * hd;
            const float w = scores[i] * scale;
            for (int d = 0; d < hd; d++) {
                out_h[d] += w * fp16_to_fp32(vt[d]);
            }
        }
    }

    quantize_row_q8_0(e->attn_out, e->xb_q8, H);
    linear_q4_0(e->xb, lw->o_proj, e->xb_q8, H, H);
    for (int i = 0; i < H; i++) e->x[i] += e->xb[i];
}

static void run_ffn(Lfm3Engine *e, int l) {
    const Lfm3LayerWeights *lw = &e->layers[l];
    const int H = LFM3_HIDDEN_SIZE;
    const int I = LFM3_INTER_SIZE;

    rmsnorm_f32(e->xb, e->x, lw->ffn_norm, H, e->hdr.norm_eps);
    quantize_row_q8_0(e->xb, e->xb_q8, H);

    SwiGLUJob sjob = {
        .out = e->ffn_hb,
        .w1 = lw->w1,
        .w3 = lw->w3,
        .x_q8 = e->xb_q8,
        .in_dim = H,
        .blocks_per_row = H / QK4_0
    };
    pool_run(&g_pool, swiglu_worker, &sjob, I);

    quantize_row_q8_0(e->ffn_hb, e->ffn_hb_q8, I);
    linear_q4_0(e->xb, lw->w2, e->ffn_hb_q8, H, I);

    for (int i = 0; i < H; i++) e->x[i] += e->xb[i];
}

/* -------------------------------------------------------------------------- */
/* Full Forward Step & LM Head                                                */
/* -------------------------------------------------------------------------- */

static void dequant_row_q4_0(float * restrict dst, const BlockQ4_0 * restrict src, int n) {
    const int nb = n / QK4_0;
    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32(src[b].d);
        for (int j = 0; j < 16; j++) {
            uint8_t byte = src[b].qs[j];
            dst[b * QK4_0 + j]      = (float)((int)(byte & 0x0Fu) - 8) * d;
            dst[b * QK4_0 + j + 16] = (float)((int)(byte >> 4) - 8) * d;
        }
    }
}

static float *forward_token(Lfm3Engine *e, int token, int pos, bool compute_logits) {
    const int H = LFM3_HIDDEN_SIZE;
    const int bpr = H / QK4_0;
    if (token < 0 || token >= (int)e->hdr.vocab_size) token = 0;
    if (pos >= e->max_seq_len) pos = e->max_seq_len - 1;

    dequant_row_q4_0(e->x, e->embed_tokens + (size_t)token * (size_t)bpr, H);

    for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
        if (e->layers[l].type == LAYER_CONV) {
            run_short_conv(e, l);
        } else {
            run_attention(e, l, pos);
        }
        run_ffn(e, l);
    }

    if (!compute_logits) return NULL;

    rmsnorm_f32(e->xb, e->x, e->embedding_norm, H, e->hdr.norm_eps);
    quantize_row_q8_0(e->xb, e->xb_q8, H);
    linear_q4_0(e->logits, e->embed_tokens, e->xb_q8, (int)e->hdr.vocab_size, H);
    return e->logits;
}

/* -------------------------------------------------------------------------- */
/* Engine Allocation, Mmap Loader, and Synthetic Self-Test                    */
/* -------------------------------------------------------------------------- */

static void alloc_runtime_buffers(Lfm3Engine *e, int max_seq_len) {
    e->max_seq_len = max_seq_len;
    init_rope_tables(e);

    for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
        e->layers[l].type = LFM3_LAYER_SCHEDULE[l];
        if (e->layers[l].type == LAYER_CONV) {
            e->conv_states[l] = (float *)aligned_alloc64((size_t)LFM3_CONV_L_CACHE * LFM3_HIDDEN_SIZE * sizeof(float));
            e->conv_pos[l] = 0;
        } else {
            int cap = (e->layers[l].type == LAYER_SLIDING_ATTN) ? LFM3_SWA_WINDOW : max_seq_len;
            e->kv_cap[l] = cap;
            e->k_cache[l] = (uint16_t *)aligned_alloc64((size_t)cap * LFM3_KV_DIM * sizeof(uint16_t));
            e->v_cache[l] = (uint16_t *)aligned_alloc64((size_t)cap * LFM3_KV_DIM * sizeof(uint16_t));
        }
    }

    e->x          = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
    e->xb         = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
    e->xb_q8      = (BlockQ8_0 *)aligned_alloc64((LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ8_0));
    e->conv_buf   = (float *)aligned_alloc64(3 * LFM3_HIDDEN_SIZE * sizeof(float));
    e->q_buf      = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
    e->k_buf      = (float *)aligned_alloc64(LFM3_KV_DIM * sizeof(float));
    e->v_buf      = (float *)aligned_alloc64(LFM3_KV_DIM * sizeof(float));
    e->gate_buf   = (float *)aligned_alloc64(LFM3_NUM_HEADS * sizeof(float));
    e->attn_out   = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
    e->attn_scores= (float *)aligned_alloc64((size_t)max_seq_len * sizeof(float));
    e->ffn_hb     = (float *)aligned_alloc64(LFM3_INTER_SIZE * sizeof(float));
    e->ffn_hb_q8  = (BlockQ8_0 *)aligned_alloc64((LFM3_INTER_SIZE / QK4_0) * sizeof(BlockQ8_0));
    e->logits     = (float *)aligned_alloc64(LFM3_VOCAB_SIZE * sizeof(float));
}

static uint8_t *advance_q4(uint8_t *p, BlockQ4_0 **dst, int out_dim, int in_dim) {
    *dst = (BlockQ4_0 *)p;
    size_t bytes = (size_t)out_dim * (size_t)(in_dim / QK4_0) * sizeof(BlockQ4_0);
    bytes = (bytes + 63u) & ~((size_t)63u);
    return p + bytes;
}

static uint8_t *advance_f32(uint8_t *p, float **dst, size_t count) {
    *dst = (float *)p;
    size_t bytes = count * sizeof(float);
    bytes = (bytes + 63u) & ~((size_t)63u);
    return p + bytes;
}

static void load_tokenizer_from_blob(Tokenizer *tok, const uint8_t *blob, uint32_t vocab_size) {
    tok->vocab_size = (int)vocab_size;
    tok->tokens = (char **)calloc(vocab_size, sizeof(char *));
    tok->scores = (float *)calloc(vocab_size, sizeof(float));
    const uint8_t *p = blob;
    for (uint32_t i = 0; i < vocab_size; i++) {
        float sc;
        uint16_t len;
        memcpy(&sc, p, 4); p += 4;
        memcpy(&len, p, 2); p += 2;
        tok->scores[i] = sc;
        tok->tokens[i] = (char *)malloc((size_t)len + 1);
        memcpy(tok->tokens[i], p, len);
        tok->tokens[i][len] = '\0';
        p += len;
    }
}

static int engine_load_fd(Lfm3Engine *e, int fd, int max_seq_len) {
    memset(e, 0, sizeof(*e));
    e->fd = fd;
    if (e->fd < 0) {
        return -1;
    }
    struct stat st;
    if (fstat(e->fd, &st) != 0) {
        close(e->fd);
        e->fd = -1;
        return -1;
    }
    e->mmap_size = (size_t)st.st_size;
    e->mmap_base = mmap(NULL, e->mmap_size, PROT_READ, MAP_SHARED, e->fd, 0);
    if (e->mmap_base == MAP_FAILED) {
        fprintf(stderr, "error: mmap failed: %s\n", strerror(errno));
        close(e->fd);
        return -1;
    }
#if defined(__linux__)
    madvise(e->mmap_base, e->mmap_size, MADV_WILLNEED);
#endif

    memcpy(&e->hdr, e->mmap_base, sizeof(Lfm3Header));
    if (e->hdr.magic != LFM3_MAGIC || e->hdr.version != LFM3_VERSION) {
        fprintf(stderr, "error: invalid .lfm3 header magic/version\n");
        return -1;
    }
    if (e->hdr.hidden_size != LFM3_HIDDEN_SIZE ||
        e->hdr.num_layers != LFM3_NUM_LAYERS ||
        e->hdr.intermediate_size != LFM3_INTER_SIZE) {
        fprintf(stderr, "error: tensor geometry mismatch (expected LFM3-1.7B)\n");
        return -1;
    }

    alloc_runtime_buffers(e, max_seq_len);

    uint64_t tok_off = ((uint64_t)e->hdr.tok_table_offset_hi << 32) | e->hdr.tok_table_offset_lo;
    load_tokenizer_from_blob(&e->tok, (const uint8_t *)e->mmap_base + tok_off, e->hdr.vocab_size);

    uint64_t w_off = ((uint64_t)e->hdr.weights_offset_hi << 32) | e->hdr.weights_offset_lo;
    uint8_t *p = (uint8_t *)e->mmap_base + w_off;

    p = advance_q4(p, &e->embed_tokens, (int)e->hdr.vocab_size, LFM3_HIDDEN_SIZE);
    p = advance_f32(p, &e->embedding_norm, LFM3_HIDDEN_SIZE);

    for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
        Lfm3LayerWeights *lw = &e->layers[l];
        p = advance_f32(p, &lw->operator_norm, LFM3_HIDDEN_SIZE);
        if (lw->type == LAYER_CONV) {
            p = advance_q4(p,  &lw->conv_in_proj,  3 * LFM3_HIDDEN_SIZE, LFM3_HIDDEN_SIZE);
            p = advance_f32(p, &lw->conv_weight,   (size_t)LFM3_CONV_L_CACHE * LFM3_HIDDEN_SIZE);
            p = advance_q4(p,  &lw->conv_out_proj, LFM3_HIDDEN_SIZE, LFM3_HIDDEN_SIZE);
        } else {
            p = advance_q4(p,  &lw->q_proj,      LFM3_HIDDEN_SIZE, LFM3_HIDDEN_SIZE);
            p = advance_q4(p,  &lw->k_proj,      LFM3_KV_DIM,      LFM3_HIDDEN_SIZE);
            p = advance_q4(p,  &lw->v_proj,      LFM3_KV_DIM,      LFM3_HIDDEN_SIZE);
            p = advance_q4(p,  &lw->gate_proj,   LFM3_NUM_HEADS,   LFM3_HIDDEN_SIZE);
            p = advance_q4(p,  &lw->o_proj,      LFM3_HIDDEN_SIZE, LFM3_HIDDEN_SIZE);
            p = advance_f32(p, &lw->q_layernorm, LFM3_HEAD_DIM);
            p = advance_f32(p, &lw->k_layernorm, LFM3_HEAD_DIM);
        }
        p = advance_f32(p, &lw->ffn_norm, LFM3_HIDDEN_SIZE);
        p = advance_q4(p,  &lw->w1,       LFM3_INTER_SIZE,  LFM3_HIDDEN_SIZE);
        p = advance_q4(p,  &lw->w3,       LFM3_INTER_SIZE,  LFM3_HIDDEN_SIZE);
        p = advance_q4(p,  &lw->w2,       LFM3_HIDDEN_SIZE, LFM3_INTER_SIZE);
    }

    (void)p;
    return 0;
}

#ifndef LFM3_LIB
static int engine_load_file(Lfm3Engine *e, const char *path, int max_seq_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open '%s': %s\n", path, strerror(errno));
        return -1;
    }
    return engine_load_fd(e, fd, max_seq_len);
}

/* Synthetic benchmark / smoke test without needing external weights on disk */
static void engine_init_synthetic(Lfm3Engine *e, int max_seq_len) {
    memset(e, 0, sizeof(*e));
    e->is_synthetic = true;
    e->hdr.magic = LFM3_MAGIC;
    e->hdr.version = LFM3_VERSION;
    e->hdr.vocab_size = LFM3_VOCAB_SIZE;
    e->hdr.hidden_size = LFM3_HIDDEN_SIZE;
    e->hdr.intermediate_size = LFM3_INTER_SIZE;
    e->hdr.num_layers = LFM3_NUM_LAYERS;
    e->hdr.num_heads = LFM3_NUM_HEADS;
    e->hdr.num_kv_heads = LFM3_NUM_KV_HEADS;
    e->hdr.head_dim = LFM3_HEAD_DIM;
    e->hdr.conv_l_cache = LFM3_CONV_L_CACHE;
    e->hdr.swa_window = LFM3_SWA_WINDOW;
    e->hdr.norm_eps = LFM3_NORM_EPS;
    e->hdr.rope_theta_swa = LFM3_ROPE_THETA_SWA;
    e->hdr.rope_theta_full = LFM3_ROPE_THETA_FULL;
    e->hdr.full_partial_rotary = 0.5f;

    alloc_runtime_buffers(e, max_seq_len);

    /* Allocate real full-size Q4_0 buffers in RAM so benchmark exercises exact 1.7B working set */
    size_t embed_blocks = (size_t)LFM3_VOCAB_SIZE * (LFM3_HIDDEN_SIZE / QK4_0);
    e->embed_tokens = (BlockQ4_0 *)aligned_alloc64(embed_blocks * sizeof(BlockQ4_0));
    e->embedding_norm = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
    for (int i = 0; i < LFM3_HIDDEN_SIZE; i++) e->embedding_norm[i] = 1.0f;

    uint16_t one_h = fp32_to_fp16(0.02f);
    for (size_t b = 0; b < 4096; b++) {
        e->embed_tokens[b].d = one_h;
        e->embed_tokens[b].qs[0] = 0x97u;
    }

    for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
        Lfm3LayerWeights *lw = &e->layers[l];
        lw->operator_norm = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
        lw->ffn_norm = (float *)aligned_alloc64(LFM3_HIDDEN_SIZE * sizeof(float));
        for (int i = 0; i < LFM3_HIDDEN_SIZE; i++) {
            lw->operator_norm[i] = 1.0f;
            lw->ffn_norm[i] = 1.0f;
        }
        if (lw->type == LAYER_CONV) {
            lw->conv_in_proj  = (BlockQ4_0 *)aligned_alloc64((size_t)(3 * LFM3_HIDDEN_SIZE) * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->conv_weight   = (float *)aligned_alloc64((size_t)LFM3_CONV_L_CACHE * LFM3_HIDDEN_SIZE * sizeof(float));
            lw->conv_out_proj = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_HIDDEN_SIZE * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->conv_in_proj[0].d = one_h;
            lw->conv_out_proj[0].d = one_h;
            for (int i = 0; i < LFM3_HIDDEN_SIZE; i++) lw->conv_weight[(LFM3_CONV_L_CACHE - 1) * LFM3_HIDDEN_SIZE + i] = 0.25f;
        } else {
            lw->q_proj      = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_HIDDEN_SIZE * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->k_proj      = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_KV_DIM * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->v_proj      = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_KV_DIM * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->gate_proj   = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_NUM_HEADS * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->o_proj      = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_HIDDEN_SIZE * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
            lw->q_layernorm = (float *)aligned_alloc64(LFM3_HEAD_DIM * sizeof(float));
            lw->k_layernorm = (float *)aligned_alloc64(LFM3_HEAD_DIM * sizeof(float));
            for (int i = 0; i < LFM3_HEAD_DIM; i++) {
                lw->q_layernorm[i] = 1.0f;
                lw->k_layernorm[i] = 1.0f;
            }
        }
        lw->w1 = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_INTER_SIZE * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
        lw->w3 = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_INTER_SIZE * (LFM3_HIDDEN_SIZE / QK4_0) * sizeof(BlockQ4_0));
        lw->w2 = (BlockQ4_0 *)aligned_alloc64((size_t)LFM3_HIDDEN_SIZE * (LFM3_INTER_SIZE / QK4_0) * sizeof(BlockQ4_0));
    }
}
#endif /* LFM3_LIB */

static void engine_free(Lfm3Engine *e) {
    if (e->is_synthetic) {
        free(e->embed_tokens);
        free(e->embedding_norm);
        for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
            Lfm3LayerWeights *lw = &e->layers[l];
            free(lw->operator_norm);
            free(lw->ffn_norm);
            if (lw->type == LAYER_CONV) {
                free(lw->conv_in_proj);
                free(lw->conv_weight);
                free(lw->conv_out_proj);
            } else {
                free(lw->q_proj);
                free(lw->k_proj);
                free(lw->v_proj);
                free(lw->gate_proj);
                free(lw->o_proj);
                free(lw->q_layernorm);
                free(lw->k_layernorm);
            }
            free(lw->w1);
            free(lw->w3);
            free(lw->w2);
        }
    } else if (e->mmap_base && e->mmap_base != MAP_FAILED) {
        munmap(e->mmap_base, e->mmap_size);
        close(e->fd);
    }

    for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
        free(e->conv_states[l]);
        free(e->k_cache[l]);
        free(e->v_cache[l]);
    }
    free(e->rope_cos_swa);
    free(e->rope_sin_swa);
    free(e->rope_cos_full);
    free(e->rope_sin_full);
    free(e->x);
    free(e->xb);
    free(e->xb_q8);
    free(e->conv_buf);
    free(e->q_buf);
    free(e->k_buf);
    free(e->v_buf);
    free(e->gate_buf);
    free(e->attn_out);
    free(e->attn_scores);
    free(e->ffn_hb);
    free(e->ffn_hb_q8);
    free(e->logits);

    if (e->tok.tokens) {
        for (int i = 0; i < e->tok.vocab_size; i++) free(e->tok.tokens[i]);
        free(e->tok.tokens);
        free(e->tok.scores);
    }
}

/* -------------------------------------------------------------------------- */
/* Greedy BPE Encoder & Sampler                                               */
/* -------------------------------------------------------------------------- */

static int find_token_exact(const Tokenizer *tok, const char *str, int len) {
    for (int i = 0; i < tok->vocab_size; i++) {
        const char *t = tok->tokens[i];
        if (t && (int)strlen(t) == len && memcmp(t, str, (size_t)len) == 0) {
            return i;
        }
    }
    return -1;
}

static int encode_bpe(const Tokenizer *tok, const char *text, int *out_tokens, int max_tokens) {
    int n = 0;
    const int len = (int)strlen(text);
    for (int i = 0; i < len && n < max_tokens; i++) {
        int id = find_token_exact(tok, text + i, 1);
        if (id < 0) id = 0;
        out_tokens[n++] = id;
    }

    /* Iteratively merge best-scoring adjacent pair */
    char buf[512];
    while (n >= 2) {
        float best_score = -1e30f;
        int   best_id = -1;
        int   best_idx = -1;
        for (int i = 0; i < n - 1; i++) {
            const char *a = tok->tokens[out_tokens[i]];
            const char *b = tok->tokens[out_tokens[i + 1]];
            size_t la = strlen(a), lb = strlen(b);
            if (la + lb + 1 >= sizeof(buf)) continue;
            memcpy(buf, a, la);
            memcpy(buf + la, b, lb);
            buf[la + lb] = '\0';
            int id = find_token_exact(tok, buf, (int)(la + lb));
            if (id >= 0 && tok->scores[id] > best_score) {
                best_score = tok->scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        out_tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < n - 1; i++) {
            out_tokens[i] = out_tokens[i + 1];
        }
        n--;
    }
    return n;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static inline float rand_f32(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (float)((rng_state * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

static int sample_token(float *logits, int vocab_size, float temperature, float top_p) {
    if (temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    float max_l = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > max_l) max_l = logits[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        logits[i] = expf((logits[i] - max_l) / temperature);
        sum += logits[i];
    }
    const float inv_sum = 1.0f / sum;
    for (int i = 0; i < vocab_size; i++) logits[i] *= inv_sum;

    float r = rand_f32() * (top_p > 0.0f && top_p < 1.0f ? top_p : 1.0f);
    float cdf = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        cdf += logits[i];
        if (cdf >= r) return i;
    }
    return vocab_size - 1;
}

/* -------------------------------------------------------------------------- */
/* CLI Entry Point                                                            */
/* -------------------------------------------------------------------------- */

#ifndef LFM3_LIB
static void print_hw_banner(void) {
    printf("LFM3-1.7B Bare-Metal C Engine (MediaTek Helio G81-Ultra tuned)\n");
    printf("  Threads : %d (", g_pool.num_threads);
    for (int i = 0; i < g_pool.num_threads; i++) {
        printf("cpu%d:%s%s", g_pool.cores[i].cpu_id,
               g_pool.cores[i].weight == 2 ? "A75" : "A55",
               (i + 1 < g_pool.num_threads) ? "," : "");
    }
    printf(")\n");
    printf("  SIMD    : ");
#if defined(__aarch64__)
    printf("%s\n", g_pool.has_asimddp ? "AArch64 NEON + ASIMDDP (SDOT)"
                                      : "AArch64 NEON (vmull_s8+vpadalq_s16)");
#else
    printf("Portable C11 scalar fallback\n");
#endif
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = "Explain why gated short convolutions save mobile RAM.";
    int threads = 8;
    int max_seq = 2048;
    int n_predict = 128;
    float temp = 0.6f;
    float top_p = 0.9f;
    bool bench = false;
    bool selftest = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)      model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--bench") == 0) bench = true;
        else if (strcmp(argv[i], "--selftest") == 0) selftest = true;
        else {
            fprintf(stderr,
                    "Usage: %s [-m lfm3-1.7b-q4.bin | --selftest] [-p prompt] "
                    "[-t threads] [-c ctx] [-n tokens] [--temp f] [--bench]\n",
                    argv[0]);
            return 1;
        }
    }

    pool_init(&g_pool, threads);
    print_hw_banner();

    Lfm3Engine engine;
    if (selftest) {
        printf("  Mode    : Synthetic full-size LFM3-1.7B self-test (no weights file needed)\n");
        engine_init_synthetic(&engine, max_seq);
        double t0 = now_sec();
        for (int step = 0; step < 4; step++) {
            float *lg = forward_token(&engine, step + 1, step, step == 3);
            if (step == 3 && !isfinite(lg[0])) {
                fprintf(stderr, "SELFTEST FAIL: non-finite logit\n");
                engine_free(&engine);
                pool_destroy(&g_pool);
                return 2;
            }
        }
        double dt = now_sec() - t0;
        printf("  SelfTest: PASS (4 tri-hybrid forward steps in %.2f s, %.2f tok/s)\n",
               dt, 4.0 / dt);
        engine_free(&engine);
        pool_destroy(&g_pool);
        return 0;
    }

    if (!model_path) {
        fprintf(stderr, "error: specify -m <model.lfm3> or --selftest\n");
        pool_destroy(&g_pool);
        return 1;
    }

    if (engine_load_file(&engine, model_path, max_seq) != 0) {
        pool_destroy(&g_pool);
        return 1;
    }

    if (bench) {
        const int pp = 32;
        const int tg = 16;
        double t0 = now_sec();
        for (int p = 0; p < pp; p++) forward_token(&engine, 1 + (p % 100), p, p == pp - 1);
        double t1 = now_sec();
        for (int g = 0; g < tg; g++) forward_token(&engine, 1 + g, pp + g, true);
        double t2 = now_sec();
        printf("  Bench   : prefill %.2f tok/s | decode %.2f tok/s\n",
               pp / (t1 - t0), tg / (t2 - t1));
        engine_free(&engine);
        pool_destroy(&g_pool);
        return 0;
    }

    int *prompt_tokens = (int *)malloc(4096 * sizeof(int));
    char wrapped[4096];
    snprintf(wrapped, sizeof(wrapped),
             "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
    int n_prompt = encode_bpe(&engine.tok, wrapped, prompt_tokens, 4096);
    if (n_prompt <= 0) {
        prompt_tokens[0] = (int)engine.hdr.bos_token_id;
        n_prompt = 1;
    }

    double t_prefill_0 = now_sec();
    float *logits = NULL;
    int pos = 0;
    for (int i = 0; i < n_prompt; i++) {
        logits = forward_token(&engine, prompt_tokens[i], pos++, i == n_prompt - 1);
    }
    double t_prefill_1 = now_sec();

    int next = sample_token(logits, (int)engine.hdr.vocab_size, temp, top_p);
    int generated = 0;
    double t_gen_0 = now_sec();

    while (generated < n_predict && pos < max_seq) {
        if ((uint32_t)next == engine.hdr.eos_token_id) break;
        const char *piece = engine.tok.tokens[next];
        if (strcmp(piece, "<|im_end|>") == 0) break;
        fputs(piece, stdout);
        fflush(stdout);
        generated++;

        logits = forward_token(&engine, next, pos++, true);
        next = sample_token(logits, (int)engine.hdr.vocab_size, temp, top_p);
    }
    double t_gen_1 = now_sec();
    printf("\n\n[prefill: %d tok @ %.2f tok/s | decode: %d tok @ %.2f tok/s]\n",
           n_prompt, n_prompt / (t_prefill_1 - t_prefill_0 + 1e-9),
           generated, generated / (t_gen_1 - t_gen_0 + 1e-9));

    free(prompt_tokens);
    engine_free(&engine);
    pool_destroy(&g_pool);
    return 0;
}
#endif /* LFM3_LIB */
