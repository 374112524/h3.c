/* Large-canvas Sol-Attn gate: compares the sparse kernel against the engine's
 * dense SDPA at the real DiT dimensions (56 heads, 22k tokens). No reference
 * file: the question here is whether the port's routing still approximates
 * dense attention once heads and tiles reach production sizes.
 *
 *   make h3_sparse_big_test && ./h3_sparse_big_test [tokens] [heads] [tau] [head_major]
 *
 * head_major=0 (default): q/k/v are row-major [token,head,dim] for both paths.
 * head_major=1: the same logical q/k/v are laid out head-major
 * [head,token,dim] for the sparse path and row-major for the dense reference,
 * exercising the kernel's index remap against the production QKV layout.
 */
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_sparse.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

#define DIM 128

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_sparse_big.c: %s\n", message);
    exit(1);
}

static uint64_t state = 0x9e3779b97f4a7c15ull;
static float random_value(void) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((double)(state >> 33) / (double)(UINT64_C(1) << 31) - 1.0);
}
static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
static float from_bf16(uint16_t bits) {
    uint32_t value = (uint32_t)bits << 16;
    float result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

int main(int argc, char **argv) {
    size_t tokens = argc > 1 ? strtoul(argv[1], NULL, 10) : 22290;
    int heads = argc > 2 ? atoi(argv[2]) : 56;
    float tau = argc > 3 ? (float)atof(argv[3]) : 1.3f;
    int head_major = argc > 4 ? atoi(argv[4]) : 0;
    size_t count = tokens * (size_t)heads * DIM;
    fprintf(stderr, "tokens %zu heads %d tau %.2f head_major %d elements %zu\n",
            tokens, heads, tau, head_major, count);

    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) die(error[0] ? error : "no Metal context");

    uint16_t *host_q = malloc(count * sizeof(*host_q));
    uint16_t *host_k = malloc(count * sizeof(*host_k));
    uint16_t *host_v = malloc(count * sizeof(*host_v));
    uint16_t *host_dq = malloc(count * sizeof(*host_dq));
    uint16_t *host_dk = malloc(count * sizeof(*host_dk));
    uint16_t *host_dv = malloc(count * sizeof(*host_dv));
    uint16_t *sparse_out = malloc(count * sizeof(*sparse_out));
    uint16_t *dense_out = malloc(count * sizeof(*dense_out));
    if (!host_q || !host_k || !host_v || !host_dq || !host_dk || !host_dv ||
        !sparse_out || !dense_out)
        die("out of memory");
    /* H3_BIG_STRUCTURED=1: head h's queries attend key tile h almost
     * exclusively (one-hot dim h, 16x magnitude on that tile), and V encodes
     * the tile index. Random data hides cross-head Q/K mix-ups because the
     * pooled tail carries ~95% of the softmax mass; this pattern makes the
     * exact part dominate, so any head-offset bug shows up as a huge per-head
     * diff. Output head h should be ~(h+1)/tiles. */
    const int structured = getenv("H3_BIG_STRUCTURED") != NULL;
    const size_t tiles_n = (tokens + 63) / 64;
    for (size_t h = 0; h < (size_t)heads; h++) {
        for (size_t t = 0; t < tokens; t++) {
            for (size_t d = 0; d < DIM; d++) {
                /* One logical value per (head, token, dim). */
                uint16_t q, k, v;
                if (structured) {
                    const size_t tile = t / 64;
                    const int hot = (int)(h % DIM);
                    q = to_bf16(d == (size_t)hot ? 8.0f : 0.0f);
                    k = to_bf16(d == (size_t)hot
                                    ? (tile == h % tiles_n ? 16.0f : 0.1f)
                                    : 0.0f);
                    v = to_bf16((float)(tile + 1) / (float)tiles_n);
                } else {
                    q = to_bf16(random_value());
                    k = to_bf16(random_value());
                    v = to_bf16(random_value());
                }
                size_t hm = (h * tokens + t) * DIM + d;  /* [head,token,dim] */
                size_t rm = (t * (size_t)heads + h) * DIM + d; /* [token,head,dim] */
                if (head_major) {
                    host_q[hm] = q; host_k[hm] = k; host_v[hm] = v;
                    host_dq[rm] = q; host_dk[rm] = k; host_dv[rm] = v;
                } else {
                    host_q[rm] = q; host_k[rm] = k; host_v[rm] = v;
                }
            }
        }
    }
    h3_gpu_tensor *q = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *k = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *v = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *dq = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *dk = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *dv = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *so = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *do_ = h3_gpu_tensor_new_bf16(gpu, count);
    if (!q || !k || !v || !dq || !dk || !dv || !so || !do_)
        die("cannot allocate tensors");
    if (!h3_gpu_tensor_write_bf16(q, host_q, count) ||
        !h3_gpu_tensor_write_bf16(k, host_k, count) ||
        !h3_gpu_tensor_write_bf16(v, host_v, count))
        die("cannot upload sparse inputs");
    if (head_major &&
        (!h3_gpu_tensor_write_bf16(dq, host_dq, count) ||
         !h3_gpu_tensor_write_bf16(dk, host_dk, count) ||
         !h3_gpu_tensor_write_bf16(dv, host_dv, count)))
        die("cannot upload dense inputs");

    /* Layout with segment boundaries matched to the target canvas: text 64,
     * audio 25 rows, video fills the rest. The exact split only affects the
     * sink rows, but it must be realistic. */
    h3_layout_spec spec = {
        .text_len = 64,
        .latent_t = 22,
        .latent_h = 48,
        .latent_w = 84,
        .audio_t = 25,
        .frame_count = 73,
        .keyframes = NULL,
        .keyframe_count = 0,
        .references = NULL,
        .reference_count = 0,
    };
    h3_layout layout;
    if (!h3_layout_build(&spec, &layout, error, sizeof(error)))
        die(error[0] ? error : "cannot build layout");
    fprintf(stderr, "layout tokens %zu (case %zu)\n", layout.seq_len, tokens);
    if (layout.seq_len != tokens)
        die("layout token count does not match the requested canvas");

    h3_sparse_plan *plan = h3_sparse_plan_new(gpu, &layout, heads, tau, error,
                                              sizeof(error));
    if (!plan) die(error[0] ? error : "no sparse plan");
    h3_sparse_plan_set_head_major(plan, head_major);
    const char *stage_env = getenv("H3_ATTN_STAGE_BENCH");
    if (stage_env) {
        /* Time each stage kernel in isolation (own command buffer + submit)
         * so the pool/center/route fixed overhead is separated from attention.
         * Buffers mirror h3_sparse_plan_new's allocation. */
        int reps = atoi(stage_env);
        if (reps < 1) reps = 20;
        const h3_sparse_args *a = h3_sparse_plan_args(plan);
        const size_t rows = (size_t)a->tiles * a->heads;
        h3_gpu_tensor *pq = h3_gpu_tensor_new_f32(gpu, rows * DIM);
        h3_gpu_tensor *pk = h3_gpu_tensor_new_f32(gpu, rows * DIM);
        h3_gpu_tensor *pv = h3_gpu_tensor_new_f32(gpu, rows * DIM);
        h3_gpu_tensor *km = h3_gpu_tensor_new_f32(gpu, (size_t)heads * DIM);
        h3_gpu_tensor *kv = h3_gpu_tensor_new_f32(gpu, (size_t)heads * DIM);
        h3_gpu_tensor *rt = h3_gpu_tensor_new_bf16(gpu, rows * a->tiles);
        h3_gpu_tensor *ct = h3_gpu_tensor_new_f32(gpu, rows);
        h3_gpu_tensor *tl = h3_gpu_tensor_new_f32(gpu, rows * (DIM + 2));
        if (!pq || !pk || !pv || !km || !kv || !rt || !ct || !tl)
            die("cannot allocate stage buffers");
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
#define TIME_STAGE(label, call) do { \
            for (int w = 0; w < 3; w++) { \
                if (!h3_gpu_begin(gpu)) die("stage begin"); \
                if (!(call)) die("stage " label); \
                if (!h3_gpu_submit(gpu)) die("stage submit"); \
            } \
            uint64_t t0 = mach_absolute_time(); \
            for (int i = 0; i < reps; i++) { \
                if (!h3_gpu_begin(gpu)) die("stage begin"); \
                if (!(call)) die("stage " label); \
                if (!h3_gpu_submit(gpu)) die("stage submit"); \
            } \
            uint64_t t1 = mach_absolute_time(); \
            printf("STAGE %-9s %8.3f ms (%d reps)\n", label, \
                   (double)(t1 - t0) * tb.numer / tb.denom / 1e6 / reps, reps); \
        } while (0)
        TIME_STAGE("pool", h3_gpu_sparse_pool_bf16(gpu, pq, pk, pv, q, k, v, a));
        TIME_STAGE("center", h3_gpu_sparse_center_keys_f32(gpu, pk, km, kv, a));
        TIME_STAGE("route", h3_gpu_sol_route_f32(gpu, rt, ct, tl, pq, pk, pv, kv, a));
        TIME_STAGE("attn-bf16", h3_gpu_sparse_attention_simdmat_bf16(
            gpu, so, q, k, v, rt, ct, tl, km, a));
#undef TIME_STAGE
        return 0;
    }
    const char *bench_env = getenv("H3_ATTN_BENCH");
    if (bench_env) {
        int repeats = atoi(bench_env);
        if (repeats < 1) repeats = 20;
        for (int w = 0; w < 3; w++) {
            if (!h3_gpu_begin(gpu)) die("bench begin");
            if (!h3_sparse_attention(plan, so, q, k, v, error, sizeof(error)))
                die("bench attention");
            if (!h3_gpu_submit(gpu)) die("bench submit");
        }
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < repeats; i++) {
            if (!h3_gpu_begin(gpu)) die("bench begin");
            if (!h3_sparse_attention(plan, so, q, k, v, error, sizeof(error)))
                die("bench attention");
            if (!h3_gpu_submit(gpu)) die("bench submit");
        }
        uint64_t t1 = mach_absolute_time();
        double ms = (double)(t1 - t0) * tb.numer / tb.denom / 1e6 / repeats;
        printf("ATTN_BENCH bf16 tokens %zu heads %d tau %.2f hm %d: "
               "%.3f ms/attention (%d reps)\n",
               tokens, heads, tau, head_major, ms, repeats);
        return 0;
    }
    const char *dense_env = getenv("H3_DENSE_BENCH");
    if (dense_env) {
        int repeats = atoi(dense_env);
        if (repeats < 1) repeats = 20;
        const h3_gpu_tensor *dq_ = head_major ? dq : q;
        const h3_gpu_tensor *dk_ = head_major ? dk : k;
        const h3_gpu_tensor *dv_ = head_major ? dv : v;
        const float scale = 1.0f / sqrtf((float)DIM);
        for (int w = 0; w < 3; w++) {
            if (!h3_gpu_begin(gpu)) die("dense begin");
            if (!h3_gpu_sdpa_bf16(gpu, do_, dq_, dk_, dv_, (uint32_t)tokens,
                                  (uint32_t)heads, DIM, scale))
                die("dense SDPA failed");
            if (!h3_gpu_submit(gpu)) die("dense submit");
        }
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < repeats; i++) {
            if (!h3_gpu_begin(gpu)) die("dense begin");
            if (!h3_gpu_sdpa_bf16(gpu, do_, dq_, dk_, dv_, (uint32_t)tokens,
                                  (uint32_t)heads, DIM, scale))
                die("dense SDPA failed");
            if (!h3_gpu_submit(gpu)) die("dense submit");
        }
        uint64_t t1 = mach_absolute_time();
        double ms = (double)(t1 - t0) * tb.numer / tb.denom / 1e6 / repeats;
        printf("DENSE_BENCH tokens %zu heads %d hm %d: %.3f ms/sdpa (%d reps)\n",
               tokens, heads, head_major, ms, repeats);
        return 0;
    }
    if (!h3_gpu_begin(gpu)) die("cannot begin command buffer");
    if (!h3_sparse_attention(plan, so, q, k, v, error, sizeof(error)))
        die(error[0] ? error : "sparse attention failed");
    const h3_gpu_tensor *dense_q = head_major ? dq : q;
    const h3_gpu_tensor *dense_k = head_major ? dk : k;
    const h3_gpu_tensor *dense_v = head_major ? dv : v;
    if (!h3_gpu_sdpa_bf16(gpu, do_, dense_q, dense_k, dense_v, (uint32_t)tokens,
                          (uint32_t)heads, DIM, 1.0f / sqrtf((float)DIM)))
        die("dense SDPA failed");
    if (!h3_gpu_submit(gpu)) die("cannot submit");
    if (!h3_gpu_tensor_read_bf16(so, sparse_out, count) ||
        !h3_gpu_tensor_read_bf16(do_, dense_out, count))
        die("cannot read outputs");
    const char *dump = getenv("BIG_DUMP");
    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (!f) die("cannot open dump");
        fwrite(sparse_out, sizeof(*sparse_out), count, f);
        fclose(f);
    }

    double difference = 0.0, magnitude = 0.0, worst = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < count; i++) {
        double a = from_bf16(sparse_out[i]);
        double b = from_bf16(dense_out[i]);
        double delta = fabs(a - b);
        difference += delta;
        magnitude += b * b;
        if (delta > worst) worst = delta;
        if (delta > 0.1) bad++;
    }
    double rms = sqrt(magnitude / (double)count);
    fprintf(stderr, "dense rms %.5f | mean |sparse - dense| %.6f | "
                    "worst %.6f | >0.1: %zu/%zu\n",
            rms, difference / (double)count, worst, bad, count);
    if (structured) {
        /* Per-head breakdown: a head-offset bug reads head 0's Q/K for every
         * head, so heads 1+ diverge while head 0 stays clean. */
        for (size_t h = 0; h < (size_t)heads; h++) {
            double head_diff = 0.0, head_worst = 0.0;
            for (size_t t = 0; t < tokens; t++) {
                for (size_t d = 0; d < DIM; d++) {
                    size_t i = (t * (size_t)heads + h) * DIM + d;
                    double delta = fabs(from_bf16(sparse_out[i]) -
                                        from_bf16(dense_out[i]));
                    head_diff += delta;
                    if (delta > head_worst) head_worst = delta;
                }
            }
            fprintf(stderr, "head %2zu: mean %.6f worst %.6f (expect ~%.4f)\n",
                    h, head_diff / (double)(tokens * DIM), head_worst,
                    (double)(h % tiles_n + 1) / (double)tiles_n);
        }
    }
    double routed = 0.0;
    if (!h3_sparse_routed_fraction(plan, &routed))
        die("cannot read the routed fraction");
    fprintf(stderr, "routed fraction %.4f\n", routed);
    return 0;
}
