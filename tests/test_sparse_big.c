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
#include "h3_reblock.h"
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
    /* H3_SPARSE_QKV=<dir from H3_SPARSE_DUMP_QKV>: run on real Q/K/V instead of
     * synthetic data. Random data is tail-friendly (all keys look alike), so the
     * pooled approximation is nearly exact and the test cannot see a layout
     * regression; real latents can. The dump is [token][head][dim] bf16. */
    const char *qkv_dir = getenv("H3_SPARSE_QKV");
    if (qkv_dir) {
        char meta_path[1024];
        snprintf(meta_path, sizeof(meta_path), "%s/meta.txt", qkv_dir);
        FILE *meta = fopen(meta_path, "r");
        if (!meta) die("cannot open the QKV meta");
        char key[64];
        long value = 0;
        long file_tokens = 0;
        while (fscanf(meta, "%63s %ld", key, &value) == 2)
            if (!strcmp(key, "tokens")) file_tokens = value;
        fclose(meta);
        if ((size_t)file_tokens != tokens)
            die("QKV dump token count does not match the canvas");
        const char *names[6] = {"q.bin", "k.bin", "v.bin", "q.bin", "k.bin",
                                "v.bin"};
        uint16_t *targets[6] = {host_q, host_k, host_v, host_dq, host_dk,
                                host_dv};
        for (int side = 0; side < (head_major ? 6 : 3); side++) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s", qkv_dir, names[side]);
            FILE *file = fopen(path, "rb");
            if (!file) die("cannot open a QKV dump file");
            if (fread(targets[side], sizeof(uint16_t), count, file) != count)
                die("short QKV read");
            fclose(file);
        }
        if (head_major) {
            /* Re-derive the row-major copy the dense reference needs. */
            for (size_t h = 0; h < (size_t)heads; h++)
                for (size_t t = 0; t < tokens; t++)
                    for (size_t d = 0; d < DIM; d++) {
                        const size_t hm_at = (h * tokens + t) * DIM + d;
                        const size_t rm_at = (t * (size_t)heads + h) * DIM + d;
                        host_dq[rm_at] = host_q[hm_at];
                        host_dk[rm_at] = host_k[hm_at];
                        host_dv[rm_at] = host_v[hm_at];
                    }
        }
        fprintf(stderr, "real QKV from %s (%zu tokens)\n", qkv_dir, tokens);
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
    /* A real QKV dump comes from a production canvas; pick the spec that
     * reproduces its token count (3211 = 45 + 2*15 + 7*16*28) so the plan's
     * tiles line up. Only the sink boundaries differ from that run, and they
     * are not what this comparison measures. */
    const int real_qkv = getenv("H3_SPARSE_QKV") != NULL;
    h3_layout_spec spec = {
        .text_len = real_qkv ? 45 : 64,
        .latent_t = real_qkv ? 7 : 22,
        .latent_h = real_qkv ? 32 : 48,
        .latent_w = real_qkv ? 56 : 84,
        .audio_t = real_qkv ? 15 : 25,
        .frame_count = real_qkv ? 22 : 73,
        .keyframes = NULL,
        .keyframe_count = 0,
        .references = NULL,
        .reference_count = 0,
    };
    if (!real_qkv && tokens != 22290) {
        /* Small kernel gates need only the same segment ordering, not the
         * production aspect ratio: one latent frame supplies the exact count. */
        const size_t video = tokens - spec.text_len - 2 * (size_t)spec.audio_t;
        if (video < 4) die("small canvas leaves no video rows");
        spec.latent_t = 1;
        spec.latent_h = 2;
        spec.latent_w = (int)(2 * video);
    } else if (real_qkv && tokens == 17380) {
        /* Long production replay: 58 text + 42 audio + 18*24*40 video.
         * Attention only depends on the contiguous video region and sink rows;
         * h3_layout_build halves each spatial axis, so use 48x80 here. */
        spec.text_len = 58;
        spec.audio_t = 21;
        spec.latent_t = 18;
        spec.latent_h = 48;
        spec.latent_w = 80;
    } else if (real_qkv && tokens == 17398) {
        /* Exact 56-frame production layout: 76 text + 186 audio + 17*24*42
         * video rows. Keeping the real sink boundary matters for Reblock,
         * which must leave the text/audio prefix in place. */
        spec.text_len = 76;
        spec.audio_t = 93;
        spec.latent_t = 17;
        spec.latent_h = 48;
        spec.latent_w = 84;
        spec.frame_count = 56;
    } else if (real_qkv) {
        /* Other production canvases need the same row count and segment order,
         * not the original spatial aspect ratio. One latent frame supplies the
         * exact video-row count after h3_layout_build halves both spatial axes. */
        spec.text_len = 58;
        spec.audio_t = 21;
        const size_t video = tokens - spec.text_len - 2 * (size_t)spec.audio_t;
        if (video < 4 || video > INT32_MAX / 2)
            die("real QKV canvas leaves an invalid video-row count");
        spec.latent_t = 1;
        spec.latent_h = 2;
        spec.latent_w = (int)(2 * video);
    }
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
    const char *reblock_env = getenv("H3_REBLOCK_TEST");
    if (reblock_env) {
        /* Isolated reblock check: two builds (the second reuses the buffers),
         * a full drain, and a bijection test of both per-head layouts. */
        char detail[512] = {0};
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        h3_reblock *reblock = h3_reblock_new(gpu, &layout, (uint32_t)heads,
                                             detail, sizeof(detail));
        if (!reblock) die(detail[0] ? detail : "no reblock plan");
        if (!h3_gpu_begin(gpu)) die("reblock begin");
        for (int rep = 0; rep < 2; rep++) {
            const uint64_t t0 = mach_absolute_time();
            detail[0] = 0;
            const int applied = h3_reblock_apply(reblock, q, k, v,
                                                 (uint32_t)heads, head_major,
                                                 detail, sizeof(detail));
            fprintf(stderr, "h3: reblock apply rep %d -> %d detail '%s'\n", rep,
                    applied, detail);
            if (!applied) die(detail[0] ? detail : "reblock failed");
            if (!h3_gpu_submit(gpu) || !h3_gpu_begin(gpu))
                die("reblock submit");
            const uint64_t t1 = mach_absolute_time();
            printf("REBLOCK %8.3f ms\n", (double)(t1 - t0) * tb.numer /
                   tb.denom / 1e6);
            const size_t n = (size_t)heads * layout.seq_len;
            /* The buffer holds int32 bit patterns: read the bytes, never the
             * numeric value. */
            int32_t *perm = malloc(n * sizeof(*perm));
            unsigned char *seen = calloc(layout.seq_len, 1);
            if (!perm || !seen) die("perm buffer");
            const h3_gpu_tensor *p = h3_reblock_perm(reblock);
            if (!h3_gpu_tensor_read_f32(p, (float *)perm, n)) die("perm read");
            size_t outside = 0, duplicates = 0;
            for (int h = 0; h < heads; h++) {
                memset(seen, 0, layout.seq_len);
                for (size_t t = 0; t < layout.seq_len; t++) {
                    const int from = perm[(size_t)h * layout.seq_len + t];
                    if (from < 0 || (size_t)from >= layout.seq_len)
                        die("reblock perm out of range");
                    if (seen[from]++) duplicates++;
                }
            }
            for (size_t t = 0; t < layout.seq_len; t++) {
                const int from = perm[t];
                if ((size_t)from != t) outside++;
            }
            if (getenv("H3_REBLOCK_DUMP")) {
                FILE *f = fopen("/tmp/perm_head0.bin", "wb");
                if (f) {
                    fwrite(perm, sizeof(int32_t), layout.seq_len, f);
                    fclose(f);
                }
            }
            printf("REBLOCK head0 moved %zu tokens, duplicates %zu\n", outside,
                   duplicates);
            if (duplicates) die("reblock perm is not a bijection");
            free(perm);
            free(seen);
        }
        h3_reblock_free(reblock);
        return 0;
    }
    const char *topk_env = getenv("H3_SPARSE_TOPK_TEST");
    if (topk_env) {
        char *end = NULL;
        float ratio = strtof(topk_env, &end);
        if (*end || !(ratio > 0.0f) || ratio > 1.0f)
            die("H3_SPARSE_TOPK_TEST must be in (0, 1]");
        h3_sparse_plan_set_topk(plan, ratio);
        fprintf(stderr, "topk ratio %.3f\n", ratio);
    }
    h3_sparse_plan_set_tail_query(plan, getenv("H3_SPARSE_TAIL_QUERY") != NULL);
    const char *reweight_env = getenv("H3_SPARSE_REWEIGHT_TEST");
    h3_sparse_plan_set_reweight(plan,
        reweight_env && atoi(reweight_env) > 0);
    const char *mass_env = getenv("H3_SPARSE_MASS_TEST");
    h3_sparse_plan_set_key_mass(plan,
        mass_env && strcmp(mass_env, "entropy") == 0);
    if (reweight_env && atoi(reweight_env) > 0)
        fprintf(stderr, "global-anchor reweight enabled\n");
    if (mass_env && strcmp(mass_env, "entropy") == 0)
        fprintf(stderr, "entropy key-mass enabled\n");
    const char *topk_blocks_env = getenv("H3_SPARSE_TOPK_BLOCKS");
    if (topk_blocks_env)
        h3_sparse_plan_set_topk_blocks(plan, (uint32_t)strtoul(topk_blocks_env, NULL, 10));
    const int output_head_major = getenv("H3_SPARSE_OUTPUT_HEAD_MAJOR") != NULL;
    h3_sparse_plan_set_output_head_major(plan, output_head_major);
    const char *rb_bench_env = getenv("H3_REBLOCK_BENCH");
    if (rb_bench_env) {
        /* Production-shaped timing: rebuild the two layouts and route/attend
         * inside one command buffer per step. The top-k ratio is read from
         * H3_REBLOCK_SPARSE so the 10% vs 7% swap is a single-variable A/B. */
        int reps = atoi(rb_bench_env);
        if (reps < 1) reps = 20;
        const char *ratio_env = getenv("H3_REBLOCK_SPARSE");
        float ratio = ratio_env ? (float)atof(ratio_env) : 0.1f;
        if (!(ratio > 0.0f) || ratio > 1.0f) ratio = 0.1f;
        char detail[512] = {0};
        h3_reblock *rb = h3_reblock_new(gpu, &layout, (uint32_t)heads,
                                        detail, sizeof(detail));
        if (!rb) die(detail[0] ? detail : "no reblock plan");
        h3_sparse_plan_set_reblock(plan, 1);
        h3_sparse_plan_set_topk(plan, ratio);
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        for (int rep = 0; rep < 3; rep++) {
            if (!h3_gpu_begin(gpu)) die("reblock bench begin");
            if (!h3_reblock_apply(rb, q, k, v, (uint32_t)heads, head_major,
                                  detail, sizeof(detail)))
                die(detail[0] ? detail : "reblock bench apply");
            if (!h3_sparse_attention(plan, so, h3_reblock_query(rb),
                                     h3_reblock_key(rb), h3_reblock_value(rb),
                                     h3_reblock_perm(rb), error,
                                     sizeof(error)))
                die(error[0] ? error : "reblock bench attention");
            if (!h3_gpu_submit(gpu)) die("reblock bench submit");
        }
        uint64_t t0 = mach_absolute_time();
        for (int rep = 0; rep < reps; rep++) {
            if (!h3_gpu_begin(gpu)) die("reblock bench begin");
            if (!h3_reblock_apply(rb, q, k, v, (uint32_t)heads, head_major,
                                  detail, sizeof(detail)))
                die(detail[0] ? detail : "reblock bench apply");
            if (!h3_sparse_attention(plan, so, h3_reblock_query(rb),
                                     h3_reblock_key(rb), h3_reblock_value(rb),
                                     h3_reblock_perm(rb), error,
                                     sizeof(error)))
                die(error[0] ? error : "reblock bench attention");
            if (!h3_gpu_submit(gpu)) die("reblock bench submit");
        }
        uint64_t t1 = mach_absolute_time();
        printf("REBLOCK_BENCH tokens %zu heads %d ratio %.3f: %.3f ms/step "
               "(%d reps)\n", tokens, heads, ratio,
               (double)(t1 - t0) * tb.numer / tb.denom / 1e6 / reps, reps);
        h3_reblock_free(rb);
        return 0;
    }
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
        h3_gpu_tensor *ms = h3_gpu_tensor_new_f32(gpu, rows);
        h3_gpu_tensor *tk = h3_gpu_tensor_new_bf16(gpu, rows * DIM);
        h3_gpu_tensor *tv = h3_gpu_tensor_new_bf16(gpu, rows * DIM);
        if (!pq || !pk || !pv || !km || !kv || !ms || !rt || !ct || !tl ||
            !tk || !tv)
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
        TIME_STAGE("mass", h3_gpu_sparse_key_mass_f32(gpu, ms, k, pk, a));
        TIME_STAGE("route", h3_gpu_sol_route_f32(gpu, rt, ct, tl, pq, pk, pv, kv, ms, a));
        if (a->tail_query)
            TIME_STAGE("tail-cast", h3_gpu_sparse_tail_cast_bf16(
                gpu, pk, pv, km, tk, tv, a));
        TIME_STAGE("attn-bf16", h3_gpu_sparse_attention_simdmat_bf16(
            gpu, so, q, k, v, rt, ct, tl, km, NULL,
            a->tail_query ? tk : pk, a->tail_query ? tv : pv, ms,
            NULL, NULL, NULL, a));
#undef TIME_STAGE
        return 0;
    }
    const char *bench_env = getenv("H3_ATTN_BENCH");
    if (bench_env) {
        int repeats = atoi(bench_env);
        if (repeats < 1) repeats = 20;
        for (int w = 0; w < 3; w++) {
            if (!h3_gpu_begin(gpu)) die("bench begin");
            if (!h3_sparse_attention(plan, so, q, k, v, NULL, error, sizeof(error)))
                die("bench attention");
            if (!h3_gpu_submit(gpu)) die("bench submit");
        }
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < repeats; i++) {
            if (!h3_gpu_begin(gpu)) die("bench begin");
            if (!h3_sparse_attention(plan, so, q, k, v, NULL, error, sizeof(error)))
                die("bench attention");
            if (!h3_gpu_submit(gpu)) die("bench submit");
        }
        uint64_t t1 = mach_absolute_time();
        double ms = (double)(t1 - t0) * tb.numer / tb.denom / 1e6 / repeats;
        printf("ATTN_BENCH bf16 tokens %zu heads %d tau %.2f hm %d: "
               "%.3f ms/attention (%d reps, query-tail %d, out-hm %d)\n",
               tokens, heads, tau, head_major, ms, repeats,
               getenv("H3_SPARSE_TAIL_QUERY") != NULL, output_head_major);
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
    /* H3_REBLOCK_SPARSE=<ratio>: run the same sparse path on the Spark layout
     * and compare it with dense attention on the original order. This is the
     * in-vitro version of the model run, where the answer is reproducible. */
    const char *reblock_sparse = getenv("H3_REBLOCK_SPARSE");
    const h3_gpu_tensor *sq = q, *sk = k, *sv = v, *sperm = NULL;
    if (reblock_sparse) {
        char detail[512] = {0};
        h3_reblock *rb = h3_reblock_new(gpu, &layout, (uint32_t)heads, detail,
                                        sizeof(detail));
        if (!rb) die(detail[0] ? detail : "no reblock plan");
        if (!h3_gpu_begin(gpu)) die("reblock begin");
        if (!h3_reblock_apply(rb, q, k, v, (uint32_t)heads, head_major, detail,
                              sizeof(detail)))
            die(detail[0] ? detail : "reblock apply");
        /* Production encodes the gather and the attention into ONE command
         * buffer; keep that here unless asked to split them. */
        if (!getenv("H3_REBLOCK_SPLIT")) {
            /* leave the buffer open: the attention is encoded next */
        } else if (!h3_gpu_submit(gpu)) die("reblock submit");
        h3_sparse_plan_set_reblock(plan, 1);
        h3_sparse_plan_set_topk(plan, (float)atof(reblock_sparse));
        sq = h3_reblock_query(rb);
        sk = h3_reblock_key(rb);
        sv = h3_reblock_value(rb);
        sperm = h3_reblock_perm(rb);
        fprintf(stderr, "reblocked sparse: ratio %s\n", reblock_sparse);
    }
    if (getenv("H3_REBLOCK_SPARSE") && getenv("H3_REBLOCK_SPLIT")) {
        if (!h3_gpu_begin(gpu)) die("cannot begin command buffer");
    } else if (!h3_gpu_begin(gpu) && !getenv("H3_REBLOCK_SPARSE")) {
        die("cannot begin command buffer");
    }
    if (!h3_sparse_attention(plan, so, sq, sk, sv, sperm, error, sizeof(error)))
        die(error[0] ? error : "sparse attention failed");
    const h3_gpu_tensor *dense_q = head_major ? dq : q;
    const h3_gpu_tensor *dense_k = head_major ? dk : k;
    const h3_gpu_tensor *dense_v = head_major ? dv : v;
    int head_major_sdpa = head_major && getenv("H3_HEAD_MAJOR_SDPA") != NULL;
    if (head_major_sdpa) {
        /* Exercise the production diag path: dense SDPA must read the
         * head-major Q/K/V directly and still write row-major output. */
        dense_q = q; dense_k = k; dense_v = v;
        if (!h3_gpu_sdpa_bf16_head_major_inputs(
                gpu, do_, dense_q, dense_k, dense_v, (uint32_t)tokens,
                (uint32_t)heads, DIM, 1.0f / sqrtf((float)DIM)))
            die("head-major dense SDPA failed");
    } else if (!h3_gpu_sdpa_bf16(gpu, do_, dense_q, dense_k, dense_v,
                                 (uint32_t)tokens, (uint32_t)heads, DIM,
                                 1.0f / sqrtf((float)DIM)))
        die("dense SDPA failed");
    if (!h3_gpu_submit(gpu)) die("cannot submit");
    const char *route_dump = getenv("SPARSE_DUMP_ROUTES");
    if (route_dump && !h3_sparse_plan_debug_dump(plan, route_dump))
        die("cannot dump routing buffers");
    const char *reweight_dump = getenv("REWEIGHT_DUMP");
    if (reweight_dump && !h3_sparse_plan_debug_reweight(plan, reweight_dump))
        die("cannot dump reweight summaries");
    if (reweight_dump && sperm) {
        const size_t perm_n = (size_t)heads * tokens;
        int32_t *perm = malloc(perm_n * sizeof(*perm));
        if (!perm || !h3_gpu_tensor_read_f32(sperm, (float *)perm, perm_n))
            die("cannot dump query permutation");
        FILE *f = fopen("/tmp/h3_reweight_qkv.bin", "wb");
        if (!f) die("cannot open reweight QKV dump");
        uint16_t *q16 = malloc(count * sizeof(*q16));
        uint16_t *k16 = malloc(count * sizeof(*k16));
        uint16_t *v16 = malloc(count * sizeof(*v16));
        if (!q16 || !k16 || !v16 ||
            !h3_gpu_tensor_read_bf16(sq, q16, count) ||
            !h3_gpu_tensor_read_bf16(sk, k16, count) ||
            !h3_gpu_tensor_read_bf16(sv, v16, count))
            die("cannot read reweighted QKV");
        if (fwrite(perm, sizeof(*perm), perm_n, f) != perm_n ||
            fwrite(q16, sizeof(*q16), count, f) != count ||
            fwrite(k16, sizeof(*k16), count, f) != count ||
            fwrite(v16, sizeof(*v16), count, f) != count)
            die("cannot write reweighted QKV dump");
        fclose(f);
        free(perm); free(q16); free(k16); free(v16);
    }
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
    const char *dense_dump = getenv("BIG_DENSE_DUMP");
    if (dense_dump) {
        FILE *f = fopen(dense_dump, "wb");
        if (!f) die("cannot open dense dump");
        fwrite(dense_out, sizeof(*dense_out), count, f);
        fclose(f);
    }
    double difference = 0.0, magnitude = 0.0, worst = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < count; i++) {
        const size_t h = (i / DIM) % (size_t)heads;
        const size_t t = (i / DIM) / (size_t)heads;
        const size_t d = i % DIM;
        const size_t sparse_at = output_head_major
            ? (h * tokens + t) * DIM + d : i;
        double a = from_bf16(sparse_out[sparse_at]);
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
                    size_t sparse_at = output_head_major
                        ? (h * tokens + t) * DIM + d : i;
                    double delta = fabs(from_bf16(sparse_out[sparse_at]) -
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
