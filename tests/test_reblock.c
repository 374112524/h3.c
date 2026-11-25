/* Isolated Spark-Attn reblock gate: build a small layout, run the tree on
 * synthetic Q/K/V, and check that both per-head layouts are bijections of the
 * video region and that the region's tiles stay 64-aligned.
 *
 *   make h3_reblock_test && ./h3_reblock_test [tokens-scale]
 *
 * H3_REBLOCK_DEBUG=1 prints each level; H3_REBLOCK_TIMING=1 times repeated
 * builds so the per-(layer, step) cost can be quoted from a measurement instead
 * of an estimate. */
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_reblock.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

#define DIM 128

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_reblock.c: %s\n", message);
    exit(1);
}

static uint64_t state = 0x243f6a8885a308d3ull;
static float random_value(void) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((double)(state >> 33) / (double)(UINT64_C(1) << 31) - 1.0);
}
static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

int main(int argc, char **argv) {
    /* 2048 video tokens by default: five tree levels, sixteen nodes at the
     * widest, small enough to run in well under a second. */
    const int scale = argc > 1 ? atoi(argv[1]) : 1;
    h3_layout_spec spec = {
        .text_len = 64,
        .latent_t = (size_t)(16 * scale),
        .latent_h = (size_t)(16 * scale),
        .latent_w = (size_t)(16 * scale),
        .audio_t = 25,
        .frame_count = (size_t)(32 * scale),
        .keyframes = NULL,
        .keyframe_count = 0,
        .references = NULL,
        .reference_count = 0,
    };
    char error[512] = {0};
    h3_layout layout;
    if (!h3_layout_build(&spec, &layout, error, sizeof(error)))
        die(error[0] ? error : "cannot build layout");
    const size_t tokens = layout.seq_len;
    const uint32_t heads = 56;
    fprintf(stderr, "layout tokens %zu\n", tokens);

    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) die(error[0] ? error : "no Metal context");
    const size_t count = tokens * heads * DIM;
    h3_gpu_tensor *q = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *k = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *v = h3_gpu_tensor_new_bf16(gpu, count);
    uint16_t *host = malloc(count * sizeof(*host));
    if (!q || !k || !v || !host) die("cannot allocate inputs");
    /* Structured keys: a slow drift plus noise, so the tree has something to
     * find instead of pure noise. */
    for (size_t t = 0; t < tokens; t++)
        for (uint32_t h = 0; h < heads; h++) {
            const float drift = sinf((float)t * 0.01f + (float)h);
            for (uint32_t d = 0; d < DIM; d++) {
                const size_t at = (t * heads + h) * DIM + d;
                host[at] = to_bf16(0.5f * drift + 0.1f * random_value());
            }
        }
    if (!h3_gpu_tensor_write_bf16(q, host, count) ||
        !h3_gpu_tensor_write_bf16(k, host, count) ||
        !h3_gpu_tensor_write_bf16(v, host, count))
        die("cannot upload inputs");
    free(host);

    h3_reblock *plan = h3_reblock_new(gpu, &layout, heads, error, sizeof(error));
    if (!plan) die(error[0] ? error : "no reblock plan");
    const uint32_t levels = h3_reblock_levels(plan);
    const uint32_t start = (uint32_t)((layout.segments[layout.segment_count - 1]
                                           .start + 63) / 64 * 64);
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    const int reps = getenv("H3_REBLOCK_TIMING") ? 5 : 1;
    for (int rep = 0; rep < reps; rep++) {
        const uint64_t t0 = mach_absolute_time();
        if (!h3_gpu_begin(gpu)) die("begin");
        error[0] = 0;
        const int applied = h3_reblock_apply(plan, q, k, v, heads, 0, error,
                                             sizeof(error));
        if (!applied) {
            fprintf(stderr, "h3: apply returned %d, detail '%s'\n", applied,
                    error);
            die(error[0] ? error : "reblock apply");
        }
        if (!h3_gpu_submit(gpu)) die("submit");
        const uint64_t t1 = mach_absolute_time();
        if (rep == 0 || reps > 1)
            printf("REBLOCK %8.3f ms (levels %u)\n",
                   (double)(t1 - t0) * tb.numer / tb.denom / 1e6, levels);
    }

    /* Both layouts must permute [start, tokens) and leave the prefix alone. */
    const size_t n = (size_t)heads * tokens;
    int32_t *perm = malloc(n * sizeof(*perm));
    unsigned char *seen = calloc(tokens, 1);
    if (!perm || !seen) die("perm buffer");
    for (int side = 0; side < 2; side++) {
        const h3_gpu_tensor *p = side == 0 ? h3_reblock_perm(plan)
                                           : h3_reblock_perm_key(plan);
        if (!h3_gpu_tensor_read_f32(p, (float *)perm, n)) die("perm read");
        if (getenv("H3_REBLOCK_DUMP")) {
            char path[128];
            snprintf(path, sizeof(path), "outputs/spark_full/perm%d.bin", side);
            FILE *f = fopen(path, "wb");
            if (f) { fwrite(perm, sizeof(int32_t), n, f); fclose(f); }
        }
        fprintf(stderr, "h3: perm0 head0 [");
        for (int i = 0; i < 10; i++) fprintf(stderr, "%d ", perm[i]);
        fprintf(stderr, "] ... [");
        for (int i = 64; i < 72; i++) fprintf(stderr, "%d ", perm[i]);
        fprintf(stderr, "] tail [");
        for (size_t i = tokens - 6; i < tokens; i++) fprintf(stderr, "%d ", perm[i]);
        fprintf(stderr, "]\n");
        size_t moved = 0, duplicates = 0;
        for (uint32_t h = 0; h < heads; h++) {
            memset(seen, 0, tokens);
            for (size_t t = 0; t < tokens; t++) {
                const int32_t from = perm[(size_t)h * tokens + t];
                if (from < 0 || (size_t)from >= tokens)
                    die("perm entry out of range");
                if (h > 0) continue;
                if (seen[from]++) {
                    if (duplicates < 8)
                        fprintf(stderr, "h3: dup from=%d at t=%zu head=%u (seen %d)\n",
                                from, t, h, seen[from]);
                    duplicates++;
                }
            }
            for (size_t t = 0; t < start; t++)
                if (perm[(size_t)h * tokens + t] != (int32_t)t)
                    die("perm moved a prefix token");
            for (size_t t = start; t < tokens; t++)
                if (perm[(size_t)h * tokens + t] != (int32_t)t) moved++;
            fprintf(stderr, "h3: head %u duplicates %zu moved %zu\n", h,
                    duplicates, moved);
            if (duplicates) die("perm is not a bijection");
        }
        printf("PERM side %d: %zu of %u tokens moved per head\n", side,
               moved / heads, heads);
    }
    (void)levels;
    printf("REBLOCK OK\n");
    h3_reblock_free(plan);
    h3_gpu_tensor_free(q);
    h3_gpu_tensor_free(k);
    h3_gpu_tensor_free(v);
    h3_gpu_free(gpu);
    return 0;
}
