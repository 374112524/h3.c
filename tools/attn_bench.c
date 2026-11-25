/* Isolated timing for the Sol-Attn attention kernel.
 *
 * h3_gpu_submit drains the whole command queue, so the stage split in
 * h3_sparse_attention attributes every earlier queued block to the stage that
 * happens to flush first — the pool looked like 0.53 s a call when it actually
 * runs in 3 ms. This drives h3_gpu_sparse_attention_simdmat_bf16 alone with a
 * synthetic routing table, so the only work measured is the kernel's.
 *
 * The routing ratio is a parameter, which separates the kernel's fixed cost
 * (Q load, output write, launch) from its per-tile cost — the thing to know
 * before deciding whether the K/V traffic or the tile loop is the ceiling.
 *
 * Usage: attn_bench [shader] [tokens] [heads] [ratio] [iterations]
 */
#include "h3_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *shader = argc > 1 ? argv[1] : "h3_shaders.metal";
    const uint32_t tokens = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 10)
                                     : 17328;
    const uint32_t heads = argc > 3 ? (uint32_t)strtoul(argv[3], NULL, 10) : 56;
    const double ratio = argc > 4 ? atof(argv[4]) : 0.4;
    const int iterations = argc > 5 ? atoi(argv[5]) : 10;
    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create(shader, error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "attn_bench: gpu init failed: %s\n", error);
        return 1;
    }
    const uint32_t tiles = (tokens + H3_SPARSE_BLOCK - 1) / H3_SPARSE_BLOCK;
    const size_t elements = (size_t)tokens * heads * H3_SPARSE_HEAD;
    const size_t table = (size_t)heads * tiles;
    const uint32_t routed = (uint32_t)(ratio * (double)tiles);

    uint16_t *route_bits = calloc(table * tiles, sizeof(*route_bits));
    float *count_values = calloc(table, sizeof(*count_values));
    float *tail_values = calloc(table * (H3_SPARSE_HEAD + 2),
                                sizeof(*tail_values));
    float *mean_values = calloc((size_t)heads * H3_SPARSE_HEAD,
                                sizeof(*mean_values));
    if (!route_bits || !count_values || !tail_values || !mean_values) {
        fprintf(stderr, "attn_bench: host allocation failed\n");
        return 1;
    }
    /* A spread of tiles per row, so the routed set is not one contiguous run
     * (which would let the cache hide the reads). */
    for (size_t row = 0; row < table; row++) {
        count_values[row] = (float)routed;
        for (uint32_t entry = 0; entry < routed; entry++)
            route_bits[row * tiles + entry] =
                (uint16_t)(((uint64_t)entry * 37 + row * 11) % tiles);
    }

    h3_gpu_tensor *query = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *key = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *value = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *output = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *routes =
        h3_gpu_tensor_from_bf16(gpu, route_bits, table * tiles);
    h3_gpu_tensor *counts = h3_gpu_tensor_from_f32(gpu, count_values, table);
    h3_gpu_tensor *tails = h3_gpu_tensor_from_f32(
        gpu, tail_values, table * (H3_SPARSE_HEAD + 2));
    h3_gpu_tensor *key_mean = h3_gpu_tensor_from_f32(
        gpu, mean_values, (size_t)heads * H3_SPARSE_HEAD);
    free(route_bits);
    free(count_values);
    free(tail_values);
    free(mean_values);
    if (!query || !key || !value || !output || !routes || !counts || !tails ||
        !key_mean) {
        fprintf(stderr, "attn_bench: device allocation failed: %s\n",
                h3_gpu_error(gpu));
        return 1;
    }
    h3_sparse_args args;
    memset(&args, 0, sizeof(args));
    args.tokens = tokens;
    args.heads = heads;
    args.tiles = tiles;
    args.tau = 1.3f;
    args.log2_scale = (float)(1.4426950408889634 / sqrt((double)H3_SPARSE_HEAD));
    args.head_major = 0;

    const int warmup = 2;
    for (int i = 0; i < warmup; i++) {
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_sparse_attention_simdmat_bf16(
                gpu, output, query, key, value, routes, counts, tails,
                key_mean, NULL, key_mean, key_mean, counts, NULL, NULL, NULL, &args) ||
            !h3_gpu_submit(gpu)) {
            fprintf(stderr, "attn_bench: warmup failed: %s\n",
                    h3_gpu_error(gpu));
            return 1;
        }
    }
    const double start = now_seconds();
    for (int i = 0; i < iterations; i++) {
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_sparse_attention_simdmat_bf16(
                gpu, output, query, key, value, routes, counts, tails,
                key_mean, NULL, key_mean, key_mean, counts, NULL, NULL, NULL, &args) ||
            !h3_gpu_submit(gpu)) {
            fprintf(stderr, "attn_bench: timed run failed: %s\n",
                    h3_gpu_error(gpu));
            return 1;
        }
    }
    const double elapsed = now_seconds() - start;
    /* Every routed tile is read by each of the eight SIMD groups; that
     * redundant traffic is what the kernel-level number has to explain. */
    const double k_bytes = (double)table * routed * H3_SPARSE_BLOCK *
                           H3_SPARSE_HEAD * 2.0;
    const double dedup = k_bytes * 2.0 / (elapsed / iterations) / 1e9;
    const double redundant = k_bytes * 16.0 / (elapsed / iterations) / 1e9;
    printf("attn tokens=%u heads=%u tiles=%u routed=%u (%.0f%%): "
           "%.4f s/call  K+V dedup %.0f GB/s, at 8x reuse %.0f GB/s\n",
           tokens, heads, tiles, routed, 100.0 * ratio, elapsed / iterations,
           dedup, redundant);
    h3_gpu_tensor_free(query);
    h3_gpu_tensor_free(key);
    h3_gpu_tensor_free(value);
    h3_gpu_tensor_free(output);
    h3_gpu_tensor_free(routes);
    h3_gpu_tensor_free(counts);
    h3_gpu_tensor_free(tails);
    h3_gpu_tensor_free(key_mean);
    h3_gpu_free(gpu);
    return 0;
}
