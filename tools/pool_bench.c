/* Isolated timing for the Sol-Attn pool kernel.
 *
 * The full denoise run takes minutes and shares the machine with everything
 * else, so a kernel-level regression is hard to see in it. This drives
 * h3_gpu_sparse_pool_bf16 alone on tensors of the production shape and reports
 * seconds per call plus the effective read bandwidth (Q, K and V are each read
 * end to end, so the traffic is exact).
 *
 * Usage: pool_bench [shader] [tokens] [heads] [iterations]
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
    const int iterations = argc > 4 ? atoi(argv[4]) : 20;
    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create(shader, error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "pool_bench: gpu init failed: %s\n", error);
        return 1;
    }
    const uint32_t tiles = (tokens + H3_SPARSE_BLOCK - 1) / H3_SPARSE_BLOCK;
    const size_t elements = (size_t)tokens * heads * H3_SPARSE_HEAD;
    const size_t pooled = (size_t)heads * tiles * H3_SPARSE_HEAD;
    h3_gpu_tensor *query = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *key = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *value = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *pooled_query = h3_gpu_tensor_new_f32(gpu, pooled);
    h3_gpu_tensor *pooled_key = h3_gpu_tensor_new_f32(gpu, pooled);
    h3_gpu_tensor *pooled_value = h3_gpu_tensor_new_f32(gpu, pooled);
    if (!query || !key || !value || !pooled_query || !pooled_key ||
        !pooled_value) {
        fprintf(stderr, "pool_bench: allocation failed: %s\n",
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

    const int warmup = 3;
    for (int i = 0; i < warmup; i++) {
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_sparse_pool_bf16(gpu, pooled_query, pooled_key,
                                     pooled_value, query, key, value, &args) ||
            !h3_gpu_submit(gpu)) {
            fprintf(stderr, "pool_bench: warmup failed: %s\n",
                    h3_gpu_error(gpu));
            return 1;
        }
    }
    /* Timed run: begin/submit per call so the measurement is turnaround, not
     * an amortised queue. */
    const double start = now_seconds();
    for (int i = 0; i < iterations; i++) {
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_sparse_pool_bf16(gpu, pooled_query, pooled_key,
                                     pooled_value, query, key, value, &args) ||
            !h3_gpu_submit(gpu)) {
            fprintf(stderr, "pool_bench: timed run failed: %s\n",
                    h3_gpu_error(gpu));
            return 1;
        }
    }
    const double elapsed = now_seconds() - start;
    const double bytes = (double)elements * 2.0 * 3.0;
    printf("pool tokens=%u heads=%u tiles=%u groups=%u: %.4f s/call  "
           "%.2f GB/s over %d calls\n",
           tokens, heads, tiles,
           tiles * ((heads + 15) / 16), elapsed / iterations,
           bytes * iterations / elapsed / 1e9, iterations);
    h3_gpu_tensor_free(query);
    h3_gpu_tensor_free(key);
    h3_gpu_tensor_free(value);
    h3_gpu_tensor_free(pooled_query);
    h3_gpu_tensor_free(pooled_key);
    h3_gpu_tensor_free(pooled_value);
    h3_gpu_free(gpu);
    return 0;
}
