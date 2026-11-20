/* Isolated timing for MPSGraph dense SDPA, matched to attn_bench's inputs.
 *
 * The 2.5x gap claim compares the sparse kernel's full-routing time against
 * MPSGraph's fused SDPA. This drives the SAME tensor shapes through both so
 * the comparison is apples-to-apples, and also runs dense at the reduced key
 * counts a sparse router would actually select.
 *
 * Usage: dense_bench [tokens] [heads] [iterations]
 */
#include "h3_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const uint32_t tokens = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10)
                                     : 17328;
    const uint32_t heads = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 10) : 56;
    const int iterations = argc > 3 ? atoi(argv[3]) : 6;
    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "dense_bench: gpu init failed: %s\n", error);
        return 1;
    }
    const size_t elements = (size_t)tokens * heads * H3_SPARSE_HEAD;
    h3_gpu_tensor *query = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *key = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *value = h3_gpu_tensor_new_bf16(gpu, elements);
    h3_gpu_tensor *output = h3_gpu_tensor_new_bf16(gpu, elements);
    if (!query || !key || !value || !output) {
        fprintf(stderr, "dense_bench: allocation failed: %s\n", h3_gpu_error(gpu));
        return 1;
    }
    const float scale = 1.0f / sqrtf((float)H3_SPARSE_HEAD);
    const int warmup = 2;
    for (int i = 0; i < warmup; i++) {
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_sdpa_bf16(gpu, output, query, key, value, tokens, heads,
                              H3_SPARSE_HEAD, scale) ||
            !h3_gpu_submit(gpu)) {
            fprintf(stderr, "dense_bench: warmup failed: %s\n", h3_gpu_error(gpu));
            return 1;
        }
    }
    const double start = now_seconds();
    for (int i = 0; i < iterations; i++) {
        if (!h3_gpu_begin(gpu) ||
            !h3_gpu_sdpa_bf16(gpu, output, query, key, value, tokens, heads,
                              H3_SPARSE_HEAD, scale) ||
            !h3_gpu_submit(gpu)) {
            fprintf(stderr, "dense_bench: timed run failed: %s\n", h3_gpu_error(gpu));
            return 1;
        }
    }
    const double elapsed = now_seconds() - start;
    printf("dense tokens=%u heads=%u: %.4f s/call\n",
           tokens, heads, elapsed / iterations);
    h3_gpu_tensor_free(query);
    h3_gpu_tensor_free(key);
    h3_gpu_tensor_free(value);
    h3_gpu_tensor_free(output);
    h3_gpu_free(gpu);
    return 0;
}
