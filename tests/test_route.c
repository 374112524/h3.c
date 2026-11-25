/* Routing-table gate: does the Top-K router actually route the top-scoring
 * tiles, and is the route list a clean set?
 *
 *   make h3_route_test && ./h3_route_test [heads] [ratio]
 *
 * Scores are made strictly increasing in the tile index (k = e0 * tile, q = e0)
 * so the intended exact set is the LAST `budget` tiles of every row. The gate
 * reads the routing pass through h3_sparse_plan_debug_dump and checks:
 *
 *   1. counts[row] equals the number of DISTINCT entries under it (the failure
 *      mode this was written for: a row reporting 8 routes while holding 5 real
 *      ones and three stale zeros, which silently makes the sparse pass attend
 *      the wrong tiles and leaves the error insensitive to the budget),
 *   2. entries are in range and sorted,
 *   3. every row routes the whole expected set.
 */
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_sparse.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM 128

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_route.c: %s\n", message);
    exit(1);
}

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

int main(int argc, char **argv) {
    const int heads = argc > 1 ? atoi(argv[1]) : 4;
    const float ratio = argc > 2 ? (float)atof(argv[2]) : 0.25f;

    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) die(error[0] ? error : "no Metal context");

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
    const size_t tokens = layout.seq_len;
    const size_t tiles = (tokens + 63) / 64;
    const size_t count = tokens * (size_t)heads * DIM;
    const uint32_t budget = (uint32_t)ceil((double)ratio * (double)tiles);
    fprintf(stderr, "tokens %zu tiles %zu heads %d ratio %.2f budget %u\n",
            tokens, tiles, heads, ratio, budget);
    if (budget + 12 >= tiles) die("pick a smaller ratio: no room for a tail");

    uint16_t *host_q = malloc(count * sizeof(*host_q));
    uint16_t *host_k = malloc(count * sizeof(*host_k));
    uint16_t *host_v = malloc(count * sizeof(*host_v));
    if (!host_q || !host_k || !host_v) die("out of memory");
    /* One-hot in dim 0, magnitude rising with the tile index, so the pooled
     * score is monotone in t and the top-`budget` tiles are the last ones. */
    for (size_t h = 0; h < (size_t)heads; h++)
        for (size_t t = 0; t < tokens; t++)
            for (size_t d = 0; d < DIM; d++) {
                const size_t at = (h * tokens + t) * DIM + d;
                const float tile = (float)(t / 64);
                host_q[at] = to_bf16(d == 0 ? 1.0f : 0.0f);
                host_k[at] = to_bf16(d == 0 ? 0.01f * (tile + 1.0f) : 0.0f);
                host_v[at] = to_bf16(d == 0 ? tile + 1.0f : 0.0f);
            }

    h3_gpu_tensor *q = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *k = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *v = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *out = h3_gpu_tensor_new_bf16(gpu, count);
    if (!q || !k || !v || !out) die("cannot allocate tensors");
    if (!h3_gpu_tensor_write_bf16(q, host_q, count) ||
        !h3_gpu_tensor_write_bf16(k, host_k, count) ||
        !h3_gpu_tensor_write_bf16(v, host_v, count))
        die("cannot upload inputs");
    free(host_q);
    free(host_k);
    free(host_v);

    h3_sparse_plan *plan = h3_sparse_plan_new(gpu, &layout, heads, 1.3f, error,
                                              sizeof(error));
    if (!plan) die(error[0] ? error : "no sparse plan");
    h3_sparse_plan_set_head_major(plan, 1);
    h3_sparse_plan_set_topk(plan, ratio);
    if (!h3_gpu_begin(gpu)) die("cannot begin");
    if (!h3_sparse_attention(plan, out, q, k, v, NULL, error, sizeof(error)))
        die(error[0] ? error : "sparse attention");
    if (!h3_gpu_submit(gpu)) die("cannot submit");

    const char *dir = getenv("H3_ROUTE_DUMP");
    if (!dir) dir = "/tmp/h3_route_dump";
    char path[1024];
    snprintf(path, sizeof(path), "%s/routes.bin", dir);
    /* The dump takes a FILE path, not a directory. */
    if (!h3_sparse_plan_debug_dump(plan, path))
        die("route dump failed");
    FILE *file = fopen(path, "rb");
    if (!file) die("cannot reopen the route dump");
    const size_t rows = (size_t)heads * tiles;
    uint16_t *routes = malloc(rows * tiles * sizeof(*routes));
    float *counts = malloc(rows * sizeof(*counts));
    if (!routes || !counts) die("out of memory");
    if (fread(routes, sizeof(*routes), rows * tiles, file) != rows * tiles)
        die("short route read");
    if (fread(counts, sizeof(*counts), rows, file) != rows)
        die("short count read");
    fclose(file);

    size_t bad_counts = 0, bad_sets = 0, missing = 0, unordered = 0;
    for (size_t row = 0; row < rows; row++) {
        const uint32_t q_tile = (uint32_t)(row % tiles);
        const uint32_t reported = (uint32_t)llround((double)counts[row]);
        if (reported > tiles) {
            fprintf(stderr, "FAIL row %zu: count %u > tiles %zu\n", row,
                    reported, tiles);
            return 1;
        }
        unsigned char *seen = calloc(tiles, 1);
        if (!seen) die("out of memory");
        uint32_t distinct = 0;
        int previous = -1;
        for (uint32_t i = 0; i < reported; i++) {
            const uint32_t t = routes[row * tiles + i];
            if (t >= tiles) {
                fprintf(stderr, "FAIL row %zu: entry %u >= tiles %zu\n", row, t,
                        tiles);
                return 1;
            }
            if ((int)t <= previous) unordered++;
            previous = (int)t;
            if (!seen[t]++) distinct++;
        }
        if (distinct != reported) {
            if (bad_counts < 5)
                fprintf(stderr, "row %zu (head %zu tile %u): count %u but only "
                                "%u distinct entries\n", row, row / tiles,
                        q_tile, reported, distinct);
            bad_counts++;
        }
        /* The router must keep every one of the `budget` best tiles; the always
         * exact neighbours and sinks can only add to that set. */
        /* A dense query row (the sink prefix) routes every tile on purpose. */
        const int dense_row = reported >= tiles;
        const uint32_t first = (uint32_t)(tiles - budget);
        uint32_t want = 0;
        for (uint32_t t = first; t < tiles; t++)
            if (!seen[t]) want++;
        if (!dense_row && want && reported + want <= tiles) {
            if (missing < 5)
                fprintf(stderr, "row %zu (head %zu tile %u): %u of the top %u "
                                "tiles are not routed (count %u)\n", row,
                        row / tiles, q_tile, want, budget, reported);
            missing++;
        }
        if (!dense_row && bad_sets < 5 && distinct > budget + 12)
            fprintf(stderr, "row %zu: %u routes for a budget of %u\n", row,
                    distinct, budget);
        bad_sets += !dense_row && distinct > budget + 12;
        free(seen);
    }

    printf("rows %zu tiles %zu budget %u: %zu rows with a count/dedup mismatch, "
           "%zu rows missing top tiles, %zu rows with unsorted entries, "
           "%zu rows over budget+12\n", rows, tiles, budget, bad_counts, missing,
           unordered, bad_sets);
    if (bad_counts || missing || unordered || bad_sets) {
        fprintf(stderr, "FAIL tests/test_route.c: routing table is not a "
                        "top-%u set\n", budget);
        return 1;
    }
    printf("PASS tests/test_route.c: routes are a clean top-%u set on %zu rows\n",
           budget, rows);
    (void)v;
    (void)out;
    return 0;
}
