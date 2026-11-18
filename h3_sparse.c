/* Sol-Attn plan and dispatch. See h3_sparse.h. */
#include "h3_sparse.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3_sparse_plan {
    h3_gpu *gpu;
    h3_sparse_args args;
    h3_gpu_tensor *pooled_query;
    h3_gpu_tensor *pooled_key;
    h3_gpu_tensor *pooled_value;
    h3_gpu_tensor *key_mean;
    h3_gpu_tensor *key_variance;
    /* Tile indices per (head, query tile): 16-bit values, so the storage is
     * allocated as BF16-sized and read as ushort by the kernel. */
    h3_gpu_tensor *routes;
    h3_gpu_tensor *counts;
    h3_gpu_tensor *tails;
};

static void sparse_fail(char *error, size_t error_size, const char *format,
                        ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

/* The first token of each segment kind, or the sequence length when absent. */
static size_t segment_start(const h3_layout *layout, h3_segment_kind kind,
                            size_t fallback) {
    if (!layout) return fallback;
    for (size_t index = 0; index < layout->segment_count; index++)
        if (layout->segments[index].kind == kind)
            return layout->segments[index].start;
    return fallback;
}

h3_sparse_plan *h3_sparse_plan_new(h3_gpu *gpu, const h3_layout *layout,
                                   uint32_t heads, float tau, char *error,
                                   size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!gpu || !layout || !heads || layout->seq_len == 0) {
        sparse_fail(error, error_size, "sparse attention needs a layout");
        return NULL;
    }
    const size_t tokens = layout->seq_len;
    const size_t tiles = (tokens + H3_SPARSE_BLOCK - 1) / H3_SPARSE_BLOCK;
    if (tiles > H3_SPARSE_MAX_TILES) {
        sparse_fail(error, error_size, "sparse attention takes up to %d tiles "
                    "of %d tokens, not %zu", H3_SPARSE_MAX_TILES,
                    H3_SPARSE_BLOCK, tiles);
        return NULL;
    }
    if (tokens > UINT32_MAX || tiles > UINT32_MAX) {
        sparse_fail(error, error_size, "the sequence is too long for sparse "
                    "attention");
        return NULL;
    }
    /* H3's conditioning: the text, condition and audio rows come first, so
     * every query attends them token by token and the audio rows themselves
     * stay dense. The video is what gets routed. */
    const size_t video_start = segment_start(layout, H3_SEG_VIDEO, tokens);
    const size_t audio_start = segment_start(layout, H3_SEG_AUDIO, video_start);
    const size_t prefix_blocks = (video_start + H3_SPARSE_BLOCK - 1) /
                                 H3_SPARSE_BLOCK;
    h3_sparse_plan *plan = calloc(1, sizeof(*plan));
    if (!plan) {
        sparse_fail(error, error_size, "out of memory planning sparse "
                    "attention");
        return NULL;
    }
    plan->gpu = gpu;
    plan->args.tokens = (uint32_t)tokens;
    plan->args.heads = heads;
    plan->args.tiles = (uint32_t)tiles;
    plan->args.sink_key_begin = 0;
    plan->args.sink_key_end = (uint32_t)prefix_blocks;
    plan->args.sink_query_begin = (uint32_t)(audio_start / H3_SPARSE_BLOCK);
    plan->args.sink_query_end = (uint32_t)prefix_blocks;
    plan->args.tau = tau;
    /* The routing decisions are a softmax over log2 scores, so the scale of
     * 1/sqrt(128) becomes one over sqrt(128) times log2(e). */
    plan->args.log2_scale = (float)(1.0 / sqrt((double)H3_SPARSE_HEAD)) *
                            1.4426950408889634f;
    /* The int8 and M5 NAX QKV paths write head-major Q/K/V. The Metal kernels
     * remap their reads through this flag, so record the layout once here and
     * keep every step consistent with it. */
    plan->args.head_major = h3_gpu_head_major_attention_inputs(gpu) ? 1u : 0u;

    const size_t rows = tiles * heads;
    const size_t pooled = rows * H3_SPARSE_HEAD;
    plan->pooled_query = h3_gpu_tensor_new_f32(gpu, pooled);
    plan->pooled_key = h3_gpu_tensor_new_f32(gpu, pooled);
    plan->pooled_value = h3_gpu_tensor_new_f32(gpu, pooled);
    plan->key_mean = h3_gpu_tensor_new_f32(gpu, (size_t)heads * H3_SPARSE_HEAD);
    plan->key_variance = h3_gpu_tensor_new_f32(gpu, (size_t)heads *
                                               H3_SPARSE_HEAD);
    /* A row routes at most every tile, so the table is rows * tiles wide even
     * though a real run routes a fraction of that. */
    plan->routes = h3_gpu_tensor_new_bf16(gpu, rows * tiles);
    plan->counts = h3_gpu_tensor_new_f32(gpu, rows);
    plan->tails = h3_gpu_tensor_new_f32(gpu, rows * (H3_SPARSE_HEAD + 2));
    if (!plan->pooled_query || !plan->pooled_key || !plan->pooled_value ||
        !plan->key_mean || !plan->key_variance || !plan->routes ||
        !plan->counts || !plan->tails) {
        h3_sparse_plan_free(plan);
        sparse_fail(error, error_size, "out of memory allocating sparse "
                    "attention buffers: %s", h3_gpu_error(gpu));
        return NULL;
    }
    return plan;
}

void h3_sparse_plan_free(h3_sparse_plan *plan) {
    if (!plan) return;
    h3_gpu_tensor_free(plan->pooled_query);
    h3_gpu_tensor_free(plan->pooled_key);
    h3_gpu_tensor_free(plan->pooled_value);
    h3_gpu_tensor_free(plan->key_mean);
    h3_gpu_tensor_free(plan->key_variance);
    h3_gpu_tensor_free(plan->routes);
    h3_gpu_tensor_free(plan->counts);
    h3_gpu_tensor_free(plan->tails);
    free(plan);
}

int h3_sparse_plan_fits(const h3_sparse_plan *plan, const h3_layout *layout,
                        uint32_t heads, float tau) {
    if (!plan || !layout) return 0;
    if (plan->args.tokens != layout->seq_len) return 0;
    if (plan->args.heads != heads) return 0;
    if (plan->args.tau != tau) return 0;
    if (plan->args.head_major !=
        (uint32_t)(h3_gpu_head_major_attention_inputs(plan->gpu) ? 1 : 0))
        return 0;
    const size_t video_start = segment_start(layout, H3_SEG_VIDEO,
                                             layout->seq_len);
    const size_t audio_start = segment_start(layout, H3_SEG_AUDIO, video_start);
    const size_t prefix_blocks = (video_start + H3_SPARSE_BLOCK - 1) /
                                 H3_SPARSE_BLOCK;
    return plan->args.sink_key_end == prefix_blocks &&
        plan->args.sink_query_begin == audio_start / H3_SPARSE_BLOCK &&
        plan->args.sink_query_end == prefix_blocks;
}

void h3_sparse_plan_set_head_major(h3_sparse_plan *plan, int head_major) {
    if (plan) plan->args.head_major = head_major ? 1u : 0u;
}

uint32_t h3_sparse_plan_tokens(const h3_sparse_plan *plan) {
    return plan ? plan->args.tokens : 0;
}

uint32_t h3_sparse_plan_tiles(const h3_sparse_plan *plan) {
    return plan ? plan->args.tiles : 0;
}

const h3_sparse_args *h3_sparse_plan_args(const h3_sparse_plan *plan) {
    return plan ? &plan->args : NULL;
}

int h3_sparse_attention(h3_sparse_plan *plan, h3_gpu_tensor *output,
                        const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                        const h3_gpu_tensor *value, char *error,
                        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!plan || !output || !query || !key || !value) {
        sparse_fail(error, error_size, "sparse attention is missing inputs");
        return 0;
    }
    h3_gpu *gpu = plan->gpu;
    const h3_sparse_args *args = &plan->args;
    if (getenv("H3_SPARSE_LAYOUT_DEBUG"))
        fprintf(stderr, "h3: SPARSE_LAYOUT head_major=%u tokens=%u heads=%u "
                        "gpu_head_major=%d\n",
                args->head_major, args->tokens, args->heads,
                h3_gpu_head_major_attention_inputs(gpu));
    if (!h3_gpu_sparse_pool_bf16(gpu, plan->pooled_query, plan->pooled_key,
                                 plan->pooled_value, query, key, value,
                                 args) ||
        !h3_gpu_sparse_center_keys_f32(gpu, plan->pooled_key, plan->key_mean,
                                       plan->key_variance, args) ||
        !h3_gpu_sol_route_f32(gpu, plan->routes, plan->counts, plan->tails,
                              plan->pooled_query, plan->pooled_key,
                              plan->pooled_value, plan->key_variance, args) ||
        /* The one-pass bf16 tensor-core kernel is the only sparse attention
         * path (the slower scalar and f32 two-pass kernels were removed). It
         * guards the tail tile (qrow0 >= tokens) and clamps short key tiles
         * itself, so it works on any canvas, and beats dense SDPA in situ. */
        !h3_gpu_sparse_attention_simdmat_bf16(gpu, output, query, key, value,
                                              plan->routes, plan->counts,
                                              plan->tails, plan->key_mean,
                                              args)) {
        sparse_fail(error, error_size, "sparse attention failed: %s",
                    h3_gpu_error(gpu));
        return 0;
    }
    return 1;
}

/* h3_gpu_tensor_read_f32 is a plain memcpy of buffer.contents: it does NOT
 * flush the open command buffer. Reading the routing tables mid-step therefore
 * returns the LAST COMMITTED pass (zeros on the first sparse step, the previous
 * step's routes afterwards) — an off-by-one that masqueraded as a "first sparse
 * step routes nothing" collapse. Flush (submit waits) before reading and reopen
 * the buffer afterwards, the same safe pattern H3_SPARSE_DIAG uses. */
static int sparse_stats_flush(const h3_sparse_plan *plan) {
    return h3_gpu_submit(plan->gpu);
}
static void sparse_stats_reopen(const h3_sparse_plan *plan, int submitted) {
    if (submitted) h3_gpu_begin(plan->gpu);
}

/* Why a step routes (almost) nothing: counts[row] is the FULL exact tile count
 * (score-peaks + the always-exact self/adjacent tiles + sink prefix + dense
 * query rows). The always-exact baseline is recomputable here from the tile
 * index and the sink ranges, so subtracting it isolates the score-driven
 * routes. If that is zero on every video row, the step has no pooled-score peak
 * above tau*std (flat early attention), as opposed to a routing bug. Reads only
 * the counts table the routing pass already wrote; no kernel change. */
void h3_sparse_route_diag(const h3_sparse_plan *plan, int step) {
    if (!plan) return;
    const uint32_t tiles = plan->args.tiles, heads = plan->args.heads;
    const size_t rows = (size_t)tiles * heads;
    float *counts = malloc(rows * sizeof(*counts));
    if (!counts) return;
    const int submitted = sparse_stats_flush(plan);
    if (h3_gpu_tensor_read_f32(plan->counts, counts, rows)) {
        size_t peaked_rows = 0; double score_sum = 0.0;
        for (size_t row = 0; row < rows; row++) {
            const uint32_t q = (uint32_t)(row % tiles);
            /* always-exact key tiles for this query tile */
            int baseline = 0;
            for (uint32_t t = 0; t < tiles; t++) {
                const int adj = (t > q ? t - q : q - t) <= 1;
                const int sink = t >= plan->args.sink_key_begin &&
                                 t < plan->args.sink_key_end;
                const int dense_q = q >= plan->args.sink_query_begin &&
                                    q < plan->args.sink_query_end;
                if (adj || sink || dense_q) baseline++;
            }
            const double score_routes = (double)counts[row] - baseline;
            if (score_routes > 0.5) peaked_rows++;
            score_sum += score_routes > 0 ? score_routes : 0;
        }
        fprintf(stderr,
                "h3: route-diag step %d tiles %u heads %u: rows with a "
                "score-route %zu/%zu (%.2f%%) mean score-routes/row %.2f "
                "(%.3f%% of tiles)\n",
                step, tiles, heads, peaked_rows, rows,
                100.0 * (double)peaked_rows / (double)rows,
                score_sum / (double)rows,
                100.0 * score_sum / ((double)rows * tiles));
    }
    sparse_stats_reopen(plan, submitted);
    free(counts);
}

int h3_sparse_routed_fraction(const h3_sparse_plan *plan, double *fraction) {
    if (!plan || !fraction) return 0;
    const size_t rows = (size_t)plan->args.tiles * plan->args.heads;
    float *counts = malloc(rows * sizeof(*counts));
    if (!counts) return 0;
    /* The read is a memcpy, so flush the open routing pass first (see
     * sparse_stats_flush); without this the table lags one step behind. */
    const int submitted = sparse_stats_flush(plan);
    int ok = h3_gpu_tensor_read_f32(plan->counts, counts, rows);
    if (ok) {
        double total = 0.0;
        for (size_t row = 0; row < rows; row++) total += counts[row];
        *fraction = total / ((double)rows * (double)plan->args.tiles);
    }
    sparse_stats_reopen(plan, submitted);
    free(counts);
    return ok;
}
