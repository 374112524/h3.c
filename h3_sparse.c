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
    /* BF16 tail summaries converted once per sparse call for query-tail. */
    h3_gpu_tensor *tail_key;
    h3_gpu_tensor *tail_value;
    h3_gpu_tensor *key_mean;
    h3_gpu_tensor *key_variance;
    /* One log-mass per (head, tile) for the entropy tail. */
    h3_gpu_tensor *key_mass;
    /* Tile indices per (head, query tile): 16-bit values, so the storage is
     * allocated as BF16-sized and read as ushort by the kernel. */
    h3_gpu_tensor *routes;
    h3_gpu_tensor *counts;
    h3_gpu_tensor *tails;
    /* Lazily allocated only for the opt-in global-anchor Reweight tail. */
    h3_gpu_tensor *anchor;
    h3_gpu_tensor *weighted_key;
    h3_gpu_tensor *weighted_value;
    h3_gpu_tensor *weighted_mass;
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
    plan->args.video_begin = (uint32_t)video_start;
    plan->args.video_end = (uint32_t)tokens;
    plan->args.tau = tau;
    plan->args.topk_ratio = 0.0f;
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
    plan->key_mass = h3_gpu_tensor_new_f32(gpu, rows);
    /* A row routes at most every tile, so the table is rows * tiles wide even
     * though a real run routes a fraction of that. */
    plan->routes = h3_gpu_tensor_new_bf16(gpu, rows * tiles);
    plan->counts = h3_gpu_tensor_new_f32(gpu, rows);
    plan->tails = h3_gpu_tensor_new_f32(gpu, rows * (H3_SPARSE_HEAD + 2));
    if (!plan->pooled_query || !plan->pooled_key || !plan->pooled_value ||
        !plan->key_mean || !plan->key_variance || !plan->key_mass ||
        !plan->routes || !plan->counts || !plan->tails) {
        h3_sparse_plan_free(plan);
        sparse_fail(error, error_size, "out of memory allocating sparse "
                    "attention buffers: %s", h3_gpu_error(gpu));
        return NULL;
    }
    return plan;
}

int h3_sparse_plan_debug_dump(const h3_sparse_plan *plan, const char *path) {
    if (!plan || !path) return 0;
    const size_t rows = (size_t)plan->args.tiles * plan->args.heads;
    const size_t route_n = rows * plan->args.tiles;
    const size_t tail_n = rows * (H3_SPARSE_HEAD + 2);
    const size_t pooled_n = rows * H3_SPARSE_HEAD;
    uint16_t *routes = (uint16_t *)malloc(route_n * sizeof(uint16_t));
    float *counts = (float *)malloc(rows * sizeof(float));
    float *tails = (float *)malloc(tail_n * sizeof(float));
    float *pk = (float *)malloc(pooled_n * sizeof(float));
    int ok = routes && counts && tails && pk;
    if (ok)
        ok = h3_gpu_tensor_read_bf16(plan->routes, routes, route_n) &&
             h3_gpu_tensor_read_f32(plan->counts, counts, rows) &&
             h3_gpu_tensor_read_f32(plan->tails, tails, tail_n) &&
             h3_gpu_tensor_read_f32(plan->pooled_key, pk, pooled_n);
    if (ok) {
        FILE *f = fopen(path, "wb");
        if (!f) ok = 0;
        else {
            ok = fwrite(routes, sizeof(uint16_t), route_n, f) == route_n &&
                 fwrite(counts, sizeof(float), rows, f) == rows &&
                 fwrite(tails, sizeof(float), tail_n, f) == tail_n &&
                 fwrite(pk, sizeof(float), pooled_n, f) == pooled_n;
            fclose(f);
        }
    }
    free(routes);
    free(counts);
    free(tails);
    free(pk);
    return ok;
}

void h3_sparse_plan_free(h3_sparse_plan *plan) {
    if (!plan) return;
    h3_gpu_tensor_free(plan->pooled_query);
    h3_gpu_tensor_free(plan->pooled_key);
    h3_gpu_tensor_free(plan->pooled_value);
    h3_gpu_tensor_free(plan->tail_key);
    h3_gpu_tensor_free(plan->tail_value);
    h3_gpu_tensor_free(plan->key_mean);
    h3_gpu_tensor_free(plan->key_variance);
    h3_gpu_tensor_free(plan->key_mass);
    h3_gpu_tensor_free(plan->routes);
    h3_gpu_tensor_free(plan->counts);
    h3_gpu_tensor_free(plan->tails);
    h3_gpu_tensor_free(plan->anchor);
    h3_gpu_tensor_free(plan->weighted_key);
    h3_gpu_tensor_free(plan->weighted_value);
    h3_gpu_tensor_free(plan->weighted_mass);
    free(plan);
}

int h3_sparse_plan_debug_reweight(const h3_sparse_plan *plan, const char *path) {
    if (!plan || !path || !plan->weighted_key) return 0;
    const size_t anchor_n = (size_t)plan->args.heads * H3_SPARSE_HEAD;
    const size_t summary_n = (size_t)plan->args.heads * plan->args.tiles *
                             H3_SPARSE_HEAD;
    const size_t mass_n = (size_t)plan->args.heads * plan->args.tiles;
    float *anchor = malloc(anchor_n * sizeof(*anchor));
    float *key = malloc(summary_n * sizeof(*key));
    float *value = malloc(summary_n * sizeof(*value));
    float *mass = malloc(mass_n * sizeof(*mass));
    int ok = anchor && key && value && mass &&
        h3_gpu_tensor_read_f32(plan->anchor, anchor, anchor_n) &&
        h3_gpu_tensor_read_f32(plan->weighted_key, key, summary_n) &&
        h3_gpu_tensor_read_f32(plan->weighted_value, value, summary_n) &&
        h3_gpu_tensor_read_f32(plan->weighted_mass, mass, mass_n);
    if (ok) {
        FILE *f = fopen(path, "wb");
        ok = f != NULL;
        if (f) {
            uint32_t header[3] = { plan->args.tokens, plan->args.heads,
                                   plan->args.tiles };
            ok = fwrite(header, sizeof(header), 1, f) == 1 &&
                 fwrite(anchor, sizeof(float), anchor_n, f) == anchor_n &&
                 fwrite(key, sizeof(float), summary_n, f) == summary_n &&
                 fwrite(value, sizeof(float), summary_n, f) == summary_n &&
                 fwrite(mass, sizeof(float), mass_n, f) == mass_n;
            fclose(f);
        }
    }
    free(anchor);
    free(key);
    free(value);
    free(mass);
    return ok;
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

void h3_sparse_plan_set_topk(h3_sparse_plan *plan, float ratio) {
    if (plan) plan->args.topk_ratio = ratio > 0.0f ? ratio : 0.0f;
}

void h3_sparse_plan_set_key_mass(h3_sparse_plan *plan, int enabled) {
    if (plan) plan->args.key_mass = enabled ? 1u : 0u;
}

void h3_sparse_plan_set_reblock(h3_sparse_plan *plan, int enabled) {
    if (plan) plan->args.reblock = enabled ? 1u : 0u;
}

void h3_sparse_plan_set_tail_query(h3_sparse_plan *plan, int enabled) {
    if (plan) plan->args.tail_query = enabled ? 1u : 0u;
}

void h3_sparse_plan_set_topk_blocks(h3_sparse_plan *plan, uint32_t blocks) {
    if (plan) plan->args.topk_blocks = blocks;
}

void h3_sparse_plan_set_output_head_major(h3_sparse_plan *plan, int enabled) {
    if (plan) plan->args.output_head_major = enabled ? 1u : 0u;
}

void h3_sparse_plan_set_reweight(h3_sparse_plan *plan, int enabled) {
    if (!plan) return;
    plan->args.reweight = enabled ? 1u : 0u;
    /* Reweight is defined per real query; a block-centroid tail would discard
     * the anchor-weighted log-mass it just computed. */
    if (enabled) plan->args.tail_query = 1;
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
                        const h3_gpu_tensor *value,
                        const h3_gpu_tensor *query_perm, char *error,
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
    {
        static int printed;
        if (!printed && getenv("H3_SPARSE_DEBUG_ARGS")) {
            printed = 1;
            fprintf(stderr, "h3: sparse args tokens %u heads %u tiles %u "
                            "head_major %u reblock %u key_mass %u topk %.3f "
                            "tau %.2f sinks q[%u,%u) k[%u,%u)\n",
                    plan->args.tokens, plan->args.heads, plan->args.tiles,
                    plan->args.head_major, plan->args.reblock,
                    plan->args.key_mass, plan->args.topk_ratio, plan->args.tau,
                    plan->args.sink_query_begin, plan->args.sink_query_end,
                    plan->args.sink_key_begin, plan->args.sink_key_end);
        }
    }
    const char *stage = "allocate reweight";
    int allocated = 1;
    if (args->tail_query && (!plan->tail_key || !plan->tail_value)) {
        const size_t summary = (size_t)args->heads * args->tiles *
                               H3_SPARSE_HEAD;
        plan->tail_key = h3_gpu_tensor_new_bf16(gpu, summary);
        plan->tail_value = h3_gpu_tensor_new_bf16(gpu, summary);
        allocated = plan->tail_key && plan->tail_value;
    }
    if (args->reweight && !plan->weighted_key) {
        const size_t rows = (size_t)args->heads * args->tiles;
        const size_t summary = rows * H3_SPARSE_HEAD;
        plan->anchor = h3_gpu_tensor_new_f32(gpu, (size_t)args->heads *
                                                   H3_SPARSE_HEAD);
        plan->weighted_key = h3_gpu_tensor_new_f32(gpu, summary);
        plan->weighted_value = h3_gpu_tensor_new_f32(gpu, summary);
        plan->weighted_mass = h3_gpu_tensor_new_f32(gpu, rows);
        allocated = plan->anchor && plan->weighted_key && plan->weighted_value &&
                    plan->weighted_mass;
    }
    if (!allocated) {
        sparse_fail(error, error_size, "sparse attention failed at %s: %s",
                    stage, h3_gpu_error(gpu));
        return 0;
    }
    stage = "pool";
    int ok = h3_gpu_sparse_pool_bf16(gpu, plan->pooled_query, plan->pooled_key,
                                plan->pooled_value, query, key, value, args);
    /* The mass summary needs the uncentered pooled key, so it runs before the
     * centering pass rewrites it in place. */
    if (ok && args->key_mass) {
        stage = "key mass";
        ok = h3_gpu_sparse_key_mass_f32(gpu, plan->key_mass, key,
                                        plan->pooled_key, args);
    }
    if (ok) {
        stage = "center";
        ok = h3_gpu_sparse_center_keys_f32(gpu, plan->pooled_key,
                                           plan->key_mean, plan->key_variance,
                                           args);
    }
    if (ok) {
        stage = args->topk_ratio > 0.0f || args->topk_blocks
            ? "topk route" : "tau route";
        ok = args->topk_ratio > 0.0f || args->topk_blocks
            ? h3_gpu_topk_route_f32(gpu, plan->routes, plan->counts,
                                    plan->tails, plan->pooled_query,
                                    plan->pooled_key, plan->pooled_value,
                                    plan->key_variance, plan->key_mass, args)
            : h3_gpu_sol_route_f32(gpu, plan->routes, plan->counts,
                                   plan->tails, plan->pooled_query,
                                   plan->pooled_key, plan->pooled_value,
                                   plan->key_variance, plan->key_mass, args);
    }
    if (ok && args->reweight) {
        stage = "reweight";
        ok = h3_gpu_sparse_reweight_f32(
            gpu, query, key, value, plan->anchor, plan->weighted_key,
            plan->weighted_value, plan->weighted_mass, query_perm, args);
    }
    if (ok && args->tail_query) {
        stage = "tail cast";
        ok = h3_gpu_sparse_tail_cast_bf16(
            gpu, args->reweight ? plan->weighted_key : plan->pooled_key,
            args->reweight ? plan->weighted_value : plan->pooled_value,
            plan->key_mean, plan->tail_key, plan->tail_value, args);
    }
    /* Debug: isolate the exact branch. This must happen AFTER routing (which
     * regenerates the tail) and BEFORE attention is encoded. Query-tail is
     * disabled independently; otherwise neutralising only the legacy table
     * would leave the pooled-query approximation active. */
    h3_sparse_args attention_args = *args;
    const char *no_tail = getenv("H3_SPARSE_NO_TAIL");
    if (ok && no_tail && *no_tail) {
        const size_t rows = (size_t)plan->args.heads * plan->args.tiles;
        const size_t n = rows * (H3_SPARSE_HEAD + 2);
        float *values = malloc(n * sizeof(*values));
        int cleared = values && h3_gpu_submit(gpu) &&
                      h3_gpu_tensor_read_f32(plan->tails, values, n);
        if (cleared) {
            for (size_t row = 0; row < rows; row++) {
                values[row * (H3_SPARSE_HEAD + 2) + H3_SPARSE_HEAD] =
                    -3.402823466e+38f;
                values[row * (H3_SPARSE_HEAD + 2) + H3_SPARSE_HEAD + 1] =
                    0.0f;
            }
            cleared = h3_gpu_tensor_write_f32(plan->tails, values, n) &&
                      h3_gpu_begin(gpu);
        }
        free(values);
        if (!cleared) {
            sparse_fail(error, error_size, "sparse attention failed at no-tail: %s",
                        h3_gpu_error(gpu));
            return 0;
        }
        attention_args.tail_query = 0;
        fprintf(stderr, "h3: sparse tail disabled for this pass\n");
    }
    /* The one-pass bf16 tensor-core kernel is the only sparse attention path.
     * It guards the tail tile (qrow0 >= tokens) and clamps short key tiles
     * itself, so it works on any canvas, and beats dense SDPA in situ. */
    if (ok) {
        stage = "attention";
        ok = h3_gpu_sparse_attention_simdmat_bf16(
            gpu, output, query, key, value, plan->routes, plan->counts,
            plan->tails, plan->key_mean, query_perm,
            attention_args.tail_query ? plan->tail_key : plan->pooled_key,
            attention_args.tail_query ? plan->tail_value : plan->pooled_value,
            plan->key_mass, plan->weighted_key, plan->weighted_value,
            plan->weighted_mass, &attention_args);
    }
    if (!ok) {
        sparse_fail(error, error_size, "sparse attention failed at %s: %s",
                    stage, h3_gpu_error(gpu));
        return 0;
    }
    /* One-shot routing dump (routes/counts/tails/pooled_key) so the tail merge
     * can be checked against a reference on the very same pass. */
    {
        const char *route_dump = getenv("H3_SPARSE_DUMP_ROUTES");
        static int routes_dumped;
        if (route_dump && *route_dump && !routes_dumped) {
            if (!h3_gpu_submit(gpu)) return 0;
            const int dumped = h3_sparse_plan_debug_dump(plan, route_dump);
            /* Same pass, same call: the tail table plus the pooled query, so a
             * reference can tell a bad merge from a stale tail. */
            const char *tail_dump = getenv("H3_SPARSE_DUMP_TAILS");
            if (dumped && tail_dump && *tail_dump) {
                const size_t rows = (size_t)plan->args.heads * plan->args.tiles;
                const size_t tail_n = rows * (H3_SPARSE_HEAD + 2);
                const size_t pooled_n = rows * H3_SPARSE_HEAD;
                float *tails = malloc(tail_n * sizeof(*tails));
                float *queries = malloc(pooled_n * sizeof(*queries));
                float *values = malloc(pooled_n * sizeof(*values));
                int dump_ok = tails && queries && values &&
                    h3_gpu_tensor_read_f32(plan->tails, tails, tail_n) &&
                    h3_gpu_tensor_read_f32(plan->pooled_query, queries,
                                           pooled_n) &&
                    h3_gpu_tensor_read_f32(plan->pooled_value, values,
                                           pooled_n);
                if (dump_ok) {
                    char path[1024];
                    snprintf(path, sizeof(path), "%s.tails.bin", tail_dump);
                    FILE *f = fopen(path, "wb");
                    dump_ok = f && fwrite(tails, sizeof(float), tail_n, f) == tail_n;
                    if (f) fclose(f);
                    snprintf(path, sizeof(path), "%s.q.bin", tail_dump);
                    f = fopen(path, "wb");
                    dump_ok = dump_ok && f &&
                         fwrite(queries, sizeof(float), pooled_n, f) == pooled_n;
                    if (f) fclose(f);
                    snprintf(path, sizeof(path), "%s.v.bin", tail_dump);
                    f = fopen(path, "wb");
                    dump_ok = dump_ok && f &&
                         fwrite(values, sizeof(float), pooled_n, f) == pooled_n;
                    if (f) fclose(f);
                    if (dump_ok)
                        fprintf(stderr, "h3: tails dumped (%zu rows)\n", rows);
                }
                free(tails);
                free(queries);
                free(values);
            }
            if (!h3_gpu_begin(gpu)) return 0;
            if (dumped) {
                routes_dumped = 1;
                fprintf(stderr, "h3: routes dumped to %s\n", route_dump);
            }
        }
    }
    const char *mass_dump = getenv("H3_SPARSE_DUMP_MASS");
    static int mass_dumped;
    if (mass_dump && *mass_dump && args->key_mass && !mass_dumped) {
        const size_t count = (size_t)plan->args.heads * plan->args.tiles;
        float *values = malloc(count * sizeof(*values));
        if (!values) return 0;
        int saved = h3_gpu_submit(gpu) &&
                    h3_gpu_tensor_read_f32(plan->key_mass, values, count) &&
                    h3_gpu_begin(gpu);
        if (saved) {
            FILE *f = fopen(mass_dump, "wb");
            if (!f) saved = 0;
            else {
                saved = fwrite(values, sizeof(float), count, f) == count;
                fclose(f);
            }
            if (saved) {
                fprintf(stderr, "h3: wrote %zu key masses to %s\n", count,
                        mass_dump);
                mass_dumped = 1;
            }
        }
        free(values);
        if (!saved) return 0;
    }
    /* One-shot dump of the sparse output AFTER the kernels ran, so a harness
     * run on the same inputs can be compared byte for byte. */
    {
        const char *out_dump = getenv("H3_SPARSE_DUMP_OUT");
        static int out_dumped;
        if (out_dump && *out_dump && !out_dumped) {
            const size_t n = (size_t)plan->args.tokens * plan->args.heads *
                             H3_SPARSE_HEAD;
            uint16_t *host = malloc(n * sizeof(*host));
            int dump_ok = host && h3_gpu_submit(gpu) &&
                     h3_gpu_tensor_read_bf16(output, host, n) &&
                     h3_gpu_begin(gpu);
            if (dump_ok) {
                FILE *f = fopen(out_dump, "wb");
                if (f) {
                    out_dumped =
                        fwrite(host, sizeof(uint16_t), n, f) == n;
                    fclose(f);
                }
                if (out_dumped)
                    fprintf(stderr, "h3: sparse output dumped (%zu values)\n", n);
            }
            free(host);
            if (!dump_ok) return 0;
        }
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
