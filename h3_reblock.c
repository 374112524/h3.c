/* Spark-Attn reblock plan. See h3_reblock.h and the kernel comments in
 * h3_shaders.metal. */
#include "h3_reblock.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3_reblock {
    h3_gpu *gpu;
    uint32_t tokens;
    uint32_t heads;
    uint32_t start;
    uint32_t region;
    uint32_t leaves;
    uint32_t levels;
    uint32_t nodes_max;
    uint32_t table_stride;
    /* Level geometry, kept on the CPU because it depends only on the leaf count:
     * a split always hands the left child `wanted / 2` leaves. */
    uint32_t *level_nodes;
    uint32_t *level_bases;
    h3_gpu_tensor *tables;      /* offsets, counts, capacities */
    h3_gpu_tensor *m2;          /* [head][128][128] */
    h3_gpu_tensor *idx;         /* [head][region] layout under construction */
    h3_gpu_tensor *tmp;
    h3_gpu_tensor *node_v;      /* [head][node][128] feature-space direction */
    h3_gpu_tensor *node_w;      /* the same direction in raw-key space */
    h3_gpu_tensor *node_mean;
    h3_gpu_tensor *node_bias;
    h3_gpu_tensor *projection;  /* [head][token] */
    h3_gpu_tensor *perm_query;
    h3_gpu_tensor *perm_key;
    int q_reuse_k;              /* Spark default: one K-side tree, Q reuses it */
    float ridge;                /* M2 ridge, H3_REBLOCK_RIDGE overrides */
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
};

static void reblock_fail(char *error, size_t error_size, const char *format,
                         ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static size_t segment_start(const h3_layout *layout, h3_segment_kind kind,
                            size_t fallback) {
    if (!layout) return fallback;
    for (size_t index = 0; index < layout->segment_count; index++)
        if (layout->segments[index].kind == kind)
            return layout->segments[index].start;
    return fallback;
}

h3_reblock *h3_reblock_new(h3_gpu *gpu, const h3_layout *layout, uint32_t heads,
                           char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!gpu || !layout || !heads) {
        reblock_fail(error, error_size, "reblock needs a layout");
        return NULL;
    }
    const size_t tokens = layout->seq_len;
    const size_t video = segment_start(layout, H3_SEG_VIDEO, tokens);
    /* The text/audio prefix has to stay on its own tiles: every query attends it
     * token by token, and the routing tables mark those tiles as sinks. So the
     * layout starts at the next tile boundary and leaves the rest in place. */
    const size_t start = (video + H3_SPARSE_BLOCK - 1) / H3_SPARSE_BLOCK *
                         H3_SPARSE_BLOCK;
    if (start >= tokens || tokens - start < 2 * H3_SPARSE_BLOCK) {
        reblock_fail(error, error_size, "reblock needs two video tiles, got %zu",
                     tokens - start);
        return NULL;
    }
    const uint32_t region = (uint32_t)(tokens - start);
    const uint32_t leaves = region / H3_SPARSE_BLOCK;
    h3_reblock *plan = calloc(1, sizeof(*plan));
    if (!plan) {
        reblock_fail(error, error_size, "out of memory planning reblock");
        return NULL;
    }
    plan->gpu = gpu;
    /* Upstream Spark ships q_reuse_k, but on h3.c's own Q/K/V four sampled
     * blocks all show 7-25% higher attention error than the independent
     * two-tree layout (outputs/spark_full/VERDICT.md). Keep the verified
     * two-tree form as default; H3_REBLOCK_Q_REUSE_K=1 opts into the cheaper
     * single-tree form (saves ~38% of layout build time). */
    plan->q_reuse_k = getenv("H3_REBLOCK_Q_REUSE_K") != NULL;
    plan->ridge = 1e-3f;
    const char *ridge_env = getenv("H3_REBLOCK_RIDGE");
    if (ridge_env && *ridge_env) {
        char *end = NULL;
        const float value = strtof(ridge_env, &end);
        if (end != ridge_env && value > 0.0f && value < 1.0f) plan->ridge = value;
    }
    plan->tokens = (uint32_t)tokens;
    plan->heads = heads;
    plan->start = (uint32_t)start;
    plan->region = region;
    plan->leaves = leaves;

    /* Tree geometry: level 0 is the whole region, and a node with `wanted`
     * leaves hands `wanted / 2` of them to its left child, which is exactly
     * `(wanted / 2) * 64` tokens. Children keep pre-order, so the leaves come
     * out in layout order and the final index array is the permutation. */
    plan->level_nodes = calloc(leaves + 1, sizeof(uint32_t));
    plan->level_bases = calloc(leaves + 1, sizeof(uint32_t));
    uint32_t *offsets = calloc(leaves, sizeof(uint32_t));
    uint32_t *counts = calloc(leaves, sizeof(uint32_t));
    uint32_t *capacities = calloc(leaves, sizeof(uint32_t));
    uint32_t *next_offsets = calloc(leaves, sizeof(uint32_t));
    uint32_t *next_counts = calloc(leaves, sizeof(uint32_t));
    uint32_t *next_capacities = calloc(leaves, sizeof(uint32_t));
    /* One table for every level: the per-level arrays are scratch and would
     * otherwise be overwritten before the table is written out. */
    /* A binary tree with L leaves has at most 2L-1 nodes across all levels, and
     * the tables hold every level at once. Sizing them by L overflowed the heap
     * (which surfaced as an Objective-C runtime abort, not a clean failure). */
    const uint32_t table_capacity = 2 * leaves + 2;
    uint32_t *all_offsets = calloc(table_capacity, sizeof(uint32_t));
    uint32_t *all_counts = calloc(table_capacity, sizeof(uint32_t));
    uint32_t *all_capacities = calloc(table_capacity, sizeof(uint32_t));
    int ok = plan->level_nodes && plan->level_bases && offsets && counts &&
             capacities && next_offsets && next_counts && next_capacities &&
             all_offsets && all_counts && all_capacities;
    if (ok) {
        uint32_t nodes = 1, base = 0;
        offsets[0] = 0;
        counts[0] = leaves * H3_SPARSE_BLOCK;
        capacities[0] = (leaves / 2) * H3_SPARSE_BLOCK;
        while (nodes) {
            if (base + nodes > table_capacity) {
                ok = 0;
                break;
            }
            plan->level_nodes[plan->levels] = nodes;
            plan->level_bases[plan->levels] = base;
            memcpy(all_offsets + base, offsets, nodes * sizeof(uint32_t));
            memcpy(all_counts + base, counts, nodes * sizeof(uint32_t));
            memcpy(all_capacities + base, capacities, nodes * sizeof(uint32_t));
            if (getenv("H3_REBLOCK_DEBUG")) {
                fprintf(stderr, "h3: level %u:", plan->levels);
                for (uint32_t node = 0; node < nodes && node < 8; node++)
                    fprintf(stderr, " [%u+%u l%u]", offsets[node],
                            counts[node], capacities[node]);
                fprintf(stderr, "\n");
            }
            base += nodes;
            plan->levels++;
            if (plan->levels >= leaves + 1) break;
            uint32_t next = 0, active = 0;
            for (uint32_t node = 0; node < nodes; node++) {
                const uint32_t wanted = counts[node] / H3_SPARSE_BLOCK;
                if (wanted <= 1) continue;
                active++;
                const uint32_t left = wanted / 2;
                const uint32_t left_cap = left * H3_SPARSE_BLOCK;
                /* Only splittable children enter the next level: a child with a
                 * single leaf is finished, and listing it would make the
                 * partition skip a 64-token range (left_cap 0), leaving stale
                 * indices behind. */
                if (left > 1) {
                    next_offsets[next] = offsets[node];
                    next_counts[next] = left_cap;
                    next_capacities[next] = (left / 2) * H3_SPARSE_BLOCK;
                    next++;
                }
                if (wanted - left > 1) {
                    next_offsets[next] = offsets[node] + left_cap;
                    next_counts[next] = counts[node] - left_cap;
                    next_capacities[next] =
                        ((wanted - left) / 2) * H3_SPARSE_BLOCK;
                    next++;
                }
            }
            if (!active) break;
            memcpy(offsets, next_offsets, next * sizeof(uint32_t));
            memcpy(counts, next_counts, next * sizeof(uint32_t));
            memcpy(capacities, next_capacities, next * sizeof(uint32_t));
            nodes = next;
        }
        plan->nodes_max = 0;
        for (uint32_t level = 0; level < plan->levels; level++)
            if (plan->level_nodes[level] > plan->nodes_max)
                plan->nodes_max = plan->level_nodes[level];
        plan->table_stride = base;
    }
    if (ok) {
        plan->tables = h3_gpu_tensor_new_f32(gpu, (size_t)3 * plan->table_stride);
        ok = plan->tables != NULL;
    }
    if (ok) {
        float *table = calloc((size_t)3 * plan->table_stride, sizeof(float));
        ok = table != NULL;
        if (ok) {
            /* The kernels read these as `device const int *`, so the buffer has
             * to hold the int BIT PATTERN, not its numeric value: writing 1.0f
             * for 1 makes the partition see count = 1065353216 and run forever
             * (that mistake hung the GPU). */
            for (uint32_t node = 0; node < plan->table_stride; node++) {
                int32_t values[3] = {(int32_t)all_offsets[node],
                                     (int32_t)all_counts[node],
                                     (int32_t)all_capacities[node]};
                for (int field = 0; field < 3; field++)
                    memcpy(&table[(size_t)field * plan->table_stride + node],
                           &values[field], sizeof(int32_t));
            }
            ok = h3_gpu_tensor_write_f32(plan->tables, table,
                                         (size_t)3 * plan->table_stride);
            free(table);
        }
    }
    free(offsets);
    free(counts);
    free(capacities);
    free(next_offsets);
    free(next_counts);
    free(next_capacities);
    free(all_offsets);
    free(all_counts);
    free(all_capacities);
    if (!ok) {
        h3_reblock_free(plan);
        reblock_fail(error, error_size, "out of memory building the reblock tree");
        return NULL;
    }

    const size_t element = (size_t)tokens * heads * H3_SPARSE_HEAD;
    const size_t nodes = (size_t)heads * plan->nodes_max * H3_SPARSE_HEAD;
    plan->m2 = h3_gpu_tensor_new_f32(gpu,
                                     (size_t)heads * H3_SPARSE_HEAD * H3_SPARSE_HEAD);
    plan->idx = h3_gpu_tensor_new_f32(gpu, (size_t)heads * region);
    plan->tmp = h3_gpu_tensor_new_f32(gpu, (size_t)heads * region);
    plan->node_v = h3_gpu_tensor_new_f32(gpu, nodes);
    plan->node_w = h3_gpu_tensor_new_f32(gpu, nodes);
    plan->node_mean = h3_gpu_tensor_new_f32(gpu, nodes);
    plan->node_bias = h3_gpu_tensor_new_f32(gpu, (size_t)heads * plan->nodes_max);
    plan->projection = h3_gpu_tensor_new_f32(gpu, (size_t)heads * tokens);
    plan->perm_query = h3_gpu_tensor_new_f32(gpu, (size_t)heads * tokens);
    plan->perm_key = h3_gpu_tensor_new_f32(gpu, (size_t)heads * tokens);
    plan->query = h3_gpu_tensor_new_bf16(gpu, element);
    plan->key = h3_gpu_tensor_new_bf16(gpu, element);
    plan->value = h3_gpu_tensor_new_bf16(gpu, element);
    if (!plan->m2 || !plan->idx || !plan->tmp || !plan->node_v ||
        !plan->node_w || !plan->node_mean || !plan->node_bias ||
        !plan->projection || !plan->perm_query || !plan->perm_key ||
        !plan->query || !plan->key || !plan->value) {
        h3_reblock_free(plan);
        reblock_fail(error, error_size,
                     "out of memory allocating reblock buffers: %s",
                     h3_gpu_error(gpu));
        return NULL;
    }
    fprintf(stderr, "h3: reblock %u tokens from %u, %u leaves, %u levels, "
                    "%u nodes at the widest\n", region, plan->start, leaves,
            plan->levels, plan->nodes_max);

    return plan;
}

void h3_reblock_free(h3_reblock *plan) {
    if (!plan) return;
    h3_gpu_tensor_free(plan->tables);
    h3_gpu_tensor_free(plan->m2);
    h3_gpu_tensor_free(plan->idx);
    h3_gpu_tensor_free(plan->tmp);
    h3_gpu_tensor_free(plan->node_v);
    h3_gpu_tensor_free(plan->node_w);
    h3_gpu_tensor_free(plan->node_mean);
    h3_gpu_tensor_free(plan->node_bias);
    h3_gpu_tensor_free(plan->projection);
    h3_gpu_tensor_free(plan->perm_query);
    h3_gpu_tensor_free(plan->perm_key);
    h3_gpu_tensor_free(plan->query);
    h3_gpu_tensor_free(plan->key);
    h3_gpu_tensor_free(plan->value);
    free(plan->level_nodes);
    free(plan->level_bases);
    free(plan);
}

int h3_reblock_apply(h3_reblock *plan, const h3_gpu_tensor *query,
                     const h3_gpu_tensor *key, const h3_gpu_tensor *value,
                     uint32_t heads, int head_major, char *error,
                     size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!plan || !query || !key || !value || heads != plan->heads) {
        reblock_fail(error, error_size, "reblock is missing inputs");
        return 0;
    }
    if (!h3_gpu_reblock_build(plan->gpu, query, key, value, plan->query,
                              plan->key, plan->value, plan->perm_query,
                              plan->perm_key, plan->m2, plan->idx,
                              plan->tmp, plan->node_v, plan->node_w,
                              plan->node_bias, plan->node_mean,
                              plan->projection, plan->tables, plan->table_stride,
                              plan->level_nodes, plan->level_bases, plan->levels,
                              plan->tokens, plan->heads, plan->start,
                              plan->region, head_major, plan->q_reuse_k,
                              plan->ridge)) {
        reblock_fail(error, error_size, "reblock layout failed: %s",
                     h3_gpu_error(plan->gpu));
        return 0;
    }
    /* One-shot layout dump so an external reference can check the permutation
     * against its own tree on the very same Q/K/V. */
    const char *dump = getenv("H3_REBLOCK_DUMP");
    static int dumped;
    if (dump && *dump && !dumped) {
        const size_t count = (size_t)plan->heads * plan->tokens;
        int32_t *query_perm = malloc(count * sizeof(*query_perm));
        int32_t *key_perm = malloc(count * sizeof(*key_perm));
        const h3_gpu_tensor *effective_query_perm =
            h3_reblock_perm(plan); /* q_reuse_k shares the key permutation */
        int ok = query_perm && key_perm && h3_gpu_submit(plan->gpu) &&
                 h3_gpu_tensor_read_f32(effective_query_perm,
                                        (float *)query_perm, count) &&
                 h3_gpu_tensor_read_f32(plan->perm_key, (float *)key_perm,
                                        count) &&
                 h3_gpu_begin(plan->gpu);
        if (ok) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/perm_query.bin", dump);
            FILE *f = fopen(path, "wb");
            ok = f && fwrite(query_perm, sizeof(int32_t), count, f) == count;
            if (f) fclose(f);
            snprintf(path, sizeof(path), "%s/perm_key.bin", dump);
            f = fopen(path, "wb");
            ok = ok && f && fwrite(key_perm, sizeof(int32_t), count, f) == count;
            if (f) fclose(f);
            /* The gathered copies, so a harness can compare them tensor by
             * tensor against its own run on the same inputs. */
            const size_t gathered_n =
                (size_t)plan->heads * plan->tokens * H3_SPARSE_HEAD;
            uint16_t *rows = malloc(gathered_n * sizeof(*rows));
            if (rows && h3_gpu_submit(plan->gpu)) {
                static const char *names[3] = {"query.bin", "key.bin",
                                               "value.bin"};
                const h3_gpu_tensor *tensors[3] = {plan->query, plan->key,
                                                   plan->value};
                for (int side = 0; side < 3 && ok; side++) {
                    ok = h3_gpu_tensor_read_bf16(tensors[side],
                                                 (uint16_t *)rows, gathered_n);
                    if (ok) {
                        char gather_path[1024];
                        snprintf(gather_path, sizeof(gather_path), "%s/%s",
                                 dump, names[side]);
                        FILE *g = fopen(gather_path, "wb");
                        ok = g && fwrite(rows, sizeof(uint16_t), gathered_n,
                                         g) == gathered_n;
                        if (g) fclose(g);
                    }
                }
                if (!h3_gpu_begin(plan->gpu)) ok = 0;
            }
            free(rows);
            snprintf(path, sizeof(path), "%s/reblock.txt", dump);
            f = fopen(path, "w");
            if (f) {
                fprintf(f, "tokens %u\nheads %u\nstart %u\nregion %u\n"
                           "leaves %u\nlevels %u\n", plan->tokens,
                        plan->heads, plan->start, plan->region, plan->leaves,
                        plan->levels);
                fclose(f);
            } else ok = 0;
            if (ok)
                fprintf(stderr, "h3: reblock layout dumped to %s\n", dump);
            dumped = 1;
        }
        free(query_perm);
        free(key_perm);
        if (!ok) return 0;
    }
    return 1;
}

const h3_gpu_tensor *h3_reblock_query(const h3_reblock *plan) {
    return plan ? plan->query : NULL;
}

const h3_gpu_tensor *h3_reblock_key(const h3_reblock *plan) {
    return plan ? plan->key : NULL;
}

const h3_gpu_tensor *h3_reblock_value(const h3_reblock *plan) {
    return plan ? plan->value : NULL;
}

const h3_gpu_tensor *h3_reblock_perm(const h3_reblock *plan) {
    /* The output scatter must use the permutation that actually gathered Q. */
    if (!plan) return NULL;
    return plan->q_reuse_k ? plan->perm_key : plan->perm_query;
}

const h3_gpu_tensor *h3_reblock_perm_key(const h3_reblock *plan) {
    return plan ? plan->perm_key : NULL;
}

uint32_t h3_reblock_levels(const h3_reblock *plan) {
    return plan ? plan->levels : 0;
}
