/* Spark-Attn reblock for h3.c: a per-head capacity-constrained binary tree that
 * regroups the video tokens into 64-token attention tiles, so each tile holds
 * tokens that interact alike. The verified default is the independent two-tree
 * form (Q layout from Q, K/V layout from K); earlier local A/B found reordering
 * only one side with the other left sequential is worse than no reblock at all.
 * Upstream Spark ships `q_reuse_k` (one K-side tree shared by Q/K/V); it is
 * available via H3_REBLOCK_Q_REUSE_K=1, but on h3.c's Q/K/V it measured 7-25%
 * higher attention error on four sampled blocks while saving ~38% build time
 * (outputs/spark_full/VERDICT.md).
 *
 * The plan owns the layout tables (data-independent, built once per canvas), the
 * tree scratch, and the permuted copies of Q/K/V. Every block and step rebuilds
 * the layout from the current Q/K/V; only the buffers are reused. Cross-block
 * permutation reuse was measured and rejected: it saved ~38% of the combined
 * Reblock+attention step but more than doubled dense attention error. */
#ifndef H3_REBLOCK_H
#define H3_REBLOCK_H

#include "h3_gpu.h"
#include "h3_host.h"

#include <stddef.h>

typedef struct h3_reblock h3_reblock;

/* NULL when the canvas has no room for a layout (fewer than two video tiles) or
 * the buffers cannot be allocated; `error` says which. */
h3_reblock *h3_reblock_new(h3_gpu *gpu, const h3_layout *layout, uint32_t heads,
                           char *error, size_t error_size);
void h3_reblock_free(h3_reblock *plan);

/* Rebuild the layout from the current Q/K/V and gather the permuted copies.
 * The verified default builds independent Q and K/V trees; set
 * H3_REBLOCK_Q_REUSE_K=1 for Spark-H3's cheaper shared K/V permutation. After
 * this, hand the accessors below to the sparse pass and set
 * args->reblock so the attention kernel writes output through the permutation. */
int h3_reblock_apply(h3_reblock *plan, const h3_gpu_tensor *query,
                     const h3_gpu_tensor *key, const h3_gpu_tensor *value,
                     uint32_t heads, int head_major, char *error,
                     size_t error_size);

const h3_gpu_tensor *h3_reblock_query(const h3_reblock *plan);
const h3_gpu_tensor *h3_reblock_key(const h3_reblock *plan);
const h3_gpu_tensor *h3_reblock_value(const h3_reblock *plan);
/* [head][token] int32 in F32-sized storage, for the attention output scatter. */
const h3_gpu_tensor *h3_reblock_perm(const h3_reblock *plan);
/* The key/value layout, exposed for the regression gate. */
const h3_gpu_tensor *h3_reblock_perm_key(const h3_reblock *plan);
uint32_t h3_reblock_levels(const h3_reblock *plan);

#endif /* H3_REBLOCK_H */
