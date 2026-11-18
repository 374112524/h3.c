/* Sol-Attn, the training-free block-sparse self-attention mmh3 added for long
 * sequences (arXiv 2607.24027), held as a plan over one sequence's canvas.
 *
 * The DiT's dense attention is exact but quadratic in the sequence; at 480p a
 * clip already runs tens of thousands of tokens per head. Sol-Attn routes every
 * query tile to a small subset of key tiles and folds the rest into one pooled
 * term each, so the cost per query drops by the sparsity while the softmax
 * still covers the whole sequence. Nothing in it is trained, which is why it is
 * the one sparse mode worth porting: VSA needs FastH3's gates and Veda needs an
 * external predictor.
 *
 * The plan owns the pooling and routing buffers for one (tokens, heads)
 * sequence, so a run allocates them once and every block and step reuses them.
 * h3_dit binds one plan per layout and drops it when the canvas changes. */
#ifndef H3_SPARSE_H
#define H3_SPARSE_H

#include "h3_gpu.h"
#include "h3_host.h"

#include <stddef.h>

typedef struct h3_sparse_plan h3_sparse_plan;

/* Build a plan for `layout`. The sinks follow H3's conditioning: every query
 * attends the text, condition and audio prefix token by token, and the audio
 * rows attend everything. `tau` is the routing threshold in standard
 * deviations of the pooled scores (1.3 is the ComfyUI default; higher is
 * sparser). */
h3_sparse_plan *h3_sparse_plan_new(h3_gpu *gpu, const h3_layout *layout,
                                   uint32_t heads, float tau, char *error,
                                   size_t error_size);
void h3_sparse_plan_free(h3_sparse_plan *plan);
/* Whether the plan still describes this sequence, so a caller can keep it
 * across steps and rebuild it only when the canvas changed. */
int h3_sparse_plan_fits(const h3_sparse_plan *plan, const h3_layout *layout,
                        uint32_t heads, float tau);
uint32_t h3_sparse_plan_tokens(const h3_sparse_plan *plan);
uint32_t h3_sparse_plan_tiles(const h3_sparse_plan *plan);
/* The recorded dispatch arguments, so a probe can drive the individual stage
 * kernels (pool/center/route/attention) with the plan's own layout. */
const h3_sparse_args *h3_sparse_plan_args(const h3_sparse_plan *plan);
/* Override the recorded Q/K/V layout. Production sets this from the GPU's
 * pending QKV layout in plan_new(); the large-canvas gate uses it to feed
 * synthetic head-major tensors and check the kernel's index remap. */
void h3_sparse_plan_set_head_major(h3_sparse_plan *plan, int head_major);

/* Attention of `query`/`key`/`value` (BF16, [tokens][heads * 128]) into
 * `output` (BF16, same shape), encoded into the open command buffer. */
int h3_sparse_attention(h3_sparse_plan *plan, h3_gpu_tensor *output,
                        const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                        const h3_gpu_tensor *value, char *error,
                        size_t error_size);

/* Mean fraction of (head, query tile, key tile) triples the last routing pass
 * attended exactly, so a caller can report how sparse a run really was. */
int h3_sparse_routed_fraction(const h3_sparse_plan *plan, double *fraction);
/* Diagnostic: isolate the score-driven exact tiles (counts minus the
 * always-exact adjacency/sink baseline) to tell a flat-attention collapse from
 * a routing bug. Reads the counts table only. */
void h3_sparse_route_diag(const h3_sparse_plan *plan, int step);

#endif /* H3_SPARSE_H */
