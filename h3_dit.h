#ifndef H3_DIT_H
#define H3_DIT_H

#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_latent_io.h"
#include "h3_lora.h"
#include "h3_text_encoder.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_dit h3_dit;
typedef struct h3_sparse_plan h3_sparse_plan;

typedef void (*h3_dit_progress)(const char *phase, int completed, int total,
                                void *opaque);

typedef int (*h3_dit_preview)(int completed_steps, int total_steps,
                              const float *video_latent,
                              size_t video_elements, void *opaque);

/* Load a text-only FL2VA transformer. Text refinement and AdaLN precomputation
 * happen before the persistent core is loaded. SSD streaming retains only the
 * small block norms and two alternating BF16 matrix slots. The optional LoRA
 * checkpoint is merged into the block weights and owned by the transformer. */
h3_dit *h3_dit_load_t2va(const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         h3_lora *lora, h3_lora *adaln_lora,
                         const char *adaln_curve_path,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale, float cond_aug,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size);

/* Load FL2VA/Ref2VA packing. Condition inputs are already patchified F32 row
 * sources: visual rows have width 96 and audio rows width 32. Their element
 * counts must exactly match layout.img_cond_rows/audio_cond_rows. */
h3_dit *h3_dit_load_conditioned(
                         const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         h3_lora *lora, h3_lora *adaln_lora,
                         const char *adaln_curve_path,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale, float cond_aug,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         const float *condition_video_rows,
                         size_t condition_video_elements,
                         const float *condition_audio_rows,
                         size_t condition_audio_elements,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size);
void h3_dit_free(h3_dit *dit);

/* Reset mutable sampler state and replace seed-dependent condition rows before
 * reusing an otherwise identical prepared transformer. */
int h3_dit_reset_run(h3_dit *dit,
                     const float *condition_video_rows,
                     size_t condition_video_elements,
                     const float *condition_audio_rows,
                     size_t condition_audio_elements,
                     char *error, size_t error_size);

/* Swap the canvas — or the prompt — of an already-loaded transformer. The
 * block weights, the patch and final heads and the sigma schedule survive;
 * only the tensors the packed layout or the sequence sizes are rebuilt, which
 * is what lets a draft-steps run move from the half canvas to the full one and
 * a resident server take a new prompt without re-reading the checkpoint.
 *
 * `text` re-runs the token refiner with a new prompt (a resident server does
 * this; NULL keeps the refined text, which a canvas swap wants, since the
 * caller no longer holds the embedding). `sigmas` replaces the schedule with
 * the steps `[schedule_first_step, schedule_first_step + sigmas->steps)` of
 * the grid the transformer was prepared with — a draft-steps run loads on the
 * whole grid and takes its two passes as slices of it, so no AdaLN table is
 * materialized twice; a slice the prepared grid does not carry falls back to
 * computing the tables again. NULL keeps the current schedule. Condition rows
 * belong to the new layout and may be NULL/0 when the layout has none. */
int h3_dit_reprepare_layout(h3_dit *dit, const h3_layout *layout,
                            const h3_sigma_schedule *sigmas,
                            int schedule_first_step,
                            const float *condition_video_rows,
                            size_t condition_video_elements,
                            const float *condition_audio_rows,
                            size_t condition_audio_elements,
                            const h3_text_embedding *text,
                            char *error, size_t error_size);

/* Aim the schedule at `[first, first + sigmas->steps)` of the prepared grid. */
int h3_dit_slice_schedule(h3_dit *dit, const h3_sigma_schedule *sigmas,
                          int first, char *error, size_t error_size);

size_t h3_dit_video_elements(const h3_dit *dit);
/* The sequence length below which sparse attention never pays: routing costs
 * a pooling and a routing pass over every tile, which a short sequence spends
 * more on than the dense attention it avoids. mmh3 starts at the same place. */
#define H3_SPARSE_MIN_TOKENS 12288

/* Sol-Attn for the DiT's self-attention. `start_step` is the 0-based denoise
 * step index at which sparsity begins, so the first `start_step` steps stay
 * dense; sequences shorter than `min_tokens` always run dense: routing a short
 * sequence costs more than it saves. `tau` is the routing threshold in standard
 * deviations of the pooled scores. Passing zero for `enabled` restores the
 * exact dense path. */
int h3_dit_set_sparse_attention(h3_dit *dit, int enabled, float tau,
                                int start_step, int min_tokens,
                                char *error, size_t error_size);
/* Switch the enabled sparse attention to Spark-style fixed-budget Top-K.
 * `ratio` in (0, 1] routes that fraction of key tiles by pooled score; zero
 * restores Sol-Attn's tau rule. Drops the current plan so it is rebuilt. */
int h3_dit_set_sparse_topk(h3_dit *dit, float ratio, char *error,
                           size_t error_size);
/* Tail log-mass model: 0 keeps log|B|, 1 switches to the within-tile entropy
 * summary. Changing it drops the cached plan. */
int h3_dit_set_sparse_mass(h3_dit *dit, int entropy, char *error,
                           size_t error_size);
/* Spark-Attn reblock: rebuild the query and key/value tile layouts every block
 * and step from the current Q/K/V. Off by default; it is a quality lever. */
int h3_dit_set_sparse_reblock(h3_dit *dit, int enabled, char *error,
                              size_t error_size);
/* Per-query pooled-key tail scoring. Off preserves the legacy pooled-query tail;
 * enabling it was measured to lower Reblock attention reconstruction error. */
int h3_dit_set_sparse_tail_query(h3_dit *dit, int enabled, char *error,
                                 size_t error_size);
/* Fixed number of score-driven key tiles per row. Zero keeps the ratio budget;
 * positive values are clamped to the canvas tile count by the routing kernel. */
int h3_dit_set_sparse_topk_blocks(h3_dit *dit, uint32_t blocks, char *error,
                                  size_t error_size);
/* Compatibility setter. Sparse attention automatically writes [head,token,dim]
 * when the following int8 attention output projection consumes that layout;
 * callers no longer need to opt in. Diagnostics keep row-major output. */
int h3_dit_set_sparse_output_head_major(h3_dit *dit, int enabled, char *error,
                                        size_t error_size);
/* Whether the current canvas and step run sparse, and the plan behind it, for
 * a caller that wants to report the routing. NULL when dense. */
const h3_sparse_plan *h3_dit_sparse_plan(const h3_dit *dit);
/* Seed the stochastic sampler's per-run noise generators. */
void h3_dit_set_seed(h3_dit *dit, uint64_t seed);
/* Scale the ordered reference blocks' value rows in self-attention, matching
 * ComfyUI's reference_strength. 1.0 (the default) is the exact reference path;
 * 0 disables the reference's contribution. Call after load/reprepare. */
void h3_dit_set_reference_strength(h3_dit *dit, float strength);
/* Per-reference overrides (same order as the ordered reference list). A
 * negative value means "use the global ref_strength" for that reference.
 * Pass NULL to clear. */
void h3_dit_set_reference_weights(h3_dit *dit, const float *weights,
                                  size_t count);
/* The sigma a pass leaves its samples at: zero once the schedule has run to
 * completion, above zero for a partial pass handing off mid-trajectory. */
void h3_dit_sigma_end(const h3_dit *dit, float *video, float *audio);
size_t h3_dit_audio_elements(const h3_dit *dit);
/* Describe the host latent buffers the sampler runs on, so a two-pass run can
 * dump and re-seed them without hard-coding the channel counts. */
void h3_dit_latent_grid(const h3_dit *dit, h3_latent_grid *grid);

/* One raw data-ward velocity evaluation. Input/output video layout is
 * [24,T,H,W], audio is [32,2,T], all F32 on the host boundary. */
int h3_dit_forward(h3_dit *dit, int step,
                   const float *video_latent, const float *audio_latent,
                   float *video_velocity, float *audio_velocity,
                   char *error, size_t error_size);

/* Run every configured RES multistep update in place. Solver state remains
 * F32 between transformer evaluations, matching the released MLX path. */
int h3_dit_denoise(h3_dit *dit, float *video_latent, float *audio_latent,
                   h3_dit_progress progress, void *progress_opaque,
                   char *error, size_t error_size);

/* Current serving sampler: independent video/audio shifted Euler grids. */
int h3_dit_denoise_euler(h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size);

/* Preview variant. The callback runs after every Euler transition with the
 * current channel-major F32 video latent. It is deliberately opt-in because it
 * introduces a synchronization point after each step. */
int h3_dit_denoise_euler_preview(
                         h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         char *error, size_t error_size);

/* Build the velocity-evaluation mask used by the serving sampler. Returns the
 * evaluation count, or -1 for invalid arguments. Public internally so the
 * quality-tuned aggressive schedule remains pinned by cheap host tests. */
int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count);

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats);

/* Exact row-order conversions, public internally so they can be pinned by
 * cheap tests independently of the 62 GiB checkpoint. */
int h3_dit_patchify_video(const float *latent, int channels, int time,
                          int height, int width, float *rows,
                          size_t row_elements);
int h3_dit_unpatchify_video(const float *rows, int channels, int time,
                            int height, int width, float *latent,
                            size_t latent_elements);
int h3_dit_pack_audio(const float *latent, int channels, int time,
                      float *rows, size_t row_elements);
int h3_dit_unpack_audio(const float *rows, int channels, int time,
                        float *latent, size_t latent_elements);

#endif
