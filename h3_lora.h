/* Style-LoRA support for the H3 DiT transformer.
 *
 * A LoRA checkpoint stores a low-rank update for selected linear layers of
 * the diffusion transformer. The engine merges those updates into the
 * released BF16 weights before the int8 quantization pass, so every later
 * code path (resident weights, SSD streaming, BF16 fallbacks) observes the
 * same adapted model.
 */
#ifndef H3_LORA_H
#define H3_LORA_H

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_lora h3_lora;

/* The fused projections of one H3 DiT block that a LoRA can adapt. */
typedef enum {
    H3_LORA_MODULE_QKV = 0,
    H3_LORA_MODULE_OUT,
    H3_LORA_MODULE_FC1,
    H3_LORA_MODULE_FC2,
    H3_LORA_MODULE_ADALN
} h3_lora_module;

/* Row layout of the fused H3 projections. The attention QKV matrix stores
 * [head][q|k|v][dimension] rows and the MLP input matrix stores the gate
 * rows before the up rows. Split adapters (q, k, v, gate, up) are scattered
 * into those fused matrices with this layout. */
typedef struct {
    uint32_t heads;
    uint32_t head_dim;
    uint32_t inner;
    uint32_t ffn;
} h3_lora_layout;

/* Load a LoRA safetensors file. The scale multiplies the checkpoint alpha
 * and defaults to 1.0. Returns NULL and fills error on failure. */
h3_lora *h3_lora_load(const char *path, float scale,
                       char *error, size_t error_size);
void h3_lora_free(h3_lora *lora);

/* True when the checkpoint contains at least one usable adapter. */
int h3_lora_active(const h3_lora *lora);
size_t h3_lora_adapter_count(const h3_lora *lora);
size_t h3_lora_tensor_count(const h3_lora *lora);
size_t h3_lora_skipped_count(const h3_lora *lora);
size_t h3_lora_applied_count(const h3_lora *lora);
/* Host-side cost of the merges and the number of merged matrices. */
size_t h3_lora_merge_count(const h3_lora *lora);
double h3_lora_merge_seconds(const h3_lora *lora);
/* True when the checkpoint carries at least one adapter for the scope. */
int h3_lora_has_scope(const h3_lora *lora, const char *scope);
int h3_lora_has_module(const h3_lora *lora, h3_lora_module module);
const char *h3_lora_path(const h3_lora *lora);
float h3_lora_scale(const h3_lora *lora);
float h3_lora_alpha(const h3_lora *lora);
/* Step-acceleration checkpoints carry the schedule they were trained with.
 * The engine adopts these values when the user does not override them. */
int h3_lora_recommended_steps(const h3_lora *lora);
float h3_lora_recommended_shift(const h3_lora *lora);

/* Parallel Decoding Distillation head bank. PDD acceleration checkpoints store
 * one final-layer projection per fine interval of an N-point sigma grid
 * instead of a single head; each denoising step consumes the sigma-weighted
 * mean of the intervals in its block. These helpers expose the bank so the DiT
 * can build one fused head per sampler step. */
int h3_lora_has_pdd_heads(const h3_lora *lora);
int h3_lora_pdd_fine_steps(const h3_lora *lora);
int h3_lora_pdd_video_rows(const h3_lora *lora);
int h3_lora_pdd_video_columns(const h3_lora *lora);
int h3_lora_pdd_audio_rows(const h3_lora *lora);
int h3_lora_pdd_audio_columns(const h3_lora *lora);
/* Partition `fine_steps` intervals into `steps` blocks. Only block sizes the
 * bank was trained for are accepted (4 and 8 fine intervals, plus the 6-step
 * 8,8,4,4,4,4 regrouping). Returns 0 when the request is off the trained
 * grid; the caller then keeps the released single head. */
int h3_lora_pdd_partition(int fine_steps, int steps, int *sizes, int *count);
/* Fuse one block's fine-interval heads into a single projection. The output
 * arrays are [video_rows * video_columns] / [video_rows] and
 * [audio_rows * audio_columns] / [audio_rows]. Video and audio use their own
 * flow shift because the released grids differ (12.0 / 3.0). */
int h3_lora_pdd_fuse(const h3_lora *lora, const int *sizes, int count,
                     int block, float video_shift, float audio_shift,
                     float *video_w, float *video_b,
                     float *audio_w, float *audio_b);

/* Release the merge temporaries of the previous merges. Call this after the
 * command buffer that used them has been committed and completed. */
void h3_lora_flush(h3_lora *lora);

/* Drop the host A/B copies. The resident load merges every block up front, so
 * the copies are dead weight afterwards; later merges skip the freed
 * adapters instead of failing. Streamed loads must keep them. */
void h3_lora_release_host(h3_lora *lora);

/* Merge every adapter that targets the given scope into a BF16 weight
 * matrix with the given shape. The scope names the block that owns the
 * projection, for example "blocks.3.attn" or "blocks.3.mlp". The merge is
 * encoded into the caller's Metal command buffer, which must already be
 * open. Adapters whose shapes do not match the target matrix are skipped. */
int h3_lora_merge(h3_lora *lora, h3_gpu *gpu, h3_gpu_tensor *weight,
                  const char *scope, h3_lora_module module, uint32_t rows,
                  uint32_t columns, const h3_lora_layout *layout,
                  char *error, size_t error_size);
int h3_lora_merge_adaln_f32(h3_lora *lora, float *weight, const char *scope,
                            uint32_t rows, uint32_t columns,
                            char *error, size_t error_size);

#endif
