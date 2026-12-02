/* Public API for the h3-metal MiniMax-H3 inference engine. */
#ifndef H3_H
#define H3_H

#include <stddef.h>
#include <stdint.h>
#include "h3_superres.h"

#ifdef __cplusplus
extern "C" {
#endif

#define H3_VERSION "0.1.0-dev"
#define H3_DEFAULT_WIDTH 864
#define H3_DEFAULT_HEIGHT 480
#define H3_DEFAULT_FRAMES 56
#define H3_DEFAULT_STEPS 20
#define H3_DEFAULT_DIT_LAYERS 50
#define H3_MIN_DIT_LAYERS 35
/* Denoising steps a single prepared latent may be reused for. The CLI range
 * must match this exactly: a wider interactive range only defers the rejection
 * to generation time. */
#define H3_MAX_DENOISE_REUSE 3

typedef struct h3_ctx h3_ctx;
typedef struct h3_result h3_result;

typedef struct {
    size_t embedding_entries;
    size_t embedding_bytes;
    int prepared_dit;
    int video_decoder;
} h3_cache_info;

typedef enum {
    H3_REFERENCE_IMAGE = 1,
    H3_REFERENCE_VIDEO = 2,
    H3_REFERENCE_AUDIO = 3,
    H3_REFERENCE_VIDEO_AUDIO = 4
} h3_reference_kind;

typedef struct {
    h3_reference_kind kind;
    const char *path;
    const char *audio_path;
    int include_embedded_audio;
    /* Per-reference strength scaling value rows in DiT self-attention.
     * A negative value (-1) = engine default (use params->ref_strength for
     * this reference); 0..2 are explicit strengths. */
    float weight;
} h3_reference;

typedef enum {
    H3_REFERENCE_IMAGE_MATCH = 0,
    H3_REFERENCE_IMAGE_MAX = 1
} h3_reference_image_size;

typedef struct {
    int width;
    int height;
    int stride;
    const uint8_t *rgb;
    int frame_index;
    int frame_count;
    /* Non-negative only for an intermediate denoising preview. */
    int denoise_step;
    int denoise_steps;
} h3_frame;

typedef int (*h3_frame_callback)(const h3_frame *frame, void *opaque);
typedef int (*h3_progress_callback)(const char *phase, int completed, int total,
                                    void *opaque);

typedef struct {
    int width;
    int height;
    int frames;
    int steps;
    uint64_t seed;
    const char *output_path;
    /* Optional style-LoRA checkpoint. Its low-rank updates are merged into
     * the DiT transformer weights before generation. */
    const char *lora_path;
    float lora_scale;
    /* Denoising steps used with the LoRA. Zero follows the checkpoint
     * recommendation, a negative value keeps the requested step count, and
     * a positive value forces that many steps. Step-acceleration LoRAs are
     * trained for a small number of steps. */
    int lora_steps;
    /* Flow shift used with the LoRA. Zero keeps the checkpoint shift. */
    float lora_shift;
    const char *first_frame;
    const char *last_frame;
    const h3_reference *references;
    size_t reference_count;
    h3_reference_image_size reference_image_size;
    /* Strength of the ordered Ref2VA references: scales their value rows in
     * DiT self-attention, like ComfyUI's reference_strength. 1.0 is the exact
     * reference path, 0 ignores the references' appearance, 2 doubles it. */
    float ref_strength;
    /* Condition determinism for keyframe/Ref2VA visual condition rows, like
     * ComfyUI's visual_cond_noise_aug: the row is mixed as
     * `aug*latent + (1-aug)*gaussian` and its timestep is pinned at `aug`.
     * 0.999 (ComfyUI and h3.c default) adds 0.1% noise; 1.0 is fully exact.
     * Lower values make the conditioning progressively less deterministic. */
    float cond_aug;
    /* Evaluate one of every N denoiser steps. 1 is the close-reference path,
     * 2 is the validated fast path, and 3 is the aggressive fast path. */
    int denoise_reuse;
    /* Number of gate-ranked DiT residual blocks to retain. 50 is exact,
     * 45 is the validated fast setting, and 40 is more aggressive. */
    int dit_layers;
    /* Recompute the transformer core every N denoiser steps while refreshing
     * the timestep head each step. 1 is exact, 4 fast, and 6 aggressive. */
    int core_reuse;
    /* Pair adjacent horizontal video tokens through middle DiT blocks while
     * preserving their full-resolution residual. Early noisy evaluations use
     * a deeper reduced interval. This is a validated aggressive speed mode. */
    int token_reduction;
    /* Use one int8 activation scale per FC2 row and the M5 full-K kernel.
     * Faster, but more numerically aggressive than grouped int8. */
    int use_int8_row_fc2;
    /* Restore the released spatial RoPE grid at 256x256. The default applies
     * a visually validated half-scale grid only at that native canvas. */
    int use_reference_rope;
    /* Keep only two original BF16 DiT blocks in memory and overlap reading the
     * next block from the checkpoint with execution of the current block. */
    int ssd_streaming;
    /* Optional lower internal model canvas. Both must be zero (exact output
     * canvas) or valid same-aspect dimensions no larger than width/height. */
    int render_width;
    int render_height;
    /* Force the portable close-reference BF16/MPS MLP implementation instead
     * of the fastest validated native MLP supported by the current GPU. */
    int use_slower_bf16_mlp;
    /* Force the portable close-reference BF16 QKV projection. */
    int use_slower_bf16_qkv;
    /* Force the portable BF16 attention-output projection. */
    int use_slower_bf16_attention_output;
    /* Materialize row-major BF16 after SDPA before int8 quantization. */
    int use_slower_row_major_attention_output;
    /* Keep int8 projection-input quantization as standalone kernels. */
    int use_slower_unfused_int8_inputs;
    /* Keep Q/K norm and RoPE as a separate kernel after int8 QKV. */
    int use_slower_unfused_qkv_rope;
    /* Force scalar BF16 loads in the fused Q/K RMS reducer. */
    int use_slower_scalar_qkv_rms;
    /* Reread int8 dequantization scales from device memory per output. */
    int use_slower_uncached_int8_scales;
    /* Use the generic runtime-bound FC1 TensorOps K loop. */
    int use_slower_dynamic_fc1_k;
    /* Force the original 256-thread FC2 grouped activation quantizer. */
    int use_slower_grouped_quantizer;
    /* Decode and deliver one representative frame after every Euler step. */
    int preview_denoise;
    h3_frame_callback on_frame;
    h3_progress_callback on_progress;
    void *callback_opaque;
    /* Two-pass sampling. dump_latent stores the joint video/audio latent after
     * the first pass; init_latent seeds a second pass from that dump, which
     * must already carry this run's latent grid. Upscaling a draft belongs to
     * the released latent upscaler outside this engine: the engine never
     * resamples a latent. Both stay NULL for the single-pass path. */
    const char *dump_latent;
    const char *init_latent;
    /* Optional post-generation super resolution. Off by default, in which case
     * no VideoToolbox code runs at all. With H3_SUPERRES_HQ4 the engine writes
     * one extra 4x MP4 after the main output, from the in-memory decoded frames
     * plus the generated audio (no re-decode, no audio remux). */
    h3_superres_mode superres_mode;
    /* NULL means "not requested"; the CLI derives <stem>_hq4x.mp4. */
    const char *superres_output;
    /* H.264 CRF for the extra super-resolved MP4 only (the main output stays
     * at the engine default of 18). The 4x file is the master: it defaults to
     * 10 because HQ 4x's generated high frequencies are largely quantized
     * away at 18 (~39% sharpness retention vs ~92% at 10). */
    int superres_crf;
    /* Delivery derivative of the 4x master: lanczos down 2x, H.264 CRF 18
     * yuv420p, audio copied. NULL means "not requested"; the CLI derives
     * <stem>_hq2x.mp4. Downscaling before the CRF 18 encode lifts sharpness
     * retention from ~39% to ~85%, and the pass through the CRF 10 master
     * costs under 1% extra. */
    const char *superres_final;
    /* Output pixel format for the super-resolved MP4: "yuv420p" (default),
     * "yuv444p" or "yuv444p10le". NULL means yuv420p. The 10-bit 4:4:4 route
     * keeps the float scaler output's chroma and sub-8-bit gradients; x264's
     * CRF scale shifts with bit depth, so pair it with superres_crf 4-6. */
    const char *superres_pix_fmt;
    /* Deliver only the first decoded frame as a still image: skip the audio
     * decode and the MP4 encode. Without --frames 1 the engine runs the
     * smallest trained 22-frame decoder chunk and scores every frame. */
    int still;
    /* Single-latent-frame image mode (--still --frames 1): video weights at
     * video_t=1 with one dummy audio token, decoded through the non-resident
     * VAE path. The 22-frame decoder floor does not apply. */
    int image;
    /* Single-pass draft steps (ported from mmh3 --draft-steps). The first N
     * steps run on a canvas of half the width and height, then the clean
     * latent is enlarged by the released latent upscaler and the remaining
     * steps run at full size, re-seeded from the next sigma. Zero keeps the
     * existing two-pass path, which stays the default. */
    int draft_steps;
    /* Latent upscaler checkpoint used to enlarge the draft latent. Only read
     * when draft_steps > 0. */
    const char *latent_upscaler_path;
    /* Block-sparse DiT self-attention: one for Sol-Attn (mmh3 --attention
     * sol). Zero keeps the exact dense path. */
    int sparse_attention;
    /* Denoise step index (0-based) at which sparse attention starts. The first
     * `sparse_start` steps stay dense so the layout has settled before tiles
     * are routed. 0 sparsifies every step; the step count keeps every step
     * dense. */
    int sparse_start;
    /* Sol-Attn's routing threshold in standard deviations of the pooled
     * scores, in [0.5, 4]. Higher is sparser; 1.3 is the ComfyUI default and
     * zero selects it. The method is training-free, so this is the only knob
     * it has. */
    float sparse_tau;
    /* 0 keeps Sol-Attn; (0, 1] selects Spark-style fixed-budget Top-K routing
     * with this attention-density budget (0.1 is the Spark default). */
    float sparse_topk;
    /* 0: tail mass log|B|; 1: within-tile entropy at the pooled key. */
    int sparse_mass;
    /* 1: rebuild the tile layout per block/step with Spark-Attn reblock. */
    int sparse_reblock;
    /* Draft-steps canvas override. Zero means the historical default (half
     * the width and height of the delivery canvas, i.e. an exact 2x lift).
     * Non-zero gives the draft canvas in pixels (multiple of 32), enabling a
     * fractional lift such as 544x960 -> 768x1344 with the 2D resizer. */
    int draft_width;
    int draft_height;
    /* Sharpness tier for the in-engine 2D resizer, 1..6: 1 is most faithful
     * to the source latent, 6 is sharpest. Ignored by the 3D path. */
    int draft_sharpness;
    /* Sparse-tail refinements. All default off so existing runs stay unchanged.
     * Query-tail is Spark/ComfyUI's per-query pooled-key approximation. Fixed
     * blocks override the ratio budget; zero keeps ceil(sparse_topk * tiles).
     * Head-major output is used only when the surrounding int8 projection also
     * consumes head-major activations. */
    int sparse_tail_query;
    uint32_t sparse_topk_blocks;
    int sparse_output_head_major;
    /* Optional AdaLN-only LoRA checkpoint, for example Open-H3's Sharp curve
     * branches on a pruned adaln_t_table model. Kept separate from the main LoRA
     * so both can be active with independent strengths. */
    const char *adaln_lora_path;
    float adaln_lora_scale;
    /* Optional pruned safetensors file supplying adaln_t_table and the narrow
     * AdaLN projections while the main model directory supplies the core. */
    const char *adaln_curve_path;
} h3_params;

#define H3_PARAMS_DEFAULT { \
    H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT, H3_DEFAULT_FRAMES, H3_DEFAULT_STEPS, \
    UINT64_C(42), NULL, NULL, 1.0f, 0, 0.0f, NULL, NULL, NULL, 0, \
    H3_REFERENCE_IMAGE_MATCH, 1.0f, 0.999f, \
    1, H3_DEFAULT_DIT_LAYERS, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, \
    H3_SUPERRES_OFF, NULL, 10, NULL, NULL, 0, 0, 0, NULL, 0, 0, 0.0f, \
    0, 0, 0, 0, 0, 1, 0, 0, 0, NULL, 1.0f, NULL \
}

typedef struct {
    char name[128];
    char architecture[128];
    uint64_t physical_memory;
    uint64_t recommended_working_set;
    uint64_t max_buffer_length;
    int apple_gpu_family;
    int metal4;
    int unified_memory;
} h3_device_info;

typedef struct {
    uint64_t bytes;
    uint64_t tensor_bytes;
    size_t files;
    size_t tensors;
} h3_component_info;

typedef struct {
    h3_component_info text_encoder;
    h3_component_info fl2va_transformer;
    h3_component_info ref2va_transformer;
    h3_component_info video_vae;
    h3_component_info audio_vae;
} h3_model_info;

struct h3_result {
    int width;
    int height;
    int frames;
    int fps;
    int sample_rate;
    uint64_t seed;
};

/* Load model metadata and initialize the Metal device. Weights remain unmapped. */
h3_ctx *h3_load_dir(const char *model_dir);
void h3_free(h3_ctx *ctx);

const char *h3_last_error(const h3_ctx *ctx);
const h3_device_info *h3_device(const h3_ctx *ctx);
const h3_model_info *h3_model(const h3_ctx *ctx);

/* Interactive-session reuse. Disabled by default so one-shot callers retain
 * the original phase-by-phase memory lifetime. */
void h3_cache_set_enabled(h3_ctx *ctx, int enabled);
void h3_cache_clear(h3_ctx *ctx);
void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info);

/* Generate media, delivering decoded frames incrementally through on_frame. */
h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params);
void h3_result_free(h3_result *result);

#ifdef __cplusplus
}
#endif
#endif
