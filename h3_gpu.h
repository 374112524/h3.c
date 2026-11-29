#ifndef H3_GPU_H
#define H3_GPU_H

#include <stddef.h>
#include <stdint.h>

typedef struct h3_gpu h3_gpu;
typedef struct h3_gpu_tensor h3_gpu_tensor;

typedef enum {
    H3_GPU_F32 = 0,
    H3_GPU_BF16,
    H3_GPU_I8,
    H3_GPU_U32
} h3_gpu_dtype;

typedef struct {
    uint64_t allocated_bytes;
    uint64_t live_bytes;
    uint64_t peak_live_bytes;
    uint64_t tensor_allocations;
    uint64_t direct_dispatches;
    uint64_t mps_linear_dispatches;
    uint64_t mps_conv_dispatches;
    uint64_t mps_sdpa_dispatches;
    uint64_t blit_copies;
    uint64_t submissions;
    uint64_t signal_waits;
    double command_encode_seconds;
    double command_wait_seconds;
    /* Root MTLCommandBuffer timestamps; MPSGraph may schedule child buffers,
     * so command_wait_seconds is the complete turnaround measurement. */
    double gpu_seconds;
    /* Time spent blocked in h3_gpu_signal_wait. The pipelined tile path
     * commits with continue_signal and never submits per tile, so this is the
     * only place its unhidden GPU stall is visible. */
    double signal_wait_seconds;
} h3_gpu_stats;

h3_gpu *h3_gpu_create(const char *shader_source_path,
                      char *error, size_t error_size);
void h3_gpu_free(h3_gpu *gpu);
int h3_gpu_is_m5(const h3_gpu *gpu);
int h3_gpu_has_nax_mlp(const h3_gpu *gpu);
int h3_gpu_has_int8_mlp(const h3_gpu *gpu);

h3_gpu_tensor *h3_gpu_tensor_new_f32(h3_gpu *gpu, size_t elements);
h3_gpu_tensor *h3_gpu_tensor_new_bf16(h3_gpu *gpu, size_t elements);
h3_gpu_tensor *h3_gpu_tensor_new_i8(h3_gpu *gpu, size_t elements);
h3_gpu_tensor *h3_gpu_tensor_from_f32(h3_gpu *gpu, const float *values,
                                      size_t elements);
h3_gpu_tensor *h3_gpu_tensor_from_bf16(h3_gpu *gpu, const uint16_t *values,
                                       size_t elements);
h3_gpu_tensor *h3_gpu_tensor_from_u32(h3_gpu *gpu, const uint32_t *values,
                                      size_t elements);
h3_gpu_tensor *h3_gpu_tensor_from_i8(h3_gpu *gpu, const int8_t *values,
                                     size_t elements);
/* Allocate shared Metal storage and pread BF16 payload directly into it. */
h3_gpu_tensor *h3_gpu_tensor_load_bf16(h3_gpu *gpu, const char *path,
                                       uint64_t file_offset, size_t elements);
h3_gpu_tensor *h3_gpu_tensor_load_f32(h3_gpu *gpu, const char *path,
                                      uint64_t file_offset, size_t elements);
h3_gpu_tensor *h3_gpu_tensor_load_i8(h3_gpu *gpu, const char *path,
                                     uint64_t file_offset, size_t elements);
/* Fill an existing shared BF16 buffer from a file. The tensor and its
 * accounting are unchanged, so this may run on an I/O thread while another
 * tensor is in flight on the GPU. */
int h3_gpu_tensor_read_file_bf16(h3_gpu_tensor *tensor, const char *path,
                                 uint64_t file_offset, size_t elements,
                                 char *error, size_t error_size);
/* As above, but ask Darwin to avoid retaining a second copy in the file cache.
 * Intended for large sequential weight streams whose destination is the only
 * useful resident copy. */
int h3_gpu_tensor_stream_file_bf16(h3_gpu_tensor *tensor, const char *path,
                                   uint64_t file_offset, size_t elements,
                                   char *error, size_t error_size);
void h3_gpu_tensor_free(h3_gpu_tensor *tensor);
size_t h3_gpu_tensor_elements(const h3_gpu_tensor *tensor);
h3_gpu_dtype h3_gpu_tensor_dtype(const h3_gpu_tensor *tensor);
int h3_gpu_tensor_read_f32(const h3_gpu_tensor *tensor, float *values,
                           size_t elements);
int h3_gpu_tensor_read_f32_range(const h3_gpu_tensor *tensor,
                                 size_t source_offset, float *values,
                                 size_t elements);
int h3_gpu_tensor_read_bf16(const h3_gpu_tensor *tensor, uint16_t *values,
                            size_t elements);
int h3_gpu_tensor_write_f32(h3_gpu_tensor *tensor, const float *values,
                            size_t elements);
int h3_gpu_tensor_write_f32_range(h3_gpu_tensor *tensor,
                                  size_t destination_offset,
                                  const float *values, size_t elements);
int h3_gpu_tensor_write_bf16(h3_gpu_tensor *tensor, const uint16_t *values,
                             size_t elements);
int h3_gpu_tensor_read_i8_range(const h3_gpu_tensor *tensor,
                                size_t source_offset, int8_t *values,
                                size_t elements);
int h3_gpu_tensor_write_i8_range(h3_gpu_tensor *tensor,
                                 size_t destination_offset,
                                 const int8_t *values, size_t elements);
int h3_gpu_tensor_write_bf16_range(h3_gpu_tensor *tensor,
                                   size_t destination_offset,
                                   const uint16_t *values, size_t elements);

int h3_gpu_begin(h3_gpu *gpu);
/* Commit the current command buffer without waiting, then continue encoding on
 * the same ordered queue. h3_gpu_submit() waits and validates the whole chain. */
int h3_gpu_continue(h3_gpu *gpu);
/* Completion signal for pipelined consumers. A tile-sized producer commits with
 * h3_gpu_continue_signal() and a consumer thread waits on the returned signal
 * while the producer keeps encoding further command buffers. */
typedef struct h3_gpu_signal h3_gpu_signal;
h3_gpu_signal *h3_gpu_signal_create(void);
void h3_gpu_signal_free(h3_gpu_signal *signal);
/* Blocks until the signaled command buffer finishes; returns 0 on GPU error. */
int h3_gpu_signal_wait(h3_gpu *gpu, h3_gpu_signal *signal);
/* Like h3_gpu_continue(), but posts the signal once the committed buffer (and
 * any MPSGraph children it scheduled) has completed. */
int h3_gpu_continue_signal(h3_gpu *gpu, h3_gpu_signal *signal);
int h3_gpu_submit(h3_gpu *gpu);
const char *h3_gpu_error(const h3_gpu *gpu);
int h3_gpu_get_stats(const h3_gpu *gpu, h3_gpu_stats *stats);
/* Optional benchmark labels. With H3_PROFILE set, marks and context teardown
 * print wall time alongside command-buffer GPU time and allocation counters. */
void h3_gpu_profile_set_label(h3_gpu *gpu, const char *label);
void h3_gpu_profile_mark(h3_gpu *gpu, const char *phase);

int h3_gpu_linear_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t rows,
                      uint32_t input_dim, uint32_t output_dim);
/* Merge a low-rank update into a BF16 weight matrix. The down matrix holds
 * [rows, rank] and the up matrix holds [columns, rank]. The weight may be
 * updated in place. */
int h3_gpu_lora_merge_bf16(h3_gpu *gpu, h3_gpu_tensor *weight,
                           const h3_gpu_tensor *down,
                           const h3_gpu_tensor *up, uint32_t rows,
                           uint32_t columns, uint32_t rank, float scale);
int h3_gpu_patch_linear_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim);
int h3_gpu_patch_linear_bf16_offset(
                             h3_gpu *gpu, h3_gpu_tensor *output,
                             size_t output_offset,
                             const h3_gpu_tensor *input, size_t input_offset,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim);
int h3_gpu_patch_linear_bf16_map(
                             h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias,
                             const h3_gpu_tensor *row_map,
                             uint32_t output_rows, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim);
int h3_gpu_silu_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input, uint32_t elements);
int h3_gpu_cast_f32_to_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                            const h3_gpu_tensor *input, uint32_t elements);
int h3_gpu_cast_bf16_to_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                            const h3_gpu_tensor *input, uint32_t elements);
/* Weight-precision screening: round an F32 tensor in place onto the BF16 grid
 * (round-to-nearest-even) or, for int8, onto each row's symmetric int8 grid.
 * Encoded in order, so callers may round a tensor that earlier kernels in the
 * same command buffer just produced. */
int h3_gpu_weight_bf16_round_f32(h3_gpu *gpu, h3_gpu_tensor *tensor,
                                 uint32_t elements);
int h3_gpu_weight_int8_round_f32(h3_gpu *gpu, h3_gpu_tensor *tensor,
                                 uint32_t rows, uint32_t columns);
int h3_gpu_copy_bf16(h3_gpu *gpu, h3_gpu_tensor *destination,
                     size_t destination_offset,
                     const h3_gpu_tensor *source, size_t source_offset,
                     size_t elements);
int h3_gpu_copy_f32(h3_gpu *gpu, h3_gpu_tensor *destination,
                    size_t destination_offset,
                    const h3_gpu_tensor *source, size_t source_offset,
                    size_t elements);
int h3_gpu_rms_norm_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input,
                        const h3_gpu_tensor *weight, uint32_t rows,
                        uint32_t width, float epsilon);
int h3_gpu_adaln_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *input,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t width, uint32_t slots, uint32_t shift_slot,
                     uint32_t scale_slot, float epsilon);
int h3_gpu_gate_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *residual,
                    const h3_gpu_tensor *branch,
                    const h3_gpu_tensor *modulation,
                    const h3_gpu_tensor *row_map, uint32_t rows,
                    uint32_t width, uint32_t slots, uint32_t gate_slot);
int h3_gpu_qkv_rope_f32(h3_gpu *gpu, h3_gpu_tensor *query,
                        h3_gpu_tensor *key, h3_gpu_tensor *value,
                        const h3_gpu_tensor *qkv,
                        const h3_gpu_tensor *q_norm,
                        const h3_gpu_tensor *k_norm,
                        const h3_gpu_tensor *rope_cos,
                        const h3_gpu_tensor *rope_sin, uint32_t sequence,
                        uint32_t heads, uint32_t head_dim,
                        uint32_t rope_half, float epsilon);
int h3_gpu_sdpa_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                    const h3_gpu_tensor *value, uint32_t sequence,
                    uint32_t heads, uint32_t head_dim, float scale);
int h3_gpu_swiglu_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *fused, uint32_t rows,
                      uint32_t width);
/* Heun PEC corrector: sample = previous + delta * 0.5 * (v_prev + v_now). */
int h3_gpu_heun_correct_f32(h3_gpu *gpu, h3_gpu_tensor *sample,
                            size_t sample_offset,
                            const h3_gpu_tensor *previous,
                            const h3_gpu_tensor *v_previous,
                            const h3_gpu_tensor *v_current,
                            uint32_t elements, float delta);
/* Adaptive-skip metrics: squared norm of an F32 buffer, and squared norm of
 * the difference of two F32 buffers, as per-threadgroup partials. The offset
 * selects the slice that starts after any packed conditioning rows. */
int h3_gpu_norm2_f32(h3_gpu *gpu, const h3_gpu_tensor *x,
                     h3_gpu_tensor *partials, uint32_t offset,
                     uint32_t elements, uint32_t *groups);
int h3_gpu_diff_norm2_f32(h3_gpu *gpu, const h3_gpu_tensor *current,
                          const h3_gpu_tensor *previous,
                          h3_gpu_tensor *partials, uint32_t offset,
                          uint32_t elements, uint32_t *groups);
int h3_gpu_scale_add_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                         const h3_gpu_tensor *residual,
                         const h3_gpu_tensor *branch,
                         const h3_gpu_tensor *scale, uint32_t rows,
                         uint32_t width);
int h3_gpu_layer_norm_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *input,
                          const h3_gpu_tensor *weight,
                          const h3_gpu_tensor *bias, uint32_t rows,
                          uint32_t width, float epsilon);
int h3_gpu_video_qkv_rope_f32(h3_gpu *gpu, h3_gpu_tensor *query,
                              h3_gpu_tensor *key, h3_gpu_tensor *value,
                              const h3_gpu_tensor *qkv,
                              const h3_gpu_tensor *rope_cos,
                              const h3_gpu_tensor *rope_sin,
                              uint32_t sequence, uint32_t heads,
                              uint32_t head_dim, uint32_t rope_half,
                              float epsilon);
int h3_gpu_video_qkv_rope_bf16(h3_gpu *gpu, h3_gpu_tensor *query,
                               h3_gpu_tensor *key, h3_gpu_tensor *value,
                               const h3_gpu_tensor *qkv,
                               const h3_gpu_tensor *rope_cos,
                               const h3_gpu_tensor *rope_sin,
                               uint32_t sequence, uint32_t heads,
                               uint32_t head_dim, uint32_t rope_half,
                               float epsilon);
int h3_gpu_scale_add_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *residual,
                          const h3_gpu_tensor *branch,
                          const h3_gpu_tensor *scale, uint32_t rows,
                          uint32_t width);
/* Scale the value rows of an attention tensor in place by a scalar, for the
 * reference-strength knob. `value` is [tokens, heads*head_dim] when the QKV
 * path wrote row-major, or [heads, tokens, head_dim] when it wrote head-major
 * (as reported by h3_gpu_head_major_attention_inputs()). Rows [begin, end)
 * are the reference tokens; every other row is left untouched. */
int h3_gpu_scale_value_rows_bf16(h3_gpu *gpu, h3_gpu_tensor *value,
                                 uint32_t tokens, uint32_t heads,
                                 uint32_t head_dim, uint32_t begin,
                                 uint32_t end, float strength);

/* H3 AudioVAE uses time-major [batch,length,channels] activations and stores
 * Conv1d/ConvTranspose1d weights in PyTorch OIK/IOK order respectively. */
int h3_gpu_conv1d_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t padding, uint32_t dilation);
int h3_gpu_conv1d_stride_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding,
                      uint32_t dilation);
int h3_gpu_conv_transpose1d_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding);
int h3_gpu_weight_norm_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *vector,
                           const h3_gpu_tensor *magnitude,
                           uint32_t outer, uint32_t inner);
int h3_gpu_add_scaled_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *left,
                          const h3_gpu_tensor *right, float left_scale,
                          float right_scale, uint32_t elements);
int h3_gpu_alias_free_snake_f32(
                          h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *input,
                          const h3_gpu_tensor *alpha_log,
                          const h3_gpu_tensor *beta_log,
                          const h3_gpu_tensor *upsample_filter,
                          const h3_gpu_tensor *downsample_filter,
                          uint32_t batch, uint32_t length,
                          uint32_t channels);
int h3_gpu_snake1d_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                       const h3_gpu_tensor *input,
                       const h3_gpu_tensor *alpha, uint32_t batch,
                       uint32_t length, uint32_t channels);
int h3_gpu_audio_qkv_split_f32(h3_gpu *gpu,
                       h3_gpu_tensor *query, h3_gpu_tensor *key,
                       h3_gpu_tensor *value, const h3_gpu_tensor *qkv,
                       const h3_gpu_tensor *q_bias,
                       const h3_gpu_tensor *k_bias,
                       const h3_gpu_tensor *v_bias, uint32_t batch,
                       uint32_t length, uint32_t heads,
                       uint32_t head_dim);
int h3_gpu_sdpa_causal_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                       const h3_gpu_tensor *query,
                       const h3_gpu_tensor *key,
                       const h3_gpu_tensor *value, uint32_t batch,
                       uint32_t sequence, uint32_t heads,
                       uint32_t head_dim, float scale);
int h3_gpu_audio_attention_pool_f32(h3_gpu *gpu,
                       h3_gpu_tensor *output,
                       const h3_gpu_tensor *attended, uint32_t batch,
                       uint32_t length, uint32_t heads,
                       uint32_t head_dim, uint32_t output_dim);
int h3_gpu_geglu_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *gate,
                     const h3_gpu_tensor *linear, uint32_t elements);
int h3_gpu_clip_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input, uint32_t elements,
                    float minimum, float maximum);

/* Visual-VAE encoder tensors use channels-last [B,T,H,W,C] storage. Spatial
 * padding reflects pixels while temporal front padding is zero-filled. */
int h3_gpu_vae_encoder_pad_f32(
                    h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input, uint32_t batch,
                    uint32_t depth, uint32_t height, uint32_t width,
                    uint32_t channels, uint32_t depth_front,
                    uint32_t height_before, uint32_t height_after,
                    uint32_t width_before, uint32_t width_after);
int h3_gpu_conv3d_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width);
/* Same convolution with symmetric zero padding on every axis (the latent
 * upscaler's 3x3x3 residual blocks). */
int h3_gpu_conv3d_padded_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t pad_depth,
                      uint32_t pad_height, uint32_t pad_width);
/* Latent-upscaler group norm + SiLU with whole-clip statistics, one group per
 * channel group, channels-last [batch, depth, height, width, channels]. */
int h3_gpu_latent_group_norm_silu_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t channels, uint32_t groups, float epsilon);
/* Latent-upscaler depthwise temporal convolution: one group per channel,
 * odd kernel along the depth axis, zero padded. Channels-last
 * [batch, depth, height, width, channels]; weight is [channels][kernel]. */
int h3_gpu_depthwise_conv3d_temporal_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t channels, uint32_t kernel);
/* Latent-upscaler per-frame spatial bilinear 2x enlargement
 * (align_corners = false, edge clamped), channels-last. */
int h3_gpu_resize_bilinear2x_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t channels);
/* Arbitrary-target bilinear resize (align_corners=false) for the 2D resizer. */
int h3_gpu_resize_bilinear_ex_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, uint32_t depth,
                      uint32_t height, uint32_t width,
                      uint32_t out_height, uint32_t out_width,
                      uint32_t channels);
/* 2D resizer ResBlockEmb modulation: data = SiLU(data*(1+scale)+shift). */
int h3_gpu_modulate_silu_f32(h3_gpu *gpu, h3_gpu_tensor *data,
                      const h3_gpu_tensor *scale, const h3_gpu_tensor *shift,
                      uint32_t elements, uint32_t channels);
/* 2D resizer per-frame GroupNorm without SiLU (ResBlockEmb out_norm). */
int h3_gpu_up2d_group_norm_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                      uint32_t frames, uint32_t height, uint32_t width,
                      uint32_t channels, uint32_t groups, float epsilon);
int h3_gpu_vae_encoder_group_norm_silu_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t channels, uint32_t groups, float epsilon);

/* Sol-Attn, the block-sparse self-attention of mmh3 (see h3_sparse.h). The
 * sequence is cut into tiles of h3_sparse_block tokens, and a (head, query
 * tile) row of the routing tables lives at head * tiles + tile.
 *
 * The four calls run in order: the pooled per-tile statistics, the key
 * centering, the routing, and the attention itself. `routes` holds the routed
 * tile indices per row (storage for the 16-bit values, allocated with
 * h3_gpu_tensor_new_bf16), `counts` the number of them per row (storage for
 * uint32, allocated with h3_gpu_tensor_new_f32), and `tails` the pooled
 * softmax state per row: h3_sparse_head values, then the maximum and the
 * weight sum. */
#define H3_SPARSE_BLOCK 64
#define H3_SPARSE_HEAD 128
/* The most tiles a routing threadgroup scores in threadgroup memory. */
#define H3_SPARSE_MAX_TILES 2048

typedef struct {
    uint32_t tokens;
    uint32_t heads;
    uint32_t tiles;
    uint32_t sink_key_begin;
    uint32_t sink_key_end;
    uint32_t sink_query_begin;
    uint32_t sink_query_end;
    float tau;
    float log2_scale;
    /* 0: q/k/v are [token,head,dim]; 1: [head,token,dim]. Keep in sync with
     * struct h3_sparse_args in h3_shaders.metal. */
    uint32_t head_major;
    /* 0: Sol-Attn's tau * std routing. >0: Spark-style fixed budget, the
     * fraction of key tiles routed per (head, query tile). */
    float topk_ratio;
    /* 0: a tail tile carries the mass log|B| of its key count (Sol-Attn and
     * the Spark "none" variant). 1: it carries the within-tile log-sum-exp of
     * the pooled key against the tile's own keys, i.e. the entropy of that
     * softmax, the Spark "bias_only" tail. */
    uint32_t key_mass;
    /* 1: the sequence has been reblocked, so the self/adjacent shortcut no
     * longer means anything spatially and query rows are permuted. */
    uint32_t reblock;
    /* 0: one pooled-query tail per 64-query tile (legacy). 1: score the pooled
     * tail for every real query inside the attention kernel, without expanding
     * the tail buffer. This is Spark/ComfyUI's default query granularity. */
    uint32_t tail_query;
    /* 0: row-major [token,head,dim] output. 1: [head,token,dim], directly
     * consumable by the int8 head-major attention output projection. */
    uint32_t output_head_major;
    /* Optional fixed Top-K block count. Zero keeps the ratio budget. */
    uint32_t topk_blocks;
    /* Opt-in Spark global-anchor Reweight. The virtual tail summarizes each
     * tile around the mean target-video query instead of its plain tile mean. */
    uint32_t reweight;
    uint32_t video_begin;
    uint32_t video_end;
} h3_sparse_args;

int h3_gpu_sparse_pool_bf16(h3_gpu *gpu, h3_gpu_tensor *pooled_query,
                            h3_gpu_tensor *pooled_key,
                            h3_gpu_tensor *pooled_value,
                            const h3_gpu_tensor *query,
                            const h3_gpu_tensor *key,
                            const h3_gpu_tensor *value,
                            const h3_sparse_args *args);
int h3_gpu_sparse_center_keys_f32(h3_gpu *gpu, h3_gpu_tensor *pooled_key,
                                  h3_gpu_tensor *key_mean,
                                  h3_gpu_tensor *key_variance,
                                  const h3_sparse_args *args);
int h3_gpu_sparse_tail_cast_bf16(h3_gpu *gpu,
                                 const h3_gpu_tensor *pooled_key,
                                 const h3_gpu_tensor *pooled_value,
                                 const h3_gpu_tensor *key_mean,
                                 h3_gpu_tensor *tail_key,
                                 h3_gpu_tensor *tail_value,
                                 const h3_sparse_args *args);
/* Per-(head, tile) log-mass of the pooled key against the tile's own keys,
 * written before the key centering so the summary sees uncentered keys. */
int h3_gpu_sparse_key_mass_f32(h3_gpu *gpu, h3_gpu_tensor *key_mass,
                               const h3_gpu_tensor *key,
                               const h3_gpu_tensor *pooled_key,
                               const h3_sparse_args *args);
/* Spark global-anchor Reweight: mean target-video query, then per-tile
 * anchor-softmax weighted K/V summaries and log-mass for the virtual tail. */
int h3_gpu_sparse_reweight_f32(h3_gpu *gpu,
                               const h3_gpu_tensor *query,
                               const h3_gpu_tensor *key,
                               const h3_gpu_tensor *value,
                               h3_gpu_tensor *anchor,
                               h3_gpu_tensor *weighted_key,
                               h3_gpu_tensor *weighted_value,
                               h3_gpu_tensor *weighted_mass,
                               const h3_gpu_tensor *query_perm,
                               const h3_sparse_args *args);
int h3_gpu_sol_route_f32(h3_gpu *gpu, h3_gpu_tensor *routes,
                         h3_gpu_tensor *counts, h3_gpu_tensor *tails,
                         const h3_gpu_tensor *pooled_query,
                         const h3_gpu_tensor *pooled_key,
                         const h3_gpu_tensor *pooled_value,
                         const h3_gpu_tensor *key_variance,
                         const h3_gpu_tensor *key_mass,
                         const h3_sparse_args *args);
/* Spark-style fixed-budget variant of the route pass. Same buffers and output
 * contract as h3_gpu_sol_route_f32; args->topk_ratio selects the budget. */
int h3_gpu_topk_route_f32(h3_gpu *gpu, h3_gpu_tensor *routes,
                          h3_gpu_tensor *counts, h3_gpu_tensor *tails,
                          const h3_gpu_tensor *pooled_query,
                          const h3_gpu_tensor *pooled_key,
                          const h3_gpu_tensor *pooled_value,
                          const h3_gpu_tensor *key_variance,
                          const h3_gpu_tensor *key_mass,
                          const h3_sparse_args *args);

/* Spark-Attn reblock: rebuild the video token layout so each 64-token attention
 * tile holds tokens that interact alike, then hand back permuted Q/K/V plus the
 * per-head query permutation the attention kernel writes output through. See
 * the kernel comments in h3_shaders.metal; the measurement is in
 * outputs/spark_full/VERDICT.md. */
typedef struct {
    uint32_t tokens;
    uint32_t heads;
    uint32_t start;
    uint32_t region;
    uint32_t head_major;
    uint32_t nodes;
    uint32_t node_base;
    uint32_t stride;
    /* Tokens the tree partitions; the region's remainder keeps its position. */
    uint32_t span;
    float ridge;
} h3_reblock_args;

/* `tables` holds three int32 arrays of `table_stride` entries each (offsets,
 * counts, left capacities) laid out level by level; the layout arrays say how
 * many nodes each level has and where its entries start. Every buffer is
 * allocated by the caller so one canvas reuses them across blocks and steps.
 * `q_reuse_k=1` builds only the K/V tree and uses it for Q as well (Spark's
 * shipped layout); 0 is the verified independent two-tree form. */
int h3_gpu_reblock_build(h3_gpu *gpu, const h3_gpu_tensor *query,
                         const h3_gpu_tensor *key,
                         const h3_gpu_tensor *value,
                         h3_gpu_tensor *query_out, h3_gpu_tensor *key_out,
                         h3_gpu_tensor *value_out,
                         h3_gpu_tensor *perm_query, h3_gpu_tensor *perm_key,
                         h3_gpu_tensor *m2,
                         h3_gpu_tensor *idx, h3_gpu_tensor *tmp,
                         h3_gpu_tensor *node_v, h3_gpu_tensor *node_w,
                         h3_gpu_tensor *node_bias, h3_gpu_tensor *node_mean,
                         h3_gpu_tensor *projection,
                         h3_gpu_tensor *tables, uint32_t table_stride,
                         const uint32_t *level_nodes,
                         const uint32_t *level_bases, uint32_t levels,
                         uint32_t tokens, uint32_t heads, uint32_t start,
                         uint32_t region, int head_major, int q_reuse_k,
                         float ridge);

/* Gather Q/K/V through an already-built pair of Reblock permutations. */
int h3_gpu_reblock_gather(h3_gpu *gpu, const h3_gpu_tensor *query,
                          const h3_gpu_tensor *key, const h3_gpu_tensor *value,
                          h3_gpu_tensor *query_out, h3_gpu_tensor *key_out,
                          h3_gpu_tensor *value_out,
                          const h3_gpu_tensor *perm_query,
                          const h3_gpu_tensor *perm_key,
                          uint32_t tokens, uint32_t heads, int head_major,
                          int q_reuse_k);

/* The sparse attention kernel: one-pass bf16 tensor-core (simdgroup_matrix)
 * attention over the routed tiles, merged with the pooled tail. P is rounded
 * to bf16, V is read directly, and the online-softmax output lives in plain
 * registers. One threadgroup of 256 threads covers a 64-row query tile. */
/* `query_perm` is [head][token] int32 in F32-sized storage: when the sparse
 * pass runs on a reblocked layout, the output row for permuted token `t` is
 * `perm[head][t]`. Pass NULL (or a zeroed args->reblock) for the plain layout. */
int h3_gpu_sparse_attention_simdmat_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                                 const h3_gpu_tensor *query,
                                 const h3_gpu_tensor *key,
                                 const h3_gpu_tensor *value,
                                 const h3_gpu_tensor *routes,
                                 const h3_gpu_tensor *counts,
                                 const h3_gpu_tensor *tails,
                                 const h3_gpu_tensor *key_mean,
                                 const h3_gpu_tensor *query_perm,
                                 const h3_gpu_tensor *pooled_key,
                                 const h3_gpu_tensor *pooled_value,
                                 const h3_gpu_tensor *key_mass,
                                 const h3_gpu_tensor *weighted_key,
                                 const h3_gpu_tensor *weighted_value,
                                 const h3_gpu_tensor *weighted_mass,
                                 const h3_sparse_args *args);

/* Portable BF16 storage path. Arithmetic accumulates in F32 and rounds at
 * operation boundaries, matching the released checkpoint's compute dtype. */
int h3_gpu_linear_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                       const h3_gpu_tensor *input,
                       const h3_gpu_tensor *weight,
                       const h3_gpu_tensor *bias, uint32_t rows,
                       uint32_t input_dim, uint32_t output_dim);
/* VAE TensorOps projection + bias + scaled residual epilogue. */
int h3_gpu_video_vae_linear_residual_bf16(
                                     h3_gpu *gpu,
                                     const h3_gpu_tensor *input,
                                     const h3_gpu_tensor *weight,
                                     const h3_gpu_tensor *bias,
                                     const h3_gpu_tensor *residual,
                                     const h3_gpu_tensor *scale,
                                     h3_gpu_tensor *output,
                                     uint32_t rows, uint32_t input_dim,
                                     uint32_t output_dim);
/* VAE TensorOps FC1 + bias + SwiGLU, without materializing the FC1 tensor. */
int h3_gpu_video_vae_fc1_swiglu_bf16(h3_gpu *gpu,
                                     h3_gpu_tensor *output,
                                     const h3_gpu_tensor *input,
                                     const h3_gpu_tensor *weight,
                                     const h3_gpu_tensor *bias,
                                     uint32_t rows, uint32_t input_dim,
                                     uint32_t hidden_dim);
int h3_gpu_mlp_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *fc1_weight,
                    const h3_gpu_tensor *fc2_weight, uint32_t rows,
                    uint32_t input_dim, uint32_t hidden_dim,
                    uint32_t output_dim);
/* Experimental M5 Metal 4 paired FC1/SwiGLU plus direct FC2 path. Available
 * only when the context was created with H3_NAX=mlp. */
int h3_gpu_mlp_nax_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                        h3_gpu_tensor *activated,
                        const h3_gpu_tensor *input,
                        const h3_gpu_tensor *fc1_weight,
                        const h3_gpu_tensor *fc2_weight, uint32_t rows,
                        uint32_t input_dim, uint32_t hidden_dim,
                        uint32_t output_dim);
/* Experimental M5 Metal 4 int8 MLP. Weights use one F32 scale per output
 * channel; activations are quantized dynamically with one F32 scale per row. */
int h3_gpu_quantize_weight_int8(h3_gpu *gpu, h3_gpu_tensor *output,
                                h3_gpu_tensor *scales,
                                const h3_gpu_tensor *input, uint32_t rows,
                                uint32_t columns);
/* In-place normalized Hadamard rotation over contiguous 128-channel K blocks. */
int h3_gpu_hadamard_rotate_bf16_blocks128(h3_gpu *gpu, h3_gpu_tensor *weight,
                                         uint32_t rows, uint32_t columns);
int h3_gpu_hadamard_rotate_bf16_qkv(h3_gpu *gpu, h3_gpu_tensor *weight,
                                   uint32_t rows, uint32_t columns);
int h3_gpu_linear_int8_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t input_dim,
                            uint32_t output_dim,
                            int use_slower_uncached_int8_scales);
/* Consume SDPA's native [head,row,dimension] BF16 layout without a full
 * BF16 transpose, gathering directly into the projection's row-major int8. */
int h3_gpu_linear_int8_head_major_bf16(
                            h3_gpu *gpu, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t heads,
                            uint32_t head_dim, uint32_t output_dim);
int h3_gpu_mlp_int8_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                         h3_gpu_tensor *activated,
                         h3_gpu_tensor *quantized_activation,
                         h3_gpu_tensor *activation_scales,
                         const h3_gpu_tensor *input,
                         const h3_gpu_tensor *fc1_weight,
                         const h3_gpu_tensor *fc1_scales,
                         const h3_gpu_tensor *fc2_weight,
                         const h3_gpu_tensor *fc2_scales,
                         const h3_gpu_tensor *fc1_bf16,
                         const h3_gpu_tensor *fc2_bf16, uint32_t rows,
                         uint32_t input_dim, uint32_t hidden_dim,
                         uint32_t output_dim,
                         int use_slower_grouped_quantizer,
                         int use_slower_dynamic_fc1_k,
                         int use_int8_row_fc2,
                         int input_is_quantized);
int h3_gpu_silu_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *input, uint32_t elements);
int h3_gpu_rms_norm_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                         const h3_gpu_tensor *input,
                         const h3_gpu_tensor *weight, uint32_t rows,
                         uint32_t width, float epsilon);
int h3_gpu_layer_norm_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *input,
                           const h3_gpu_tensor *weight,
                           const h3_gpu_tensor *bias, uint32_t rows,
                           uint32_t width, float epsilon);
int h3_gpu_gelu_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *input, uint32_t elements,
                     int approximate);
int h3_gpu_vision_qkv_rope_bf16(
                     h3_gpu *gpu, h3_gpu_tensor *query,
                     h3_gpu_tensor *key, h3_gpu_tensor *value,
                     const h3_gpu_tensor *qkv,
                     const h3_gpu_tensor *rope_cos,
                     const h3_gpu_tensor *rope_sin, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim,
                     uint32_t rope_half);
int h3_gpu_adaln_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *norm_weight,
                      const h3_gpu_tensor *modulation,
                      const h3_gpu_tensor *row_map, uint32_t rows,
                      uint32_t width, uint32_t slots, uint32_t shift_slot,
                      uint32_t scale_slot, float epsilon);
int h3_gpu_adaln_bf16_offset(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, size_t input_offset,
                      const h3_gpu_tensor *norm_weight,
                      const h3_gpu_tensor *modulation,
                      const h3_gpu_tensor *row_map, uint32_t rows,
                      uint32_t width, uint32_t slots, uint32_t shift_slot,
                      uint32_t scale_slot, float epsilon);
int h3_gpu_adaln_linear_bf16(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      h3_gpu_tensor *inverse,
                      const h3_gpu_tensor *input, size_t input_offset,
                      const h3_gpu_tensor *norm_weight,
                      const h3_gpu_tensor *modulation,
                      const h3_gpu_tensor *row_map,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t rows,
                      uint32_t width, uint32_t output_dim, uint32_t slots,
                      uint32_t shift_slot, uint32_t scale_slot,
                      float epsilon);
int h3_gpu_gate_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t width, uint32_t slots, uint32_t gate_slot);
int h3_gpu_gate_adaln_bf16(
                     h3_gpu *gpu, h3_gpu_tensor *gated_residual,
                     h3_gpu_tensor *output,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *gate_modulation,
                     const h3_gpu_tensor *norm_modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t width, uint32_t slots, uint32_t gate_slot,
                     uint32_t shift_slot, uint32_t scale_slot,
                     float epsilon);
int h3_gpu_gate_adaln_quantize_int8(
                     h3_gpu *gpu, h3_gpu_tensor *gated_residual,
                     h3_gpu_tensor *quantized_output,
                     h3_gpu_tensor *quantized_scales,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *gate_modulation,
                     const h3_gpu_tensor *norm_modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t padded_rows, uint32_t width, uint32_t slots,
                     uint32_t gate_slot, uint32_t shift_slot,
                     uint32_t scale_slot, float epsilon);
int h3_gpu_qkv_rope_bf16(h3_gpu *gpu, h3_gpu_tensor *query,
                         h3_gpu_tensor *key, h3_gpu_tensor *value,
                         const h3_gpu_tensor *qkv,
                         const h3_gpu_tensor *q_norm,
                         const h3_gpu_tensor *k_norm,
                         const h3_gpu_tensor *rope_cos,
                         const h3_gpu_tensor *rope_sin, uint32_t sequence,
                         uint32_t heads, uint32_t head_dim,
                         uint32_t rope_half, float epsilon);
/* H3 checkpoint QKV rows are [head, q/k/v, dimension], unlike the
 * conventional [q/k/v, head, dimension] layout accepted above. */
int h3_gpu_grouped_qkv_rope_bf16(h3_gpu *gpu, h3_gpu_tensor *query,
                                 h3_gpu_tensor *key, h3_gpu_tensor *value,
                                 const h3_gpu_tensor *qkv,
                                 const h3_gpu_tensor *q_norm,
                                 const h3_gpu_tensor *k_norm,
                                 const h3_gpu_tensor *rope_cos,
                                 const h3_gpu_tensor *rope_sin,
                                 uint32_t sequence, uint32_t heads,
                                 uint32_t head_dim, uint32_t rope_half,
                                 float epsilon);
/* Project grouped H3 QKV and apply its exact Q/K norm/RoPE boundary. Metal 4
 * may route projections directly into the attention layout; other devices
 * retain the ordinary two calls. */
int h3_gpu_grouped_qkv_linear_rope_bf16(
                                 h3_gpu *gpu,
                                 h3_gpu_tensor *query,
                                 h3_gpu_tensor *key,
                                 h3_gpu_tensor *value,
                                 h3_gpu_tensor *qkv,
                                 const h3_gpu_tensor *input,
                                 const h3_gpu_tensor *weight,
                                 const h3_gpu_tensor *q_norm,
                                 const h3_gpu_tensor *k_norm,
                                 const h3_gpu_tensor *rope_cos,
                                 const h3_gpu_tensor *rope_sin,
                                 uint32_t rows, uint32_t input_dim,
                                 uint32_t heads, uint32_t head_dim,
                                 uint32_t rope_half, float epsilon);
int h3_gpu_grouped_qkv_linear_rope_int8(
                                 h3_gpu *gpu,
                                 h3_gpu_tensor *query,
                                 h3_gpu_tensor *key,
                                 h3_gpu_tensor *value,
                                 h3_gpu_tensor *quantized_input,
                                 h3_gpu_tensor *input_scales,
                                 const h3_gpu_tensor *input,
                                 const h3_gpu_tensor *weight,
                                 const h3_gpu_tensor *weight_scales,
                                 const h3_gpu_tensor *q_norm,
                                 const h3_gpu_tensor *k_norm,
                                 const h3_gpu_tensor *rope_cos,
                                 const h3_gpu_tensor *rope_sin,
                                 uint32_t rows, uint32_t input_dim,
                                 uint32_t heads, uint32_t head_dim,
                                 uint32_t rope_half, float epsilon,
                                 int input_is_quantized,
                                 int use_slower_unfused_qkv_rope,
                                 int use_slower_scalar_qkv_rms,
                                 int use_slower_uncached_int8_scales);
int h3_gpu_sdpa_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                     const h3_gpu_tensor *value, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim, float scale);
/* Diagnose dense attention from head-major [head,row,dimension] Q/K/V while
 * keeping the normal row-major output. The head-major flag is consumed by
 * this call, so callers that still need the layout must capture it first. */
int h3_gpu_sdpa_bf16_head_major_inputs(
                     h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                     const h3_gpu_tensor *value, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim, float scale);
/* Preserve SDPA's native [head,row,dimension] output for an immediately
 * following layout-aware projection. */
/* Head-major memory interpreted as [heads,1,sequence,dim] for MPSGraph
 * scheduling experiments; output remains [head,sequence,dim]. */
int h3_gpu_sdpa_bf16_head_batch(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *query,
                     const h3_gpu_tensor *key,
                     const h3_gpu_tensor *value, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim, float scale);
int h3_gpu_sdpa_bf16_head_major_output(
                     h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                     const h3_gpu_tensor *value, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim, float scale);
/* Full-length queries against a shorter pooled key/value set. */
int h3_gpu_sdpa_bf16_split(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t query_rows,
                           uint32_t key_rows, uint32_t heads,
                           uint32_t head_dim, float scale,
                           int output_head_major);
/* Step-cache metrics: mean |x| over an F32 sample or a BF16 tensor,
 * written as per-threadgroup partials for a cheap CPU sum. The offset selects
 * the denoised slice; the packed layout may precede it with conditioning
 * rows that are constant across steps and must not dilute the metric. */
int h3_gpu_mean_abs_f32(h3_gpu *gpu, const h3_gpu_tensor *x,
                        h3_gpu_tensor *partials, uint32_t offset,
                        uint32_t elements, uint32_t *groups);
int h3_gpu_mean_abs_bf16(h3_gpu *gpu, const h3_gpu_tensor *x,
                         h3_gpu_tensor *partials, uint32_t offset,
                         uint32_t elements, uint32_t *groups);
int h3_gpu_swiglu_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                       const h3_gpu_tensor *fused, uint32_t rows,
                       uint32_t width);
int h3_gpu_embedding_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *weight,
                          const h3_gpu_tensor *token_ids, uint32_t tokens,
                          uint32_t vocab_size, uint32_t width);
int h3_gpu_text_qk_rope_bf16(h3_gpu *gpu,
                             h3_gpu_tensor *query_output,
                             h3_gpu_tensor *key_output,
                             const h3_gpu_tensor *query_input,
                             const h3_gpu_tensor *key_input,
                             const h3_gpu_tensor *q_norm,
                             const h3_gpu_tensor *k_norm,
                             const h3_gpu_tensor *rope_cos,
                             const h3_gpu_tensor *rope_sin,
                             uint32_t sequence, uint32_t query_heads,
                             uint32_t kv_heads, uint32_t head_dim,
                             float epsilon);
int h3_gpu_head_rms_norm_bf16(h3_gpu *gpu, h3_gpu_tensor *tensor,
                              const h3_gpu_tensor *weight,
                              uint32_t sequence, uint32_t heads,
                              uint32_t head_dim, float epsilon);
int h3_gpu_rope_text_bf16(h3_gpu *gpu, h3_gpu_tensor *query,
                          h3_gpu_tensor *key,
                          const h3_gpu_tensor *rope_cos_f32,
                          const h3_gpu_tensor *rope_sin_f32,
                          uint32_t sequence, uint32_t query_heads,
                          uint32_t kv_heads, uint32_t head_dim);
int h3_gpu_gqa_causal_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value,
                           uint32_t sequence, uint32_t query_heads,
                           uint32_t kv_heads, uint32_t head_dim,
                           float scale);
int h3_gpu_add_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *left, const h3_gpu_tensor *right,
                    uint32_t elements);
int h3_gpu_sub_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *left, const h3_gpu_tensor *right,
                    uint32_t elements);
int h3_gpu_token_pool_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *input,
                           size_t input_offset,
                           h3_gpu_tensor *original,
                           size_t original_offset,
                           h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *pairs, uint32_t input_rows,
                           uint32_t rows, uint32_t baseline_rows,
                           uint32_t width);
int h3_gpu_token_gather_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *reduced,
                             const h3_gpu_tensor *parents, uint32_t rows,
                             uint32_t width);
int h3_gpu_token_pool_avg_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                               const h3_gpu_tensor *input,
                               const h3_gpu_tensor *pairs,
                               uint32_t input_rows, uint32_t rows,
                               uint32_t width, uint32_t head_dim,
                               int head_major);
/* Generalized N:1 token pooling. `sources` has `stride` u32 source indices
 * per reduced row; `counts` has one u32 valid-source count per reduced row.
 * The fixed 2:1 kernels above remain the default and are byte-identical. */
int h3_gpu_token_pool_group_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *input, size_t input_offset,
                           h3_gpu_tensor *original, size_t original_offset,
                           h3_gpu_tensor *baseline, size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *sources,
                           const h3_gpu_tensor *counts,
                           uint32_t input_rows, uint32_t rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t stride);
int h3_gpu_token_pool_group_avg_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *input,
                           const h3_gpu_tensor *sources,
                           const h3_gpu_tensor *counts,
                           uint32_t input_rows, uint32_t rows,
                           uint32_t width, uint32_t head_dim,
                           int head_major, uint32_t stride);
int h3_gpu_token_pool_group_adaln_bf16(
                           h3_gpu *gpu, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *input, size_t input_offset,
                           h3_gpu_tensor *original, size_t original_offset,
                           h3_gpu_tensor *baseline, size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *sources,
                           const h3_gpu_tensor *counts,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t input_rows, uint32_t rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, uint32_t stride,
                           float epsilon);
/* Layout of the pending BF16 Q/K/V written by the last QKV projection. */
int h3_gpu_head_major_attention_inputs(h3_gpu *gpu);
int h3_gpu_token_pool_adaln_bf16(
                           h3_gpu *gpu, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *input, size_t input_offset,
                           h3_gpu_tensor *original, size_t original_offset,
                           h3_gpu_tensor *baseline, size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *pairs,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t input_rows, uint32_t rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, float epsilon);
int h3_gpu_token_expand_delta_bf16(
                           h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *original,
                           size_t original_offset,
                           const h3_gpu_tensor *reduced,
                           const h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *parents, uint32_t rows,
                           uint32_t reduced_rows, uint32_t baseline_rows,
                           uint32_t width,
                           uint32_t exact_prefix_rows,
                           float update_scale);
int h3_gpu_token_expand_adaln_bf16(
                           h3_gpu *gpu, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *original,
                           size_t original_offset,
                           const h3_gpu_tensor *reduced,
                           const h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *parents,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t rows, uint32_t reduced_rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t exact_prefix_rows, float update_scale,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, float epsilon);
/* Apply one Euler step to an F32 sample range from BF16 velocity caches:
 * sample += delta * (last + ratio * (last - previous)). */
int h3_gpu_euler_bf16(h3_gpu *gpu, h3_gpu_tensor *sample,
                      size_t sample_offset, const h3_gpu_tensor *last,
                      const h3_gpu_tensor *previous, uint32_t elements,
                      float delta, float ratio);
/* Stochastic renoise step: project to the clean estimate with the current
 * sigma, then re-noise it to sigma_next with the supplied fresh noise. */
int h3_gpu_renoise_bf16(h3_gpu *gpu, h3_gpu_tensor *sample,
                        size_t sample_offset, const h3_gpu_tensor *velocity,
                        const h3_gpu_tensor *noise, uint32_t elements,
                        float sigma, float sigma_next);
int h3_gpu_silu_mul_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                         const h3_gpu_tensor *gate,
                         const h3_gpu_tensor *up, uint32_t elements);

#endif
