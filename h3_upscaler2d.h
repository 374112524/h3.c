/* minimax_h3_latent_upscaler_2d_conv_v1 — 2D latent resizer ported to h3.c.
 *
 * This is the single-pass draft-steps enlarger: unlike h3_upscaler.c (the 3D
 * conv v1, fixed exactly 2x), this network covers 1.1x-4.0x and is what the
 * released 2D node runs. The graph is VideoLatentResizer from
 * minimax_h3_latent_upscaler_2d.py:
 *
 *   normalize (per-channel mean/std) -> conv_in (24->640, 3x3)
 *   -> 12x ResBlockEmb (GroupNorm32 per frame, SiLU, 3x3, emb scale/shift,
 *      GroupNorm32, SiLU, 3x3, identity skip), TemporalConv(k5) after every
 *      other block -> bilinear resize to the target latent grid
 *   -> 12x ResBlockEmb + TemporalConv -> GroupNorm32 + SiLU -> conv_out
 *      (640->24, 3x3) -> denormalize.
 *
 * Latent layout in/out is channel-major [24][frames][height][width], the same
 * contract as h3_upscaler.h. Width and height are arbitrary (not just 2x).
 */
#ifndef H3_UPSCALER2D_H
#define H3_UPSCALER2D_H

#include "h3_gpu.h"

#include <stddef.h>

#define H3_UP2D_CHANNELS 24
#define H3_UP2D_GROUPS 32
#define H3_UP2D_EMBED 128

typedef struct h3_upscaler2d h3_upscaler2d;

/* Load the released BF16/F32 safetensors. Autodetects the architecture from
 * tensor shapes (channels, block counts, embed dim, tier dim, temporal kernel).
 * Returns NULL and writes a printable reason on failure. */
h3_upscaler2d *h3_upscaler2d_load(const char *path, char *error,
                                  size_t error_size);
void h3_upscaler2d_free(h3_upscaler2d *u);

/* True when `path` is a 2D resizer checkpoint (has "resizer.conv_in.weight"
 * with a 4-D weight), false for the 3D conv v1 or any other file. */
int h3_upscaler2d_is_2d(const char *path);

size_t h3_upscaler2d_output_elements(int frames, int out_height, int out_width);

/* CPU reference forward. `out_height`/`out_width` are the target latent grid
 * (arbitrary ratio); `sharpness` is 1..6 (1 = most faithful). Returns 1 on
 * success, 0 with a printable reason otherwise. */
int h3_upscaler2d_forward(const h3_upscaler2d *u, const float *latent,
                          int frames, int height, int width,
                          int out_height, int out_width, int sharpness,
                          float *output, char *error, size_t error_size);

/* Attach a Metal context; weights upload once and stay resident. */
int h3_upscaler2d_set_gpu(h3_upscaler2d *u, h3_gpu *gpu,
                          char *error, size_t error_size);
int h3_upscaler2d_gpu_ready(const h3_upscaler2d *u);

/* GPU forward with the same contract as h3_upscaler2d_forward. Falls back to
 * the CPU path when no Metal context is attached. */
int h3_upscaler2d_forward_gpu(h3_upscaler2d *u, const float *latent,
                              int frames, int height, int width,
                              int out_height, int out_width, int sharpness,
                              float *output, char *error, size_t error_size);

/* Architecture summary, for logs/tests. */
void h3_upscaler2d_describe(const h3_upscaler2d *u, char *buffer, size_t size);

#endif /* H3_UPSCALER2D_H */
