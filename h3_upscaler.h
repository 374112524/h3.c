/* LBH-123-AI's MiniMax-H3 latent upscaler: a 3D CNN that doubles the width and
 * height of a video latent. It is the mmh3 draft-steps upscaler, ported so a
 * single generation can run its first steps on a half canvas, enlarge the clean
 * latent here, and finish at full size without reloading the DiT.
 *
 * The reference implementation is CPU (F32) and exact against the mmh3 Metal
 * kernels' semantics: zero-padded 3x3x3 / 1x1x1 convolutions, whole-clip group
 * norms (32 groups, eps 1e-5) followed by SiLU, residual and depthwise-temporal
 * blocks, the scale embedding folded into the second norm's affine, and a
 * per-frame spatial bilinear 2x resize (align_corners = false). It is the
 * correctness oracle the Metal path will be checked against, and a usable
 * fallback for small canvases. */
#ifndef H3_UPSCALER_H
#define H3_UPSCALER_H

#include "h3_gpu.h"

#include <stddef.h>

#define H3_UPSCALER_CHANNELS 24
#define H3_UPSCALER_SCALE 2
#define H3_UPSCALER_GROUPS 32

typedef struct h3_upscaler h3_upscaler;

/* Load the .safetensors the mmh3 draft steps use
 * (minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors). Returns NULL and
 * writes a printable reason on failure. */
h3_upscaler *h3_upscaler_load(const char *path, char *error, size_t error_size);
void h3_upscaler_free(h3_upscaler *upscaler);

/* Elements of the enlarged latent for a [24, frames, height, width] input. */
size_t h3_upscaler_output_elements(int frames, int height, int width);

/* Enlarge a channel-major video latent [24, frames, height, width] to twice
 * its width and height. `output` must hold h3_upscaler_output_elements()
 * floats and is channel-major [24, frames, 2*height, 2*width]. Returns 0 on
 * success, non-zero with a printable reason otherwise. */
int h3_upscaler_forward(const h3_upscaler *upscaler, const float *latent,
                        int frames, int height, int width, float *output,
                        char *error, size_t error_size);

/* Attach a Metal context. Every weight uploads once and stays resident, so a
 * long-running server pays for the upload a single time. The CPU forward stays
 * available and remains the correctness oracle. */
int h3_upscaler_set_gpu(h3_upscaler *upscaler, h3_gpu *gpu,
                        char *error, size_t error_size);
int h3_upscaler_gpu_ready(const h3_upscaler *upscaler);

/* GPU forward with the same contract as h3_upscaler_forward. Falls back to the
 * CPU path when no Metal context is attached. */
int h3_upscaler_forward_gpu(h3_upscaler *upscaler, const float *latent,
                            int frames, int height, int width, float *output,
                            char *error, size_t error_size);

#endif /* H3_UPSCALER_H */
