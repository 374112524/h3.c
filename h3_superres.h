#ifndef H3_SUPERRES_H
#define H3_SUPERRES_H

#include <stddef.h>
#include <stdint.h>

/* Optional post-generation super resolution. Off by default: when disabled,
 * no VideoToolbox code is reached and the generation pipeline is bit-for-bit
 * the same as before this option existed. */
typedef enum {
    H3_SUPERRES_OFF = 0,
    /* Apple VideoToolbox VTFrameProcessor HQ super-resolution, integer 4x.
     * inputType=image (single frame, no temporal references): H3 VAE frames
     * have no sub-pixel jitter / depth / ground-truth motion, so the video
     * backend would reproject unrelated history into the current frame. */
    H3_SUPERRES_HQ4 = 1
} h3_superres_mode;

#define H3_SUPERRES_HQ4_SCALE 4

/* Cheap preflight so callers can fail before spending minutes on generation.
 * Checks macOS 26+ / processor support, HQ image input limits, and that the
 * on-device ML model has already been downloaded. Returns 0 when usable;
 * otherwise returns a non-zero code and writes a printable reason to err. */
int h3_superres_hq4_preflight(int width, int height, char *err,
                              size_t err_size);

/* Upscale a packed RGB24 frame sequence in memory, one VTFrameProcessor
 * session, no intermediate PPM/PNG files.
 *   src    : frames * width * height * 3 bytes, tightly packed row-major RGB.
 *   out    : on success receives a freshly allocated buffer of
 *            frames * (width*4) * (height*4) * 3 bytes; caller frees it.
 * Returns 0 on success, non-zero otherwise (err holds the reason). */
int h3_superres_hq4_rgb24(const uint8_t *src, int frames, int width,
                          int height, uint8_t **out, char *err,
                          size_t err_size);

/* Float variant: packed RGB f32 in [0,1] in and out, no 8-bit round trip.
 * The VAE decode carries sub-8-bit detail that quantizing to RGB24 before
 * the scaler would discard (and the scaler would then amplify as banding).
 * out receives frames * (width*4) * (height*4) * 3 floats; caller frees it. */
int h3_superres_hq4_f32(const float *src, int frames, int width, int height,
                        float **out, char *err, size_t err_size);

#endif /* H3_SUPERRES_H */
