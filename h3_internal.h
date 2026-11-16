#ifndef H3_INTERNAL_H
#define H3_INTERNAL_H

#include "h3.h"
#include "h3_host.h"

#include <stdarg.h>

struct h3_dit;
struct h3_video_vae_decoder;

struct h3_ctx {
    char *model_dir;
    char error[512];
    h3_device_info device;
    h3_model_info model;
    int cache_enabled;
    char *conditioning_key;
    size_t conditioning_tokens;
    size_t conditioning_width;
    uint16_t *conditioning_values;
    uint8_t *conditioning_tags;
    float *conditioning_video_rows;
    size_t conditioning_video_elements;
    float *conditioning_audio_rows;
    size_t conditioning_audio_elements;
    h3_layout_ref *conditioning_references;
    size_t conditioning_reference_count;
    int conditioning_present;
    /* Which keyframes the cached conditioning encodes: bit 0 = first frame,
     * bit 1 = last frame. A two-pass tail inherits these rather than deriving
     * them from its own flags, because the draft is what decided the layout. */
    int conditioning_keyframes;
    char *dit_key;
    /* The conditioning the resident transformer's text was refined from. The
     * transformer itself is conditioning-independent (its key no longer names
     * the prompt), so a new prompt re-runs the token refiner instead of
     * reloading the checkpoint. */
    char *dit_conditioning_key;
    struct h3_dit *dit;
    char *video_decoder_key;
    struct h3_video_vae_decoder *video_decoder;
};

void h3_set_error(h3_ctx *ctx, const char *format, ...)
    __attribute__((format(printf, 2, 3)));

#endif
