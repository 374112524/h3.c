#ifndef H3_HOST_H
#define H3_HOST_H

#include <stddef.h>
#include <stdint.h>

#define H3_CANVAS_MULTIPLE 32
#define H3_MAX_PIXELS (768 * 1344)
#define H3_FPS 24
#define H3_AUDIO_LATENT_FPS 40
#define H3_VAE_SPATIAL_RATIO 16
#define H3_VIDEO_SIGMA_SHIFT 12.0
#define H3_AUDIO_SIGMA_SHIFT 3.0
#define H3_MAX_STEPS 1000
/* The released frame grid is 5 + 17k; 362 is the largest legal count. The
 * wrapper derives its FRAME_CHOICES from the same three numbers, so a change
 * here does not leave the two sides disagreeing about what is legal. */
#define H3_FRAME_BASE 5
#define H3_FRAME_ALIGN 17
#define H3_MAX_FRAMES 362

typedef struct {
    int frame_count;
    int video_t;
    int audio_t;
} h3_temporal_shape;

typedef struct {
    double t;
    double h;
    double w;
} h3_position;

typedef enum {
    H3_SEG_TEXT,
    H3_SEG_COND,
    H3_SEG_REF_IMAGE,
    H3_SEG_REF_AUDIO,
    H3_SEG_AUDIO,
    H3_SEG_VIDEO
} h3_segment_kind;

typedef struct {
    size_t start;
    size_t stop;
    h3_segment_kind kind;
    /* Index into the ordered reference list that emitted this segment, or
     * SIZE_MAX for prompt/condition/target segments. */
    size_t ref_index;
} h3_segment;

typedef enum {
    H3_LAYOUT_REF_IMAGE,
    H3_LAYOUT_REF_AUDIO,
    H3_LAYOUT_REF_VIDEO
} h3_layout_ref_kind;

typedef struct {
    h3_layout_ref_kind kind;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
} h3_layout_ref;

typedef struct {
    int text_len;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    int frame_count;
    const int *keyframes;
    size_t keyframe_count;
    const h3_layout_ref *references;
    size_t reference_count;
} h3_layout_spec;

typedef struct {
    size_t seq_len;
    h3_segment *segments;
    size_t segment_count;
    h3_position *positions;
    size_t img_cond_rows;
    size_t img_target_rows;
    size_t audio_cond_rows;
    size_t audio_target_rows;
    int signature[5];
} h3_layout;

typedef struct {
    int steps;
    float video[H3_MAX_STEPS + 1];
    float audio[H3_MAX_STEPS + 1];
    /* Flow shifts that produced the grid. Step-acceleration LoRAs are often
     * trained with a different shift than the released checkpoint. */
    float video_shift;
    float audio_shift;
} h3_sigma_schedule;

typedef struct {
    uint64_t state;
    uint64_t increment;
    float spare;
    int has_spare;
} h3_rng;

int h3_align_frame_count(int requested);
int h3_video_latent_t(int frame_count);
int h3_video_encoder_latent_t(int frame_count);
h3_temporal_shape h3_temporal(int requested_frames);
void h3_latent_canvas(int width, int height, int *latent_w, int *latent_h);
/* Resolve the draft-steps canvas in pixels. `draft_w/h == 0` selects the
 * historical half-size canvas (exact 2x lift). Non-zero values are used as-is
 * after validation (multiple of 32, strictly inside the delivery canvas).
 * Returns 1 on success, 0 with a printable reason otherwise. */
int h3_draft_canvas(int full_w, int full_h, int draft_w, int draft_h,
                    int *out_w, int *out_h, char *error, size_t error_size);
int h3_adapt_canvas(int width, int height, int *adapted_w, int *adapted_h);
/* Ref2VA image sizing is down-only and aspect preserving. max_short_edge=0
 * matches the output pixel area; a positive value selects a short-edge cap. */
int h3_reference_image_canvas(int width, int height,
                              int target_width, int target_height,
                              int max_short_edge,
                              int *adapted_w, int *adapted_h);
/* Ref2VA video references use the normal target-style canvas, except that a
 * smaller source is never enlarged. */
int h3_reference_video_canvas(int width, int height,
                              int *adapted_w, int *adapted_h);

double h3_time_shift_sigma(double sigma, double from_shift, double to_shift);
double h3_time_shift_slope(double sigma, double from_shift, double to_shift);
int h3_schedule_build(int steps, h3_sigma_schedule *schedule);
/* Released linear base grid: evaluations model forwards plus terminal zero. */
int h3_serving_schedule_build(int evaluations, h3_sigma_schedule *schedule);
/* Serving schedule with explicit flow shifts. A shift of zero or less keeps
 * the released checkpoint shifts. */
int h3_serving_schedule_build_shift(int evaluations, float video_shift,
                                     float audio_shift,
                                     h3_sigma_schedule *schedule);
/* Same schedule from an explicit knot grid in timestep units (see
 * h3_schedule_parse_knots). A null grid keeps the released linear grid. */
int h3_serving_schedule_build_knots(int evaluations, float video_shift,
                                     float audio_shift, const float *knots,
                                     h3_sigma_schedule *schedule);
/* Validate and parse evaluations + 1 strictly descending timesteps. The first
 * entry may sit below 1000 (a re-noised dump) and the last above 0 (a partial
 * pass that hands a still-noisy sample on); the caller owns both rules. */
int h3_schedule_parse_knots(const char *text, int evaluations, float *knots,
                            size_t capacity);

int h3_layout_build(const h3_layout_spec *spec, h3_layout *layout,
                    char *error, size_t error_size);
void h3_layout_free(h3_layout *layout);
const char *h3_segment_name(h3_segment_kind kind);

void h3_rng_seed(h3_rng *rng, uint64_t seed);
uint32_t h3_rng_u32(h3_rng *rng);
float h3_rng_normal(h3_rng *rng);
void h3_rng_fill_normal(h3_rng *rng, float *values, size_t count);

/* Resize interleaved RGB24 frames with Accelerate/vImage high-quality
 * resampling. The caller owns *output. Identity geometry still returns an
 * independent copy. */
int h3_resize_rgb24_high_quality(const uint8_t *input, int frames,
                                 int input_width, int input_height,
                                 int output_width, int output_height,
                                 uint8_t **output);

/* Float counterpart for the super-resolution feed: interleaved RGB f32 in
 * [0,1], same vImage high-quality resampling without an 8-bit round trip.
 * Resampling overshoot is clamped back to [0,1]. The caller owns *output. */
int h3_resize_rgb_f32_high_quality(const float *input, int frames,
                                   int input_width, int input_height,
                                   int output_width, int output_height,
                                   float **output);

int h3_res_step(float *output, const float *sample, const float *denoised,
                const float *old_denoised, size_t count,
                const float *sigmas, int step, int total_steps);
int h3_euler_velocity_step(float *sample, const float *velocity, size_t count,
                           float sigma, float sigma_next);

#endif
