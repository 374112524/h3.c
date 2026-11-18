#ifndef H3_FFMPEG_H
#define H3_FFMPEG_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    H3_IMAGE_FIT_STRETCH = 0,
    H3_IMAGE_FIT_COVER = 1
} h3_image_fit;

/* Inspect the first visual stream without decoding it. H3_FFPROBE may select
 * an explicit ffprobe-compatible executable. */
int h3_ffprobe_visual_size(const char *path, int *width, int *height,
                           char *error, size_t error_size);

/* Decode one visual stream through FFmpeg. The caller owns channel-major F32
 * [3,height,width] RGB in [0,1]. */
int h3_ffmpeg_read_image_f32(const char *path, int width, int height,
                             h3_image_fit fit, float **pixels,
                             char *error, size_t error_size);

/* Decode a 24 fps visual stream to channel-major F32 [3,T,H,W] in [0,1].
 * The returned frame count is trimmed down to the released 5+17k cadence. */
int h3_ffmpeg_read_video_f32(const char *path, int width, int height,
                             int max_frames, float **pixels, int *frames,
                             char *error, size_t error_size);

/* Decode the first audio stream as channel-major stereo F32 at 32 kHz.
 * max_samples bounds allocation. truncate_at_limit is used for a video's
 * soundtrack; standalone clips report an error instead of silently trimming. */
int h3_ffmpeg_read_audio_f32(const char *path, int max_samples,
                             int truncate_at_limit,
                             float **pcm, int *samples,
                             char *error, size_t error_size);

int h3_ffmpeg_write_rgb24(const char *path, const uint8_t *frames,
                          int frame_count, int width, int height, int fps,
                          char *error, size_t error_size);

/* Encode RGB24 video and channel-major F32 PCM through two concurrent pipes.
 * No intermediate uncompressed media file is created. */
int h3_ffmpeg_write_av_rgb24_f32(const char *path, const uint8_t *frames,
                                 int frame_count, int width, int height,
                                 int fps, const float *pcm, int samples,
                                 int channels, int sample_rate,
                                 char *error, size_t error_size);

/* Same, with an explicit H.264 CRF (0..51); out-of-range values fall back to
 * the default 18. Used by the optional super-resolved output. */
int h3_ffmpeg_write_av_rgb24_f32_crf(const char *path, const uint8_t *frames,
                                     int frame_count, int width, int height,
                                     int fps, const float *pcm, int samples,
                                     int channels, int sample_rate, int crf,
                                     char *error, size_t error_size);

/* Float variant for the super-resolved output: packed RGB f32 in [0,1] is
 * streamed as planar gbrpf32le, keeping the scaler's sub-8-bit detail out of
 * an RGB24 round trip. pix_fmt is yuv420p, yuv444p or yuv444p10le (NULL means
 * yuv420p). x264's CRF is bit-depth dependent: 10-bit wants roughly crf-6 for
 * the same quantizer. */
int h3_ffmpeg_write_av_rgb_f32(const char *path, const float *frames,
                               int frame_count, int width, int height,
                               int fps, const float *pcm, int samples,
                               int channels, int sample_rate, int crf,
                               const char *pix_fmt,
                               char *error, size_t error_size);

/* Delivery derivative: read the super-resolved master, lanczos down 2x and
 * re-encode H.264 CRF `crf` yuv420p, copying the master's audio stream. */
int h3_ffmpeg_derive_down2(const char *master, const char *path, int crf,
                           char *error, size_t error_size);

#endif
