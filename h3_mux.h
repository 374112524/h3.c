#ifndef H3_MUX_H
#define H3_MUX_H

#include <stddef.h>
#include <stdint.h>

/* Native MP4 writing (h3_mux.m): AVAssetWriter encodes the RGB24 frames to
 * H.264 and the interleaved PCM to AAC, with no ffmpeg dependency. This is
 * what H3_NATIVE_MP4=1 / --native-mp4 selects; the caller falls back to the
 * ffmpeg writer when it fails. */

int h3_mux_write_mp4(const char *path, const uint8_t *frames, int frame_count,
                     int width, int height, float fps, const float *pcm,
                     int samples, int channels, int sample_rate,
                     char *error, size_t error_size);

#endif
