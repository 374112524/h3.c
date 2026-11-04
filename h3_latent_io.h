#ifndef H3_LATENT_IO_H
#define H3_LATENT_IO_H

#include <stddef.h>

/* Fixed size of the dump header, so a caller can reject a file that cannot
 * possibly hold one before any model load. */
#define H3_LATENT_HEADER_BYTES 52u

/* The joint latent exactly as the host keeps it between the DiT and the two
 * VAE decoders: video is channel-major [channel][time][height][width] and
 * audio is [channel][stream][time]. Two-pass sampling writes this pair after
 * the first pass and reads it back to seed the second. */
typedef struct {
    int video_channels;
    int video_t;
    int video_h;
    int video_w;
    int audio_channels;
    int audio_streams;
    int audio_t;
} h3_latent_grid;

size_t h3_latent_video_elements(const h3_latent_grid *grid);
size_t h3_latent_audio_elements(const h3_latent_grid *grid);
int h3_latent_grid_valid(const h3_latent_grid *grid);

/* Write both streams atomically (temporary file plus rename) so an
 * interrupted run never leaves a half-readable latent behind. The two sigmas
 * record the noise level the samples are left at: zero for a completed pass,
 * above zero for a partial pass. */
int h3_latent_dump(const char *path, const h3_latent_grid *grid,
                   const float *video, const float *audio,
                   float video_sigma, float audio_sigma,
                   char *error, size_t error_size);
/* Read a dumped pair. The caller owns and frees both buffers. */
int h3_latent_load(const char *path, h3_latent_grid *grid, float **video,
                   float **audio, char *error, size_t error_size);

/* Bilinearly resample every [time][height][width] plane onto a new spatial
 * grid, keeping channels and time. Returns a fresh buffer or NULL. */
float *h3_latent_resample_video(const float *source,
                                const h3_latent_grid *grid,
                                int height, int width);

/* destination = (1 - sigma) * clean + sigma * noise, the released forward
 * process. destination may alias noise. */
void h3_latent_mix_noise(float *destination, const float *clean,
                         const float *noise, size_t elements, float sigma);

/* Artifact-aware consistency lift. The residual between the pixel-VAE anchor
 * and the direct latent lift is read as a per-location artifact risk: only the
 * top rho fraction of locations is corrected, with a weight ramped between
 * w_min and w_max across the selected risk range. Writing into destination lets
 * the caller reuse the direct-lift buffer. Returns the corrected locations'
 * mean weight, or -1 on bad arguments. */
float h3_latent_consistency_lift(float *destination, const float *direct,
                                 const float *anchor,
                                 const h3_latent_grid *grid, float rho,
                                 float w_min, float w_max);

#endif
