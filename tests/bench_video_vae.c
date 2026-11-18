/* Standalone benchmark for the resident video VAE decoder.
 * Usage: bench_video_vae <model_root> <latent_h> <latent_w> <latent_t>
 * Tile plan is selected by H3_VAE_TILE_PIXELS (see h3_video_vae.c).
 * H3_VAE_PIPELINE=0 disables the pipelined tile path.
 * H3_VAE_WEIGHT_MODE=bf16|int8 rounds weights at load (F32 compute).
 * BF16 weights/activations/compute is the default; H3_VAE_COMPUTE_MODE=f32
 * restores the F32 reference path.
 * H3_BENCH_ONE_SHOT=1 uses the non-cached h3_video_vae_decode() entry point.
 * H3_BENCH_DUMP=<path> writes the decoded frames as raw f32.
 * H3_BENCH_REF=<path> compares against a previously dumped reference. */
#include "h3_video_vae.h"
#include "h3_latent_io.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *message) {
    fprintf(stderr, "bench: %s\n", message);
    exit(1);
}

static uint64_t frames_checksum(const float *rgb, size_t count) {
    uint64_t hash = 1469598103934665603ull;
    const unsigned char *bytes = (const unsigned char *)rgb;
    for (size_t index = 0; index < count * sizeof(float); index++) {
        hash ^= bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

static void progress(int completed, int total, void *opaque) {
    (void)opaque;
    if (completed == 1 || completed == total)
        fprintf(stderr, "vae weight load: %d/%d blocks\n", completed, total);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
                "usage: %s <model_root> <latent_h> <latent_w> <latent_t>\n",
                argv[0]);
        return 1;
    }
    const char *model_root = argv[1];
    int latent_h = atoi(argv[2]);
    int latent_w = atoi(argv[3]);
    int latent_t = atoi(argv[4]);
    if (latent_h < 1 || latent_w < 1 || latent_t < 7 || (latent_t - 2) % 5)
        die("latent shape must satisfy (t-2) %% 5 == 0 and t >= 7");
    char error[512];

    size_t count = (size_t)24 * (size_t)latent_t * (size_t)latent_h *
                   (size_t)latent_w;
    float *latent = malloc(count * sizeof(*latent));
    if (!latent) die("out of memory for latent");
    /* H3_BENCH_LATENT decodes a real --dump-latent file instead of the
     * pseudo-latent, so a two-pass handoff can be judged without loading the DiT. */
    const char *from_dump = getenv("H3_BENCH_LATENT");
    if (from_dump && *from_dump) {
        h3_latent_grid grid;
        float *video = NULL, *audio = NULL;
        if (!h3_latent_load(from_dump, &grid, &video, &audio, error,
                            sizeof(error)))
            die(error);
        free(audio);
        if (grid.video_h != latent_h || grid.video_w != latent_w ||
            grid.video_t != latent_t)
            die("the dumped latent grid does not match the requested shape");
        memcpy(latent, video, count * sizeof(*latent));
        free(video);
    } else {
        /* Deterministic pseudo-latent in normalized space (~N(0,1) scale). */
        uint32_t state = 0x12345678u;
        for (size_t i = 0; i < count; i++) {
            state = state * 1664525u + 1013904223u;
            latent[i] = ((float)(state >> 8) / 8388608.0f - 1.0f) * 1.4f;
        }
    }

    char weights[1024];
    snprintf(weights, sizeof(weights), "%s/FL2VA/video_vae/source",
             model_root);
    double t0 = now_seconds();
    int one_shot = getenv("H3_BENCH_ONE_SHOT") != NULL;
    h3_video_vae_decoder *decoder = one_shot ? NULL :
        h3_video_vae_decoder_load(
            weights, "h3_shaders.metal", latent_h, latent_w, progress, NULL,
            error, sizeof(error));
    double t1 = now_seconds();
    if (!one_shot && !decoder) die(error);
    if (!one_shot) fprintf(stderr, "decoder load: %.2f s\n", t1 - t0);

    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    t0 = now_seconds();
    int ok = one_shot ?
        h3_video_vae_decode(
            weights, "h3_shaders.metal", latent, latent_t, latent_h, latent_w,
            progress, NULL, &frames, error, sizeof(error)) :
        h3_video_vae_decoder_decode(decoder, latent, latent_t, &frames,
                                    error, sizeof(error));
    t1 = now_seconds();
    if (!ok) die(error);
    int chunks = (latent_t - 2) / 5;
    printf("latent %dx%dx%d -> %d frames (%d chunks): wall %.2f s, "
           "gpu %.2f s, wait %.2f s, signal %.2f s (%llu), submissions %llu\n",
           latent_t, latent_h, latent_w, frames.frames, chunks, t1 - t0,
           frames.gpu_stats.gpu_seconds, frames.gpu_stats.command_wait_seconds,
           frames.gpu_stats.signal_wait_seconds,
           (unsigned long long)frames.gpu_stats.signal_waits,
           (unsigned long long)frames.gpu_stats.submissions);
    printf("gpu/wall ratio: %.1f%%\n",
           100.0 * frames.gpu_stats.gpu_seconds / (t1 - t0));
    printf("metal live %.3f GiB, peak %.3f GiB\n",
           (double)frames.gpu_stats.live_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)frames.gpu_stats.peak_live_bytes /
               (1024.0 * 1024.0 * 1024.0));
    size_t rgb_count = (size_t)frames.frames * frames.height * frames.width * 3;
    printf("frames checksum: %016llx\n",
           (unsigned long long)frames_checksum(frames.rgb, rgb_count));
    const char *dump = getenv("H3_BENCH_DUMP");
    if (dump && *dump) {
        FILE *out = fopen(dump, "wb");
        if (!out) die("cannot open dump file");
        if (fwrite(frames.rgb, sizeof(float), rgb_count, out) != rgb_count)
            die("short dump write");
        fclose(out);
    }
    const char *reference = getenv("H3_BENCH_REF");
    if (reference && *reference) {
        FILE *in = fopen(reference, "rb");
        if (!in) die("cannot open reference file");
        float *want = malloc(rgb_count * sizeof(*want));
        if (!want) die("out of memory for reference");
        if (fread(want, sizeof(float), rgb_count, in) != rgb_count)
            die("reference size mismatch");
        fclose(in);
        double maximum = 0.0, square = 0.0, energy = 0.0;
        for (size_t index = 0; index < rgb_count; index++) {
            double delta = (double)frames.rgb[index] - want[index];
            if (fabs(delta) > maximum) maximum = fabs(delta);
            square += delta * delta;
            energy += (double)want[index] * want[index];
        }
        double rmse = sqrt(square / (double)rgb_count);
        double psnr = energy > 0.0 && square > 0.0 ?
            10.0 * log10(energy / square) : 99.0;
        printf("vs reference: abs-max %.6g rmse %.6g psnr %.2f dB\n",
               maximum, rmse, psnr);
        size_t frame_elements = (size_t)frames.height * frames.width * 3;
        double worst = 99.0, total = 0.0;
        for (int frame = 0; frame < frames.frames; frame++) {
            const float *got = frames.rgb + (size_t)frame * frame_elements;
            const float *ref = want + (size_t)frame * frame_elements;
            double frame_error = 0.0, base = 0.0;
            for (size_t index = 0; index < frame_elements; index++) {
                double delta = (double)got[index] - ref[index];
                frame_error += delta * delta;
                base += (double)ref[index] * ref[index];
            }
            double frame_psnr = base > 0.0 && frame_error > 0.0 ?
                10.0 * log10(base / frame_error) : 99.0;
            if (frame_psnr < worst) worst = frame_psnr;
            total += frame_psnr;
        }
        printf("per-frame psnr: min %.2f dB, mean %.2f dB\n",
               worst, total / frames.frames);
        free(want);
    }
    h3_video_frames_free(&frames);
    h3_video_vae_decoder_free(decoder);
    free(latent);
    return 0;
}
