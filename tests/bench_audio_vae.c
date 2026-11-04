/* Standalone benchmark for the BigVGAN-style audio VAE decoder.
 * Usage: bench_audio_vae <model_root> <latent_length>
 * H3_AUDIO_WEIGHT_MODE=bf16|int8 rounds weights at load (F32 compute).
 * H3_BENCH_DUMP=<path> writes the decoded PCM as raw f32.
 * H3_BENCH_REF=<path> compares against a previously dumped reference. */
#include "h3_audio_vae.h"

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

static uint64_t pcm_checksum(const float *pcm, size_t count) {
    uint64_t hash = 1469598103934665603ull;
    const unsigned char *bytes = (const unsigned char *)pcm;
    for (size_t index = 0; index < count * sizeof(float); index++) {
        hash ^= bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

static void progress(int completed, int total, void *opaque) {
    (void)opaque;
    fprintf(stderr, "vae decode: %d/%d stages\n", completed, total);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_root> <latent_length>\n", argv[0]);
        return 1;
    }
    const char *model_root = argv[1];
    int latent_length = atoi(argv[2]);
    if (latent_length < 1) die("latent length must be positive");
    char error[512];

    size_t count = (size_t)32 * 2 * (size_t)latent_length;
    float *latent = malloc(count * sizeof(*latent));
    if (!latent) die("out of memory for latent");
    /* Deterministic pseudo-latent in normalized space (~N(0,1) scale). */
    uint32_t state = 0x12345678u;
    for (size_t i = 0; i < count; i++) {
        state = state * 1664525u + 1013904223u;
        latent[i] = ((float)(state >> 8) / 8388608.0f - 1.0f) * 1.4f;
    }

    char weights[1024];
    snprintf(weights, sizeof(weights), "%s/FL2VA/audio_vae", model_root);
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    double t0 = now_seconds();
    int ok = h3_audio_vae_decode(weights, "h3_shaders.metal", latent,
                                 latent_length, progress, NULL, &waveform,
                                 error, sizeof(error));
    double t1 = now_seconds();
    if (!ok) die(error);
    size_t pcm_count = (size_t)waveform.channels * (size_t)waveform.samples;
    printf("latent %d -> %d samples x %d ch @ %d Hz: wall %.2f s, "
           "gpu %.2f s, wait %.2f s, submissions %llu\n",
           latent_length, waveform.samples, waveform.channels,
           waveform.sample_rate, t1 - t0, waveform.gpu_stats.gpu_seconds,
           waveform.gpu_stats.command_wait_seconds,
           (unsigned long long)waveform.gpu_stats.submissions);
    printf("pcm checksum: %016llx\n",
           (unsigned long long)pcm_checksum(waveform.pcm, pcm_count));
    const char *dump = getenv("H3_BENCH_DUMP");
    if (dump && *dump) {
        FILE *out = fopen(dump, "wb");
        if (!out) die("cannot open dump file");
        if (fwrite(waveform.pcm, sizeof(float), pcm_count, out) != pcm_count)
            die("short dump write");
        fclose(out);
    }
    const char *reference = getenv("H3_BENCH_REF");
    if (reference && *reference) {
        FILE *in = fopen(reference, "rb");
        if (!in) die("cannot open reference file");
        float *want = malloc(pcm_count * sizeof(*want));
        if (!want) die("out of memory for reference");
        if (fread(want, sizeof(float), pcm_count, in) != pcm_count)
            die("reference size mismatch");
        fclose(in);
        double maximum = 0.0, square = 0.0, energy = 0.0;
        for (size_t index = 0; index < pcm_count; index++) {
            double delta = (double)waveform.pcm[index] - want[index];
            if (fabs(delta) > maximum) maximum = fabs(delta);
            square += delta * delta;
            energy += (double)want[index] * want[index];
        }
        double rmse = sqrt(square / (double)pcm_count);
        double psnr = energy > 0.0 && square > 0.0 ?
            10.0 * log10(energy / square) : 99.0;
        printf("vs reference: abs-max %.6g rmse %.6g psnr %.2f dB\n",
               maximum, rmse, psnr);
        free(want);
    }
    h3_audio_waveform_free(&waveform);
    free(latent);
    return 0;
}
