/* Alignment harness for the 2D latent resizer port.
 *
 * Usage:
 *   h3_upscaler2d_test <checkpoint.safetensors> [input.latent]
 *
 * With no input file it synthesizes a deterministic small latent and writes it
 * to /tmp/up2d_input.latent so the Python reference can consume the exact same
 * tensor. It then runs the CPU forward at a non-2x target and writes the output
 * similarly for a numeric comparison. Prints per-channel mean/std and a few
 * sample values, plus the load/describe summary. */
#include "h3_latent_io.h"
#include "h3_upscaler2d.h"
#include "h3_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *message) {
    fprintf(stderr, "FAIL test_upscaler2d: %s\n", message);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: h3_upscaler2d_test <2d.safetensors> [input.latent]\n");
        return 2;
    }
    const char *path = argv[1];
    char error[512] = {0};
    if (!h3_upscaler2d_is_2d(path)) die("checkpoint is not a 2D resizer");
    h3_upscaler2d *u = h3_upscaler2d_load(path, error, sizeof(error));
    if (!u) die(error[0] ? error : "load failed");
    char description[256];
    h3_upscaler2d_describe(u, description, sizeof(description));
    printf("%s\n", description);

    /* Tiny non-2x case to keep the CPU reference fast but still exercise the
     * arbitrary-ratio resize (3x4 -> 5x6, T=2). */
    const int frames = 2, height = 3, width = 4;
    const int out_height = 5, out_width = 6;
    const size_t in_elements = (size_t)H3_UP2D_CHANNELS * frames * height * width;
    float *latent = (float *)malloc(in_elements * sizeof(float));
    if (!latent) die("out of memory");
    for (size_t i = 0; i < in_elements; i++)
        latent[i] = sinf((float)i * 0.17f) * 1.3f + cosf((float)i * 0.07f) * 0.4f;

    /* Save the input via the engine's real dump API so the Python reference
     * consumes the exact same tensor. */
    {
        h3_latent_grid grid = {H3_UP2D_CHANNELS, frames, height, width, 1, 1, 1};
        float audio[1] = {0.0f};
        char dump_error[256] = {0};
        if (!h3_latent_dump("/tmp/up2d_input.latent", &grid, latent, audio,
                            0.0f, 0.0f, dump_error, sizeof(dump_error)))
            die(dump_error[0] ? dump_error : "cannot dump input latent");
    }

    size_t out_elements = h3_upscaler2d_output_elements(frames, out_height, out_width);
    float *output = (float *)malloc(out_elements * sizeof(float));
    if (!output) die("out of memory");
    int use_gpu = getenv("UP2D_GPU") != NULL;
    if (use_gpu) {
        char gpu_error[512] = {0};
        h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", gpu_error, sizeof(gpu_error));
        if (!gpu) die(gpu_error[0] ? gpu_error : "cannot create GPU");
        if (!h3_upscaler2d_set_gpu(u, gpu, gpu_error, sizeof(gpu_error)))
            die(gpu_error[0] ? gpu_error : "set_gpu failed");
        if (!h3_upscaler2d_gpu_ready(u)) die("GPU not ready");
        if (!h3_upscaler2d_forward_gpu(u, latent, frames, height, width,
                                       out_height, out_width, 1, output, error,
                                       sizeof(error)))
            die(error[0] ? error : "GPU forward failed");
        fprintf(stderr, "ran GPU path\n");
    } else if (!h3_upscaler2d_forward(u, latent, frames, height, width,
                               out_height, out_width, 1, output, error,
                               sizeof(error)))
        die(error[0] ? error : "forward failed");

    {
        h3_latent_grid grid = {H3_UP2D_CHANNELS, frames, out_height, out_width, 1, 1, 1};
        float audio[1] = {0.0f};
        char dump_error[256] = {0};
        if (!h3_latent_dump("/tmp/up2d_output_c.latent", &grid, output, audio,
                            0.0f, 0.0f, dump_error, sizeof(dump_error)))
            die(dump_error[0] ? dump_error : "cannot dump output latent");
    }

    double mean = 0.0, sumsq = 0.0;
    for (size_t i = 0; i < out_elements; i++) { mean += output[i]; sumsq += output[i] * output[i]; }
    mean /= (double)out_elements;
    double stddev = sqrt(sumsq / (double)out_elements - mean * mean);
    printf("latent 24x%d x%dx%d -> %dx%d  mean %.5f std %.5f\n",
           frames, height, width, out_height, out_width, mean, stddev);
    printf("first 8: ");
    for (int i = 0; i < 8; i++) printf("%.5f ", output[i]);
    printf("\nwrote /tmp/up2d_input.latent and /tmp/up2d_output_c.latent\n");

    free(latent); free(output);
    h3_upscaler2d_free(u);
    return 0;
}
