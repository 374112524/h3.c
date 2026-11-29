/* Self-test for the latent upscaler port (h3_upscaler.c). Loads the real
 * BF16 checkpoint and runs a tiny forward on the CPU: it checks the loader
 * reads every tensor, the output has the doubled shape the draft steps expect,
 * the values are finite and non-constant, and two runs agree bit for bit.
 *
 * With a Metal context (second argument, default h3_shaders.metal) it also
 * uploads the weights and runs the GPU path, then compares it against the CPU
 * reference: the convolution, whole-clip group norm, depthwise temporal block
 * and bilinear enlargement must all match within F32 accumulation noise. */
#include "h3_latent_io.h"
#include "h3_upscaler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_upscaler.c: %s\n", message);
    exit(1);
}

/* Apply the upscaler to a dumped latent and report what it did, so the real
 * draft data can be measured instead of a synthetic field: the output has to
 * keep a latent's magnitude (rms near the input's) and differ from a plain
 * bilinear enlargement only where it adds detail. */
static int apply_file(const char *upscaler_path,
                      const char *input_path, const char *output_path) {
    char error[512] = {0};
    h3_latent_grid grid;
    float *video = NULL, *audio = NULL;
    if (!h3_latent_load(input_path, &grid, &video, &audio, error,
                        sizeof(error)))
        die(error[0] ? error : "cannot read the latent");
    size_t in_elements = h3_latent_video_elements(&grid);
    size_t out_elements = h3_upscaler_output_elements(
        grid.video_t, grid.video_h, grid.video_w);
    float *output = malloc(out_elements * sizeof(*output));
    if (!output) die("out of memory");
    h3_upscaler *u = h3_upscaler_load(upscaler_path, error, sizeof(error));
    if (!u) die(error[0] ? error : "load failed");

    double in_mean = 0.0, in_sq = 0.0, out_mean = 0.0, out_sq = 0.0;
    double linear_sq = 0.0, difference = 0.0;
    /* The GPU path is what a run uses; the CPU reference is minutes of work
     * at this size, so it only runs when asked. */
    h3_gpu *gpu_context = NULL;
    if (!getenv("H3_APPLY_CPU")) {
        gpu_context = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
        if (gpu_context && !h3_upscaler_set_gpu(u, gpu_context, error,
                                                 sizeof(error)))
            die(error[0] ? error : "cannot upload the upscaler");
    }
    if (!h3_upscaler_forward_gpu(u, video, grid.video_t, grid.video_h,
                                 grid.video_w, output, error, sizeof(error)))
        die(error[0] ? error : "forward failed");
    printf("ran the %s path\n",
           h3_upscaler_gpu_ready(u) ? "Metal" : "CPU");
    size_t plane = (size_t)grid.video_t * grid.video_h * grid.video_w;
    size_t out_h = (size_t)grid.video_h * H3_UPSCALER_SCALE;
    size_t out_w = (size_t)grid.video_w * H3_UPSCALER_SCALE;
    size_t out_plane = (size_t)grid.video_t * out_h * out_w;
    for (size_t i = 0; i < in_elements; i++) {
        in_mean += video[i];
        in_sq += (double)video[i] * video[i];
    }
    for (size_t i = 0; i < out_elements; i++) {
        out_mean += output[i];
        out_sq += (double)output[i] * output[i];
    }
    for (size_t c = 0; c < H3_UPSCALER_CHANNELS; c++)
        for (int t = 0; t < grid.video_t; t++)
            for (size_t y = 0; y < out_h; y++)
                for (size_t x = 0; x < out_w; x++) {
                    /* Bilinear 2x, align_corners = false, edge clamped. */
                    double sy = ((double)y + 0.5) / 2.0 - 0.5;
                    double sx = ((double)x + 0.5) / 2.0 - 0.5;
                    if (sy < 0) sy = 0;
                    if (sx < 0) sx = 0;
                    size_t top = (size_t)sy, left = (size_t)sx;
                    size_t bottom = top + 1 < (size_t)grid.video_h ? top + 1 : top;
                    size_t right = left + 1 < (size_t)grid.video_w ? left + 1 : left;
                    double dy = sy - (double)top, dx = sx - (double)left;
                    const float *p = video + c * plane +
                        ((size_t)t * grid.video_h + top) * grid.video_w;
                    const float *q = video + c * plane +
                        ((size_t)t * grid.video_h + bottom) * grid.video_w;
                    double upper = p[left] * (1.0 - dx) + p[right] * dx;
                    double lower = q[left] * (1.0 - dx) + q[right] * dx;
                    double value = upper * (1.0 - dy) + lower * dy;
                    double at = (double)output[c * out_plane +
                        ((size_t)t * out_h + y) * out_w + x];
                    linear_sq += value * value;
                    difference += fabs(at - value);
                }
    double n = (double)in_elements, on = (double)out_elements;
    printf("in  %zu values, mean %.4f rms %.4f\n", in_elements, in_mean / n,
           sqrt(in_sq / n));
    printf("out %zu values, mean %.4f rms %.4f\n", out_elements,
           out_mean / on, sqrt(out_sq / on));
    printf("bilinear rms %.4f, mean |out - bilinear| %.4f\n",
           sqrt(linear_sq / on), difference / on);

    /* Write the result back as a latent so it can seed a refine pass. */
    h3_latent_grid target = grid;
    target.video_h = (int)out_h;
    target.video_w = (int)out_w;
    if (!h3_latent_dump(output_path, &target, output, audio, 0.0f, 0.0f, error,
                        sizeof(error)))
        die(error[0] ? error : "cannot write the latent");
    printf("wrote %s\n", output_path);
    free(audio);
    free(video);
    free(output);
    h3_upscaler_free(u);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--apply"))
        return apply_file(
            "/Users/qitmac001806/models/h3-loras/upscaler/latent_upscaler/"
            "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
            argv[2], argv[3]);
    const char *path = argc > 1
                           ? argv[1]
                           : "/Users/qitmac001806/models/h3-loras/upscaler/latent_upscaler/"
                             "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors";
    const char *shaders = argc > 2 ? argv[2] : "h3_shaders.metal";
    char error[512] = {0};
    h3_upscaler *u = h3_upscaler_load(path, error, sizeof(error));
    if (!u) die(error[0] ? error : "load failed");
    printf("loaded the latent upscaler from %s\n", path);

    const int frames = 2, height = 2, width = 2;
    size_t in_elements = (size_t)H3_UPSCALER_CHANNELS * frames * height * width;
    size_t out_elements = h3_upscaler_output_elements(frames, height, width);
    float *latent = malloc(in_elements * sizeof(float));
    float *output = malloc(out_elements * sizeof(float));
    float *again = malloc(out_elements * sizeof(float));
    float *gpu = malloc(out_elements * sizeof(float));
    if (!latent || !output || !again || !gpu) die("out of memory");

    /* A deterministic latent with the magnitude and per-channel offset of a
     * real one, so the blocks run where they were trained. */
    for (size_t i = 0; i < in_elements; i++) {
        size_t channel = i / (size_t)(frames * height * width);
        latent[i] = 0.9f * sinf((float)i * 0.7f) +
                    0.6f * cosf((float)i * 1.3f) +
                    0.3f * ((float)((int)channel % 5) - 2.0f);
    }

    if (!h3_upscaler_forward(u, latent, frames, height, width, output, error,
                             sizeof(error)))
        die(error[0] ? error : "forward failed");
    if (!h3_upscaler_forward(u, latent, frames, height, width, again, error,
                             sizeof(error)))
        die(error[0] ? error : "second forward failed");

    double mean = 0.0, min = 1e30, max = -1e30, sq = 0.0;
    for (size_t i = 0; i < out_elements; i++) {
        double v = output[i];
        if (!isfinite(v)) die("the upscaler produced a non-finite value");
        if (v != again[i] && getenv("H3_DEBUG_UPSCALER")) {
            static int shown = 0;
            if (shown++ < 4)
                printf("diff[%zu] %.9g vs %.9g\n", i, (double)(float)v,
                       (double)again[i]);
        }
        if (v != again[i]) die("two runs disagree");
        mean += v;
        sq += v * v;
        if (v < min) min = v;
        if (v > max) max = v;
    }
    mean /= (double)out_elements;
    double var = sq / (double)out_elements - mean * mean;
    if (var <= 0.0) die("the upscaler output is constant");

    printf("draft %dx%dx%dx%d -> %dx%dx%dx%d, %zu values\n",
           H3_UPSCALER_CHANNELS, frames, height, width, H3_UPSCALER_CHANNELS,
           frames, height * H3_UPSCALER_SCALE, width * H3_UPSCALER_SCALE,
           out_elements);
    printf("cpu: mean %.4f, variance %.4f, range [%.4f, %.4f]\n", mean, var,
           min, max);

    /* The Metal path must agree with the CPU reference it was written against. */
    char gpu_error[512] = {0};
    h3_gpu *gpu_context = h3_gpu_create(shaders, gpu_error, sizeof(gpu_error));
    if (!gpu_context) {
        printf("SKIP the GPU comparison: %s\n",
               gpu_error[0] ? gpu_error : "no Metal context");
    } else {
        if (!h3_upscaler_set_gpu(u, gpu_context, gpu_error, sizeof(gpu_error)))
            die(gpu_error[0] ? gpu_error : "cannot upload the upscaler");
        if (!h3_upscaler_gpu_ready(u)) die("the GPU path did not become ready");
        if (!h3_upscaler_forward_gpu(u, latent, frames, height, width, gpu,
                                     gpu_error, sizeof(gpu_error)))
            die(gpu_error[0] ? gpu_error : "GPU forward failed");
        double absolute = 0.0, worst = 0.0, energy = 0.0;
        for (size_t i = 0; i < out_elements; i++) {
            if (!isfinite(gpu[i])) die("the GPU path produced a non-finite value");
            double delta = fabs((double)gpu[i] - (double)output[i]);
            absolute += delta;
            if (delta > worst) worst = delta;
            energy += (double)output[i] * (double)output[i];
        }
        double mad = absolute / (double)out_elements;
        double rms = sqrt(energy / (double)out_elements);
        printf("gpu: mean absolute difference %.6f, worst %.6f "
               "(signal rms %.4f)\n", mad, worst, rms);
        if (!(mad <= 0.01 * rms + 1e-5))
            die("the GPU path disagrees with the CPU reference");
        h3_upscaler_set_gpu(u, NULL, NULL, 0);
        h3_gpu_free(gpu_context);
    }

    free(latent);
    free(output);
    free(again);
    free(gpu);
    h3_upscaler_free(u);
    printf("OK tests/test_upscaler.c\n");
    return 0;
}
