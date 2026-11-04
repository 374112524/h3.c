#include "h3_latent_io.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H3_LATENT_MAGIC 0x4E493348u /* "H3IN" */
#define H3_LATENT_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t video_channels;
    int32_t video_t;
    int32_t video_h;
    int32_t video_w;
    int32_t audio_channels;
    int32_t audio_streams;
    int32_t audio_t;
    float video_sigma;
    float audio_sigma;
    int32_t reserved[2];
} h3_latent_header;

_Static_assert(sizeof(h3_latent_header) == H3_LATENT_HEADER_BYTES,
               "the latent dump header must stay the size callers pre-check");

static void h3_latent_fail(char *error, size_t error_size, const char *format,
                           ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

size_t h3_latent_video_elements(const h3_latent_grid *grid) {
    if (!grid || grid->video_channels < 1 || grid->video_t < 1 ||
        grid->video_h < 1 || grid->video_w < 1) return 0;
    size_t count = (size_t)grid->video_channels * (size_t)grid->video_t;
    if (count > SIZE_MAX / (size_t)grid->video_h) return 0;
    count *= (size_t)grid->video_h;
    if (count > SIZE_MAX / (size_t)grid->video_w) return 0;
    count *= (size_t)grid->video_w;
    return count;
}

size_t h3_latent_audio_elements(const h3_latent_grid *grid) {
    if (!grid || grid->audio_channels < 1 || grid->audio_streams < 1 ||
        grid->audio_t < 1) return 0;
    size_t count = (size_t)grid->audio_channels * (size_t)grid->audio_streams;
    if (count > SIZE_MAX / (size_t)grid->audio_t) return 0;
    return count * (size_t)grid->audio_t;
}

int h3_latent_grid_valid(const h3_latent_grid *grid) {
    return grid && h3_latent_video_elements(grid) &&
        h3_latent_audio_elements(grid);
}

int h3_latent_dump(const char *path, const h3_latent_grid *grid,
                   const float *video, const float *audio,
                   float video_sigma, float audio_sigma,
                   char *error, size_t error_size) {
    if (!path || !*path) {
        h3_latent_fail(error, error_size, "empty latent dump path");
        return 0;
    }
    if (!h3_latent_grid_valid(grid) || !video || !audio) {
        h3_latent_fail(error, error_size, "invalid latent grid to dump");
        return 0;
    }
    size_t video_elements = h3_latent_video_elements(grid);
    size_t audio_elements = h3_latent_audio_elements(grid);
    if (video_elements > SIZE_MAX / sizeof(*video) ||
        audio_elements > SIZE_MAX / sizeof(*audio)) {
        h3_latent_fail(error, error_size, "latent grid is too large to dump");
        return 0;
    }
    char temporary[4096];
    if (snprintf(temporary, sizeof(temporary), "%s.tmp", path) >=
        (int)sizeof(temporary)) {
        h3_latent_fail(error, error_size, "latent dump path is too long");
        return 0;
    }
    remove(temporary);
    FILE *stream = fopen(temporary, "wb");
    if (!stream) {
        h3_latent_fail(error, error_size, "cannot open the latent dump for writing");
        return 0;
    }
    h3_latent_header header;
    memset(&header, 0, sizeof(header));
    header.magic = H3_LATENT_MAGIC;
    header.version = H3_LATENT_VERSION;
    header.video_channels = grid->video_channels;
    header.video_t = grid->video_t;
    header.video_h = grid->video_h;
    header.video_w = grid->video_w;
    header.audio_channels = grid->audio_channels;
    header.audio_streams = grid->audio_streams;
    header.audio_t = grid->audio_t;
    header.video_sigma = video_sigma;
    header.audio_sigma = audio_sigma;
    int ok = fwrite(&header, sizeof(header), 1, stream) == 1 &&
        fwrite(video, sizeof(*video), video_elements, stream) == video_elements &&
        fwrite(audio, sizeof(*audio), audio_elements, stream) == audio_elements;
    if (ok) ok = fflush(stream) == 0 && fclose(stream) == 0;
    else fclose(stream);
    if (!ok || rename(temporary, path) != 0) {
        remove(temporary);
        h3_latent_fail(error, error_size, "cannot write the latent dump");
        return 0;
    }
    return 1;
}

int h3_latent_load(const char *path, h3_latent_grid *grid, float **video,
                   float **audio, char *error, size_t error_size) {
    if (grid) memset(grid, 0, sizeof(*grid));
    if (video) *video = NULL;
    if (audio) *audio = NULL;
    if (!path || !*path || !grid || !video || !audio) {
        h3_latent_fail(error, error_size, "invalid latent load request");
        return 0;
    }
    FILE *stream = fopen(path, "rb");
    if (!stream) {
        h3_latent_fail(error, error_size, "cannot open the dumped latent file");
        return 0;
    }
    h3_latent_header header;
    if (fread(&header, sizeof(header), 1, stream) != 1 ||
        header.magic != H3_LATENT_MAGIC) {
        fclose(stream);
        h3_latent_fail(error, error_size, "%s is not an H3 latent dump", path);
        return 0;
    }
    if (header.version != H3_LATENT_VERSION) {
        fclose(stream);
        h3_latent_fail(error, error_size, "latent dump version %u is unsupported",
                       header.version);
        return 0;
    }
    h3_latent_grid candidate = {header.video_channels, header.video_t,
                                header.video_h, header.video_w,
                                header.audio_channels, header.audio_streams,
                                header.audio_t};
    size_t video_elements = h3_latent_video_elements(&candidate);
    size_t audio_elements = h3_latent_audio_elements(&candidate);
    if (!video_elements || !audio_elements ||
        video_elements > SIZE_MAX / sizeof(float) ||
        audio_elements > SIZE_MAX / sizeof(float)) {
        fclose(stream);
        h3_latent_fail(error, error_size, "the dumped latent grid is invalid");
        return 0;
    }
    float *video_buffer = malloc(video_elements * sizeof(*video_buffer));
    float *audio_buffer = malloc(audio_elements * sizeof(*audio_buffer));
    int ok = video_buffer && audio_buffer &&
        fread(video_buffer, sizeof(*video_buffer), video_elements, stream) ==
            video_elements &&
        fread(audio_buffer, sizeof(*audio_buffer), audio_elements, stream) ==
            audio_elements;
    fclose(stream);
    if (!ok) {
        free(video_buffer);
        free(audio_buffer);
        h3_latent_fail(error, error_size, "cannot read the dumped latent file");
        return 0;
    }
    *grid = candidate;
    *video = video_buffer;
    *audio = audio_buffer;
    if (error && error_size) error[0] = '\0';
    return 1;
}

static float h3_latent_clamp_axis(float value, int extent) {
    if (value < 0.0f) return 0.0f;
    float last = (float)(extent - 1);
    return value > last ? last : value;
}

float *h3_latent_resample_video(const float *source,
                                const h3_latent_grid *grid,
                                int height, int width) {
    if (!source || !h3_latent_grid_valid(grid) || height < 1 || width < 1)
        return NULL;
    size_t planes = (size_t)grid->video_channels * (size_t)grid->video_t;
    size_t source_area = (size_t)grid->video_h * (size_t)grid->video_w;
    size_t target_area = (size_t)height * (size_t)width;
    if (planes > SIZE_MAX / target_area) return NULL;
    float *out = malloc(planes * target_area * sizeof(*out));
    if (!out) return NULL;
    if (height == grid->video_h && width == grid->video_w) {
        memcpy(out, source, planes * source_area * sizeof(*out));
        return out;
    }
    float vertical_step = (float)grid->video_h / (float)height;
    float horizontal_step = (float)grid->video_w / (float)width;
    for (size_t plane = 0; plane < planes; plane++) {
        const float *from = source + plane * source_area;
        float *to = out + plane * target_area;
        for (int y = 0; y < height; y++) {
            float sy = h3_latent_clamp_axis(((float)y + 0.5f) * vertical_step -
                                            0.5f, grid->video_h);
            int y0 = (int)sy;
            int y1 = y0 + 1 < grid->video_h ? y0 + 1 : y0;
            float fy = sy - (float)y0;
            for (int x = 0; x < width; x++) {
                float sx = h3_latent_clamp_axis(
                    ((float)x + 0.5f) * horizontal_step - 0.5f, grid->video_w);
                int x0 = (int)sx;
                int x1 = x0 + 1 < grid->video_w ? x0 + 1 : x0;
                float fx = sx - (float)x0;
                float top = from[y0 * grid->video_w + x0] * (1.0f - fx) +
                            from[y0 * grid->video_w + x1] * fx;
                float bottom = from[y1 * grid->video_w + x0] * (1.0f - fx) +
                               from[y1 * grid->video_w + x1] * fx;
                to[y * width + x] = top * (1.0f - fy) + bottom * fy;
            }
        }
    }
    return out;
}

static int compare_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

float h3_latent_consistency_lift(float *destination, const float *direct,
                                 const float *anchor,
                                 const h3_latent_grid *grid, float rho,
                                 float w_min, float w_max) {
    if (!destination || !direct || !anchor || !h3_latent_grid_valid(grid) ||
        grid->video_h < 1 || grid->video_w < 1 || rho <= 0.0f ||
        w_max <= 0.0f) {
        if (rho <= 0.0f || w_max <= 0.0f) return 0.0f;
        return -1.0f;
    }
    if (rho > 1.0f) rho = 1.0f;
    if (w_min < 0.0f) w_min = 0.0f;
    size_t planes = (size_t)grid->video_channels * (size_t)grid->video_t;
    size_t area = (size_t)grid->video_h * (size_t)grid->video_w;
    if (planes > SIZE_MAX / area) return -1.0f;
    /* Per-location risk: the mean absolute residual over channels and time. */
    float *risk = calloc(area, sizeof(*risk));
    float *sorted = malloc(area * sizeof(*sorted));
    if (!risk || !sorted) { free(risk); free(sorted); return -1.0f; }
    for (size_t plane = 0; plane < planes; plane++) {
        const float *from = direct + plane * area;
        const float *to = anchor + plane * area;
        for (size_t pixel = 0; pixel < area; pixel++)
            risk[pixel] += fabsf(to[pixel] - from[pixel]);
    }
    for (size_t pixel = 0; pixel < area; pixel++)
        risk[pixel] /= (float)planes;
    memcpy(sorted, risk, area * sizeof(*sorted));
    qsort(sorted, area, sizeof(*sorted), compare_float);
    size_t rank = (size_t)((1.0f - rho) * (float)(area - 1));
    float threshold = sorted[rank];
    float low = risk[0], high = risk[0];
    for (size_t pixel = 0; pixel < area; pixel++) {
        if (risk[pixel] < threshold) continue;
        if (risk[pixel] > high) high = risk[pixel];
        if (risk[pixel] < low) low = risk[pixel];
    }
    float span = high - low;
    double weight_sum = 0.0;
    size_t corrected = 0;
    for (size_t pixel = 0; pixel < area; pixel++) {
        if (risk[pixel] < threshold) continue;
        float w = span > 1e-12f
            ? w_min + (w_max - w_min) * (risk[pixel] - low) / span
            : w_max;
        weight_sum += w;
        corrected++;
        for (size_t plane = 0; plane < planes; plane++) {
            size_t index = plane * area + pixel;
            destination[index] = direct[index] +
                w * (anchor[index] - direct[index]);
        }
    }
    free(risk);
    free(sorted);
    return corrected ? (float)(weight_sum / (double)corrected) : 0.0f;
}

void h3_latent_mix_noise(float *destination, const float *clean,
                         const float *noise, size_t elements, float sigma) {
    if (!destination || !clean || !noise) return;
    if (sigma <= 0.0f) {
        if (clean != destination)
            memcpy(destination, clean, elements * sizeof(*destination));
        return;
    }
    if (sigma >= 1.0f) {
        if (noise != destination)
            memcpy(destination, noise, elements * sizeof(*destination));
        return;
    }
    float keep = 1.0f - sigma;
    for (size_t index = 0; index < elements; index++)
        destination[index] = keep * clean[index] + sigma * noise[index];
}
