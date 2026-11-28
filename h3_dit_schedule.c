#include "h3_dit_schedule.h"
#include "h3_cache.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum {
    TIME_INPUT = 256,
    TIME_HIDDEN = 5376,
    BLOCK_OUTPUT = H3_DIT_MODALITIES * H3_DIT_ADALN_SLOTS * H3_DIT_HIDDEN,
    FINAL_OUTPUT = 2 * H3_DIT_HIDDEN
};

struct h3_dit_schedule {
    h3_gpu *gpu;
    int steps;
    /* Global index of this schedule's first step. A full schedule starts at 0;
     * a draft-run slice starts at the draft boundary, so step-window gates
     * (sparse-start, token-reduction steps) can target global denoise steps. */
    int first_step;
    uint32_t time_rows;
    uint32_t *video_rows;
    uint32_t *audio_rows;
    uint32_t *visual_condition_rows;
    uint32_t *audio_condition_rows;
    h3_gpu_tensor *blocks[H3_DIT_BLOCKS];
    h3_gpu_tensor *final;
    /* A slice of another schedule's tables: it owns its row maps only, and the
     * tables belong to `owner`, which is the schedule it was cut from. */
    h3_dit_schedule *owner;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(h3_gpu *gpu, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(gpu));
    return 0;
}

static h3_gpu_tensor *weight_f32_1d(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name, uint64_t width,
                                    char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(store, gpu, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *weight_f32_2d(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name, uint64_t rows,
                                    uint64_t columns, char *error,
                                    size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(store, gpu, name, 2, shape, error, error_size);
}

static h3_gpu_tensor *weight_bf16_1d(const h3_weight_store *store, h3_gpu *gpu,
                                     const char *name, uint64_t width,
                                     char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(store, gpu, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *weight_bf16_2d(const h3_weight_store *store, h3_gpu *gpu,
                                     const char *name, uint64_t rows,
                                     uint64_t columns, char *error,
                                     size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(store, gpu, name, 2, shape, error, error_size);
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

int h3_adaln_curve_interpolate(const float *times, size_t count,
                               const float *table, uint32_t table_rows,
                               uint32_t dimensions, float *output) {
    if (!times || !table || !output || table_rows < 2 || !dimensions ||
        count > SIZE_MAX / dimensions) return 0;
    for (size_t row = 0; row < count; row++) {
        float time = times[row];
        if (!isfinite(time)) return 0;
        float position = (time < 0.0f ? 0.0f : time > 1.0f ? 1.0f : time) *
                         (float)(table_rows - 1);
        float lower = floorf(position);
        uint32_t index = (uint32_t)lower;
        if (index > table_rows - 2) index = table_rows - 2;
        float fraction = position - (float)index;
        const float *left = table + (size_t)index * dimensions;
        const float *right = left + dimensions;
        float *destination = output + row * dimensions;
        for (uint32_t dimension = 0; dimension < dimensions; dimension++)
            destination[dimension] = left[dimension] +
                (right[dimension] - left[dimension]) * fraction;
    }
    return 1;
}

static int prepare_rows(h3_dit_schedule *schedule,
                        const h3_sigma_schedule *sigmas,
                        int visual_condition, int audio_condition,
                        float cond_aug, const float *curve_table,
                        uint32_t curve_rows, uint32_t curve_dimensions,
                        float **features_out, char *error,
                        size_t error_size) {
    schedule->steps = sigmas->steps;
    schedule->video_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->video_rows));
    schedule->audio_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->audio_rows));
    if (visual_condition)
        schedule->visual_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->visual_condition_rows));
    if (audio_condition)
        schedule->audio_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->audio_condition_rows));
    if (!schedule->video_rows || !schedule->audio_rows ||
        (visual_condition && !schedule->visual_condition_rows) ||
        (audio_condition && !schedule->audio_condition_rows)) {
        fail(error, error_size, "out of memory allocating timestep row maps");
        return 0;
    }
    uint32_t count = 0;
    for (int step = 0; step < sigmas->steps; step++) {
        float video = 1.0f - sigmas->video[step];
        float audio = 1.0f - sigmas->audio[step];
        if (video == audio) {
            schedule->video_rows[step] = count;
            schedule->audio_rows[step] = count++;
        } else if (video < audio) {
            schedule->video_rows[step] = count++;
            schedule->audio_rows[step] = count++;
        } else {
            schedule->audio_rows[step] = count++;
            schedule->video_rows[step] = count++;
        }
    }
    uint32_t visual_condition_row = UINT32_MAX;
    uint32_t audio_condition_row = UINT32_MAX;
    if (visual_condition) visual_condition_row = count++;
    if (audio_condition) audio_condition_row = count++;
    for (int step = 0; step < sigmas->steps; step++) {
        float video = 1.0f - sigmas->video[step];
        float audio = 1.0f - sigmas->audio[step];
        /* ComfyUI pins the visual condition row to max(t_video, vis_aug).
         * Parametrizing the pin keeps cond_aug's two effects consistent:
         * mixing the latent and labelling its timestep use the same aug. */
        if (visual_condition)
            schedule->visual_condition_rows[step] = video >= cond_aug ?
                schedule->video_rows[step] : visual_condition_row;
        if (audio_condition)
            schedule->audio_condition_rows[step] = audio >= 1.0f ?
                schedule->audio_rows[step] : audio_condition_row;
    }
    schedule->time_rows = count;
    if (!count || count > UINT32_MAX / TIME_INPUT) {
        fail(error, error_size, "invalid number of timestep rows");
        return 0;
    }
    uint32_t feature_dimensions = curve_table ? curve_dimensions : TIME_INPUT;
    if (!feature_dimensions || count > SIZE_MAX / feature_dimensions) {
        fail(error, error_size, "invalid AdaLN feature dimensions");
        return 0;
    }
    float *times = calloc(count, sizeof(*times));
    float *features = malloc((size_t)count * feature_dimensions *
                             sizeof(*features));
    if (!times || !features) {
        free(times);
        free(features);
        fail(error, error_size, "out of memory allocating timestep features");
        return 0;
    }
    for (int step = 0; step < sigmas->steps; step++) {
        times[schedule->video_rows[step]] = 1.0f - sigmas->video[step];
        times[schedule->audio_rows[step]] = 1.0f - sigmas->audio[step];
    }
    if (visual_condition) times[visual_condition_row] = cond_aug;
    if (audio_condition) times[audio_condition_row] = 1.0f;
    if (curve_table) {
        if (!h3_adaln_curve_interpolate(times, count, curve_table, curve_rows,
                                        curve_dimensions, features)) {
            free(times);
            free(features);
            fail(error, error_size, "cannot interpolate the AdaLN curve table");
            return 0;
        }
    } else {
        for (uint32_t row = 0; row < count; row++) {
            for (uint32_t index = 0; index < TIME_INPUT / 2; index++) {
                float frequency = expf(-logf(10000.0f) *
                                       (float)index / (float)(TIME_INPUT / 2));
                float angle = times[row] * frequency;
                features[(size_t)row * TIME_INPUT + index] = cosf(angle);
                features[(size_t)row * TIME_INPUT + TIME_INPUT / 2 + index] =
                    sinf(angle);
            }
        }
    }
    free(times);
    *features_out = features;
    return 1;
}

static h3_gpu_tensor *time_embeddings(const h3_weight_store *weights,
                                      h3_gpu *gpu, uint32_t rows,
                                      const float *features, char *error,
                                      size_t error_size) {
    h3_gpu_tensor *input = h3_gpu_tensor_from_f32(
        gpu, features, (size_t)rows * TIME_INPUT);
    h3_gpu_tensor *in_w = weight_f32_2d(weights, gpu,
        "time_embedder.proj_in.weight", TIME_HIDDEN, TIME_INPUT,
        error, error_size);
    h3_gpu_tensor *in_b = weight_f32_1d(weights, gpu,
        "time_embedder.proj_in.bias", TIME_HIDDEN, error, error_size);
    h3_gpu_tensor *out_w = weight_f32_2d(weights, gpu,
        "time_embedder.proj_out.weight", H3_DIT_TIME_DIM, TIME_HIDDEN,
        error, error_size);
    h3_gpu_tensor *out_b = weight_f32_1d(weights, gpu,
        "time_embedder.proj_out.bias", H3_DIT_TIME_DIM, error, error_size);
    h3_gpu_tensor *hidden = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *activated = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *output = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *bf16 = h3_gpu_tensor_new_bf16(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *silu = h3_gpu_tensor_new_bf16(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *result = NULL;
    h3_gpu_tensor *all[] = {input, in_w, in_b, out_w, out_b, hidden,
                            activated, output, bf16, silu};
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate timestep tensors: %s",
                     h3_gpu_error(gpu));
            goto cleanup;
        }
    }
    if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                "begin timestep embedding") ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, hidden, input, in_w, in_b, rows,
                                       TIME_INPUT, TIME_HIDDEN),
                error, error_size, "timestep input projection") ||
        !gpu_op(gpu, h3_gpu_silu_f32(gpu, activated, hidden,
                                     rows * TIME_HIDDEN),
                error, error_size, "timestep SiLU") ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, output, activated, out_w, out_b,
                                       rows, TIME_HIDDEN, H3_DIT_TIME_DIM),
                error, error_size, "timestep output projection") ||
        !gpu_op(gpu, h3_gpu_cast_f32_to_bf16(
                        gpu, bf16, output, rows * H3_DIT_TIME_DIM),
                error, error_size, "timestep BF16 cast") ||
        !gpu_op(gpu, h3_gpu_silu_bf16(gpu, silu, bf16,
                                      rows * H3_DIT_TIME_DIM),
                error, error_size, "timestep AdaLN SiLU") ||
        !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                "submit timestep embedding")) {
        goto cleanup;
    }
    result = silu;
    silu = NULL;
cleanup:
    free_tensor(&input);
    free_tensor(&in_w);
    free_tensor(&in_b);
    free_tensor(&out_w);
    free_tensor(&out_b);
    free_tensor(&hidden);
    free_tensor(&activated);
    free_tensor(&output);
    free_tensor(&bf16);
    free_tensor(&silu);
    return result;
}

/* ---- Materialized AdaLN cache -----------------------------------------
 * The per-step tables are pure functions of the AdaLN weights and the sigma
 * grid. Materializing them reads ~26 GiB of shards and runs 50 projections,
 * so persisting them turns that into a ~135 MB read. The bytes written are
 * read back from the same tensors the kernels consume, so a hit cannot change
 * the result. */
enum {
    ADALN_CACHE_MAGIC = 0x4e4c4441u, /* "ADLN" */
    ADALN_CACHE_VERSION = 2u
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t blocks;
    uint32_t time_rows;
    uint32_t time_dimensions;
    uint32_t block_output;
    uint32_t final_output;
} adaln_cache_header;

static int adaln_cache_read_table(FILE *file, h3_gpu *gpu, size_t elements,
                                  h3_gpu_tensor **table) {
    uint16_t *host = malloc(elements * sizeof(*host));
    if (!host) return 0;
    int ok = fread(host, sizeof(*host), elements, file) == elements;
    h3_gpu_tensor *tensor = ok ? h3_gpu_tensor_new_bf16(gpu, elements) : NULL;
    ok = ok && tensor && h3_gpu_tensor_write_bf16(tensor, host, elements);
    free(host);
    if (!ok) {
        h3_gpu_tensor_free(tensor);
        return 0;
    }
    *table = tensor;
    return 1;
}

static int adaln_cache_restore(h3_dit_schedule *schedule, const char *path,
                               uint32_t time_dimensions) {
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    adaln_cache_header header;
    int ok = fread(&header, sizeof(header), 1, file) == 1 &&
        header.magic == ADALN_CACHE_MAGIC &&
        header.version == ADALN_CACHE_VERSION &&
        header.blocks == H3_DIT_BLOCKS &&
        header.time_rows == schedule->time_rows &&
        header.time_dimensions == time_dimensions &&
        header.block_output == BLOCK_OUTPUT &&
        header.final_output == FINAL_OUTPUT;
    size_t block_elements = (size_t)schedule->time_rows * BLOCK_OUTPUT;
    size_t final_elements = (size_t)schedule->time_rows * FINAL_OUTPUT;
    for (unsigned block = 0; ok && block < H3_DIT_BLOCKS; block++)
        ok = adaln_cache_read_table(file, schedule->gpu, block_elements,
                                    &schedule->blocks[block]);
    if (ok)
        ok = adaln_cache_read_table(file, schedule->gpu, final_elements,
                                    &schedule->final);
    fclose(file);
    if (!ok) {
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
            h3_gpu_tensor_free(schedule->blocks[block]);
        h3_gpu_tensor_free(schedule->final);
        return 0;
    }
    return 1;
}

static void adaln_cache_write_table(FILE *file, const h3_gpu_tensor *table,
                                    size_t elements, int *ok) {
    uint16_t *host = malloc(elements * sizeof(*host));
    if (!host) {
        *ok = 0;
        return;
    }
    *ok = h3_gpu_tensor_read_bf16(table, host, elements) &&
        fwrite(host, sizeof(*host), elements, file) == elements;
    free(host);
}

static void adaln_cache_save(const h3_dit_schedule *schedule, const char *path,
                             uint32_t time_dimensions) {
    char temporary[640];
    if (snprintf(temporary, sizeof(temporary), "%s.tmp", path) <= 0) return;
    FILE *file = fopen(temporary, "wb");
    if (!file) return;
    adaln_cache_header header = {
        ADALN_CACHE_MAGIC, ADALN_CACHE_VERSION, H3_DIT_BLOCKS,
        schedule->time_rows, time_dimensions, BLOCK_OUTPUT, FINAL_OUTPUT
    };
    int ok = fwrite(&header, sizeof(header), 1, file) == 1;
    size_t block_elements = (size_t)schedule->time_rows * BLOCK_OUTPUT;
    size_t final_elements = (size_t)schedule->time_rows * FINAL_OUTPUT;
    for (unsigned block = 0; ok && block < H3_DIT_BLOCKS; block++)
        adaln_cache_write_table(file, schedule->blocks[block], block_elements,
                                &ok);
    if (ok)
        adaln_cache_write_table(file, schedule->final, final_elements, &ok);
    if (fclose(file) != 0) ok = 0;
    if (ok) {
        if (rename(temporary, path) != 0) remove(temporary);
    } else {
        remove(temporary);
    }
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: AdaLN cache %s %s\n",
                ok ? "written to" : "write failed at", temporary);
}

/* Append one "|name=value" component to a cache variant. Returns 0 when the
 * component would not fit, so the caller can refuse to use the cache instead
 * of colliding with a schedule that produced different tables. */
static int adaln_variant_append(char *variant, size_t capacity, size_t *length,
                                const char *name, const char *value) {
    if (!value || !*value) return 1;
    int written = snprintf(variant + *length, capacity - *length, "|%s=%s",
                           name, value);
    if (written < 0 || (size_t)written >= capacity - *length) return 0;
    *length += (size_t)written;
    return 1;
}

static int adaln_lora_variant_append(char *variant, size_t capacity,
                                     size_t *length, const char *name,
                                     h3_lora *lora) {
    if (!lora || !h3_lora_has_module(lora, H3_LORA_MODULE_ADALN)) return 1;
    const char *path = h3_lora_path(lora);
    struct stat status;
    if (!path || stat(path, &status) != 0) return 0;
    char value[1200];
    int written = snprintf(value, sizeof(value), "%s:%lld:%lld:%ld:%.6g", path,
                           (long long)status.st_size,
                           (long long)status.st_mtimespec.tv_sec,
                           (long)status.st_mtimespec.tv_nsec,
                           (double)h3_lora_scale(lora));
    if (written <= 0 || (size_t)written >= sizeof(value)) return 0;
    return adaln_variant_append(variant, capacity, length, name, value);
}

static int adaln_store_variant_append(char *variant, size_t capacity,
                                      size_t *length,
                                      const h3_weight_store *store) {
    if (!store) return 1;
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t index = 0;; index++) {
        const char *path = h3_weight_store_path(store, index);
        if (!path) break;
        for (const unsigned char *byte = (const unsigned char *)path; *byte;
             byte++) {
            hash ^= *byte;
            hash *= UINT64_C(1099511628211);
        }
        struct stat status;
        if (stat(path, &status) != 0) return 0;
        uint64_t identity[] = {
            (uint64_t)status.st_size,
            (uint64_t)status.st_mtimespec.tv_sec,
            (uint64_t)status.st_mtimespec.tv_nsec
        };
        for (size_t field = 0; field < 3; field++) {
            for (unsigned byte = 0; byte < 8; byte++) {
                hash ^= (identity[field] >> (byte * 8)) & 0xffu;
                hash *= UINT64_C(1099511628211);
            }
        }
    }
    char value[32];
    snprintf(value, sizeof(value), "%016llx", (unsigned long long)hash);
    return adaln_variant_append(variant, capacity, length, "curve-model",
                                value);
}

static const char *adaln_weight_name(const h3_weight_store *store,
                                     const char *name, char *buffer,
                                     size_t capacity) {
    if (h3_weight_find(store, name, NULL)) return name;
    static const char *prefixes[] = {"diffusion_model.", "transformer.", "model."};
    for (size_t index = 0; index < sizeof(prefixes) / sizeof(prefixes[0]);
         index++) {
        int written = snprintf(buffer, capacity, "%s%s", prefixes[index], name);
        if (written > 0 && (size_t)written < capacity &&
            h3_weight_find(store, buffer, NULL)) return buffer;
    }
    return NULL;
}

static int adaln_project(const h3_weight_store *weights, h3_gpu *gpu,
                         const h3_gpu_tensor *time, uint32_t time_rows,
                         uint32_t output_rows, uint32_t time_dimensions,
                         int curve_mode, h3_lora *lora, h3_lora *adaln_lora,
                         const char *weight_name, const char *bias_name,
                         const char *scope, h3_gpu_tensor **output,
                         char *error, size_t error_size) {
    h3_gpu_tensor *weight = NULL;
    h3_gpu_tensor *bias = NULL;
    h3_gpu_tensor *wide = NULL;
    h3_gpu_tensor *table = NULL;
    float *host_weight = NULL;
    float *host_bias = NULL;
    char resolved_weight[256], resolved_bias[256];
    const char *weight_key = adaln_weight_name(weights, weight_name,
                                               resolved_weight,
                                               sizeof(resolved_weight));
    const char *bias_key = adaln_weight_name(weights, bias_name, resolved_bias,
                                             sizeof(resolved_bias));
    int ok = 0;
    if (!weight_key || !bias_key) {
        fail(error, error_size, "AdaLN weights are absent: %s / %s",
             weight_name, bias_name);
        goto cleanup;
    }
    if (curve_mode) {
        uint64_t shape[] = {output_rows, time_dimensions};
        uint64_t bias_shape[] = {output_rows};
        if (!h3_weight_read_f32(weights, weight_key, 2, shape, &host_weight,
                                error, error_size) ||
            !h3_weight_read_f32(weights, bias_key, 1, bias_shape, &host_bias,
                                error, error_size)) goto cleanup;
        if (!h3_lora_merge_adaln_f32(lora, host_weight, scope, output_rows,
                                     time_dimensions, error, error_size) ||
            !h3_lora_merge_adaln_f32(adaln_lora, host_weight, scope, output_rows,
                                     time_dimensions, error, error_size))
            goto cleanup;
        weight = h3_gpu_tensor_from_f32(
            gpu, host_weight, (size_t)output_rows * time_dimensions);
        bias = h3_gpu_tensor_from_f32(gpu, host_bias, output_rows);
        wide = h3_gpu_tensor_new_f32(
            gpu, (size_t)time_rows * output_rows);
        table = h3_gpu_tensor_new_bf16(gpu, (size_t)time_rows * output_rows);
        if (!weight || !bias || !wide || !table) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate curve AdaLN tensors: %s",
                     h3_gpu_error(gpu));
            goto cleanup;
        }
        if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size, scope) ||
            !gpu_op(gpu, h3_gpu_linear_f32(
                        gpu, wide, time, weight, bias, time_rows,
                        time_dimensions, output_rows),
                    error, error_size, scope) ||
            !gpu_op(gpu, h3_gpu_cast_f32_to_bf16(
                        gpu, table, wide, (uint32_t)((size_t)time_rows *
                                                    output_rows)),
                    error, error_size, scope) ||
            !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size, scope))
            goto cleanup;
    } else {
        weight = weight_bf16_2d(weights, gpu, weight_key, output_rows,
                                time_dimensions, error, error_size);
        bias = weight_bf16_1d(weights, gpu, bias_key, output_rows, error,
                              error_size);
        table = h3_gpu_tensor_new_bf16(gpu, (size_t)time_rows * output_rows);
        if (!weight || !bias || !table) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate AdaLN tensors: %s",
                     h3_gpu_error(gpu));
            goto cleanup;
        }
        static const h3_lora_layout layout = {0};
        if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size, scope) ||
            !gpu_op(gpu, h3_lora_merge(
                        lora, gpu, weight, scope, H3_LORA_MODULE_ADALN,
                        output_rows, time_dimensions, &layout, error,
                        error_size), error, error_size, scope) ||
            !gpu_op(gpu, h3_lora_merge(
                        adaln_lora, gpu, weight, scope, H3_LORA_MODULE_ADALN,
                        output_rows, time_dimensions, &layout, error,
                        error_size), error, error_size, scope) ||
            !gpu_op(gpu, h3_gpu_linear_bf16(
                        gpu, table, time, weight, bias, time_rows,
                        time_dimensions, output_rows),
                    error, error_size, scope) ||
            !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size, scope))
            goto cleanup;
        h3_lora_flush(lora);
        h3_lora_flush(adaln_lora);
    }
    *output = table;
    table = NULL;
    ok = 1;
cleanup:
    free(host_weight);
    free(host_bias);
    h3_gpu_tensor_free(weight);
    h3_gpu_tensor_free(bias);
    h3_gpu_tensor_free(wide);
    h3_gpu_tensor_free(table);
    return ok;
}

h3_dit_schedule *h3_dit_schedule_precompute(
    const h3_weight_store *weights, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition, float cond_aug,
    h3_lora *lora, h3_lora *adaln_lora,
    const h3_weight_store *adaln_weights,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !sigmas || sigmas->steps < 1 ||
        sigmas->steps > H3_MAX_STEPS) {
        fail(error, error_size, "invalid AdaLN schedule arguments");
        return NULL;
    }
    h3_dit_schedule *schedule = calloc(1, sizeof(*schedule));
    if (!schedule) {
        fail(error, error_size, "out of memory creating AdaLN schedule");
        return NULL;
    }
    schedule->gpu = gpu;
    const h3_weight_store *adaln_source = adaln_weights ? adaln_weights : weights;
    char curve_name[256];
    const char *curve_key = adaln_weight_name(adaln_source, "adaln_t_table",
                                              curve_name, sizeof(curve_name));
    const h3_st_tensor *curve_tensor = curve_key ?
        h3_weight_find(adaln_source, curve_key, NULL) : NULL;
    uint32_t curve_rows = 0;
    uint32_t time_dimensions = H3_DIT_TIME_DIM;
    float *curve_table = NULL;
    float *features = NULL;
    if (curve_tensor) {
        if (curve_tensor->dtype != H3_DTYPE_F32 || curve_tensor->ndim != 2 ||
            curve_tensor->shape[0] < 2 || curve_tensor->shape[0] > UINT32_MAX ||
            !curve_tensor->shape[1] || curve_tensor->shape[1] > 256 ||
            curve_tensor->shape[1] > UINT32_MAX) {
            fail(error, error_size,
                 "adaln_t_table must be F32 [2..UINT32_MAX, 1..256]");
            goto failed;
        }
        curve_rows = (uint32_t)curve_tensor->shape[0];
        time_dimensions = (uint32_t)curve_tensor->shape[1];
        uint64_t shape[] = {curve_rows, time_dimensions};
        if (!h3_weight_read_f32(adaln_source, curve_key, 2, shape,
                                &curve_table, error, error_size)) goto failed;
    }
    if (!prepare_rows(schedule, sigmas, visual_condition, audio_condition,
                      cond_aug, curve_table, curve_rows, time_dimensions,
                      &features, error, error_size)) goto failed;
    char cache_variant[1400], cache_dir[512], cache_path[608];
    snprintf(cache_variant, sizeof(cache_variant),
             "adaln|steps=%d|video=%.6g|audio=%.6g|rows=%u|vc=%d|ac=%d|vaug=%.6g",
             sigmas->steps, sigmas->video_shift, sigmas->audio_shift,
             schedule->time_rows, visual_condition, audio_condition,
             (double)cond_aug);
    /* A knot grid or a frozen audio stream changes the timestep rows at the
     * same step count, so both belong in the key. Runs without either keep the
     * released variant string. Appending must never truncate: a collided
     * variant would restore tables built for a different schedule.
     *
     * Read the freeze from the grid, not from H3_AUDIO_FROZEN: pass 2 now
     * freezes by default with no env var set, so a raw env read would key a
     * frozen tail identically to a live first pass and reuse its tables. A
     * frozen grid has audio[0] == 0 (the caller zeroes every step); a live one
     * starts above zero. This also covers draft/tail slices, whose audio
     * array is copied from the same frozen grid. */
    const char *frozen = sigmas->audio[0] == 0.0f ? "1" : NULL;
    size_t variant_length = strlen(cache_variant);
    char curve_value[32];
    if (curve_tensor)
        snprintf(curve_value, sizeof(curve_value), "%u", time_dimensions);
    int variant_complete =
        adaln_variant_append(cache_variant, sizeof(cache_variant),
                             &variant_length, "knots",
                             getenv("H3_SIGMA_KNOTS")) &&
        adaln_variant_append(cache_variant, sizeof(cache_variant),
                             &variant_length, "afreeze", frozen) &&
        adaln_variant_append(cache_variant, sizeof(cache_variant),
                             &variant_length, "curve",
                             curve_tensor ? curve_value : NULL) &&
        adaln_store_variant_append(cache_variant, sizeof(cache_variant),
                                   &variant_length, adaln_weights) &&
        adaln_lora_variant_append(cache_variant, sizeof(cache_variant),
                                  &variant_length, "adaln-lora", lora) &&
        adaln_lora_variant_append(cache_variant, sizeof(cache_variant),
                                  &variant_length, "adaln-lora2", adaln_lora);
    int cache_ready = variant_complete &&
        h3_cache_directory(weights, cache_variant, cache_dir,
                           sizeof(cache_dir)) &&
        h3_cache_path(cache_dir, "adaln.bin", cache_path,
                      sizeof(cache_path));
    if (cache_ready && adaln_cache_restore(schedule, cache_path,
                                           time_dimensions)) {
        free(features);
        free(curve_table);
        if (progress) progress((int)H3_DIT_BLOCKS, (int)H3_DIT_BLOCKS,
                               progress_opaque);
        if (getenv("H3_PROFILE"))
            fprintf(stderr, "h3: AdaLN tables restored from cache\n");
        return schedule;
    }
    h3_gpu_tensor *time = curve_tensor ?
        h3_gpu_tensor_from_f32(gpu, features,
                               (size_t)schedule->time_rows * time_dimensions) :
        time_embeddings(weights, gpu, schedule->time_rows, features, error,
                        error_size);
    free(features);
    features = NULL;
    if (!time) goto failed;

    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        char weight_name[128], bias_name[128], scope[64];
        snprintf(weight_name, sizeof(weight_name),
                 "blocks.%u.adaln_proj.linear.weight", block);
        snprintf(bias_name, sizeof(bias_name),
                 "blocks.%u.adaln_proj.linear.bias", block);
        snprintf(scope, sizeof(scope), "blocks.%u", block);
        if (!adaln_project(adaln_source, gpu, time, schedule->time_rows,
                           BLOCK_OUTPUT, time_dimensions, curve_tensor != NULL,
                           lora, adaln_lora, weight_name, bias_name, scope,
                           &schedule->blocks[block], error, error_size)) {
            h3_gpu_tensor_free(time);
            goto failed;
        }
        if (progress) progress((int)block + 1, (int)H3_DIT_BLOCKS,
                               progress_opaque);
    }

    if (!adaln_project(adaln_source, gpu, time, schedule->time_rows,
                       FINAL_OUTPUT, time_dimensions, curve_tensor != NULL,
                       lora, adaln_lora,
                       "final_layer.adaln_proj.linear.weight",
                       "final_layer.adaln_proj.linear.bias", "final_layer",
                       &schedule->final, error, error_size)) {
        h3_gpu_tensor_free(time);
        goto failed;
    }
    h3_gpu_tensor_free(time);
    /* Populating is opt-in on top of enabling the cache directory. */
    if (cache_ready && h3_cache_writes_enabled() &&
        h3_cache_prepare(cache_dir, NULL, 0))
        adaln_cache_save(schedule, cache_path, time_dimensions);
    free(curve_table);
    return schedule;

failed:
    free(features);
    free(curve_table);
    h3_dit_schedule_free(schedule);
    return NULL;
}

void h3_dit_schedule_free(h3_dit_schedule *schedule) {
    if (!schedule) return;
    if (!schedule->owner) {
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
            h3_gpu_tensor_free(schedule->blocks[block]);
        h3_gpu_tensor_free(schedule->final);
    }
    free(schedule->video_rows);
    free(schedule->audio_rows);
    free(schedule->visual_condition_rows);
    free(schedule->audio_condition_rows);
    free(schedule);
}

/* The steps `[first, first + steps)` of `source`, over the same tables. A
 * draft run's two passes want slices of one grid — the half canvas takes the
 * head, the full canvas the tail — and materializing the tables twice is the
 * expensive half of preparing a transformer, so the second pass shares them.
 * The tables hold a row per step of the whole grid, which is why a slice only
 * has to point its row maps at the absolute rows. */
h3_dit_schedule *h3_dit_schedule_slice(h3_dit_schedule *source, int first,
                                       int steps) {
    if (!source || first < 0 || steps < 1) return NULL;
    h3_dit_schedule *owner = source->owner ? source->owner : source;
    if (first > owner->steps || steps > owner->steps - first) return NULL;
    h3_dit_schedule *slice = calloc(1, sizeof(*slice));
    if (!slice) return NULL;
    slice->gpu = owner->gpu;
    slice->steps = steps;
    slice->first_step = owner->first_step + first;
    /* The tables span the owner's grid, and nothing sizes buffers from a
     * slice's time_rows. */
    slice->time_rows = owner->time_rows;
    slice->owner = owner;
    slice->video_rows = malloc((size_t)steps * sizeof(*slice->video_rows));
    slice->audio_rows = malloc((size_t)steps * sizeof(*slice->audio_rows));
    if (owner->visual_condition_rows)
        slice->visual_condition_rows = malloc(
            (size_t)steps * sizeof(*slice->visual_condition_rows));
    if (owner->audio_condition_rows)
        slice->audio_condition_rows = malloc(
            (size_t)steps * sizeof(*slice->audio_condition_rows));
    if (!slice->video_rows || !slice->audio_rows ||
        (owner->visual_condition_rows && !slice->visual_condition_rows) ||
        (owner->audio_condition_rows && !slice->audio_condition_rows)) {
        free(slice->video_rows);
        free(slice->audio_rows);
        free(slice->visual_condition_rows);
        free(slice->audio_condition_rows);
        free(slice);
        return NULL;
    }
    for (int index = 0; index < steps; index++) {
        slice->video_rows[index] = owner->video_rows[first + index];
        slice->audio_rows[index] = owner->audio_rows[first + index];
        if (slice->visual_condition_rows)
            slice->visual_condition_rows[index] =
                owner->visual_condition_rows[first + index];
        if (slice->audio_condition_rows)
            slice->audio_condition_rows[index] =
                owner->audio_condition_rows[first + index];
    }
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        slice->blocks[block] = owner->blocks[block];
    slice->final = owner->final;
    return slice;
}

int h3_dit_schedule_steps(const h3_dit_schedule *schedule) {
    return schedule ? schedule->steps : 0;
}

int h3_dit_schedule_first_step(const h3_dit_schedule *schedule) {
    return schedule ? schedule->first_step : 0;
}

uint32_t h3_dit_schedule_time_rows(const h3_dit_schedule *schedule) {
    return schedule ? schedule->time_rows : 0;
}

uint32_t h3_dit_schedule_video_row(const h3_dit_schedule *schedule, int step) {
    return schedule && step >= 0 && step < schedule->steps ?
        schedule->video_rows[step] : UINT32_MAX;
}

uint32_t h3_dit_schedule_audio_row(const h3_dit_schedule *schedule, int step) {
    return schedule && step >= 0 && step < schedule->steps ?
        schedule->audio_rows[step] : UINT32_MAX;
}

uint32_t h3_dit_schedule_visual_condition_row(
    const h3_dit_schedule *schedule, int step) {
    return schedule && schedule->visual_condition_rows && step >= 0 &&
        step < schedule->steps ? schedule->visual_condition_rows[step] :
        UINT32_MAX;
}

uint32_t h3_dit_schedule_audio_condition_row(
    const h3_dit_schedule *schedule, int step) {
    return schedule && schedule->audio_condition_rows && step >= 0 &&
        step < schedule->steps ? schedule->audio_condition_rows[step] :
        UINT32_MAX;
}

const h3_gpu_tensor *h3_dit_schedule_block(const h3_dit_schedule *schedule,
                                           unsigned block) {
    return schedule && block < H3_DIT_BLOCKS ? schedule->blocks[block] : NULL;
}

double h3_dit_schedule_gate_score(const h3_dit_schedule *schedule,
                                  unsigned block) {
    if (!schedule || block >= H3_DIT_BLOCKS || !schedule->blocks[block])
        return -1.0;
    size_t count = (size_t)schedule->time_rows * BLOCK_OUTPUT;
    uint16_t *values = malloc(count * sizeof(*values));
    if (!values || !h3_gpu_tensor_read_bf16(schedule->blocks[block], values,
                                             count)) {
        free(values);
        return -1.0;
    }
    double total = 0.0;
    size_t samples = 0;
    for (uint32_t row = 0; row < schedule->time_rows; row++)
        for (uint32_t modality = 0; modality < H3_DIT_MODALITIES; modality++)
            for (uint32_t slot = 2; slot <= 5; slot += 3) {
                size_t base = ((size_t)row * H3_DIT_MODALITIES *
                               H3_DIT_ADALN_SLOTS +
                               (size_t)modality * H3_DIT_ADALN_SLOTS + slot) *
                              H3_DIT_HIDDEN;
                for (uint32_t column = 0; column < H3_DIT_HIDDEN; column++) {
                    uint32_t bits = (uint32_t)values[base + column] << 16;
                    float value;
                    memcpy(&value, &bits, sizeof(value));
                    total += fabs((double)value);
                }
                samples += H3_DIT_HIDDEN;
            }
    free(values);
    return samples ? total / (double)samples : -1.0;
}

void h3_dit_schedule_prune(h3_dit_schedule *schedule,
                           const uint8_t *active_blocks, size_t count) {
    if (!schedule || !active_blocks || count != H3_DIT_BLOCKS) return;
    /* The tables of a slice belong to the schedule it was cut from. */
    if (schedule->owner) return;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (active_blocks[block]) continue;
        h3_gpu_tensor_free(schedule->blocks[block]);
        schedule->blocks[block] = NULL;
    }
}

const h3_gpu_tensor *h3_dit_schedule_final(const h3_dit_schedule *schedule) {
    return schedule ? schedule->final : NULL;
}

int h3_dit_schedule_row_map(const h3_dit_schedule *schedule, int step,
                            const h3_layout *layout,
                            const uint8_t *text_tags, size_t text_tag_count,
                            uint32_t *rows, size_t row_count) {
    if (!schedule || step < 0 || step >= schedule->steps || !layout || !rows ||
        row_count != layout->seq_len || !layout->segments ||
        (text_tags && text_tag_count != (size_t)layout->signature[0])) return 0;
    size_t text_index = 0;
    for (size_t seg_index = 0; seg_index < layout->segment_count; seg_index++) {
        const h3_segment *segment = &layout->segments[seg_index];
        if (segment->start > segment->stop || segment->stop > row_count)
            return 0;
        uint32_t time_row;
        uint32_t tag;
        switch (segment->kind) {
        case H3_SEG_TEXT:
            time_row = schedule->video_rows[step];
            for (size_t row = segment->start; row < segment->stop; row++) {
                uint32_t text_tag = text_tags ? text_tags[text_index] : 1u;
                if (text_tag >= H3_DIT_MODALITIES) return 0;
                rows[row] = time_row * H3_DIT_MODALITIES + text_tag;
                text_index++;
            }
            continue;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE:
            if (!schedule->visual_condition_rows) return 0;
            time_row = schedule->visual_condition_rows[step];
            tag = 0;
            break;
        case H3_SEG_REF_AUDIO:
            if (!schedule->audio_condition_rows) return 0;
            time_row = schedule->audio_condition_rows[step];
            tag = 2;
            break;
        case H3_SEG_AUDIO:
            time_row = schedule->audio_rows[step];
            tag = 2;
            break;
        case H3_SEG_VIDEO:
            time_row = schedule->video_rows[step];
            tag = 0;
            break;
        default:
            return 0;
        }
        uint32_t modulation = time_row * H3_DIT_MODALITIES + tag;
        for (size_t row = segment->start; row < segment->stop; row++)
            rows[row] = modulation;
    }
    return text_index == (size_t)layout->signature[0];
}
