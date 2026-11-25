#include "h3_video_vae.h"

#include "h3_weights.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    LATENT_CHANNELS = 24,
    CHUNK_LATENT_TIME = 7,
    FIRST_CHUNK_FRAMES = 22,
    FRAME_OFFSET = 3,
    HIDDEN = 2048,
    LAYERS = 36,
    HEADS = 32,
    HEAD_DIM = 64,
    INNER = HEADS * HEAD_DIM,
    FFN = 8192,
    REGISTERS = 4,
    SUFFIX = 5,
    ROPE_HALF = 24,
    OUTPUT_PATCH = 3 * 4 * 16 * 16,
    SPATIAL_RATIO = 16,
    TILE_PIXELS = 256,
    TILE_OVERLAP_MIN = 64
};

typedef struct {
    int count;
    int length;
    int *starts;
    int *overlaps;
} tile_axis;

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *qkv_w;
    h3_gpu_tensor *qkv_b;
    h3_gpu_tensor *out_w;
    h3_gpu_tensor *out_b;
    h3_gpu_tensor *scale1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *w1;
    h3_gpu_tensor *w1_b;
    h3_gpu_tensor *w2;
    h3_gpu_tensor *w2_b;
    h3_gpu_tensor *scale2;
} vae_block;

typedef struct {
    h3_gpu *gpu;
    h3_weight_store *weights;
    int bf16;
    vae_block blocks[LAYERS];
    h3_gpu_tensor *post_w;
    h3_gpu_tensor *post_b;
    h3_gpu_tensor *embed_w;
    h3_gpu_tensor *embed_b;
    h3_gpu_tensor *registers;
    h3_gpu_tensor *norm_out_w;
    h3_gpu_tensor *norm_out_b;
    h3_gpu_tensor *proj_w;
    h3_gpu_tensor *proj_b;
    h3_gpu_tensor *latent;
    h3_gpu_tensor *post;
    h3_gpu_tensor *patch_hidden;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *norm;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *heads;
    h3_gpu_tensor *branch;
    h3_gpu_tensor *ff1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *projected;
    h3_gpu_tensor *projected_bf;
    h3_gpu_tensor *suffix_zero;
    uint32_t patches;
    uint32_t sequence;
    int latent_h;
    int latent_w;
    int latent_t;
    int output_frames;
} vae_context;

struct h3_video_vae_decoder {
    vae_context vae;
    tile_axis y_axis;
    tile_axis x_axis;
    int latent_h;
    int latent_w;
    float latent_mean[LATENT_CHANNELS];
    float latent_std[LATENT_CHANNELS];
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(vae_context *vae, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(vae->gpu));
    return 0;
}

#define VAE_OP_PROFILE_SLOTS 32
static const char *vae_op_profile_labels[VAE_OP_PROFILE_SLOTS];
static double vae_op_profile_seconds[VAE_OP_PROFILE_SLOTS];
static double vae_op_profile_wait_seconds[VAE_OP_PROFILE_SLOTS];
static unsigned long vae_op_profile_calls[VAE_OP_PROFILE_SLOTS];

static int vae_op_profile_enabled(void) {
    return getenv("H3_VAE_OP_PROFILE") != NULL;
}

static int vae_op_gpu_profile_enabled(void) {
    return getenv("H3_VAE_OP_GPU_PROFILE") != NULL;
}

static double vae_op_profile_now(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

static void vae_op_profile_record(const char *label, double started) {
    if (started == 0.0 || !label) return;
    int slot = -1;
    for (int i = 0; i < VAE_OP_PROFILE_SLOTS; i++) {
        if (vae_op_profile_labels[i] &&
            !strcmp(vae_op_profile_labels[i], label)) {
            slot = i;
            break;
        }
    }
    if (slot < 0)
        for (int i = 0; i < VAE_OP_PROFILE_SLOTS; i++)
            if (!vae_op_profile_labels[i]) {
                vae_op_profile_labels[i] = label;
                slot = i;
                break;
            }
    if (slot >= 0) {
        vae_op_profile_seconds[slot] += vae_op_profile_now() - started;
        vae_op_profile_calls[slot]++;
    }
}

static void vae_op_profile_record_wait(const char *label, double seconds) {
    if (seconds <= 0.0 || !label) return;
    for (int i = 0; i < VAE_OP_PROFILE_SLOTS; i++) {
        if (vae_op_profile_labels[i] &&
            !strcmp(vae_op_profile_labels[i], label)) {
            vae_op_profile_wait_seconds[i] += seconds;
            return;
        }
    }
}

static void vae_op_profile_report(void) {
    if (!vae_op_profile_enabled() && !vae_op_gpu_profile_enabled()) return;
    for (int i = 0; i < VAE_OP_PROFILE_SLOTS; i++) {
        if (!vae_op_profile_labels[i]) continue;
        fprintf(stderr,
                "h3: VAE op %-32s %8.3fs host %8.3fs wait %8lu calls\n",
                vae_op_profile_labels[i], vae_op_profile_seconds[i],
                vae_op_profile_wait_seconds[i], vae_op_profile_calls[i]);
    }
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static h3_gpu_tensor *load_f32(vae_context *vae, const char *name, int ndim,
                               const uint64_t *shape,
                               char *error, size_t error_size) {
    /* BF16 compute reads the F32 payload and converts on the host, so the
     * weight never has to exist in F32 on the GPU first. */
    if (vae->bf16)
        return h3_weight_load_f32_as_bf16(vae->weights, vae->gpu, name, ndim,
                                          shape, error, error_size);
    return h3_weight_load_f32(vae->weights, vae->gpu, name, ndim, shape,
                              error, error_size);
}

static h3_gpu_tensor *f1(vae_context *vae, const char *name, uint64_t width,
                         char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return load_f32(vae, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *f2(vae_context *vae, const char *name, uint64_t rows,
                         uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return load_f32(vae, name, 2, shape, error, error_size);
}

/* Weight-precision screening (H3_VAE_WEIGHT_MODE=f32|bf16|int8, default f32).
 *
 * The resident VAE only has F32 kernels, so this simulation rounds the loaded
 * weights onto the target representation's grid and keeps F32 compute. That
 * isolates storage error (what real quantized weights would introduce) from
 * compute error (bf16/int8 GEMM kernels), which cannot be introduced without
 * new kernels. BF16 rounds every tensor; int8 applies per-row (per output
 * channel) symmetric quantization to the 2-D linear weights only — the same
 * semantics as the DiT's int8-row path — and leaves 1-D norm weights, biases,
 * scales, conv weights and register tokens at F32. */
typedef enum {
    WEIGHT_MODE_F32 = 0,
    WEIGHT_MODE_BF16,
    WEIGHT_MODE_INT8
} weight_mode;

/* BF16 storage and compute for the resident VAE decoder, the default.
 * H3_VAE_COMPUTE_MODE=f32 restores the F32 reference path, which is
 * bit-identical to earlier releases. */
static int configured_compute_bf16(void) {
    static int cached = 1;
    static int initialized = 0;
    if (!initialized) {
        initialized = 1;
        const char *text = getenv("H3_VAE_COMPUTE_MODE");
        if (text && strcmp(text, "f32") == 0) cached = 0;
        else if (text && *text && strcmp(text, "bf16") != 0)
            fprintf(stderr, "h3_video_vae: ignoring unknown "
                         "H3_VAE_COMPUTE_MODE '%s'\n", text);
    }
    return cached;
}

static weight_mode configured_weight_mode(void) {
    static weight_mode cached = WEIGHT_MODE_F32;
    static int initialized = 0;
    if (!initialized) {
        initialized = 1;
        if (configured_compute_bf16()) return cached;
        const char *text = getenv("H3_VAE_WEIGHT_MODE");
        if (text && *text && strcmp(text, "f32") != 0) {
            if (strcmp(text, "bf16") == 0) cached = WEIGHT_MODE_BF16;
            else if (strcmp(text, "int8") == 0) cached = WEIGHT_MODE_INT8;
            else fprintf(stderr, "h3_video_vae: ignoring unknown "
                         "H3_VAE_WEIGHT_MODE '%s'\n", text);
        }
    }
    return cached;
}

static float round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t upper = bits & 0xFFFF0000u;
    uint32_t lower = bits & 0x0000FFFFu;
    if (lower > 0x8000u || (lower == 0x8000u && (upper & 0x00010000u)))
        upper += 0x00010000u;
    float result;
    memcpy(&result, &upper, sizeof(result));
    return result;
}

static uint16_t bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t upper = bits & 0xFFFF0000u;
    uint32_t lower = bits & 0x0000FFFFu;
    if (lower > 0x8000u || (lower == 0x8000u && (upper & 0x00010000u)))
        upper += 0x00010000u;
    return (uint16_t)(upper >> 16);
}

/* Uploads host F32 values in the decoder's compute dtype. */
static h3_gpu_tensor *upload_f32(vae_context *vae, const float *values,
                                 size_t count) {
    if (!vae->bf16) return h3_gpu_tensor_from_f32(vae->gpu, values, count);
    uint16_t *packed = malloc(count * sizeof(*packed));
    if (!packed) return NULL;
    for (size_t index = 0; index < count; index++)
        packed[index] = bf16_bits(values[index]);
    h3_gpu_tensor *tensor = h3_gpu_tensor_from_bf16(vae->gpu, packed, count);
    free(packed);
    return tensor;
}

/* Rounds tensor (rows x columns, row-major) in place. Pass columns == 1 for
 * flat tensors: BF16 still rounds them, int8 leaves them at F32. */
static int quantize_weight(h3_gpu_tensor *tensor, uint64_t rows,
                           uint64_t columns, char *error,
                           size_t error_size) {
    weight_mode mode = configured_weight_mode();
    if (!tensor || mode == WEIGHT_MODE_F32) return 1;
    size_t count = (size_t)rows * (size_t)columns;
    float *values = malloc(count * sizeof(*values));
    if (!values) {
        fail(error, error_size, "out of memory quantizing VAE weights");
        return 0;
    }
    if (!h3_gpu_tensor_read_f32(tensor, values, count)) {
        free(values);
        fail(error, error_size, "cannot read VAE weights for quantization");
        return 0;
    }
    if (mode == WEIGHT_MODE_BF16) {
        for (size_t index = 0; index < count; index++)
            values[index] = round_bf16(values[index]);
    } else if (columns > 1) {
        for (uint64_t row = 0; row < rows; row++) {
            float *line = values + (size_t)row * (size_t)columns;
            float amax = 0.0f;
            for (uint64_t column = 0; column < columns; column++) {
                float magnitude = fabsf(line[column]);
                if (magnitude > amax) amax = magnitude;
            }
            float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
            float inverse = 1.0f / scale;
            for (uint64_t column = 0; column < columns; column++) {
                float rounded = roundf(line[column] * inverse);
                if (rounded > 127.0f) rounded = 127.0f;
                if (rounded < -127.0f) rounded = -127.0f;
                line[column] = rounded * scale;
            }
        }
    }
    int ok = h3_gpu_tensor_write_f32(tensor, values, count);
    free(values);
    if (!ok) {
        fail(error, error_size, "cannot write quantized VAE weights");
        return 0;
    }
    return 1;
}

static void free_block(vae_block *block) {
    free_tensor(&block->norm1); free_tensor(&block->qkv_w);
    free_tensor(&block->qkv_b); free_tensor(&block->out_w);
    free_tensor(&block->out_b); free_tensor(&block->scale1);
    free_tensor(&block->norm2); free_tensor(&block->w1);
    free_tensor(&block->w1_b); free_tensor(&block->w2);
    free_tensor(&block->w2_b); free_tensor(&block->scale2);
}

static void cleanup(vae_context *vae) {
    if (!vae) return;
    for (int index = 0; index < LAYERS; index++) free_block(&vae->blocks[index]);
    free_tensor(&vae->post_w); free_tensor(&vae->post_b);
    free_tensor(&vae->embed_w); free_tensor(&vae->embed_b);
    free_tensor(&vae->registers); free_tensor(&vae->norm_out_w);
    free_tensor(&vae->norm_out_b); free_tensor(&vae->proj_w);
    free_tensor(&vae->proj_b); free_tensor(&vae->latent); free_tensor(&vae->post);
    free_tensor(&vae->patch_hidden); free_tensor(&vae->hidden);
    free_tensor(&vae->norm); free_tensor(&vae->qkv); free_tensor(&vae->query);
    free_tensor(&vae->key); free_tensor(&vae->value); free_tensor(&vae->heads);
    free_tensor(&vae->branch); free_tensor(&vae->ff1);
    free_tensor(&vae->activated); free_tensor(&vae->rope_cos);
    free_tensor(&vae->rope_sin); free_tensor(&vae->projected);
    free_tensor(&vae->projected_bf);
    free_tensor(&vae->suffix_zero);
    h3_gpu_free(vae->gpu);
    h3_weight_store_free(vae->weights);
    memset(vae, 0, sizeof(*vae));
}

static int load_block(vae_context *vae, int index, char *error,
                      size_t error_size) {
    vae_block *block = &vae->blocks[index];
    char prefix[96], name[160];
    snprintf(prefix, sizeof(prefix), "decoder.transformer_blocks.%d.", index);
#define F1(field, suffix, width) do {                                           \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = f1(vae, name, width, error, error_size);                     \
    if (!block->field) return 0;                                                \
    if (!quantize_weight(block->field, width, 1, error, error_size))            \
        return 0;                                                               \
} while (0)
#define F2(field, suffix, rows, columns) do {                                   \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = f2(vae, name, rows, columns, error, error_size);             \
    if (!block->field) return 0;                                                \
    if (!quantize_weight(block->field, rows, columns, error, error_size))       \
        return 0;                                                               \
} while (0)
    F1(norm1, "norm1.weight", HIDDEN);
    F2(qkv_w, "attn.to_qkv.weight", INNER * 3, HIDDEN);
    F1(qkv_b, "attn.to_qkv.bias", INNER * 3);
    F2(out_w, "attn.to_out.weight", HIDDEN, INNER);
    F1(out_b, "attn.to_out.bias", HIDDEN);
    F1(scale1, "scale1", HIDDEN);
    F1(norm2, "norm2.weight", HIDDEN);
    F2(w1, "ff.w1.weight", FFN * 2, HIDDEN);
    F1(w1_b, "ff.w1.bias", FFN * 2);
    F2(w2, "ff.w2.weight", HIDDEN, FFN);
    F1(w2_b, "ff.w2.bias", HIDDEN);
    F1(scale2, "scale2", HIDDEN);
#undef F1
#undef F2
    return 1;
}

static int load_input_weights(vae_context *vae, char *error,
                              size_t error_size) {
    uint64_t post_shape[] = {LATENT_CHANNELS, LATENT_CHANNELS, 1, 1, 1};
    h3_gpu_tensor *post_w_tensor = load_f32(
        vae, "post_quant_conv.weight", 5, post_shape, error, error_size);
    vae->post_w = post_w_tensor;
    vae->post_b = f1(vae, "post_quant_conv.bias", LATENT_CHANNELS,
                     error, error_size);
    vae->embed_w = f2(vae, "decoder.x_embedder.weight", HIDDEN,
                      LATENT_CHANNELS, error, error_size);
    vae->embed_b = f1(vae, "decoder.x_embedder.bias", HIDDEN,
                      error, error_size);
    uint64_t register_shape[] = {1, REGISTERS, HIDDEN};
    vae->registers = load_f32(vae, "decoder.register_tokens", 3,
                              register_shape, error, error_size);
    return vae->post_w && vae->post_b && vae->embed_w && vae->embed_b &&
           vae->registers &&
           quantize_weight(vae->post_w, LATENT_CHANNELS * LATENT_CHANNELS, 1,
                          error, error_size) &&
           quantize_weight(vae->post_b, LATENT_CHANNELS, 1, error, error_size) &&
           quantize_weight(vae->embed_w, HIDDEN, LATENT_CHANNELS, error,
                          error_size) &&
           quantize_weight(vae->embed_b, HIDDEN, 1, error, error_size) &&
           quantize_weight(vae->registers, REGISTERS * HIDDEN, 1, error,
                          error_size);
}

static int load_output_weights(vae_context *vae, char *error,
                               size_t error_size) {
    vae->norm_out_w = f1(vae, "decoder.norm_out.weight", HIDDEN,
                          error, error_size);
    vae->norm_out_b = f1(vae, "decoder.norm_out.bias", HIDDEN,
                          error, error_size);
    vae->proj_w = f2(vae, "decoder.proj_out.weight", OUTPUT_PATCH, HIDDEN,
                      error, error_size);
    vae->proj_b = f1(vae, "decoder.proj_out.bias", OUTPUT_PATCH,
                     error, error_size);
    return vae->norm_out_w && vae->norm_out_b && vae->proj_w && vae->proj_b &&
           quantize_weight(vae->norm_out_w, HIDDEN, 1, error, error_size) &&
           quantize_weight(vae->norm_out_b, HIDDEN, 1, error, error_size) &&
           quantize_weight(vae->proj_w, OUTPUT_PATCH, HIDDEN, error,
                          error_size) &&
           quantize_weight(vae->proj_b, OUTPUT_PATCH, 1, error, error_size);
}

static int parse_float_array(const char *json, const char *key, float *values,
                             size_t count, char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':')) ||
        !(cursor = strchr(cursor, '['))) {
        fail(error, error_size, "video VAE config is missing %s", key);
        return 0;
    }
    cursor++;
    for (size_t index = 0; index < count; index++) {
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        errno = 0;
        char *end = NULL;
        float value = strtof(cursor, &end);
        if (errno || end == cursor || !isfinite(value)) {
            fail(error, error_size, "video VAE config has malformed %s", key);
            return 0;
        }
        values[index] = value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (index + 1 < count) {
            if (*cursor++ != ',') {
                fail(error, error_size, "video VAE config has short %s", key);
                return 0;
            }
        } else if (*cursor != ']') {
            fail(error, error_size, "video VAE config has long %s", key);
            return 0;
        }
    }
    return 1;
}

static int load_latent_normalization(const char *weight_directory,
                                     float *mean, float *deviation,
                                     char *error, size_t error_size) {
    size_t path_size = strlen(weight_directory) + strlen("/../config.json") + 1;
    char *path = malloc(path_size);
    if (!path) {
        fail(error, error_size, "out of memory resolving video VAE config");
        return 0;
    }
    snprintf(path, path_size, "%s/../config.json", weight_directory);
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) {
        fail(error, error_size, "cannot open video VAE config %s: %s", path,
             strerror(errno));
        if (file) fclose(file);
        free(path);
        return 0;
    }
    long end = ftell(file);
    if (end < 1 || end > 1024 * 1024 || fseek(file, 0, SEEK_SET)) {
        fail(error, error_size, "invalid video VAE config %s", path);
        fclose(file);
        free(path);
        return 0;
    }
    char *json = malloc((size_t)end + 1);
    if (!json || fread(json, 1, (size_t)end, file) != (size_t)end) {
        fail(error, error_size, "cannot read video VAE config %s", path);
        free(json);
        fclose(file);
        free(path);
        return 0;
    }
    json[end] = '\0';
    fclose(file);
    free(path);
    int ok = parse_float_array(json, "latents_mean", mean, LATENT_CHANNELS,
                               error, error_size) &&
             parse_float_array(json, "latents_std", deviation,
                               LATENT_CHANNELS, error, error_size);
    free(json);
    if (ok) for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
        if (deviation[channel] <= 0.0f) {
            fail(error, error_size, "video VAE latent standard deviation is invalid");
            return 0;
        }
    }
    return ok;
}

static int prepare_input(vae_context *vae, const float *input,
                         const float *mean, const float *deviation,
                         char *error, size_t error_size) {
    size_t patch_elements = (size_t)vae->patches * LATENT_CHANNELS;
    float *rows = malloc(patch_elements * sizeof(*rows));
    if (!rows) {
        fail(error, error_size, "out of memory padding video latent");
        return 0;
    }
    size_t row = 0;
    for (int time = 0; time < CHUNK_LATENT_TIME; time++) {
        int source_t = time < vae->latent_t ? time : vae->latent_t - 1;
        for (int height = 0; height < vae->latent_h; height++)
            for (int width = 0; width < vae->latent_w; width++)
                for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
                    size_t source = (((size_t)channel * (size_t)vae->latent_t +
                        (size_t)source_t) *
                        (size_t)vae->latent_h + (size_t)height) *
                        (size_t)vae->latent_w + (size_t)width;
                    rows[row++] = input[source] * deviation[channel] +
                                  mean[channel];
                }
    }
    vae->latent = upload_f32(vae, rows, patch_elements);
    free(rows);
    return vae->latent != NULL;
}

/* Same as prepare_input(), but hands the fresh input tensor to the caller
 * instead of parking it in vae->latent. The pipelined tile path owns the
 * tensor until the tile's GPU work completes, because releasing it earlier
 * could recycle memory the queued commands still read. */
static h3_gpu_tensor *prepare_input_alloc(vae_context *vae, const float *input,
                                          const float *mean,
                                          const float *deviation,
                                          char *error, size_t error_size) {
    size_t patch_elements = (size_t)vae->patches * LATENT_CHANNELS;
    float *rows = malloc(patch_elements * sizeof(*rows));
    if (!rows) {
        fail(error, error_size, "out of memory padding video latent");
        return NULL;
    }
    size_t row = 0;
    for (int time = 0; time < CHUNK_LATENT_TIME; time++) {
        int source_t = time < vae->latent_t ? time : vae->latent_t - 1;
        for (int height = 0; height < vae->latent_h; height++)
            for (int width = 0; width < vae->latent_w; width++)
                for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
                    size_t source = (((size_t)channel * (size_t)vae->latent_t +
                        (size_t)source_t) *
                        (size_t)vae->latent_h + (size_t)height) *
                        (size_t)vae->latent_w + (size_t)width;
                    rows[row++] = input[source] * deviation[channel] +
                                  mean[channel];
                }
    }
    h3_gpu_tensor *latent = upload_f32(vae, rows, patch_elements);
    free(rows);
    if (!latent)
        fail(error, error_size, "cannot allocate video VAE tile input: %s",
             h3_gpu_error(vae->gpu));
    return latent;
}

static int prepare_rope(vae_context *vae, char *error, size_t error_size) {
    size_t count = (size_t)vae->sequence * ROPE_HALF;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    if (!cosines || !sines) {
        free(cosines); free(sines);
        fail(error, error_size, "out of memory allocating video VAE RoPE");
        return 0;
    }
    uint32_t row = 0;
    for (int t = 0; t < CHUNK_LATENT_TIME; t++)
        for (int h = 0; h < vae->latent_h; h++)
            for (int w = 0; w < vae->latent_w; w++, row++) {
                float axes[] = {
                    2.0f * (((float)t + 0.5f) /
                            (float)CHUNK_LATENT_TIME) - 1.0f,
                    2.0f * (((float)h + 0.5f) / (float)vae->latent_h) - 1.0f,
                    2.0f * (((float)w + 0.5f) / (float)vae->latent_w) - 1.0f
                };
                for (uint32_t axis = 0; axis < 3; axis++)
                    for (uint32_t frequency = 0; frequency < 8; frequency++) {
                        float inverse = 1.0f /
                            powf(100.0f, (float)frequency * 0.125f);
                        float angle = 2.0f * 3.14159265358979323846f *
                                      axes[axis] * inverse;
                        size_t offset = (size_t)row * ROPE_HALF +
                                        axis * 8 + frequency;
                        cosines[offset] = cosf(angle);
                        sines[offset] = sinf(angle);
                    }
            }
    while (row < vae->sequence) {
        for (uint32_t index = 0; index < ROPE_HALF; index++) {
            cosines[(size_t)row * ROPE_HALF + index] = 1.0f;
            sines[(size_t)row * ROPE_HALF + index] = 0.0f;
        }
        row++;
    }
    vae->rope_cos = upload_f32(vae, cosines, count);
    vae->rope_sin = upload_f32(vae, sines, count);
    free(cosines); free(sines);
    if (!vae->rope_cos || !vae->rope_sin) {
        fail(error, error_size, "cannot allocate video VAE RoPE: %s",
             h3_gpu_error(vae->gpu));
        return 0;
    }
    return 1;
}

static int allocate_activations(vae_context *vae, char *error,
                                size_t error_size) {
    size_t patches = vae->patches, sequence = vae->sequence;
#define ACT(elements) (vae->bf16 ? h3_gpu_tensor_new_bf16(vae->gpu, (elements)) \
                                 : h3_gpu_tensor_new_f32(vae->gpu, (elements)))
    h3_gpu_tensor *all[] = {
        (vae->post = ACT(patches * LATENT_CHANNELS)),
        (vae->patch_hidden = ACT(patches * HIDDEN)),
        (vae->hidden = ACT(sequence * HIDDEN)),
        (vae->norm = ACT(sequence * HIDDEN)),
        (vae->qkv = ACT(sequence * INNER * 3)),
        (vae->query = ACT(sequence * INNER)),
        (vae->key = ACT(sequence * INNER)),
        (vae->value = ACT(sequence * INNER)),
        (vae->heads = ACT(sequence * INNER)),
        (vae->branch = ACT(sequence * HIDDEN)),
        (vae->ff1 = ACT(sequence * FFN * 2)),
        (vae->activated = ACT(sequence * FFN)),
        (vae->projected = h3_gpu_tensor_new_f32(
            vae->gpu, sequence * OUTPUT_PATCH)),
        (vae->suffix_zero = ACT(HIDDEN))
    };
#undef ACT
    if (vae->bf16)
        vae->projected_bf = h3_gpu_tensor_new_bf16(
            vae->gpu, sequence * OUTPUT_PATCH);
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++)
        if (!all[index]) {
            fail(error, error_size, "cannot allocate video VAE activations: %s",
                 h3_gpu_error(vae->gpu));
            return 0;
        }
    if (vae->bf16 && !vae->projected_bf) {
        fail(error, error_size, "cannot allocate video VAE activations: %s",
             h3_gpu_error(vae->gpu));
        return 0;
    }
    /* The suffix token is a constant zero row; newBuffer contents are
     * undefined until explicitly written. */
    float zeros[HIDDEN];
    memset(zeros, 0, sizeof(zeros));
    if (vae->bf16) {
        uint16_t packed[HIDDEN];
        memset(packed, 0, sizeof(packed));
        return h3_gpu_tensor_write_bf16(vae->suffix_zero, packed, HIDDEN);
    }
    return h3_gpu_tensor_write_f32(vae->suffix_zero, zeros, HIDDEN);
}

static int run_block(vae_context *vae, int index, char *error,
                     size_t error_size) {
    vae_block *weight = &vae->blocks[index];
    uint32_t rows = vae->sequence;
#define OP(call, label) do {                                                    \
    double op_profile_start = (vae_op_profile_enabled() ||                      \
        vae_op_gpu_profile_enabled()) ? vae_op_profile_now() : 0.0;             \
    int op_profile_ok = (call);                                                \
    vae_op_profile_record(label, op_profile_start);                            \
    if (!gpu_op(vae, op_profile_ok, error, error_size, label)) return 0;       \
    if (vae_op_gpu_profile_enabled()) {                                        \
        double op_wait_started = vae_op_profile_now();                        \
        if (!h3_gpu_submit(vae->gpu) || !h3_gpu_begin(vae->gpu)) return 0;     \
        vae_op_profile_record_wait(                                           \
            label, vae_op_profile_now() - op_wait_started);                   \
    }                                                                         \
} while (0)
    if (vae->bf16) {
        OP(h3_gpu_rms_norm_bf16(vae->gpu, vae->norm, vae->hidden,
            weight->norm1, rows, HIDDEN, 1e-5f), "video VAE attention norm");
        OP(h3_gpu_linear_bf16(vae->gpu, vae->qkv, vae->norm, weight->qkv_w,
            weight->qkv_b, rows, HIDDEN, INNER * 3), "video VAE QKV");
        OP(h3_gpu_video_qkv_rope_bf16(vae->gpu, vae->query, vae->key,
            vae->value, vae->qkv, vae->rope_cos, vae->rope_sin, rows, HEADS,
            HEAD_DIM, ROPE_HALF, 1e-5f), "video VAE QK norm/RoPE");
        OP(h3_gpu_sdpa_bf16(vae->gpu, vae->heads, vae->query, vae->key,
            vae->value, rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "video VAE attention");
        if (getenv("H3_VAE_TENSOR_MLP"))
            OP(h3_gpu_video_vae_linear_residual_bf16(vae->gpu, vae->heads,
                weight->out_w, weight->out_b, vae->hidden, weight->scale1,
                vae->hidden, rows, INNER, HIDDEN),
               "video VAE TensorOps attention residual");
        else {
            OP(h3_gpu_linear_bf16(vae->gpu, vae->branch, vae->heads,
                weight->out_w, weight->out_b, rows, INNER, HIDDEN),
               "video VAE attention output");
            OP(h3_gpu_scale_add_bf16(vae->gpu, vae->hidden, vae->hidden,
                vae->branch, weight->scale1, rows, HIDDEN),
               "video VAE attention residual");
        }
        OP(h3_gpu_rms_norm_bf16(vae->gpu, vae->norm, vae->hidden,
            weight->norm2, rows, HIDDEN, 1e-5f), "video VAE MLP norm");
        if (getenv("H3_VAE_TENSOR_MLP"))
            OP(h3_gpu_video_vae_fc1_swiglu_bf16(vae->gpu, vae->activated,
                vae->norm, weight->w1, weight->w1_b, rows, HIDDEN, FFN),
               "video VAE TensorOps FC1/SwiGLU");
        else {
            OP(h3_gpu_linear_bf16(vae->gpu, vae->ff1, vae->norm, weight->w1,
                weight->w1_b, rows, HIDDEN, FFN * 2), "video VAE MLP input");
            OP(h3_gpu_swiglu_bf16(vae->gpu, vae->activated, vae->ff1, rows, FFN),
               "video VAE SwiGLU");
        }
        if (getenv("H3_VAE_TENSOR_MLP"))
            OP(h3_gpu_video_vae_linear_residual_bf16(vae->gpu, vae->activated,
                weight->w2, weight->w2_b, vae->hidden, weight->scale2,
                vae->hidden, rows, FFN, HIDDEN),
               "video VAE TensorOps MLP residual");
        else {
            OP(h3_gpu_linear_bf16(vae->gpu, vae->branch, vae->activated,
                weight->w2, weight->w2_b, rows, FFN, HIDDEN),
               "video VAE MLP output");
            OP(h3_gpu_scale_add_bf16(vae->gpu, vae->hidden, vae->hidden,
                vae->branch, weight->scale2, rows, HIDDEN),
               "video VAE MLP residual");
        }
        return 1;
    }
    OP(h3_gpu_rms_norm_f32(vae->gpu, vae->norm, vae->hidden, weight->norm1,
        rows, HIDDEN, 1e-5f), "video VAE attention norm");
    OP(h3_gpu_linear_f32(vae->gpu, vae->qkv, vae->norm, weight->qkv_w,
        weight->qkv_b, rows, HIDDEN, INNER * 3), "video VAE QKV");
    OP(h3_gpu_video_qkv_rope_f32(vae->gpu, vae->query, vae->key, vae->value,
        vae->qkv, vae->rope_cos, vae->rope_sin, rows, HEADS, HEAD_DIM,
        ROPE_HALF, 1e-5f), "video VAE QK norm/RoPE");
    OP(h3_gpu_sdpa_f32(vae->gpu, vae->heads, vae->query, vae->key, vae->value,
        rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
       "video VAE attention");
    OP(h3_gpu_linear_f32(vae->gpu, vae->branch, vae->heads, weight->out_w,
        weight->out_b, rows, INNER, HIDDEN), "video VAE attention output");
    OP(h3_gpu_scale_add_f32(vae->gpu, vae->hidden, vae->hidden, vae->branch,
        weight->scale1, rows, HIDDEN), "video VAE attention residual");
    OP(h3_gpu_rms_norm_f32(vae->gpu, vae->norm, vae->hidden, weight->norm2,
        rows, HIDDEN, 1e-5f), "video VAE MLP norm");
    OP(h3_gpu_linear_f32(vae->gpu, vae->ff1, vae->norm, weight->w1,
        weight->w1_b, rows, HIDDEN, FFN * 2), "video VAE MLP input");
    OP(h3_gpu_swiglu_f32(vae->gpu, vae->activated, vae->ff1, rows, FFN),
       "video VAE SwiGLU");
    OP(h3_gpu_linear_f32(vae->gpu, vae->branch, vae->activated, weight->w2,
        weight->w2_b, rows, FFN, HIDDEN), "video VAE MLP output");
    OP(h3_gpu_scale_add_f32(vae->gpu, vae->hidden, vae->hidden, vae->branch,
        weight->scale2, rows, HIDDEN), "video VAE MLP residual");
#undef OP
    return 1;
}

static int run_decoder(vae_context *vae, h3_video_vae_progress progress,
                       void *progress_opaque, char *error,
                       size_t error_size) {
    h3_gpu_tensor *zero = vae->bf16 ? vae->suffix_zero : NULL;
    float zeros[HIDDEN];
    if (!zero) {
        memset(zeros, 0, sizeof(zeros));
        zero = h3_gpu_tensor_from_f32(vae->gpu, zeros, HIDDEN);
        if (!zero) {
            fail(error, error_size, "cannot allocate video VAE suffix token");
            return 0;
        }
    }
    int owns_zero = !vae->bf16;
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) {                       \
        if (owns_zero) h3_gpu_tensor_free(zero);                               \
        return 0;                                                              \
    }                                                                           \
} while (0)
#define COPY(destination, destination_offset, source, source_offset, count) \
    (vae->bf16 ? h3_gpu_copy_bf16(vae->gpu, destination, destination_offset,  \
                                  source, source_offset, count)               \
               : h3_gpu_copy_f32(vae->gpu, destination, destination_offset,   \
                                  source, source_offset, count))
#define LINEAR(destination, input, weight, bias, rows, input_dim, output_dim) \
    (vae->bf16 ? h3_gpu_linear_bf16(vae->gpu, destination, input, weight, bias, \
                                    rows, input_dim, output_dim)              \
               : h3_gpu_linear_f32(vae->gpu, destination, input, weight, bias, \
                                   rows, input_dim, output_dim))
#define NORM(destination, input, weight, bias, rows, width) \
    (vae->bf16 ? h3_gpu_layer_norm_bf16(vae->gpu, destination, input, weight,  \
                                        bias, rows, width, 1e-5f)             \
               : h3_gpu_layer_norm_f32(vae->gpu, destination, input, weight,  \
                                       bias, rows, width, 1e-5f))
    OP(h3_gpu_begin(vae->gpu), "begin video VAE decoder");
    OP(LINEAR(vae->post, vae->latent, vae->post_w, vae->post_b, vae->patches,
              LATENT_CHANNELS, LATENT_CHANNELS),
       "video VAE post-quant projection");
    OP(LINEAR(vae->patch_hidden, vae->post, vae->embed_w, vae->embed_b,
              vae->patches, LATENT_CHANNELS, HIDDEN),
       "video VAE latent embedding");
    OP(COPY(vae->hidden, 0, vae->patch_hidden, 0,
            (size_t)vae->patches * HIDDEN), "pack video VAE patches");
    OP(COPY(vae->hidden, (size_t)vae->patches * HIDDEN, vae->registers, 0,
            REGISTERS * HIDDEN), "pack video VAE registers");
    OP(COPY(vae->hidden, (size_t)(vae->patches + REGISTERS) * HIDDEN, zero, 0,
            HIDDEN), "pack video VAE suffix");
    OP(h3_gpu_submit(vae->gpu), "submit video VAE input projection");
    if (owns_zero) h3_gpu_tensor_free(zero);
    zero = NULL;
    free_tensor(&vae->post_w); free_tensor(&vae->post_b);
    free_tensor(&vae->embed_w); free_tensor(&vae->embed_b);
    free_tensor(&vae->registers);

    for (int index = 0; index < LAYERS; index++) {
        if (!load_block(vae, index, error, error_size)) return 0;
        OP(h3_gpu_begin(vae->gpu), "begin video VAE transformer block");
        if (!run_block(vae, index, error, error_size)) return 0;
        OP(h3_gpu_submit(vae->gpu), "submit video VAE transformer block");
        free_block(&vae->blocks[index]);
        if (progress) progress(index + 1, LAYERS, progress_opaque);
    }
    if (!load_output_weights(vae, error, error_size)) return 0;
    OP(h3_gpu_begin(vae->gpu), "begin video VAE output projection");
    OP(NORM(vae->norm, vae->hidden, vae->norm_out_w, vae->norm_out_b,
            vae->sequence, HIDDEN), "video VAE output LayerNorm");
    OP(LINEAR(vae->bf16 ? vae->projected_bf : vae->projected, vae->norm,
              vae->proj_w, vae->proj_b, vae->sequence, HIDDEN, OUTPUT_PATCH),
       "video VAE output projection");
    if (vae->bf16)
        OP(h3_gpu_cast_bf16_to_f32(vae->gpu, vae->projected, vae->projected_bf,
            (uint32_t)((size_t)vae->sequence * OUTPUT_PATCH)),
           "video VAE output cast");
    OP(h3_gpu_submit(vae->gpu), "submit video VAE decoder");
    free_tensor(&vae->norm_out_w); free_tensor(&vae->norm_out_b);
    free_tensor(&vae->proj_w); free_tensor(&vae->proj_b);
#undef OP
#undef COPY
#undef LINEAR
#undef NORM
    return 1;
}

static int load_resident_weights(vae_context *vae,
                                 h3_video_vae_progress progress,
                                 void *progress_opaque, char *error,
                                 size_t error_size) {
    if (!load_input_weights(vae, error, error_size)) return 0;
    for (int index = 0; index < LAYERS; index++) {
        if (!load_block(vae, index, error, error_size)) return 0;
        if (progress) progress(index + 1, LAYERS, progress_opaque);
    }
    return load_output_weights(vae, error, error_size);
}

/* Tiled decoding keeps every VAE weight resident for the duration of the phase.
 * This uses about 9 GiB after the DiT has been retired, avoids rereading 9 GiB
 * per spatial tile, and permits one command-buffer chain per tile.
 *
 * encode_resident_tile() only encodes commands into the already-open chain;
 * the caller decides when to commit (h3_gpu_continue_signal for the pipelined
 * path, h3_gpu_submit for the serial fallback). All persistent activations are
 * reused across tiles, which the single ordered Metal queue makes safe: tile
 * N+1's kernels never run before tile N's have finished. */
static int encode_resident_tile(vae_context *vae,
                                const h3_gpu_tensor *latent,
                                h3_gpu_tensor *projected,
                                char *error, size_t error_size) {
#define OP(call, label) do {                                                    \
    double op_profile_start = (vae_op_profile_enabled() ||                      \
        vae_op_gpu_profile_enabled()) ? vae_op_profile_now() : 0.0;             \
    int op_profile_ok = (call);                                                \
    vae_op_profile_record(label, op_profile_start);                            \
    if (!gpu_op(vae, op_profile_ok, error, error_size, label)) return 0;       \
    if (vae_op_gpu_profile_enabled()) {                                        \
        double op_wait_started = vae_op_profile_now();                        \
        if (!h3_gpu_submit(vae->gpu) || !h3_gpu_begin(vae->gpu)) return 0;     \
        vae_op_profile_record_wait(                                           \
            label, vae_op_profile_now() - op_wait_started);                   \
    }                                                                         \
} while (0)
#define COPY(destination, destination_offset, source, source_offset, count) \
    (vae->bf16 ? h3_gpu_copy_bf16(vae->gpu, destination, destination_offset,  \
                                  source, source_offset, count)               \
               : h3_gpu_copy_f32(vae->gpu, destination, destination_offset,   \
                                  source, source_offset, count))
#define LINEAR(destination, input, weight, bias, rows, input_dim, output_dim) \
    (vae->bf16 ? h3_gpu_linear_bf16(vae->gpu, destination, input, weight, bias, \
                                    rows, input_dim, output_dim)              \
               : h3_gpu_linear_f32(vae->gpu, destination, input, weight, bias, \
                                   rows, input_dim, output_dim))
#define NORM(destination, input, weight, bias, rows, width) \
    (vae->bf16 ? h3_gpu_layer_norm_bf16(vae->gpu, destination, input, weight,  \
                                        bias, rows, width, 1e-5f)             \
               : h3_gpu_layer_norm_f32(vae->gpu, destination, input, weight,  \
                                       bias, rows, width, 1e-5f))
    OP(LINEAR(vae->post, latent, vae->post_w, vae->post_b, vae->patches,
              LATENT_CHANNELS, LATENT_CHANNELS),
       "tiled video VAE post-quant projection");
    OP(LINEAR(vae->patch_hidden, vae->post, vae->embed_w, vae->embed_b,
              vae->patches, LATENT_CHANNELS, HIDDEN),
       "tiled video VAE latent embedding");
    OP(COPY(vae->hidden, 0, vae->patch_hidden, 0,
            (size_t)vae->patches * HIDDEN), "pack tiled video VAE patches");
    OP(COPY(vae->hidden, (size_t)vae->patches * HIDDEN, vae->registers, 0,
            REGISTERS * HIDDEN), "pack tiled video VAE registers");
    OP(COPY(vae->hidden, (size_t)(vae->patches + REGISTERS) * HIDDEN,
            vae->suffix_zero, 0, HIDDEN), "pack tiled video VAE suffix");
    for (int index = 0; index < LAYERS; index++)
        if (!run_block(vae, index, error, error_size)) return 0;
    OP(NORM(vae->norm, vae->hidden, vae->norm_out_w, vae->norm_out_b,
            vae->sequence, HIDDEN), "tiled video VAE output LayerNorm");
    OP(LINEAR(vae->bf16 ? vae->projected_bf : projected, vae->norm,
              vae->proj_w, vae->proj_b, vae->sequence, HIDDEN, OUTPUT_PATCH),
       "tiled video VAE output projection");
    if (vae->bf16)
        OP(h3_gpu_cast_bf16_to_f32(vae->gpu, projected, vae->projected_bf,
            (uint32_t)((size_t)vae->sequence * OUTPUT_PATCH)),
           "tiled video VAE output cast");
#undef OP
#undef COPY
#undef LINEAR
#undef NORM
    return 1;
}

static int unpack_frame_range(vae_context *vae,
                              const h3_gpu_tensor *projected, int first_frame,
                              int frame_count, h3_video_frames *output,
                              char *error, size_t error_size) {
    if (first_frame < 0 || frame_count < 1 ||
        first_frame > vae->output_frames - frame_count) {
        fail(error, error_size, "invalid video VAE output frame range");
        return 0;
    }
    size_t projected_count = (size_t)vae->sequence * OUTPUT_PATCH;
    float *rows = malloc(projected_count * sizeof(*rows));
    int pixel_h = vae->latent_h * 16;
    int pixel_w = vae->latent_w * 16;
    size_t rgb_count = (size_t)frame_count * (size_t)pixel_h *
                       (size_t)pixel_w * 3;
    float *rgb = malloc(rgb_count * sizeof(*rgb));
    if (!rows || !rgb) {
        free(rows); free(rgb);
        fail(error, error_size, "out of memory unpacking video VAE frames");
        return 0;
    }
    if (!h3_gpu_tensor_read_f32(projected, rows, projected_count)) {
        free(rows); free(rgb);
        fail(error, error_size, "cannot read video VAE output patches");
        return 0;
    }
    static const float mean[] = {0.485f, 0.456f, 0.406f};
    static const float deviation[] = {0.229f, 0.224f, 0.225f};
    for (int output_frame = 0; output_frame < frame_count; output_frame++) {
        int frame = first_frame + output_frame;
        int decoded_t = frame + FRAME_OFFSET;
        if (vae->output_frames == FIRST_CHUNK_FRAMES && frame >= 17)
            decoded_t += 3;
        int patch_t = decoded_t / 4;
        int within_t = decoded_t % 4;
        for (int y = 0; y < pixel_h; y++) {
            int patch_y = y / 16, within_y = y % 16;
            for (int x = 0; x < pixel_w; x++) {
                int patch_x = x / 16, within_x = x % 16;
                size_t patch = ((size_t)patch_t * (size_t)vae->latent_h +
                    (size_t)patch_y) * (size_t)vae->latent_w +
                    (size_t)patch_x;
                for (int channel = 0; channel < 3; channel++) {
                    size_t component = ((((size_t)channel * 4 +
                        (size_t)within_t) * 16 + (size_t)within_y) * 16 +
                        (size_t)within_x);
                    float value = rows[patch * OUTPUT_PATCH + component] *
                                  deviation[channel] + mean[channel];
                    if (value < 0.0f) value = 0.0f;
                    if (value > 1.0f) value = 1.0f;
                    size_t destination = (((size_t)output_frame *
                        (size_t)pixel_h +
                        (size_t)y) * (size_t)pixel_w + (size_t)x) * 3 +
                        (size_t)channel;
                    rgb[destination] = value;
                }
            }
        }
    }
    free(rows);
    output->frames = frame_count;
    output->height = pixel_h;
    output->width = pixel_w;
    output->rgb = rgb;
    return h3_gpu_get_stats(vae->gpu, &output->gpu_stats);
}

static int unpack_frames(vae_context *vae, h3_video_frames *output,
                         char *error, size_t error_size) {
    return unpack_frame_range(vae, vae->projected, 0, vae->output_frames,
                              output, error, error_size);
}

static float *extract_latent_tile(const float *latent, int full_t,
                                  int full_h, int full_w, int start_t,
                                  int start_y, int start_x, int tile_t,
                                  int tile_h, int tile_w, char *error,
                                  size_t error_size) {
    size_t count = (size_t)LATENT_CHANNELS * (size_t)tile_t *
                   (size_t)tile_h * (size_t)tile_w;
    float *tile = malloc(count * sizeof(*tile));
    if (!tile) {
        fail(error, error_size, "out of memory extracting video VAE tile");
        return NULL;
    }
    for (int channel = 0; channel < LATENT_CHANNELS; channel++)
        for (int time = 0; time < tile_t; time++) {
            /* Short latents (the 1/2-token diagnostic modes) repeat their last
             * time token, matching prepare_input()'s frozen padding. */
            int source_t = start_t + time;
            if (source_t >= full_t) source_t = full_t - 1;
            for (int y = 0; y < tile_h; y++) {
                size_t source = (((size_t)channel * (size_t)full_t +
                    (size_t)source_t) * (size_t)full_h +
                    (size_t)(start_y + y)) * (size_t)full_w +
                    (size_t)start_x;
                size_t destination = (((size_t)channel * (size_t)tile_t +
                    (size_t)time) * (size_t)tile_h + (size_t)y) *
                    (size_t)tile_w;
                memcpy(tile + destination, latent + source,
                       (size_t)tile_w * sizeof(*tile));
            }
        }
    return tile;
}

static int stitch_tiles(float **tiles, const tile_axis *y_axis,
                        const tile_axis *x_axis, int frame_count,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    int full_h = y_axis->starts[y_axis->count - 1] + y_axis->length;
    int full_w = x_axis->starts[x_axis->count - 1] + x_axis->length;
    size_t count = (size_t)frame_count * (size_t)full_h *
                   (size_t)full_w * 3;
    float *rgb = malloc(count * sizeof(*rgb));
    if (!rgb) {
        fail(error, error_size, "out of memory stitching video VAE tiles");
        return 0;
    }
    for (int tile_y = 0; tile_y < y_axis->count; tile_y++)
        for (int tile_x = 0; tile_x < x_axis->count; tile_x++) {
            int index = tile_y * x_axis->count + tile_x;
            const float *current = tiles[index];
            const float *above = tile_y ? tiles[index - x_axis->count] : NULL;
            const float *left = tile_x ? tiles[index - 1] : NULL;
            int overlap_y = tile_y ? y_axis->overlaps[tile_y - 1] : 0;
            int overlap_x = tile_x ? x_axis->overlaps[tile_x - 1] : 0;
            int keep_h = y_axis->length -
                (tile_y + 1 < y_axis->count ? y_axis->overlaps[tile_y] : 0);
            int keep_w = x_axis->length -
                (tile_x + 1 < x_axis->count ? x_axis->overlaps[tile_x] : 0);
            for (int frame = 0; frame < frame_count; frame++)
                for (int y = 0; y < keep_h; y++)
                    for (int x = 0; x < keep_w; x++)
                        for (int channel = 0; channel < 3; channel++) {
                            size_t local = (((size_t)frame *
                                (size_t)y_axis->length + (size_t)y) *
                                (size_t)x_axis->length + (size_t)x) * 3 +
                                (size_t)channel;
                            float value = current[local];
                            if (above && y < overlap_y) {
                                size_t top = (((size_t)frame *
                                    (size_t)y_axis->length +
                                    (size_t)(y_axis->length - overlap_y + y)) *
                                    (size_t)x_axis->length + (size_t)x) * 3 +
                                    (size_t)channel;
                                float alpha = (float)y / (float)overlap_y;
                                value = above[top] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            if (left && x < overlap_x) {
                                size_t prior = (((size_t)frame *
                                    (size_t)y_axis->length + (size_t)y) *
                                    (size_t)x_axis->length +
                                    (size_t)(x_axis->length - overlap_x + x)) *
                                    3 + (size_t)channel;
                                float alpha = (float)x / (float)overlap_x;
                                value = left[prior] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            size_t destination = (((size_t)frame *
                                (size_t)full_h +
                                (size_t)(y_axis->starts[tile_y] + y)) *
                                (size_t)full_w +
                                (size_t)(x_axis->starts[tile_x] + x)) * 3 +
                                (size_t)channel;
                            rgb[destination] = value;
                        }
        }
    output->frames = frame_count;
    output->height = full_h;
    output->width = full_w;
    output->rgb = rgb;
    return 1;
}

/* Pipelined tiled decode. One tile is kept in flight: the CPU encodes tile
 * N+1's commands while the GPU still executes tile N's committed buffer, and
 * only then waits for tile N to read its patches back. Command encoding is a
 * small fraction of GPU time, so depth 1 hides it almost completely.
 *
 * Correctness notes:
 * - Every per-tile tensor (input latent, output patches) is freshly allocated
 *   and owned by the job until drained, so no queued command can observe a
 *   recycled buffer.
 * - The persistent activations are shared across tiles; the single ordered
 *   Metal queue guarantees tile N+1's kernels run after tile N's finish.
 * - h3_gpu_signal_wait() observes the command buffer's completed handler, so
 *   the shared-memory readback afterwards is coherent.
 * Set H3_VAE_PIPELINE=0 to restore the serial per-tile submit/wait order. */
typedef struct {
    h3_gpu_tensor *latent;
    h3_gpu_tensor *projected;
    h3_gpu_signal *signal;
    float *rgb;
    int index;
} vae_tile_job;

/* Where the tiled decode actually spends its wall clock. Accumulated per tile
 * and printed once when H3_PROFILE is set, because the pipelined path commits
 * through h3_gpu_continue_signal() and the GPU totals reported by
 * h3_gpu_submit() only cover the final buffer. */
typedef struct {
    double host_prepare;   /* extract, normalize, allocate tile tensors */
    double encode;         /* MPSGraph encode into the open chain */
    double signal_wait;    /* blocked on the previous tile's GPU work */
    double readback;       /* unpack patches into RGB on the host */
    unsigned long tiles;
} vae_tile_clock;

static vae_tile_clock vae_clock;

static double vae_now(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

static int vae_clock_enabled(void) { return getenv("H3_PROFILE") != NULL; }

static void vae_clock_report(void) {
    if (!vae_clock_enabled() || !vae_clock.tiles) return;
    double total = vae_clock.host_prepare + vae_clock.encode +
        vae_clock.signal_wait + vae_clock.readback;
    fprintf(stderr, "h3: video VAE %lu tiles: host prepare %.2fs, encode %.2fs, "
            "signal wait %.2fs, readback %.2fs (sum %.2fs)\n",
            vae_clock.tiles, vae_clock.host_prepare, vae_clock.encode,
            vae_clock.signal_wait, vae_clock.readback, total);
    memset(&vae_clock, 0, sizeof(vae_clock));
}

static int vae_pipeline_enabled(void) {
    const char *value = getenv("H3_VAE_PIPELINE");
    return !(value && *value && (!strcmp(value, "0") ||
                                 !strcasecmp(value, "off") ||
                                 !strcasecmp(value, "no")));
}

static void tile_job_release_tensors(vae_tile_job *job) {
    if (!job) return;
    h3_gpu_tensor_free(job->latent);
    h3_gpu_tensor_free(job->projected);
    h3_gpu_signal_free(job->signal);
    job->latent = NULL;
    job->projected = NULL;
    job->signal = NULL;
}

static void tile_job_release(vae_tile_job *job) {
    if (!job) return;
    tile_job_release_tensors(job);
    free(job->rgb);
    memset(job, 0, sizeof(*job));
}

static int tile_job_drain(vae_context *vae, vae_tile_job *job,
                          int selected_frame, char *error,
                          size_t error_size) {
    if (job->signal) {
        double started = vae_clock_enabled() ? vae_now() : 0.0;
        int signalled = h3_gpu_signal_wait(vae->gpu, job->signal);
        if (vae_clock_enabled()) vae_clock.signal_wait += vae_now() - started;
        if (!signalled) {
            fail(error, error_size, "video VAE tile command buffer failed");
            return 0;
        }
    }
    double readback_started = vae_clock_enabled() ? vae_now() : 0.0;
    h3_video_frames tile;
    memset(&tile, 0, sizeof(tile));
    int ok = unpack_frame_range(vae, job->projected,
                                selected_frame >= 0 ? selected_frame : 0,
                                selected_frame >= 0 ? 1 : vae->output_frames,
                                &tile, error, error_size);
    if (ok) {
        job->rgb = tile.rgb;
    } else {
        h3_video_frames_free(&tile);
    }
    if (vae_clock_enabled()) {
        vae_clock.readback += vae_now() - readback_started;
        vae_clock.tiles++;
    }
    h3_gpu_tensor_free(job->latent);
    h3_gpu_tensor_free(job->projected);
    h3_gpu_signal_free(job->signal);
    job->latent = NULL;
    job->projected = NULL;
    job->signal = NULL;
    return ok;
}

/* Decode every spatial tile of one chunk into per-tile RGB buffers. */
static int decode_chunk_tiles(vae_context *vae, const tile_axis *y_axis,
                              const tile_axis *x_axis, int full_latent_h,
                              int full_latent_w, const float *normalized_latent,
                              int latent_time, int chunk, const float *mean,
                              const float *deviation, int selected_frame,
                              float **tiles, char *error, size_t error_size) {
    int pipelined = vae_pipeline_enabled();
    int chain_open = 0;
    vae_tile_job pending;
    memset(&pending, 0, sizeof(pending));
    int ok = 1;
    for (int tile_y = 0; tile_y < y_axis->count && ok; tile_y++)
        for (int tile_x = 0; tile_x < x_axis->count && ok; tile_x++) {
            int index = tile_y * x_axis->count + tile_x;
            double prepare_started = vae_clock_enabled() ? vae_now() : 0.0;
            float *input = extract_latent_tile(
                normalized_latent, latent_time, full_latent_h, full_latent_w,
                chunk * 5, y_axis->starts[tile_y] / SPATIAL_RATIO,
                x_axis->starts[tile_x] / SPATIAL_RATIO, CHUNK_LATENT_TIME,
                vae->latent_h, vae->latent_w, error, error_size);
            if (!input) {
                ok = 0;
                break;
            }
            h3_gpu_tensor *latent = prepare_input_alloc(vae, input, mean,
                                                        deviation, error,
                                                        error_size);
            free(input);
            if (!latent) {
                ok = 0;
                break;
            }
            h3_gpu_tensor *projected = h3_gpu_tensor_new_f32(
                vae->gpu, (size_t)vae->sequence * OUTPUT_PATCH);
            if (!projected) {
                fail(error, error_size,
                     "cannot allocate video VAE tile output: %s",
                     h3_gpu_error(vae->gpu));
                h3_gpu_tensor_free(latent);
                ok = 0;
                break;
            }
            if (!chain_open) {
                ok = gpu_op(vae, h3_gpu_begin(vae->gpu), error, error_size,
                            "begin tiled video VAE decoder");
                chain_open = ok;
                if (!ok) break;
            }
            if (vae_clock_enabled()) vae_clock.host_prepare +=
                vae_now() - prepare_started;
            double encode_started = vae_clock_enabled() ? vae_now() : 0.0;
            ok = encode_resident_tile(vae, latent, projected, error, error_size);
            if (vae_clock_enabled()) vae_clock.encode +=
                vae_now() - encode_started;
            if (!ok) {
                h3_gpu_tensor_free(latent);
                h3_gpu_tensor_free(projected);
                break;
            }
            vae_tile_job job = {latent, projected, NULL, NULL, index};
            if (pipelined) {
                job.signal = h3_gpu_signal_create();
                if (!job.signal) {
                    fail(error, error_size,
                         "cannot create video VAE tile signal");
                    ok = 0;
                    break;
                }
                if (!h3_gpu_continue_signal(vae->gpu, job.signal)) {
                    fail(error, error_size,
                         "cannot commit video VAE tile: %s",
                         h3_gpu_error(vae->gpu));
                    tile_job_release(&job);
                    ok = 0;
                    break;
                }
                /* Commit before draining: the previous tile's wait now
                 * overlaps with this tile's GPU execution. */
                if (pending.projected) {
                    vae_tile_job drained = pending;
                    memset(&pending, 0, sizeof(pending));
                    ok = tile_job_drain(vae, &drained, selected_frame, error,
                                        error_size);
                    if (ok) tiles[drained.index] = drained.rgb;
                    else tile_job_release(&drained);
                    if (!ok) {
                        tile_job_release(&job);
                        break;
                    }
                }
                pending = job;
            } else {
                ok = gpu_op(vae, h3_gpu_submit(vae->gpu), error, error_size,
                            "submit tiled video VAE decoder");
                chain_open = 0;
                if (ok) {
                    ok = tile_job_drain(vae, &job, selected_frame, error,
                                        error_size);
                    if (ok) tiles[index] = job.rgb;
                }
                tile_job_release_tensors(&job);
                if (!ok) break;
            }
        }
    if (ok && pipelined && pending.projected) {
        vae_tile_job drained = pending;
        memset(&pending, 0, sizeof(pending));
        ok = tile_job_drain(vae, &drained, selected_frame, error, error_size);
        if (ok) tiles[drained.index] = drained.rgb;
        else tile_job_release(&drained);
    }
    if (!ok) tile_job_release(&pending);
    /* A failed pipeline must not leave an open chain behind: the decoder is
     * cached across generations and h3_gpu_begin() refuses to start while
     * command buffers are still in flight. */
    if (chain_open) (void)h3_gpu_submit(vae->gpu);
    vae_clock_report();
    return ok;
}

static void tile_axis_free(tile_axis *axis) {
    if (!axis) return;
    free(axis->starts);
    free(axis->overlaps);
    memset(axis, 0, sizeof(*axis));
}

static int tile_count_for_extent(int extent, int tile_pixels) {
    if (extent <= tile_pixels) return 1;
    int count = (extent + tile_pixels - 1) / tile_pixels;
    while (tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) < extent)
        count++;
    return count;
}

static int parse_int_field(const char *json, const char *key, int *value) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':'))) return 0;
    cursor++;
    while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
           *cursor == '\t') cursor++;
    char *end = NULL;
    long parsed = strtol(cursor, &end, 10);
    if (end == cursor || parsed < 0 || parsed > INT_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

/* The released video VAE ships its tiling geometry in config.json. It matters
 * because the decoder's RoPE is normalized over the tile extent, so decoding
 * with a tile that is not the declared one changes the positional frequency of
 * every cell. Measured on a real 768p latent against the declared 256: 320
 * differs by 4.2% of signal, 512 by 13.2%, a single 1536 tile by 21.6%, and the
 * per-cell mesh gets visibly worse along with that deviation. */
static int read_vae_tiling_spec(const char *weight_directory, int *tile_pixels,
                                 int *overlap_min) {
    if (!weight_directory || !*weight_directory) return 0;
    size_t path_size = strlen(weight_directory) + strlen("/../config.json") + 1;
    char *path = malloc(path_size);
    if (!path) return 0;
    snprintf(path, path_size, "%s/../config.json", weight_directory);
    FILE *file = fopen(path, "rb");
    free(path);
    if (!file) return 0;
    if (fseek(file, 0, SEEK_END)) { fclose(file); return 0; }
    long end = ftell(file);
    if (end < 1 || end > 1024 * 1024 || fseek(file, 0, SEEK_SET)) {
        fclose(file); return 0;
    }
    char *json = malloc((size_t)end + 1);
    if (!json || fread(json, 1, (size_t)end, file) != (size_t)end) {
        free(json); fclose(file); return 0;
    }
    json[end] = '\0';
    fclose(file);
    int ok = parse_int_field(json, "vae_tile_size", tile_pixels) &&
        (!overlap_min ||
         parse_int_field(json, "vae_tile_overlap_min", overlap_min));
    free(json);
    return ok;
}

static int configured_tile_pixels(const char *weight_directory,
                                  int pixel_height, int pixel_width) {
    const char *value = getenv("H3_VAE_TILE_PIXELS");
    if (value && *value) {
        char *end = NULL;
        long pixels = strtol(value, &end, 10);
        /* The cap used to be 512 and rejected anything larger without a word,
         * which made a single-tile decode untestable at 768p and silently
         * returned the planner's answer instead. Larger tiles turn out to be
         * the wrong direction - they deviate from the declared vae_tile_size,
         * which the decoder's per-tile RoPE is sensitive to - but a knob that
         * is ignored is worse than one that is wrong, so the request is
         * honoured up to a full frame and rejected out loud. */
        if (end && !*end && pixels >= TILE_PIXELS && pixels <= 4096 &&
            pixels % SPATIAL_RATIO == 0) return (int)pixels;
        fprintf(stderr, "h3: warning: ignoring H3_VAE_TILE_PIXELS=%s; it must "
                "be a multiple of %d in [%d, 4096]\n", value, SPATIAL_RATIO,
                TILE_PIXELS);
    }
    /* The released config declares the geometry the decoder was built for, and
     * the tile size is not cosmetic: RoPE is normalized over the tile, so a
     * bigger tile changes the positional frequency of every cell and shows up
     * as a screen-fixed mesh that only flickers in motion. Measured against the
     * declared 256 on a real 768p latent, 320 differs by 4.2% of signal, 512 by
     * 13.2% and a single 1536 tile by 21.6%, and the in-band temporal flicker
     * goes from +1.13 sigma at 320 to +0.15 sigma at 256. The video encoder
     * already tiles at 256 unconditionally, so honouring the declaration also
     * makes encode and decode agree. `H3_VAE_SPEC_TILING=0` restores the old
     * cost planner for diagnosis. */
    const char *spec_env = getenv("H3_VAE_SPEC_TILING");
    if (!spec_env || strcmp(spec_env, "0") != 0) {
        int spec = 0, overlap = 0;
        if (read_vae_tiling_spec(weight_directory, &spec, &overlap) &&
            spec >= SPATIAL_RATIO && spec % SPATIAL_RATIO == 0) {
            if (overlap && overlap != TILE_OVERLAP_MIN)
                fprintf(stderr, "h3: warning: config asks "
                        "vae_tile_overlap_min=%d, the engine uses %d\n",
                        overlap, TILE_OVERLAP_MIN);
            if (getenv("H3_PROFILE"))
                fprintf(stderr, "h3: video VAE using the declared "
                        "vae_tile_size=%d\n", spec);
            return spec;
        }
        fprintf(stderr, "h3: warning: %s declares no usable vae_tile_size; "
                "falling back to the cost planner\n",
                weight_directory ? weight_directory : "(no model directory)");
    }
    int best = TILE_PIXELS;
    uint64_t best_score = UINT64_MAX;
    for (int pixels = TILE_PIXELS; pixels <= 320;
         pixels += SPATIAL_RATIO) {
        uint64_t tiles = (uint64_t)tile_count_for_extent(pixel_height, pixels) *
            (uint64_t)tile_count_for_extent(pixel_width, pixels);
        /* The resident VAE is dominated by linears and activation traffic;
         * measured tile cost follows area more closely than cubic sequence
         * growth at these shapes. Attention is still included in each tile.
         * This is a cost model only: it never consulted the declared geometry,
         * which is why it used to pick 320 at 768p. */
        uint64_t score = tiles * (uint64_t)pixels * (uint64_t)pixels;
        if (score < best_score) {
            best = pixels;
            best_score = score;
        }
    }
    return best;
}

static int tile_axis_build(int extent, int tile_pixels, tile_axis *axis,
                           char *error,
                           size_t error_size) {
    memset(axis, 0, sizeof(*axis));
    if (extent < 1 || extent % SPATIAL_RATIO) {
        fail(error, error_size, "video VAE tile extent must be a multiple of %d",
             SPATIAL_RATIO);
        return 0;
    }
    if (extent <= tile_pixels) {
        axis->count = 1;
        axis->length = extent;
        axis->starts = calloc(1, sizeof(*axis->starts));
        if (!axis->starts) {
            fail(error, error_size, "out of memory constructing VAE tile plan");
            return 0;
        }
        return 1;
    }
    int count = tile_count_for_extent(extent, tile_pixels);
    axis->starts = calloc((size_t)count, sizeof(*axis->starts));
    axis->overlaps = malloc((size_t)(count - 1) * sizeof(*axis->overlaps));
    if (!axis->starts || !axis->overlaps) {
        tile_axis_free(axis);
        fail(error, error_size, "out of memory constructing VAE tile plan");
        return 0;
    }
    for (int index = 0; index < count - 1; index++)
        axis->overlaps[index] = TILE_OVERLAP_MIN;
    int remaining = tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) -
                    extent;
    for (int unit = 0; unit < remaining / SPATIAL_RATIO; unit++)
        axis->overlaps[unit % (count - 1)] += SPATIAL_RATIO;
    for (int index = 1; index < count; index++)
        axis->starts[index] = axis->starts[index - 1] + tile_pixels -
                              axis->overlaps[index - 1];
    axis->count = count;
    axis->length = tile_pixels;
    return 1;
}

static int decoder_decode_chunk(h3_video_vae_decoder *decoder,
                                const float *normalized_latent,
                                int latent_time, int chunk,
                                int selected_frame,
                                h3_video_frames *output,
                                char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (!decoder || !normalized_latent || !output || latent_time < 7 ||
        chunk < 0 || chunk > (latent_time - CHUNK_LATENT_TIME) / 5 ||
        selected_frame < -1 || selected_frame >= FIRST_CHUNK_FRAMES) {
        fail(error, error_size, "invalid resident video VAE chunk arguments");
        return 0;
    }
    int tile_count = decoder->y_axis.count * decoder->x_axis.count;
    float **tiles = calloc((size_t)tile_count, sizeof(*tiles));
    if (!tiles) {
        fail(error, error_size, "out of memory retaining video VAE tiles");
        return 0;
    }
    int frame_count = selected_frame >= 0 ? 1 : FIRST_CHUNK_FRAMES;
    int ok = decode_chunk_tiles(&decoder->vae, &decoder->y_axis,
                                &decoder->x_axis, decoder->latent_h,
                                decoder->latent_w, normalized_latent,
                                latent_time, chunk, decoder->latent_mean,
                                decoder->latent_std, selected_frame, tiles,
                                error, error_size);
    if (ok) ok = stitch_tiles(tiles, &decoder->y_axis, &decoder->x_axis,
                              frame_count, output, error, error_size);
    for (int index = 0; index < tile_count; index++) free(tiles[index]);
    free(tiles);
    if (!ok) h3_video_frames_free(output);
    return ok;
}

h3_video_vae_decoder *h3_video_vae_decoder_load(
                        const char *weight_directory,
                        const char *shader_source_path,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || latent_height < 1 ||
        latent_width < 1 || latent_height > INT32_MAX / SPATIAL_RATIO ||
        latent_width > INT32_MAX / SPATIAL_RATIO ||
        (uint64_t)(unsigned)latent_height * (uint64_t)(unsigned)latent_width >
            UINT32_MAX) {
        fail(error, error_size, "invalid resident video VAE arguments");
        return NULL;
    }
    h3_video_vae_decoder *decoder = calloc(1, sizeof(*decoder));
    if (!decoder) {
        fail(error, error_size, "out of memory creating resident video VAE");
        return NULL;
    }
    decoder->latent_h = latent_height;
    decoder->latent_w = latent_width;
    int tile_pixels = configured_tile_pixels(
        weight_directory, latent_height * SPATIAL_RATIO,
        latent_width * SPATIAL_RATIO);
    int ok = load_latent_normalization(
        weight_directory, decoder->latent_mean, decoder->latent_std,
        error, error_size) &&
        tile_axis_build(latent_height * SPATIAL_RATIO, tile_pixels,
                        &decoder->y_axis, error, error_size) &&
        tile_axis_build(latent_width * SPATIAL_RATIO, tile_pixels,
                        &decoder->x_axis, error, error_size);
    if (ok && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: resident video VAE tiles %dx%d at %d pixels\n",
                decoder->x_axis.count, decoder->y_axis.count, tile_pixels);
    vae_context *vae = &decoder->vae;
    if (ok) {
        vae->bf16 = configured_compute_bf16();
        vae->latent_h = decoder->y_axis.length / SPATIAL_RATIO;
        vae->latent_w = decoder->x_axis.length / SPATIAL_RATIO;
        vae->latent_t = CHUNK_LATENT_TIME;
        vae->output_frames = FIRST_CHUNK_FRAMES;
        vae->patches = (uint32_t)(CHUNK_LATENT_TIME * vae->latent_h *
                                  vae->latent_w);
        vae->sequence = vae->patches + SUFFIX;
        vae->weights = h3_weight_store_open(weight_directory,
                                             error, error_size);
        if (vae->weights)
            vae->gpu = h3_gpu_create(shader_source_path, error, error_size);
        if (vae->gpu)
            h3_gpu_profile_set_label(vae->gpu, "resident video VAE decoder");
        ok = vae->weights && vae->gpu &&
             load_resident_weights(vae, progress, progress_opaque,
                                   error, error_size) &&
             prepare_rope(vae, error, error_size) &&
             allocate_activations(vae, error, error_size);
    }
    if (!ok) {
        h3_video_vae_decoder_free(decoder);
        return NULL;
    }
    return decoder;
}

int h3_video_vae_decoder_preview(h3_video_vae_decoder *decoder,
                        const float *normalized_latent, int latent_time,
                        h3_video_frames *output, int *output_frame_index,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !normalized_latent || !output || !output_frame_index ||
        latent_time < CHUNK_LATENT_TIME || (latent_time - 2) % 5) {
        fail(error, error_size, "invalid video VAE preview arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int chunk = chunks / 2;
    int local_frame = FIRST_CHUNK_FRAMES / 2;
    int output_frames = chunks * 17 + 5;
    int global_frame = chunk * 17 + local_frame;
    if (global_frame >= output_frames) global_frame = output_frames - 1;
    int ok = decoder_decode_chunk(decoder, normalized_latent, latent_time,
                                  chunk, local_frame, output,
                                  error, error_size);
    if (ok) *output_frame_index = global_frame;
    return ok;
}

int h3_video_vae_decoder_decode(h3_video_vae_decoder *decoder,
                        const float *normalized_latent, int latent_time,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !normalized_latent || !output ||
        latent_time < CHUNK_LATENT_TIME || (latent_time - 2) % 5) {
        fail(error, error_size, "invalid resident video VAE decode arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int output_frames = chunks * 17 + 5;
    int pixel_h = decoder->latent_h * SPATIAL_RATIO;
    int pixel_w = decoder->latent_w * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    size_t output_elements = (size_t)output_frames * frame_elements;
    float *final_rgb = malloc(output_elements * sizeof(*final_rgb));
    float *temporal_overlap = malloc(5 * frame_elements *
                                     sizeof(*temporal_overlap));
    if (!final_rgb || !temporal_overlap) {
        free(final_rgb);
        free(temporal_overlap);
        fail(error, error_size, "out of memory retaining decoded video frames");
        return 0;
    }
    int ok = 1;
    for (int chunk = 0; chunk < chunks && ok; chunk++) {
        h3_video_frames decoded;
        memset(&decoded, 0, sizeof(decoded));
        ok = decoder_decode_chunk(decoder, normalized_latent, latent_time,
                                  chunk, -1, &decoded, error, error_size);
        if (!ok) break;
        if (chunk) for (int frame = 0; frame < 5; frame++) {
            float alpha = (float)frame / 5.0f;
            size_t base = (size_t)frame * frame_elements;
            for (size_t index = 0; index < frame_elements; index++)
                decoded.rgb[base + index] = temporal_overlap[base + index] *
                    (1.0f - alpha) + decoded.rgb[base + index] * alpha;
        }
        memcpy(final_rgb + (size_t)chunk * 17 * frame_elements,
               decoded.rgb, 17 * frame_elements * sizeof(*final_rgb));
        memcpy(temporal_overlap, decoded.rgb + 17 * frame_elements,
               5 * frame_elements * sizeof(*temporal_overlap));
        h3_video_frames_free(&decoded);
    }
    if (ok) {
        memcpy(final_rgb + (size_t)chunks * 17 * frame_elements,
               temporal_overlap, 5 * frame_elements * sizeof(*final_rgb));
        output->frames = output_frames;
        output->height = pixel_h;
        output->width = pixel_w;
        output->rgb = final_rgb;
        final_rgb = NULL;
        ok = h3_gpu_get_stats(decoder->vae.gpu, &output->gpu_stats);
    }
    free(final_rgb);
    free(temporal_overlap);
    if (!ok) h3_video_frames_free(output);
    return ok;
}

void h3_video_vae_decoder_free(h3_video_vae_decoder *decoder) {
    if (!decoder) return;
    vae_op_profile_report();
    cleanup(&decoder->vae);
    tile_axis_free(&decoder->y_axis);
    tile_axis_free(&decoder->x_axis);
    free(decoder);
}

static int decode_chunked(const char *weight_directory,
                          const char *shader_source_path,
                          const float *normalized_latent, int latent_time,
                          int latent_height, int latent_width,
                          const float *latent_mean, const float *latent_std,
                          int tile_pixels,
                          h3_video_vae_progress progress, void *progress_opaque,
                          h3_video_frames *output, char *error,
                          size_t error_size) {
    tile_axis y_axis, x_axis;
    memset(&y_axis, 0, sizeof(y_axis));
    memset(&x_axis, 0, sizeof(x_axis));
    int ok = tile_axis_build(latent_height * SPATIAL_RATIO, tile_pixels,
                             &y_axis,
                             error, error_size) &&
             tile_axis_build(latent_width * SPATIAL_RATIO, tile_pixels,
                             &x_axis,
                             error, error_size);
    if (!ok) {
        tile_axis_free(&y_axis); tile_axis_free(&x_axis);
        return 0;
    }
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: video VAE tiles %dx%d at %d pixels\n",
                x_axis.count, y_axis.count, tile_pixels);
    vae_context vae;
    memset(&vae, 0, sizeof(vae));
    vae.bf16 = configured_compute_bf16();
    vae.latent_h = y_axis.length / SPATIAL_RATIO;
    vae.latent_w = x_axis.length / SPATIAL_RATIO;
    vae.latent_t = CHUNK_LATENT_TIME;
    vae.output_frames = latent_time == 1 ? 1 : FIRST_CHUNK_FRAMES;
    vae.patches = (uint32_t)(CHUNK_LATENT_TIME * vae.latent_h * vae.latent_w);
    vae.sequence = vae.patches + SUFFIX;
    vae.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (vae.weights)
        vae.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (vae.gpu)
        h3_gpu_profile_set_label(vae.gpu, "video VAE decoder");
    ok = vae.weights && vae.gpu &&
         load_resident_weights(&vae, progress, progress_opaque,
                               error, error_size) &&
         prepare_rope(&vae, error, error_size) &&
         allocate_activations(&vae, error, error_size);
    int tile_count = y_axis.count * x_axis.count;
    /* A single latent frame decodes as one frozen-padded chunk of one frame;
     * video chunks carry 17 new frames plus a 5-frame temporal overlap. */
    int chunk_frames = latent_time == 1 ? 1 : FIRST_CHUNK_FRAMES;
    int stride_frames = latent_time == 1 ? 1 : 17;
    int tail_frames = latent_time == 1 ? 0 : 5;
    int chunks = latent_time == 1 ? 1 : (latent_time - 2) / 5;
    int output_frames = chunks * stride_frames + tail_frames;
    int pixel_h = latent_height * SPATIAL_RATIO;
    int pixel_w = latent_width * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    size_t output_elements = (size_t)output_frames * frame_elements;
    float *final_rgb = ok ? malloc(output_elements * sizeof(*final_rgb)) : NULL;
    float *temporal_overlap = ok ? malloc((size_t)(tail_frames ? tail_frames : 1) *
                                          frame_elements *
                                          sizeof(*temporal_overlap)) : NULL;
    if (ok && (!final_rgb || !temporal_overlap)) {
        fail(error, error_size, "out of memory retaining decoded video frames");
        ok = 0;
    }
    for (int chunk = 0; chunk < chunks && ok; chunk++) {
        float **tiles = calloc((size_t)tile_count, sizeof(*tiles));
        if (!tiles) {
            fail(error, error_size, "out of memory retaining video VAE tiles");
            ok = 0;
            break;
        }
        ok = decode_chunk_tiles(&vae, &y_axis, &x_axis, latent_height,
                                latent_width, normalized_latent, latent_time,
                                chunk, latent_mean, latent_std, -1, tiles,
                                error, error_size);
        h3_video_frames decoded;
        memset(&decoded, 0, sizeof(decoded));
        if (ok) ok = stitch_tiles(tiles, &y_axis, &x_axis,
                                  chunk_frames, &decoded,
                                  error, error_size);
        for (int index = 0; index < tile_count; index++) free(tiles[index]);
        free(tiles);
        if (!ok) {
            h3_video_frames_free(&decoded);
            break;
        }
        if (chunk) for (int frame = 0; frame < 5; frame++) {
            float alpha = (float)frame / 5.0f;
            size_t base = (size_t)frame * frame_elements;
            for (size_t index = 0; index < frame_elements; index++)
                decoded.rgb[base + index] = temporal_overlap[base + index] *
                    (1.0f - alpha) + decoded.rgb[base + index] * alpha;
        }
        memcpy(final_rgb + (size_t)chunk * stride_frames * frame_elements,
               decoded.rgb, stride_frames * frame_elements * sizeof(*final_rgb));
        if (tail_frames)
            memcpy(temporal_overlap, decoded.rgb + stride_frames * frame_elements,
                   tail_frames * frame_elements * sizeof(*temporal_overlap));
        h3_video_frames_free(&decoded);
    }
    if (ok) {
        if (tail_frames)
            memcpy(final_rgb + (size_t)chunks * stride_frames * frame_elements,
                   temporal_overlap, tail_frames * frame_elements *
                   sizeof(*final_rgb));
        output->frames = output_frames;
        output->height = pixel_h;
        output->width = pixel_w;
        output->rgb = final_rgb;
        final_rgb = NULL;
        ok = h3_gpu_get_stats(vae.gpu, &output->gpu_stats);
    }
    free(final_rgb);
    free(temporal_overlap);
    cleanup(&vae);
    tile_axis_free(&y_axis); tile_axis_free(&x_axis);
    return ok;
}

void h3_video_frames_free(h3_video_frames *frames) {
    if (!frames) return;
    free(frames->rgb);
    memset(frames, 0, sizeof(*frames));
}

int h3_video_vae_decode(const char *weight_directory,
                        const char *shader_source_path,
                        const float *normalized_latent, int latent_time,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !normalized_latent ||
        !output || latent_time < 1 ||
        (latent_time > 2 && (latent_time < CHUNK_LATENT_TIME ||
                              (latent_time - 2) % 5)) ||
        latent_height < 1 || latent_width < 1 ||
        (uint64_t)(unsigned)latent_height * (uint64_t)(unsigned)latent_width >
            UINT32_MAX ||
        (uint32_t)(latent_height * latent_width) >
            (UINT32_MAX - SUFFIX) / CHUNK_LATENT_TIME) {
        fail(error, error_size, "invalid first-chunk video VAE arguments");
        return 0;
    }
    vae_context vae;
    memset(&vae, 0, sizeof(vae));
    vae.bf16 = configured_compute_bf16();
    vae.latent_h = latent_height;
    vae.latent_w = latent_width;
    vae.latent_t = latent_time;
    vae.output_frames = latent_time == 1 ? 1 :
                        latent_time == 2 ? 5 : FIRST_CHUNK_FRAMES;
    vae.patches = (uint32_t)(CHUNK_LATENT_TIME * latent_height * latent_width);
    vae.sequence = vae.patches + SUFFIX;
    float latent_mean[LATENT_CHANNELS], latent_std[LATENT_CHANNELS];
    if (!load_latent_normalization(weight_directory, latent_mean, latent_std,
                                   error, error_size)) return 0;
    int tile_pixels = configured_tile_pixels(
        weight_directory, latent_height * SPATIAL_RATIO,
        latent_width * SPATIAL_RATIO);
    if (latent_time == 2 &&
        (latent_height > TILE_PIXELS / SPATIAL_RATIO ||
         latent_width > TILE_PIXELS / SPATIAL_RATIO)) {
        fail(error, error_size,
             "the two-token diagnostic VAE path supports one spatial tile");
        return 0;
    }
    if (latent_time > CHUNK_LATENT_TIME ||
        latent_height > tile_pixels / SPATIAL_RATIO ||
        latent_width > tile_pixels / SPATIAL_RATIO) {
        int ok = decode_chunked(weight_directory, shader_source_path,
                                normalized_latent, latent_time, latent_height,
                                latent_width, latent_mean, latent_std,
                                tile_pixels, progress,
                                progress_opaque, output, error, error_size);
        if (!ok) h3_video_frames_free(output);
        return ok;
    }
    vae.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!vae.weights) return 0;
    vae.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (vae.gpu)
        h3_gpu_profile_set_label(vae.gpu, "video VAE decoder");
    int ok = vae.gpu &&
        load_input_weights(&vae, error, error_size) &&
        prepare_input(&vae, normalized_latent, latent_mean, latent_std,
                      error, error_size) &&
        prepare_rope(&vae, error, error_size) &&
        allocate_activations(&vae, error, error_size) &&
        run_decoder(&vae, progress, progress_opaque, error, error_size) &&
        unpack_frames(&vae, output, error, error_size);
    if (!ok) h3_video_frames_free(output);
    cleanup(&vae);
    return ok;
}
