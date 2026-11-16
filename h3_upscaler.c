/* CPU reference of LBH-123-AI's MiniMax-H3 latent upscaler. See h3_upscaler.h.
 *
 * Weights load as F32 from the BF16 safetensors the mmh3 draft steps use. The
 * forward follows crates/mmh3-metal/src/latent_upscaler.rs and its ops.metal
 * kernels: activations are pixel-major [frames, height, width, channels];
 * convolutions are zero padded; group norms take the statistics of the whole
 * clip; the scale embedding is folded into the second norm of each residual
 * block; the enlargement is a per-frame spatial bilinear (align_corners =
 * false). */
#include "h3_upscaler.h"
#include "h3_safetensors.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UP_EPS 1e-5f

/* Per-channel statistics the weights were trained against. */
static const float kMean[H3_UPSCALER_CHANNELS] = {
    0.85809034f,  -0.9606591f,  1.066164f,   -0.5090326f,  -0.2727582f,
    -1.3675414f,  -0.2553255f,  -0.26907555f, -0.5376841f, -0.04640973f,
    0.665737f,    0.19690128f,  -0.5460608f,  -0.4035342f,  -0.23683025f,
    0.25928453f,  -0.30133945f, 0.21134199f,  -1.1206849f,  0.35819334f,
    -0.04225144f, 0.260483f,    0.22864093f,  0.7056032f
};
static const float kStd[H3_UPSCALER_CHANNELS] = {
    1.2223774f, 1.2767264f, 1.6831775f, 1.7549455f, 1.5636216f,
    2.1941435f, 0.9653138f, 1.0569886f, 0.8419489f, 0.7729953f,
    1.8955938f, 0.9468418f, 0.79968095f, 0.449889f, 0.71974f,
    0.6936293f, 2.961095f, 2.76942f,   3.0496185f, 2.1088054f,
    3.2762263f, 3.1627357f, 2.2816813f, 2.6127844f
};

typedef struct {
    int outputs;
    int sources;
    int kernel;    /* 1 or 3 */
    float *weight; /* [outputs][sources][k][k][k] */
    float *bias;   /* [outputs] */
} up_conv;

typedef struct {
    int channels;
    float *weight; /* [channels] */
    float *bias;   /* [channels] */
} up_norm;

typedef struct {
    int temporal; /* 0 residual, 1 temporal */
    /* residual: norm1 + conv1 (in_layers) ; temporal: norm + conv1 (pwconv) */
    up_norm norm1;
    up_conv conv1;
    /* residual only: modulated out_norm + conv2 (out_layers) */
    up_norm norm2;
    up_conv conv2;
    /* temporal only: depthwise along time */
    int dw_kernel;
    float *dw_weight; /* [channels][dw_kernel] */
    float *dw_bias;   /* [channels] */
} up_block;

typedef struct {
    int kernel;
    h3_gpu_tensor *weight;
    h3_gpu_tensor *bias;
} g_conv;

typedef struct {
    h3_gpu_tensor *weight;
    h3_gpu_tensor *bias;
} g_norm;

typedef struct {
    int temporal;
    int dw_kernel;
    g_norm norm1;
    g_norm norm2;
    g_conv conv1;
    g_conv conv2;
    h3_gpu_tensor *dw_weight;
    h3_gpu_tensor *dw_bias;
} g_block;

struct h3_upscaler {
    up_conv conv_in;
    up_block *in_blocks;
    int in_count;
    up_block *out_blocks;
    int out_count;
    up_norm norm_out;
    up_conv conv_out;
    int channels;
    /* Metal mirrors, built once by h3_upscaler_set_gpu. */
    h3_gpu *gpu;
    int gpu_ready;
    g_conv g_conv_in;
    g_conv g_conv_out;
    g_norm g_norm_out;
    g_block *g_in;
    g_block *g_out;
};

static void h3_upscaler_release_gpu(h3_upscaler *u);

static void up_fail(char *error, size_t error_size, const char *what) {
    if (error && error_size) snprintf(error, error_size, "%s", what);
}

static void up_failf(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static float silu(float value) {
    return value / (1.0f + expf(-value));
}

/* Read a tensor by name as F32, converting BF16 when needed. Caller frees. */
static float *up_read(const h3_st_header *header, const char *name,
                      size_t *count, char *error, size_t error_size) {
    const h3_st_tensor *tensor = h3_st_find(header, name);
    if (!tensor) {
        char message[256];
        snprintf(message, sizeof(message), "the upscaler has no %s", name);
        up_fail(error, error_size, message);
        return NULL;
    }
    size_t elements = (size_t)h3_st_tensor_elements(tensor);
    float *values = malloc(elements * sizeof(float));
    if (!values) {
        up_fail(error, error_size, "out of memory reading the upscaler");
        return NULL;
    }
    if (tensor->dtype == H3_DTYPE_F32) {
        if (!h3_st_read_data(header, tensor, values, elements * 4, error,
                             error_size)) {
            free(values);
            return NULL;
        }
    } else if (tensor->dtype == H3_DTYPE_BF16) {
        uint16_t *raw = malloc(elements * 2);
        if (!raw) {
            free(values);
            up_fail(error, error_size, "out of memory reading the upscaler");
            return NULL;
        }
        if (!h3_st_read_data(header, tensor, raw, elements * 2, error,
                             error_size)) {
            free(raw);
            free(values);
            return NULL;
        }
        for (size_t i = 0; i < elements; i++) values[i] = bf16_to_f32(raw[i]);
        free(raw);
    } else {
        char message[256];
        snprintf(message, sizeof(message), "the upscaler's %s is not BF16/F32",
                 name);
        up_fail(error, error_size, message);
        free(values);
        return NULL;
    }
    if (count) *count = elements;
    return values;
}

static int up_conv_load(const h3_st_header *header, const char *name,
                        up_conv *conv, char *error, size_t error_size) {
    char path[256];
    snprintf(path, sizeof(path), "%s.weight", name);
    const h3_st_tensor *w = h3_st_find(header, path);
    if (!w || w->ndim != 5) {
        char message[256];
        snprintf(message, sizeof(message), "%s is not a Conv3d", name);
        up_fail(error, error_size, message);
        return 0;
    }
    conv->outputs = (int)w->shape[0];
    conv->sources = (int)w->shape[1];
    int k = (int)w->shape[2];
    if ((int)w->shape[3] != k || (int)w->shape[4] != k ||
        (k != 1 && k != 3)) {
        up_fail(error, error_size, "the upscaler has an unsupported kernel");
        return 0;
    }
    conv->kernel = k;
    size_t count = 0;
    conv->weight = up_read(header, path, &count, error, error_size);
    if (!conv->weight) return 0;
    snprintf(path, sizeof(path), "%s.bias", name);
    conv->bias = up_read(header, path, &count, error, error_size);
    if (!conv->bias) {
        free(conv->weight);
        conv->weight = NULL;
        return 0;
    }
    return 1;
}

static void up_conv_free(up_conv *conv) {
    free(conv->weight);
    free(conv->bias);
    conv->weight = NULL;
    conv->bias = NULL;
}

static int up_norm_load(const h3_st_header *header, const char *name,
                        up_norm *norm, char *error, size_t error_size) {
    char path[256];
    size_t count = 0;
    snprintf(path, sizeof(path), "%s.weight", name);
    norm->weight = up_read(header, path, &count, error, error_size);
    if (!norm->weight) return 0;
    norm->channels = (int)count;
    snprintf(path, sizeof(path), "%s.bias", name);
    norm->bias = up_read(header, path, &count, error, error_size);
    if (!norm->bias) {
        free(norm->weight);
        norm->weight = NULL;
        return 0;
    }
    return 1;
}

static void up_norm_free(up_norm *norm) {
    free(norm->weight);
    free(norm->bias);
    norm->weight = NULL;
    norm->bias = NULL;
}

/* A dense Linear over `input` (F32), W [outputs, inputs], b [outputs]. */
static float *up_linear(const h3_st_header *header, const char *name,
                        const float *input, int inputs, int *outputs,
                        char *error, size_t error_size) {
    char path[256];
    size_t count = 0;
    snprintf(path, sizeof(path), "%s.weight", name);
    const h3_st_tensor *w = h3_st_find(header, path);
    if (!w || w->ndim != 2 || (int)w->shape[1] != inputs) {
        up_fail(error, error_size, "the upscaler has a mismatched Linear");
        return NULL;
    }
    *outputs = (int)w->shape[0];
    float *weight = up_read(header, path, &count, error, error_size);
    if (!weight) return NULL;
    snprintf(path, sizeof(path), "%s.bias", name);
    size_t bcount = 0;
    float *bias = up_read(header, path, &bcount, error, error_size);
    if (!bias) {
        free(weight);
        return NULL;
    }
    float *out = malloc((size_t)(*outputs) * sizeof(float));
    if (!out) {
        free(weight);
        free(bias);
        up_fail(error, error_size, "out of memory reading the upscaler");
        return NULL;
    }
    for (int o = 0; o < *outputs; o++) {
        float acc = bias[o];
        for (int i = 0; i < inputs; i++) acc += weight[o * inputs + i] * input[i];
        out[o] = acc;
    }
    free(weight);
    free(bias);
    return out;
}

/* Build the scale embedding and fold it into a residual block's out_norm. */
static int up_modulated_norm(const h3_st_header *header, const char *block,
                             const float *embedding, int embedding_len,
                             float *out_weight, float *out_bias, char *error,
                             size_t error_size) {
    float *activated = malloc((size_t)embedding_len * sizeof(float));
    if (!activated) {
        up_fail(error, error_size, "out of memory folding the modulation");
        return 0;
    }
    for (int i = 0; i < embedding_len; i++) activated[i] = silu(embedding[i]);
    char name[256];
    snprintf(name, sizeof(name), "%s.emb_layers.1", block);
    int modulation_len = 0;
    float *modulation = up_linear(header, name, activated, embedding_len,
                                  &modulation_len, error, error_size);
    free(activated);
    if (!modulation) return 0;
    char path[256];
    size_t count = 0;
    snprintf(path, sizeof(path), "%s.out_norm.weight", block);
    float *weight = up_read(header, path, &count, error, error_size);
    if (!weight) {
        free(modulation);
        return 0;
    }
    int channels = (int)count;
    snprintf(path, sizeof(path), "%s.out_norm.bias", block);
    float *bias = up_read(header, path, &count, error, error_size);
    if (!bias) {
        free(weight);
        free(modulation);
        return 0;
    }
    if (modulation_len != 2 * channels) {
        up_fail(error, error_size, "the upscaler modulation does not match");
        free(weight);
        free(bias);
        free(modulation);
        return 0;
    }
    for (int c = 0; c < channels; c++) {
        float scale = modulation[c];
        float shift = modulation[channels + c];
        out_weight[c] = weight[c] * (1.0f + scale);
        out_bias[c] = bias[c] * (1.0f + scale) + shift;
    }
    free(weight);
    free(bias);
    free(modulation);
    return 1;
}

static int up_blocks_load(const h3_st_header *header, const char *prefix,
                          const float *embedding, int embedding_len,
                          up_block **blocks, int *count, char *error,
                          size_t error_size) {
    *blocks = NULL;
    *count = 0;
    for (;;) {
        char name[256];
        snprintf(name, sizeof(name), "%s.%d.dwconv.weight", prefix, *count);
        const h3_st_tensor *dw = h3_st_find(header, name);
        snprintf(name, sizeof(name), "%s.%d.in_layers.2.weight", prefix,
                 *count);
        const h3_st_tensor *residual = h3_st_find(header, name);
        if (!dw && !residual) break;
        up_block *grown = realloc(*blocks,
                                  (size_t)(*count + 1) * sizeof(up_block));
        if (!grown) {
            up_fail(error, error_size, "out of memory reading the upscaler");
            return 0;
        }
        *blocks = grown;
        up_block *block = &grown[*count];
        memset(block, 0, sizeof(*block));
        int index = *count;
        if (dw) {
            block->temporal = 1;
            char blockname[256];
            /* The temporal block's group norm lives at <block>.norm. */
            snprintf(blockname, sizeof(blockname), "%s.%d.norm", prefix,
                     index);
            if (!up_norm_load(header, blockname, &block->norm1, error,
                              error_size))
                return 0;
            snprintf(blockname, sizeof(blockname), "%s.%d.pwconv", prefix,
                     index);
            if (!up_conv_load(header, blockname, &block->conv1, error,
                              error_size))
                return 0;
            block->dw_kernel = (int)dw->shape[2];
            size_t dwcount = 0;
            snprintf(blockname, sizeof(blockname), "%s.%d.dwconv.weight",
                     prefix, index);
            float *dwraw = up_read(header, blockname, &dwcount, error,
                                   error_size);
            if (!dwraw) return 0;
            if ((int)dwcount != block->conv1.sources * block->dw_kernel) {
                up_fail(error, error_size, "the upscaler dwconv is malformed");
                free(dwraw);
                return 0;
            }
            block->dw_weight = dwraw;
            snprintf(blockname, sizeof(blockname), "%s.%d.dwconv.bias",
                     prefix, index);
            block->dw_bias = up_read(header, blockname, &dwcount, error,
                                     error_size);
            if (!block->dw_bias) return 0;
        } else {
            block->temporal = 0;
            char blockname[256];
            snprintf(blockname, sizeof(blockname), "%s.%d.in_layers.0",
                     prefix, index);
            if (!up_norm_load(header, blockname, &block->norm1, error,
                              error_size))
                return 0;
            snprintf(blockname, sizeof(blockname), "%s.%d.in_layers.2",
                     prefix, index);
            if (!up_conv_load(header, blockname, &block->conv1, error,
                              error_size))
                return 0;
            snprintf(blockname, sizeof(blockname), "%s.%d.out_layers.2",
                     prefix, index);
            if (!up_conv_load(header, blockname, &block->conv2, error,
                              error_size))
                return 0;
            snprintf(blockname, sizeof(blockname), "%s.%d", prefix, index);
            block->norm2.channels = block->conv2.sources;
            block->norm2.weight = malloc((size_t)block->norm2.channels *
                                         sizeof(float));
            block->norm2.bias = malloc((size_t)block->norm2.channels *
                                       sizeof(float));
            if (!block->norm2.weight || !block->norm2.bias) {
                up_fail(error, error_size, "out of memory reading the upscaler");
                return 0;
            }
            if (!up_modulated_norm(header, blockname, embedding,
                                   embedding_len, block->norm2.weight,
                                   block->norm2.bias, error, error_size))
                return 0;
        }
        (*count)++;
    }
    if (*count == 0) {
        up_fail(error, error_size, "the upscaler has no blocks");
        return 0;
    }
    return 1;
}

h3_upscaler *h3_upscaler_load(const char *path, char *error,
                              size_t error_size) {
    h3_st_header header;
    memset(&header, 0, sizeof(header));
    if (!h3_st_read_header(path, &header, error, error_size)) return NULL;
    h3_upscaler *u = calloc(1, sizeof(*u));
    if (!u) {
        h3_st_free_header(&header);
        up_fail(error, error_size, "out of memory loading the upscaler");
        return NULL;
    }
    /* Scale embedding: embed.2(SiLU(embed.0([scale-1]))), scale = 2. */
    float one = 1.0f;
    int emb0_len = 0;
    float *emb0 = up_linear(&header, "embed.0", &one, 1, &emb0_len, error,
                            error_size);
    if (!emb0) goto failed;
    for (int i = 0; i < emb0_len; i++) emb0[i] = silu(emb0[i]);
    int emb_len = 0;
    float *embedding = up_linear(&header, "embed.2", emb0, emb0_len, &emb_len,
                                 error, error_size);
    free(emb0);
    if (!embedding) goto failed;

    int ok = up_conv_load(&header, "conv_in", &u->conv_in, error, error_size) &&
             up_blocks_load(&header, "in_blocks", embedding, emb_len,
                            &u->in_blocks, &u->in_count, error, error_size) &&
             up_blocks_load(&header, "out_blocks", embedding, emb_len,
                            &u->out_blocks, &u->out_count, error, error_size) &&
             up_norm_load(&header, "norm_out", &u->norm_out, error,
                          error_size) &&
             up_conv_load(&header, "conv_out", &u->conv_out, error,
                          error_size);
    free(embedding);
    if (!ok) goto failed;
    u->channels = u->conv_in.outputs;
    if (u->conv_in.sources != H3_UPSCALER_CHANNELS ||
        u->conv_out.outputs != H3_UPSCALER_CHANNELS ||
        u->channels % H3_UPSCALER_GROUPS != 0) {
        up_fail(error, error_size, "the upscaler does not take H3 latents");
        goto failed;
    }
    h3_st_free_header(&header);
    return u;

failed:
    h3_st_free_header(&header);
    h3_upscaler_free(u);
    return NULL;
}

static void up_block_free(up_block *block) {
    up_norm_free(&block->norm1);
    up_conv_free(&block->conv1);
    up_norm_free(&block->norm2);
    up_conv_free(&block->conv2);
    free(block->dw_weight);
    free(block->dw_bias);
    block->dw_weight = NULL;
    block->dw_bias = NULL;
}

void h3_upscaler_free(h3_upscaler *u) {
    if (!u) return;
    h3_upscaler_release_gpu(u);
    up_conv_free(&u->conv_in);
    for (int i = 0; i < u->in_count; i++) up_block_free(&u->in_blocks[i]);
    for (int i = 0; i < u->out_count; i++) up_block_free(&u->out_blocks[i]);
    free(u->in_blocks);
    free(u->out_blocks);
    up_norm_free(&u->norm_out);
    up_conv_free(&u->conv_out);
    free(u);
}

size_t h3_upscaler_output_elements(int frames, int height, int width) {
    return (size_t)H3_UPSCALER_CHANNELS * (size_t)frames *
           (size_t)(height * H3_UPSCALER_SCALE) *
           (size_t)(width * H3_UPSCALER_SCALE);
}

/* out[p] = SiLU((in[p] - mean_g) * inv_g * w_c + b_c) over the whole clip. */
static void up_group_norm_silu(const up_norm *norm, const float *in, float *out,
                               int frames, int height, int width, int channels) {
    int pixels = frames * height * width;
    int groups = H3_UPSCALER_GROUPS;
    int span = channels / groups;
    for (int g = 0; g < groups; g++) {
        int base = g * span;
        double sum = 0.0, sumsq = 0.0;
        size_t n = (size_t)pixels * (size_t)span;
        for (int p = 0; p < pixels; p++) {
            const float *row = in + (size_t)p * channels + base;
            for (int c = 0; c < span; c++) {
                double v = row[c];
                sum += v;
                sumsq += v * v;
            }
        }
        double mean = sum / (double)n;
        double var = sumsq / (double)n - mean * mean;
        if (var < 0.0) var = 0.0;
        float inv = 1.0f / sqrtf((float)var + UP_EPS);
        for (int p = 0; p < pixels; p++) {
            const float *source = in + (size_t)p * channels + base;
            float *target = out + (size_t)p * channels + base;
            for (int c = 0; c < span; c++) {
                float y = (source[c] - (float)mean) * inv *
                              norm->weight[base + c] +
                          norm->bias[base + c];
                target[c] = y / (1.0f + expf(-y));
            }
        }
    }
}

/* Zero-padded convolution; adds `residual` (pixel-major) when non-NULL. */
static void up_conv3d(const up_conv *conv, const float *in, int frames,
                      int height, int width, const float *residual,
                      float *out) {
    int cin = conv->sources;
    int cout = conv->outputs;
    int k = conv->kernel;
    int pad = k / 2;
    size_t pixel = 0;
    for (int t = 0; t < frames; t++) {
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++, pixel++) {
                float *dst = out + pixel * cout;
                for (int o = 0; o < cout; o++) dst[o] = conv->bias[o];
                for (int kt = 0; kt < k; kt++) {
                    int tt = t + kt - pad;
                    if (tt < 0 || tt >= frames) continue;
                    for (int ky = 0; ky < k; ky++) {
                        int hh = h + ky - pad;
                        if (hh < 0 || hh >= height) continue;
                        for (int kx = 0; kx < k; kx++) {
                            int ww = w + kx - pad;
                            if (ww < 0 || ww >= width) continue;
                            const float *src =
                                in + ((size_t)(tt * height + hh) * width + ww) *
                                         cin;
                            for (int ci = 0; ci < cin; ci++) {
                                float v = src[ci];
                                if (v == 0.0f) continue;
                                const float *base =
                                    conv->weight +
                                    (((size_t)ci * k + kt) * k + ky) * k + kx;
                                for (int o = 0; o < cout; o++)
                                    dst[o] += v * base[(size_t)o * cin * k * k *
                                                       k];
                            }
                        }
                    }
                }
                if (residual) {
                    const float *res = residual + pixel * cout;
                    for (int o = 0; o < cout; o++) dst[o] += res[o];
                }
            }
        }
    }
}

static void up_temporal(const up_block *block, const float *in, int frames,
                        int height, int width, float *out) {
    int channels = block->conv1.sources;
    int k = block->dw_kernel;
    int pad = k / 2;
    for (int t = 0; t < frames; t++) {
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                size_t pixel = ((size_t)t * height + h) * width + w;
                float *dst = out + pixel * channels;
                for (int c = 0; c < channels; c++) dst[c] = block->dw_bias[c];
                for (int kk = 0; kk < k; kk++) {
                    int tt = t + kk - pad;
                    if (tt < 0 || tt >= frames) continue;
                    const float *src =
                        in + ((size_t)(tt * height + h) * width + w) * channels;
                    for (int c = 0; c < channels; c++)
                        dst[c] += src[c] * block->dw_weight[c * k + kk];
                }
            }
        }
    }
}

/* Per-frame spatial bilinear, align_corners = false (ops.metal). */
static void up_resize(const float *in, int frames, int height, int width,
                      int channels, int out_height, int out_width, float *out) {
    for (int f = 0; f < frames; f++) {
        const float *src = in + (size_t)f * height * width * channels;
        float *dst = out + (size_t)f * out_height * out_width * channels;
        for (int oy = 0; oy < out_height; oy++) {
            float sy = ((float)oy + 0.5f) * (float)height / (float)out_height -
                       0.5f;
            if (sy < 0.0f) sy = 0.0f;
            int top = (int)sy;
            if (top > height - 1) top = height - 1;
            int bottom = top + 1 < height ? top + 1 : height - 1;
            float down = sy - (float)top;
            for (int ox = 0; ox < out_width; ox++) {
                float sx = ((float)ox + 0.5f) * (float)width /
                               (float)out_width -
                           0.5f;
                if (sx < 0.0f) sx = 0.0f;
                int left = (int)sx;
                if (left > width - 1) left = width - 1;
                int right = left + 1 < width ? left + 1 : width - 1;
                float across = sx - (float)left;
                const float *p0 = src + ((size_t)top * width + left) * channels;
                const float *p1 = src + ((size_t)top * width + right) * channels;
                const float *p2 =
                    src + ((size_t)bottom * width + left) * channels;
                const float *p3 =
                    src + ((size_t)bottom * width + right) * channels;
                float *d = dst + ((size_t)oy * out_width + ox) * channels;
                for (int c = 0; c < channels; c++) {
                    float upper = p0[c] * (1.0f - across) + p1[c] * across;
                    float lower = p2[c] * (1.0f - across) + p3[c] * across;
                    d[c] = upper * (1.0f - down) + lower * down;
                }
            }
        }
    }
}

/* Root mean square of an activation row, for tracing where a magnitude drifts
 * away from the reference network's. */
static double up_rms(const float *values, size_t count) {
    double sum = 0.0;
    for (size_t i = 0; i < count; i++) sum += (double)values[i] * values[i];
    return count ? sqrt(sum / (double)count) : 0.0;
}

static int up_run_blocks(const up_block *blocks, int count, float *hidden,
                         int frames, int height, int width, int channels,
                         float *scratch_a, float *scratch_b, float *scratch_c,
                         char *error, size_t error_size) {
    size_t values = (size_t)frames * height * width * channels;
    for (int i = 0; i < count; i++) {
        const up_block *block = &blocks[i];
        if (!block->temporal) {
            up_group_norm_silu(&block->norm1, hidden, scratch_a, frames, height,
                               width, channels);
            if (getenv("H3_UPSCALER_TRACE"))
                fprintf(stderr, "  block %d in rms %.4f norm rms %.4f\n", i,
                        up_rms(hidden, values), up_rms(scratch_a, values));
            up_conv3d(&block->conv1, scratch_a, frames, height, width, NULL,
                      scratch_b);
            if (getenv("H3_UPSCALER_TRACE"))
                fprintf(stderr, "    conv1 rms %.4f\n",
                        up_rms(scratch_b, values));
            up_group_norm_silu(&block->norm2, scratch_b, scratch_c, frames,
                               height, width, block->conv1.outputs);
            up_conv3d(&block->conv2, scratch_c, frames, height, width, hidden,
                      scratch_a);
            memcpy(hidden, scratch_a, values * sizeof(float));
            if (getenv("H3_UPSCALER_TRACE"))
                fprintf(stderr, "  residual %d: rms %.4f\n", i,
                        up_rms(hidden, values));
        } else {
            up_group_norm_silu(&block->norm1, hidden, scratch_a, frames, height,
                               width, channels);
            up_temporal(block, scratch_a, frames, height, width, scratch_b);
            up_conv3d(&block->conv1, scratch_b, frames, height, width, hidden,
                      scratch_a);
            memcpy(hidden, scratch_a, values * sizeof(float));
            if (getenv("H3_UPSCALER_TRACE"))
                fprintf(stderr, "  temporal %d: rms %.4f\n", i,
                        up_rms(hidden, values));
        }
    }
    (void)error;
    (void)error_size;
    return 1;
}

int h3_upscaler_forward(const h3_upscaler *u, const float *latent, int frames,
                        int height, int width, float *output, char *error,
                        size_t error_size) {
    if (!u || !latent || !output || frames < 1 || height < 2 || width < 2) {
        up_fail(error, error_size, "the upscaler input is malformed");
        return 0;
    }
    const int plain = getenv("H3_UPSCALER_NO_STANDARDIZE") != NULL;
    int channels = u->channels;
    int out_height = height * H3_UPSCALER_SCALE;
    int out_width = width * H3_UPSCALER_SCALE;
    size_t plane = (size_t)frames * height * width;
    size_t values = plane * channels;
    size_t out_values = (size_t)frames * out_height * out_width * channels;

    float *hidden = malloc(values * sizeof(float));
    float *scratch_a = malloc(values * sizeof(float));
    float *scratch_b = malloc(values * sizeof(float));
    float *scratch_c = malloc(values * sizeof(float));
    float *enlarged = malloc(out_values * sizeof(float));
    float *out_a = malloc(out_values * sizeof(float));
    float *out_b = malloc(out_values * sizeof(float));
    float *out_c = malloc(out_values * sizeof(float));
    int ok = hidden && scratch_a && scratch_b && scratch_c && enlarged &&
             out_a && out_b && out_c;
    if (ok) {
        /* Normalize the 24 latent channels into pixel-major rows. The conv_in
         * source is the only tensor whose pixel stride is 24 rather than the
         * hidden width, so it is written tightly packed. */
        for (int c = 0; c < H3_UPSCALER_CHANNELS; c++) {
            const float *src = latent + (size_t)c * plane;
            for (size_t p = 0; p < plane; p++)
                hidden[p * H3_UPSCALER_CHANNELS + c] =
                    plain ? src[p] : (src[p] - kMean[c]) / kStd[c];
        }
        up_conv3d(&u->conv_in, hidden, frames, height, width, NULL, scratch_a);
        memcpy(hidden, scratch_a, values * sizeof(float));
        if (getenv("H3_UPSCALER_TRACE"))
            fprintf(stderr, "conv_in rms %.4f\n", up_rms(hidden, values));
        up_run_blocks(u->in_blocks, u->in_count, hidden, frames, height, width,
                      channels, scratch_a, scratch_b, scratch_c, error,
                      error_size);
        if (getenv("H3_UPSCALER_TRACE"))
            fprintf(stderr, "in blocks rms %.4f\n", up_rms(hidden, values));
        up_resize(hidden, frames, height, width, channels, out_height,
                  out_width, enlarged);
        up_run_blocks(u->out_blocks, u->out_count, enlarged, frames, out_height,
                      out_width, channels, out_a, out_b, out_c, error,
                      error_size);
        up_group_norm_silu(&u->norm_out, enlarged, out_a, frames, out_height,
                           out_width, channels);
        up_conv3d(&u->conv_out, out_a, frames, out_height, out_width, NULL,
                  out_b);
        if (getenv("H3_UPSCALER_TRACE"))
            fprintf(stderr, "conv_out rms %.4f\n", up_rms(out_b, out_values));
        /* Denormalize back to the latent units, channel-major. */
        size_t out_plane = (size_t)frames * out_height * out_width;
        for (int c = 0; c < H3_UPSCALER_CHANNELS; c++) {
            float *dst = output + (size_t)c * out_plane;
            for (size_t p = 0; p < out_plane; p++)
                dst[p] = plain
                    ? out_b[p * H3_UPSCALER_CHANNELS + c]
                    : out_b[p * H3_UPSCALER_CHANNELS + c] * kStd[c] +
                      kMean[c];
        }
        if (out_b) {
            for (size_t i = 0; i < out_values; i++)
                if (!isfinite(out_b[i])) {
                    ok = 0;
                    break;
                }
        }
        if (!ok) up_fail(error, error_size, "the upscaler produced a non-finite value");
    } else {
        up_fail(error, error_size, "out of memory running the upscaler");
    }
    free(hidden);
    free(scratch_a);
    free(scratch_b);
    free(scratch_c);
    free(enlarged);
    free(out_a);
    free(out_b);
    free(out_c);
    return ok;
}

/* --------------------------------------------------------------- Metal -- */

static void g_release_tensor(h3_gpu_tensor **tensor) {
    if (*tensor) {
        h3_gpu_tensor_free(*tensor);
        *tensor = NULL;
    }
}

static void g_conv_release(g_conv *conv) {
    g_release_tensor(&conv->weight);
    g_release_tensor(&conv->bias);
}

static void g_norm_release(g_norm *norm) {
    g_release_tensor(&norm->weight);
    g_release_tensor(&norm->bias);
}

static int g_conv_build(h3_gpu *gpu, const up_conv *source, g_conv *target) {
    size_t weights = (size_t)source->outputs * (size_t)source->sources *
                     (size_t)source->kernel * (size_t)source->kernel *
                     (size_t)source->kernel;
    target->kernel = source->kernel;
    target->weight = h3_gpu_tensor_from_f32(gpu, source->weight, weights);
    target->bias = h3_gpu_tensor_from_f32(gpu, source->bias,
                                          (size_t)source->outputs);
    return target->weight && target->bias;
}

static int g_norm_build(h3_gpu *gpu, const up_norm *source, g_norm *target) {
    target->weight = h3_gpu_tensor_from_f32(gpu, source->weight,
                                            (size_t)source->channels);
    target->bias = h3_gpu_tensor_from_f32(gpu, source->bias,
                                          (size_t)source->channels);
    return target->weight && target->bias;
}

static void g_blocks_release(g_block *blocks, int count) {
    if (!blocks) return;
    for (int i = 0; i < count; i++) {
        g_norm_release(&blocks[i].norm1);
        g_norm_release(&blocks[i].norm2);
        g_conv_release(&blocks[i].conv1);
        g_conv_release(&blocks[i].conv2);
        g_release_tensor(&blocks[i].dw_weight);
        g_release_tensor(&blocks[i].dw_bias);
    }
    free(blocks);
}

static g_block *g_blocks_build(h3_gpu *gpu, const up_block *source, int count) {
    g_block *blocks = calloc((size_t)count, sizeof(g_block));
    if (!blocks) return NULL;
    for (int i = 0; i < count; i++) {
        const up_block *from = &source[i];
        g_block *to = &blocks[i];
        to->temporal = from->temporal;
        to->dw_kernel = from->dw_kernel;
        if (!g_norm_build(gpu, &from->norm1, &to->norm1) ||
            !g_conv_build(gpu, &from->conv1, &to->conv1))
            goto failed;
        if (!from->temporal) {
            if (!g_norm_build(gpu, &from->norm2, &to->norm2) ||
                !g_conv_build(gpu, &from->conv2, &to->conv2))
                goto failed;
        } else {
            size_t channels = (size_t)from->conv1.sources;
            to->dw_weight = h3_gpu_tensor_from_f32(
                gpu, from->dw_weight, channels * (size_t)from->dw_kernel);
            to->dw_bias = h3_gpu_tensor_from_f32(gpu, from->dw_bias, channels);
            if (!to->dw_weight || !to->dw_bias) goto failed;
        }
    }
    return blocks;
failed:
    g_blocks_release(blocks, count);
    return NULL;
}

static void h3_upscaler_release_gpu(h3_upscaler *u) {
    g_conv_release(&u->g_conv_in);
    g_conv_release(&u->g_conv_out);
    g_norm_release(&u->g_norm_out);
    g_blocks_release(u->g_in, u->in_count);
    g_blocks_release(u->g_out, u->out_count);
    u->g_in = NULL;
    u->g_out = NULL;
    u->gpu = NULL;
    u->gpu_ready = 0;
}

int h3_upscaler_set_gpu(h3_upscaler *u, h3_gpu *gpu, char *error,
                        size_t error_size) {
    if (!u) return 0;
    if (!gpu) {
        h3_upscaler_release_gpu(u);
        return 1;
    }
    if (u->gpu_ready && u->gpu == gpu) return 1;
    h3_upscaler_release_gpu(u);
    u->gpu = gpu;
    if (!g_conv_build(gpu, &u->conv_in, &u->g_conv_in) ||
        !g_conv_build(gpu, &u->conv_out, &u->g_conv_out) ||
        !g_norm_build(gpu, &u->norm_out, &u->g_norm_out)) {
        up_fail(error, error_size, "cannot upload the upscaler weights");
        h3_upscaler_release_gpu(u);
        return 0;
    }
    u->g_in = g_blocks_build(gpu, u->in_blocks, u->in_count);
    u->g_out = g_blocks_build(gpu, u->out_blocks, u->out_count);
    if (!u->g_in || !u->g_out) {
        up_fail(error, error_size, "cannot upload the upscaler weights");
        h3_upscaler_release_gpu(u);
        return 0;
    }
    u->gpu_ready = 1;
    return 1;
}

int h3_upscaler_gpu_ready(const h3_upscaler *u) {
    return u && u->gpu_ready && u->gpu;
}

/* One residual or temporal block, all tensors channels-last, updating `hidden`
 * in place with `next`, `norm` and `mid` as scratch. */
static int g_run_block(h3_gpu *gpu, const g_block *block, h3_gpu_tensor *hidden,
                       h3_gpu_tensor *next, h3_gpu_tensor *norm,
                       h3_gpu_tensor *mid, uint32_t frames, uint32_t height,
                       uint32_t width, uint32_t channels, uint32_t elements) {
    int kernel = block->conv1.kernel;
    if (!h3_gpu_latent_group_norm_silu_f32(
            gpu, norm, hidden, block->norm1.weight, block->norm1.bias, 1,
            frames, height, width, channels, H3_UPSCALER_GROUPS, UP_EPS))
        return 0;
    if (block->temporal) {
        /* norm -> depthwise temporal -> pointwise projection. */
        if (!h3_gpu_depthwise_conv3d_temporal_f32(
                gpu, mid, norm, block->dw_weight, block->dw_bias, 1, frames,
                height, width, channels, (uint32_t)block->dw_kernel))
            return 0;
        if (!h3_gpu_conv3d_padded_f32(gpu, next, mid, block->conv1.weight,
                                      block->conv1.bias, 1, frames, height,
                                      width, channels, channels, kernel, kernel,
                                      kernel, 0, 0, 0))
            return 0;
    } else {
        if (!h3_gpu_conv3d_padded_f32(
                gpu, mid, norm, block->conv1.weight, block->conv1.bias, 1,
                frames, height, width, channels, channels, kernel, kernel,
                kernel, (uint32_t)(kernel / 2), (uint32_t)(kernel / 2),
                (uint32_t)(kernel / 2)))
            return 0;
        if (!h3_gpu_latent_group_norm_silu_f32(
                gpu, norm, mid, block->norm2.weight, block->norm2.bias, 1,
                frames, height, width, channels, H3_UPSCALER_GROUPS, UP_EPS))
            return 0;
        if (!h3_gpu_conv3d_padded_f32(
                gpu, next, norm, block->conv2.weight, block->conv2.bias, 1,
                frames, height, width, channels, channels, kernel, kernel,
                kernel, (uint32_t)(kernel / 2), (uint32_t)(kernel / 2),
                (uint32_t)(kernel / 2)))
            return 0;
    }
    /* hidden = branch + hidden, in place on the residual side. */
    return h3_gpu_add_scaled_f32(gpu, hidden, next, hidden, 1.0f, 1.0f,
                                 elements);
}

int h3_upscaler_forward_gpu(h3_upscaler *u, const float *latent, int frames,
                            int height, int width, float *output, char *error,
                            size_t error_size) {
    if (!u) {
        up_fail(error, error_size, "the upscaler input is malformed");
        return 0;
    }
    if (!h3_upscaler_gpu_ready(u)) {
        return h3_upscaler_forward(u, latent, frames, height, width, output,
                                   error, error_size);
    }
    if (!latent || !output || frames < 1 || height < 2 || width < 2) {
        up_fail(error, error_size, "the upscaler input is malformed");
        return 0;
    }
    h3_gpu *gpu = u->gpu;
    const int plain = getenv("H3_UPSCALER_NO_STANDARDIZE") != NULL;
    uint32_t channels = (uint32_t)u->channels;
    uint32_t out_height = (uint32_t)height * H3_UPSCALER_SCALE;
    uint32_t out_width = (uint32_t)width * H3_UPSCALER_SCALE;
    size_t plane = (size_t)frames * (size_t)height * (size_t)width;
    size_t out_plane = (size_t)frames * (size_t)out_height * (size_t)out_width;
    size_t values = plane * channels;
    size_t out_values = out_plane * channels;
    if (u->conv_in.outputs != u->channels ||
        u->conv_in.sources != H3_UPSCALER_CHANNELS ||
        u->conv_out.outputs != H3_UPSCALER_CHANNELS ||
        u->conv_out.sources != u->channels) {
        up_fail(error, error_size, "the upscaler channels are inconsistent");
        return 0;
    }
    float *rows = malloc(values * sizeof(float));
    float *result = malloc(out_values * sizeof(float));
    h3_gpu_tensor *input_rows = NULL;
    h3_gpu_tensor *hidden = NULL, *next = NULL, *norm = NULL, *mid = NULL;
    h3_gpu_tensor *enlarged = NULL, *out_hidden = NULL, *out_next = NULL;
    h3_gpu_tensor *out_norm = NULL, *out_mid = NULL;
    int ok = rows && result;
    if (ok) {
        /* Normalize the 24 latent channels into pixel-major rows: this tensor
         * is the tightly packed conv_in source. */
        for (uint32_t c = 0; c < H3_UPSCALER_CHANNELS; c++) {
            const float *src = latent + (size_t)c * plane;
            for (size_t p = 0; p < plane; p++)
                rows[p * H3_UPSCALER_CHANNELS + c] =
                    plain ? src[p] : (src[p] - kMean[c]) / kStd[c];
        }
        input_rows = h3_gpu_tensor_from_f32(
            gpu, rows, plane * H3_UPSCALER_CHANNELS);
        hidden = h3_gpu_tensor_new_f32(gpu, values);
        next = h3_gpu_tensor_new_f32(gpu, values);
        norm = h3_gpu_tensor_new_f32(gpu, values);
        mid = h3_gpu_tensor_new_f32(gpu, values);
        enlarged = h3_gpu_tensor_new_f32(gpu, out_values);
        out_hidden = h3_gpu_tensor_new_f32(gpu, out_values);
        out_next = h3_gpu_tensor_new_f32(gpu, out_values);
        out_norm = h3_gpu_tensor_new_f32(gpu, out_values);
        out_mid = h3_gpu_tensor_new_f32(gpu, out_values);
        ok = input_rows && hidden && next && norm && mid && enlarged &&
             out_hidden && out_next && out_norm && out_mid;
        if (!ok) up_fail(error, error_size, "out of memory running the upscaler");
    } else {
        up_fail(error, error_size, "out of memory running the upscaler");
    }
    if (ok) {
        ok = h3_gpu_begin(gpu) &&
             h3_gpu_conv3d_padded_f32(
                 gpu, hidden, input_rows, u->g_conv_in.weight,
                 u->g_conv_in.bias, 1, (uint32_t)frames, (uint32_t)height,
                 (uint32_t)width, H3_UPSCALER_CHANNELS, channels, 3, 3, 3, 1,
                 1, 1);
        for (int i = 0; ok && i < u->in_count; i++)
            ok = g_run_block(gpu, &u->g_in[i], hidden, next, norm, mid,
                             (uint32_t)frames, (uint32_t)height,
                             (uint32_t)width, channels, (uint32_t)values);
        if (ok)
            ok = h3_gpu_resize_bilinear2x_f32(
                gpu, enlarged, hidden, 1, (uint32_t)frames, (uint32_t)height,
                (uint32_t)width, channels);
        if (ok) ok = h3_gpu_copy_f32(gpu, out_hidden, 0, enlarged, 0,
                                     out_values);
        for (int i = 0; ok && i < u->out_count; i++)
            ok = g_run_block(gpu, &u->g_out[i], out_hidden, out_next, out_norm,
                             out_mid, (uint32_t)frames, out_height, out_width,
                             channels, (uint32_t)out_values);
        if (ok)
            ok = h3_gpu_latent_group_norm_silu_f32(
                gpu, out_norm, out_hidden, u->g_norm_out.weight,
                u->g_norm_out.bias, 1, (uint32_t)frames, out_height, out_width,
                channels, H3_UPSCALER_GROUPS, UP_EPS);
        if (ok)
            ok = h3_gpu_conv3d_padded_f32(
                gpu, out_mid, out_norm, u->g_conv_out.weight,
                u->g_conv_out.bias, 1, (uint32_t)frames, out_height, out_width,
                channels, H3_UPSCALER_CHANNELS, 3, 3, 3, 1, 1, 1);
        if (ok) ok = h3_gpu_submit(gpu);
        if (!ok) up_failf(error, error_size, "the upscaler GPU pass failed: %s",
                          h3_gpu_error(gpu));
    }
    if (ok)
        ok = h3_gpu_tensor_read_f32(out_mid, result, out_values);
    if (ok) {
        for (uint32_t c = 0; c < H3_UPSCALER_CHANNELS; c++) {
            float *dst = output + (size_t)c * out_plane;
            for (size_t p = 0; p < out_plane; p++) {
                float value = plain
                    ? result[p * H3_UPSCALER_CHANNELS + c]
                    : result[p * H3_UPSCALER_CHANNELS + c] * kStd[c] +
                      kMean[c];
                if (!isfinite(value)) {
                    ok = 0;
                    up_fail(error, error_size,
                            "the upscaler produced a non-finite value");
                    break;
                }
                dst[p] = value;
            }
            if (!ok) break;
        }
    }
    g_release_tensor(&input_rows);
    g_release_tensor(&hidden);
    g_release_tensor(&next);
    g_release_tensor(&norm);
    g_release_tensor(&mid);
    g_release_tensor(&enlarged);
    g_release_tensor(&out_hidden);
    g_release_tensor(&out_next);
    g_release_tensor(&out_norm);
    g_release_tensor(&out_mid);
    free(rows);
    free(result);
    return ok;
}
