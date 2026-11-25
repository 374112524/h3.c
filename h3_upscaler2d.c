/* CPU reference + Metal path for the released 2D latent resizer. See
 * h3_upscaler2d.h. The graph mirrors minimax_h3_latent_upscaler_2d.py's
 * VideoLatentResizer._forward_full exactly; activations are stored
 * channels-last [frame*height*width][channel] so the existing h3_gpu conv/norm
 * kernels can be reused with depth=1 for the 2D convolutions.
 *
 * Two norm scopes matter and are NOT interchangeable:
 *   - ResBlockEmb / norm_out: GroupNorm over (H*W) of ONE frame (VAE norm).
 *   - TemporalConv: GroupNorm over (T*H*W) of the whole clip (upscaler norm).
 */
#include "h3_upscaler2d.h"
#include "h3_safetensors.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UP2_EPS 1e-5f

static const float kMean[H3_UP2D_CHANNELS] = {
    0.85809034f,  -0.9606591f,  1.066164f,   -0.5090326f,  -0.2727582f,
    -1.3675414f,  -0.2553255f,  -0.26907555f, -0.5376841f, -0.04640973f,
    0.665737f,    0.19690128f,  -0.5460608f,  -0.4035342f,  -0.23683025f,
    0.25928453f,  -0.30133945f, 0.21134199f,  -1.1206849f,  0.35819334f,
    -0.04225144f, 0.260483f,    0.22864093f,  0.7056032f
};
static const float kStd[H3_UP2D_CHANNELS] = {
    1.2223774f, 1.2767264f, 1.6831775f, 1.7549455f, 1.5636216f,
    2.1941435f, 0.9653138f, 1.0569886f, 0.8419489f, 0.7729953f,
    1.8955938f, 0.9468418f, 0.79968095f, 0.449889f, 0.71974f,
    0.6936293f, 2.961095f, 2.76942f,   3.0496185f, 2.1088054f,
    3.2762263f, 3.1627357f, 2.2816813f, 2.6127844f
};

/* ---- tensor helpers ---------------------------------------------------- */

static void u2_fail(char *error, size_t error_size, const char *what) {
    if (error && error_size) snprintf(error, error_size, "%s", what);
}
static void u2_failf(char *error, size_t error_size, const char *format, ...) {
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
static float silu(float value) { return value / (1.0f + expf(-value)); }

/* Read a tensor by name as F32, converting BF16 when needed. Caller frees. */
static float *u2_read(const h3_st_header *header, const char *name,
                      size_t *count, int *ndim, uint64_t *shape,
                      char *error, size_t error_size) {
    const h3_st_tensor *tensor = h3_st_find(header, name);
    if (!tensor) {
        u2_failf(error, error_size, "2D upscaler has no %s", name);
        return NULL;
    }
    if (ndim) *ndim = tensor->ndim;
    if (shape)
        for (int i = 0; i < tensor->ndim && i < 8; i++) shape[i] = tensor->shape[i];
    size_t elements = (size_t)h3_st_tensor_elements(tensor);
    float *values = (float *)malloc(elements * sizeof(float));
    if (!values) {
        u2_fail(error, error_size, "out of memory reading 2D upscaler");
        return NULL;
    }
    if (tensor->dtype == H3_DTYPE_F32) {
        if (!h3_st_read_data(header, tensor, values, elements * 4, error,
                             error_size)) { free(values); return NULL; }
    } else if (tensor->dtype == H3_DTYPE_BF16) {
        uint16_t *raw = (uint16_t *)malloc(elements * 2);
        if (!raw) { free(values);
            u2_fail(error, error_size, "out of memory reading 2D upscaler");
            return NULL; }
        if (!h3_st_read_data(header, tensor, raw, elements * 2, error,
                             error_size)) {
            free(raw); free(values); return NULL; }
        for (size_t i = 0; i < elements; i++) values[i] = bf16_to_f32(raw[i]);
        free(raw);
    } else {
        u2_failf(error, error_size, "2D upscaler tensor %s is not BF16/F32",
                 name);
        free(values);
        return NULL;
    }
    if (count) *count = elements;
    return values;
}

/* ---- structures -------------------------------------------------------- */

typedef struct {
    float *weight; /* [out][in] */
    float *bias;   /* [out] */
    int out, in;
} u2_linear;

typedef struct {
    float *weight; /* [out][in][3][3] */
    float *bias;   /* [out] */
    int out, in;
} u2_conv;

typedef struct {
    float *weight, *bias; /* [channels] each */
    int channels;
} u2_norm;

typedef struct {
    u2_norm in_norm;     /* in_layers.0 */
    u2_conv in_conv;     /* in_layers.2 */
    u2_norm out_norm;    /* out_norm */
    u2_conv out_conv;    /* out_layers.2 */
    u2_linear emb;       /* emb_layers.1: embed -> 2*channels */
} u2_resblock;

typedef struct {
    u2_norm norm;        /* whole-clip group norm */
    float *dw_weight;    /* [channels][kernel] */
    float *dw_bias;      /* [channels] */
    float *pw_weight;    /* [channels][channels][1][1][1] */
    float *pw_bias;      /* [channels] */
    int kernel;
} u2_temporal;

typedef struct {
    h3_gpu_tensor *weight, *bias;
} g2_pair;

typedef struct {
    g2_pair in_norm, out_norm;
    g2_pair in_conv, out_conv;
    h3_gpu_tensor *scale, *shift; /* precomputed emb modulation, static */
} g2_block;

typedef struct {
    g2_pair norm;
    h3_gpu_tensor *dw_weight, *dw_bias;
    h3_gpu_tensor *pw_weight, *pw_bias;
    int kernel;
} g2_temporal;

struct h3_upscaler2d {
    u2_linear embed0, embed2; /* Fourier -> embed -> embed */
    u2_conv conv_in, conv_out;
    u2_norm norm_out;
    u2_resblock *in_blocks, *out_blocks;
    int in_count, out_count;
    u2_temporal temporal[2];
    int channels, embed_dim, num_freq, tier_dim, temporal_every;
    int normalized; /* whether the checkpoint applied node mean/std (always 1) */

    /* Metal mirrors, built once by h3_upscaler2d_set_gpu. */
    h3_gpu *gpu;
    int gpu_ready;
    g2_pair g_conv_in, g_conv_out, g_norm_out;
    g2_block *g_in, *g_out;
    g2_temporal g_temporal[2];
};

static void linear_free(u2_linear *l) {
    free(l->weight); free(l->bias); l->weight = NULL; l->bias = NULL;
}
static void conv_free(u2_conv *c) {
    free(c->weight); free(c->bias); c->weight = NULL; c->bias = NULL;
}
static void norm_free(u2_norm *n) {
    free(n->weight); free(n->bias); n->weight = NULL; n->bias = NULL;
}
static void resblock_free(u2_resblock *b) {
    norm_free(&b->in_norm); conv_free(&b->in_conv);
    norm_free(&b->out_norm); conv_free(&b->out_conv);
    linear_free(&b->emb);
}
static void temporal_free(u2_temporal *t) {
    norm_free(&t->norm);
    free(t->dw_weight); free(t->dw_bias);
    free(t->pw_weight); free(t->pw_bias);
    t->dw_weight = t->dw_bias = t->pw_weight = t->pw_bias = NULL;
}

/* ---- loader ------------------------------------------------------------ */

static int load_linear(const h3_st_header *h, const char *name, u2_linear *l,
                       char *error, size_t error_size) {
    char key[256];
    int ndim = 0; uint64_t shape[8] = {0};
    snprintf(key, sizeof(key), "%s.weight", name);
    size_t count = 0;
    l->weight = u2_read(h, key, &count, &ndim, shape, error, error_size);
    if (!l->weight) return 0;
    if (ndim != 2) { u2_failf(error, error_size, "%s is not Linear", name); return 0; }
    l->out = (int)shape[0]; l->in = (int)shape[1];
    snprintf(key, sizeof(key), "%s.bias", name);
    l->bias = u2_read(h, key, NULL, NULL, NULL, error, error_size);
    if (!l->bias) return 0;
    return 1;
}

static int load_conv(const h3_st_header *h, const char *name, u2_conv *c,
                     char *error, size_t error_size) {
    char key[256];
    int ndim = 0; uint64_t shape[8] = {0};
    snprintf(key, sizeof(key), "%s.weight", name);
    size_t count = 0;
    c->weight = u2_read(h, key, &count, &ndim, shape, error, error_size);
    if (!c->weight) return 0;
    if (ndim != 4 || shape[2] != 3 || shape[3] != 3) {
        u2_failf(error, error_size, "%s is not a 3x3 Conv2d", name); return 0; }
    c->out = (int)shape[0]; c->in = (int)shape[1];
    snprintf(key, sizeof(key), "%s.bias", name);
    c->bias = u2_read(h, key, NULL, NULL, NULL, error, error_size);
    if (!c->bias) return 0;
    return 1;
}

static int load_norm(const h3_st_header *h, const char *name, u2_norm *n,
                     char *error, size_t error_size) {
    char key[256];
    size_t count = 0;
    snprintf(key, sizeof(key), "%s.weight", name);
    n->weight = u2_read(h, key, &count, NULL, NULL, error, error_size);
    if (!n->weight) return 0;
    n->channels = (int)count;
    snprintf(key, sizeof(key), "%s.bias", name);
    n->bias = u2_read(h, key, NULL, NULL, NULL, error, error_size);
    if (!n->bias) return 0;
    return 1;
}

static int load_resblock(const h3_st_header *h, const char *name, u2_resblock *b,
                         int channels, int embed_dim,
                         char *error, size_t error_size) {
    char key[256];
    snprintf(key, sizeof(key), "%s.in_layers.0", name);
    if (!load_norm(h, key, &b->in_norm, error, error_size)) return 0;
    snprintf(key, sizeof(key), "%s.in_layers.2", name);
    if (!load_conv(h, key, &b->in_conv, error, error_size)) return 0;
    snprintf(key, sizeof(key), "%s.out_norm", name);
    if (!load_norm(h, key, &b->out_norm, error, error_size)) return 0;
    snprintf(key, sizeof(key), "%s.out_layers.2", name);
    if (!load_conv(h, key, &b->out_conv, error, error_size)) return 0;
    snprintf(key, sizeof(key), "%s.emb_layers.1", name);
    if (!load_linear(h, key, &b->emb, error, error_size)) return 0;
    if (b->in_conv.out != channels || b->in_conv.in != channels ||
        b->out_conv.out != channels || b->out_conv.in != channels ||
        b->emb.out != 2 * channels || b->emb.in != embed_dim ||
        b->in_norm.channels != channels || b->out_norm.channels != channels) {
        u2_failf(error, error_size, "%s has inconsistent shapes", name);
        return 0;
    }
    return 1;
}

static int load_temporal(const h3_st_header *h, int index, u2_temporal *t,
                         int channels, char *error, size_t error_size) {
    char key[256];
    int ndim = 0; uint64_t shape[8] = {0};
    snprintf(key, sizeof(key), "temporal_blocks.%d.norm", index);
    if (!load_norm(h, key, &t->norm, error, error_size)) return 0;
    snprintf(key, sizeof(key), "temporal_blocks.%d.dwconv.weight", index);
    size_t count = 0;
    t->dw_weight = u2_read(h, key, &count, &ndim, shape, error, error_size);
    if (!t->dw_weight) return 0;
    if (ndim != 5 || shape[0] != (uint64_t)channels || shape[1] != 1 ||
        shape[3] != 1 || shape[4] != 1) {
        u2_failf(error, error_size, "temporal %d dwconv is not depthwise", index);
        return 0; }
    t->kernel = (int)shape[2];
    snprintf(key, sizeof(key), "temporal_blocks.%d.dwconv.bias", index);
    t->dw_bias = u2_read(h, key, NULL, NULL, NULL, error, error_size);
    if (!t->dw_bias) return 0;
    snprintf(key, sizeof(key), "temporal_blocks.%d.pwconv.weight", index);
    t->pw_weight = u2_read(h, key, NULL, &ndim, shape, error, error_size);
    if (!t->pw_weight) return 0;
    if (ndim != 5 || shape[0] != (uint64_t)channels ||
        shape[1] != (uint64_t)channels) {
        u2_failf(error, error_size, "temporal %d pwconv shape is wrong", index);
        return 0; }
    snprintf(key, sizeof(key), "temporal_blocks.%d.pwconv.bias", index);
    t->pw_bias = u2_read(h, key, NULL, NULL, NULL, error, error_size);
    if (!t->pw_bias) return 0;
    return 1;
}

/* Detect the checkpoint without loading it (cheap: header only). */
int h3_upscaler2d_is_2d(const char *path) {
    h3_st_header header;
    memset(&header, 0, sizeof(header));
    char error[256];
    if (!h3_st_read_header(path, &header, error, sizeof(error))) return 0;
    const h3_st_tensor *tensor = h3_st_find(&header, "resizer.conv_in.weight");
    int result = tensor && tensor->ndim == 4;
    h3_st_free_header(&header);
    return result;
}

h3_upscaler2d *h3_upscaler2d_load(const char *path, char *error,
                                  size_t error_size) {
    h3_st_header header;
    memset(&header, 0, sizeof(header));
    if (!h3_st_read_header(path, &header, error, error_size)) return NULL;
    h3_upscaler2d *u = (h3_upscaler2d *)calloc(1, sizeof(*u));
    if (!u) {
        h3_st_free_header(&header);
        u2_fail(error, error_size, "out of memory loading 2D upscaler");
        return NULL;
    }
    int ok = 0;
    /* Architecture detection, mirroring _detect_arch in the author node. */
    int ndim = 0; uint64_t shape[8] = {0};
    float *conv_in_w = u2_read(&header, "resizer.conv_in.weight", NULL, &ndim,
                               shape, error, error_size);
    if (!conv_in_w) goto failed;
    if (ndim != 4) {
        u2_fail(error, error_size, "not a 2D resizer checkpoint");
        free(conv_in_w); goto failed;
    }
    u->channels = (int)shape[0];
    int conv_in_ch = (int)shape[1];
    free(conv_in_w);
    float *conv_out_w = u2_read(&header, "resizer.conv_out.weight", NULL, &ndim,
                                shape, error, error_size);
    if (!conv_out_w) goto failed;
    int real_in = (int)shape[0];
    free(conv_out_w);
    if (real_in != H3_UP2D_CHANNELS) {
        u2_failf(error, error_size, "2D upscaler output channels %d != 24",
                 real_in); goto failed;
    }
    /* CoordConv adds 2 input channels; this release has none, but detect it. */
    if (conv_in_ch != real_in && conv_in_ch != real_in + 2) {
        u2_failf(error, error_size, "unsupported 2D conv_in channels %d",
                 conv_in_ch); goto failed;
    }
    if (conv_in_ch == real_in + 2) {
        u2_fail(error, error_size,
                "CoordConv 2D checkpoints are not supported by this port");
        goto failed;
    }
    /* Block counts: highest index + 1. */
    u->in_count = u->out_count = 0;
    for (int i = 0; i < 64; i++) {
        char key[128];
        snprintf(key, sizeof(key), "resizer.in_blocks.%d.emb_layers.1.weight", i);
        if (h3_st_find(&header, key)) u->in_count = i + 1;
        snprintf(key, sizeof(key), "resizer.out_blocks.%d.emb_layers.1.weight", i);
        if (h3_st_find(&header, key)) u->out_count = i + 1;
    }
    if (u->in_count < 1 || u->out_count < 1) {
        u2_fail(error, error_size, "no ResBlockEmb found in 2D checkpoint");
        goto failed;
    }
    /* Embed dim + frequency count + tier dim from embed.linear.0.weight. */
    float *embed_w = u2_read(&header, "resizer.embed.linear.0.weight", NULL,
                             &ndim, shape, error, error_size);
    if (!embed_w) goto failed;
    if (ndim != 2) { free(embed_w);
        u2_fail(error, error_size, "embed.linear.0 is not Linear"); goto failed; }
    u->embed_dim = (int)shape[0];
    int in_dim = (int)shape[1];
    free(embed_w);
    if (in_dim == 96) { u->num_freq = 16; u->tier_dim = 32; }
    else { u->num_freq = in_dim / 4; u->tier_dim = 0; }
    if (u->embed_dim != H3_UP2D_EMBED) {
        u2_failf(error, error_size, "unsupported embed_dim %d", u->embed_dim);
        goto failed;
    }
    u->temporal_every = 2; /* v12 release; embedded after every other block */

    /* Load the graph. */
    ok = load_linear(&header, "resizer.embed.linear.0", &u->embed0,
                     error, error_size) &&
         load_linear(&header, "resizer.embed.linear.2", &u->embed2,
                     error, error_size) &&
         load_conv(&header, "resizer.conv_in", &u->conv_in,
                   error, error_size) &&
         load_conv(&header, "resizer.conv_out", &u->conv_out,
                   error, error_size) &&
         load_norm(&header, "resizer.norm_out", &u->norm_out,
                   error, error_size);
    if (!ok) goto failed;
    if (u->conv_in.out != u->channels || u->conv_in.in != H3_UP2D_CHANNELS ||
        u->conv_out.in != u->channels ||
        u->conv_out.out != H3_UP2D_CHANNELS ||
        u->norm_out.channels != u->channels ||
        u->channels % H3_UP2D_GROUPS != 0) {
        u2_fail(error, error_size, "2D upscaler channels are inconsistent");
        goto failed;
    }
    u->in_blocks = (u2_resblock *)calloc((size_t)u->in_count, sizeof(u2_resblock));
    u->out_blocks = (u2_resblock *)calloc((size_t)u->out_count, sizeof(u2_resblock));
    if (!u->in_blocks || !u->out_blocks) {
        u2_fail(error, error_size, "out of memory allocating 2D blocks");
        goto failed;
    }
    for (int i = 0; i < u->in_count; i++) {
        char key[128];
        snprintf(key, sizeof(key), "resizer.in_blocks.%d", i);
        if (!load_resblock(&header, key, &u->in_blocks[i], u->channels,
                           u->embed_dim, error, error_size)) goto failed;
    }
    for (int i = 0; i < u->out_count; i++) {
        char key[128];
        snprintf(key, sizeof(key), "resizer.out_blocks.%d", i);
        if (!load_resblock(&header, key, &u->out_blocks[i], u->channels,
                           u->embed_dim, error, error_size)) goto failed;
    }
    if (!load_temporal(&header, 0, &u->temporal[0], u->channels,
                       error, error_size) ||
        !load_temporal(&header, 1, &u->temporal[1], u->channels,
                       error, error_size)) goto failed;

    u->normalized = 1;
    h3_st_free_header(&header);
    return u;

failed:
    h3_st_free_header(&header);
    h3_upscaler2d_free(u);
    return NULL;
}

static void g2_release_tensor(h3_gpu_tensor **tensor) {
    if (*tensor) { h3_gpu_tensor_free(*tensor); *tensor = NULL; }
}
static void g2_pair_release(g2_pair *pair) {
    g2_release_tensor(&pair->weight);
    g2_release_tensor(&pair->bias);
}
static void h3_upscaler2d_release_gpu(h3_upscaler2d *u) {
    if (!u) return;
    g2_pair_release(&u->g_conv_in);
    g2_pair_release(&u->g_conv_out);
    g2_pair_release(&u->g_norm_out);
    if (u->g_in) {
        for (int i = 0; i < u->in_count; i++) {
            g2_pair_release(&u->g_in[i].in_norm); g2_pair_release(&u->g_in[i].out_norm);
            g2_pair_release(&u->g_in[i].in_conv); g2_pair_release(&u->g_in[i].out_conv);
            g2_release_tensor(&u->g_in[i].scale); g2_release_tensor(&u->g_in[i].shift);
        }
        free(u->g_in); u->g_in = NULL;
    }
    if (u->g_out) {
        for (int i = 0; i < u->out_count; i++) {
            g2_pair_release(&u->g_out[i].in_norm); g2_pair_release(&u->g_out[i].out_norm);
            g2_pair_release(&u->g_out[i].in_conv); g2_pair_release(&u->g_out[i].out_conv);
            g2_release_tensor(&u->g_out[i].scale); g2_release_tensor(&u->g_out[i].shift);
        }
        free(u->g_out); u->g_out = NULL;
    }
    for (int i = 0; i < 2; i++) {
        g2_pair_release(&u->g_temporal[i].norm);
        if (u->g_temporal[i].dw_weight) h3_gpu_tensor_free(u->g_temporal[i].dw_weight);
        if (u->g_temporal[i].dw_bias) h3_gpu_tensor_free(u->g_temporal[i].dw_bias);
        if (u->g_temporal[i].pw_weight) h3_gpu_tensor_free(u->g_temporal[i].pw_weight);
        if (u->g_temporal[i].pw_bias) h3_gpu_tensor_free(u->g_temporal[i].pw_bias);
        u->g_temporal[i].dw_weight = u->g_temporal[i].dw_bias = NULL;
        u->g_temporal[i].pw_weight = u->g_temporal[i].pw_bias = NULL;
    }
    u->gpu = NULL;
    u->gpu_ready = 0;
}

void h3_upscaler2d_free(h3_upscaler2d *u) {
    if (!u) return;
    h3_upscaler2d_release_gpu(u);
    linear_free(&u->embed0); linear_free(&u->embed2);
    conv_free(&u->conv_in); conv_free(&u->conv_out);
    norm_free(&u->norm_out);
    if (u->in_blocks)
        for (int i = 0; i < u->in_count; i++) resblock_free(&u->in_blocks[i]);
    if (u->out_blocks)
        for (int i = 0; i < u->out_count; i++) resblock_free(&u->out_blocks[i]);
    free(u->in_blocks); free(u->out_blocks);
    temporal_free(&u->temporal[0]); temporal_free(&u->temporal[1]);
    free(u);
}

size_t h3_upscaler2d_output_elements(int frames, int out_height, int out_width) {
    return (size_t)H3_UP2D_CHANNELS * (size_t)frames *
           (size_t)out_height * (size_t)out_width;
}

void h3_upscaler2d_describe(const h3_upscaler2d *u, char *buffer, size_t size) {
    if (!buffer || !size) return;
    snprintf(buffer, size,
             "2D resizer: channels=%d in/out=%d/%d embed=%d freq=%d tier=%d "
             "temporal_k=%d",
             u->channels, u->in_count, u->out_count, u->embed_dim,
             u->num_freq, u->tier_dim, u->temporal[0].kernel);
}

/* ---- CPU math primitives (channels-last [p][c]) ------------------------ */

/* out[p][c] = SiLU((in[p][c]-mean_g)*inv_g*weight[c]+bias[c]) per frame. */
static void norm_silu_frame(const u2_norm *norm, const float *in, float *out,
                            int frames, int height, int width, int channels) {
    int pixels = height * width;
    int groups = H3_UP2D_GROUPS;
    int span = channels / groups;
    for (int f = 0; f < frames; f++)
        for (int g = 0; g < groups; g++) {
            int base = g * span;
            double sum = 0.0, sumsq = 0.0;
            for (int p = 0; p < pixels; p++) {
                const float *row = in + ((size_t)f * pixels + p) * channels + base;
                for (int c = 0; c < span; c++) {
                    double v = row[c]; sum += v; sumsq += v * v;
                }
            }
            double mean = sum / (double)(pixels * span);
            double var = sumsq / (double)(pixels * span) - mean * mean;
            if (var < 0.0) var = 0.0;
            float inv = 1.0f / sqrtf((float)var + UP2_EPS);
            for (int p = 0; p < pixels; p++) {
                float *row = out + ((size_t)f * pixels + p) * channels + base;
                const float *src = in + ((size_t)f * pixels + p) * channels + base;
                for (int c = 0; c < span; c++) {
                    float v = (src[c] - (float)mean) * inv *
                              norm->weight[base + c] + norm->bias[base + c];
                    row[c] = silu(v);
                }
            }
        }
}

/* out[p][c] = (in[p][c]-mean_g)*inv_g*weight[c]+bias[c] per frame, no SiLU. */
static void norm_frame(const u2_norm *norm, const float *in, float *out,
                       int frames, int height, int width, int channels) {
    int pixels = height * width;
    int groups = H3_UP2D_GROUPS;
    int span = channels / groups;
    for (int f = 0; f < frames; f++)
        for (int g = 0; g < groups; g++) {
            int base = g * span;
            double sum = 0.0, sumsq = 0.0;
            for (int p = 0; p < pixels; p++) {
                const float *row = in + ((size_t)f * pixels + p) * channels + base;
                for (int c = 0; c < span; c++) {
                    double v = row[c]; sum += v; sumsq += v * v;
                }
            }
            double mean = sum / (double)(pixels * span);
            double var = sumsq / (double)(pixels * span) - mean * mean;
            if (var < 0.0) var = 0.0;
            float inv = 1.0f / sqrtf((float)var + UP2_EPS);
            for (int p = 0; p < pixels; p++) {
                float *row = out + ((size_t)f * pixels + p) * channels + base;
                const float *src = in + ((size_t)f * pixels + p) * channels + base;
                for (int c = 0; c < span; c++)
                    row[c] = (src[c] - (float)mean) * inv *
                             norm->weight[base + c] + norm->bias[base + c];
            }
        }
}

/* 2D convolution, channels-last, zero padded, per frame.
 * weight is [out][in][3][3], bias [out]. */
static void conv2d_3x3(const u2_conv *conv, const float *in, float *out,
                       int frames, int height, int width) {
    int channels = conv->in, outputs = conv->out;
    int pixels = height * width;
    size_t in_plane = (size_t)pixels * channels;
    size_t out_plane = (size_t)pixels * outputs;
    memset(out, 0, (size_t)frames * out_plane * sizeof(float));
    for (int f = 0; f < frames; f++) {
        const float *src = in + (size_t)f * in_plane;
        float *dst = out + (size_t)f * out_plane;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                float *row = dst + ((size_t)y * width + x) * outputs;
                /* Collect the up-to-9 valid spatial source rows once, then
                 * iterate output/input channels in PyTorch's weight order. */
                int sy_of[9], sx_of[9], tap_of[9], taps = 0;
                for (int ky = -1; ky <= 1; ky++) {
                    int sy = y + ky;
                    if (sy < 0 || sy >= height) continue;
                    for (int kx = -1; kx <= 1; kx++) {
                        int sx = x + kx;
                        if (sx < 0 || sx >= width) continue;
                        sy_of[taps] = sy; sx_of[taps] = sx;
                        tap_of[taps] = (ky + 1) * 3 + (kx + 1);
                        taps++;
                    }
                }
                for (int oc = 0; oc < outputs; oc++) {
                    float sum = conv->bias[oc];
                    /* Conv2d weight is [out][in][3][3]: channel is the slower
                     * axis, the 9 taps are contiguous. */
                    const float *wbase = conv->weight + (size_t)oc * channels * 9;
                    for (int ic = 0; ic < channels; ic++) {
                        const float *w = wbase + (size_t)ic * 9;
                        for (int t = 0; t < taps; t++) {
                            const float *p = src + ((size_t)sy_of[t] * width +
                                                    sx_of[t]) * channels + ic;
                            sum = fmaf(w[tap_of[t]], *p, sum);
                        }
                    }
                    row[oc] = sum;
                }
            }
    }
}

/* Depthwise temporal conv1d with zero padding. weight [channels][kernel]. */
static void temporal_dw(const u2_temporal *t, const float *in, float *out,
                        int frames, int height, int width, int channels) {
    int pixels = height * width;
    size_t plane = (size_t)pixels * channels;
    int half = t->kernel / 2;
    for (int f = 0; f < frames; f++)
        for (int p = 0; p < pixels; p++) {
            const float *dst = out + (size_t)f * plane + (size_t)p * channels;
            for (int c = 0; c < channels; c++) {
                float sum = t->dw_bias[c];
                for (int k = 0; k < t->kernel; k++) {
                    int sf = f + k - half;
                    if (sf >= 0 && sf < frames)
                        sum = fmaf(t->dw_weight[(size_t)c * t->kernel + k],
                                   in[(size_t)sf * plane + (size_t)p * channels + c],
                                   sum);
                }
                /* write via mutable pointer */
                ((float *)dst)[c] = sum;
            }
        }
}

/* Pointwise 3D conv (1x1x1): per (frame,pixel) matmul [out][in]. */
static void temporal_pw(const u2_temporal *t, const float *in, float *out,
                        int frames, int height, int width, int channels) {
    int pixels = height * width;
    size_t plane = (size_t)pixels * channels;
    for (int f = 0; f < frames; f++)
        for (int p = 0; p < pixels; p++) {
            const float *src = in + (size_t)f * plane + (size_t)p * channels;
            float *dst = out + (size_t)f * plane + (size_t)p * channels;
            for (int oc = 0; oc < channels; oc++) {
                const float *w = t->pw_weight + (size_t)oc * channels;
                float sum = t->pw_bias[oc];
                for (int ic = 0; ic < channels; ic++)
                    sum = fmaf(w[ic], src[ic], sum);
                dst[oc] = sum;
            }
        }
}

/* Bilinear resize of every frame, align_corners=false, edges clamped. */
static void resize_bilinear(const float *in, int frames, int height, int width,
                            int channels, int out_height, int out_width,
                            float *out) {
    size_t in_plane = (size_t)height * width * channels;
    size_t out_plane = (size_t)out_height * out_width * channels;
    for (int f = 0; f < frames; f++) {
        const float *src = in + (size_t)f * in_plane;
        float *dst = out + (size_t)f * out_plane;
        float height_f = (float)height;
        float out_height_f = (float)out_height;
        float width_f = (float)width;
        float out_width_f = (float)out_width;
        for (int y = 0; y < out_height; y++) {
            float fy = ((float)y + 0.5f) * height_f / out_height_f - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            int top = (int)fy;
            if (top >= height - 1) top = height - 1;
            int bottom = top + 1;
            if (bottom >= height) bottom = height - 1;
            float dy = fy - (float)top;
            for (int x = 0; x < out_width; x++) {
                float fx = ((float)x + 0.5f) * width_f / out_width_f - 0.5f;
                if (fx < 0.0f) fx = 0.0f;
                int left = (int)fx;
                if (left >= width - 1) left = width - 1;
                int right = left + 1;
                if (right >= width) right = width - 1;
                float dx = fx - (float)left;
                const float *ul = src + ((size_t)top * width + left) * channels;
                const float *ur = src + ((size_t)top * width + right) * channels;
                const float *ll = src + ((size_t)bottom * width + left) * channels;
                const float *lr = src + ((size_t)bottom * width + right) * channels;
                float *row = dst + ((size_t)y * out_width + x) * channels;
                for (int c = 0; c < channels; c++) {
                    float upper = ul[c] * (1.0f - dx) + ur[c] * dx;
                    float lower = ll[c] * (1.0f - dx) + lr[c] * dx;
                    row[c] = upper * (1.0f - dy) + lower * dy;
                }
            }
        }
    }
}

/* ---- Fourier scale embedding ------------------------------------------ */

static void scale_embedding(const h3_upscaler2d *u, float scale_h,
                            float scale_w, int sharpness, float *out) {
    /* emb = [sin/cos(scale_h*2^j), sin/cos(scale_w*2^j), sin/cos((tier-1)*2^j)] */
    float emb[128];
    int nf = u->num_freq;
    int used = 0;
    float values[3] = {scale_h, scale_w, (float)(sharpness - 1)};
    for (int v = 0; v < 3; v++) {
        /* Author node: cat([sin(s*freqs), cos(s*freqs)]) — ALL sins first,
         * then ALL coses. Interleaving per frequency is a different code. */
        for (int j = 0; j < nf; j++) {
            float phase = values[v] * ldexpf(1.0f, j); /* 2^j, no pi */
            emb[used++] = sinf(phase);
        }
        for (int j = 0; j < nf; j++) {
            float phase = values[v] * ldexpf(1.0f, j);
            emb[used++] = cosf(phase);
        }
        if (u->tier_dim == 0 && v == 1) break; /* no tier channel */
    }
    /* embed0: Linear(in_dim -> embed_dim), SiLU */
    float hidden[H3_UP2D_EMBED];
    for (int o = 0; o < u->embed0.out; o++) {
        const float *w = u->embed0.weight + (size_t)o * u->embed0.in;
        float sum = u->embed0.bias[o];
        for (int i = 0; i < u->embed0.in; i++) sum = fmaf(w[i], emb[i], sum);
        hidden[o] = silu(sum);
    }
    /* embed2: Linear(embed_dim -> embed_dim) */
    for (int o = 0; o < u->embed2.out; o++) {
        const float *w = u->embed2.weight + (size_t)o * u->embed2.in;
        float sum = u->embed2.bias[o];
        for (int i = 0; i < u->embed2.in; i++) sum = fmaf(w[i], hidden[i], sum);
        out[o] = sum;
    }
}

/* Modulate: h = h*(1+scale[c]) + shift[c], then SiLU in place. */
static void modulate_silu_inplace(float *h, size_t values, int channels,
                                  const float *emb_scale, const float *emb_shift) {
    for (size_t p = 0; p < values; p += (size_t)channels)
        for (int c = 0; c < channels; c++) {
            float v = h[p + c] * (1.0f + emb_scale[c]) + emb_shift[c];
            h[p + c] = silu(v);
        }
}

/* ---- CPU forward ------------------------------------------------------- */

int h3_upscaler2d_forward(const h3_upscaler2d *u, const float *latent,
                          int frames, int height, int width,
                          int out_height, int out_width, int sharpness,
                          float *output, char *error, size_t error_size) {
    if (!u || !latent || !output || frames < 1 || height < 2 || width < 2 ||
        out_height < 2 || out_width < 2) {
        u2_fail(error, error_size, "2D upscaler input is malformed");
        return 0;
    }
    if (sharpness < 1 || sharpness > 6) {
        u2_fail(error, error_size, "sharpness must be in 1..6");
        return 0;
    }
    int channels = u->channels;
    size_t plane = (size_t)frames * height * width;
    size_t values = plane * channels;
    size_t out_plane = (size_t)frames * out_height * out_width;
    size_t out_values = out_plane * channels;

    float *hidden = (float *)malloc(values * sizeof(float));
    float *a = (float *)malloc(values * sizeof(float));
    float *b = (float *)malloc(values * sizeof(float));
    float *enlarged = (float *)malloc(out_values * sizeof(float));
    float *ea = (float *)malloc(out_values * sizeof(float));
    float *eb = (float *)malloc(out_values * sizeof(float));
    if (!hidden || !a || !b || !enlarged || !ea || !eb) {
        u2_fail(error, error_size, "out of memory running 2D upscaler");
        free(hidden); free(a); free(b); free(enlarged); free(ea); free(eb);
        return 0;
    }

    /* Normalize 24 channels, channel-major -> channels-last rows. */
    for (int c = 0; c < H3_UP2D_CHANNELS; c++) {
        const float *src = latent + (size_t)c * plane;
        for (size_t p = 0; p < plane; p++)
            hidden[p * H3_UP2D_CHANNELS + c] = (src[p] - kMean[c]) / kStd[c];
    }

    float emb[H3_UP2D_EMBED];
    float scale_h = (float)out_height / (float)height;
    float scale_w = (float)out_width / (float)width;
    scale_embedding(u, scale_h, scale_w, sharpness, emb);

    conv2d_3x3(&u->conv_in, hidden, a, frames, height, width);
    memcpy(hidden, a, values * sizeof(float));

    for (int i = 0; i < u->in_count; i++) {
        u2_resblock *block = &u->in_blocks[i];
        norm_silu_frame(&block->in_norm, hidden, a, frames, height, width, channels);
        conv2d_3x3(&block->in_conv, a, b, frames, height, width);
        norm_frame(&block->out_norm, b, a, frames, height, width, channels);
        float *emb_scale = (float *)malloc((size_t)channels * 2 * sizeof(float));
        if (!emb_scale) { u2_fail(error, error_size, "out of memory in emb");
            free(hidden); free(a); free(b); free(enlarged); free(ea); free(eb);
            return 0; }
        for (int c = 0; c < channels; c++) {
            float sum_s = block->emb.bias[c];
            float sum_t = block->emb.bias[channels + c];
            const float *ws = block->emb.weight + (size_t)c * block->emb.in;
            const float *wt = block->emb.weight + (size_t)(channels + c) * block->emb.in;
            /* emb_layers = Sequential(SiLU(), Linear(embed, 2*channels)). */
            for (int e = 0; e < block->emb.in; e++) {
                float act = silu(emb[e]);
                sum_s = fmaf(ws[e], act, sum_s);
                sum_t = fmaf(wt[e], act, sum_t);
            }
            emb_scale[c] = sum_s; emb_scale[channels + c] = sum_t;
        }
        modulate_silu_inplace(a, values, channels, emb_scale, emb_scale + channels);
        free(emb_scale);
        conv2d_3x3(&block->out_conv, a, b, frames, height, width);
        for (size_t v = 0; v < values; v++) hidden[v] += b[v];

        if (i % u->temporal_every == 0) {
            /* TemporalConv rearranges to (B*T,C,H,W) before its GroupNorm,
             * so statistics are PER FRAME (same scope as ResBlockEmb). */
            norm_silu_frame(&u->temporal[0].norm, hidden, a,
                            frames, height, width, channels);
            temporal_dw(&u->temporal[0], a, b, frames, height, width, channels);
            temporal_pw(&u->temporal[0], b, a, frames, height, width, channels);
            for (size_t v = 0; v < values; v++) hidden[v] += a[v];
        }
    }

    resize_bilinear(hidden, frames, height, width, channels,
                    out_height, out_width, enlarged);

    for (int i = 0; i < u->out_count; i++) {
        u2_resblock *block = &u->out_blocks[i];
        norm_silu_frame(&block->in_norm, enlarged, ea,
                        frames, out_height, out_width, channels);
        conv2d_3x3(&block->in_conv, ea, eb, frames, out_height, out_width);
        norm_frame(&block->out_norm, eb, ea, frames, out_height, out_width, channels);
        float *emb_scale = (float *)malloc((size_t)channels * 2 * sizeof(float));
        if (!emb_scale) { u2_fail(error, error_size, "out of memory in emb");
            free(hidden); free(a); free(b); free(enlarged); free(ea); free(eb);
            return 0; }
        for (int c = 0; c < channels; c++) {
            float sum_s = block->emb.bias[c];
            float sum_t = block->emb.bias[channels + c];
            const float *ws = block->emb.weight + (size_t)c * block->emb.in;
            const float *wt = block->emb.weight + (size_t)(channels + c) * block->emb.in;
            /* emb_layers = Sequential(SiLU(), Linear(embed, 2*channels)). */
            for (int e = 0; e < block->emb.in; e++) {
                float act = silu(emb[e]);
                sum_s = fmaf(ws[e], act, sum_s);
                sum_t = fmaf(wt[e], act, sum_t);
            }
            emb_scale[c] = sum_s; emb_scale[channels + c] = sum_t;
        }
        modulate_silu_inplace(ea, out_values, channels, emb_scale, emb_scale + channels);
        free(emb_scale);
        conv2d_3x3(&block->out_conv, ea, eb, frames, out_height, out_width);
        for (size_t v = 0; v < out_values; v++) enlarged[v] += eb[v];

        if (i % u->temporal_every == 0) {
            norm_silu_frame(&u->temporal[1].norm, enlarged, ea,
                            frames, out_height, out_width, channels);
            temporal_dw(&u->temporal[1], ea, eb, frames, out_height, out_width, channels);
            temporal_pw(&u->temporal[1], eb, ea, frames, out_height, out_width, channels);
            for (size_t v = 0; v < out_values; v++) enlarged[v] += ea[v];
        }
    }

    norm_silu_frame(&u->norm_out, enlarged, ea,
                    frames, out_height, out_width, channels);
    conv2d_3x3(&u->conv_out, ea, eb, frames, out_height, out_width);

    /* Denormalize back to channel-major. */
    for (int c = 0; c < H3_UP2D_CHANNELS; c++) {
        float *dst = output + (size_t)c * out_plane;
        for (size_t p = 0; p < out_plane; p++)
            dst[p] = eb[p * H3_UP2D_CHANNELS + c] * kStd[c] + kMean[c];
    }
    int ok = 1;
    for (size_t i = 0; i < out_values; i++)
        if (!isfinite(output[i])) { ok = 0; break; }
    if (!ok) u2_fail(error, error_size, "2D upscaler produced a non-finite value");

    free(hidden); free(a); free(b); free(enlarged); free(ea); free(eb);
    return ok;
}

/* ---- GPU path ---------------------------------------------------------- */

static int g2_pair_build(h3_gpu *gpu, const float *weights, size_t weight_count,
                         const float *bias, size_t bias_count, g2_pair *pair) {
    pair->weight = h3_gpu_tensor_from_f32(gpu, weights, weight_count);
    pair->bias = h3_gpu_tensor_from_f32(gpu, bias, bias_count);
    return pair->weight && pair->bias;
}

int h3_upscaler2d_set_gpu(h3_upscaler2d *u, h3_gpu *gpu,
                          char *error, size_t error_size) {
    if (!u) return 0;
    if (!gpu) { h3_upscaler2d_release_gpu(u); return 1; }
    if (u->gpu_ready && u->gpu == gpu) return 1;
    h3_upscaler2d_release_gpu(u);
    u->gpu = gpu;
    int channels = u->channels;
    /* Conv2d [out][in][3][3] is byte-identical to Conv3d [out][in][1][3][3];
     * the depth-1 axis adds no elements and MPS reads the flat array. */
    if (!g2_pair_build(gpu, u->conv_in.weight,
                       (size_t)u->conv_in.out * (size_t)u->conv_in.in * 9,
                       u->conv_in.bias, (size_t)u->conv_in.out, &u->g_conv_in) ||
        !g2_pair_build(gpu, u->conv_out.weight,
                       (size_t)u->conv_out.out * (size_t)u->conv_out.in * 9,
                       u->conv_out.bias, (size_t)u->conv_out.out, &u->g_conv_out) ||
        !g2_pair_build(gpu, u->norm_out.weight, (size_t)channels,
                       u->norm_out.bias, (size_t)channels, &u->g_norm_out)) {
        u2_fail(error, error_size, "cannot upload 2D upscaler weights");
        h3_upscaler2d_release_gpu(u); return 0;
    }
    u->g_in = (g2_block *)calloc((size_t)u->in_count, sizeof(g2_block));
    u->g_out = (g2_block *)calloc((size_t)u->out_count, sizeof(g2_block));
    if (!u->g_in || !u->g_out) {
        u2_fail(error, error_size, "out of memory uploading 2D blocks");
        h3_upscaler2d_release_gpu(u); return 0;
    }
    int ok = 1;
    for (int i = 0; ok && i < u->in_count; i++) {
        g2_block *to = &u->g_in[i]; u2_resblock *from = &u->in_blocks[i];
        ok = g2_pair_build(gpu, from->in_norm.weight, (size_t)channels,
                           from->in_norm.bias, (size_t)channels, &to->in_norm) &&
             g2_pair_build(gpu, from->out_norm.weight, (size_t)channels,
                           from->out_norm.bias, (size_t)channels, &to->out_norm) &&
             g2_pair_build(gpu, from->in_conv.weight,
                           (size_t)channels * (size_t)channels * 9,
                           from->in_conv.bias, (size_t)channels, &to->in_conv) &&
             g2_pair_build(gpu, from->out_conv.weight,
                           (size_t)channels * (size_t)channels * 9,
                           from->out_conv.bias, (size_t)channels, &to->out_conv);
    }
    for (int i = 0; ok && i < u->out_count; i++) {
        g2_block *to = &u->g_out[i]; u2_resblock *from = &u->out_blocks[i];
        ok = g2_pair_build(gpu, from->in_norm.weight, (size_t)channels,
                           from->in_norm.bias, (size_t)channels, &to->in_norm) &&
             g2_pair_build(gpu, from->out_norm.weight, (size_t)channels,
                           from->out_norm.bias, (size_t)channels, &to->out_norm) &&
             g2_pair_build(gpu, from->in_conv.weight,
                           (size_t)channels * (size_t)channels * 9,
                           from->in_conv.bias, (size_t)channels, &to->in_conv) &&
             g2_pair_build(gpu, from->out_conv.weight,
                           (size_t)channels * (size_t)channels * 9,
                           from->out_conv.bias, (size_t)channels, &to->out_conv);
    }
    for (int i = 0; ok && i < 2; i++) {
        u2_temporal *from = &u->temporal[i];
        g2_temporal *to = &u->g_temporal[i];
        to->kernel = from->kernel;
        ok = g2_pair_build(gpu, from->norm.weight, (size_t)channels,
                           from->norm.bias, (size_t)channels, &to->norm);
        if (!ok) break;
        to->dw_weight = h3_gpu_tensor_from_f32(
            gpu, from->dw_weight, (size_t)channels * (size_t)from->kernel);
        to->dw_bias = h3_gpu_tensor_from_f32(gpu, from->dw_bias, (size_t)channels);
        to->pw_weight = h3_gpu_tensor_from_f32(
            gpu, from->pw_weight, (size_t)channels * (size_t)channels);
        to->pw_bias = h3_gpu_tensor_from_f32(gpu, from->pw_bias, (size_t)channels);
        ok = to->dw_weight && to->dw_bias && to->pw_weight && to->pw_bias;
    }
    if (!ok) {
        u2_fail(error, error_size, "cannot upload 2D upscaler weights");
        h3_upscaler2d_release_gpu(u); return 0;
    }
    u->gpu_ready = 1;
    return 1;
}

int h3_upscaler2d_gpu_ready(const h3_upscaler2d *u) {
    return u && u->gpu_ready && u->gpu;
}

/* emb_layers: SiLU(emb) then Linear(embed -> 2*channels), yielding per-channel
 * scale and shift. Filled into host arrays, then uploaded as two tensors. */
static void block_scale_shift(const u2_resblock *block, const float *emb,
                              float *scale, float *shift) {
    int channels = block->emb.out / 2;
    for (int c = 0; c < channels; c++) {
        float sum_s = block->emb.bias[c];
        float sum_t = block->emb.bias[channels + c];
        const float *ws = block->emb.weight + (size_t)c * block->emb.in;
        const float *wt = block->emb.weight + (size_t)(channels + c) * block->emb.in;
        for (int e = 0; e < block->emb.in; e++) {
            float act = silu(emb[e]);
            sum_s = fmaf(ws[e], act, sum_s);
            sum_t = fmaf(wt[e], act, sum_t);
        }
        scale[c] = sum_s; shift[c] = sum_t;
    }
}

/* One ResBlockEmb pass on the GPU. `hidden` is updated in place. `scale_t` and
 * `shift_t` hold this block's emb modulation. All scratch tensors are reused. */
static int g2_run_block(h3_gpu *gpu, const g2_block *block,
                        h3_gpu_tensor *hidden, h3_gpu_tensor *next,
                        h3_gpu_tensor *norm, h3_gpu_tensor *mid,
                        uint32_t frames, uint32_t height, uint32_t width,
                        uint32_t channels) {
    size_t values = (size_t)frames * height * width * channels;
    /* in_layers: GroupNorm(per frame) + SiLU, then 3x3 conv. */
    if (!h3_gpu_vae_encoder_group_norm_silu_f32(
            gpu, norm, hidden, block->in_norm.weight, block->in_norm.bias,
            1, frames, height, width, channels, H3_UP2D_GROUPS, UP2_EPS) ||
        !h3_gpu_conv3d_padded_f32(
            gpu, mid, norm, block->in_conv.weight, block->in_conv.bias,
            1, frames, height, width, channels, channels,
            1, 3, 3, 0, 1, 1) ||
        /* out_norm: GroupNorm per frame, no SiLU. */
        !h3_gpu_up2d_group_norm_f32(
            gpu, norm, mid, block->out_norm.weight, block->out_norm.bias,
            frames, height, width, channels, H3_UP2D_GROUPS, UP2_EPS) ||
        /* modulate + SiLU, then 3x3 conv. */
        !h3_gpu_modulate_silu_f32(gpu, norm, block->scale, block->shift,
                                  (uint32_t)values, channels) ||
        !h3_gpu_conv3d_padded_f32(
            gpu, next, norm, block->out_conv.weight, block->out_conv.bias,
            1, frames, height, width, channels, channels,
            1, 3, 3, 0, 1, 1)) return 0;
    /* residual: hidden = hidden + next. */
    return h3_gpu_add_scaled_f32(gpu, hidden, hidden, next, 1.0f, 1.0f,
                                 (uint32_t)values);
}

static int g2_run_temporal(h3_gpu *gpu, const g2_temporal *temporal,
                           h3_gpu_tensor *hidden, h3_gpu_tensor *next,
                           h3_gpu_tensor *norm, h3_gpu_tensor *mid,
                           uint32_t frames, uint32_t height, uint32_t width,
                           uint32_t channels) {
    size_t values = (size_t)frames * height * width * channels;
    /* TemporalConv: GroupNorm(per frame) + SiLU, depthwise Conv1d(k),
     * pointwise 1x1x1 conv, residual add. */
    if (!h3_gpu_vae_encoder_group_norm_silu_f32(
            gpu, norm, hidden, temporal->norm.weight, temporal->norm.bias,
            1, frames, height, width, channels, H3_UP2D_GROUPS, UP2_EPS) ||
        !h3_gpu_depthwise_conv3d_temporal_f32(
            gpu, mid, norm, temporal->dw_weight, temporal->dw_bias,
            1, frames, height, width, channels, (uint32_t)temporal->kernel) ||
        !h3_gpu_conv3d_padded_f32(
            gpu, next, mid, temporal->pw_weight, temporal->pw_bias,
            1, frames, height, width, channels, channels,
            1, 1, 1, 0, 0, 0)) return 0;
    return h3_gpu_add_scaled_f32(gpu, hidden, hidden, next, 1.0f, 1.0f,
                                 (uint32_t)values);
}

int h3_upscaler2d_forward_gpu(h3_upscaler2d *u, const float *latent,
                              int frames, int height, int width,
                              int out_height, int out_width, int sharpness,
                              float *output, char *error, size_t error_size) {
    if (!h3_upscaler2d_gpu_ready(u))
        return h3_upscaler2d_forward(u, latent, frames, height, width,
                                     out_height, out_width, sharpness,
                                     output, error, error_size);
    if (!latent || !output || frames < 1 || height < 2 || width < 2 ||
        out_height < 2 || out_width < 2 || sharpness < 1 || sharpness > 6) {
        u2_fail(error, error_size, "2D upscaler input is malformed");
        return 0;
    }
    h3_gpu *gpu = u->gpu;
    uint32_t channels = (uint32_t)u->channels;
    size_t plane = (size_t)frames * height * width;
    size_t out_plane = (size_t)frames * out_height * out_width;
    size_t values = plane * channels;
    size_t out_values = out_plane * channels;

    /* Normalize the 24 channels into channels-last rows. */
    float *rows = (float *)malloc(plane * H3_UP2D_CHANNELS * sizeof(float));
    float *result = (float *)malloc(out_values * sizeof(float));
    if (!rows || !result) { free(rows); free(result);
        u2_fail(error, error_size, "out of memory running 2D upscaler GPU"); return 0; }
    for (int c = 0; c < H3_UP2D_CHANNELS; c++) {
        const float *src = latent + (size_t)c * plane;
        for (size_t p = 0; p < plane; p++)
            rows[p * H3_UP2D_CHANNELS + c] = (src[p] - kMean[c]) / kStd[c];
    }

    h3_gpu_tensor *input_rows = NULL, *hidden = NULL, *next = NULL;
    h3_gpu_tensor *norm = NULL, *mid = NULL, *enlarged = NULL;
    h3_gpu_tensor *out_norm = NULL, *out_mid = NULL;
    input_rows = h3_gpu_tensor_from_f32(gpu, rows, plane * H3_UP2D_CHANNELS);
    hidden = h3_gpu_tensor_new_f32(gpu, values);
    /* Out blocks run at the full (enlarged) canvas, so scratch must cover
     * whichever of the two grids is larger. */
    next = h3_gpu_tensor_new_f32(gpu, out_values);
    norm = h3_gpu_tensor_new_f32(gpu, out_values);
    mid = h3_gpu_tensor_new_f32(gpu, out_values);
    enlarged = h3_gpu_tensor_new_f32(gpu, out_values);
    out_norm = h3_gpu_tensor_new_f32(gpu, out_values);
    out_mid = h3_gpu_tensor_new_f32(gpu, out_values);
    int ok = input_rows && hidden && next && norm && mid && enlarged &&
             out_norm && out_mid;
    if (!ok) u2_fail(error, error_size, "out of memory running 2D upscaler GPU");

    /* Scale embedding — computed on the host (tiny), shared by all blocks. */
    float emb[H3_UP2D_EMBED];
    scale_embedding(u, (float)out_height / (float)height,
                    (float)out_width / (float)width, sharpness, emb);
    float *scale_host = (float *)malloc((size_t)channels * sizeof(float));
    float *shift_host = (float *)malloc((size_t)channels * sizeof(float));
    if (!scale_host || !shift_host) ok = 0;

    /* Precompute every block's emb modulation into its OWN tensor before the
     * command buffer opens. Writing a shared tensor between encoded dispatches
     * would alias all blocks to the last value (raw memcpy, no barrier). */
    if (ok) {
        for (int i = 0; i < u->in_count; i++) {
            block_scale_shift(&u->in_blocks[i], emb, scale_host, shift_host);
            u->g_in[i].scale = h3_gpu_tensor_from_f32(gpu, scale_host, channels);
            u->g_in[i].shift = h3_gpu_tensor_from_f32(gpu, shift_host, channels);
            ok = u->g_in[i].scale && u->g_in[i].shift;
            if (!ok) break;
        }
    }
    if (ok) {
        for (int i = 0; i < u->out_count; i++) {
            block_scale_shift(&u->out_blocks[i], emb, scale_host, shift_host);
            u->g_out[i].scale = h3_gpu_tensor_from_f32(gpu, scale_host, channels);
            u->g_out[i].shift = h3_gpu_tensor_from_f32(gpu, shift_host, channels);
            ok = u->g_out[i].scale && u->g_out[i].shift;
            if (!ok) break;
        }
    }
    if (!ok) u2_fail(error, error_size, "out of memory allocating emb modulation");

    if (ok) ok = h3_gpu_begin(gpu);
    if (ok)
        ok = h3_gpu_conv3d_padded_f32(
            gpu, hidden, input_rows, u->g_conv_in.weight, u->g_conv_in.bias,
            1, (uint32_t)frames, (uint32_t)height, (uint32_t)width,
            H3_UP2D_CHANNELS, channels, 1, 3, 3, 0, 1, 1);
    /* In blocks. */
    for (int i = 0; ok && i < u->in_count; i++) {
        ok = g2_run_block(gpu, &u->g_in[i], hidden, next, norm, mid,
                          (uint32_t)frames, (uint32_t)height, (uint32_t)width, channels);
        if (ok && i % u->temporal_every == 0)
            ok = g2_run_temporal(gpu, &u->g_temporal[0], hidden, next, norm, mid,
                                 (uint32_t)frames, (uint32_t)height,
                                 (uint32_t)width, channels);
    }
    /* Arbitrary-ratio bilinear resize to the delivery latent grid. */
    if (ok)
        ok = h3_gpu_resize_bilinear_ex_f32(
            gpu, enlarged, hidden, (uint32_t)frames, (uint32_t)height,
            (uint32_t)width, (uint32_t)out_height, (uint32_t)out_width, channels);

    /* Out blocks. */
    for (int i = 0; ok && i < u->out_count; i++) {
        ok = g2_run_block(gpu, &u->g_out[i], enlarged, next, norm, mid,
                          (uint32_t)frames, (uint32_t)out_height, (uint32_t)out_width, channels);
        if (ok && i % u->temporal_every == 0)
            ok = g2_run_temporal(gpu, &u->g_temporal[1], enlarged, next, norm, mid,
                                 (uint32_t)frames, (uint32_t)out_height,
                                 (uint32_t)out_width, channels);
    }
    /* norm_out + SiLU, then 3x3 conv_out. */
    if (ok)
        ok = h3_gpu_vae_encoder_group_norm_silu_f32(
            gpu, out_norm, enlarged, u->g_norm_out.weight, u->g_norm_out.bias,
            1, (uint32_t)frames, (uint32_t)out_height, (uint32_t)out_width,
            channels, H3_UP2D_GROUPS, UP2_EPS);
    if (ok)
        ok = h3_gpu_conv3d_padded_f32(
            gpu, out_mid, out_norm, u->g_conv_out.weight, u->g_conv_out.bias,
            1, (uint32_t)frames, (uint32_t)out_height, (uint32_t)out_width,
            channels, H3_UP2D_CHANNELS, 1, 3, 3, 0, 1, 1);
    if (ok) ok = h3_gpu_submit(gpu);
    if (!ok) u2_failf(error, error_size, "2D upscaler GPU pass failed: %s",
                      h3_gpu_error(gpu));
    if (ok) ok = h3_gpu_tensor_read_f32(out_mid, result, out_values);
    if (ok) {
        for (int c = 0; c < H3_UP2D_CHANNELS; c++) {
            float *dst = output + (size_t)c * out_plane;
            for (size_t q = 0; q < out_plane; q++) {
                float value = result[q * H3_UP2D_CHANNELS + c] * kStd[c] + kMean[c];
                if (!isfinite(value)) { ok = 0;
                    u2_fail(error, error_size, "2D upscaler produced a non-finite value");
                    break; }
                dst[q] = value;
            }
            if (!ok) break;
        }
    }
    for (int i = 0; i < u->in_count; i++) {
        g2_release_tensor(&u->g_in[i].scale);
        g2_release_tensor(&u->g_in[i].shift);
    }
    for (int i = 0; i < u->out_count; i++) {
        g2_release_tensor(&u->g_out[i].scale);
        g2_release_tensor(&u->g_out[i].shift);
    }
    g2_release_tensor(&input_rows); g2_release_tensor(&hidden);
    g2_release_tensor(&next); g2_release_tensor(&norm);
    g2_release_tensor(&mid); g2_release_tensor(&enlarged);
    g2_release_tensor(&out_norm); g2_release_tensor(&out_mid);
    free(rows); free(result); free(scale_host); free(shift_host);
    return ok;
}
