#include "h3.h"
#include "h3_cli.h"
#include "h3_serve.h"
#include "h3_host.h"
#include "h3_terminal.h"

#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <zlib.h>

static void usage(const char *program) {
    fprintf(stderr,
        "Usage: %s -d MODEL_DIR [options]              # interactive\n"
        "       %s -d MODEL_DIR -p PROMPT [-o OUTPUT] [options]\n"
        "       %s -d MODEL_DIR --info\n\n"
        "Options:\n"
        "  -d, --model-dir PATH   MiniMax-H3 local directory\n"
        "  -p, --prompt TEXT      Raw H3 prompt\n"
        "  -o, --output PATH      Output MP4, or PNG with --still (default:\n"
        "                         outputs/h3.mp4 / outputs/h3.png)\n"
        "      --still            Write one still image instead of a video.\n"
        "                         --frames 1 switches to single-latent-frame\n"
        "                         image mode; raises the 768p ceiling to a\n"
        "                         2K canvas automatically\n"
        "      --width N          Output width (default: 864)\n"
        "      --height N         Output height (default: 480)\n"
        "      --render-width N   Lower internal model width (optional)\n"
        "      --render-height N  Lower internal model height (optional)\n"
        "      --frames N         Requested frames (default: 56)\n"
        "      --seconds N        Requested duration at 24 fps (instead of --frames)\n"
        "      --steps N          Denoising passes (default: 20)\n"
        "      --sampler NAME     Denoise solver: euler (default), ab2, heun,\n"
        "                         or renoise (stochastic, GPU sampler)\n"
        "      --shift N          Video flow sigma shift (default: 12; try 16 with fewer steps)\n"
        "      --video-shift N    Same as --shift\n"
        "      --audio-shift N    Audio flow sigma shift (default: 3)\n"
        "      --knots LIST       Explicit timestep grid, e.g.\n"
        "                         1000,750,500,250,100,40,0 (steps+1 values)\n"
        "      --dump-latent PATH Save the joint latent after denoising (pass 1)\n"
        "      --init-latent PATH Refine a saved latent (pass 2); the dump must\n"
        "                         already match this run's latent grid (upscale\n"
        "                         externally), and pair with a --knots grid\n"
        "                         starting below 1000\n"
        "      --oversize         Allow a canvas beyond the released 768p ceiling\n"
        "      --audio-frozen     Force frozen audio (pass 2 does this by default)\n"
        "      --audio-unfrozen   Opt out of the pass-2 default and redenoise audio\n"
        "      --reuse N          Denoiser reuse: 1 close, 2 fast, 3 aggressive\n"
        "      --layers N         DiT blocks 35..50: 50 exact, 45 fast, 40\n"
        "                         aggressive; below 50 the output differs and a\n"
        "                         warning is printed\n"
        "      --core-reuse N     Core refresh: 1 exact, 4 fast, 6 aggressive\n"
        "      --token-reduction  Pair video tokens in middle DiT blocks\n"
        "      --ssd-streaming    Stream original BF16 DiT layers from SSD\n"
        "      --use-int8-row-fc2 Faster one-scale int8 FC2 (M5)\n"
        "      --vae-bf16         Decode the video VAE in BF16 (default; ~3x faster)\n"
        "      --vae-f32          Decode the video VAE in F32 (bit-identical reference)\n"
        "      --use-reference-rope  Disable native 256 RoPE adaptation\n"
        "      --use-slower-bf16-mlp  Force close-reference BF16/MPS MLP\n"
        "      --use-slower-bf16-qkv  Force close-reference BF16 QKV\n"
        "      --use-slower-bf16-attention-output  Force BF16 attention output\n"
        "      --use-slower-row-major-attention-output  Restore SDPA transpose\n"
        "      --use-slower-unfused-int8-inputs  Keep standalone quantizers\n"
        "      --use-slower-unfused-qkv-rope  Keep separate Q/K norm/RoPE\n"
        "      --use-slower-scalar-qkv-rms  Force scalar Q/K RMS loads\n"
        "      --use-slower-uncached-int8-scales  Reread projection scales\n"
        "      --use-slower-dynamic-fc1-k  Use runtime-bound FC1 K loop\n"
        "      --use-slower-grouped-quantizer  Force 256-thread FC2 quantizer\n"
        "  -h, --help             Show this help\n",
        program, program, program);
    fprintf(stderr,
        "      --seed N           Random seed (default: 42)\n"
        "      --lora PATH        Style-LoRA safetensors checkpoint\n"
        "      --lora-scale N     LoRA strength multiplier (default: 1)\n"
        "      --adaln-lora PATH  AdaLN-only LoRA (for example Open-H3 Sharp curves)\n"
        "      --adaln-lora-scale N  AdaLN LoRA strength (default: 1)\n"
        "      --adaln-curve-model PATH  Pruned safetensors supplying adaln_t_table\n"
        "                         and narrow AdaLN projections\n"
        "      --lora-steps N     Denoising steps used with the LoRA\n"
        "      --lora-shift N     Video flow shift used with the LoRA\n"
        "      --first-frame PATH First-frame conditioning image\n"
        "      --last-frame PATH  Last-frame conditioning image\n"
        "      --ref-image PATH    Append an ordered Ref2VA image; repeat the\n"
        "                         flag to condition on several images\n"
        "      --ref-image-size S  Image sizing: match (default) or max\n"
        "      --ref-strength N    Reference influence 0-2 (default 1.0);\n"
        "                         scales reference tokens' value in attention\n"
        "      --ref-weight N:V   Override reference N (1-based) strength;\n"
        "                         V=-1 uses the global --ref-strength\n"
        "      --cond-aug N        Condition determinism 0-1 (default 0.999);\n"
        "                         noise mixed into keyframe/reference conditions\n"
        "      --ref-video PATH    Append video, including embedded audio\n"
        "      --ref-silent-video PATH  Append video without its audio\n"
        "      --ref-video-audio VIDEO AUDIO  Append video + soundtrack\n"
        "      --ref-audio PATH    Append an ordered standalone audio clip\n"
        "      --frames-dir PATH  Write generated frames as PPM files\n");
    fprintf(stderr,
        "      --superres MODE    Optional super resolution after the main video:\n"
        "                         off (default) or hq4 (VideoToolbox 4x, macOS 26+)\n"
        "      --superres-output PATH  HQ 4x master MP4 path (default: <stem>_hq4x.mp4)\n"
        "      --superres-final PATH  HQ 2x delivery MP4 path (default: <stem>_hq2x.mp4;\n"
        "                         master down 2x at CRF 18)\n"
        "      --superres-crf N   CRF for the HQ 4x master only (default: 10;\n"
        "                         the main output stays 18)\n"
        "      --superres-pix-fmt FMT  HQ 4x MP4 pixel format: yuv420p (default),\n"
        "                         yuv444p or yuv444p10le (10-bit delivery master;\n"
        "                         x264 CRF shifts with depth, pair with crf 4-6)\n"
        "      --show             Display a frame after every denoising step (M5)\n"
        "      --zoom N           Terminal image zoom (default: 2 for Retina)\n"
        "      --profile          Print per-phase Metal timing and allocation data\n"
        "      --info             Inspect model/device without mapping weights\n"
        "      --draft-steps N    Run the first N steps on a draft canvas,\n"
        "                         enlarge the latent with --latent-upscaler and\n"
        "                         finish at full size in the same run (one pass)\n"
        "      --latent-upscaler PATH  Latent upscaler safetensors (draft steps);\n"
        "                         2D checkpoint also supports fractional lift\n"
        "      --draft-width W --draft-height H\n"
        "                         Draft canvas in pixels (multiple of 32);\n"
        "                         omit for the default half-size canvas (2x lift)\n"
        "      --draft-sharpness N  2D resizer tier 1..6 (default: 1);\n"
        "                         1 is softest/most faithful, 6 is sharpest\n"
        "      --attention NAME   DiT self-attention: dense (default) or sol\n"
        "      --sparse-start N   Start sparse attention at denoise step N\n"
        "                         (0-based); first N steps stay dense (default: 0)\n"
        "      --sparse-tau N     Sol-Attn routing threshold in standard\n"
        "                         deviations of the pooled scores, 0.5..4\n"
        "                         (default: 1.3; higher is sparser)\n"
        "      --sparse-topk R    Spark-style fixed-budget Top-K routing:\n"
        "                         fraction of key tiles routed per row, 0..1\n"
        "                         (0 disables, 0.1 is the Spark default)\n"
        "      --sparse-mass M    Tail log-mass for unrouted tiles: tile\n"
        "                         (log|B|, default) or entropy (within-tile\n"
        "                         log-sum-exp at the pooled key)\n"
        "      --sparse-reblock   Rebuild the query and key/value tile layouts\n"
        "                         every block and step (Spark quality layout)\n"
        "      --sparse-tail-query  Score the pooled tail for every real query;\n"
        "                         lowers Reblock attention error, adds work\n"
        "      --sparse-topk-blocks N  Fixed score-driven tile budget per row;\n"
        "                         0 keeps --sparse-topk's ratio budget\n"
        "      --sparse-output-head-major  Compatibility flag; sparse output now\n"
        "                         automatically matches the int8 projection layout\n"
        "      --native-mp4       Encode MP4 with VideoToolbox instead of ffmpeg\n"
        "Serve mode:\n"
        "  %s serve -d MODEL_DIR [--port N] [--idle-unload SECONDS]\n"
        "                         Keep the model resident and answer HTTP jobs\n"
        "  -h, --help             Show this help\n",
        program);
}

/* Derive the default super-resolved output names: "S02.mp4" ->
 * "S02_hq4x.mp4" (master) and "S02_hq2x.mp4" (delivery derivative).
 * Only the extension after the last path separator is treated as an extension. */
static int derive_superres_output(const char *path, const char *suffix,
                                  char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    const char *dot = strrchr(path, '.');
    size_t cut = strlen(path);
    if (dot && (!slash || dot > slash)) cut = (size_t)(dot - path);
    int n = snprintf(out, cap, "%.*s%s%s", (int)cut, path, suffix, path + cut);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int parse_int(const char *value, const char *label) {
    char *end = NULL;
    errno = 0;
    long parsed = strtol(value, &end, 10);
    if (errno || !end || *end || parsed < 0 || parsed > INT32_MAX) {
        fprintf(stderr, "h3: invalid %s: %s\n", label, value);
        exit(2);
    }
    return (int)parsed;
}

static int frames_from_seconds(const char *value) {
    char *end = NULL;
    errno = 0;
    double seconds = strtod(value, &end);
    double frames = seconds * (double)H3_FPS;
    if (errno || !end || *end || !isfinite(seconds) || seconds <= 0.0 ||
        !isfinite(frames) || frames > (double)INT32_MAX) {
        fprintf(stderr, "h3: invalid seconds: %s\n", value);
        exit(2);
    }
    long long rounded = llround(frames);
    if (rounded < 1 || rounded > INT32_MAX) {
        fprintf(stderr, "h3: invalid seconds: %s\n", value);
        exit(2);
    }
    return (int)rounded;
}

static float parse_scale(const char *value, const char *label) {
    char *end = NULL;
    errno = 0;
    double parsed = strtod(value, &end);
    if (errno || !end || *end || !isfinite(parsed) || parsed <= 0.0 ||
        parsed > 8.0) {
        fprintf(stderr, "h3: invalid %s: %s\n", label, value);
        exit(2);
    }
    return (float)parsed;
}

/* LoRA shift: zero keeps the checkpoint recommendation, so the lower bound is
 * inclusive here (unlike the scale, which must be positive). */
static float parse_shift(const char *value, const char *label) {    char *end = NULL;
    errno = 0;
    double parsed = strtod(value, &end);
    if (errno || !end || *end || !isfinite(parsed) || parsed < 0.0 ||
        parsed > 100.0) {
        fprintf(stderr, "h3: invalid %s: %s\n", label, value);
        exit(2);
    }
    return (float)parsed;
}

/* A non-negative number for the knobs that are not fractions. The engine
 * bounds each one. */
static float parse_positive(const char *value, const char *label) {
    char *end = NULL;
    errno = 0;
    double parsed = strtod(value, &end);
    if (errno || !end || *end || !isfinite(parsed) || parsed < 0.0) {
        fprintf(stderr, "h3: invalid %s: %s\n", label, value);
        exit(2);
    }
    return (float)parsed;
}

/* Schedule shifts reach the engine through the environment, the same way the
 * sampler does; the bounds match the parser in h3.c. */
static int set_shift_env(const char *value, const char *name,
                         const char *variable) {
    char *end = NULL;
    float shift = strtof(value, &end);
    if (!end || *end || !(shift > 0.5f) || shift >= 100.0f) {
        fprintf(stderr, "h3: --%s must be in (0.5, 100)\n", name);
        return 0;
    }
    setenv(variable, value, 1);
    return 1;
}

/* The knot grid is matched against the final step count inside the engine;
 * the CLI only rejects a malformed list so a typo fails before any load. */
static int set_knots_env(const char *value) {
    static const char *bad = "h3: --knots must be comma-separated, strictly "
                             "descending timesteps in [0, 1000]\n";
    if (!value || !*value) {
        fprintf(stderr, "%s", bad);
        return 0;
    }
    const char *cursor = value;
    float previous = 1001.0f;
    int count = 0;
    while (*cursor) {
        char *end = NULL;
        double parsed = strtod(cursor, &end);
        while (*end == ' ') end++;
        if (end == cursor || !isfinite(parsed) || parsed < 0.0 ||
            parsed > 1000.0 || (float)parsed >= previous) {
            fprintf(stderr, "%s", bad);
            return 0;
        }
        previous = (float)parsed;
        count++;
        if (!*end) break;
        if (*end != ',') {
            fprintf(stderr, "%s", bad);
            return 0;
        }
        cursor = end + 1;
        while (*cursor == ' ') cursor++;
    }
    /* Two values is a legal single-step refinement grid; the engine matches
     * the count against the final step count. */
    if (count < 2) {
        fprintf(stderr, "%s", bad);
        return 0;
    }
    setenv("H3_SIGMA_KNOTS", value, 1);
    return 1;
}

static uint64_t parse_u64(const char *value, const char *label) {
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(value, &end, 10);
    if (errno || !end || *end) {
        fprintf(stderr, "h3: invalid %s: %s\n", label, value);
        exit(2);
    }
    return (uint64_t)parsed;
}

static h3_reference *append_reference(h3_reference references[12],
                                      size_t *count) {
    if (*count >= 12) {
        fprintf(stderr, "h3: Ref2VA supports at most 12 references\n");
        exit(2);
    }
    h3_reference *reference = &references[(*count)++];
    memset(reference, 0, sizeof(*reference));
    /* A negative weight means "use the global --ref-strength". Leaving this
     * at the memset zero would be read as an explicit strength of 0 by the
     * DiT, zeroing every reference's value rows unless --ref-weight was
     * passed for that reference. */
    reference->weight = -1.0f;
    return reference;
}

static double gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static void print_component(const char *label, const h3_component_info *item) {
    printf("  %-18s %2zu files  %4zu tensors  %7.3f GiB\n",
           label, item->files, item->tensors, gib(item->tensor_bytes));
}

static void print_info(const h3_ctx *ctx) {
    const h3_device_info *device = h3_device(ctx);
    const h3_model_info *model = h3_model(ctx);
    printf("h3-metal %s\n", H3_VERSION);
    printf("Device: %s (%s)\n", device->name, device->architecture);
    printf("  physical memory       %.1f GiB\n", gib(device->physical_memory));
    printf("  recommended GPU set   %.1f GiB\n", gib(device->recommended_working_set));
    printf("  max Metal buffer      %.1f GiB\n", gib(device->max_buffer_length));
    printf("  Apple GPU family      %d\n", device->apple_gpu_family);
    printf("  Metal 4               %s\n", device->metal4 ? "yes" : "no");
    printf("  unified memory        %s\n", device->unified_memory ? "yes" : "no");
    printf("Native checkpoint inventory (header-only):\n");
    print_component("Qwen3-VL encoder", &model->text_encoder);
    print_component("FL2VA DiT", &model->fl2va_transformer);
    print_component("Ref2VA DiT", &model->ref2va_transformer);
    print_component("video VAE", &model->video_vae);
    print_component("audio VAE", &model->audio_vae);
}

/* Minimal RGB8 PNG writer for --still: one IDAT, per-row filter byte 0.
 * zlib ships with macOS, so no new third-party dependency is needed. */
static void png_u32(unsigned char *p, uint32_t value) {
    p[0] = (unsigned char)(value >> 24);
    p[1] = (unsigned char)(value >> 16);
    p[2] = (unsigned char)(value >> 8);
    p[3] = (unsigned char)value;
}

static int png_chunk(FILE *file, const char type[4],
                     const unsigned char *data, uint32_t length) {
    unsigned char head[8];
    unsigned char tail[4];
    uLong crc;
    png_u32(head, length);
    memcpy(head + 4, type, 4);
    if (fwrite(head, 1, sizeof(head), file) != sizeof(head)) return 0;
    if (length && fwrite(data, 1, length, file) != length) return 0;
    crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, head + 4, (uInt)4);
    if (length) crc = crc32(crc, data, (uInt)length);
    png_u32(tail, (uint32_t)crc);
    return fwrite(tail, 1, sizeof(tail), file) == sizeof(tail);
}

static int write_still_png(const char *path, const uint8_t *rgb,
                           int width, int height, int stride) {
    static const unsigned char signature[8] =
        {137, 80, 78, 71, 13, 10, 26, 10};
    unsigned char ihdr[13];
    unsigned char *raw = NULL;
    unsigned char *compressed = NULL;
    FILE *file = NULL;
    uLongf bound = 0;
    size_t row;
    size_t raw_size;
    int ok = 0;
    if (!path || !rgb || width <= 0 || height <= 0 || stride < width * 3)
        return 0;
    row = (size_t)width * 3;
    raw_size = (size_t)height * (row + 1);
    if (raw_size > UINT32_MAX) return 0;
    raw = malloc(raw_size);
    bound = compressBound((uLong)raw_size);
    compressed = malloc((size_t)bound);
    if (!raw || !compressed) goto done;
    for (int y = 0; y < height; y++) {
        unsigned char *dst = raw + (size_t)y * (row + 1);
        dst[0] = 0;
        memcpy(dst + 1, rgb + (size_t)y * (size_t)stride, row);
    }
    if (compress2(compressed, &bound, raw, (uLong)raw_size,
                  Z_DEFAULT_COMPRESSION) != Z_OK) goto done;
    file = fopen(path, "wb");
    if (!file) goto done;
    if (fwrite(signature, 1, sizeof(signature), file) != sizeof(signature))
        goto done;
    png_u32(ihdr, (uint32_t)width);
    png_u32(ihdr + 4, (uint32_t)height);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    if (!png_chunk(file, "IHDR", ihdr, (uint32_t)sizeof(ihdr)) ||
        !png_chunk(file, "IDAT", compressed, (uint32_t)bound) ||
        !png_chunk(file, "IEND", NULL, 0)) goto done;
    ok = 1;
done:
    if (file && fclose(file) != 0) ok = 0;
    free(raw);
    free(compressed);
    return ok;
}

/* Reference-free still scoring. Twenty-two frames of one shot share the same
 * composition, so the sharpest well-exposed frame is a good proxy for "best"
 * without a reference: Laplacian variance measures fine detail, a contrast
 * term rejects flat frames, and an exposure guard rejects collapsed ones. */
static double still_frame_score(const uint8_t *rgb, int width, int height,
                                int stride, double *sharpness_out,
                                double *contrast_out, double *luma_out) {
    double sum = 0.0;
    double sum_sq = 0.0;
    double luma_sum = 0.0;
    double luma_sq = 0.0;
    size_t count = 0;
    double mean;
    double variance;
    double luma;
    double luma_variance;
    double contrast;
    double contrast_weight;
    double exposure_weight;
    if (!rgb || width < 3 || height < 3) return 0.0;
    for (int y = 1; y + 1 < height; y++) {
        const uint8_t *row0 = rgb + (size_t)(y - 1) * (size_t)stride;
        const uint8_t *row1 = rgb + (size_t)y * (size_t)stride;
        const uint8_t *row2 = rgb + (size_t)(y + 1) * (size_t)stride;
        for (int x = 1; x + 1 < width; x++) {
            size_t index = (size_t)x * 3 + 1;
            double center = (double)row1[index];
            double lap = (double)row0[index - 3] + (double)row0[index] +
                         (double)row0[index + 3] + (double)row1[index - 3] +
                         (double)row1[index + 3] + (double)row2[index - 3] +
                         (double)row2[index] + (double)row2[index + 3] -
                         8.0 * center;
            sum += lap;
            sum_sq += lap * lap;
            luma_sum += center;
            luma_sq += center * center;
            count++;
        }
    }
    if (!count) return 0.0;
    mean = sum / (double)count;
    variance = sum_sq / (double)count - mean * mean;
    if (variance < 0.0) variance = 0.0;
    luma = luma_sum / (double)count;
    luma_variance = luma_sq / (double)count - luma * luma;
    contrast = luma_variance > 0.0 ? sqrt(luma_variance) : 0.0;
    contrast_weight = contrast / 48.0;
    if (contrast_weight < 0.5) contrast_weight = 0.5;
    if (contrast_weight > 1.5) contrast_weight = 1.5;
    exposure_weight = 1.0 - fabs(luma - 128.0) / 128.0 * 0.5;
    if (exposure_weight < 0.5) exposure_weight = 0.5;
    if (sharpness_out) *sharpness_out = variance;
    if (contrast_out) *contrast_out = contrast;
    if (luma_out) *luma_out = luma;
    return variance * contrast_weight * exposure_weight;
}

static int derive_still_output(const char *path, char *out, size_t cap) {
    size_t length;
    int written;
    if (!path || !*path) return -1;
    length = strlen(path);
    if (length >= 4 && !strcasecmp(path + length - 4, ".mp4"))
        written = snprintf(out, cap, "%.*s.png", (int)(length - 4), path);
    else
        written = snprintf(out, cap, "%s", path);
    return written > 0 && (size_t)written < cap ? 0 : -1;
}

typedef struct {
    char phase[64];
    int active;
    int completed;
    int total;
    h3_terminal_protocol terminal;
    int display_failed;
    const char *frames_dir;
    int frame_write_failed;
    const char *still_path;
    int still_failed;
    int still_frames;
    uint8_t *best_rgb;
    int best_width;
    int best_height;
    double best_score;
    double best_sharpness;
    double best_contrast;
    double best_luma;
    int best_index;
} cli_state;

static int cli_progress(const char *phase, int completed, int total,
                        void *opaque) {
    cli_state *state = opaque;
    if (!strcmp(state->phase, phase) && state->completed == completed &&
        state->total == total) return 0;
    if (strcmp(state->phase, phase)) {
        if (state->active) fputc('\n', stderr);
        snprintf(state->phase, sizeof(state->phase), "%s", phase);
    }
    state->completed = completed;
    state->total = total;
    state->active = completed < total;
    fprintf(stderr, "\r%-25s %4d/%-4d", phase, completed, total);
    if (!state->active) fputc('\n', stderr);
    fflush(stderr);
    return 0;
}

static int cli_frame(const h3_frame *frame, void *opaque) {
    cli_state *state = opaque;
    int preview = frame->denoise_step >= 0;
    if (!preview && state->still_path && !state->still_failed) {
        double sharpness = 0.0;
        double contrast = 0.0;
        double luma = 0.0;
        double score = still_frame_score(frame->rgb, frame->width,
                                         frame->height, frame->stride,
                                         &sharpness, &contrast, &luma);
        state->still_frames++;
        if (!state->best_rgb || score > state->best_score) {
            size_t row = (size_t)frame->width * 3;
            uint8_t *copy = malloc(row * (size_t)frame->height);
            if (!copy) {
                fprintf(stderr, "h3: out of memory keeping still frame %d\n",
                        frame->frame_index);
                state->still_failed = 1;
            } else {
                for (int y = 0; y < frame->height; y++)
                    memcpy(copy + (size_t)y * row,
                           frame->rgb + (size_t)y * (size_t)frame->stride,
                           row);
                free(state->best_rgb);
                state->best_rgb = copy;
                state->best_width = frame->width;
                state->best_height = frame->height;
                state->best_score = score;
                state->best_sharpness = sharpness;
                state->best_contrast = contrast;
                state->best_luma = luma;
                state->best_index = frame->frame_index;
            }
        }
    }
    if (state->still_failed) return 1;
    if (!preview && state->frames_dir && !state->frame_write_failed) {
        char path[1024];
        int length = snprintf(path, sizeof(path), "%s/frame-%04d.ppm",
                              state->frames_dir, frame->frame_index);
        FILE *output = length > 0 && (size_t)length < sizeof(path) ?
            fopen(path, "wb") : NULL;
        if (!output ||
            fprintf(output, "P6\n%d %d\n255\n", frame->width,
                    frame->height) < 0) {
            fprintf(stderr, "h3: cannot write frame %d to %s\n",
                    frame->frame_index, state->frames_dir);
            if (output) fclose(output);
            state->frame_write_failed = 1;
        } else {
            size_t row_bytes = (size_t)frame->width * 3;
            for (int row = 0; row < frame->height; row++) {
                if (fwrite(frame->rgb + (size_t)row * frame->stride, 1,
                           row_bytes, output) != row_bytes) {
                    state->frame_write_failed = 1;
                    break;
                }
            }
            if (fclose(output) != 0) state->frame_write_failed = 1;
            if (state->frame_write_failed)
                fprintf(stderr, "h3: incomplete frame %d in %s\n",
                        frame->frame_index, state->frames_dir);
        }
    }
    if (state->frame_write_failed) return 1;
    if (state->display_failed || state->terminal == H3_TERM_NONE) return 0;
    if (state->active) {
        fputc('\n', stderr);
        state->active = 0;
    }
    if (preview)
        fprintf(stderr,
                "h3: denoise preview %d/%d, video frame %d/%d via %s\n",
                frame->denoise_step + 1, frame->denoise_steps,
                frame->frame_index + 1, frame->frame_count,
                h3_terminal_protocol_name(state->terminal));
    else
        fprintf(stderr, "h3: frame %d/%d via %s\n", frame->frame_index + 1,
                frame->frame_count,
                h3_terminal_protocol_name(state->terminal));
    char error[256];
    if (!h3_terminal_display_rgb24(state->terminal, frame->rgb,
                                   frame->width, frame->height, frame->stride,
                                   error, sizeof(error))) {
        fprintf(stderr, "h3: terminal display disabled: %s\n", error);
        state->display_failed = 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    enum { OPT_WIDTH = 1000, OPT_HEIGHT, OPT_RENDER_WIDTH, OPT_RENDER_HEIGHT,
           OPT_FRAMES, OPT_SECONDS, OPT_STEPS, OPT_SAMPLER, OPT_SHIFT,
           OPT_VIDEO_SHIFT, OPT_AUDIO_SHIFT, OPT_KNOTS,
           OPT_DUMP_LATENT, OPT_INIT_LATENT,
           OPT_OVERSIZE, OPT_AUDIO_FROZEN, OPT_AUDIO_UNFROZEN,
           OPT_REUSE,
           OPT_LAYERS,
           OPT_CORE_REUSE,
           OPT_TOKEN_REDUCTION,
           OPT_SSD_STREAMING,
           OPT_USE_INT8_ROW_FC2,
           OPT_VAE_BF16,
           OPT_VAE_F32,
           OPT_USE_REFERENCE_ROPE,
           OPT_USE_SLOWER_BF16_MLP,
           OPT_USE_SLOWER_BF16_QKV,
           OPT_USE_SLOWER_BF16_ATTENTION_OUTPUT,
           OPT_USE_SLOWER_ROW_MAJOR_ATTENTION_OUTPUT,
           OPT_USE_SLOWER_UNFUSED_INT8_INPUTS,
           OPT_USE_SLOWER_UNFUSED_QKV_ROPE,
           OPT_USE_SLOWER_SCALAR_QKV_RMS,
           OPT_USE_SLOWER_UNCACHED_INT8_SCALES,
           OPT_USE_SLOWER_DYNAMIC_FC1_K,
           OPT_USE_SLOWER_GROUPED_QUANTIZER,
           OPT_SEED,
           OPT_LORA, OPT_LORA_SCALE, OPT_LORA_STEPS, OPT_LORA_SHIFT,
           OPT_ADALN_LORA, OPT_ADALN_LORA_SCALE, OPT_ADALN_CURVE_MODEL,
           OPT_FIRST, OPT_LAST, OPT_REF_IMAGE, OPT_REF_IMAGE_SIZE,
           OPT_REF_STRENGTH, OPT_REF_WEIGHT, OPT_COND_AUG,
           OPT_REF_VIDEO, OPT_REF_SILENT_VIDEO, OPT_REF_VIDEO_AUDIO,
           OPT_REF_AUDIO, OPT_FRAMES_DIR, OPT_SHOW, OPT_ZOOM, OPT_STILL,
           OPT_SUPERRES, OPT_SUPERRES_OUTPUT, OPT_SUPERRES_CRF,
           OPT_SUPERRES_PIX_FMT, OPT_SUPERRES_FINAL,
           OPT_DRAFT_STEPS, OPT_LATENT_UPSCALER, OPT_DRAFT_WIDTH, OPT_DRAFT_HEIGHT,
           OPT_DRAFT_SHARPNESS, OPT_ATTENTION,
           OPT_SPARSE_START, OPT_SPARSE_TAU, OPT_SPARSE_TOPK, OPT_SPARSE_MASS,
           OPT_SPARSE_REBLOCK, OPT_SPARSE_TAIL_QUERY, OPT_SPARSE_TOPK_BLOCKS,
           OPT_SPARSE_OUTPUT_HEAD_MAJOR, OPT_NATIVE_MP4,
           OPT_PORT, OPT_IDLE_UNLOAD,
           OPT_PROFILE, OPT_INFO };
    static const struct option options[] = {
        {"model-dir", required_argument, NULL, 'd'},
        {"prompt", required_argument, NULL, 'p'},
        {"output", required_argument, NULL, 'o'},
        {"still", no_argument, NULL, OPT_STILL},
        {"width", required_argument, NULL, OPT_WIDTH},
        {"height", required_argument, NULL, OPT_HEIGHT},
        {"render-width", required_argument, NULL, OPT_RENDER_WIDTH},
        {"render-height", required_argument, NULL, OPT_RENDER_HEIGHT},
        {"frames", required_argument, NULL, OPT_FRAMES},
        {"seconds", required_argument, NULL, OPT_SECONDS},
        {"steps", required_argument, NULL, OPT_STEPS},
        {"sampler", required_argument, NULL, OPT_SAMPLER},
        {"shift", required_argument, NULL, OPT_SHIFT},
        {"video-shift", required_argument, NULL, OPT_VIDEO_SHIFT},
        {"audio-shift", required_argument, NULL, OPT_AUDIO_SHIFT},
        {"knots", required_argument, NULL, OPT_KNOTS},
        {"dump-latent", required_argument, NULL, OPT_DUMP_LATENT},
        {"init-latent", required_argument, NULL, OPT_INIT_LATENT},
        {"oversize", no_argument, NULL, OPT_OVERSIZE},
        {"audio-frozen", no_argument, NULL, OPT_AUDIO_FROZEN},
        {"audio-unfrozen", no_argument, NULL, OPT_AUDIO_UNFROZEN},
        {"reuse", required_argument, NULL, OPT_REUSE},
        {"layers", required_argument, NULL, OPT_LAYERS},
        {"core-reuse", required_argument, NULL, OPT_CORE_REUSE},
        {"token-reduction", no_argument, NULL, OPT_TOKEN_REDUCTION},
        {"ssd-streaming", no_argument, NULL, OPT_SSD_STREAMING},
        {"use-int8-row-fc2", no_argument, NULL, OPT_USE_INT8_ROW_FC2},
        {"vae-bf16", no_argument, NULL, OPT_VAE_BF16},
        {"vae-f32", no_argument, NULL, OPT_VAE_F32},
        {"use-reference-rope", no_argument, NULL, OPT_USE_REFERENCE_ROPE},
        {"use-slower-bf16-mlp", no_argument, NULL,
         OPT_USE_SLOWER_BF16_MLP},
        {"use-slower-bf16-qkv", no_argument, NULL,
         OPT_USE_SLOWER_BF16_QKV},
        {"use-slower-bf16-attention-output", no_argument, NULL,
         OPT_USE_SLOWER_BF16_ATTENTION_OUTPUT},
        {"use-slower-row-major-attention-output", no_argument, NULL,
         OPT_USE_SLOWER_ROW_MAJOR_ATTENTION_OUTPUT},
        {"use-slower-unfused-int8-inputs", no_argument, NULL,
         OPT_USE_SLOWER_UNFUSED_INT8_INPUTS},
        {"use-slower-unfused-qkv-rope", no_argument, NULL,
         OPT_USE_SLOWER_UNFUSED_QKV_ROPE},
        {"use-slower-scalar-qkv-rms", no_argument, NULL,
         OPT_USE_SLOWER_SCALAR_QKV_RMS},
        {"use-slower-uncached-int8-scales", no_argument, NULL,
         OPT_USE_SLOWER_UNCACHED_INT8_SCALES},
        {"use-slower-dynamic-fc1-k", no_argument, NULL,
         OPT_USE_SLOWER_DYNAMIC_FC1_K},
        {"use-slower-grouped-quantizer", no_argument, NULL,
         OPT_USE_SLOWER_GROUPED_QUANTIZER},
        {"seed", required_argument, NULL, OPT_SEED},
        {"lora", required_argument, NULL, OPT_LORA},
        {"lora-scale", required_argument, NULL, OPT_LORA_SCALE},
        {"adaln-lora", required_argument, NULL, OPT_ADALN_LORA},
        {"adaln-lora-scale", required_argument, NULL, OPT_ADALN_LORA_SCALE},
        {"adaln-curve-model", required_argument, NULL, OPT_ADALN_CURVE_MODEL},
        {"lora-steps", required_argument, NULL, OPT_LORA_STEPS},
        {"lora-shift", required_argument, NULL, OPT_LORA_SHIFT},
        {"first-frame", required_argument, NULL, OPT_FIRST},
        {"last-frame", required_argument, NULL, OPT_LAST},
        {"ref-image", required_argument, NULL, OPT_REF_IMAGE},
        {"ref-image-size", required_argument, NULL, OPT_REF_IMAGE_SIZE},
        {"ref-strength", required_argument, NULL, OPT_REF_STRENGTH},
        {"ref-weight", required_argument, NULL, OPT_REF_WEIGHT},
        {"cond-aug", required_argument, NULL, OPT_COND_AUG},
        {"ref-video", required_argument, NULL, OPT_REF_VIDEO},
        {"ref-silent-video", required_argument, NULL, OPT_REF_SILENT_VIDEO},
        {"ref-video-audio", required_argument, NULL, OPT_REF_VIDEO_AUDIO},
        {"ref-audio", required_argument, NULL, OPT_REF_AUDIO},
        {"frames-dir", required_argument, NULL, OPT_FRAMES_DIR},
        {"superres", required_argument, NULL, OPT_SUPERRES},
        {"superres-output", required_argument, NULL, OPT_SUPERRES_OUTPUT},
        {"superres-crf", required_argument, NULL, OPT_SUPERRES_CRF},
        {"superres-pix-fmt", required_argument, NULL, OPT_SUPERRES_PIX_FMT},
        {"superres-final", required_argument, NULL, OPT_SUPERRES_FINAL},
        {"show", no_argument, NULL, OPT_SHOW},
        {"zoom", required_argument, NULL, OPT_ZOOM},
        {"draft-steps", required_argument, NULL, OPT_DRAFT_STEPS},
        {"latent-upscaler", required_argument, NULL, OPT_LATENT_UPSCALER},
        {"draft-width", required_argument, NULL, OPT_DRAFT_WIDTH},
        {"draft-height", required_argument, NULL, OPT_DRAFT_HEIGHT},
        {"draft-sharpness", required_argument, NULL, OPT_DRAFT_SHARPNESS},
        {"attention", required_argument, NULL, OPT_ATTENTION},
        {"sparse-start", required_argument, NULL, OPT_SPARSE_START},
        {"sparse-tau", required_argument, NULL, OPT_SPARSE_TAU},
        {"sparse-topk", required_argument, NULL, OPT_SPARSE_TOPK},
        {"sparse-mass", required_argument, NULL, OPT_SPARSE_MASS},
        {"sparse-reblock", no_argument, NULL, OPT_SPARSE_REBLOCK},
        {"sparse-tail-query", no_argument, NULL, OPT_SPARSE_TAIL_QUERY},
        {"sparse-topk-blocks", required_argument, NULL, OPT_SPARSE_TOPK_BLOCKS},
        {"sparse-output-head-major", no_argument, NULL,
         OPT_SPARSE_OUTPUT_HEAD_MAJOR},
        {"native-mp4", no_argument, NULL, OPT_NATIVE_MP4},
        {"port", required_argument, NULL, OPT_PORT},
        {"idle-unload", required_argument, NULL, OPT_IDLE_UNLOAD},
        {"profile", no_argument, NULL, OPT_PROFILE},
        {"info", no_argument, NULL, OPT_INFO},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0}
    };
    const char *model_dir = NULL;
    const char *prompt = NULL;
    const char *output = "outputs/h3.mp4";
    h3_params params = H3_PARAMS_DEFAULT;
    h3_reference references[12];
    size_t reference_count = 0;
    cli_state cli = {0};
    cli.completed = -1;
    cli.total = -1;
    cli.terminal = H3_TERM_NONE;
    int show = 0;
    int profile = 0;
    int info = 0;
    int frames_given = 0;
    int seconds_given = 0;
    int seed_given = 0;
    int width_given = 0;
    int height_given = 0;
    int still = 0;
    int output_given = 0;
    int port = 8718;
    int idle_unload = 300;
    const char *still_output = NULL;
    char still_path_buf[4096];
    int option;
    /* `h3 serve ...`: everything after the subcommand is serve's own option
     * set, so getopt sees the same flags with the subcommand stripped. */
    int serving = argc > 1 && !strcmp(argv[1], "serve");
    if (serving) {
        argv += 1;
        argc -= 1;
    }
    while ((option = getopt_long(argc, argv, "d:p:o:h", options, NULL)) != -1) {
        switch (option) {
            case 'd': model_dir = optarg; break;
            case 'p': prompt = optarg; break;
            case 'o': output = optarg; output_given = 1; break;
            case 'h': usage(argv[0]); return 0;
            case OPT_WIDTH:
                params.width = parse_int(optarg, "width");
                width_given = 1;
                break;
            case OPT_HEIGHT:
                params.height = parse_int(optarg, "height");
                height_given = 1;
                break;
            case OPT_RENDER_WIDTH:
                params.render_width = parse_int(optarg, "render width");
                break;
            case OPT_RENDER_HEIGHT:
                params.render_height = parse_int(optarg, "render height");
                break;
            case OPT_FRAMES:
                params.frames = parse_int(optarg, "frames");
                frames_given = 1;
                break;
            case OPT_SECONDS:
                params.frames = frames_from_seconds(optarg);
                seconds_given = 1;
                break;
            case OPT_STEPS:
                params.steps = parse_int(optarg, "steps");
                /* An explicit step count wins over the LoRA recommendation. */
                params.lora_steps = -1;
                break;
            case OPT_SAMPLER:
                if (strcmp(optarg, "euler") && strcmp(optarg, "ab2") &&
                    strcmp(optarg, "heun") && strcmp(optarg, "renoise")) {
                    fprintf(stderr,
                            "h3: --sampler must be euler, ab2, heun or renoise\n");
                    return 2;
                }
                setenv("H3_SAMPLER", optarg, 1);
                break;
            case OPT_SHIFT:
                if (!set_shift_env(optarg, "shift", "H3_SIGMA_SHIFT"))
                    return 2;
                break;
            case OPT_VIDEO_SHIFT:
                if (!set_shift_env(optarg, "video-shift", "H3_SIGMA_SHIFT"))
                    return 2;
                break;
            case OPT_KNOTS:
                if (!set_knots_env(optarg)) return 2;
                break;
            case OPT_DUMP_LATENT:
                params.dump_latent = optarg;
                break;
            case OPT_INIT_LATENT:
                params.init_latent = optarg;
                break;
            case OPT_OVERSIZE:
                /* Opt into a canvas beyond the released 768p ceiling: up to
                 * four times its pixel count, which covers 1080p and 2K. */
                setenv("H3_CANVAS_LIMIT", "4128768", 1);
                break;
            case OPT_AUDIO_FROZEN:
                setenv("H3_AUDIO_FROZEN", "1", 1);
                break;
            case OPT_AUDIO_UNFROZEN:
                setenv("H3_AUDIO_FROZEN", "0", 1);
                break;
            case OPT_AUDIO_SHIFT:
                if (!set_shift_env(optarg, "audio-shift", "H3_AUDIO_SHIFT"))
                    return 2;
                break;
            case OPT_REUSE:
                params.denoise_reuse = parse_int(optarg, "reuse");
                break;
            case OPT_LAYERS:
                params.dit_layers = parse_int(optarg, "layers");
                break;
            case OPT_CORE_REUSE:
                params.core_reuse = parse_int(optarg, "core reuse");
                break;
            case OPT_TOKEN_REDUCTION: params.token_reduction = 1; break;
            case OPT_SSD_STREAMING: params.ssd_streaming = 1; break;
            case OPT_USE_INT8_ROW_FC2:
                params.use_int8_row_fc2 = 1;
                break;
            case OPT_VAE_BF16:
                setenv("H3_VAE_COMPUTE_MODE", "bf16", 1);
                break;
            case OPT_VAE_F32:
                setenv("H3_VAE_COMPUTE_MODE", "f32", 1);
                break;
            case OPT_USE_REFERENCE_ROPE:
                params.use_reference_rope = 1;
                break;
            case OPT_USE_SLOWER_BF16_MLP:
                params.use_slower_bf16_mlp = 1;
                break;
            case OPT_USE_SLOWER_BF16_QKV:
                params.use_slower_bf16_qkv = 1;
                break;
            case OPT_USE_SLOWER_BF16_ATTENTION_OUTPUT:
                params.use_slower_bf16_attention_output = 1;
                break;
            case OPT_USE_SLOWER_ROW_MAJOR_ATTENTION_OUTPUT:
                params.use_slower_row_major_attention_output = 1;
                break;
            case OPT_USE_SLOWER_UNFUSED_INT8_INPUTS:
                params.use_slower_unfused_int8_inputs = 1;
                break;
            case OPT_USE_SLOWER_UNFUSED_QKV_ROPE:
                params.use_slower_unfused_qkv_rope = 1;
                break;
            case OPT_USE_SLOWER_SCALAR_QKV_RMS:
                params.use_slower_scalar_qkv_rms = 1;
                break;
            case OPT_USE_SLOWER_UNCACHED_INT8_SCALES:
                params.use_slower_uncached_int8_scales = 1;
                break;
            case OPT_USE_SLOWER_DYNAMIC_FC1_K:
                params.use_slower_dynamic_fc1_k = 1;
                break;
            case OPT_USE_SLOWER_GROUPED_QUANTIZER:
                params.use_slower_grouped_quantizer = 1;
                break;
            case OPT_SEED:
                params.seed = parse_u64(optarg, "seed");
                seed_given = 1;
                break;
            case OPT_LORA:
                params.lora_path = optarg;
                break;
            case OPT_LORA_SCALE:
                params.lora_scale = parse_scale(optarg, "lora scale");
                break;
            case OPT_ADALN_LORA:
                params.adaln_lora_path = optarg;
                break;
            case OPT_ADALN_LORA_SCALE:
                params.adaln_lora_scale = parse_scale(optarg, "adaln lora scale");
                break;
            case OPT_ADALN_CURVE_MODEL:
                params.adaln_curve_path = optarg;
                break;
            case OPT_LORA_STEPS: {
                int steps = parse_int(optarg, "lora steps");
                if (steps < 2) {
                    fprintf(stderr, "h3: --lora-steps must be at least 2\n");
                    return 2;
                }
                params.lora_steps = steps;
                break;
            }
            case OPT_LORA_SHIFT:
                params.lora_shift = parse_shift(optarg, "lora shift");
                break;
            case OPT_FIRST: params.first_frame = optarg; break;
            case OPT_LAST: params.last_frame = optarg; break;
            case OPT_REF_IMAGE: {
                h3_reference *reference = append_reference(
                    references, &reference_count);
                reference->kind = H3_REFERENCE_IMAGE;
                reference->path = optarg;
                break;
            }
            case OPT_REF_WEIGHT: {
                char *colon = strchr(optarg, ':');
                if (!colon) {
                    fprintf(stderr, "h3: --ref-weight wants N:V\n");
                    return 2;
                }
                *colon = '\0';
                char *index_end = NULL;
                long n = strtol(optarg, &index_end, 10);
                if (*index_end || index_end == optarg || n < 1 || n > 12) {
                    fprintf(stderr, "h3: --ref-weight wants N=1..12, V=-1 or 0..2\n");
                    return 2;
                }
                char *value_end = NULL;
                double value = strtod(colon + 1, &value_end);
                if (*value_end || value_end == colon + 1 ||
                    !isfinite(value) || value < -1.0 || value > 2.0) {
                    fprintf(stderr, "h3: --ref-weight wants N=1..12, V=-1 or 0..2\n");
                    return 2;
                }
                if ((size_t)n > reference_count) {
                    fprintf(stderr, "h3: reference %ld not added yet\n", n);
                    return 2;
                }
                references[n - 1].weight = (float)value;
                break;
            }
            case OPT_REF_IMAGE_SIZE:
                if (!strcmp(optarg, "match"))
                    params.reference_image_size = H3_REFERENCE_IMAGE_MATCH;
                else if (!strcmp(optarg, "max"))
                    params.reference_image_size = H3_REFERENCE_IMAGE_MAX;
                else {
                    fprintf(stderr,
                        "h3: --ref-image-size must be match or max\n");
                    return 2;
                }
                break;
            case OPT_REF_STRENGTH: {
                char *end = NULL;
                errno = 0;
                double parsed = strtod(optarg, &end);
                if (errno || !end || *end || !isfinite(parsed) ||
                    parsed < 0.0 || parsed > 2.0) {
                    fprintf(stderr,
                        "h3: --ref-strength must be in [0, 2]\n");
                    return 2;
                }
                params.ref_strength = (float)parsed;
                break;
            }
            case OPT_COND_AUG: {
                char *end = NULL;
                errno = 0;
                double parsed = strtod(optarg, &end);
                if (errno || !end || *end || !isfinite(parsed) ||
                    parsed < 0.0 || parsed > 1.0) {
                    fprintf(stderr,
                        "h3: --cond-aug must be in [0, 1]\n");
                    return 2;
                }
                params.cond_aug = (float)parsed;
                break;
            }
            case OPT_REF_VIDEO: {
                h3_reference *reference = append_reference(
                    references, &reference_count);
                reference->kind = H3_REFERENCE_VIDEO;
                reference->path = optarg;
                reference->include_embedded_audio = 1;
                break;
            }
            case OPT_REF_SILENT_VIDEO: {
                h3_reference *reference = append_reference(
                    references, &reference_count);
                reference->kind = H3_REFERENCE_VIDEO;
                reference->path = optarg;
                reference->include_embedded_audio = 0;
                break;
            }
            case OPT_REF_VIDEO_AUDIO: {
                if (optind >= argc) {
                    fprintf(stderr,
                        "h3: --ref-video-audio requires VIDEO and AUDIO\n");
                    return 2;
                }
                h3_reference *reference = append_reference(
                    references, &reference_count);
                reference->kind = H3_REFERENCE_VIDEO_AUDIO;
                reference->path = optarg;
                reference->audio_path = argv[optind++];
                break;
            }
            case OPT_REF_AUDIO: {
                h3_reference *reference = append_reference(
                    references, &reference_count);
                reference->kind = H3_REFERENCE_AUDIO;
                reference->path = optarg;
                break;
            }
            case OPT_FRAMES_DIR: cli.frames_dir = optarg; break;
            case OPT_SUPERRES:
                if (!strcmp(optarg, "off")) {
                    params.superres_mode = H3_SUPERRES_OFF;
                } else if (!strcmp(optarg, "hq4")) {
                    params.superres_mode = H3_SUPERRES_HQ4;
                } else {
                    fprintf(stderr, "h3: --superres must be off or hq4\n");
                    return 2;
                }
                break;
            case OPT_SUPERRES_OUTPUT: params.superres_output = optarg; break;
            case OPT_SUPERRES_CRF: {
                int crf = parse_int(optarg, "superres crf");
                if (crf > 51) {
                    fprintf(stderr, "h3: --superres-crf must be 0..51\n");
                    return 2;
                }
                params.superres_crf = crf;
                break;
            }
            case OPT_SUPERRES_PIX_FMT:
                if (strcmp(optarg, "yuv420p") && strcmp(optarg, "yuv444p") &&
                    strcmp(optarg, "yuv444p10le")) {
                    fprintf(stderr,
                            "h3: --superres-pix-fmt must be yuv420p, yuv444p "
                            "or yuv444p10le\n");
                    return 2;
                }
                params.superres_pix_fmt = optarg;
                break;
            case OPT_SUPERRES_FINAL: params.superres_final = optarg; break;
            case OPT_SHOW: show = 1; break;
            case OPT_STILL: still = 1; break;
            case OPT_ZOOM:
                if (!h3_terminal_set_zoom(parse_int(optarg, "zoom"))) {
                    fprintf(stderr, "h3: --zoom must be at least 1\n");
                    return 2;
                }
                break;
            case OPT_PROFILE: profile = 1; break;
            case OPT_INFO: info = 1; break;
            case OPT_DRAFT_STEPS:
                params.draft_steps = parse_int(optarg, "draft steps");
                break;
            case OPT_LATENT_UPSCALER:
                params.latent_upscaler_path = optarg;
                break;
            case OPT_DRAFT_WIDTH:
                params.draft_width = parse_int(optarg, "draft width");
                break;
            case OPT_DRAFT_HEIGHT:
                params.draft_height = parse_int(optarg, "draft height");
                break;
            case OPT_DRAFT_SHARPNESS:
                params.draft_sharpness = parse_int(optarg, "draft sharpness");
                break;
            case OPT_ATTENTION:
                if (!strcmp(optarg, "dense")) {
                    params.sparse_attention = 0;
                } else if (!strcmp(optarg, "sol")) {
                    params.sparse_attention = 1;
                } else {
                    fprintf(stderr, "h3: --attention must be dense or sol\n");
                    return 2;
                }
                break;
            case OPT_SPARSE_START:
                params.sparse_start = parse_int(optarg, "sparse start");
                break;
            case OPT_SPARSE_TAU:
                params.sparse_tau = parse_positive(optarg, "sparse tau");
                break;
            case OPT_SPARSE_TOPK:
                params.sparse_topk = parse_positive(optarg, "sparse topk");
                break;
            case OPT_SPARSE_MASS:
                if (!strcmp(optarg, "entropy"))
                    params.sparse_mass = 1;
                else if (!strcmp(optarg, "tile"))
                    params.sparse_mass = 0;
                else {
                    fprintf(stderr, "h3: --sparse-mass takes tile or entropy\n");
                    return 2;
                }
                break;
            case OPT_SPARSE_REBLOCK:
                params.sparse_reblock = 1;
                break;
            case OPT_SPARSE_TAIL_QUERY:
                params.sparse_tail_query = 1;
                break;
            case OPT_SPARSE_TOPK_BLOCKS:
                params.sparse_topk_blocks = (uint32_t)parse_int(
                    optarg, "sparse topk blocks");
                break;
            case OPT_SPARSE_OUTPUT_HEAD_MAJOR:
                params.sparse_output_head_major = 1;
                break;
            case OPT_NATIVE_MP4:
                setenv("H3_NATIVE_MP4", "1", 1);
                break;
            case OPT_PORT:
                port = parse_int(optarg, "port");
                break;
            case OPT_IDLE_UNLOAD:
                idle_unload = parse_int(optarg, "idle unload");
                break;
            default: usage(argv[0]); return 2;
        }
    }
    if (!model_dir) {
        usage(argv[0]);
        return 2;
    }
    if (serving) {
        if (prompt) {
            fprintf(stderr,
                    "h3: serve mode takes jobs over HTTP, not -p/--prompt\n");
            return 2;
        }
        return h3_serve_run(model_dir, port, idle_unload);
    }
    if (frames_given && seconds_given) {
        fprintf(stderr, "h3: --seconds and --frames are mutually exclusive\n");
        return 2;
    }
    if (still) {
        if (!prompt) {
            fprintf(stderr,
                    "h3: --still needs -p/--prompt; interactive mode still "
                    "writes videos\n");
            return 2;
        }
        if (seconds_given) {
            fprintf(stderr,
                    "h3: --still and --seconds are mutually exclusive\n");
            return 2;
        }
        if (params.superres_mode == H3_SUPERRES_HQ4) {
            fprintf(stderr,
                    "h3: --still cannot be combined with --superres hq4\n");
            return 2;
        }
        /* A still runs the full 22-frame chunk and keeps the best frame, so
         * the defaults are 22 frames on a square 1024 canvas. --frames 1
         * instead asks for the single-latent-frame image mode. */
        if (frames_given && params.frames == 1) params.image = 1;
        else if (!frames_given) params.frames = 22;
        if (!width_given && !height_given) {
            params.width = 1024;
            params.height = 1024;
        }
        /* One image, not a video: the released 768p ceiling does not apply.
         * Four times its pixel budget covers 1080p and 2K canvases. */
        setenv("H3_CANVAS_LIMIT", "4128768", 1);
        if (derive_still_output(output_given ? output : "outputs/h3.png",
                                still_path_buf,
                                sizeof(still_path_buf)) != 0) {
            fprintf(stderr, "h3: still output path is empty or too long\n");
            return 2;
        }
        still_output = still_path_buf;
        params.still = 1;
        params.output_path = "";
        cli.still_path = still_output;
        /* One image in, one image out: the 22 decoded frames stay in memory and
         * only the selected one is encoded, so --frames-dir is ignored here
         * rather than leaving 22 PPM intermediates behind. */
        if (cli.frames_dir) {
            fprintf(stderr,
                    "h3: --still writes only the selected frame; "
                    "--frames-dir ignored\n");
            cli.frames_dir = NULL;
        }
        if (params.image)
            fprintf(stderr, "h3: image %dx%d, single latent frame -> %s\n",
                    params.width, params.height, still_output);
        else
            fprintf(stderr,
                    "h3: still %dx%d, best of %d frames -> %s\n",
                    params.width, params.height,
                    h3_align_frame_count(params.frames), still_output);
    }
    char superres_default_path[4096];
    char superres_final_path[4096];
    if (params.superres_mode == H3_SUPERRES_HQ4) {
        /* Fail before the expensive generation when macOS / ML model are not
         * ready; otherwise the main video would be done before we notice. */
        char sr_err[512];
        if (h3_superres_hq4_preflight(params.width, params.height,
                                      sr_err, sizeof(sr_err)) != 0) {
            fprintf(stderr, "h3: --superres hq4 unavailable: %s\n", sr_err);
            return 2;
        }
        if (!params.superres_output) {
            if (derive_superres_output(output, "_hq4x", superres_default_path,
                                       sizeof(superres_default_path)) != 0) {
                fprintf(stderr,
                        "h3: super-resolution output path too long\n");
                return 2;
            }
            params.superres_output = superres_default_path;
        }
        if (!params.superres_final) {
            if (derive_superres_output(output, "_hq2x", superres_final_path,
                                       sizeof(superres_final_path)) != 0) {
                fprintf(stderr,
                        "h3: super-resolution final path too long\n");
                return 2;
            }
            params.superres_final = superres_final_path;
        }
        fprintf(stderr, "h3: HQ 4x master: %s (%dx%d -> %dx%d, CRF %d)\n",
                params.superres_output, params.width, params.height,
                params.width * H3_SUPERRES_HQ4_SCALE,
                params.height * H3_SUPERRES_HQ4_SCALE, params.superres_crf);
        fprintf(stderr, "h3: HQ 2x final: %s (down 2x, CRF 18)\n",
                params.superres_final);
    } else if (params.superres_output || params.superres_final ||
               params.superres_crf != 10 || params.superres_pix_fmt) {
        fprintf(stderr,
                "h3: warning: --superres-output/--superres-final/"
                "--superres-crf/--superres-pix-fmt ignored "
                "without --superres hq4\n");
    }
    if (prompt && params.steps >= 2 && params.steps <= 7 &&
        params.denoise_reuse > 1) {
        fprintf(stderr,
            "h3: warning: --reuse with only %d denoising steps leaves very "
            "few fresh model evaluations\n", params.steps);
    }
    params.references = references;
    params.reference_count = reference_count;
    if (cli.frames_dir && mkdir(cli.frames_dir, 0755) != 0 &&
        errno != EEXIST) {
        fprintf(stderr, "h3: cannot create frames directory %s: %s\n",
                cli.frames_dir, strerror(errno));
        return 1;
    }
    if (profile) setenv("H3_PROFILE", "1", 1);
    h3_ctx *ctx = h3_load_dir(model_dir);
    if (!ctx) {
        fprintf(stderr, "h3: %s\n", h3_last_error(NULL));
        return 1;
    }
    if (info) print_info(ctx);
    if (prompt) {
        params.output_path = still ? "" : output;
        params.on_progress = cli_progress;
        params.callback_opaque = &cli;
        if (cli.frames_dir || still) params.on_frame = cli_frame;
        if (show) {
            cli.terminal = h3_terminal_detect();
            if (cli.terminal == H3_TERM_NONE) {
                fprintf(stderr, "h3: warning: --show needs Kitty, Ghostty, "
                        "iTerm2, WezTerm, or Konsole\n");
            } else {
                fprintf(stderr, "h3: graphical output uses %s\n",
                        h3_terminal_protocol_name(cli.terminal));
                params.on_frame = cli_frame;
                if (!still) params.preview_denoise = 1;
            }
        }
        /* The conditioning cache is always on now: a single generation cannot
         * reuse anything in-process, but it can and should read the encoder
         * outputs a previous run persisted, and it fills them for the next. */
        h3_cache_set_enabled(ctx, 1);
        h3_result *result = h3_generate(ctx, prompt, &params);
        if (!result) {
            if (cli.active) fputc('\n', stderr);
            fprintf(stderr, "h3: %s\n", h3_last_error(ctx));
            free(cli.best_rgb);
            h3_free(ctx);
            return 1;
        }
        h3_result_free(result);
        if (still) {
            int wrote = cli.best_rgb &&
                write_still_png(still_output, cli.best_rgb, cli.best_width,
                                cli.best_height, cli.best_width * 3);
            if (!wrote) {
                fprintf(stderr, "h3: cannot write still image %s\n",
                        still_output);
                free(cli.best_rgb);
                h3_free(ctx);
                return 1;
            }
            fprintf(stderr,
                    "h3: wrote still %s (frame %d of %d, sharpness %.1f, "
                    "contrast %.1f, luma %.1f)\n",
                    still_output, cli.best_index, cli.still_frames,
                    cli.best_sharpness, cli.best_contrast, cli.best_luma);
            free(cli.best_rgb);
            cli.best_rgb = NULL;
        } else if (output && *output) {
            fprintf(stderr, "h3: wrote %s\n", output);
        }
        if (params.superres_mode == H3_SUPERRES_HQ4 &&
            params.superres_output)
            fprintf(stderr, "h3: wrote HQ 4x %s\n", params.superres_output);
        if (params.superres_mode == H3_SUPERRES_HQ4 &&
            params.superres_final)
            fprintf(stderr, "h3: wrote HQ 2x %s\n", params.superres_final);
        if (cli.frames_dir)
            fprintf(stderr, "h3: wrote frames to %s\n", cli.frames_dir);
    } else if (!info) {
        int cli_status = h3_cli_run(ctx, model_dir, &params, show, seed_given);
        h3_free(ctx);
        return cli_status;
    }
    h3_free(ctx);
    return 0;
}
