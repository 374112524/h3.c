#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_cache.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_ffmpeg.h"
#include "h3_mux.h"
#include "h3_superres.h"
#include "h3_upscaler.h"
#include "h3_upscaler2d.h"
#include "h3_metal.h"
#include "h3_multimodal.h"
#include "h3_safetensors.h"
#include "h3_text_encoder.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include "h3_vision_encoder.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static char h3_global_error[512];

/* Wall-clock stage marks for H3_PROFILE. The GPU profile labels only cover
 * work that goes through a Metal context, which hides the second prepare a
 * draft run needs and the latent upscaler's own context. These marks time the
 * phases the run is actually split into. */
static double h3_stage_now(void) {
    struct timespec stamp;
    clock_gettime(CLOCK_MONOTONIC, &stamp);
    return (double)stamp.tv_sec + (double)stamp.tv_nsec * 1e-9;
}

static void h3_stage_mark(double *last, const char *name) {
    if (!getenv("H3_PROFILE")) return;
    double now = h3_stage_now();
    fprintf(stderr, "h3: stage %-24s %7.3fs\n", name, now - *last);
    *last = now;
}

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_key;

static void h3_conditioning_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    free(ctx->conditioning_key);
    free(ctx->conditioning_values);
    free(ctx->conditioning_tags);
    free(ctx->conditioning_video_rows);
    free(ctx->conditioning_audio_rows);
    free(ctx->conditioning_references);
    ctx->conditioning_key = NULL;
    ctx->conditioning_values = NULL;
    ctx->conditioning_tags = NULL;
    ctx->conditioning_video_rows = NULL;
    ctx->conditioning_audio_rows = NULL;
    ctx->conditioning_references = NULL;
    ctx->conditioning_tokens = 0;
    ctx->conditioning_width = 0;
    ctx->conditioning_video_elements = 0;
    ctx->conditioning_audio_elements = 0;
    ctx->conditioning_reference_count = 0;
    ctx->conditioning_present = 0;
    ctx->conditioning_keyframes = 0;
}

void h3_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
    free(ctx->dit_conditioning_key);
    ctx->dit_conditioning_key = NULL;
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
}

void h3_cache_set_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) h3_cache_clear(ctx);
    ctx->cache_enabled = enabled != 0;
}

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!ctx) return;
    if (ctx->conditioning_key) {
        info->embedding_entries = 1;
        info->embedding_bytes =
            ctx->conditioning_tokens * ctx->conditioning_width *
                sizeof(*ctx->conditioning_values) +
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags) +
            ctx->conditioning_video_elements *
                sizeof(*ctx->conditioning_video_rows) +
            ctx->conditioning_audio_elements *
                sizeof(*ctx->conditioning_audio_rows);
    }
    info->prepared_dit = ctx->dit != NULL;
    info->video_decoder = ctx->video_decoder != NULL;
}

static int h3_key_append(h3_key *key, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return 0;
    }
    size_t wanted = key->length + (size_t)needed + 1;
    if (wanted > key->capacity) {
        size_t capacity = key->capacity ? key->capacity : 256;
        while (capacity < wanted) {
            if (capacity > SIZE_MAX / 2) {
                va_end(arguments);
                return 0;
            }
            capacity *= 2;
        }
        char *grown = realloc(key->text, capacity);
        if (!grown) {
            va_end(arguments);
            return 0;
        }
        key->text = grown;
        key->capacity = capacity;
    }
    vsnprintf(key->text + key->length, key->capacity - key->length,
              format, arguments);
    va_end(arguments);
    key->length += (size_t)needed;
    return 1;
}

static int h3_key_file(h3_key *key, const char *role, const char *path) {
    if (!path) return h3_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    return h3_key_append(key, "|%s=%zu:%s:%lld:%lld:%ld", role, strlen(path),
                         path, (long long)status.st_size,
                         (long long)status.st_mtimespec.tv_sec,
                         status.st_mtimespec.tv_nsec);
}

/* Two passes carry the dialogue from the first pass's dump, so freezing the
 * audio is the default for every --init-latent run: re-denoising only drifts
 * the recorded line. The env var is an override, not the source of truth:
 * unset keeps the default (on for pass 2, off for pass 1); "0" explicitly
 * opts out and lets the tail re-denoise; any other non-empty value forces it
 * on (legacy form). Kept here so validation and schedule building cannot
 * disagree. */
static int h3_audio_is_frozen(const h3_params *params) {
    const char *text = getenv("H3_AUDIO_FROZEN");
    if (text && *text && !strcmp(text, "0")) return 0;
    if (text && *text) return 1;
    return params && params->init_latent && *params->init_latent;
}

/* Env knobs that change the DiT structure or the decoder plan are read once
 * per load, so they belong in the cache keys even though they never appear in
 * h3_params. Without them a cached DiT could be reused with a different
 * token-reduction range or tile plan.
 *
 * H3_AUDIO_FROZEN stays as its raw text here: unset/0/1 are three distinct
 * cache entries, and the resolved freeze state independently keys the AdaLN
 * schedule in h3_dit_schedule.c. Two-pass conditioning differs already, so
 * an unset env cannot collide between pass 1 (live) and pass 2 (frozen). */
static int h3_structure_key(h3_key *key) {
    const char *const names[] = {
        "H3_TOKEN_REDUCTION_BLOCKS", "H3_TOKEN_REDUCTION_SCALE",
        "H3_TOKEN_REDUCTION_EARLY", "H3_TOKEN_REDUCTION_ATTENTION_ONLY",
        "H3_TOKEN_REDUCTION_GROUP", "H3_TOKEN_REDUCTION_STEPS",
        "H3_ATTN_BCAST", "H3_STEP_CACHE", "H3_SKIP_CACHE",
        "H3_VAE_TILE_PIXELS", "H3_VAE_PIPELINE", "H3_DIT_COMMAND_BLOCKS",
        "H3_SIGMA_KNOTS", "H3_AUDIO_FROZEN"
    };
    for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); index++) {
        const char *value = getenv(names[index]);
        if (!h3_key_append(key, "|%s=%s", names[index],
                           value && *value ? value : "-")) return 0;
    }
    /* A custom grouping map changes the DiT source tables, so its identity
     * (path + size + mtime) must key the cache. */
    if (!h3_key_file(key, "trmap", getenv("H3_TOKEN_REDUCTION_MAP")))
        return 0;
    return 1;
}

static char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_key key = {0};
    int two_pass = (params->init_latent && *params->init_latent) ||
                   (params->dump_latent && *params->dump_latent);
    if (!h3_key_append(&key, "mode=%d|prompt=%zu:%s", ref2va,
                       strlen(prompt), prompt)) goto failed;
    /* A two-pass draft and its tail share one conditioning, so both must build
     * the same key through the full construction below. The reference media is
     * identified by file identity (not by the render canvas, which differs
     * between the two passes and is deliberately kept out of the media-canvas
     * field for images smaller than the target). Excluding the references from
     * this key used to let two unrelated drafts with different refs land on
     * the same cached conditioning, so the tail silently inherited another
     * run's text/vision/ref tokens. Both passes must name the same refs. */
    if (two_pass && !h3_key_append(&key, "|two-pass")) goto failed;
    if (!two_pass && !ref2va && !params->first_frame && !params->last_frame)
        return key.text;
    /* Size belongs in the key only through what the encoders actually consumed,
     * never through the canvas the run happens to target. A reference image is
     * resampled by h3_reference_image_canvas, which clamps the scale to 1.0
     * whenever the source is smaller than the target area, so the same refs at
     * 864x480 and 1344x768 produce byte-identical conditioning and one entry
     * serves both - which is exactly the two-pass tail that used to re-run the
     * text, vision and reference-VAE encoders for a second time. When the scale
     * really is below 1.0 the resolved media canvas differs, the entry misses,
     * and the conditioning is rebuilt: that is what makes carrying across
     * canvases exact rather than a bet on the packing-size check. */
    if (!h3_key_append(&key, "|frames=%d|image-size=%d", params->frames,
                       params->reference_image_size)) goto failed;
    /* A first/last frame is resampled to the render canvas itself, so for those
     * runs the canvas genuinely is part of what the encoder consumed. */
    /* A two-pass tail inherits the draft's conditioning, so canvas-derived
     * fields must not enter its key: the tail runs at another resolution and
     * would otherwise miss the draft's entry. File identities below still
     * distinguish different refs, which is what the old blanket exclusion
     * threw away. */
    if (!two_pass && (params->first_frame || params->last_frame) &&
        !h3_key_append(&key, "|keyframe-canvas=%dx%d", render_width,
                       render_height)) goto failed;
    if (!h3_key_file(&key, "first", params->first_frame) ||
        !h3_key_file(&key, "last", params->last_frame)) goto failed;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!h3_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_key_file(&key, "media", reference->path) ||
            !h3_key_file(&key, "audio", reference->audio_path)) goto failed;
        if (reference->kind == H3_REFERENCE_AUDIO || !reference->path) continue;
        int source_width = 0, source_height = 0;
        int media_width = 0, media_height = 0;
        char note[256];
        int image = reference->kind == H3_REFERENCE_IMAGE;
        int resolved =
            h3_ffprobe_visual_size(reference->path, &source_width,
                                   &source_height, note, sizeof(note)) &&
            (image ? h3_reference_image_canvas(
                         source_width, source_height, render_width,
                         render_height,
                         params->reference_image_size ==
                             H3_REFERENCE_IMAGE_MAX ? 2048 : 0,
                         &media_width, &media_height)
                   : h3_reference_video_canvas(source_width, source_height,
                                               &media_width, &media_height));
        if (two_pass) continue; /* ref file identity above is enough; the
                                 * media canvas is canvas-dependent */
        if (!resolved) {
            /* Media we cannot inspect is keyed on the canvas, the conservative
             * side: it costs a recompute, never a wrong reuse. */
            if (!h3_key_append(&key, "|media-canvas=%dx%d", render_width,
                               render_height)) goto failed;
            continue;
        }
        if (!h3_key_append(&key, "|media-canvas=%dx%d", media_width,
                           media_height)) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

/* The prepared DiT bakes in the sigma schedule and the sampler's buffers, so
 * both belong to the key: the schedule depends on the resolved flow shift
 * (checkpoint default, LoRA recommendation, or H3_SIGMA_SHIFT) and the sampler
 * decides which activation buffers h3_dit_load allocates. */
static char *h3_prepared_key(const char *conditioning, int ref2va,
                             const h3_params *params,
                             int render_width, int render_height,
                             int steps, float sigma_shift,
                             float audio_shift, const char *sampler) {
    h3_key key = {0};
    /* `conditioning` is passed as a placeholder built before the packed
     * condition rows exist, so it cannot describe the layout here. Derive the
     * conditioning shape from params instead: a cached transformer prepared for
     * an unconditional layout has no visual/audio condition tables and fails
     * prepare_maps() when a later request carries a keyframe or reference. */
    int visual_condition = params->reference_count || params->first_frame ||
                           params->last_frame;
    int audio_condition = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (reference->kind == H3_REFERENCE_AUDIO ||
            reference->kind == H3_REFERENCE_VIDEO_AUDIO ||
            reference->audio_path ||
            (reference->include_embedded_audio &&
             reference->kind == H3_REFERENCE_VIDEO))
            audio_condition = 1;
    }
    if (!h3_key_append(
            &key,
            "%s|model=%s|vis-cond=%d|aud-cond=%d|refs=%zu|anchors=%d%d|init=%d"
            "|shape=%dx%dx%d|steps=%d|layers=%d|reuse-core=%d|reduce=%d"
            "|row-fc2=%d|reference-rope=%d|ssd-streaming=%d|shift=%.6g/%.6g"
            "|sampler=%s|draft=%d@%dx%d|sparse=%d:%d:%.3f:%.3f|ref-str=%.6g"
            "|cond-aug=%.6g"
            "|slow=%d%d%d%d%d%d%d%d%d%d",
            conditioning, ref2va ? "ref2va" : "fl2va",
            visual_condition, audio_condition,
            params->reference_count, params->first_frame ? 1 : 0,
            params->last_frame ? 1 : 0,
            params->init_latent && *params->init_latent ? 1 : 0,
            render_width, render_height, params->frames,
            steps, params->dit_layers, params->core_reuse,
            params->token_reduction, params->use_int8_row_fc2,
            params->use_reference_rope,
            params->ssd_streaming, sigma_shift, audio_shift,
            sampler ? sampler : "euler",
            params->draft_steps, render_width / 2, render_height / 2,
            params->sparse_attention, params->sparse_start,
            (double)params->sparse_tau, (double)params->sparse_topk,
            (double)params->ref_strength,
            (double)params->cond_aug,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer)) {
        free(key.text);
        return NULL;
    }
    if (params->lora_path &&
        (!h3_key_file(&key, "lora", params->lora_path) ||
         !h3_key_append(&key, "|lora-scale=%.6g", params->lora_scale))) {
        free(key.text);
        return NULL;
    }
    if (params->adaln_lora_path &&
        (!h3_key_file(&key, "adaln-lora", params->adaln_lora_path) ||
         !h3_key_append(&key, "|adaln-lora-scale=%.6g",
                        params->adaln_lora_scale))) {
        free(key.text);
        return NULL;
    }
    if (params->adaln_curve_path &&
        !h3_key_file(&key, "adaln-curve", params->adaln_curve_path)) {
        free(key.text);
        return NULL;
    }
    if (!h3_structure_key(&key)) {
        free(key.text);
        return NULL;
    }
    return key.text;
}

static int h3_text_embedding_copy(h3_text_embedding *destination,
                                  const h3_text_embedding *source) {
    memset(destination, 0, sizeof(*destination));
    if (!source || !source->tokens || !source->width || !source->values ||
        source->tokens > SIZE_MAX / source->width) return 0;
    size_t elements = source->tokens * source->width;
    if (elements > SIZE_MAX / sizeof(*destination->values)) return 0;
    destination->values = malloc(elements * sizeof(*destination->values));
    if (source->tags)
        destination->tags = malloc(source->tokens * sizeof(*destination->tags));
    if (!destination->values || (source->tags && !destination->tags)) {
        h3_text_embedding_free(destination);
        return 0;
    }
    memcpy(destination->values, source->values,
           elements * sizeof(*destination->values));
    if (source->tags)
        memcpy(destination->tags, source->tags,
               source->tokens * sizeof(*destination->tags));
    destination->tokens = source->tokens;
    destination->width = source->width;
    destination->gpu_stats = source->gpu_stats;
    return 1;
}

static int h3_conditioning_cache_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned, int keyframe_flags) {
    h3_text_embedding copy;
    if (!h3_text_embedding_copy(&copy, text)) return 0;
    float *video_copy = NULL;
    float *audio_copy = NULL;
    h3_layout_ref *reference_copy = NULL;
    char *key_copy = strdup(key);
    if (video_elements) {
        video_copy = malloc(video_elements * sizeof(*video_copy));
        if (video_copy) memcpy(video_copy, video,
                               video_elements * sizeof(*video_copy));
    }
    if (audio_elements) {
        audio_copy = malloc(audio_elements * sizeof(*audio_copy));
        if (audio_copy) memcpy(audio_copy, audio,
                               audio_elements * sizeof(*audio_copy));
    }
    if (reference_count) {
        reference_copy = malloc(reference_count * sizeof(*reference_copy));
        if (reference_copy) memcpy(reference_copy, references,
                                   reference_count * sizeof(*reference_copy));
    }
    if (!key_copy || (video_elements && !video_copy) ||
        (audio_elements && !audio_copy) ||
        (reference_count && !reference_copy)) {
        free(key_copy); free(video_copy); free(audio_copy); free(reference_copy);
        h3_text_embedding_free(&copy);
        return 0;
    }
    h3_conditioning_cache_clear(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video_copy;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio_copy;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = reference_copy;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    ctx->conditioning_keyframes = keyframe_flags;
    return 1;
}

/* Publish one conditioning set as the current entry, taking ownership of the
 * three row buffers. Shared by the in-process store above and the disk restore
 * below so the two paths cannot drift apart. */
static int h3_conditioning_adopt(h3_ctx *ctx, char *key_copy,
                                 const h3_text_embedding *text, float *video,
                                 size_t video_elements, float *audio,
                                 size_t audio_elements,
                                 h3_layout_ref *references,
                                 size_t reference_count, int conditioned,
                                 int keyframe_flags) {
    h3_text_embedding copy;
    if (!key_copy || !h3_text_embedding_copy(&copy, text)) {
        free(key_copy);
        free(video); free(audio); free(references);
        return 0;
    }
    h3_conditioning_cache_clear(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = references;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    ctx->conditioning_keyframes = keyframe_flags;
    return 1;
}

static int h3_conditioning_cache_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned) {
    h3_text_embedding source = {
        ctx->conditioning_tokens, ctx->conditioning_width,
        ctx->conditioning_values, {0}, ctx->conditioning_tags};
    if (!h3_text_embedding_copy(text, &source)) return 0;
    *video = NULL;
    *audio = NULL;
    *references = NULL;
    *video_elements = ctx->conditioning_video_elements;
    *audio_elements = ctx->conditioning_audio_elements;
    *reference_count = ctx->conditioning_reference_count;
    *conditioned = ctx->conditioning_present;
    if (*video_elements) {
        *video = malloc(*video_elements * sizeof(**video));
        if (*video) memcpy(*video, ctx->conditioning_video_rows,
                           *video_elements * sizeof(**video));
    }
    if (*audio_elements) {
        *audio = malloc(*audio_elements * sizeof(**audio));
        if (*audio) memcpy(*audio, ctx->conditioning_audio_rows,
                           *audio_elements * sizeof(**audio));
    }
    if (*reference_count) {
        *references = malloc(*reference_count * sizeof(**references));
        if (*references) memcpy(*references, ctx->conditioning_references,
                                *reference_count * sizeof(**references));
    }
    if ((*video_elements && !*video) || (*audio_elements && !*audio) ||
        (*reference_count && !*references)) {
        h3_text_embedding_free(text);
        free(*video); free(*audio); free(*references);
        *video = NULL; *audio = NULL; *references = NULL;
        return 0;
    }
    return 1;
}

/* The encoder outputs depend on the prompt and on the media the encoders
 * actually consumed, not on which pass they are used in, so a second process
 * can read them instead of running the Qwen text encoder, the vision encoder
 * and the reference-image video VAE encode again: measured 74 s of a 1344x768
 * tail. This cache is always on: it is read whenever a run could use a hit and
 * written whenever a run produced something worth keeping, because skipping
 * encoders never changes a byte of what the DiT consumes. H3_COND_CACHE
 * redirects the root; without it entries live under $XDG_CACHE_HOME/h3 or
 * $HOME/.cache/h3. The store is bounded to H3_COND_ENTRIES entries and the
 * least recently written ones are removed, so an always-on cache cannot grow
 * without limit. */
#define H3_COND_MAGIC 0x4E434F31u /* "1OCN" */
#define H3_COND_VERSION 2u
#define H3_COND_CACHE_ENV "H3_COND_CACHE"
#define H3_COND_NAMESPACE "h3-cond-v3|"
#define H3_COND_NAMESPACE_DIR "h3-cond-v3"
#define H3_COND_ENTRIES 20u
#define H3_COND_FILE "conditioning.bin"

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t tokens;
    uint64_t width;
    uint64_t video_elements;
    uint64_t audio_elements;
    uint64_t reference_count;
    uint32_t conditioned;
    uint32_t tags_present;
    uint32_t keyframe_flags;
    /* Explicit rather than left to the compiler: the whole struct is written
     * verbatim, and padding bytes would make two identical cache entries
     * differ in the file, which is exactly the instrument used to prove the
     * round trip faithful. */
    uint32_t reserved;
} h3_cond_header;

_Static_assert(sizeof(h3_cond_header) == 64,
               "the conditioning cache header layout is fixed");

static int h3_conditioning_read(FILE *stream, void *buffer, size_t elements,
                                size_t element_size) {
    if (!elements) return 1;
    return buffer && fread(buffer, element_size, elements, stream) == elements;
}

/* A fingerprint of one conditioning set, so a disk round trip can be proven
 * faithful and two fresh encodings can be compared independently of sampling. */
/* One range of the conditioning, so a run-to-run difference names the encoder
 * that produced it instead of only proving something moved. */
static uint64_t h3_conditioning_hash_bytes(uint64_t hash, const void *data,
                                           size_t size) {
    const unsigned char *bytes = data;
    for (size_t index = 0; index < size; index++) {
        hash ^= bytes ? bytes[index] : 0u;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static uint64_t h3_conditioning_fingerprint_part(const h3_ctx *ctx, int part) {
    uint64_t hash = UINT64_C(1469598103934665603);
    switch (part) {
    case 0: /* Qwen text encoder output */
        return h3_conditioning_hash_bytes(hash, ctx->conditioning_values,
            ctx->conditioning_tokens * ctx->conditioning_width *
            sizeof(*ctx->conditioning_values));
    case 1: /* reference-image video VAE encoder output */
        return h3_conditioning_hash_bytes(hash, ctx->conditioning_video_rows,
            ctx->conditioning_video_elements *
            sizeof(*ctx->conditioning_video_rows));
    case 2: /* audio reference conditioning */
        return h3_conditioning_hash_bytes(hash, ctx->conditioning_audio_rows,
            ctx->conditioning_audio_elements *
            sizeof(*ctx->conditioning_audio_rows));
    default: /* tags and layout, both host-side */
        hash = h3_conditioning_hash_bytes(hash, ctx->conditioning_tags,
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags));
        return h3_conditioning_hash_bytes(hash, ctx->conditioning_references,
            ctx->conditioning_reference_count *
            sizeof(*ctx->conditioning_references));
    }
}

static uint64_t h3_conditioning_fingerprint(const h3_ctx *ctx) {
    uint64_t hash = UINT64_C(1469598103934665603);
    const unsigned char *bytes;
    size_t count;
#define H3_COND_FEED(name, elements, element_size) do {                         \
    count = (elements) * (element_size);                                        \
    bytes = (const unsigned char *)(name);                                      \
    for (size_t index = 0; index < count; index++) {                            \
        hash ^= bytes ? bytes[index] : 0u;                                      \
        hash *= UINT64_C(1099511628211);                                        \
    }                                                                           \
} while (0)
    H3_COND_FEED(ctx->conditioning_values,
                 ctx->conditioning_tokens * ctx->conditioning_width,
                 sizeof(*ctx->conditioning_values));
    H3_COND_FEED(ctx->conditioning_tags, ctx->conditioning_tokens,
                 sizeof(*ctx->conditioning_tags));
    H3_COND_FEED(ctx->conditioning_video_rows,
                 ctx->conditioning_video_elements,
                 sizeof(*ctx->conditioning_video_rows));
    H3_COND_FEED(ctx->conditioning_audio_rows,
                 ctx->conditioning_audio_elements,
                 sizeof(*ctx->conditioning_audio_rows));
    H3_COND_FEED(ctx->conditioning_references,
                 ctx->conditioning_reference_count,
                 sizeof(*ctx->conditioning_references));
#undef H3_COND_FEED
    return hash;
}

static int h3_conditioning_write(FILE *stream, const void *buffer,
                                 size_t elements, size_t element_size) {
    if (!elements) return 1;
    return buffer && fwrite(buffer, element_size, elements, stream) == elements;
}

static int h3_conditioning_file(const char *identity, char *path, size_t size) {
    char directory[640];
    if (!identity || !*identity ||
        !h3_cache_directory_text(H3_COND_CACHE_ENV, H3_COND_NAMESPACE, identity,
                                 directory, sizeof(directory)) ||
        !h3_cache_path(directory, H3_COND_FILE, path, size)) return 0;
    return 1;
}

static int h3_conditioning_disk_restore(h3_ctx *ctx, const char *identity,
                                        char *error, size_t error_size) {
    char path[832];
    if (!h3_conditioning_file(identity, path, sizeof(path))) return 0;
    FILE *stream = fopen(path, "rb");
    if (!stream) return 0;
    h3_cond_header header;
    int ok = fread(&header, sizeof(header), 1, stream) == 1 &&
        header.magic == H3_COND_MAGIC && header.version == H3_COND_VERSION &&
        header.tokens && header.width &&
        header.tokens <= SIZE_MAX / header.width / sizeof(uint16_t);
    uint16_t *values = ok ? malloc(header.tokens * header.width *
                                   sizeof(*values)) : NULL;
    uint8_t *tags = ok && header.tags_present ?
        malloc(header.tokens * sizeof(*tags)) : NULL;
    float *video = ok && header.video_elements ?
        malloc(header.video_elements * sizeof(*video)) : NULL;
    float *audio = ok && header.audio_elements ?
        malloc(header.audio_elements * sizeof(*audio)) : NULL;
    h3_layout_ref *references = ok && header.reference_count ?
        malloc(header.reference_count * sizeof(*references)) : NULL;
    ok = ok && values &&
        (!header.tags_present || tags) &&
        (!header.video_elements || video) &&
        (!header.audio_elements || audio) &&
        (!header.reference_count || references) &&
        h3_conditioning_read(stream, values,
            header.tokens * header.width, sizeof(*values)) &&
        h3_conditioning_read(stream, tags,
            header.tags_present ? header.tokens : 0, sizeof(*tags)) &&
        h3_conditioning_read(stream, video, header.video_elements,
                             sizeof(*video)) &&
        h3_conditioning_read(stream, audio, header.audio_elements,
                             sizeof(*audio)) &&
        h3_conditioning_read(stream, references, header.reference_count,
                             sizeof(*references));
    fclose(stream);
    if (!ok) {
        free(values); free(tags); free(video); free(audio); free(references);
        if (error && error_size)
            snprintf(error, error_size,
                     "the conditioning cache in %s is unreadable; ignoring it",
                     path);
        return 0;
    }
    h3_text_embedding text = { (size_t)header.tokens, (size_t)header.width,
                               values, {0}, tags };
    /* adopt copies the embedding, so the buffers read here are transient. */
    if (!h3_conditioning_adopt(ctx, strdup(identity), &text, video,
                               (size_t)header.video_elements, audio,
                               (size_t)header.audio_elements, references,
                               (size_t)header.reference_count,
                               (int)header.conditioned,
                               (int)header.keyframe_flags)) {
        free(values); free(tags);
        return 0;
    }
    free(values); free(tags);
    fprintf(stderr, "h3: conditioning restored from the disk cache "
            "(%zu tokens, %zu video rows, %zu audio rows, fingerprint %016llx)\n",
            (size_t)header.tokens, (size_t)header.video_elements,
            (size_t)header.audio_elements,
            (unsigned long long)h3_conditioning_fingerprint(ctx));
    return 1;
}

static void h3_conditioning_disk_store(const h3_ctx *ctx) {
    if (!ctx->conditioning_key || !ctx->conditioning_values ||
        !ctx->conditioning_tokens) return;
    char directory[640], path[832], temporary[848], reason[256] = "";
    if (!h3_cache_directory_text(H3_COND_CACHE_ENV, H3_COND_NAMESPACE,
                                 ctx->conditioning_key, directory,
                                 sizeof(directory)) ||
        !h3_cache_prepare(directory, reason, sizeof(reason)) ||
        !h3_cache_path(directory, H3_COND_FILE, path, sizeof(path)) ||
        snprintf(temporary, sizeof(temporary), "%s.tmp", path) >=
            (int)sizeof(temporary)) {
        /* Never fail quietly: a silently unwritten cache reads back as "the
         * cache does not help" and sends the next reader chasing a speed
         * problem that is really a missing directory. */
        fprintf(stderr, "h3: warning: conditioning was not written to the disk "
                "cache: %s\n", *reason ? reason : "cache path unavailable");
        return;
    }
    h3_cond_header header = {
        H3_COND_MAGIC, H3_COND_VERSION,
        (uint64_t)ctx->conditioning_tokens, (uint64_t)ctx->conditioning_width,
        (uint64_t)ctx->conditioning_video_elements,
        (uint64_t)ctx->conditioning_audio_elements,
        (uint64_t)ctx->conditioning_reference_count,
        (uint32_t)(ctx->conditioning_present ? 1 : 0),
        (uint32_t)(ctx->conditioning_tags ? 1 : 0),
        (uint32_t)ctx->conditioning_keyframes, 0u
    };
    FILE *stream = fopen(temporary, "wb");
    if (!stream) return;
    int ok = fwrite(&header, sizeof(header), 1, stream) == 1 &&
        h3_conditioning_write(stream, ctx->conditioning_values,
            ctx->conditioning_tokens * ctx->conditioning_width,
            sizeof(*ctx->conditioning_values)) &&
        h3_conditioning_write(stream, ctx->conditioning_tags,
            header.tags_present ? ctx->conditioning_tokens : 0,
            sizeof(*ctx->conditioning_tags)) &&
        h3_conditioning_write(stream, ctx->conditioning_video_rows,
            ctx->conditioning_video_elements,
            sizeof(*ctx->conditioning_video_rows)) &&
        h3_conditioning_write(stream, ctx->conditioning_audio_rows,
            ctx->conditioning_audio_elements,
            sizeof(*ctx->conditioning_audio_rows)) &&
        h3_conditioning_write(stream, ctx->conditioning_references,
            ctx->conditioning_reference_count,
            sizeof(*ctx->conditioning_references));
    if (fclose(stream) != 0) ok = 0;
    if (ok && rename(temporary, path) == 0) {
        char base[512] = "";
        size_t removed = h3_cache_base_dir(H3_COND_CACHE_ENV, base,
                                           sizeof(base)) ?
            h3_cache_trim(base, H3_COND_NAMESPACE_DIR, H3_COND_ENTRIES) : 0;
        fprintf(stderr, "h3: conditioning written to the disk cache "
                "(fingerprint %016llx | text %016llx refs %016llx audio "
                "%016llx meta %016llx)%s%zu stale entr%s\n",
                (unsigned long long)h3_conditioning_fingerprint(ctx),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 0),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 1),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 2),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 3),
                removed ? ", evicted " : "", removed,
                removed == 1 ? "y" : "ies");
        return;
    }
    remove(temporary);
}

static void h3_augment_span(float *values, size_t count, uint64_t seed,
                            float cond_aug) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    /* Keep the default byte-identical to the historic hard-coded 0.999 path:
     * 1.0f - 0.999f rounds slightly differently than the 0.001f literal. */
    float noise_weight = cond_aug == 0.999f ? 0.001f : (1.0f - cond_aug);
    for (size_t index = 0; index < count; index++)
        values[index] = cond_aug * values[index] +
                        noise_weight * h3_rng_normal(&rng);
}

static int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 size_t reference_count,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements) {
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (!ref2va) {
        int latent_w, latent_h;
        h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
        size_t span = (size_t)h3_video_encoder_latent_t(1) *
                      (size_t)latent_h * (size_t)latent_w / 4 * 96;
        size_t count = (size_t)(params->first_frame != NULL) +
                       (size_t)(params->last_frame != NULL);
        if (count && (span > SIZE_MAX / count || span * count != video_elements))
            return 0;
        for (size_t index = 0; index < count; index++) {
            h3_augment_span(video + video_offset, span, params->seed,
                            params->cond_aug);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    /* Bound by the references the conditioning actually encodes, which on a
     * two-pass hit is the draft's count, not this command line's - otherwise a
     * tail that inherits the reference tokens would augment zero spans and then
     * fail the "consumed everything" check below. */
    for (size_t index = 0; index < reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, params->seed,
                            params->cond_aug);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, params->seed + 1,
                            params->cond_aug);
            audio_offset += span;
        }
    }
    return video_offset == video_elements && audio_offset == audio_elements;
}

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

static char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
        !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
        !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder) ||
        !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer) ||
        !h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    if (!ref_index) {
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    int has_ref2va = h3_is_file(ref_index);
    free(ref_index);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char metal_error[256];
    if (!h3_metal_probe(&ctx->device, metal_error, sizeof(metal_error))) {
        h3_set_error(ctx, "%s", metal_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_clear(ctx);
    free(ctx->model_dir);
    free(ctx);
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

static int h3_valid_params(h3_ctx *ctx, const h3_params *params) {
    if (!params) {
        h3_set_error(ctx, "generation parameters are required");
        return 0;
    }
    if (params->width < 32 || params->height < 32 ||
        params->width % H3_CANVAS_MULTIPLE ||
        params->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32 and at least 32");
        return 0;
    }
    /* The released package documents 480p/768p as the local output range, so
     * that is the default ceiling. Beyond it the transformer is extrapolating:
     * H3_CANVAS_LIMIT opts into a larger canvas so the result can be measured
     * rather than assumed. */
    int64_t canvas_limit = H3_MAX_PIXELS;
    const char *limit_env = getenv("H3_CANVAS_LIMIT");
    if (limit_env && *limit_env) {
        char *end = NULL;
        long long parsed = strtoll(limit_env, &end, 10);
        while (end && *end == ' ') end++;
        if (end != limit_env && *end == '\0' && parsed >= H3_MAX_PIXELS)
            canvas_limit = parsed;
    }
    if ((int64_t)params->width * params->height > canvas_limit) {
        h3_set_error(ctx, "canvas exceeds the %lld pixel limit "
                     "(H3_CANVAS_LIMIT raises it)", (long long)canvas_limit);
        return 0;
    }
    if ((params->render_width == 0) != (params->render_height == 0)) {
        h3_set_error(ctx, "render width and height must be set together");
        return 0;
    }
    if (params->render_width) {
        if (params->render_width < 32 || params->render_height < 32 ||
            params->render_width % H3_CANVAS_MULTIPLE ||
            params->render_height % H3_CANVAS_MULTIPLE ||
            params->render_width > params->width ||
            params->render_height > params->height ||
            (int64_t)params->render_width * params->height !=
                (int64_t)params->render_height * params->width) {
            h3_set_error(ctx,
                "internal render canvas must be same-aspect multiples of 32 "
                "no larger than the output canvas");
            return 0;
        }
    }
    if (params->frames < 1 ||
        h3_align_frame_count(params->frames) > H3_MAX_FRAMES) {
        h3_set_error(ctx, "frames must align within the 1..%d range",
                     H3_MAX_FRAMES);
        return 0;
    }
    /* A single evaluation is only meaningful as a refinement pass: it jumps a
     * re-noised dump straight to the clean latent. From pure noise it would be
     * nonsense, so the released floor of two stays for that case. */
    int minimum_steps = params->init_latent && *params->init_latent ? 1 : 2;
    if (params->steps < minimum_steps || params->steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "denoising steps must be in [%d, %d]",
                     minimum_steps, H3_MAX_STEPS);
        return 0;
    }
    if (params->denoise_reuse < 1 ||
        params->denoise_reuse > H3_MAX_DENOISE_REUSE) {
        h3_set_error(ctx, "denoise reuse must be in [1, %d]",
                     H3_MAX_DENOISE_REUSE);
        return 0;
    }
    if (params->draft_steps < 0 || params->draft_steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "draft steps must be in [0, %d]", H3_MAX_STEPS);
        return 0;
    }
    if (params->draft_steps) {
        /* Explicit draft canvases stay on the 32-pixel latent grid; the
         * historical default halves both axes and needs a 64-pixel canvas. */
        int canvas_w = params->render_width ? params->render_width
                                            : params->width;
        int canvas_h = params->render_height ? params->render_height
                                             : params->height;
        if (params->draft_steps >= params->steps) {
            h3_set_error(ctx,
                "draft steps must be fewer than the denoising steps");
            return 0;
        }
        {
            char canvas_error[256] = {0};
            int dw = 0, dh = 0;
            if (!h3_draft_canvas(canvas_w, canvas_h, params->draft_width,
                                 params->draft_height, &dw, &dh,
                                 canvas_error, sizeof(canvas_error))) {
                h3_set_error(ctx, "%s", canvas_error);
                return 0;
            }
            if (params->draft_sharpness < 1 || params->draft_sharpness > 6) {
                h3_set_error(ctx, "draft sharpness must be in [1, 6]");
                return 0;
            }
            /* The 3D conv v1 upscaler only grows exactly 2x in each axis.
             * A fractional lift needs the 2D resizer checkpoint. */
            if (params->latent_upscaler_path &&
                *params->latent_upscaler_path &&
                !h3_upscaler2d_is_2d(params->latent_upscaler_path) &&
                (dw * 2 != canvas_w || dh * 2 != canvas_h)) {
                h3_set_error(ctx,
                    "the 3D latent upscaler only supports an exact 2x draft "
                    "canvas; use the 2D resizer checkpoint for a fractional "
                    "lift (or omit --draft-width/--draft-height)");
                return 0;
            }
        }
        /* mmh3 grows a draft bilinearly when no upscaler is named; a checkpoint
         * buys the sharper enlargement, not the ability, so it is optional. */
        if ((params->first_frame && *params->first_frame) ||
            (params->last_frame && *params->last_frame)) {
            h3_set_error(ctx,
                "draft steps do not run with keyframes");
            return 0;
        }
        /* Ref2VA conditioning is encoded once at the source/reference geometry
         * and the requested frame count. The draft -> delivery swap changes only
         * the target video span, so image, video and audio reference rows keep
         * their shapes and are carried directly by h3_dit_reprepare_layout(). */
        /* Dumping the result is fine; seeding from a dump is the other route. */
        if (params->init_latent && *params->init_latent) {
            h3_set_error(ctx,
                "draft steps replace the two-pass init handoff and cannot be "
                "combined with --init-latent");
            return 0;
        }
        if (params->ssd_streaming) {
            h3_set_error(ctx,
                "draft steps need the resident transformer and cannot stream "
                "blocks from disk");
            return 0;
        }
    } else if (params->latent_upscaler_path &&
               *params->latent_upscaler_path) {
        h3_set_error(ctx, "the latent upscaler needs draft steps");
        return 0;
    }
    if (params->sparse_attention != 0 && params->sparse_attention != 1) {
        h3_set_error(ctx, "sparse attention must be zero or one");
        return 0;
    }
    if (params->sparse_start < 0 || params->sparse_start > params->steps) {
        h3_set_error(ctx, "sparse start must be a step index in [0, steps]");
        return 0;
    }
    if (!(params->sparse_tau >= 0.0f) || params->sparse_tau > 4.0f) {
        h3_set_error(ctx, "sparse tau must be in [0, 4]");
        return 0;
    }
    if (params->sparse_tau > 0.0f && params->sparse_tau < 0.5f) {
        h3_set_error(ctx, "sparse tau below 0.5 routes almost everything");
        return 0;
    }
    if (!(params->sparse_topk >= 0.0f) || params->sparse_topk > 1.0f) {
        h3_set_error(ctx, "sparse topk must be in [0, 1]");
        return 0;
    }
    if (params->sparse_tail_query != 0 && params->sparse_tail_query != 1) {
        h3_set_error(ctx, "sparse query-tail must be zero or one");
        return 0;
    }
    if (params->sparse_output_head_major != 0 &&
        params->sparse_output_head_major != 1) {
        h3_set_error(ctx, "sparse head-major output must be zero or one");
        return 0;
    }
    if (params->dit_layers < H3_MIN_DIT_LAYERS ||
        params->dit_layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [%d, %d]",
                     H3_MIN_DIT_LAYERS, H3_DEFAULT_DIT_LAYERS);
        return 0;
    }
    if (params->dit_layers < H3_DEFAULT_DIT_LAYERS) {
        /* Truncating the stack is a documented speed tradeoff (45 "fast", 40
         * "aggressive"), but it is silent at runtime: a 40-layer run looks
         * like any other run in the logs and in the output file, and 35..39
         * are not even in the presets. Say it once per generation so a
         * depth-induced quality change is never read as a regression in
         * something else. */
        fprintf(stderr, "h3: warning: DiT truncated to %u of %u layers; the "
                "released model uses all %u, so this output will differ from "
                "a full-depth run\n",
                (unsigned)params->dit_layers,
                (unsigned)H3_DEFAULT_DIT_LAYERS,
                (unsigned)H3_DEFAULT_DIT_LAYERS);
    }
    if (params->core_reuse < 1 || params->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (params->token_reduction != 0 && params->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
    /* Token reduction and Sol-Attn may be enabled together. They used to be
     * rejected because both routed the same video rows (0.73-0.78 SSIM vs
     * dense). run_block now keeps the merged window dense, so the two never
     * stack: token reduction merges video rows in [begin,end), Sol-Attn routes
     * the full grid before/after that window. The sparse plan is built for the
     * full sequence and must only be used on the full grid. */
    if (params->use_int8_row_fc2 != 0 &&
        params->use_int8_row_fc2 != 1) {
        h3_set_error(ctx, "int8 row FC2 must be zero or one");
        return 0;
    }
    if (params->use_reference_rope != 0 &&
        params->use_reference_rope != 1) {
        h3_set_error(ctx, "reference RoPE must be zero or one");
        return 0;
    }
    if (params->ssd_streaming != 0 && params->ssd_streaming != 1) {
        h3_set_error(ctx, "SSD streaming must be zero or one");
        return 0;
    }
    if (params->ssd_streaming && params->use_int8_row_fc2) {
        h3_set_error(ctx, "SSD streaming uses original BF16 weights and cannot "
                         "be combined with int8 row FC2");
        return 0;
    }
    if (params->use_int8_row_fc2 && params->use_slower_bf16_mlp) {
        h3_set_error(ctx, "int8 row FC2 cannot be combined with the BF16 MLP");
        return 0;
    }
    if (params->use_int8_row_fc2 && !h3_device(ctx)->metal4) {
        h3_set_error(ctx, "int8 row FC2 requires an M5-class Metal 4 GPU");
        return 0;
    }
    if (params->preview_denoise != 0 && params->preview_denoise != 1) {
        h3_set_error(ctx, "denoising preview must be zero or one");
        return 0;
    }
    if (params->lora_path && !*params->lora_path) {
        h3_set_error(ctx, "the LoRA checkpoint path is empty");
        return 0;
    }
    if (params->adaln_lora_path && !*params->adaln_lora_path) {
        h3_set_error(ctx, "the AdaLN LoRA checkpoint path is empty");
        return 0;
    }
    if (params->adaln_curve_path && !*params->adaln_curve_path) {
        h3_set_error(ctx, "the AdaLN curve model path is empty");
        return 0;
    }
    if (!(params->lora_scale > 0.0f) || params->lora_scale > 8.0f) {
        h3_set_error(ctx, "the LoRA scale must be greater than zero and at "
                         "most 8");
        return 0;
    }
    if (!(params->adaln_lora_scale > 0.0f) || params->adaln_lora_scale > 8.0f) {
        h3_set_error(ctx, "the AdaLN LoRA scale must be greater than zero and at "
                         "most 8");
        return 0;
    }
    if (params->lora_steps > H3_MAX_STEPS || params->lora_steps < -1) {
        h3_set_error(ctx, "the LoRA step count must be in [-1, %d]",
                     H3_MAX_STEPS);
        return 0;
    }
    if (params->lora_steps > 0 && params->lora_steps < 2) {
        h3_set_error(ctx, "the LoRA step count must be at least 2");
        return 0;
    }
    if (params->lora_shift < 0.0f || params->lora_shift > 100.0f) {
        h3_set_error(ctx, "the LoRA flow shift must be in [0, 100]");
        return 0;
    }
    if (params->preview_denoise && !params->on_frame) {
        h3_set_error(ctx, "denoising preview requires a frame callback");
        return 0;
    }
    /* Reject an impossible two-pass request before any weight is loaded: the
     * second pass only makes sense against a readable dump, and an explicit
     * freeze with nothing to carry would leave the audio as pure noise. The
     * default freeze is derived from init_latent itself, so only an explicit
     * H3_AUDIO_FROZEN=1 with no dump is an error. */
    const char *frozen_audio = getenv("H3_AUDIO_FROZEN");
    int audio_frozen_explicit = frozen_audio && *frozen_audio &&
        strcmp(frozen_audio, "0");
    if (params->dump_latent && !*params->dump_latent) {
        h3_set_error(ctx, "the latent dump path is empty");
        return 0;
    }
    if (params->init_latent) {
        struct stat latent_status;
        if (!*params->init_latent) {
            h3_set_error(ctx, "the init latent path is empty");
            return 0;
        }
        if (stat(params->init_latent, &latent_status) != 0) {
            h3_set_error(ctx, "cannot read the dumped latent: %s",
                         params->init_latent);
            return 0;
        }
        if ((size_t)latent_status.st_size < H3_LATENT_HEADER_BYTES) {
            h3_set_error(ctx, "%s is too small to be a latent dump",
                         params->init_latent);
            return 0;
        }
    }
    if (audio_frozen_explicit &&
        !(params->init_latent && *params->init_latent)) {
        h3_set_error(ctx, "H3_AUDIO_FROZEN=1 needs --init-latent to carry; "
                     "otherwise the audio stream would stay noise. Two-pass "
                     "runs freeze audio by default, so this flag is optional");
        return 0;
    }
    if (params->core_reuse > 1 && params->denoise_reuse > 1) {
        h3_set_error(ctx, "core reuse and denoiser reuse cannot be combined");
        return 0;
    }
    if (params->reference_count && !params->references) {
        h3_set_error(ctx, "reference_count is nonzero but references is NULL");
        return 0;
    }
    if (params->reference_count > 12) {
        h3_set_error(ctx, "Ref2VA supports at most 12 references");
        return 0;
    }
    if (params->reference_image_size != H3_REFERENCE_IMAGE_MATCH &&
        params->reference_image_size != H3_REFERENCE_IMAGE_MAX) {
        h3_set_error(ctx, "unknown reference image sizing policy");
        return 0;
    }
    if (!(params->ref_strength >= 0.0f) || params->ref_strength > 2.0f) {
        h3_set_error(ctx, "reference strength must be in [0, 2]");
        return 0;
    }
    if (!(params->cond_aug >= 0.0f) || params->cond_aug > 1.0f) {
        h3_set_error(ctx, "condition augmentation must be in [0, 1]");
        return 0;
    }
    if (params->reference_count && (params->first_frame || params->last_frame)) {
        h3_set_error(ctx, "full references cannot be combined with frame anchors");
        return 0;
    }
    size_t images = 0, videos = 0, audio_inputs = 0, visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!reference->path || !*reference->path) {
            h3_set_error(ctx, "reference %zu has no input path", index + 1);
            return 0;
        }
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            images++; visual++;
            break;
        case H3_REFERENCE_VIDEO:
            videos++; visual++;
            if (reference->include_embedded_audio) audio_inputs++;
            break;
        case H3_REFERENCE_AUDIO:
            audio_inputs++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            videos++; visual++; audio_inputs++;
            if (!reference->audio_path || !*reference->audio_path) {
                h3_set_error(ctx,
                    "video+audio reference %zu has no soundtrack path",
                    index + 1);
                return 0;
            }
            break;
        default:
            h3_set_error(ctx, "reference %zu has an unknown type", index + 1);
            return 0;
        }
    }
    if (images > 9 || videos > 3 || audio_inputs > 3) {
        h3_set_error(ctx,
            "Ref2VA limits are 9 images, 3 videos, and 3 audio inputs");
        return 0;
    }
    if (params->reference_count && !visual) {
        h3_set_error(ctx, "reference audio requires an image or video reference");
        return 0;
    }
    return 1;
}

typedef struct {
    h3_ctx *ctx;
    const h3_params *params;
    int cancelled;
} h3_generation_progress;

static void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled || !state->params->on_progress) return;
    if (state->params->on_progress(phase, completed, total,
                                   state->params->callback_opaque)) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE load", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview VAE load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio VAE", completed, total);
}

static void h3_audio_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "audio VAE encoder", completed, total);
}

static void h3_video_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "video VAE encoder", completed, total);
}

static h3_video_vae_decoder *h3_acquire_video_decoder(
        h3_ctx *ctx, const char *key, const char *weight_directory,
        int latent_height, int latent_width, h3_video_vae_progress progress,
        void *progress_opaque, int *cached, char *error, size_t error_size) {
    *cached = 0;
    if (ctx->cache_enabled && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video VAE cache hit\n");
        return ctx->video_decoder;
    }
    if (ctx->cache_enabled) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        progress, progress_opaque, error, error_size);
    if (!decoder || !ctx->cache_enabled) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video VAE cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video VAE cache miss; decoder retained\n");
    return decoder;
}

static void h3_vision_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "Qwen vision", completed, total);
}

static uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int failed;
} h3_live_preview;

static int h3_deliver_denoise_preview(int completed_steps, int total_steps,
                                      const float *video_latent,
                                      size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512];
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    size_t count = (size_t)decoded.width * (size_t)decoded.height * 3;
    uint8_t *rgb = h3_rgb_f32_to_u8(decoded.rgb, count);
    h3_video_frames_free(&decoded);
    if (!rgb) {
        h3_set_error(preview->progress->ctx,
                     "out of memory converting denoising preview");
        preview->failed = 1;
        return 1;
    }
    int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
    int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
    if (source_width != preview->output_width ||
        source_height != preview->output_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb, 1, source_width, source_height,
                preview->output_width, preview->output_height, &resized)) {
            free(rgb);
            h3_set_error(preview->progress->ctx,
                         "cannot resize denoising preview");
            preview->failed = 1;
            return 1;
        }
        free(rgb);
        rgb = resized;
    }
    h3_frame frame = {
        preview->output_width, preview->output_height,
        preview->output_width * 3, rgb, frame_index,
        preview->output_frames, completed_steps - 1, total_steps
    };
    int cancelled = preview->progress->params->on_frame(
        &frame, preview->progress->params->callback_opaque);
    free(rgb);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

/* Qwen consumes reference video as time-major two-frame blocks, while the
 * visual VAE and media boundary retain channel-major [3,T,H,W]. */
static float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second) {
    if (!pixels || frames < 1 || height < 1 || width < 1 || first < 0 ||
        second < 0 || first >= frames || second >= frames) return NULL;
    size_t area = (size_t)height * (size_t)width;
    if (area > SIZE_MAX / 6 || 6 * area > SIZE_MAX / sizeof(float)) return NULL;
    float *pair = malloc(6 * area * sizeof(*pair));
    if (!pair) return NULL;
    const int times[2] = {first, second};
    for (int time = 0; time < 2; time++)
        for (int channel = 0; channel < 3; channel++) {
            size_t source = ((size_t)channel * (size_t)frames +
                             (size_t)times[time]) * area;
            size_t destination = ((size_t)time * 3 +
                                  (size_t)channel) * area;
            memcpy(pair + destination, pixels + source,
                   area * sizeof(*pair));
        }
    return pair;
}

/* Seed a second pass from a dumped joint latent. The dump must already carry
 * this run's latent grid: upscaling a draft is done outside this engine by the
 * released latent upscaler, which rewrites the dump header to the target grid.
 * The engine used to bilinearly interpolate a mismatched dump, but that left a
 * translucent strand no number of tail steps removes, so interpolation and its
 * consistency-lift / VAE-round-trip variants were removed. Both streams are
 * re-noised to the schedule's first sigma with the caller's filled noise. */
/* Enlarge one 2-D plane bilinearly, align_corners = false, which is what
 * mmh3's `resize_video` does when a draft runs without a latent upscaler. */
static void h3_bilinear_plane_2x(const float *source, float *target, int height,
                                 int width, int out_height, int out_width) {
    for (int y = 0; y < out_height; y++) {
        float sy = ((float)y + 0.5f) * (float)height / (float)out_height - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        int top = (int)sy;
        if (top > height - 1) top = height - 1;
        int bottom = top + 1 < height ? top + 1 : height - 1;
        float down = sy - (float)top;
        for (int x = 0; x < out_width; x++) {
            float sx = ((float)x + 0.5f) * (float)width / (float)out_width - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            int left = (int)sx;
            if (left > width - 1) left = width - 1;
            int right = left + 1 < width ? left + 1 : width - 1;
            float across = sx - (float)left;
            float upper = source[(size_t)top * width + left] * (1.0f - across) +
                          source[(size_t)top * width + right] * across;
            float lower =
                source[(size_t)bottom * width + left] * (1.0f - across) +
                source[(size_t)bottom * width + right] * across;
            target[(size_t)y * out_width + x] =
                upper * (1.0f - down) + lower * down;
        }
    }
}

/* Draft steps: the first N evaluations run on the half canvas, then the clean
 * latent they predict is enlarged and re-noised to the next sigma, which is
 * where the full-canvas steps take over (mmh3 generation.rs). The enlargement
 * is the latent upscaler when one is given and a plain bilinear one otherwise,
 * the same two routes mmh3 grows a draft by. The audio latent does not depend
 * on the canvas, so it keeps its own trajectory throughout.
 *
 * `video` holds the enlarged canvas: the draft only uses its first
 * draft_video_count elements. */
static int h3_run_draft_steps(h3_dit *dit, h3_upscaler *upscaler,
                              h3_upscaler2d *upscaler2d,
                              float *video, float *audio,
                              size_t draft_video_count,
                              size_t full_video_count,                               int draft_latent_h,
                              int draft_latent_w, int full_latent_h,
                              int full_latent_w, int draft_sharpness,
                              const h3_sigma_schedule *sigmas, int draft_steps,
                              int latent_frames, h3_rng *noise_rng,
                              h3_generation_progress *progress,
                              char *error, size_t error_size) {
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(draft_video_count * sizeof(float));
    float *audio_velocity = malloc(audio_count * sizeof(float));
    float *enlarged = malloc(full_video_count * sizeof(float));
    if (!video_velocity || !audio_velocity || !enlarged) {
        free(video_velocity);
        free(audio_velocity);
        free(enlarged);
        h3_set_error(progress->ctx, "out of memory allocating draft steps");
        return 0;
    }
    int ok = 1;
    double draft_forward = 0.0, draft_enlarge = 0.0;
    for (int step = 0; step < draft_steps && ok; step++) {
        h3_progress_emit(progress, "denoise", step, sigmas->steps);
        double step_clock = h3_stage_now();
        ok = h3_dit_forward(dit, step, video, audio, video_velocity,
                            audio_velocity, error, error_size);
        draft_forward += h3_stage_now() - step_clock;
        if (!ok) break;
        float sigma = sigmas->video[step];
        float sigma_next = sigmas->video[step + 1];
        if (step + 1 == draft_steps) {
            step_clock = h3_stage_now();
            /* The clean estimate, then the enlargement, then fresh noise at the
             * next sigma. The noise continues the initial stream. */
            /* The clean estimate the last draft step predicts, in this engine's
             * velocity convention: `denoised = x + sigma * v` (h3_dit.c's RES
             * and Euler paths both read it that way, v = x0 - eps). The sign
             * matters: `x - sigma * v` is noise, not the latent. */
            for (size_t i = 0; i < draft_video_count; i++)
                video[i] += sigma * video_velocity[i];
            if (upscaler2d) {
                /* 2D resizer: arbitrary target grid (fractional lifts allowed). */
                if (!h3_upscaler2d_forward_gpu(
                        upscaler2d, video, latent_frames, draft_latent_h,
                        draft_latent_w, full_latent_h, full_latent_w,
                        draft_sharpness, enlarged, error, error_size)) {
                    if (!error || !*error)
                        h3_set_error(progress->ctx, "2D latent upscaler failed");
                    ok = 0;
                    break;
                }
            } else if (upscaler) {
                /* 3D conv v1: fixed exact 2x. Running it at a non-2x canvas is
                 * rejected during validation. */
                if (!h3_upscaler_forward_gpu(
                        upscaler, video, latent_frames, draft_latent_h,
                        draft_latent_w, enlarged, error, error_size)) {
                    if (!error || !*error)
                        h3_set_error(progress->ctx, "latent upscaler failed");
                    ok = 0;
                    break;
                }
            } else {
                /* No upscaler: bilinear enlargement to the delivery grid. */
                size_t draft_plane = (size_t)latent_frames * draft_latent_h *
                                     draft_latent_w;
                size_t out_h = (size_t)full_latent_h;
                size_t out_w = (size_t)full_latent_w;
                size_t full_plane = (size_t)latent_frames * out_h * out_w;
                for (int c = 0; c < H3_UPSCALER_CHANNELS; c++)
                    for (int t = 0; t < latent_frames; t++)
                        h3_bilinear_plane_2x(
                            video + (size_t)c * draft_plane +
                                (size_t)t * draft_latent_h * draft_latent_w,
                            enlarged + (size_t)c * full_plane +
                                (size_t)t * out_h * out_w,
                            draft_latent_h, draft_latent_w, (int)out_h,
                            (int)out_w);
            }
            if (getenv("H3_DRAFT_DEBUG")) {
                /* The upscaler must beat a plain bilinear enlargement on the
                 * same latent, and keep its magnitude. A frozen or empty
                 * forward shows up here as a near-zero difference. */
                double in_sum = 0, in_square = 0, out_sum = 0, out_square = 0;
                double linear_sum = 0, difference = 0;
                size_t plane = (size_t)latent_frames * draft_latent_h *
                               draft_latent_w;
                size_t out_h = (size_t)full_latent_h;
                size_t out_w = (size_t)full_latent_w;
                size_t out_plane = (size_t)latent_frames * out_h * out_w;
                for (size_t i = 0; i < draft_video_count; i++) {
                    in_sum += video[i];
                    in_square += (double)video[i] * video[i];
                }
                for (size_t i = 0; i < full_video_count; i++) {
                    out_sum += enlarged[i];
                    out_square += (double)enlarged[i] * enlarged[i];
                }
                for (size_t c = 0; c < H3_UPSCALER_CHANNELS; c++)
                    for (int t = 0; t < latent_frames; t++)
                        for (size_t y = 0; y < out_h; y++)
                            for (size_t x = 0; x < out_w; x++) {
                                /* Nearest neighbour: only for the magnitude
                                 * check, not a resampler. Scales with the
                                 * actual draft->full ratio. */
                                size_t sy = y * (size_t)draft_latent_h / out_h;
                                size_t sx = x * (size_t)draft_latent_w / out_w;
                                double source = video[c * plane +
                                    ((size_t)t * draft_latent_h + sy) *
                                    draft_latent_w + sx];
                                size_t at = c * out_plane +
                                    ((size_t)t * out_h + y) * out_w + x;
                                linear_sum += source;
                                difference += fabs(enlarged[at] - source);
                            }
                double n = (double)draft_video_count;
                double on = (double)full_video_count;
                fprintf(stderr,
                        "h3: draft latent mean %.4f rms %.4f | enlarged mean "
                        "%.4f rms %.4f | nearest mean %.4f | mean |enlarged - "
                        "nearest| %.4f\n",
                        in_sum / n, sqrt(in_square / n), out_sum / on,
                        sqrt(out_square / on), linear_sum / on,
                        difference / on);
                const char *dump = getenv("H3_DRAFT_DUMP");
                if (dump && *dump) {
                    char path[512];
                    for (int c = 0; c < H3_UPSCALER_CHANNELS; c++) {
                        FILE *file;
                        snprintf(path, sizeof(path), "%s/draft_c%02d.f32",
                                 dump, c);
                        file = fopen(path, "wb");
                        if (file) {
                            fwrite(video + (size_t)c * plane, sizeof(float),
                                   plane, file);
                            fclose(file);
                        }
                        snprintf(path, sizeof(path), "%s/enlarged_c%02d.f32",
                                 dump, c);
                        file = fopen(path, "wb");
                        if (file) {
                            fwrite(enlarged + (size_t)c * out_plane,
                                   sizeof(float), out_plane, file);
                            fclose(file);
                        }
                    }
                    fprintf(stderr,
                            "h3: draft latents dumped to %s (draft %dx%dx%d, "
                            "enlarged %dx%dx%d)\n", dump, latent_frames,
                            draft_latent_h, draft_latent_w, latent_frames,
                            (int)out_h, (int)out_w);
                }
            }
            h3_rng_fill_normal(noise_rng, video, full_video_count);
            draft_enlarge = h3_stage_now() - step_clock;
            if (getenv("H3_PROFILE"))
                fprintf(stderr,
                        "h3: stage draft evaluations %7.3fs | enlarge "
                        "%7.3fs\n", draft_forward, draft_enlarge);
            for (size_t i = 0; i < full_video_count; i++)
                video[i] = (1.0f - sigma_next) * enlarged[i] +
                           sigma_next * video[i];
            ok = h3_euler_velocity_step(audio, audio_velocity, audio_count,
                                        sigmas->audio[step],
                                        sigmas->audio[step + 1]);
        } else {
            ok = h3_euler_velocity_step(video, video_velocity, draft_video_count,
                                        sigma, sigma_next) &&
                 h3_euler_velocity_step(audio, audio_velocity, audio_count,
                                        sigmas->audio[step],
                                        sigmas->audio[step + 1]);
        }
        if (ok) h3_progress_emit(progress, "denoise", step + 1, sigmas->steps);
    }
    free(video_velocity);
    free(audio_velocity);
    free(enlarged);
    if (!ok && (!error || !*error))
        h3_set_error(progress->ctx, "draft steps failed");
    return ok;
}

static int h3_seed_from_dump(const h3_dit *dit, const h3_params *params,                             float video_sigma, float audio_sigma,
                             float *video, size_t video_elements,
                             float *audio, size_t audio_elements,
                             char *error, size_t error_size) {
    h3_latent_grid source, target;
    float *clean_video = NULL, *clean_audio = NULL;
    if (error && error_size) error[0] = '\0';
    if (!h3_latent_load(params->init_latent, &source, &clean_video,
                        &clean_audio, error, error_size)) return 0;
    h3_dit_latent_grid(dit, &target);
    int ok = source.video_channels == target.video_channels &&
        source.video_t == target.video_t &&
        source.video_h == target.video_h &&
        source.video_w == target.video_w &&
        source.audio_channels == target.audio_channels &&
        source.audio_streams == target.audio_streams &&
        source.audio_t == target.audio_t &&
        h3_latent_audio_elements(&source) == audio_elements &&
        h3_latent_video_elements(&target) == video_elements;
    if (ok) {
        if (video_sigma >= 0.9999f)
            fprintf(stderr, "h3: warning: the schedule starts at sigma 1, so "
                    "the dumped latent is discarded; give --knots a first "
                    "value below 1000\n");
        h3_latent_mix_noise(video, clean_video, video, video_elements,
                            video_sigma);
        h3_latent_mix_noise(audio, clean_audio, audio, audio_elements,
                            audio_sigma);
        fprintf(stderr,
                "h3: second pass seeded from %s (%dx%d latent, "
                "video sigma %.4f, audio sigma %.4f)\n", params->init_latent,
                target.video_w, target.video_h, video_sigma, audio_sigma);
    } else if (error && error_size && !*error)
        snprintf(error, error_size,
                 "the dumped latent is %dx%dx%d but this run needs %dx%dx%d; "
                 "upscale it with the latent upscaler (node normalization) "
                 "before --init-latent - the engine no longer resamples latents",
                 source.video_w, source.video_h, source.video_t,
                 target.video_w, target.video_h, target.video_t);
    free(clean_video);
    free(clean_audio);
    return ok;
}

h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    /* A refinement pass may run a single evaluation: it jumps a re-noised dump
     * straight to the clean latent. From pure noise that would be nonsense, so
     * the released floor of two still applies there. */
    const int minimum_steps =
        params->init_latent && *params->init_latent ? 1 : 2;
    if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    if (!h3_valid_params(ctx, params)) return NULL;
    /* The video VAE's smallest trained decoder chunk is 22 frames (7 latent
     * time tokens). The 2-token diagnostic path is limited to one 256px
     * spatial tile and is unsupported by the resident decoder, so short and
     * still requests still run the 22-frame chunk and simply deliver fewer
     * frames. Rebind the local params so the conditioning cache key, layout
     * and temporal shape all see the same frame count. */
    h3_params effective = *params;
    if (effective.frames < 22 && !effective.image) {
        fprintf(stderr,
                "h3: frames %d raised to the trained 22-frame decoder chunk\n",
                params->frames);
        effective.frames = 22;
    }
    params = &effective;
    if (params->image && params->draft_steps) {
        h3_set_error(ctx, "image mode takes no draft steps");
        return NULL;
    }
    /* Image references are encoded as single-frame latents, so they fit the
     * one-token target; reference video and audio still assume the requested
     * frame count and stay out of image mode. Only enforce this in image
     * mode -- an unconditional check here rejects every video/audio ref in
     * normal video generation (introduced in 5567d6b). */
    if (params->image) {
        for (size_t index = 0; index < params->reference_count; index++) {
            if (params->references[index].kind != H3_REFERENCE_IMAGE) {
                h3_set_error(ctx, "image mode takes image references only");
                return NULL;
            }
        }
    }
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    int ref2va = params->reference_count != 0;
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0};
    double stage_clock = h3_stage_now();
    h3_lora *lora = NULL;
    h3_lora *adaln_lora = NULL;
    int steps = params->steps;
    float lora_shift = params->lora_shift;
    if (params->lora_path) {
        lora = h3_lora_load(params->lora_path, params->lora_scale, ctx->error,
                            sizeof(ctx->error));
        if (!lora) {
            h3_set_error(ctx, "%s", ctx->error);
            return NULL;
        }
        fprintf(stderr,
                "h3: LoRA %s: %zu adapters, alpha %.4g, scale %.4g, "
                "%zu tensors skipped\n",
                params->lora_path, h3_lora_adapter_count(lora),
                h3_lora_alpha(lora), h3_lora_scale(lora),
                h3_lora_skipped_count(lora));
        if (params->lora_steps > 0) {
            steps = params->lora_steps;
        } else if (params->lora_steps == 0) {
            int recommended = h3_lora_recommended_steps(lora);
            if (recommended >= 2) {
                steps = recommended;
                fprintf(stderr,
                        "h3: LoRA requests %d denoising steps\n", steps);
            }
        }
        if (!(lora_shift > 0.0f)) {
            lora_shift = h3_lora_recommended_shift(lora);
            if (lora_shift > 0.0f)
                fprintf(stderr, "h3: LoRA requests a %.4g flow shift\n",
                        lora_shift);
        }
        if (steps < minimum_steps || steps > H3_MAX_STEPS) {
            h3_lora_free(lora);
            h3_set_error(ctx, "the LoRA step count must be in [%d, %d]",
                         minimum_steps, H3_MAX_STEPS);
            return NULL;
        }
    }
    if (params->adaln_lora_path) {
        adaln_lora = h3_lora_load(params->adaln_lora_path,
                                  params->adaln_lora_scale, ctx->error,
                                  sizeof(ctx->error));
        if (!adaln_lora) {
            h3_lora_free(lora);
            h3_set_error(ctx, "%s", ctx->error);
            return NULL;
        }
        fprintf(stderr,
                "h3: AdaLN LoRA %s: %zu adapters, alpha %.4g, scale %.4g, "
                "%zu tensors skipped\n",
                params->adaln_lora_path, h3_lora_adapter_count(adaln_lora),
                h3_lora_alpha(adaln_lora), h3_lora_scale(adaln_lora),
                h3_lora_skipped_count(adaln_lora));
    }
    /* Resolve the flow shifts and the sampler before the prepared key so a
     * cached DiT can never be reused with a different schedule or sampler. */
    float schedule_shift = lora_shift;
    const char *shift_env = getenv("H3_SIGMA_SHIFT");
    if (shift_env && *shift_env) {
        char *end = NULL;
        float parsed_shift = strtof(shift_env, &end);
        if (end != shift_env && (!*end || !strcmp(end, "f")) &&
            parsed_shift > 0.5f && parsed_shift < 100.0f)
            schedule_shift = parsed_shift;
    }
    /* Zero leaves the released audio shift in place. */
    float audio_schedule_shift = 0.0f;
    const char *audio_shift_env = getenv("H3_AUDIO_SHIFT");
    if (audio_shift_env && *audio_shift_env) {
        char *end = NULL;
        float parsed_shift = strtof(audio_shift_env, &end);
        if (end != audio_shift_env && (!*end || !strcmp(end, "f")) &&
            parsed_shift > 0.5f && parsed_shift < 100.0f)
            audio_schedule_shift = parsed_shift;
    }
    const char *sampler_env = getenv("H3_SAMPLER");
    const char *sampler = sampler_env && !strcmp(sampler_env, "ab2") ? "ab2" :
        sampler_env && !strcmp(sampler_env, "heun") ? "heun" :
        sampler_env && !strcmp(sampler_env, "renoise") ? "renoise" : "euler";
    /* An explicit knot grid replaces the released linear base grid. Adapters
     * that ship a schedule state that generic sampling at the same step count
     * is not equivalent, so the grid is validated against the final count. */
    float knot_grid[H3_MAX_STEPS + 1];
    int has_knots = 0;
    const char *knots_env = getenv("H3_SIGMA_KNOTS");
    if (knots_env && *knots_env) {
        if (!h3_schedule_parse_knots(knots_env, steps, knot_grid,
                                     sizeof(knot_grid) /
                                         sizeof(knot_grid[0]))) {
            h3_lora_free(lora);
            h3_lora_free(adaln_lora);
            h3_set_error(ctx,
                         "H3_SIGMA_KNOTS must be %d strictly descending "
                         "timesteps from 1000 down to 0, got: %s",
                         steps + 1, knots_env);
            return NULL;
        }
        has_knots = 1;
        fprintf(stderr, "h3: sampling %d steps on the knot grid %s\n",
                steps, knots_env);
        /* A grid below 1000 normally means a refinement pass that must start
         * from a re-noised dump. Distilled few-step adapters are the other
         * case: pi-H3 trains its first knot at max_raw_t (0.93 / 0.96), so the
         * grid legitimately starts below pure noise on a fresh sample. Require
         * an explicit opt-in so the refinement guard stays strict by default. */
        if (knot_grid[0] != 1000.0f && !params->init_latent &&
            !getenv("H3_KNOT_ALLOW_PARTIAL")) {
            h3_lora_free(lora);
            h3_lora_free(adaln_lora);
            h3_set_error(ctx, "a knot grid starting below 1000 needs "
                         "--init-latent to re-noise (or H3_KNOT_ALLOW_PARTIAL "
                         "for distilled few-step adapters), got: %s", knots_env);
            return NULL;
        }
        if (knot_grid[steps] != 0.0f && !params->dump_latent) {
            h3_lora_free(lora);
            h3_lora_free(adaln_lora);
            h3_set_error(ctx, "a knot grid stopping above zero is a partial "
                         "pass and needs --dump-latent to hand the sample on");
            return NULL;
        }
    }
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    size_t visual_capacity = ref2va ? params->reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    size_t visual_count = 0;
    float **condition_pixels = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_vision_output *vision_outputs = NULL;
    size_t vision_output_count = 0;
    h3_reference_presentation *presentations = NULL;
    double **presentation_timestamps = NULL;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2] = {0, 0};
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_layout draft_layout;
    memset(&draft_layout, 0, sizeof(draft_layout));
    int have_draft = 0;
    h3_upscaler *upscaler = NULL;
    h3_upscaler2d *upscaler2d = NULL;
    h3_gpu *upscaler_gpu = NULL;
    h3_dit *dit = NULL;
    h3_video_vae_decoder *preview_decoder = NULL;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    float *video = NULL, *audio = NULL;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    h3_result *result = NULL;
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *decoder_key = NULL;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    char *tokenizer_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/text_encoder" : "FL2VA/text_encoder");
    char *dit_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/transformer" : "FL2VA/transformer");
    char *vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/video_vae/source" : "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/audio_vae" : "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path || !vae_path ||
        !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }
    conditioning_key = h3_conditioning_key(
        prompt, params, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    /* The transformer is conditioning-independent: its weights and its text
     * refiner take any prompt, and reprepare swaps the text of a resident one.
     * Its key therefore names only the conditioning shape (which entries
     * exist), not the prompt — a resident server would otherwise reload the
     * checkpoint on every rewording. */
    char conditioning_shape[64];
    snprintf(conditioning_shape, sizeof(conditioning_shape), "cond=%d/%d",
             condition_video_rows ? 1 : 0, condition_audio_rows ? 1 : 0);
    prepared_key = h3_prepared_key(
        conditioning_shape, ref2va, params, render_width, render_height,
        steps, schedule_shift, audio_schedule_shift, sampler);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    /* The decoder caches its weights in the requested compute mode. */
    const char *vae_env = getenv("H3_VAE_COMPUTE_MODE");
    const char *decoder_mode = vae_env && !strcmp(vae_env, "f32") ?
        "f32" : "bf16";
    h3_key decoder_cache_key = {0};
    if (!h3_key_append(&decoder_cache_key, "%s|%dx%d|compute=%s", vae_path,
                       latent_h, latent_w, decoder_mode) ||
        !h3_structure_key(&decoder_cache_key)) {
        free(decoder_cache_key.text);
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    if (ctx->cache_enabled && ctx->video_decoder &&
        (!ctx->video_decoder_key || strcmp(ctx->video_decoder_key, decoder_key))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    if (ctx->cache_enabled && ctx->dit &&
        (!ctx->dit_key || strcmp(ctx->dit_key, prepared_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
        free(ctx->dit_conditioning_key);
        ctx->dit_conditioning_key = NULL;
    }
    conditioning_hit = ctx->cache_enabled && ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
    /* A fresh process has no in-memory entry, so fall back to the persisted
     * encoder outputs before paying for the text encoder, the vision encoder
     * and the reference-image video VAE encode again. */
    if (!conditioning_hit && ctx->cache_enabled) {
        char disk_note[512] = "";
        conditioning_hit = h3_conditioning_disk_restore(
            ctx, conditioning_key, disk_note, sizeof(disk_note));
        if (conditioning_hit && *disk_note)
            fprintf(stderr, "h3: warning: %s\n", disk_note);
    }
    /* A refinement pass exists to continue a draft, and the encoders are not
     * reproducible run to run, so recomputing here would hand the tail a
     * different text realization than the one that draft was reviewed with -
     * silently, and looking like a sampler difference. Require the hit. */
    if (!conditioning_hit && ctx->cache_enabled && params->init_latent &&
        *params->init_latent) {
        const char *relax = getenv("H3_COND_REQUIRE_HIT");
        if (relax && (!strcmp(relax, "0") || !strcmp(relax, "no"))) {
            fprintf(stderr, "h3: warning: this refinement pass has no "
                    "conditioning cache hit, so it re-encodes instead of "
                    "inheriting the draft's conditioning "
                    "(H3_COND_REQUIRE_HIT=0)\n");
        } else {
            char base[512] = "";
            if (!h3_cache_base_dir(H3_COND_CACHE_ENV, base, sizeof(base)))
                snprintf(base, sizeof(base), "(no cache root resolved)");
            fprintf(stderr, "h3: conditioning key: %s\n", conditioning_key);
            h3_set_error(ctx,
                "a refinement pass must inherit the draft's conditioning, but no "
                "cache entry matched. A two-pass key is the prompt plus "
                "--frames, --reference-image-size and the reference media files "
                "(resolution is excluded, but the refs are not) - so repeat the "
                "draft's refs at the tail with the same paths and content, or "
                "set H3_COND_REQUIRE_HIT=0 to accept a fresh encoding. "
                "Cache root: %s", base);
            goto cleanup;
        }
    }
    char detail[512];
    /* How many reference spans the conditioning in play encodes: the cached
     * count on a hit (a two-pass tail may name none of them itself), this
     * command line's count otherwise. */
    size_t conditioning_reference_count = ref2va ? params->reference_count : 0;
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        int two_pass = (params->init_latent && *params->init_latent) ||
                       (params->dump_latent && *params->dump_latent);
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        conditioning_reference_count = cached_reference_count;
        if (cached_reference_count != (ref2va ? params->reference_count : 0)) {
            if (!two_pass) {
                h3_set_error(ctx, "cannot restore cached conditioning");
                goto cleanup;
            }
            fprintf(stderr, "h3: warning: this run names %zu reference(s) but "
                    "inherits the draft's %zu - in two-pass the draft decides "
                    "the reference tokens\n",
                    ref2va ? params->reference_count : (size_t)0,
                    cached_reference_count);
        }
        if (!ref2va) {
            /* The draft's flags, not this run's: the cached rows encode the
             * keyframes it had, and the layout has to agree with them. */
            int cached_flags = ctx->conditioning_keyframes;
            int own_flags = (params->first_frame ? 1 : 0) |
                            (params->last_frame ? 2 : 0);
            if (two_pass && cached_flags != own_flags)
                fprintf(stderr, "h3: warning: this run %s keyframes but the "
                        "draft had %s - inheriting the draft's layout\n",
                        own_flags ? "names" : "names no",
                        cached_flags == 3 ? "first+last" :
                        cached_flags == 1 ? "first" :
                        cached_flags == 2 ? "last" : "none");
            if (cached_flags & 1) keyframes[keyframe_count++] = 0;
            if (cached_flags & 2)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        /* A two-pass tail with keyframes re-encodes them at THIS canvas with
         * the full video VAE. Keyframe latents are the one conditioning whose
         * token grid is shaped by the canvas they were encoded at; inheriting
         * (or spatially replicating) the draft's rows leaves block artefacts
         * in frame 0. Text, vision and reference-image conditioning still
         * come from the cache, so the draft's reviewed realization is kept.
         * The named images are real inputs now, not shape-check placeholders:
         * the tail must repeat the draft's flags and pass frames sized for
         * its own canvas. */
        if (!ref2va && two_pass && params->init_latent && *params->init_latent &&
            keyframe_count) {
            int cached_flags = ctx->conditioning_keyframes;
            int own_flags = (params->first_frame ? 1 : 0) |
                            (params->last_frame ? 2 : 0);
            if (own_flags != cached_flags) {
                h3_set_error(ctx,
                    "a two-pass tail re-encodes its keyframes: repeat the "
                    "draft's --first-frame/--last-frame at the tail canvas");
                goto cleanup;
            }
            int kf_lw = 0, kf_lh = 0;
            h3_latent_canvas(render_width, render_height, &kf_lw, &kf_lh);
            int kf_t = h3_video_encoder_latent_t(1);
            size_t kf_span = (size_t)kf_t * (size_t)kf_lh *
                             (size_t)kf_lw / 4 * 96;
            if (!kf_span || kf_span > SIZE_MAX / keyframe_count ||
                kf_span * keyframe_count > SIZE_MAX / sizeof(float)) {
                h3_set_error(ctx, "keyframe conditioning geometry overflows");
                goto cleanup;
            }
            size_t kf_elements = kf_span * keyframe_count;
            float *fresh = malloc(kf_elements * sizeof(*fresh));
            if (!fresh) {
                h3_set_error(ctx, "out of memory re-encoding keyframes");
                goto cleanup;
            }
            const char *kf_paths[2] = { params->first_frame,
                                        params->last_frame };
            h3_image_fit kf_fits[2] = { H3_IMAGE_FIT_STRETCH,
                                        H3_IMAGE_FIT_COVER };
            int kf_ok = 1;
            for (size_t kf = 0; kf < keyframe_count && kf_ok; kf++) {
                /* Cached flags decide the order: first at 0, last at 1. */
                int which = (cached_flags & 1) ? (int)kf : (int)kf + 1;
                float *pixels = NULL;
                h3_video_latent latent;
                memset(&latent, 0, sizeof(latent));
                kf_ok = h3_ffmpeg_read_image_f32(
                    kf_paths[which], render_width, render_height,
                    kf_fits[which], &pixels, detail, sizeof(detail));
                if (kf_ok)
                    kf_ok = h3_video_vae_encode(
                        vae_path, "h3_shaders.metal", pixels, 1,
                        render_height, render_width,
                        h3_video_encoder_progress_bridge, &progress,
                        &latent, detail, sizeof(detail));
                free(pixels);
                if (kf_ok && (latent.time != kf_t ||
                              latent.height != kf_lh ||
                              latent.width != kf_lw)) {
                    snprintf(detail, sizeof(detail),
                        "keyframe VAE produced unexpected latent geometry");
                    kf_ok = 0;
                }
                if (kf_ok)
                    kf_ok = h3_dit_patchify_video(
                        latent.values, 24, kf_t, kf_lh, kf_lw,
                        fresh + kf * kf_span, kf_span);
                h3_video_latent_free(&latent);
                if (!kf_ok) break;
            }
            if (!kf_ok) {
                free(fresh);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(condition_video_rows);
            condition_video_rows = fresh;
            condition_video_elements = kf_elements;
            fprintf(stderr,
                "h3: re-encoded %zu keyframe condition(s) at %dx%d for the "
                "two-pass tail (cached text/vision kept)\n",
                keyframe_count, render_width, render_height);
        }
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(
            visual_capacity, sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            params->reference_count * sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < params->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            layout_references = calloc(visual_capacity,
                                       sizeof(*layout_references));
            presentations = calloc(params->reference_count,
                                   sizeof(*presentations));
            presentation_timestamps = calloc(
                params->reference_count, sizeof(*presentation_timestamps));
        }
        if (!condition_pixels || !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!layout_references || !presentations ||
                        !presentation_timestamps))) {
            h3_set_error(ctx, "out of memory preparing visual references");
            goto cleanup;
        }
    }
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (progress.cancelled) goto cleanup;
    if (ref2va) {
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                presentations[index].kind = H3_PRESENTATION_AUDIO;
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_ffprobe_visual_size(reference->path,
                                        &source_width, &source_height,
                                        detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (!h3_reference_image_canvas(
                        source_width, source_height,
                        render_width, render_height,
                        params->reference_image_size == H3_REFERENCE_IMAGE_MAX ?
                        2048 : 0, &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference image %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_image_f32(
                        reference->path, media_width, media_height,
                        H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                condition_frames[visual_count] = 1;
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_reference_video_canvas(
                        source_width, source_height,
                        &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference video %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_video_f32(
                        reference->path, media_width, media_height,
                        temporal.frame_count, &condition_pixels[visual_count],
                        &condition_frames[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    h3_set_error(ctx, "reference video vision count overflows");
                    goto cleanup;
                }
                presentation_timestamps[index] = malloc(
                    blocks * sizeof(*presentation_timestamps[index]));
                if (!presentation_timestamps[index]) {
                    h3_set_error(ctx,
                        "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    presentation_timestamps[index][block] =
                        ((double)first + (double)second) / 4.0;
                }
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = presentation_timestamps[index];
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_video_encoder_latent_t(condition_frames[visual_count]),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        size_t total_audio_samples = 0;
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            const char *audio_path = NULL;
            int truncate = 0;
            int max_samples = 32000 * 15;
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                truncate = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                truncate = 1;
            }
            if (!audio_path) continue;
            if (truncate) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    h3_set_error(ctx,
                        "video soundtrack %zu has no decoded video", index + 1);
                    goto cleanup;
                }
                /* The soundtrack's length is independent of the visual frame
                 * count: h3_ffmpeg_read_video_f32 rounds the decoded frames
                 * down to the 5-mod-17 crop lattice (48 -> 39), so deriving
                 * the audio window from condition_frames rejects a genuine
                 * 2-second clip (39*32000/24 = 52000 < 64000). Read the full
                 * audio VAE window instead; h3_ffmpeg_read_audio_f32 still
                 * enforces its own >=2s / <=15s limits on what it decodes. */
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                if (max_samples < 64000) max_samples = 64000;
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
                if (truncate) {
                    /* A video reference's soundtrack is optional. If it is
                     * missing, shorter than the 2-second AudioVAE window, or
                     * otherwise undecodable, drop just the audio and keep the
                     * video reference. layout_references[index].audio_t and
                     * presentations[index].has_audio were zero-initialized,
                     * so no audio span is emitted -- the same path as
                     * --ref-silent-video. Standalone --ref-audio (truncate=0)
                     * is an explicit audio input and still fails loudly. */
                    fprintf(stderr,
                        "h3: warning: reference %zu soundtrack unusable (%s); "
                        "keeping the video reference without audio\n",
                        index + 1, detail);
                    continue;
                }
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                h3_set_error(ctx,
                    "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            h3_audio_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_audio_vae_encode(
                    audio_vae_path, "h3_shaders.metal", pcm, samples,
                    h3_audio_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(pcm);
            if (latent.channels != 32 || latent.stereo != 2 ||
                latent.length < 1 ||
                (size_t)latent.length > SIZE_MAX / 2 / 32) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            size_t elements = (size_t)latent.length * 2 * 32;
            if (condition_audio_elements > SIZE_MAX - elements ||
                condition_audio_elements + elements >
                    SIZE_MAX / sizeof(*condition_audio_rows)) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "reference audio row count overflows");
                goto cleanup;
            }
            float *grown = realloc(
                condition_audio_rows,
                (condition_audio_elements + elements) * sizeof(*grown));
            if (!grown) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "out of memory packing reference audio conditions");
                goto cleanup;
            }
            condition_audio_rows = grown;
            float *rows = condition_audio_rows + condition_audio_elements;
            for (int stereo = 0; stereo < 2; stereo++)
                for (int time = 0; time < latent.length; time++)
                    for (int channel = 0; channel < 32; channel++) {
                        size_t source = ((size_t)channel * 2 +
                                         (size_t)stereo) * latent.length +
                                        (size_t)time;
                        size_t destination = ((size_t)stereo * latent.length +
                                              (size_t)time) * 32 +
                                             (size_t)channel;
                        rows[destination] = latent.values[source];
                    }
            condition_audio_elements += elements;
            total_audio_samples += (size_t)samples;
            layout_references[index].audio_t = latent.length;
            presentations[index].has_audio = 1;
            h3_audio_latent_free(&latent);
            if (progress.cancelled) goto cleanup;
        }
    } else {
        if (params->first_frame) {
            keyframes[keyframe_count++] = 0;
            if (!h3_ffmpeg_read_image_f32(
                    params->first_frame, render_width, render_height,
                    H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        if (params->last_frame) {
            keyframes[keyframe_count++] = temporal.frame_count - 1;
            if (!h3_ffmpeg_read_image_f32(
                    params->last_frame, render_width, render_height,
                    H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        vision_output_count = visual_count;
    }
    if (vision_output_count) {
        vision_outputs = calloc(vision_output_count, sizeof(*vision_outputs));
        if (!vision_outputs) {
            h3_set_error(ctx, "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    if (visual_count) {
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t rows = (size_t)image_latent_t *
                          (size_t)image_latent_h * (size_t)image_latent_w / 4;
            if (rows > SIZE_MAX / 96 ||
                condition_video_elements > SIZE_MAX - rows * 96) {
                h3_set_error(ctx, "condition row count overflows");
                goto cleanup;
            }
            condition_video_elements += rows * 96;
        }
        if (condition_video_elements > SIZE_MAX /
                                       sizeof(*condition_video_rows)) {
            h3_set_error(ctx, "condition storage size overflows");
            goto cleanup;
        }
        condition_video_rows = malloc(condition_video_elements *
                                      sizeof(*condition_video_rows));
        if (!condition_video_rows) {
            h3_set_error(ctx, "out of memory allocating visual condition rows");
            goto cleanup;
        }
        size_t condition_offset = 0;
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t row_elements = (size_t)image_latent_t *
                                  (size_t)image_latent_h *
                                  (size_t)image_latent_w / 4 * 96;
            h3_video_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_video_vae_encode(
                    vae_path, "h3_shaders.metal", condition_pixels[image],
                    condition_frames[image], condition_heights[image],
                    condition_widths[image],
                    h3_video_encoder_progress_bridge, &progress,
                    &latent, detail, sizeof(detail))) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (latent.time != image_latent_t ||
                latent.height != image_latent_h ||
                latent.width != image_latent_w) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx,
                    "visual condition VAE produced unexpected latent geometry");
                goto cleanup;
            }
            float *rows = condition_video_rows + condition_offset;
            if (!h3_dit_patchify_video(
                    latent.values, 24, image_latent_t,
                    image_latent_h, image_latent_w,
                    rows, row_elements)) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "cannot patchify visual condition latent");
                goto cleanup;
            }
            h3_video_latent_free(&latent);
            condition_offset += row_elements;
            if (progress.cancelled) goto cleanup;
        }
        if (condition_offset != condition_video_elements) {
            h3_set_error(ctx, "visual condition packing size mismatch");
            goto cleanup;
        }
        size_t vision_cursor = 0;
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            if (!ref2va ||
                params->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (!h3_vision_encode_bf16(
                        text_path, "h3_shaders.metal", condition_pixels[image],
                        1, condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                if (ref2va)
                    presentations[reference_index].vision =
                        &vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks = presentations[reference_index].vision_count;
                presentations[reference_index].vision =
                    &vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample = first_sample + 1 < samples ?
                                           first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        h3_set_error(ctx,
                            "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int ok = h3_vision_encode_bf16(
                        text_path, "h3_shaders.metal", pair, 2,
                        condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail));
                    free(pair);
                    if (!ok) {
                        h3_set_error(ctx, "%s", detail);
                        goto cleanup;
                    }
                    vision_cursor++;
                    if (progress.cancelled) goto cleanup;
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) goto cleanup;
        }
        if (vision_cursor != vision_output_count) {
            h3_set_error(ctx, "Qwen reference vision count mismatch");
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        int text_ok = ref2va ? h3_multimodal_encode_ref2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                presentations, params->reference_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_multimodal_encode_fl2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        for (size_t image = 0; image < vision_output_count; image++)
            h3_vision_output_free(&vision_outputs[image]);
    } else {
        if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        if (!h3_text_encode_bf16(
                text_path, "h3_shaders.metal", ids, token_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    conditioned = visual_count != 0 || condition_audio_elements != 0;
    if (ctx->cache_enabled) {
        if (!h3_conditioning_cache_store(
                ctx, conditioning_key, &text,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                layout_references, ref2va ? params->reference_count : 0,
                conditioned,
                (params->first_frame ? 1 : 0) | (params->last_frame ? 2 : 0)))
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
        h3_conditioning_disk_store(ctx);
    }
    }
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            conditioning_reference_count,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        /* The shape check that fails here is a canvas check for keyframe runs:
         * a first/last frame latent is shaped by the canvas it was encoded at,
         * so it is the one conditioning a canvas change cannot inherit. */
        h3_set_error(ctx, conditioning_hit && !ref2va ?
            "the cached keyframe conditioning does not fit this canvas: "
            "--first-frame/--last-frame latents are shaped by the canvas they "
            "were encoded at, so both passes of a two-pass pair must keep the "
            "same canvas (Ref2VA references do carry across canvases)" :
            "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (progress.cancelled) goto cleanup;

    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references, conditioning_reference_count};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_sigma_schedule sigmas;
    if (!h3_serving_schedule_build_knots(steps, schedule_shift,
                                         audio_schedule_shift,
                                         has_knots ? knot_grid : NULL,
                                         &sigmas)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    /* Zeroing the audio grid makes every Euler delta zero, so a dumped audio
     * stream survives the second pass untouched and the dialogue recorded by
     * the first pass cannot drift. Pass 2 freezes by default; H3_AUDIO_FROZEN=0
     * explicitly opts out and lets the tail re-denoise the audio. */
    if (h3_audio_is_frozen(params)) {
        for (int index = 0; index <= steps; index++) sigmas.audio[index] = 0.0f;
        fprintf(stderr, "h3: audio stream frozen at the dumped latent"
                        "%s\n", getenv("H3_AUDIO_FROZEN") ?
                " (explicit)" : " (two-pass default)");
    }
    /* Single-pass draft steps: the transformer loads on the configured draft
     * canvas with the draft's slice of the schedule, then swaps mid-run. */
    h3_sigma_schedule draft_sigmas;
    h3_sigma_schedule tail_sigmas;
    memset(&draft_sigmas, 0, sizeof(draft_sigmas));
    memset(&tail_sigmas, 0, sizeof(tail_sigmas));
    have_draft = params->draft_steps > 0;
    int draft_w = 0, draft_h = 0;
    if (have_draft) {
        int canvas_w = params->render_width ? params->render_width : params->width;
        int canvas_h = params->render_height ? params->render_height : params->height;
        if (!h3_draft_canvas(canvas_w, canvas_h, params->draft_width,
                             params->draft_height, &draft_w, &draft_h,
                             detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_layout_spec draft_spec = spec;
        h3_latent_canvas(draft_w, draft_h, &draft_spec.latent_w,
                         &draft_spec.latent_h);
        if (!h3_layout_build(&draft_spec, &draft_layout, detail,
                             sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        draft_sigmas = sigmas;
        draft_sigmas.steps = params->draft_steps;
        int tail = params->steps - params->draft_steps;
        tail_sigmas.steps = tail;
        tail_sigmas.video_shift = sigmas.video_shift;
        tail_sigmas.audio_shift = sigmas.audio_shift;
        for (int index = 0; index <= tail; index++) {
            tail_sigmas.video[index] = sigmas.video[params->draft_steps + index];
            tail_sigmas.audio[index] = sigmas.audio[params->draft_steps + index];
        }
        if (params->preview_denoise)
            fprintf(stderr,
                    "h3: draft steps disable the denoising preview\n");
        if (getenv("H3_DRAFT_DEBUG")) {
            fprintf(stderr, "h3: draft sigma %d steps:", draft_sigmas.steps);
            for (int index = 0; index <= draft_sigmas.steps; index++)
                fprintf(stderr, " %.4f", draft_sigmas.video[index]);
            fprintf(stderr, "\nh3: tail sigma %d steps:", tail_sigmas.steps);
            for (int index = 0; index <= tail_sigmas.steps; index++)
                fprintf(stderr, " %.4f", tail_sigmas.video[index]);
            fprintf(stderr, "\n");
        }
    }
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    h3_stage_mark(&stage_clock, "text and conditioning");
    /* The resident transformer is conditioning-independent, so a reworded
     * prompt only re-runs the token refiner here instead of reloading the
     * checkpoint. */
    int dit_new_text = ctx->dit && (!ctx->dit_conditioning_key ||
        !conditioning_key ||
        strcmp(ctx->dit_conditioning_key, conditioning_key));
    if (ctx->cache_enabled && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        /* A cached transformer may have been left on either canvas by the
         * previous run, so a draft run puts it back on the half canvas instead
         * of only refreshing the conditions. */
        int reused = have_draft ?
            h3_dit_reprepare_layout(
                dit, &draft_layout, &draft_sigmas, 0,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                dit_new_text ? &text : NULL,
                detail, sizeof(detail)) :
            (dit_new_text ?
            h3_dit_reprepare_layout(
                dit, &layout, NULL, 0,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                &text, detail, sizeof(detail)) :
            h3_dit_reset_run(
                dit, condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                detail, sizeof(detail)));
        if (!reused) {
            /* reprepare may already have swapped the layout or run state; a
             * poisoned cache entry would make every later request with this
             * key fail in the same way. Drop it so the next call reloads. */
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            free(ctx->dit_conditioning_key);
            ctx->dit_conditioning_key = NULL;
            dit = NULL;
            dit_is_cached = 0;
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared DiT cache hit\n");
    } else if (conditioned) {
        h3_lora *owned = lora;
        lora = NULL;
        h3_lora *adaln_owned = adaln_lora;
        adaln_lora = NULL;
        dit = h3_dit_load_conditioned(
            dit_path, "h3_shaders.metal", &text,
            have_draft ? &draft_layout : &layout,
            &sigmas, owned, adaln_owned, params->adaln_curve_path,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale, params->cond_aug,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    } else {
        h3_lora *owned = lora;
        lora = NULL;
        h3_lora *adaln_owned = adaln_lora;
        adaln_lora = NULL;
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", &text,
            have_draft ? &draft_layout : &layout,
            &sigmas, owned, adaln_owned, params->adaln_curve_path,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale, params->cond_aug,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_dit_set_reference_strength(dit, params->ref_strength);
    /* Per-reference overrides. A negative weight means "use the global". */
    if (params->reference_count && params->references) {
        float *weights = malloc(params->reference_count * sizeof(*weights));
        if (weights) {
            for (size_t index = 0; index < params->reference_count; index++)
                weights[index] = params->references[index].weight;
            h3_dit_set_reference_weights(dit, weights,
                                         params->reference_count);
            free(weights);
        }
    }
    h3_stage_mark(&stage_clock, "DiT prepared");
    /* A fresh load materialized the whole sigma grid; the draft pass runs the
     * head of it and the canvas swap later takes the tail. */
    if (have_draft && !dit_is_cached &&
        !h3_dit_slice_schedule(dit, &draft_sigmas, 0, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (ctx->cache_enabled && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        char *conditioning_copy = conditioning_key ?
            strdup(conditioning_key) : NULL;
        if (!key_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared DiT key\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            free(ctx->dit_conditioning_key);
            ctx->dit_conditioning_key = conditioning_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    /* Draft steps swap canvas mid-run and reprepare the DiT at the tail, which
     * re-uploads the same packed conditions. Keep them alive until then;
     * cleanup() frees them on every path. */
    if (!have_draft) {
        free(condition_video_rows);
        condition_video_rows = NULL;
        free(condition_audio_rows);
        condition_audio_rows = NULL;
    }
    const float sparse_tau = params->sparse_tau > 0.0f ? params->sparse_tau :
                                                       1.3f;
    /* The threshold is a property of the model, but a short test clip needs a
     * lower one to exercise the routing at all. */
    int sparse_min_tokens = H3_SPARSE_MIN_TOKENS;
    if (getenv("H3_SPARSE_MIN_TOKENS"))
        sparse_min_tokens = atoi(getenv("H3_SPARSE_MIN_TOKENS"));
    if (!h3_dit_set_sparse_attention(
            dit, params->sparse_attention, sparse_tau, params->sparse_start,
            sparse_min_tokens, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && params->sparse_topk > 0.0f &&
        !h3_dit_set_sparse_topk(dit, params->sparse_topk, detail,
                                sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && params->sparse_mass &&
        !h3_dit_set_sparse_mass(dit, 1, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && params->sparse_reblock &&
        !h3_dit_set_sparse_reblock(dit, 1, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && params->sparse_tail_query &&
        !h3_dit_set_sparse_tail_query(dit, 1, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && params->sparse_topk_blocks &&
        !h3_dit_set_sparse_topk_blocks(dit, params->sparse_topk_blocks, detail,
                                       sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && params->sparse_output_head_major &&
        !h3_dit_set_sparse_output_head_major(dit, 1, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->sparse_attention && getenv("H3_SPARSE_STATS"))
        fprintf(stderr, "h3: %s from step %d, %s %.2f, dense below %d tokens; "
                        "query-tail %d, fixed blocks %u, head-major output %d\n",
                params->sparse_topk > 0.0f ? "Spark Top-K" : "Sol-Attn",
                params->sparse_start,
                params->sparse_topk > 0.0f ? "budget" : "tau",
                params->sparse_topk > 0.0f ? (double)params->sparse_topk :
                                             (double)sparse_tau,
                sparse_min_tokens,
                params->sparse_tail_query ||
                getenv("H3_SPARSE_TAIL_QUERY") != NULL,
                params->sparse_topk_blocks,
                params->sparse_output_head_major ||
                getenv("H3_SPARSE_OUTPUT_HEAD_MAJOR") != NULL);
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise && !have_draft && !params->image) {
        h3_progress_emit(&progress, "preview VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "preview VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        live_preview.progress = &progress;
        live_preview.decoder = preview_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = params->width;
        live_preview.output_height = params->height;
        if (progress.cancelled) goto cleanup;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    /* The draft latent lives at the front of the full-canvas buffer. With an
     * explicit draft canvas the ratio need not be exactly 2x, so derive the
     * full count from the delivery latent grid instead of video_count * 4. */
    size_t full_video_count = video_count;
    if (have_draft) {
        full_video_count = (size_t)temporal.video_t * (size_t)latent_h *
                           (size_t)latent_w * 24;
    }
    video = malloc(full_video_count * sizeof(*video));
    audio = malloc(audio_count * sizeof(*audio));
    if (!video || !audio) {
        h3_set_error(ctx, "out of memory allocating joint H3 noise");
        goto cleanup;
    }
    /* The released server initializes each modality from a separate generator
     * carrying the same requested seed. */
    h3_rng video_rng, audio_rng;
    h3_rng_seed(&video_rng, params->seed);
    h3_rng_seed(&audio_rng, params->seed);
    h3_rng_fill_normal(&video_rng, video,
                       have_draft ? video_count : full_video_count);
    h3_rng_fill_normal(&audio_rng, audio, audio_count);
    /* The stochastic solver needs the run seed to redraw noise per step. */
    h3_dit_set_seed(dit, params->seed);
    if (params->init_latent && !h3_seed_from_dump(
            dit, params, sigmas.video[0], sigmas.audio[0], video, video_count,
            audio, audio_count, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (have_draft) {
        /* One load, two canvases: the draft steps run here, then the transformer
         * is rebuilt on the full canvas with the tail of the schedule. */
        if (params->latent_upscaler_path && *params->latent_upscaler_path) {
            upscaler_gpu = h3_gpu_create("h3_shaders.metal", detail,
                                         sizeof(detail));
            if (!upscaler_gpu) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            h3_stage_mark(&stage_clock, "upscaler context");
            if (h3_upscaler2d_is_2d(params->latent_upscaler_path)) {
                char description[256] = {0};
                upscaler2d = h3_upscaler2d_load(params->latent_upscaler_path,
                                                detail, sizeof(detail));
                if (!upscaler2d) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                h3_upscaler2d_describe(upscaler2d, description,
                                       sizeof(description));
                fprintf(stderr, "h3: %s\n", description);
                h3_stage_mark(&stage_clock, "upscaler read");
                if (!h3_upscaler2d_set_gpu(upscaler2d, upscaler_gpu, detail,
                                           sizeof(detail))) {
                    h3_set_error(ctx, "%s",
                                 detail[0] ? detail : "cannot prepare the 2D upscaler");
                    goto cleanup;
                }
            } else {
                upscaler = h3_upscaler_load(params->latent_upscaler_path,
                                            detail, sizeof(detail));
                if (!upscaler) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                h3_stage_mark(&stage_clock, "upscaler read");
                if (!h3_upscaler_set_gpu(upscaler, upscaler_gpu, detail,
                                         sizeof(detail))) {
                    h3_set_error(ctx, "%s",
                                 detail[0] ? detail : "cannot prepare the upscaler");
                    goto cleanup;
                }
            }
        } else {
            fprintf(stderr, "h3: no --latent-upscaler, enlarging the draft "
                            "bilinearly\n");
        }
        h3_stage_mark(&stage_clock, "upscaler ready");
        if (!h3_run_draft_steps(dit, upscaler, upscaler2d,
                                video, audio, video_count,
                                full_video_count,
                                (draft_w ? draft_h / 16 : latent_h / 2),
                                (draft_w ? draft_w / 16 : latent_w / 2),
                                latent_h, latent_w, params->draft_sharpness,
                                &draft_sigmas, params->draft_steps,
                                temporal.video_t, &video_rng, &progress, detail,
                                sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_stage_mark(&stage_clock, "draft steps");
        h3_upscaler_free(upscaler);
        upscaler = NULL;
        h3_upscaler2d_free(upscaler2d);
        upscaler2d = NULL;
        h3_gpu_free(upscaler_gpu);
        upscaler_gpu = NULL;
        if (!h3_dit_reprepare_layout(dit, &layout, &tail_sigmas,
                                     params->draft_steps,
                                     condition_video_rows,
                                     condition_video_elements,
                                     condition_audio_rows,
                                     condition_audio_elements,
                                     NULL, detail, sizeof(detail))) {
            if (dit_is_cached) {
                ctx->dit = NULL;
                free(ctx->dit_key);
                ctx->dit_key = NULL;
                free(ctx->dit_conditioning_key);
                ctx->dit_conditioning_key = NULL;
                dit_is_cached = 0;
            }
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_stage_mark(&stage_clock, "full canvas prepared");
        video_count = h3_dit_video_elements(dit);
        audio_count = h3_dit_audio_elements(dit);
        fprintf(stderr,
                "h3: %d draft steps at %dlatentx%d, %d steps at %dlatentx%d\n",
                params->draft_steps,
                (draft_w ? draft_w / 16 : latent_w / 2),
                (draft_h ? draft_h / 16 : latent_h / 2),
                tail_sigmas.steps, latent_w, latent_h);
    }
    if (!h3_dit_denoise_euler_preview(
            dit, video, audio, params->denoise_reuse,
            h3_dit_progress_bridge, &progress,
            preview_decoder ? h3_deliver_denoise_preview : NULL,
            preview_decoder ? &live_preview : NULL,
            detail, sizeof(detail))) {
        if (!live_preview.failed) h3_set_error(ctx, "%s", detail);
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            free(ctx->dit_conditioning_key);
            ctx->dit_conditioning_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    h3_stage_mark(&stage_clock, "denoise");
    if (params->dump_latent) {
        h3_latent_grid grid;
        h3_dit_latent_grid(dit, &grid);
        float dumped_video_sigma = 0.0f, dumped_audio_sigma = 0.0f;
        h3_dit_sigma_end(dit, &dumped_video_sigma, &dumped_audio_sigma);
        if (!h3_latent_dump(params->dump_latent, &grid, video, audio,
                            dumped_video_sigma, dumped_audio_sigma,
                            detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: dumped the joint latent to %s\n",
                params->dump_latent);
    }
    if (!dit_is_cached) h3_dit_free(dit);
    dit = NULL;
    if (progress.cancelled) goto cleanup;
    /* A still has no soundtrack, so skip the audio VAE entirely. waveform
     * stays zero-initialised and is only consumed by the MP4 writers below. */
    if (!params->still) {
        h3_progress_emit(&progress, "audio VAE", 0, 7);
        if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                                 temporal.audio_t,
                                 h3_audio_vae_progress_bridge, &progress,
                                 &waveform, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    free(audio);
    audio = NULL;
    if (progress.cancelled) goto cleanup;
    if (!preview_decoder && ctx->cache_enabled && !params->image) {
        h3_progress_emit(&progress, "video VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "video VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    int video_ok = preview_decoder ?
        h3_video_vae_decoder_decode(
            preview_decoder, video, temporal.video_t, &frames,
            detail, sizeof(detail)) :
        h3_video_vae_decode(
            vae_path, "h3_shaders.metal", video,
            temporal.video_t, latent_h, latent_w,
            h3_vae_progress_bridge, &progress, &frames,
            detail, sizeof(detail));
    if (!video_ok) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_stage_mark(&stage_clock, "video VAE");
    free(video);
    video = NULL;
    if (progress.cancelled) goto cleanup;
    size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                       (size_t)frames.width * 3;
    rgb8 = h3_rgb_f32_to_u8(frames.rgb, rgb_count);
    if (!rgb8) {
        h3_set_error(ctx, "out of memory converting generated RGB frames");
        goto cleanup;
    }
    int output_width = frames.width;
    int output_height = frames.height;
    if (output_width != params->width || output_height != params->height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb8, frames.frames, output_width, output_height,
                params->width, params->height, &resized)) {
            h3_set_error(ctx, "cannot resize generated RGB frames");
            goto cleanup;
        }
        free(rgb8);
        rgb8 = resized;
        output_width = params->width;
        output_height = params->height;
    }
    if (params->on_frame) {
        size_t frame_bytes = (size_t)output_width * (size_t)output_height * 3;
        /* A still still delivers every decoded frame: the caller scores them
         * and keeps the best one, which beats pinning frame 0. */
        for (int index = 0; index < frames.frames; index++) {
            h3_frame frame = {output_width, output_height, output_width * 3,
                              rgb8 + (size_t)index * frame_bytes,
                              index, frames.frames, -1, 0};
            if (params->on_frame(&frame, params->callback_opaque)) {
                h3_set_error(ctx, "generation cancelled while delivering frame %d",
                             index);
                goto cleanup;
            }
        }
    }
    if (!params->still && params->output_path && *params->output_path) {
        int native_mp4 = getenv("H3_NATIVE_MP4") != NULL;
        int wrote = 0;
        if (native_mp4) {
            h3_progress_emit(&progress, "MP4", 0, frames.frames);
            wrote = h3_mux_write_mp4(
                params->output_path, rgb8, frames.frames, output_width,
                output_height, H3_FPS, waveform.pcm, waveform.samples,
                waveform.channels, waveform.sample_rate,
                detail, sizeof(detail));
            h3_progress_emit(&progress, "MP4", frames.frames, frames.frames);
            if (!wrote)
                fprintf(stderr,
                        "h3: native MP4 writer failed (%s), falling back to "
                        "ffmpeg\n", detail);
        }
        if (!wrote) {
            h3_progress_emit(&progress, "FFmpeg", 0, frames.frames);
            if (!h3_ffmpeg_write_av_rgb24_f32(
                    params->output_path, rgb8, frames.frames, output_width,
                    output_height, H3_FPS, waveform.pcm, waveform.samples,
                    waveform.channels, waveform.sample_rate,
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            h3_progress_emit(&progress, "FFmpeg", frames.frames,
                             frames.frames);
        }

        /* Optional HQ 4x pass: one extra MP4 written from the in-memory decoded
         * frames plus the generated audio. The main output is already on disk,
         * so a failure here is reported but never destroys it. No PPM/PNG
         * staging, no re-decode, and no audio remux. The feed stays float:
         * quantizing the VAE decode to RGB24 first would discard sub-8-bit
         * detail the scaler then amplifies as banding. */
        if (params->superres_mode == H3_SUPERRES_HQ4 &&
            params->superres_output && *params->superres_output) {
            float *sr_pixels = NULL;
            const float *sr_feed = frames.rgb;
            float *sr_resized = NULL;
            if (output_width != frames.width || output_height != frames.height) {
                if (!h3_resize_rgb_f32_high_quality(
                        frames.rgb, frames.frames, frames.width, frames.height,
                        output_width, output_height, &sr_resized)) {
                    h3_set_error(ctx,
                                 "cannot resize frames for super-resolution");
                    goto cleanup;
                }
                sr_feed = sr_resized;
            }
            h3_progress_emit(&progress, "SuperRes", 0, frames.frames);
            if (getenv("H3_SR_FEED_DUMP")) {
                /* Diagnostic: the exact float feed, so an offline probe can
                 * A/B the u8-quantized route against the float route on the
                 * same source. */
                char path[512];
                snprintf(path, sizeof(path), "%s/sr_feed.f32",
                         getenv("H3_SR_FEED_DUMP"));
                FILE *file = fopen(path, "wb");
                if (file) {
                    fwrite(sr_feed, sizeof(float),
                           (size_t)frames.frames * output_width *
                               output_height * 3, file);
                    fclose(file);
                    fprintf(stderr, "h3: super-res feed dumped to %s "
                            "(%dx%d, %d frames)\n", path, output_width,
                            output_height, frames.frames);
                }
            }
            int sr_rc = h3_superres_hq4_f32(sr_feed, frames.frames,
                                            output_width, output_height,
                                            &sr_pixels, detail, sizeof(detail));
            free(sr_resized);
            if (sr_rc != 0) {
                free(sr_pixels);
                h3_set_error(ctx,
                             "super-resolution failed (main output kept): %s",
                             detail);
                goto cleanup;
            }
            h3_progress_emit(&progress, "SuperRes", frames.frames,
                             frames.frames);
            if (!h3_ffmpeg_write_av_rgb_f32(
                    params->superres_output, sr_pixels, frames.frames,
                    output_width * H3_SUPERRES_HQ4_SCALE,
                    output_height * H3_SUPERRES_HQ4_SCALE, H3_FPS,
                    waveform.pcm, waveform.samples, waveform.channels,
                    waveform.sample_rate, params->superres_crf,
                    params->superres_pix_fmt, detail, sizeof(detail))) {
                free(sr_pixels);
                h3_set_error(ctx, "cannot write super-resolved video: %s",
                             detail);
                goto cleanup;
            }
            free(sr_pixels);
            /* Delivery derivative: master -> lanczos down 2x -> CRF 18.
             * The master keeps the detail; the downscale averages out the
             * finest frequencies before the delivery quantizer sees them. */
            if (params->superres_final && *params->superres_final) {
                h3_progress_emit(&progress, "HQ2x", 0, 1);
                if (!h3_ffmpeg_derive_down2(params->superres_output,
                                            params->superres_final, 18,
                                            detail, sizeof(detail))) {
                    h3_set_error(ctx,
                                 "cannot derive the 2x delivery video: %s",
                                 detail);
                    goto cleanup;
                }
                h3_progress_emit(&progress, "HQ2x", 1, 1);
            }
        }
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = params->still ? 1 : frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = params->seed;

cleanup:
    h3_lora_free(lora);
    h3_lora_free(adaln_lora);
    free(conditioning_key);
    free(prepared_key);
    free(decoder_key);
    free(tokenizer_path); free(text_path); free(dit_path); free(vae_path);
    free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    for (size_t image = 0; image < visual_capacity; image++) {
        if (condition_pixels) free(condition_pixels[image]);
    }
    for (size_t image = 0; image < vision_output_count; image++)
        if (vision_outputs) h3_vision_output_free(&vision_outputs[image]);
    for (size_t index = 0; index < params->reference_count; index++)
        if (presentation_timestamps) free(presentation_timestamps[index]);
    free(condition_pixels);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(vision_outputs);
    free(presentations);
    free(presentation_timestamps);
    free(layout_references);
    free(condition_video_rows);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    h3_layout_free(&draft_layout);
    h3_upscaler_free(upscaler);
    h3_gpu_free(upscaler_gpu);
    if (!dit_is_cached) h3_dit_free(dit);
    if (!decoder_is_cached) h3_video_vae_decoder_free(preview_decoder);
    free(video); free(audio); free(rgb8);
    h3_video_frames_free(&frames);
    h3_audio_waveform_free(&waveform);
    return result;
}

void h3_result_free(h3_result *result) {
    free(result);
}
