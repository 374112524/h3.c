#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_cache.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_ffmpeg.h"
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

static char h3_global_error[512];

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
}

void h3_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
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

/* Env knobs that change the DiT structure or the decoder plan are read once
 * per load, so they belong in the cache keys even though they never appear in
 * h3_params. Without them a cached DiT could be reused with a different
 * token-reduction range or tile plan. */
static int h3_structure_key(h3_key *key) {
    const char *const names[] = {
        "H3_TOKEN_REDUCTION_BLOCKS", "H3_TOKEN_REDUCTION_SCALE",
        "H3_TOKEN_REDUCTION_EARLY", "H3_TOKEN_REDUCTION_ATTENTION_ONLY",
        "H3_ATTN_BCAST", "H3_STEP_CACHE", "H3_SKIP_CACHE",
        "H3_VAE_TILE_PIXELS", "H3_VAE_PIPELINE", "H3_DIT_COMMAND_BLOCKS",
        "H3_SIGMA_KNOTS", "H3_AUDIO_FROZEN"
    };
    for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); index++) {
        const char *value = getenv(names[index]);
        if (!h3_key_append(key, "|%s=%s", names[index],
                           value && *value ? value : "-")) return 0;
    }
    return 1;
}

static char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_key key = {0};
    if (!h3_key_append(&key, "mode=%d|prompt=%zu:%s", ref2va,
                       strlen(prompt), prompt)) goto failed;
    if (!ref2va && !params->first_frame && !params->last_frame) return key.text;
    /* The conditioning depends on the canvas only through the size each
     * reference is resampled to, and h3_reference_image_canvas clamps that to
     * the source when the source is smaller than the target area. With such
     * refs the encoder outputs are byte-identical across canvases - verified -
     * so this opt-in lets one pass carry them to another. A conditioning that
     * does not fit the new canvas is still caught by the packing-size check. */
    const char *carry = getenv("H3_COND_CARRY_ACROSS_CANVAS");
    int carry_across = carry && *carry && strcmp(carry, "0");
    if (carry_across) {
        if (!h3_key_append(&key, "|image-size=%d",
                           params->reference_image_size)) goto failed;
    } else if (!h3_key_append(&key, "|render=%dx%d|frames=%d|image-size=%d",
                       render_width, render_height, params->frames,
                       params->reference_image_size)) goto failed;
    if (!h3_key_file(&key, "first", params->first_frame) ||
        !h3_key_file(&key, "last", params->last_frame)) goto failed;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!h3_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_key_file(&key, "media", reference->path) ||
            !h3_key_file(&key, "audio", reference->audio_path)) goto failed;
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
static char *h3_prepared_key(const char *conditioning,
                             const h3_params *params,
                             int render_width, int render_height,
                             int steps, float sigma_shift,
                             float audio_shift, const char *sampler) {
    h3_key key = {0};
    if (!h3_key_append(
            &key,
            "%s|shape=%dx%dx%d|steps=%d|layers=%d|reuse-core=%d|reduce=%d"
            "|row-fc2=%d|reference-rope=%d|ssd-streaming=%d|shift=%.6g/%.6g"
            "|sampler=%s"
            "|slow=%d%d%d%d%d%d%d%d%d%d",
            conditioning, render_width, render_height, params->frames,
            steps, params->dit_layers, params->core_reuse,
            params->token_reduction, params->use_int8_row_fc2,
            params->use_reference_rope,
            params->ssd_streaming, sigma_shift, audio_shift,
            sampler ? sampler : "euler",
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
        int conditioned) {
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
                                 size_t reference_count, int conditioned) {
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

/* The encoder outputs depend on the prompt, the reference media and the render
 * canvas, not on which pass they are used in, so a second process can read them
 * instead of running the Qwen text encoder, the vision encoder and the
 * reference-image video VAE encode again: measured 74 s of a 1344x768 tail.
 * Reads happen whenever H3_COND_CACHE names a directory; filling it stays
 * opt-in through H3_COND_CACHE_WRITE so no run silently writes to disk. */
#define H3_COND_MAGIC 0x4E434F31u /* "1OCN" */
#define H3_COND_VERSION 1u
#define H3_COND_CACHE_ENV "H3_COND_CACHE"
#define H3_COND_WRITE_ENV "H3_COND_CACHE_WRITE"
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
} h3_cond_header;

_Static_assert(sizeof(h3_cond_header) == 56,
               "the conditioning cache header layout is fixed");

static int h3_conditioning_read(FILE *stream, void *buffer, size_t elements,
                                size_t element_size) {
    if (!elements) return 1;
    return buffer && fread(buffer, element_size, elements, stream) == elements;
}

/* A fingerprint of one conditioning set, so a disk round trip can be proven
 * faithful and two fresh encodings can be compared without trusting the
 * sampler, which is not reproducible across runs at these settings. */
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
        !h3_cache_directory_text(H3_COND_CACHE_ENV, "h3-cond-v1|", identity,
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
                               (int)header.conditioned)) {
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
    if (!h3_cache_env_flag(H3_COND_WRITE_ENV) || !ctx->conditioning_key ||
        !ctx->conditioning_values || !ctx->conditioning_tokens) return;
    char directory[640], path[832], temporary[848], reason[256] = "";
    if (!h3_cache_directory_text(H3_COND_CACHE_ENV, "h3-cond-v1|",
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
        (uint32_t)(ctx->conditioning_tags ? 1 : 0)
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
        fprintf(stderr, "h3: conditioning written to the disk cache "
                "(fingerprint %016llx | text %016llx refs %016llx audio "
                "%016llx meta %016llx)\n",
                (unsigned long long)h3_conditioning_fingerprint(ctx),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 0),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 1),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 2),
                (unsigned long long)h3_conditioning_fingerprint_part(ctx, 3));
        return;
    }
    remove(temporary);
}

static void h3_augment_span(float *values, size_t count, uint64_t seed) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    for (size_t index = 0; index < count; index++)
        values[index] = 0.999f * values[index] +
                        0.001f * h3_rng_normal(&rng);
}

static int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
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
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, params->seed + 1);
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
    if (params->frames < 5 || h3_align_frame_count(params->frames) > 362) {
        h3_set_error(ctx, "frames must align within the released 5..362 range");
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
    if (params->denoise_reuse < 1 || params->denoise_reuse > 3) {
        h3_set_error(ctx, "denoise reuse must be in [1, 3]");
        return 0;
    }
    if (params->dit_layers < H3_MIN_DIT_LAYERS ||
        params->dit_layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [35, 50]");
        return 0;
    }
    if (params->core_reuse < 1 || params->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (params->token_reduction != 0 && params->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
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
    if (!(params->lora_scale > 0.0f) || params->lora_scale > 8.0f) {
        h3_set_error(ctx, "the LoRA scale must be greater than zero and at "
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
     * second pass only makes sense against a readable dump, and freezing the
     * audio with nothing to carry would leave it as pure noise. */
    const char *frozen_audio = getenv("H3_AUDIO_FROZEN");
    int audio_frozen = frozen_audio && *frozen_audio &&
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
    } else if (params->refine_pixels) {
        h3_set_error(ctx, "--refine-pixels needs --init-latent to round-trip");
        return 0;
    }
    if (audio_frozen && !(params->init_latent && *params->init_latent)) {
        h3_set_error(ctx, "H3_AUDIO_FROZEN needs --init-latent to carry; "
                     "otherwise the audio stream would stay noise");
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

/* Round-trip a dumped latent through the video VAE so the resolution change
 * happens on the image manifold: decode at the source canvas, resample in
 * pixel space, re-encode at this run's canvas. Interpolating the latent
 * directly leaves off-manifold structure that the tail steps render as strokes.
 * On success the caller owns latent->values through h3_video_latent_free. */
static int h3_latent_refine_pixels(const char *vae_path, const float *source,
                                   const h3_latent_grid *from,
                                   int target_width, int target_height,
                                   int target_latent_time,
                                   h3_video_vae_progress progress,
                                   void *opaque, h3_video_latent *latent,
                                   char *error, size_t error_size) {
    h3_video_frames frames = {0};
    uint8_t *packed = NULL, *resized = NULL;
    float *pixels = NULL;
    int frame_count = 0, source_width = 0, source_height = 0;
    memset(latent, 0, sizeof(*latent));
    if (!h3_video_vae_decode(vae_path, "h3_shaders.metal", source,
                             from->video_t, from->video_h, from->video_w,
                             progress, opaque, &frames, error, error_size))
        return 0;
    frame_count = frames.frames;
    source_height = frames.height;
    source_width = frames.width;
    size_t source_pixels = (size_t)frame_count * (size_t)source_height *
                           (size_t)source_width * 3;
    packed = malloc(source_pixels);
    if (!packed) {
        h3_video_frames_free(&frames);
        snprintf(error, error_size, "out of memory packing refined frames");
        return 0;
    }
    for (size_t index = 0; index < source_pixels; index++) {
        float value = frames.rgb[index];
        if (value <= 0.0f) value = 0.0f;
        if (value >= 1.0f) value = 1.0f;
        packed[index] = (uint8_t)(value * 255.0f + 0.5f);
    }
    h3_video_frames_free(&frames);
    if (!h3_resize_rgb24_high_quality(packed, frame_count, source_width,
                                      source_height, target_width,
                                      target_height, &resized) || !resized) {
        free(packed);
        if (error && error_size)
            snprintf(error, error_size, "cannot resample frames for refinement");
        return 0;
    }
    free(packed);
    size_t area = (size_t)target_height * (size_t)target_width;
    if (area > SIZE_MAX / 3 / (size_t)frame_count) {
        free(resized);
        snprintf(error, error_size, "refinement canvas is too large");
        return 0;
    }
    pixels = malloc((size_t)3 * (size_t)frame_count * area * sizeof(*pixels));
    if (!pixels) {
        free(resized);
        snprintf(error, error_size, "out of memory staging refined pixels");
        return 0;
    }
    /* The encoder wants channel-major [3][time][height][width] in [0, 1]. */
    for (int frame = 0; frame < frame_count; frame++)
        for (size_t pixel = 0; pixel < area; pixel++) {
            const uint8_t *rgb = resized + ((size_t)frame * area + pixel) * 3;
            size_t plane = (size_t)frame * area + pixel;
            size_t stride = (size_t)frame_count * area;
            pixels[plane] = (float)rgb[0] * (1.0f / 255.0f);
            pixels[stride + plane] = (float)rgb[1] * (1.0f / 255.0f);
            pixels[2 * stride + plane] = (float)rgb[2] * (1.0f / 255.0f);
        }
    free(resized);
    /* The released video VAE is temporally asymmetric: the decoder maps the
     * DiT's 2+5k latent frames onto a 5+17k frame cadence, while one encode of
     * the whole clip collapses it to (frames+3)/4. Encoding a 5-frame head and
     * then 17-frame groups reproduces the DiT's temporal grid exactly. */
    h3_video_encoder *encoder = h3_video_encoder_load(
        vae_path, "h3_shaders.metal", error, error_size);
    if (!encoder) {
        free(pixels);
        if (error && error_size && !*error)
            snprintf(error, error_size, "cannot load the visual encoder");
        return 0;
    }
    size_t plane = (size_t)target_height * (size_t)target_width;
    size_t latent_area = (size_t)(target_height / 16) * (size_t)(target_width / 16);
    size_t channels = 24;
    if (target_latent_time < 1 ||
        latent_area > SIZE_MAX / channels / (size_t)target_latent_time) {
        h3_video_encoder_free(encoder);
        free(pixels);
        snprintf(error, error_size, "refinement canvas is too large");
        return 0;
    }
    float *values = calloc(channels * (size_t)target_latent_time * latent_area,
                           sizeof(*values));
    int frame_offset = 0, latent_offset = 0, ok = values != NULL;
    if (!ok && error && error_size)
        snprintf(error, error_size, "out of memory assembling the refined latent");
    while (ok && frame_offset < frame_count) {
        int chunk = frame_offset == 0 ? 5 : 17;
        if (frame_offset + chunk > frame_count) chunk = frame_count - frame_offset;
        float *slice = malloc((size_t)3 * (size_t)chunk * plane * sizeof(*slice));
        if (!slice) {
            ok = 0;
            if (error && error_size)
                snprintf(error, error_size, "out of memory slicing refinement frames");
            break;
        }
        for (int channel = 0; channel < 3; channel++)
            memcpy(slice + (size_t)channel * chunk * plane,
                   pixels + ((size_t)channel * frame_count + frame_offset) * plane,
                   (size_t)chunk * plane * sizeof(*slice));
        h3_video_latent part = {0};
        ok = h3_video_encoder_encode(encoder, slice, chunk, target_height,
                                     target_width, progress, opaque, &part,
                                     error, error_size);
        free(slice);
        if (ok && (size_t)part.height * (size_t)part.width != latent_area) {
            ok = 0;
            snprintf(error, error_size,
                     "a refined chunk is %dx%d latent, expected %dx%d",
                     part.width, part.height,
                     (int)(target_width / 16), (int)(target_height / 16));
        }
        if (ok && latent_offset + part.time > target_latent_time) {
            ok = 0;
            snprintf(error, error_size, "the refined latent has too many frames");
        }
        if (ok) {
            for (size_t channel = 0; channel < channels; channel++)
                memcpy(values + (channel * target_latent_time + latent_offset) *
                           latent_area,
                       part.values + channel * (size_t)part.time * latent_area,
                       (size_t)part.time * latent_area * sizeof(*values));
            latent_offset += part.time;
        }
        h3_video_latent_free(&part);
        frame_offset += chunk;
    }
    h3_video_encoder_free(encoder);
    free(pixels);
    if (ok && latent_offset != target_latent_time) {
        ok = 0;
        if (error && error_size)
            snprintf(error, error_size,
                     "the refined latent has %d frames, expected %d",
                     latent_offset, target_latent_time);
    }
    if (!ok) {
        free(values);
        return 0;
    }
    latent->time = target_latent_time;
    latent->height = target_height / 16;
    latent->width = target_width / 16;
    latent->values = values;
    return 1;
}

/* Seed a second pass from a dumped joint latent. The video grid is bilinearly
 * refined to this run's canvas and both streams are re-noised to their first
 * sigma with the caller's already filled noise, so the released single-pass
 * path never reaches this function. Time and channel shapes must match: only
 * the spatial canvas is allowed to grow. */
static int h3_seed_from_dump(const h3_dit *dit, const h3_params *params,
                             float video_sigma, float audio_sigma,
                             const char *vae_path,
                             h3_video_vae_progress progress, void *opaque,
                             float *video, size_t video_elements,
                             float *audio, size_t audio_elements,
                             char *error, size_t error_size) {
    h3_latent_grid source, target;
    float *clean_video = NULL, *clean_audio = NULL;
    float *resampled = NULL;
    h3_video_latent refined = {0};
    if (error && error_size) error[0] = '\0';
    if (!h3_latent_load(params->init_latent, &source, &clean_video,
                        &clean_audio, error, error_size)) return 0;
    h3_dit_latent_grid(dit, &target);
    int ok = source.video_channels == target.video_channels &&
        source.video_t == target.video_t &&
        source.audio_channels == target.audio_channels &&
        source.audio_streams == target.audio_streams &&
        source.audio_t == target.audio_t &&
        h3_latent_audio_elements(&source) == audio_elements;
    /* SelfLift's paired lift: the direct latent resample is cheap but leaves
     * the image manifold, the pixel-VAE anchor stays on it but costs a decode
     * and an encode. Their residual is the artifact-risk map, so with rho above
     * zero both are built and only the most disagreeing locations are pulled
     * towards the anchor. rho = 0 with --refine-pixels is the pure anchor and
     * rho = 0 without it is the pure direct lift. */
    float rho = params->lift_rho;
    float w_min = params->lift_wmin > 0.0f ? params->lift_wmin : 0.5f;
    float w_max = params->lift_wmax > 0.0f ? params->lift_wmax : 1.0f;
    h3_latent_grid lifted = source;
    lifted.video_h = target.video_h;
    lifted.video_w = target.video_w;
    float *direct = NULL, *anchor = NULL;
    if (ok && (!params->refine_pixels || rho > 0.0f)) {
        direct = h3_latent_resample_video(clean_video, &source,
                                          target.video_h, target.video_w);
        ok = direct != NULL;
    }
    if (ok && (params->refine_pixels || rho > 0.0f)) {
        ok = h3_latent_refine_pixels(vae_path, clean_video, &source,
                                     target.video_w * 16, target.video_h * 16,
                                     target.video_t, progress, opaque, &refined,
                                     error, error_size);
        if (ok && (refined.time != target.video_t ||
                   refined.height != target.video_h ||
                   refined.width != target.video_w)) {
            if (error && error_size)
                snprintf(error, error_size,
                         "the refined latent is %dx%dx%d, expected %dx%dx%d",
                         refined.time, refined.height, refined.width,
                         target.video_t, target.video_h, target.video_w);
            ok = 0;
        }
        if (ok) {
            anchor = refined.values;
            refined.values = NULL;
        }
        h3_video_latent_free(&refined);
    }
    if (ok && rho > 0.0f && direct && anchor) {
        float weight = h3_latent_consistency_lift(direct, direct, anchor,
                                                 &lifted, rho, w_min, w_max);
        if (weight < 0.0f) {
            ok = 0;
            if (error && error_size)
                snprintf(error, error_size, "the consistency lift failed");
        } else {
            fprintf(stderr, "h3: consistency lift corrected the top %.0f%% of "
                    "locations at mean weight %.2f\n", rho * 100.0f, weight);
            free(anchor);
            anchor = NULL;
        }
    }
    if (ok) {
        resampled = direct ? direct : anchor;
        direct = NULL;
        anchor = NULL;
    }
    free(direct);
    free(anchor);
    if (ok && h3_latent_video_elements(&target) != video_elements) ok = 0;
    if (ok) {
        if (video_sigma >= 0.9999f)
            fprintf(stderr, "h3: warning: the schedule starts at sigma 1, so "
                    "the dumped latent is discarded; give --knots a first "
                    "value below 1000\n");
        h3_latent_mix_noise(video, resampled, video, video_elements,
                            video_sigma);
        h3_latent_mix_noise(audio, clean_audio, audio, audio_elements,
                            audio_sigma);
        fprintf(stderr,
                "h3: second pass seeded from %s (%dx%d -> %dx%d latent%s, "
                "video sigma %.4f, audio sigma %.4f)\n", params->init_latent,
                source.video_w, source.video_h, target.video_w,
                target.video_h, params->refine_pixels ? " via VAE round-trip" : "",
                video_sigma, audio_sigma);
    } else if (error && error_size && !*error)
        snprintf(error, error_size,
                 "the dumped latent does not match this run's shape");
    free(resampled);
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
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = params->reference_count != 0;
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0};
    h3_lora *lora = NULL;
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
                "h3: LoRA %s: %zu adapters, alpha %.4g, scale %.4g\n",
                params->lora_path, h3_lora_adapter_count(lora),
                h3_lora_alpha(lora), h3_lora_scale(lora));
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
            h3_set_error(ctx,
                         "H3_SIGMA_KNOTS must be %d strictly descending "
                         "timesteps from 1000 down to 0, got: %s",
                         steps + 1, knots_env);
            return NULL;
        }
        has_knots = 1;
        fprintf(stderr, "h3: sampling %d steps on the knot grid %s\n",
                steps, knots_env);
        if (knot_grid[0] != 1000.0f && !params->init_latent) {
            h3_lora_free(lora);
            h3_set_error(ctx, "a knot grid starting below 1000 needs "
                         "--init-latent to re-noise, got: %s", knots_env);
            return NULL;
        }
        if (knot_grid[steps] != 0.0f && !params->dump_latent) {
            h3_lora_free(lora);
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
    prepared_key = h3_prepared_key(
        conditioning_key, params, render_width, render_height, steps,
        schedule_shift, audio_schedule_shift, sampler);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    /* The decoder caches its weights in the requested compute mode. */
    const char *vae_env = getenv("H3_VAE_COMPUTE_MODE");
    const char *decoder_mode = vae_env && !strcmp(vae_env, "bf16") ?
        "bf16" : "f32";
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
    char detail[512];
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? params->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        if (!ref2va) {
            if (params->first_frame) keyframes[keyframe_count++] = 0;
            if (params->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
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
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                if (max_samples < 64000) {
                    h3_set_error(ctx,
                        "video soundtrack %zu requires at least 2 seconds; "
                        "request at least 56 output frames", index + 1);
                    goto cleanup;
                }
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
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
                conditioned))
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
        h3_conditioning_disk_store(ctx);
    }
    }
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (progress.cancelled) goto cleanup;

    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references,
                           ref2va ? params->reference_count : 0};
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
     * the first pass cannot drift. */
    const char *frozen_audio = getenv("H3_AUDIO_FROZEN");
    if (frozen_audio && *frozen_audio && strcmp(frozen_audio, "0")) {
        for (int index = 0; index <= steps; index++) sigmas.audio[index] = 0.0f;
        fprintf(stderr, "h3: audio stream frozen at the dumped latent\n");
    }
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    if (ctx->cache_enabled && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        if (!h3_dit_reset_run(
                dit, condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared DiT cache hit\n");
    } else if (conditioned) {
        h3_lora *owned = lora;
        lora = NULL;
        dit = h3_dit_load_conditioned(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas, owned,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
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
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas, owned,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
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
    if (ctx->cache_enabled && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        if (!key_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared DiT key\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise) {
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
    video = malloc(video_count * sizeof(*video));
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
    h3_rng_fill_normal(&video_rng, video, video_count);
    h3_rng_fill_normal(&audio_rng, audio, audio_count);
    /* The stochastic solver needs the run seed to redraw noise per step. */
    h3_dit_set_seed(dit, params->seed);
    if (params->init_latent && !h3_seed_from_dump(
            dit, params, sigmas.video[0], sigmas.audio[0], vae_path,
            h3_vae_progress_bridge, &progress, video, video_count,
            audio, audio_count, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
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
            dit_is_cached = 0;
        }
        goto cleanup;
    }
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
    h3_progress_emit(&progress, "audio VAE", 0, 7);
    if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                             temporal.audio_t, h3_audio_vae_progress_bridge,
                             &progress, &waveform, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(audio);
    audio = NULL;
    if (progress.cancelled) goto cleanup;
    if (!preview_decoder && ctx->cache_enabled) {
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
    if (params->output_path && *params->output_path) {
        h3_progress_emit(&progress, "FFmpeg", 0, frames.frames);
        if (!h3_ffmpeg_write_av_rgb24_f32(
                params->output_path, rgb8, frames.frames, output_width,
                output_height, H3_FPS, waveform.pcm, waveform.samples,
                waveform.channels, waveform.sample_rate,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "FFmpeg", frames.frames, frames.frames);
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = params->seed;

cleanup:
    h3_lora_free(lora);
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
