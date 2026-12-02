#include "h3_dit.h"

#include "h3_cache.h"
#include "h3_dit_schedule.h"
#include "h3_reblock.h"
#include "h3_sparse.h"
#include "h3_weights.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static uint32_t sparse_topk_blocks_from_env(void) {
    const char *value = getenv("H3_SPARSE_TOPK_BLOCKS");
    if (!value || !*value) return 0;
    char *end = NULL;
    const unsigned long blocks = strtoul(value, &end, 10);
    return end != value && *end == '\0' && blocks <= UINT32_MAX
        ? (uint32_t)blocks : 0;
}

enum {
    TEXT_DIM = 5120,
    HIDDEN = 5376,
    HEADS = 56,
    HEAD_DIM = 128,
    INNER = HEADS * HEAD_DIM,
    FFN = 14336,
    VIDEO_CHANNELS = 24,
    VIDEO_PATCH = 96,
    AUDIO_CHANNELS = 32,
    AUDIO_STREAMS = 2,
    ROPE_FREQS = 16,
    ROPE_HALF = 48,
    SLOTS = 6,
    FINAL_SLOTS = 2,
    /* PDD fuses the head bank into one projection per denoising block; the
     * trained checkpoints use 4 or 8, so 16 leaves room for custom grids. */
    H3_DIT_PDD_MAX_BLOCKS = 16
};

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *qkv_int8;
    h3_gpu_tensor *qkv_scales;
    h3_gpu_tensor *q_norm;
    h3_gpu_tensor *k_norm;
    h3_gpu_tensor *out;
    h3_gpu_tensor *out_int8;
    h3_gpu_tensor *out_scales;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *fc2;
    h3_gpu_tensor *fc1_int8;
    h3_gpu_tensor *fc1_scales;
    h3_gpu_tensor *fc2_int8;
    h3_gpu_tensor *fc2_scales;
} h3_dit_block;

enum {
    STREAM_QKV,
    STREAM_OUT,
    STREAM_FC1,
    STREAM_FC2,
    STREAM_MATRICES
};

typedef struct {
    const char *path;
    uint64_t file_offset;
    size_t elements;
    unsigned field;
} h3_dit_stream_source;

typedef struct {
    h3_dit_stream_source sources[STREAM_MATRICES];
} h3_dit_stream_layer;

struct h3_dit {
    h3_gpu *gpu;
    h3_weight_store *weights;
    h3_weight_store *adaln_weights;
    h3_dit_schedule *schedule;
    /* Set when `schedule` is a slice of a whole-grid schedule, which the dit
     * keeps alive for the second pass of a draft run. */
    h3_dit_schedule *schedule_owner;
    h3_lora *lora;
    h3_lora *adaln_lora;
    /* Pre-quantized block cache (H3_INT8_CACHE): see int8_cache_restore. */
    char int8_cache_dir[640];
    int int8_cache_ready;
    int int8_cache_write;
    int fused_mlp;
    int nax_mlp;
    int int8_mlp;
    int int8_qkv;
    int int8_attention_out;
    int skip_cache_sampler;
    float skip_cache_threshold;
    unsigned skip_cache_warmup;
    unsigned skip_cache_tail;
    h3_gpu_tensor *skip_prev_x;
    h3_gpu_tensor *skip_cur_x;
    h3_gpu_tensor *skip_partials_a;
    h3_gpu_tensor *skip_partials_b;
    float *skip_host_a;
    float *skip_host_b;
    int heun_sampler;
    h3_gpu_tensor *heun_video_x;
    h3_gpu_tensor *heun_audio_x;
    /* Stochastic renoise solver: projects to the clean estimate each step and
     * re-noises it with fresh Gaussian noise, matching the released Flex
     * schedule. Noise is generated on the host with the run's own generators
     * and uploaded per step, so a repeated seed repeats the trajectory. */
    int renoise_sampler;
    uint64_t run_seed;
    h3_gpu_tensor *renoise_video_noise;
    h3_gpu_tensor *renoise_audio_noise;
    float *renoise_host_video;
    float *renoise_host_audio;
    h3_rng renoise_video_rng;
    h3_rng renoise_audio_rng;
    int broadcast_attention;
    uint32_t broadcast_k;
    h3_gpu_tensor *broadcast_cache;
    unsigned char *broadcast_valid;
    h3_gpu_tensor *step_cache_partials_x;
    h3_gpu_tensor *step_cache_partials_v;
    float *step_cache_host_x;
    float *step_cache_host_v;
    int keep_bf16_qkv;
    int keep_bf16_attention_out;
    int use_slower_row_major_attention_output;
    int use_slower_unfused_int8_inputs;
    int use_slower_unfused_qkv_rope;
    int use_slower_scalar_qkv_rms;
    int use_slower_uncached_int8_scales;
    int use_slower_dynamic_fc1_k;
    int use_slower_grouped_quantizer;
    int use_int8_row_fc2;
    int ssd_streaming;
    int keep_bf16_mlp;
    int activation_aliases;
    int fused_patch_projection;
    int fused_patch_pack;
    /* Sol-Attn: the plan over the current canvas, rebuilt when the canvas
     * changes, plus the knobs that decide when it runs. */
    h3_sparse_plan *sparse;
    h3_reblock *reblock;
    int sparse_enabled;
    float sparse_tau;
    /* 0 keeps Sol-Attn's tau rule; (0, 1] selects Spark-style fixed-budget
     * Top-K routing with this fraction of key tiles. */
    float sparse_topk;
    int sparse_mass;
    int reblock_enabled;
    int sparse_tail_query;
    uint32_t sparse_topk_blocks;
    int sparse_output_head_major;
    int sparse_start;
    int sparse_min_tokens;
    /* Experimental block-level sparse floor: blocks below this index stay
     * dense even when Sol-Attn is on. 0 (default) keeps the original behaviour
     * where every eligible block may route. Set H3_SPARSE_BLOCK_START to skip
     * the leading blocks — e.g. 30 leaves only block 30..49 routed so the
     * sparse window sits entirely after the token-reduction merge window. */
    unsigned sparse_block_start;
    int token_reduction;
    int token_reduction_active;
    int token_reduction_attention_only;
    unsigned token_reduction_begin;
    unsigned token_reduction_end;
    unsigned token_reduction_early_steps;
    unsigned token_reduction_early_end;
    /* Denoiser-step window the reduction is active on. Default [0, UINT32_MAX)
     * covers every step (bit-identical); H3_TOKEN_REDUCTION_STEPS narrows it to
     * a subset of steps within a token-reduction run (e.g. only the tail).
     * Sol-Attn can be enabled at the same time: it is skipped inside the
     * merged blocks and still runs on the full grid outside them. */
    unsigned token_reduction_step_begin;
    unsigned token_reduction_step_end;
    /* Generalized N:1 grouping. group=2 keeps the original uint2 pair path.
     * group>2 (or a similarity map override) routes through the group kernels
     * with an explicit [row, stride] source table and per-row counts. */
    unsigned token_reduction_group;
    int token_reduction_grouped;
    float token_reduction_scale;
    float spatial_rope_scale;
    /* Ref2VA reference strength: scales the value rows of the ordered
     * reference blocks inside self-attention (ComfyUI reference_strength).
     * 1.0 leaves the exact reference path untouched. */
    float ref_strength;
    /* Per-reference strength overrides, indexed by reference order. -1 means
     * "use the global ref_strength"; sized by set_reference_weights(). */
    float *ref_weights;
    size_t ref_weight_count;
    /* Condition determinism (ComfyUI visual_cond_noise_aug). Stored so a
     * canvas/prompt reprepare can rebuild the schedule with the same pin. */
    float cond_aug;
    int bf16_final;
    unsigned core_reuse_interval;
    unsigned core_forward_count;
    int core_residual_ready;
    unsigned active_block_count;
    uint8_t block_active[H3_DIT_BLOCKS];
    h3_layout layout;
    h3_sigma_schedule sigmas;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    uint32_t text_rows;
    /* The prompt's modality tags, owned here so a canvas swap can rebuild the
     * per-step modulation row maps without the text embedding. */
    uint8_t *text_tags;
    uint32_t video_condition_rows;
    uint32_t audio_condition_rows;
    uint32_t audio_rows;
    uint32_t video_rows;
    uint32_t video_total_rows;
    uint32_t audio_total_rows;
    uint32_t audio_target_start;
    uint32_t video_target_start;
    uint32_t sequence;
    uint32_t reduced_sequence;
    uint32_t reduced_video_rows;
    uint32_t token_baseline_rows;
    h3_gpu_tensor *refined_text;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *reduced_rope_cos;
    h3_gpu_tensor *reduced_rope_sin;
    h3_gpu_tensor **row_maps;
    h3_gpu_tensor **reduced_row_maps;
    h3_gpu_tensor **final_audio_maps;
    h3_gpu_tensor **final_video_maps;
    h3_gpu_tensor *video_patch_w;
    h3_gpu_tensor *video_patch_b;
    h3_gpu_tensor *audio_patch_w;
    h3_gpu_tensor *audio_patch_b;
    h3_dit_block blocks[H3_DIT_BLOCKS];
    h3_dit_block stream_slots[2];
    h3_dit_stream_layer stream_layers[H3_DIT_BLOCKS];
    unsigned stream_ready_layer;
    unsigned stream_ready_slot;
    uint64_t stream_bytes;
    double stream_read_seconds;
    double stream_wait_seconds;
    h3_gpu_tensor *final_norm;
    h3_gpu_tensor *final_video_w;
    h3_gpu_tensor *final_video_b;
    h3_gpu_tensor *final_audio_w;
    h3_gpu_tensor *final_audio_b;
    /* PDD (Parallel Decoding Distillation) head bank: one fused final
     * projection per denoising block. `pdd_heads` is zero when the loaded LoRA
     * carries no bank or when the sampler grid is off the trained intervals. */
    int pdd_heads;
    int pdd_fine_steps;
    float pdd_video_shift;
    float pdd_audio_shift;
    float pdd_video_bounds[H3_DIT_PDD_MAX_BLOCKS + 1];
    h3_gpu_tensor *pdd_video_w[H3_DIT_PDD_MAX_BLOCKS];
    h3_gpu_tensor *pdd_video_b[H3_DIT_PDD_MAX_BLOCKS];
    h3_gpu_tensor *pdd_audio_w[H3_DIT_PDD_MAX_BLOCKS];
    h3_gpu_tensor *pdd_audio_b[H3_DIT_PDD_MAX_BLOCKS];
    h3_gpu_tensor *video_input;
    h3_gpu_tensor *audio_input;
    h3_gpu_tensor *video_projected_f32;
    h3_gpu_tensor *audio_projected_f32;
    h3_gpu_tensor *video_projected;
    h3_gpu_tensor *audio_projected;
    h3_gpu_tensor *video_projection_map;
    h3_gpu_tensor *audio_projection_map;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *core_input;
    h3_gpu_tensor *core_residual;
    h3_gpu_tensor *mod_attention;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *attention_heads;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *token_pool_pairs;
    /* Generalized grouping tables: sources is [reduced_sequence, group]
     * u32, counts is [reduced_sequence] u32. NULL when group == 2. */
    h3_gpu_tensor *token_group_sources;
    h3_gpu_tensor *token_group_counts;
    /* Host-side grouping tables, consumed by prepare_token_reduction_maps and
     * released immediately after upload. `stride` entries per reduced row. */
    uint32_t *group_source_host;
    uint32_t *group_count_host;
    uint32_t group_stride;
    h3_gpu_tensor *token_baseline_indices;
    h3_gpu_tensor *token_expand_parents;
    h3_gpu_tensor *token_branch;
    h3_gpu_tensor *token_key_pool;
    h3_gpu_tensor *token_value_pool;
    h3_gpu_tensor *token_original;
    int token_original_in_qkv;
    size_t token_original_offset;
    size_t token_baseline_offset;
    h3_gpu_tensor *mod_mlp;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *mlp_output;
    h3_gpu_tensor *int8_activation;
    h3_gpu_tensor *int8_activation_scales;
    h3_gpu_tensor *final_audio_input;
    h3_gpu_tensor *final_video_input;
    h3_gpu_tensor *final_audio_inverse;
    h3_gpu_tensor *final_video_inverse;
    h3_gpu_tensor *final_audio_norm;
    h3_gpu_tensor *final_video_norm;
    h3_gpu_tensor *final_audio_f32;
    h3_gpu_tensor *final_video_f32;
    h3_gpu_tensor *audio_output;
    h3_gpu_tensor *video_output;
    h3_gpu_tensor *audio_output_bf16;
    h3_gpu_tensor *video_output_bf16;
    h3_gpu_tensor *previous_audio_velocity;
    h3_gpu_tensor *previous_video_velocity;
};

static void free_run_state(h3_dit *dit);

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static unsigned command_block_interval(const h3_dit *dit) {
    const char *value = getenv("H3_DIT_COMMAND_BLOCKS");
    if (value && *value) {
        char *end = NULL;
        long parsed = strtol(value, &end, 10);
        return end != value && !*end && parsed >= 0 &&
               parsed <= H3_DIT_BLOCKS ? (unsigned)parsed : 0;
    }
    /* Eight blocks per command buffer measured 19-26% faster than per-block
     * continues on an M5 Pro with bit-identical output: batching keeps the
     * GPU fed while the CPU encodes the next group, and the per-block case
     * paid a large encode cost at long sequences. A forward with fewer active
     * blocks still needs an interior boundary, otherwise the CPU encodes the
     * whole stack before the GPU starts. */
    if (h3_gpu_is_m5(dit->gpu)) {
        if (dit->active_block_count < 8u)
            return (dit->active_block_count + 1u) / 2u;
        return 8u;
    }
    return dit->active_block_count == H3_DIT_BLOCKS ? 30u : 0u;
}

static int gpu_op(h3_dit *dit, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(dit->gpu));
    return 0;
}

#define DIT_OP_PROFILE_SLOTS 48
static const char *dit_op_profile_labels[DIT_OP_PROFILE_SLOTS];
static double dit_op_profile_seconds[DIT_OP_PROFILE_SLOTS];
static double dit_op_profile_gpu_seconds[DIT_OP_PROFILE_SLOTS];
static double dit_op_profile_wait_seconds[DIT_OP_PROFILE_SLOTS];
static unsigned long dit_op_profile_calls[DIT_OP_PROFILE_SLOTS];

static int dit_op_profile_enabled(void) {
    return getenv("H3_DIT_OP_PROFILE") != NULL;
}

static int dit_op_gpu_profile_enabled(void) {
    return getenv("H3_DIT_OP_GPU_PROFILE") != NULL;
}

static double dit_op_profile_now(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

static void dit_op_profile_record(const char *label, double started) {
    if (started == 0.0 || !label) return;
    int slot = -1;
    for (int i = 0; i < DIT_OP_PROFILE_SLOTS; i++) {
        if (dit_op_profile_labels[i] &&
            !strcmp(dit_op_profile_labels[i], label)) {
            slot = i;
            break;
        }
    }
    if (slot < 0)
        for (int i = 0; i < DIT_OP_PROFILE_SLOTS; i++)
            if (!dit_op_profile_labels[i]) {
                dit_op_profile_labels[i] = label;
                slot = i;
                break;
            }
    if (slot >= 0) {
        dit_op_profile_seconds[slot] += dit_op_profile_now() - started;
        dit_op_profile_calls[slot]++;
    }
}

static void dit_op_profile_record_gpu(const char *label, double seconds) {
    if (seconds <= 0.0 || !label) return;
    for (int i = 0; i < DIT_OP_PROFILE_SLOTS; i++) {
        if (dit_op_profile_labels[i] &&
            !strcmp(dit_op_profile_labels[i], label)) {
            dit_op_profile_gpu_seconds[i] += seconds;
            return;
        }
    }
}

static void dit_op_profile_record_wait(const char *label, double seconds) {
    if (seconds <= 0.0 || !label) return;
    for (int i = 0; i < DIT_OP_PROFILE_SLOTS; i++) {
        if (dit_op_profile_labels[i] &&
            !strcmp(dit_op_profile_labels[i], label)) {
            dit_op_profile_wait_seconds[i] += seconds;
            return;
        }
    }
}

static void dit_op_profile_report(void) {
    if (!dit_op_profile_enabled() && !dit_op_gpu_profile_enabled()) return;
    for (int i = 0; i < DIT_OP_PROFILE_SLOTS; i++) {
        if (!dit_op_profile_labels[i]) continue;
        fprintf(stderr,
                "h3: DiT op %-40s %8.3fs host %8.3fs gpu %8.3fs wait %8lu calls\n",
                dit_op_profile_labels[i], dit_op_profile_seconds[i],
                dit_op_profile_gpu_seconds[i], dit_op_profile_wait_seconds[i],
                dit_op_profile_calls[i]);
    }
}

static void report(h3_dit_progress progress, void *opaque, const char *phase,
                   int completed, int total) {
    if (progress) progress(phase, completed, total, opaque);
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static h3_gpu_tensor *bf1(h3_dit *dit, const char *name, uint64_t width,
                          char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 1, shape,
                               error, error_size);
}

static h3_gpu_tensor *bf2(h3_dit *dit, const char *name, uint64_t rows,
                          uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 2, shape,
                               error, error_size);
}

static h3_gpu_tensor *f1(h3_dit *dit, const char *name, uint64_t width,
                         char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 1, shape,
                              error, error_size);
}

static h3_gpu_tensor *f2(h3_dit *dit, const char *name, uint64_t rows,
                         uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 2, shape,
                              error, error_size);
}

static int copy_layout(h3_dit *dit, const h3_layout *layout,
                       char *error, size_t error_size) {
    dit->layout = *layout;
    dit->layout.segments = NULL;
    dit->layout.positions = NULL;
    if (layout->segment_count) {
        dit->layout.segments = malloc(layout->segment_count *
                                      sizeof(*layout->segments));
        if (!dit->layout.segments) goto oom;
        memcpy(dit->layout.segments, layout->segments,
               layout->segment_count * sizeof(*layout->segments));
    }
    if (layout->seq_len) {
        dit->layout.positions = malloc(layout->seq_len *
                                       sizeof(*layout->positions));
        if (!dit->layout.positions) goto oom;
        memcpy(dit->layout.positions, layout->positions,
               layout->seq_len * sizeof(*layout->positions));
    }
    return 1;
oom:
    fail(error, error_size, "out of memory copying packed H3 layout");
    h3_layout_free(&dit->layout);
    return 0;
}

/* Validate a packed layout against the prompt's token count. `text` is NULL
 * when an already-loaded transformer swaps canvases: the token count and the
 * modality tags come from the first load and cannot change within a run. */
static int validate_layout(h3_dit *dit, const h3_text_embedding *text,
                           char *error, size_t error_size) {
    const h3_layout *layout = &dit->layout;
    if (text && (!text->values || text->width != TEXT_DIM || !text->tokens)) {
        fail(error, error_size,
             "DiT requires a valid text presentation");
        return 0;
    }
    uint32_t text_tokens = text ? (uint32_t)text->tokens : dit->text_rows;
    if (!layout->segments || layout->segment_count < 3 ||
        layout->signature[0] != (int)text_tokens ||
        layout->segments[0].kind != H3_SEG_TEXT ||
        layout->segments[layout->segment_count - 1].kind != H3_SEG_VIDEO ||
        layout->signature[1] < 1 || layout->signature[2] < 2 ||
        layout->signature[3] < 2 || layout->signature[4] < 1 ||
        layout->signature[2] % 2 || layout->signature[3] % 2 ||
        layout->seq_len > UINT32_MAX ||
        layout->img_cond_rows > UINT32_MAX ||
        layout->audio_cond_rows > UINT32_MAX ||
        layout->audio_target_rows > UINT32_MAX ||
        layout->img_target_rows > UINT32_MAX) {
        fail(error, error_size,
             "DiT requires a valid contiguous H3 packed layout");
        return 0;
    }
    size_t cursor = 0, text_rows = 0, video_condition = 0;
    size_t audio_condition = 0, video_target = 0, audio_target = 0;
    unsigned target_video_segments = 0, target_audio_segments = 0;
    for (size_t index = 0; index < layout->segment_count; index++) {
        const h3_segment *segment = &layout->segments[index];
        if (segment->start != cursor || segment->stop < segment->start ||
            segment->stop > layout->seq_len) {
            fail(error, error_size, "DiT layout segments are not contiguous");
            return 0;
        }
        size_t rows = segment->stop - segment->start;
        switch (segment->kind) {
        case H3_SEG_TEXT: text_rows += rows; break;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE: video_condition += rows; break;
        case H3_SEG_REF_AUDIO: audio_condition += rows; break;
        case H3_SEG_AUDIO:
            audio_target += rows;
            target_audio_segments++;
            dit->audio_target_start = (uint32_t)segment->start;
            break;
        case H3_SEG_VIDEO:
            video_target += rows;
            target_video_segments++;
            dit->video_target_start = (uint32_t)segment->start;
            break;
        default:
            fail(error, error_size, "DiT layout contains an unknown segment");
            return 0;
        }
        cursor = segment->stop;
    }
    if (cursor != layout->seq_len || text_rows != text_tokens ||
        video_condition != layout->img_cond_rows ||
        audio_condition != layout->audio_cond_rows ||
        video_target != layout->img_target_rows ||
        audio_target != layout->audio_target_rows ||
        target_video_segments != 1 || target_audio_segments != 1 ||
        video_condition > UINT32_MAX - video_target ||
        audio_condition > UINT32_MAX - audio_target) {
        fail(error, error_size, "DiT layout row-source counts are inconsistent");
        return 0;
    }
    if (text && text->tags) {
        for (size_t index = 0; index < text_tokens; index++) {
            if (text->tags[index] >= H3_DIT_MODALITIES) {
                fail(error, error_size, "DiT text presentation has an invalid tag");
                return 0;
            }
        }
    }
    dit->latent_t = layout->signature[1];
    dit->latent_h = layout->signature[2];
    dit->latent_w = layout->signature[3];
    dit->audio_t = layout->signature[4];
    dit->text_rows = text_tokens;
    dit->video_condition_rows = (uint32_t)video_condition;
    dit->audio_condition_rows = (uint32_t)audio_condition;
    dit->audio_rows = (uint32_t)layout->audio_target_rows;
    dit->video_rows = (uint32_t)layout->img_target_rows;
    dit->video_total_rows = (uint32_t)(video_condition + video_target);
    dit->audio_total_rows = (uint32_t)(audio_condition + audio_target);
    dit->sequence = (uint32_t)layout->seq_len;
    return 1;
}

static int load_group_map(h3_dit *dit, const char *path, char *error,
                          size_t error_size);

static int configure_token_reduction(h3_dit *dit, int requested,
                                     char *error, size_t error_size) {
    const char *enabled = getenv("H3_TOKEN_REDUCTION");
    if (!requested &&
        (!enabled || !*enabled || !strcmp(enabled, "0"))) return 1;
    unsigned begin = 4, end = 30;
    const char *range = getenv("H3_TOKEN_REDUCTION_BLOCKS");
    if (range && *range) {
        char *middle = NULL;
        unsigned long parsed_begin = strtoul(range, &middle, 10);
        if (middle == range || *middle != ':') {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_BLOCKS must be BEGIN:END");
            return 0;
        }
        char *tail = NULL;
        unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
        if (tail == middle + 1 || *tail || parsed_begin >= parsed_end ||
            parsed_end > H3_DIT_BLOCKS) {
            fail(error, error_size,
                 "token-reduction block range must satisfy 0 <= BEGIN < END <= 50");
            return 0;
        }
        begin = (unsigned)parsed_begin;
        end = (unsigned)parsed_end;
    }
    /* Coarse structure is tolerant of a deeper reduced stack while the first
     * noisy samples form. Restore earlier once fine detail starts resolving. */
    unsigned early_steps = end < 40 ? 10 : 0;
    unsigned early_end = end < 40 ? 40 : end;
    const char *early = getenv("H3_TOKEN_REDUCTION_EARLY");
    if (early && *early) {
        if (!strcmp(early, "0")) {
            early_steps = 0;
            early_end = end;
        } else {
            char *middle = NULL;
            unsigned long parsed_steps = strtoul(early, &middle, 10);
            if (middle == early || *middle != ':') {
                fail(error, error_size,
                     "H3_TOKEN_REDUCTION_EARLY must be STEPS:END");
                return 0;
            }
            char *tail = NULL;
            unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
            if (tail == middle + 1 || *tail || !parsed_steps ||
                parsed_steps > 1000 || parsed_end <= end ||
                parsed_end > H3_DIT_BLOCKS) {
                fail(error, error_size,
                     "early token reduction requires STEPS > 0 and "
                     "base END < END <= 50");
                return 0;
            }
            early_steps = (unsigned)parsed_steps;
            early_end = (unsigned)parsed_end;
        }
    }
    /* Denoiser-step window. Default covers every step so the existing
     * behaviour is bit-identical; an explicit BEGIN:END restricts the reduction
     * to steps [BEGIN, END) within a token-reduction run. Sparse attention can
     * be enabled at the same time; it is skipped only inside this window's
     * merged blocks and still runs on the full grid outside them. */
    unsigned step_begin = 0, step_end = UINT32_MAX;
    const char *steps = getenv("H3_TOKEN_REDUCTION_STEPS");
    if (steps && *steps) {
        char *middle = NULL;
        unsigned long parsed_begin = strtoul(steps, &middle, 10);
        if (middle == steps || *middle != ':') {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_STEPS must be BEGIN:END");
            return 0;
        }
        char *tail = NULL;
        unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
        if (tail == middle + 1 || *tail || parsed_begin >= parsed_end ||
            parsed_end > 1000) {
            fail(error, error_size,
                 "token-reduction step window must satisfy "
                 "0 <= BEGIN < END <= 1000");
            return 0;
        }
        step_begin = (unsigned)parsed_begin;
        step_end = (unsigned)parsed_end;
    }
    float scale = 1.0f;
    const char *scale_text = getenv("H3_TOKEN_REDUCTION_SCALE");
    if (scale_text && *scale_text) {
        char *tail = NULL;
        scale = strtof(scale_text, &tail);
        if (tail == scale_text || *tail || !isfinite(scale) ||
            scale < 0.0f || scale > 2.0f) {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_SCALE must be in [0, 2]");
            return 0;
        }
    }
    /* Generalized N:1 grouping. `group` is the maximum number of spatial
     * tokens folded into one reduced row. group=2 preserves the original
     * uint2 pair path byte-for-byte. Larger groups use the source-table
     * kernels; an optional similarity map can override which rows form a
     * group (covers the ToMe-style content-adaptive case). */
    unsigned group = 2;
    const char *group_text = getenv("H3_TOKEN_REDUCTION_GROUP");
    if (group_text && *group_text && strcmp(group_text, "2")) {
        char *tail = NULL;
        unsigned long parsed = strtoul(group_text, &tail, 10);
        if (tail == group_text || *tail || parsed < 2 || parsed > 64) {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_GROUP must be 2..64");
            return 0;
        }
        group = (unsigned)parsed;
    }
    dit->token_reduction_group = group;
    dit->token_reduction_grouped = group != 2;
    uint32_t spatial_height = (uint32_t)dit->latent_h / 2;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + group - 1) / group;
    uint64_t reduced_video =
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * reduced_width;
    if (!spatial_height || !spatial_width ||
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * spatial_width !=
            dit->video_rows ||
        dit->video_target_start + dit->video_rows != dit->sequence ||
        reduced_video > UINT32_MAX ||
        reduced_video > UINT32_MAX - dit->video_target_start) {
        fail(error, error_size,
             "token reduction requires the target video to end the packed layout");
        return 0;
    }
    dit->group_stride = group;
    dit->token_reduction = 1;
    const char *attention_only = getenv("H3_TOKEN_REDUCTION_ATTENTION_ONLY");
    int attention_mode = 0;
    if (attention_only && *attention_only && strcmp(attention_only, "0")) {
        /* 1: pool the whole attention branch; 2: pool keys/values only. */
        attention_mode = !strcmp(attention_only, "kv") ||
                         !strcmp(attention_only, "2") ? 2 : 1;
    }
    dit->token_reduction_attention_only = attention_mode;
    dit->token_reduction_begin = begin;
    dit->token_reduction_end = end;
    dit->token_reduction_early_steps = early_steps;
    dit->token_reduction_early_end = early_end;
    dit->token_reduction_step_begin = step_begin;
    dit->token_reduction_step_end = step_end;
    dit->token_reduction_scale = scale;
    dit->reduced_video_rows = (uint32_t)reduced_video;
    if (dit->token_reduction_grouped) {
        /* One baseline row per reduced video group with more than one source.
         * A short tail group (width not divisible by group) has count 1. */
        uint32_t full_groups = group > 1 ? spatial_width / group : 0;
        uint32_t tail = spatial_width - full_groups * group;
        uint64_t per_row = full_groups + (tail > 1 ? 1u : 0u);
        dit->token_baseline_rows =
            (uint32_t)((uint64_t)(uint32_t)dit->latent_t * spatial_height *
                       per_row);
    } else {
        dit->token_baseline_rows = dit->video_rows - dit->reduced_video_rows;
    }
    dit->reduced_sequence = dit->video_target_start +
                            dit->reduced_video_rows;
    /* An explicit similarity/custom map may replace the spatial grouping.
     * It must agree with the group and reduced sequence just configured. */
    const char *map_path = getenv("H3_TOKEN_REDUCTION_MAP");
    if (map_path && *map_path) {
        if (!load_group_map(dit, map_path, error, error_size)) return 0;
        dit->token_reduction_grouped = 1;
    }
    return 1;
}

static void token_pool_sources(const h3_dit *dit, uint32_t reduced_row,
                               uint32_t *first, uint32_t *second) {
    if (reduced_row < dit->video_target_start) {
        *first = reduced_row;
        *second = reduced_row;
        return;
    }
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = reduced_row - dit->video_target_start;
    uint32_t source = dit->video_target_start +
        (local / reduced_width) * spatial_width +
        (local % reduced_width) * 2;
    *first = source;
    *second = source + ((source - dit->video_target_start) % spatial_width + 1 <
                        spatial_width ? 1u : 0u);
}

static uint32_t token_reduced_parent(const h3_dit *dit, uint32_t full_row) {
    if (full_row < dit->video_target_start) return full_row;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t group = dit->token_reduction_group;
    uint32_t reduced_width = (spatial_width + group - 1) / group;
    uint32_t local = full_row - dit->video_target_start;
    return dit->video_target_start + (local / spatial_width) * reduced_width +
           (local % spatial_width) / group;
}

/* Fill up to `group` source rows that fold into `reduced_row`. Returns the
 * count (1 for a non-video prefix row). Used by RoPE averaging, row maps and
 * the CPU map builder. The 2:1 case reproduces token_pool_sources exactly. */
static uint32_t token_group_sources(const h3_dit *dit, uint32_t reduced_row,
                                    uint32_t *out) {
    uint32_t group = dit->token_reduction_group;
    if (reduced_row < dit->video_target_start) {
        out[0] = reduced_row;
        return 1;
    }
    /* A similarity map, once loaded, replaces the spatial layout below. */
    if (dit->group_source_host) {
        uint32_t count = dit->group_count_host[reduced_row];
        for (uint32_t k = 0; k < count; k++)
            out[k] = dit->group_source_host[
                (size_t)reduced_row * dit->group_stride + k];
        return count;
    }
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + group - 1) / group;
    uint32_t local = reduced_row - dit->video_target_start;
    uint32_t column = (local % reduced_width) * group;
    uint32_t row_base = dit->video_target_start +
                        (local / reduced_width) * spatial_width + column;
    uint32_t available = column < spatial_width ? spatial_width - column : 0;
    uint32_t count = available < group ? available : group;
    if (!count) { out[0] = row_base; return 1; }
    for (uint32_t k = 0; k < count; k++) out[k] = row_base + k;
    return count;
}

/* Load an explicit grouping partition over the video-target rows. The file is
 * prompt-independent (only the video grid), so it can be generated offline
 * from a latent dump. Format, all little-endian u32:
 *   magic 0x48334752, group, video_rows, reduced_video_rows,
 *   then video_rows group ids, each in [0, reduced_video_rows).
 * Every group id must occur between 1 and `group` times. Group ids are
 * remapped to packed-layout reduced rows internally. */
static int load_group_map(h3_dit *dit, const char *path, char *error,
                          size_t error_size) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fail(error, error_size, "cannot open token reduction map: %s", path);
        return 0;
    }
    uint32_t header[4];
    int ok = fread(header, sizeof(header), 1, file) == 1;
    uint32_t group = header[1], video_rows = header[2],
             reduced_video = header[3];
    if (ok && (header[0] != 0x48334752u || group != dit->token_reduction_group ||
               group < 2 || group > 64 || video_rows != dit->video_rows ||
               reduced_video != dit->reduced_video_rows ||
               !reduced_video)) ok = 0;
    uint32_t *group_of = ok ? malloc((size_t)video_rows * sizeof(*group_of))
                            : NULL;
    if (!group_of) ok = 0;
    if (ok && fread(group_of, sizeof(*group_of), video_rows, file) !=
                  video_rows) ok = 0;
    fclose(file);
    uint32_t *sizes = ok ? calloc(reduced_video, sizeof(*sizes)) : NULL;
    if (!sizes) ok = 0;
    if (ok) {
        for (uint32_t i = 0; i < video_rows; i++) {
            if (group_of[i] >= reduced_video) { ok = 0; break; }
            if (++sizes[group_of[i]] > group) { ok = 0; break; }
        }
        if (ok) for (uint32_t g = 0; g < reduced_video; g++)
            if (!sizes[g]) { ok = 0; break; }
    }
    if (!ok) {
        free(group_of); free(sizes);
        fail(error, error_size,
             "invalid token reduction map (grid/group/coverage mismatch)");
        return 0;
    }
    /* Build the full [reduced_sequence, group] source table: prefix rows are
     * identity singletons, video rows come from the partition. */
    uint32_t stride = group;
    size_t table_count = (size_t)dit->reduced_sequence * stride;
    uint32_t *sources = malloc(table_count * sizeof(*sources));
    uint32_t *counts = malloc((size_t)dit->reduced_sequence * sizeof(*counts));
    if (!sources || !counts) {
        free(group_of); free(sizes); free(sources); free(counts);
        fail(error, error_size, "out of memory building grouping map");
        return 0;
    }
    for (uint32_t row = 0; row < dit->video_target_start; row++) {
        counts[row] = 1;
        for (uint32_t k = 0; k < stride; k++)
            sources[(size_t)row * stride + k] = row;
    }
    uint32_t *cursor = calloc(reduced_video, sizeof(*cursor));
    for (uint32_t row = dit->video_target_start;
         row < dit->reduced_sequence; row++) counts[row] = 0;
    for (uint32_t i = 0; i < video_rows; i++) {
        uint32_t group_id = group_of[i];
        uint32_t reduced = dit->video_target_start + group_id;
        uint32_t slot = cursor[group_id]++;
        sources[(size_t)reduced * stride + slot] =
            dit->video_target_start + i;
        counts[reduced]++;
    }
    for (uint32_t row = dit->video_target_start;
         row < dit->reduced_sequence; row++) {
        uint32_t count = counts[row];
        for (uint32_t k = count; k < stride; k++)
            sources[(size_t)row * stride + k] =
                sources[(size_t)row * stride + (count ? count - 1 : 0)];
    }
    uint32_t baseline_rows = 0;
    for (uint32_t row = dit->video_target_start;
         row < dit->reduced_sequence; row++)
        if (counts[row] > 1) baseline_rows++;
    dit->token_baseline_rows = baseline_rows;
    free(group_of); free(sizes); free(cursor);
    dit->group_source_host = sources;
    dit->group_count_host = counts;
    dit->group_stride = stride;
    return 1;
}

static int load_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
#define LOAD2(field, suffix, rows, columns) do {                               \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf2(dit, name, rows, columns, error, error_size);            \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD2(qkv, "attn.qkv_proj.weight", INNER * 3, HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
    LOAD2(out, "attn.out_proj.weight", HIDDEN, INNER);
    LOAD2(fc1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    LOAD2(fc2, "mlp.fc2.weight", HIDDEN, FFN);
#undef LOAD1
#undef LOAD2
    return 1;
}

/* Merge the LoRA adapters of one DiT block into its BF16 matrices. The
 * merge is encoded into the open Metal command buffer, so the caller owns
 * the begin and submit calls. */
static int merge_lora_block(h3_dit *dit, h3_dit_block *block,
                             const char *prefix, char *error,
                             size_t error_size) {
    if (!dit->lora || !h3_lora_active(dit->lora)) return 1;
    h3_lora_layout layout = {HEADS, HEAD_DIM, INNER, FFN};
    char scope[128];
    snprintf(scope, sizeof(scope), "%sattn", prefix);
    if (block->qkv &&
        !h3_lora_merge(dit->lora, dit->gpu, block->qkv, scope,
                       H3_LORA_MODULE_QKV, INNER * 3, HIDDEN, &layout,
                       error, error_size)) return 0;
    if (block->out &&
        !h3_lora_merge(dit->lora, dit->gpu, block->out, scope,
                       H3_LORA_MODULE_OUT, HIDDEN, INNER, &layout,
                       error, error_size)) return 0;
    snprintf(scope, sizeof(scope), "%smlp", prefix);
    if (block->fc1 &&
        !h3_lora_merge(dit->lora, dit->gpu, block->fc1, scope,
                       H3_LORA_MODULE_FC1, FFN * 2, HIDDEN, &layout,
                       error, error_size)) return 0;
    if (block->fc2 &&
        !h3_lora_merge(dit->lora, dit->gpu, block->fc2, scope,
                       H3_LORA_MODULE_FC2, HIDDEN, FFN, &layout,
                       error, error_size)) return 0;
    return 1;
}

static int load_block_norms(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
#undef LOAD1
    return 1;
}

static void free_block(h3_dit_block *block) {
    free_tensor(&block->norm1);
    free_tensor(&block->norm2);
    free_tensor(&block->qkv);
    free_tensor(&block->qkv_int8);
    free_tensor(&block->qkv_scales);
    free_tensor(&block->q_norm);
    free_tensor(&block->k_norm);
    free_tensor(&block->out);
    free_tensor(&block->out_int8);
    free_tensor(&block->out_scales);
    free_tensor(&block->fc1);
    free_tensor(&block->fc2);
    free_tensor(&block->fc1_int8);
    free_tensor(&block->fc1_scales);
    free_tensor(&block->fc2_int8);
    free_tensor(&block->fc2_scales);
}

static double stream_now(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int compare_stream_sources(const void *left, const void *right) {
    const h3_dit_stream_source *a = left;
    const h3_dit_stream_source *b = right;
    int path = strcmp(a->path, b->path);
    if (path) return path;
    if (a->file_offset < b->file_offset) return -1;
    return a->file_offset > b->file_offset;
}

static int prepare_stream_source(h3_dit *dit,
                                 h3_dit_stream_source *source,
                                 const char *name, uint64_t rows,
                                 uint64_t columns, unsigned field,
                                 char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, &header);
    if (!tensor) {
        fail(error, error_size, "required streaming weight is absent: %s",
             name);
        return 0;
    }
    if (!header || tensor->dtype != H3_DTYPE_BF16 || tensor->ndim != 2 ||
        tensor->shape[0] != rows || tensor->shape[1] != columns ||
        rows > SIZE_MAX / columns) {
        fail(error, error_size, "streaming weight has the wrong schema: %s",
             name);
        return 0;
    }
    source->path = header->path;
    source->file_offset = tensor->file_offset;
    source->elements = (size_t)(rows * columns);
    source->field = field;
    return 1;
}

static int prepare_stream_layer(h3_dit *dit, unsigned layer,
                                char *error, size_t error_size) {
    char name[160];
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
#define SOURCE(index, suffix, rows, columns, field) do {                        \
    snprintf(name, sizeof(name), "blocks.%u.%s", layer, suffix);              \
    if (!prepare_stream_source(dit, &stream->sources[index], name,             \
                               rows, columns, field, error, error_size))        \
        return 0;                                                               \
} while (0)
    SOURCE(0, "attn.qkv_proj.weight", INNER * 3, HIDDEN, STREAM_QKV);
    SOURCE(1, "attn.out_proj.weight", HIDDEN, INNER, STREAM_OUT);
    SOURCE(2, "mlp.fc1.weight", FFN * 2, HIDDEN, STREAM_FC1);
    SOURCE(3, "mlp.fc2.weight", HIDDEN, FFN, STREAM_FC2);
#undef SOURCE
    qsort(stream->sources, STREAM_MATRICES, sizeof(stream->sources[0]),
          compare_stream_sources);
    return 1;
}

static int allocate_stream_slot(h3_dit *dit, h3_dit_block *slot,
                                char *error, size_t error_size) {
    slot->qkv = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    slot->out = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)HIDDEN * INNER);
    slot->fc1 = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    slot->fc2 = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)HIDDEN * FFN);
    if (!slot->qkv || !slot->out || !slot->fc1 || !slot->fc2) {
        fail(error, error_size, "cannot allocate BF16 SSD layer slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static h3_gpu_tensor *stream_slot_target(h3_dit_block *slot,
                                         unsigned field) {
    if (field == STREAM_QKV) return slot->qkv;
    if (field == STREAM_OUT) return slot->out;
    if (field == STREAM_FC1) return slot->fc1;
    if (field == STREAM_FC2) return slot->fc2;
    return NULL;
}

typedef struct {
    h3_dit *dit;
    unsigned layer;
    unsigned slot;
    int ok;
    uint64_t bytes;
    double seconds;
    char error[512];
} h3_dit_stream_job;

static int read_stream_layer(h3_dit_stream_job *job) {
    h3_dit_stream_layer *layer = &job->dit->stream_layers[job->layer];
    h3_dit_block *slot = &job->dit->stream_slots[job->slot];
    double started = stream_now();
    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    for (unsigned index = 0; index < STREAM_MATRICES; index++) {
        const h3_dit_stream_source *source = &layer->sources[index];
        h3_gpu_tensor *target = stream_slot_target(slot, source->field);
        if (!target || !h3_gpu_tensor_stream_file_bf16(
                target, source->path, source->file_offset, source->elements,
                job->error, sizeof(job->error))) {
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error),
                         "invalid BF16 streaming destination");
            job->ok = 0;
            break;
        }
        job->bytes += (uint64_t)source->elements * sizeof(uint16_t);
    }
    job->seconds = stream_now() - started;
    return job->ok;
}

static void *read_stream_layer_thread(void *opaque) {
    read_stream_layer(opaque);
    return NULL;
}

static int int8_hadamard_enabled(void) {
    const char *value = getenv("H3_INT8_HADAMARD");
    return !value || strcmp(value, "0") != 0;
}

static int int8_qkv_hadamard_enabled(void) {
    const char *value = getenv("H3_INT8_HADAMARD_QKV");
    return value && strcmp(value, "0") != 0;
}

static int quantize_block_mlp(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    const int hadamard = int8_hadamard_enabled();
    if (hadamard && dit->keep_bf16_mlp) {
        fail(error, error_size,
             "H3_INT8_HADAMARD does not support BF16 MLP diagnostics");
        return 0;
    }
    block->fc1_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    block->fc1_scales = h3_gpu_tensor_new_f32(dit->gpu, FFN * 2);
    block->fc2_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * FFN);
    block->fc2_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->fc1_int8 && block->fc1_scales &&
             block->fc2_int8 && block->fc2_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc1_int8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             (!hadamard || h3_gpu_hadamard_rotate_bf16_blocks128(
                 dit->gpu, block->fc2, HIDDEN, FFN)) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc2_int8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT MLP weights: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_mlp) {
        free_tensor(&block->fc1);
        free_tensor(&block->fc2);
    }
    return 1;
}

static int quantize_block_qkv(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    const int hadamard = int8_qkv_hadamard_enabled();
    if (hadamard && dit->keep_bf16_qkv) {
        fail(error, error_size,
             "H3_INT8_HADAMARD_QKV does not support BF16 QKV diagnostics");
        return 0;
    }
    block->qkv_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    block->qkv_scales = h3_gpu_tensor_new_f32(dit->gpu, INNER * 3);
    int ok = block->qkv_int8 && block->qkv_scales &&
             h3_gpu_begin(dit->gpu) &&
             (!hadamard || h3_gpu_hadamard_rotate_bf16_qkv(
                 dit->gpu, block->qkv, INNER * 3, HIDDEN)) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->qkv_int8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT QKV weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_qkv) free_tensor(&block->qkv);
    return 1;
}

static int quantize_block_attention_out(h3_dit *dit, h3_dit_block *block,
                                        char *error, size_t error_size) {
    block->out_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * INNER);
    block->out_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->out_int8 && block->out_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->out_int8, block->out_scales, block->out,
                 HIDDEN, INNER) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size,
             "cannot quantize DiT attention-output weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_attention_out) free_tensor(&block->out);
    return 1;
}

static int run_refiner_block(h3_dit *dit, const h3_dit_block *weight,
                             h3_gpu_tensor *hidden, h3_gpu_tensor *norm,
                             h3_gpu_tensor *qkv, h3_gpu_tensor *query,
                             h3_gpu_tensor *key, h3_gpu_tensor *value,
                             h3_gpu_tensor *heads, h3_gpu_tensor *branch,
                             h3_gpu_tensor *fc1, h3_gpu_tensor *activated,
                             char *error, size_t error_size) {
    uint32_t rows = dit->text_rows;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm1, rows,
                             HIDDEN, 1e-5f), "refiner attention norm");
    OP(h3_gpu_linear_bf16(dit->gpu, qkv, norm, weight->qkv, NULL, rows,
                           HIDDEN, INNER * 3), "refiner QKV");
    OP(h3_gpu_grouped_qkv_rope_bf16(
                             dit->gpu, query, key, value, qkv, weight->q_norm,
                             weight->k_norm, weight->q_norm, weight->q_norm,
                             rows, HEADS, HEAD_DIM, 0, 1e-5f),
       "refiner QK norm");
    OP(h3_gpu_sdpa_bf16(dit->gpu, heads, query, key, value, rows, HEADS,
                         HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
       "refiner attention");
    OP(h3_gpu_linear_bf16(dit->gpu, branch, heads, weight->out, NULL, rows,
                           INNER, HIDDEN), "refiner attention output");
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner attention residual");
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm2, rows,
                             HIDDEN, 1e-5f), "refiner MLP norm");
    OP(h3_gpu_linear_bf16(dit->gpu, fc1, norm, weight->fc1, NULL, rows,
                           HIDDEN, FFN * 2), "refiner MLP input");
    OP(h3_gpu_swiglu_bf16(dit->gpu, activated, fc1, rows, FFN),
       "refiner SwiGLU");
    OP(h3_gpu_linear_bf16(dit->gpu, branch, activated, weight->fc2, NULL,
                           rows, FFN, HIDDEN), "refiner MLP output");
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner MLP residual");
#undef OP
    return 1;
}

static int refine_text(h3_dit *dit, const h3_text_embedding *text,
                       char *error, size_t error_size) {
    h3_gpu_tensor *source = h3_gpu_tensor_from_bf16(
        dit->gpu, text->values, text->tokens * TEXT_DIM);
    h3_gpu_tensor *condition_w = bf2(dit, "condition_proj.weight", HIDDEN,
                                     TEXT_DIM, error, error_size);
    h3_gpu_tensor *condition_b = bf1(dit, "condition_proj.bias", HIDDEN,
                                     error, error_size);
    h3_dit_block refiner[2];
    memset(refiner, 0, sizeof(refiner));
    h3_gpu_tensor *final_norm = NULL;
    h3_gpu_tensor *norm = NULL, *qkv = NULL, *query = NULL, *key = NULL;
    h3_gpu_tensor *value = NULL, *heads = NULL, *branch = NULL, *fc1 = NULL;
    h3_gpu_tensor *activated = NULL;
    int ok = source && condition_w && condition_b &&
        load_block(dit, &refiner[0], "token_refiner.blocks.0.",
                   error, error_size) &&
        load_block(dit, &refiner[1], "token_refiner.blocks.1.",
                   error, error_size);
    if (ok) final_norm = bf1(dit, "token_refiner.final_norm.weight", HIDDEN,
                             error, error_size);
    size_t rows = dit->text_rows;
    if (ok && final_norm) {
        dit->refined_text = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        norm = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        qkv = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER * 3);
        query = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        key = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        value = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        heads = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        branch = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        fc1 = h3_gpu_tensor_new_bf16(dit->gpu, rows * FFN * 2);
        activated = h3_gpu_tensor_new_bf16(dit->gpu, rows * FFN);
        ok = dit->refined_text && norm && qkv && query && key && value &&
             heads && branch && fc1 && activated;
    }
    if (!ok) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate token-refiner tensors: %s",
                 h3_gpu_error(dit->gpu));
        goto cleanup;
    }
    ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                "begin token refinement") &&
         merge_lora_block(dit, &refiner[0], "token_refiner.blocks.0.",
                          error, error_size) &&
         merge_lora_block(dit, &refiner[1], "token_refiner.blocks.1.",
                          error, error_size) &&
         gpu_op(dit, h3_gpu_linear_bf16(
             dit->gpu, dit->refined_text, source, condition_w, condition_b,
             dit->text_rows, TEXT_DIM, HIDDEN), error, error_size,
             "condition projection") &&
         run_refiner_block(dit, &refiner[0], dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size) &&
         run_refiner_block(dit, &refiner[1], dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size) &&
         gpu_op(dit, h3_gpu_rms_norm_bf16(
             dit->gpu, dit->refined_text, dit->refined_text, final_norm,
             dit->text_rows, HIDDEN, 1e-5f), error, error_size,
             "refiner final norm") &&
         gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                "submit token refinement");
    if (dit->lora) h3_lora_flush(dit->lora);
cleanup:
    free_tensor(&source);
    free_tensor(&condition_w);
    free_tensor(&condition_b);
    free_block(&refiner[0]);
    free_block(&refiner[1]);
    free_tensor(&final_norm);
    free_tensor(&norm);
    free_tensor(&qkv);
    free_tensor(&query);
    free_tensor(&key);
    free_tensor(&value);
    free_tensor(&heads);
    free_tensor(&branch);
    free_tensor(&fc1);
    free_tensor(&activated);
    return ok;
}

static int prepare_rope(h3_dit *dit, char *error, size_t error_size) {
    h3_gpu_tensor *inverse_tensor = f1(dit, "rope.inv_freq", ROPE_FREQS,
                                       error, error_size);
    float inverse[ROPE_FREQS];
    if (!inverse_tensor ||
        !h3_gpu_tensor_read_f32(inverse_tensor, inverse, ROPE_FREQS)) {
        free_tensor(&inverse_tensor);
        if (!error || !*error) fail(error, error_size, "cannot read RoPE frequencies");
        return 0;
    }
    free_tensor(&inverse_tensor);
    float spatial_scale = dit->spatial_rope_scale;
    size_t count = (size_t)dit->sequence * ROPE_HALF;
    size_t reduced_count = dit->token_reduction ?
        (size_t)dit->reduced_sequence * ROPE_HALF : 0;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    float *reduced_cosines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_cosines)) : NULL;
    float *reduced_sines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_sines)) : NULL;
    if (!cosines || !sines ||
        (reduced_count && (!reduced_cosines || !reduced_sines))) {
        free(cosines);
        free(sines);
        free(reduced_cosines);
        free(reduced_sines);
        fail(error, error_size, "out of memory allocating DiT RoPE tables");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++) {
        float axes[] = {(float)dit->layout.positions[row].t,
                        (float)dit->layout.positions[row].h * spatial_scale,
                        (float)dit->layout.positions[row].w * spatial_scale};
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                cosines[index] = cosf(angle);
                sines[index] = sinf(angle);
            }
        }
    }
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        uint32_t sources[64];
        uint32_t source_count = dit->token_reduction_grouped ?
            token_group_sources(dit, row, sources) :
            (token_pool_sources(dit, row, &sources[0], &sources[1]), 2u);
        double t = 0.0, h = 0.0, w = 0.0;
        for (uint32_t k = 0; k < source_count; k++) {
            t += dit->layout.positions[sources[k]].t;
            h += dit->layout.positions[sources[k]].h;
            w += dit->layout.positions[sources[k]].w;
        }
        double inverse_count = 1.0 / (double)source_count;
        float axes[] = {
            (float)(t * inverse_count),
            (float)(h * inverse_count) * spatial_scale,
            (float)(w * inverse_count) * spatial_scale
        };
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                reduced_cosines[index] = cosf(angle);
                reduced_sines[index] = sinf(angle);
            }
        }
    }
    h3_gpu_tensor *cos_f32 = h3_gpu_tensor_from_f32(dit->gpu, cosines, count);
    h3_gpu_tensor *sin_f32 = h3_gpu_tensor_from_f32(dit->gpu, sines, count);
    h3_gpu_tensor *reduced_cos_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_cosines, reduced_count) : NULL;
    h3_gpu_tensor *reduced_sin_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_sines, reduced_count) : NULL;
    free(cosines);
    free(sines);
    free(reduced_cosines);
    free(reduced_sines);
    dit->rope_cos = h3_gpu_tensor_new_bf16(dit->gpu, count);
    dit->rope_sin = h3_gpu_tensor_new_bf16(dit->gpu, count);
    if (reduced_count) {
        dit->reduced_rope_cos = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
        dit->reduced_rope_sin = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
    }
    int ok = cos_f32 && sin_f32 && dit->rope_cos && dit->rope_sin &&
        (!reduced_count || (reduced_cos_f32 && reduced_sin_f32 &&
                            dit->reduced_rope_cos &&
                            dit->reduced_rope_sin));
    if (ok) {
        ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                    "begin RoPE setup") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_cos, cos_f32, (uint32_t)count),
                 error, error_size, "RoPE cosine cast") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_sin, sin_f32, (uint32_t)count),
                 error, error_size, "RoPE sine cast");
        if (ok && reduced_count) {
            ok = gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_cos, reduced_cos_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE cosine cast") &&
                 gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_sin, reduced_sin_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE sine cast");
        }
        if (ok) ok =
             gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit RoPE setup");
    } else if (!error || !*error) {
        fail(error, error_size, "cannot allocate DiT RoPE buffers: %s",
             h3_gpu_error(dit->gpu));
    }
    free_tensor(&cos_f32);
    free_tensor(&sin_f32);
    free_tensor(&reduced_cos_f32);
    free_tensor(&reduced_sin_f32);
    return ok;
}

static int prepare_maps(h3_dit *dit, const uint8_t *tags, size_t tokens,
                        char *error, size_t error_size) {
    (void)tokens;
    int steps = h3_dit_schedule_steps(dit->schedule);
    dit->row_maps = calloc((size_t)steps, sizeof(*dit->row_maps));
    if (dit->token_reduction)
        dit->reduced_row_maps = calloc((size_t)steps,
                                       sizeof(*dit->reduced_row_maps));
    dit->final_audio_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_audio_maps));
    dit->final_video_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_video_maps));
    uint32_t *rows = malloc((size_t)dit->sequence * sizeof(*rows));
    uint32_t *reduced = dit->token_reduction ?
        malloc((size_t)dit->reduced_sequence * sizeof(*reduced)) : NULL;
    uint32_t *audio = malloc((size_t)dit->audio_rows * sizeof(*audio));
    uint32_t *video = malloc((size_t)dit->video_rows * sizeof(*video));
    if (!dit->row_maps || !dit->final_audio_maps || !dit->final_video_maps ||
        (dit->token_reduction && (!dit->reduced_row_maps || !reduced)) ||
        !rows || !audio || !video) {
        fail(error, error_size, "out of memory allocating modulation row maps");
        free(rows); free(reduced); free(audio); free(video);
        return 0;
    }
    for (int step = 0; step < steps; step++) {
        if (!h3_dit_schedule_row_map(dit->schedule, step, &dit->layout,
                                     tags, dit->text_rows, rows,
                                     dit->sequence)) {
            fail(error, error_size, "cannot construct modulation row map");
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
        if (dit->token_reduction) {
            for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
                uint32_t sources[64];
                if (dit->token_reduction_grouped)
                    token_group_sources(dit, row, sources);
                else
                    token_pool_sources(dit, row, &sources[0], &sources[1]);
                reduced[row] = rows[sources[0]];
            }
            dit->reduced_row_maps[step] = h3_gpu_tensor_from_u32(
                dit->gpu, reduced, dit->reduced_sequence);
        }
        uint32_t audio_row = h3_dit_schedule_audio_row(dit->schedule, step);
        uint32_t video_row = h3_dit_schedule_video_row(dit->schedule, step);
        for (uint32_t index = 0; index < dit->audio_rows; index++)
            audio[index] = audio_row;
        for (uint32_t index = 0; index < dit->video_rows; index++)
            video[index] = video_row;
        dit->row_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, rows, dit->sequence);
        dit->final_audio_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_rows);
        dit->final_video_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_rows);
        if (!dit->row_maps[step] ||
            (dit->token_reduction && !dit->reduced_row_maps[step]) ||
            !dit->final_audio_maps[step] ||
            !dit->final_video_maps[step]) {
            fail(error, error_size, "cannot allocate modulation row maps: %s",
                 h3_gpu_error(dit->gpu));
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
    }
    free(rows); free(reduced); free(audio); free(video);
    return 1;
}

static int prepare_projection_maps(h3_dit *dit, char *error,
                                   size_t error_size) {
    unsigned video_segments = 0, audio_segments = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        h3_segment_kind kind = dit->layout.segments[index].kind;
        if (kind == H3_SEG_COND || kind == H3_SEG_REF_IMAGE ||
            kind == H3_SEG_VIDEO)
            video_segments++;
        else if (kind != H3_SEG_TEXT)
            audio_segments++;
    }
    uint32_t *video = video_segments > 1 ?
        malloc((size_t)dit->video_total_rows * sizeof(*video)) : NULL;
    uint32_t *audio = audio_segments > 1 ?
        malloc((size_t)dit->audio_total_rows * sizeof(*audio)) : NULL;
    if ((video_segments > 1 && !video) || (audio_segments > 1 && !audio)) {
        free(video); free(audio);
        fail(error, error_size, "out of memory allocating projection maps");
        return 0;
    }
    size_t video_offset = 0, audio_offset = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        const h3_segment *segment = &dit->layout.segments[index];
        size_t rows = segment->stop - segment->start;
        if (segment->kind == H3_SEG_COND ||
            segment->kind == H3_SEG_REF_IMAGE ||
            segment->kind == H3_SEG_VIDEO) {
            for (size_t row = 0; video && row < rows; row++)
                video[video_offset + row] = (uint32_t)(segment->start + row);
            video_offset += rows;
        } else if (segment->kind != H3_SEG_TEXT) {
            for (size_t row = 0; audio && row < rows; row++)
                audio[audio_offset + row] = (uint32_t)(segment->start + row);
            audio_offset += rows;
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        free(video); free(audio);
        fail(error, error_size, "projection map rows are inconsistent");
        return 0;
    }
    if (video)
        dit->video_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_total_rows);
    if (audio)
        dit->audio_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_total_rows);
    free(video); free(audio);
    if ((video_segments > 1 && !dit->video_projection_map) ||
        (audio_segments > 1 && !dit->audio_projection_map)) {
        fail(error, error_size, "cannot allocate projection map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int prepare_token_reduction_maps(h3_dit *dit, char *error,
                                        size_t error_size) {
    if (!dit->token_reduction) return 1;
    size_t pair_count = (size_t)dit->reduced_sequence * 2;
    uint32_t *pairs = malloc(pair_count * sizeof(*pairs));
    uint32_t *baseline_indices = malloc(
        (size_t)dit->reduced_sequence * sizeof(*baseline_indices));
    uint32_t *parents = malloc((size_t)dit->sequence * sizeof(*parents));
    if (!pairs || !baseline_indices || !parents) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size,
             "out of memory allocating token-reduction maps");
        return 0;
    }
    uint32_t baseline_row = 0;
    uint32_t *group_sources = NULL, *group_counts = NULL;
    if (dit->token_reduction_grouped) {
        size_t group_count = (size_t)dit->reduced_sequence * dit->group_stride;
        group_sources = malloc(group_count * sizeof(*group_sources));
        group_counts = malloc((size_t)dit->reduced_sequence *
                              sizeof(*group_counts));
        if (!group_sources || !group_counts) {
            free(group_sources); free(group_counts);
            free(pairs); free(baseline_indices); free(parents);
            fail(error, error_size,
                 "out of memory allocating group source maps");
            return 0;
        }
    }
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        if (dit->token_reduction_grouped) {
            uint32_t sources[64];
            uint32_t count = token_group_sources(dit, row, sources);
            group_counts[row] = count;
            for (uint32_t k = 0; k < dit->group_stride; k++)
                group_sources[(size_t)row * dit->group_stride + k] =
                    sources[count ? (k < count ? k : count - 1) : 0];
            baseline_indices[row] = count > 1 ? baseline_row++ : UINT32_MAX;
        } else {
            token_pool_sources(dit, row, &pairs[(size_t)row * 2],
                               &pairs[(size_t)row * 2 + 1]);
            baseline_indices[row] =
                row >= dit->video_target_start &&
                pairs[(size_t)row * 2] != pairs[(size_t)row * 2 + 1] ?
                    baseline_row++ : UINT32_MAX;
        }
    }
    if (baseline_row != dit->token_baseline_rows) {
        free(group_sources); free(group_counts);
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size, "token-reduction baseline map is inconsistent");
        return 0;
    }
    if (dit->token_reduction_grouped && dit->group_source_host) {
        /* Custom partition: build the inverse of the source table directly. */
        for (uint32_t row = 0; row < dit->sequence; row++) parents[row] = row;
        for (uint32_t reduced = dit->video_target_start;
             reduced < dit->reduced_sequence; reduced++) {
            uint32_t count = group_counts[reduced];
            for (uint32_t k = 0; k < count; k++)
                parents[group_sources[(size_t)reduced * dit->group_stride +
                                      k]] = reduced;
        }
    } else {
        for (uint32_t row = 0; row < dit->sequence; row++)
            parents[row] = dit->token_reduction_grouped ?
                token_reduced_parent(dit, row) :
                (row < dit->video_target_start ? row :
                 token_reduced_parent(dit, row));
    }
    dit->token_pool_pairs = h3_gpu_tensor_from_u32(
        dit->gpu, pairs, pair_count);
    if (dit->token_reduction_grouped) {
        dit->token_group_sources = h3_gpu_tensor_from_u32(dit->gpu,
            group_sources, (size_t)dit->reduced_sequence * dit->group_stride);
        dit->token_group_counts = h3_gpu_tensor_from_u32(dit->gpu,
            group_counts, dit->reduced_sequence);
    }
    dit->token_baseline_indices = h3_gpu_tensor_from_u32(
        dit->gpu, baseline_indices, dit->reduced_sequence);
    dit->token_expand_parents = h3_gpu_tensor_from_u32(
        dit->gpu, parents, dit->sequence);
    free(group_sources); free(group_counts);
    free(dit->group_source_host); dit->group_source_host = NULL;
    free(dit->group_count_host); dit->group_count_host = NULL;
    free(pairs);
    free(baseline_indices);
    free(parents);
    if (!dit->token_baseline_indices || !dit->token_expand_parents ||
        (!dit->token_reduction_grouped && !dit->token_pool_pairs) ||
        (dit->token_reduction_grouped &&
         (!dit->token_group_sources || !dit->token_group_counts))) {
        fail(error, error_size,
             "cannot allocate token-reduction map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void configure_active_blocks(h3_dit *dit, unsigned active) {
    memset(dit->block_active, 1, sizeof(dit->block_active));
    dit->active_block_count = active;
    unsigned skipped = H3_DIT_BLOCKS - active;
    for (unsigned index = 0; index < skipped; index++) {
        unsigned block = ((2 * index + 1) * H3_DIT_BLOCKS) / (2 * skipped);
        if (block == 0) block = 1;
        if (block >= H3_DIT_BLOCKS - 1) block = H3_DIT_BLOCKS - 2;
        dit->block_active[block] = 0;
    }
}

static unsigned first_active_block(const h3_dit *dit) {
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static unsigned next_active_block(const h3_dit *dit, unsigned current) {
    for (unsigned block = current + 1; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static void configure_gate_ranked_blocks(h3_dit *dit) {
    const char *policy = getenv("H3_DIT_LAYER_POLICY");
    if ((policy && !strcmp(policy, "uniform")) ||
        dit->active_block_count == H3_DIT_BLOCKS) return;
    typedef struct { unsigned block; double score; } block_score;
    /* The first two and final blocks establish/close the residual stream.
     * Block 1 has a small gate but proved structurally essential in decoded
     * A/B renders, so magnitude ranking must not treat it as disposable. */
    block_score scores[H3_DIT_BLOCKS - 3];
    for (unsigned block = 2; block + 1 < H3_DIT_BLOCKS; block++) {
        double score = h3_dit_schedule_gate_score(dit->schedule, block);
        if (score < 0.0) return;
        scores[block - 2] = (block_score){block, score};
    }
    unsigned count = H3_DIT_BLOCKS - 3;
    for (unsigned left = 0; left < count; left++) {
        unsigned least = left;
        for (unsigned right = left + 1; right < count; right++)
            if (scores[right].score < scores[least].score) least = right;
        block_score temporary = scores[left];
        scores[left] = scores[least];
        scores[least] = temporary;
    }
    memset(dit->block_active, 1, sizeof(dit->block_active));
    unsigned skipped = H3_DIT_BLOCKS - dit->active_block_count;
    for (unsigned index = 0; index < skipped; index++)
        dit->block_active[scores[index].block] = 0;
    if (getenv("H3_PROFILE")) {
        fprintf(stderr, "h3: gate-ranked DiT skips");
        for (unsigned index = 0; index < skipped; index++)
            fprintf(stderr, " %u(%.4g)", scores[index].block,
                    scores[index].score);
        fputc('\n', stderr);
    }
}

/* ---- Pre-quantized block cache -----------------------------------------
 * Loading the BF16 shards is I/O bound: the loader maps the checkpoint and
 * the quantization pass faults ~62 GiB through the GPU. Persisting the int8
 * matrices and their row scales removes the qkv/out/fc1/fc2 part of that
 * traffic. The bytes handed to the cache are read back from the exact tensors
 * the kernels consume, so a hit cannot change the result. Bump
 * INT8_CACHE_VERSION whenever the quantization kernel or the row-scale layout
 * changes. */
enum {
    INT8_CACHE_MAGIC = 0x38493348u, /* "H3I8" */
    INT8_CACHE_VERSION = 1u,
    INT8_CACHE_CHUNK = 4u << 20
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t block;
    uint32_t rows[4];
    uint32_t columns[4];
} int8_cache_header;

static const uint32_t int8_cache_rows[4] = {
    INNER * 3, HIDDEN, FFN * 2, HIDDEN
};
static const uint32_t int8_cache_columns[4] = {
    HIDDEN, INNER, HIDDEN, FFN
};

/* Reads one matrix payload straight into its shared Metal buffer: no staging
 * copy, so a cache hit moves half the bytes the writer needed. */
static int int8_cache_read_matrix(const char *path, uint64_t matrix_offset,
                                  uint64_t scales_offset, h3_gpu *gpu,
                                  h3_gpu_tensor **matrix,
                                  h3_gpu_tensor **scales,
                                  uint32_t rows, uint32_t columns) {
    h3_gpu_tensor *bytes = h3_gpu_tensor_load_i8(
        gpu, path, matrix_offset, (size_t)rows * columns);
    h3_gpu_tensor *scale_tensor = h3_gpu_tensor_new_f32(gpu, rows);
    float *row_scales = malloc((size_t)rows * sizeof(*row_scales));
    if (!bytes || !scale_tensor || !row_scales) {
        free(row_scales);
        h3_gpu_tensor_free(bytes);
        h3_gpu_tensor_free(scale_tensor);
        return 0;
    }
    FILE *file = fopen(path, "rb");
    int ok = file && fseeko(file, (off_t)scales_offset, SEEK_SET) == 0 &&
        fread(row_scales, sizeof(*row_scales), rows, file) == rows;
    if (file) fclose(file);
    ok = ok && h3_gpu_tensor_write_f32(scale_tensor, row_scales, rows);
    free(row_scales);
    if (!ok) {
        h3_gpu_tensor_free(bytes);
        h3_gpu_tensor_free(scale_tensor);
        return 0;
    }
    *matrix = bytes;
    *scales = scale_tensor;
    return 1;
}

static int int8_cache_write_matrix(FILE *file, const h3_gpu_tensor *matrix,
                                   const h3_gpu_tensor *scales,
                                   uint32_t rows, uint32_t columns) {
    size_t elements = (size_t)rows * columns;
    int8_t *host = malloc((size_t)INT8_CACHE_CHUNK);
    float *row_scales = malloc((size_t)rows * sizeof(*row_scales));
    if (!host || !row_scales) {
        free(host);
        free(row_scales);
        return 0;
    }
    int ok = 1;
    for (size_t done = 0; ok && done < elements; ) {
        size_t count = elements - done < (size_t)INT8_CACHE_CHUNK ?
            elements - done : (size_t)INT8_CACHE_CHUNK;
        ok = h3_gpu_tensor_read_i8_range(matrix, done, host, count) &&
             fwrite(host, 1, count, file) == count;
        done += count;
    }
    ok = ok &&
         h3_gpu_tensor_read_f32(scales, row_scales, rows) &&
         fwrite(row_scales, sizeof(*row_scales), rows, file) == rows;
    free(host);
    free(row_scales);
    return ok;
}

static void int8_cache_setup(h3_dit *dit) {
    dit->int8_cache_ready = 0;
    dit->int8_cache_dir[0] = '\0';
    if (!dit->int8_mlp || !dit->int8_qkv || !dit->int8_attention_out) return;
    if (dit->ssd_streaming || dit->keep_bf16_qkv ||
        dit->keep_bf16_attention_out || dit->keep_bf16_mlp) return;
    char variant[512];
    if (dit->lora) {
        const char *path = h3_lora_path(dit->lora);
        struct stat status;
        long long size = -1, seconds = -1;
        if (path && stat(path, &status) == 0) {
            size = (long long)status.st_size;
            seconds = (long long)status.st_mtimespec.tv_sec;
        }
        snprintf(variant, sizeof(variant), "int8-v1|lora=%s:%lld:%lld:%g",
                 path ? path : "?", size, seconds, h3_lora_scale(dit->lora));
    } else {
        snprintf(variant, sizeof(variant), "int8-v1|lora=none");
    }
    if (int8_hadamard_enabled()) {
        char rotated[sizeof(variant)];
        snprintf(rotated, sizeof(rotated), "%s|hadamard128", variant);
        snprintf(variant, sizeof(variant), "%s", rotated);
    }
    if (int8_qkv_hadamard_enabled()) {
        char rotated[sizeof(variant)];
        snprintf(rotated, sizeof(rotated), "%s|qkvhadamard128", variant);
        snprintf(variant, sizeof(variant), "%s", rotated);
    }
    if (!h3_cache_directory(dit->weights, variant, dit->int8_cache_dir,
                            sizeof(dit->int8_cache_dir))) return;
    dit->int8_cache_write = h3_cache_writes_enabled();
    dit->int8_cache_ready = 1;
}

/* Returns 1 when every matrix of the block was restored. */
static int int8_cache_restore(h3_dit *dit, unsigned block,
                              h3_dit_block *weights) {
    if (!dit->int8_cache_ready) return 0;
    char name[32], path[640];
    if (snprintf(name, sizeof(name), "block-%02u.bin", block) <= 0 ||
        !h3_cache_path(dit->int8_cache_dir, name, path, sizeof(path)))
        return 0;
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    int8_cache_header header;
    int ok = fread(&header, sizeof(header), 1, file) == 1 &&
        header.magic == INT8_CACHE_MAGIC &&
        header.version == INT8_CACHE_VERSION &&
        header.block == block;
    for (unsigned index = 0; ok && index < 4; index++)
        ok = header.rows[index] == int8_cache_rows[index] &&
             header.columns[index] == int8_cache_columns[index];
    fclose(file);
    if (!ok) return 0;
    h3_gpu_tensor **matrices[4] = {
        &weights->qkv_int8, &weights->out_int8,
        &weights->fc1_int8, &weights->fc2_int8
    };
    h3_gpu_tensor **scales[4] = {
        &weights->qkv_scales, &weights->out_scales,
        &weights->fc1_scales, &weights->fc2_scales
    };
    uint64_t offset = sizeof(header);
    for (unsigned index = 0; ok && index < 4; index++) {
        size_t elements = (size_t)int8_cache_rows[index] *
                          int8_cache_columns[index];
        ok = int8_cache_read_matrix(path, offset, offset + elements, dit->gpu,
                                    matrices[index], scales[index],
                                    int8_cache_rows[index],
                                    int8_cache_columns[index]);
        offset += (uint64_t)elements +
                  (uint64_t)int8_cache_rows[index] * sizeof(float);
    }
    if (!ok) {
        for (unsigned index = 0; index < 4; index++) {
            h3_gpu_tensor_free(*matrices[index]);
            *matrices[index] = NULL;
            h3_gpu_tensor_free(*scales[index]);
            *scales[index] = NULL;
        }
        return 0;
    }
    return 1;
}

static void int8_cache_store(h3_dit *dit, unsigned block,
                             const h3_dit_block *weights) {
    if (!dit->int8_cache_ready || !dit->int8_cache_write) return;
    /* Created lazily: a read-only run must not leave an empty variant. */
    if (!h3_cache_prepare(dit->int8_cache_dir, NULL, 0)) return;
    char name[32], path[640], temporary[648];
    if (snprintf(name, sizeof(name), "block-%02u.bin", block) <= 0 ||
        !h3_cache_path(dit->int8_cache_dir, name, path, sizeof(path)) ||
        snprintf(temporary, sizeof(temporary), "%s.tmp", path) <= 0) return;
    FILE *file = fopen(temporary, "wb");
    if (!file) return;
    int8_cache_header header = {
        INT8_CACHE_MAGIC, INT8_CACHE_VERSION, block,
        { int8_cache_rows[0], int8_cache_rows[1],
          int8_cache_rows[2], int8_cache_rows[3] },
        { int8_cache_columns[0], int8_cache_columns[1],
          int8_cache_columns[2], int8_cache_columns[3] }
    };
    int ok = fwrite(&header, sizeof(header), 1, file) == 1 &&
        int8_cache_write_matrix(file, weights->qkv_int8, weights->qkv_scales,
                                int8_cache_rows[0], int8_cache_columns[0]) &&
        int8_cache_write_matrix(file, weights->out_int8, weights->out_scales,
                                int8_cache_rows[1], int8_cache_columns[1]) &&
        int8_cache_write_matrix(file, weights->fc1_int8, weights->fc1_scales,
                                int8_cache_rows[2], int8_cache_columns[2]) &&
        int8_cache_write_matrix(file, weights->fc2_int8, weights->fc2_scales,
                                int8_cache_rows[3], int8_cache_columns[3]);
    if (fclose(file) != 0) ok = 0;
    if (ok) {
        if (rename(temporary, path) != 0) remove(temporary);
    } else {
        remove(temporary);
    }
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: int8 cache block %u %s\n", block,
                ok ? "written" : "write failed");
}

static int load_core(h3_dit *dit, h3_dit_progress progress, void *opaque,
                     char *error, size_t error_size) {
    int8_cache_setup(dit);
    for (unsigned index = 0; index < H3_DIT_BLOCKS; index++) {
        if (!dit->block_active[index]) {
            report(progress, opaque, "load transformer core", (int)index + 1,
                   H3_DIT_BLOCKS);
            continue;
        }
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "blocks.%u.", index);
        if (dit->ssd_streaming) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size) ||
                !prepare_stream_layer(dit, index, error, error_size))
                return 0;
        } else if (int8_cache_restore(dit, index, &dit->blocks[index])) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size)) return 0;
        } else {
            if (!load_block(dit, &dit->blocks[index], prefix,
                            error, error_size)) return 0;
            if (dit->lora && h3_lora_active(dit->lora)) {
                char attn_scope[80];
                char mlp_scope[80];
                snprintf(attn_scope, sizeof(attn_scope), "blocks.%u.attn",
                         index);
                snprintf(mlp_scope, sizeof(mlp_scope), "blocks.%u.mlp", index);
                if (h3_lora_has_scope(dit->lora, attn_scope) ||
                    h3_lora_has_scope(dit->lora, mlp_scope)) {
                    if (!h3_gpu_begin(dit->gpu) ||
                        !merge_lora_block(dit, &dit->blocks[index], prefix,
                                          error, error_size) ||
                        !h3_gpu_submit(dit->gpu)) {
                        if (error && error_size && !*error)
                            fail(error, error_size,
                                 "cannot merge the LoRA adapters: %s",
                                 h3_gpu_error(dit->gpu));
                        return 0;
                    }
                    h3_lora_flush(dit->lora);
                }
            }
            if (dit->int8_mlp &&
                !quantize_block_mlp(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (dit->int8_qkv &&
                !quantize_block_qkv(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (dit->int8_attention_out &&
                !quantize_block_attention_out(
                    dit, &dit->blocks[index], error, error_size)) return 0;
            int8_cache_store(dit, index, &dit->blocks[index]);
        }
        report(progress, opaque, "load transformer core", (int)index + 1,
               H3_DIT_BLOCKS);
    }
    /* Every resident block has been merged, so the host A/B copies are dead
     * weight for the rest of the generation. Streamed loads still need them
     * for the per-block merges. Only release when every usable adapter really
     * was merged: a later merge would otherwise be skipped silently. */
    if (!dit->ssd_streaming && dit->lora &&
        h3_lora_applied_count(dit->lora) >= h3_lora_adapter_count(dit->lora)) {
        h3_lora_release_host(dit->lora);
    } else if (!dit->ssd_streaming && dit->lora && getenv("H3_PROFILE")) {
        fprintf(stderr, "h3: keeping LoRA host copies: %zu of %zu adapters "
                "merged\n", h3_lora_applied_count(dit->lora),
                h3_lora_adapter_count(dit->lora));
    }
    if (dit->ssd_streaming) {
        if (!allocate_stream_slot(dit, &dit->stream_slots[0],
                                  error, error_size) ||
            !allocate_stream_slot(dit, &dit->stream_slots[1],
                                  error, error_size)) return 0;
        unsigned first = first_active_block(dit);
        if (first == H3_DIT_BLOCKS) {
            fail(error, error_size, "SSD stream has no active DiT block");
            return 0;
        }
        h3_dit_stream_job job = {
            .dit = dit, .layer = first, .slot = 0
        };
        if (!read_stream_layer(&job)) {
            fail(error, error_size, "cannot prime DiT SSD stream: %s",
                 job.error);
            return 0;
        }
        if (dit->lora && h3_lora_active(dit->lora)) {
            char prefix[64];
            char attn_scope[80];
            char mlp_scope[80];
            snprintf(prefix, sizeof(prefix), "blocks.%u.", first);
            snprintf(attn_scope, sizeof(attn_scope), "blocks.%u.attn", first);
            snprintf(mlp_scope, sizeof(mlp_scope), "blocks.%u.mlp", first);
            if (h3_lora_has_scope(dit->lora, attn_scope) ||
                h3_lora_has_scope(dit->lora, mlp_scope)) {
                if (!h3_gpu_begin(dit->gpu) ||
                    !merge_lora_block(dit, &dit->stream_slots[0], prefix, error,
                                      error_size) ||
                    !h3_gpu_submit(dit->gpu)) {
                    if (error && error_size && !*error)
                        fail(error, error_size,
                             "cannot merge the LoRA adapters: %s",
                             h3_gpu_error(dit->gpu));
                    return 0;
                }
                h3_lora_flush(dit->lora);
            }
        }
        dit->stream_ready_layer = first;
        dit->stream_ready_slot = 0;
        dit->stream_bytes += job.bytes;
        dit->stream_read_seconds += job.seconds;
    }
    dit->video_patch_w = f2(dit, "video_patch_proj.weight", HIDDEN,
                            VIDEO_PATCH, error, error_size);
    dit->video_patch_b = f1(dit, "video_patch_proj.bias", HIDDEN,
                            error, error_size);
    dit->audio_patch_w = f2(dit, "audio_patch_proj.weight", HIDDEN,
                            AUDIO_CHANNELS, error, error_size);
    dit->audio_patch_b = f1(dit, "audio_patch_proj.bias", HIDDEN,
                            error, error_size);
    dit->final_norm = bf1(dit, "final_layer.norm.weight", HIDDEN,
                          error, error_size);
    dit->final_video_w = f2(dit, "final_layer.video_out.weight", VIDEO_PATCH,
                            HIDDEN, error, error_size);
    dit->final_video_b = f1(dit, "final_layer.video_out.bias", VIDEO_PATCH,
                            error, error_size);
    dit->final_audio_w = f2(dit, "final_layer.audio_out.weight", AUDIO_CHANNELS,
                            HIDDEN, error, error_size);
    dit->final_audio_b = f1(dit, "final_layer.audio_out.bias", AUDIO_CHANNELS,
                            error, error_size);
    if (dit->bf16_final && dit->final_video_w && dit->final_video_b &&
        dit->final_audio_w && dit->final_audio_b) {
        h3_gpu_tensor *source[4] = {
            dit->final_video_w, dit->final_video_b,
            dit->final_audio_w, dit->final_audio_b
        };
        size_t elements[4] = {
            (size_t)VIDEO_PATCH * HIDDEN, VIDEO_PATCH,
            (size_t)AUDIO_CHANNELS * HIDDEN, AUDIO_CHANNELS
        };
        h3_gpu_tensor *target[4] = {0};
        int ok = 1;
        for (unsigned index = 0; index < 4; index++) {
            target[index] = h3_gpu_tensor_new_bf16(dit->gpu,
                                                    elements[index]);
            if (!target[index]) ok = 0;
        }
        if (ok) ok = h3_gpu_begin(dit->gpu);
        for (unsigned index = 0; ok && index < 4; index++)
            ok = h3_gpu_cast_f32_to_bf16(dit->gpu, target[index],
                                         source[index],
                                         (uint32_t)elements[index]);
        if (ok) ok = h3_gpu_submit(dit->gpu);
        if (ok) {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(source[index]);
            dit->final_video_w = target[0];
            dit->final_video_b = target[1];
            dit->final_audio_w = target[2];
            dit->final_audio_b = target[3];
        } else {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(target[index]);
            fail(error, error_size, "cannot convert DiT final weights: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return dit->video_patch_w && dit->video_patch_b && dit->audio_patch_w &&
           dit->audio_patch_b && dit->final_norm && dit->final_video_w &&
           dit->final_video_b && dit->final_audio_w && dit->final_audio_b;
}

static int allocate_activations(h3_dit *dit, char *error, size_t error_size) {
    size_t sequence = dit->sequence;
    size_t audio = dit->audio_rows;
    size_t video = dit->video_rows;
    size_t audio_total = dit->audio_total_rows;
    size_t video_total = dit->video_total_rows;
    dit->activation_aliases = !getenv("H3_DISABLE_DIT_ACTIVATION_ALIAS");
    dit->fused_patch_projection =
        !getenv("H3_DISABLE_FUSED_PATCH_CAST") && !getenv("H3_SCALAR_PATCH");
    dit->fused_patch_pack = dit->fused_patch_projection &&
        !getenv("H3_DISABLE_FUSED_PATCH_PACK");
#define BF(field, elements) (dit->field = h3_gpu_tensor_new_bf16(dit->gpu, (elements)))
#define F32(field, elements) (dit->field = h3_gpu_tensor_new_f32(dit->gpu, (elements)))
    h3_gpu_tensor *all[] = {
        F32(video_input, video_total * VIDEO_PATCH),
        F32(audio_input, audio_total * AUDIO_CHANNELS),
        BF(hidden, sequence * HIDDEN),
        BF(mod_attention, sequence * HIDDEN),
        BF(qkv, sequence * INNER * 3),
        BF(query, sequence * INNER),
        BF(key, sequence * INNER),
        BF(value, sequence * INNER),
        BF(attention_output, sequence * HIDDEN),
        F32(final_audio_inverse, audio),
        F32(final_video_inverse, video),
        BF(audio_output_bf16, audio * AUDIO_CHANNELS),
        BF(video_output_bf16, video * VIDEO_PATCH)
    };
#undef BF
#undef F32
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            fail(error, error_size, "cannot allocate DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_pack) {
        dit->video_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected || !dit->audio_projected) {
            fail(error, error_size,
                 "cannot allocate packed patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_projection) {
        dit->video_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected_f32 || !dit->audio_projected_f32) {
            fail(error, error_size,
                 "cannot allocate separate patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->activation_aliases) {
        dit->attention_heads = dit->qkv;
        dit->mod_mlp = dit->qkv;
        dit->mlp_output = NULL;
    } else {
        dit->attention_heads = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * INNER);
        dit->mod_mlp = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        dit->mlp_output = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
    }
    {
        const char *bcast_env = getenv("H3_ATTN_BCAST");
        if (bcast_env && *bcast_env && strcmp(bcast_env, "0") != 0) {
            size_t bytes = (size_t)H3_DIT_BLOCKS * sequence * HIDDEN * 2;
            if (bytes <= (size_t)6 * 1024 * 1024 * 1024) {
                dit->broadcast_attention = 1;
                dit->broadcast_k = 2;
                long parsed_k = strtol(bcast_env, NULL, 10);
                if (parsed_k >= 2 && parsed_k <= 16)
                    dit->broadcast_k = (uint32_t)parsed_k;
                dit->broadcast_cache = h3_gpu_tensor_new_bf16(
                    dit->gpu, (size_t)H3_DIT_BLOCKS * sequence * HIDDEN);
                dit->broadcast_valid = calloc(H3_DIT_BLOCKS, 1);
                if (!dit->broadcast_cache || !dit->broadcast_valid) {
                    fail(error, error_size,
                         "cannot allocate attention broadcast cache: %s",
                         h3_gpu_error(dit->gpu));
                    return 0;
                }
            } else {
                fprintf(stderr, "h3: attention broadcast disabled "
                        "(%zu bytes exceeds budget)\n", bytes);
            }
        }
    }
    {
        const char *skip_env = getenv("H3_SKIP_CACHE");
        if (skip_env && *skip_env) {
            float parsed_skip = strtof(skip_env, NULL);
            if (parsed_skip > 0.0f && parsed_skip < 1.0f) {
                dit->skip_cache_sampler = 1;
                dit->skip_cache_threshold = parsed_skip;
                dit->skip_cache_warmup = 3;
                dit->skip_cache_tail = 3;
                const char *warm_env = getenv("H3_SKIP_CACHE_WARMUP");
                if (warm_env && *warm_env) {
                    long parsed_warm = strtol(warm_env, NULL, 10);
                    if (parsed_warm >= 0)
                        dit->skip_cache_warmup = (unsigned)parsed_warm;
                }
                const char *tail_env = getenv("H3_SKIP_CACHE_TAIL");
                if (tail_env && *tail_env) {
                    long parsed_tail = strtol(tail_env, NULL, 10);
                    if (parsed_tail >= 0)
                        dit->skip_cache_tail = (unsigned)parsed_tail;
                }
                size_t count = (size_t)dit->video_rows * VIDEO_PATCH;
                dit->skip_prev_x = h3_gpu_tensor_new_f32(dit->gpu, count);
                dit->skip_cur_x = h3_gpu_tensor_new_f32(dit->gpu, count);
                dit->skip_partials_a = h3_gpu_tensor_new_f32(dit->gpu, 8192);
                dit->skip_partials_b = h3_gpu_tensor_new_f32(dit->gpu, 8192);
                dit->skip_host_a = malloc(8192 * sizeof(float));
                dit->skip_host_b = malloc(8192 * sizeof(float));
                if (!dit->skip_prev_x || !dit->skip_cur_x ||
                    !dit->skip_partials_a || !dit->skip_partials_b ||
                    !dit->skip_host_a || !dit->skip_host_b) {
                    fail(error, error_size,
                         "cannot allocate adaptive-skip buffers: %s",
                         h3_gpu_error(dit->gpu));
                    return 0;
                }
            }
        }
    }
    {
        const char *sampler_env = getenv("H3_SAMPLER");
        if (sampler_env && !strcmp(sampler_env, "heun")) {
            dit->heun_sampler = 1;
            dit->heun_video_x = h3_gpu_tensor_new_f32(
                dit->gpu, (size_t)dit->video_rows * VIDEO_PATCH);
            dit->heun_audio_x = h3_gpu_tensor_new_f32(
                dit->gpu, (size_t)dit->audio_rows * AUDIO_CHANNELS);
            if (!dit->heun_video_x || !dit->heun_audio_x) {
                fail(error, error_size, "cannot allocate Heun sampler state: %s",
                     h3_gpu_error(dit->gpu));
                return 0;
            }
        } else if (sampler_env && !strcmp(sampler_env, "renoise")) {
            size_t video_elements = (size_t)dit->video_rows * VIDEO_PATCH;
            size_t audio_elements = (size_t)dit->audio_rows * AUDIO_CHANNELS;
            dit->renoise_sampler = 1;
            dit->renoise_video_noise =
                h3_gpu_tensor_new_f32(dit->gpu, video_elements);
            dit->renoise_audio_noise =
                h3_gpu_tensor_new_f32(dit->gpu, audio_elements);
            dit->renoise_host_video = malloc(video_elements * sizeof(float));
            dit->renoise_host_audio = malloc(audio_elements * sizeof(float));
            if (!dit->renoise_video_noise || !dit->renoise_audio_noise ||
                !dit->renoise_host_video || !dit->renoise_host_audio) {
                fail(error, error_size, "cannot allocate renoise state: %s",
                     h3_gpu_error(dit->gpu));
                return 0;
            }
        }
    }
    if (getenv("H3_STEP_CACHE")) {
        dit->step_cache_partials_x = h3_gpu_tensor_new_f32(dit->gpu, 8192);
        dit->step_cache_partials_v = h3_gpu_tensor_new_f32(dit->gpu, 8192);
        dit->step_cache_host_x = malloc(8192 * sizeof(float));
        dit->step_cache_host_v = malloc(8192 * sizeof(float));
        if (!dit->step_cache_partials_x || !dit->step_cache_partials_v ||
            !dit->step_cache_host_x || !dit->step_cache_host_v) {
            fail(error, error_size, "cannot allocate step-cache metrics: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->attention_heads || !dit->mod_mlp ||
        (!dit->activation_aliases && !dit->mlp_output)) {
        fail(error, error_size,
             "cannot allocate DiT activation buffers: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_input = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_input = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_input || !dit->final_video_input) {
            fail(error, error_size,
                 "cannot allocate separate final DiT slices: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final || getenv("H3_DISABLE_FUSED_FINAL_HEAD") ||
        getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_norm || !dit->final_video_norm) {
            fail(error, error_size,
                 "cannot allocate separate final DiT normalization: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final) {
        dit->final_audio_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio * HIDDEN);
        dit->final_video_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video * HIDDEN);
        dit->audio_output = h3_gpu_tensor_new_f32(
            dit->gpu, audio * AUDIO_CHANNELS);
        dit->video_output = h3_gpu_tensor_new_f32(
            dit->gpu, video * VIDEO_PATCH);
        if (!dit->final_audio_f32 || !dit->final_video_f32 ||
            !dit->audio_output || !dit->video_output) {
            fail(error, error_size,
                 "cannot allocate F32 DiT final activations: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_mlp) {
        dit->fc1 = h3_gpu_tensor_new_bf16(dit->gpu, sequence * FFN * 2);
    }
    if (!dit->fused_mlp || dit->nax_mlp || dit->int8_mlp) {
        dit->activated = h3_gpu_tensor_new_bf16(dit->gpu, sequence * FFN);
        if ((!dit->fused_mlp && !dit->fc1) || !dit->activated) {
            fail(error, error_size,
                 "cannot allocate diagnostic DiT MLP tensors: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->int8_mlp || dit->int8_qkv || dit->int8_attention_out) {
        size_t padded_sequence = (sequence + 127) & ~(size_t)127;
        dit->int8_activation = h3_gpu_tensor_new_i8(
            dit->gpu, padded_sequence * FFN);
        dit->int8_activation_scales = h3_gpu_tensor_new_f32(
            dit->gpu, padded_sequence * (FFN / 1024));
        if (!dit->int8_activation || !dit->int8_activation_scales) {
            fail(error, error_size,
                 "cannot allocate int8 DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->token_reduction) {
        int mode = dit->token_reduction_attention_only;
        size_t full_elements = sequence * HIDDEN;
        size_t qkv_capacity = sequence * INNER * 3;
        size_t qkv_used = (size_t)dit->reduced_sequence * INNER * 3;
        size_t baseline_elements =
            (size_t)dit->token_baseline_rows * HIDDEN;
        size_t attention_capacity = sequence * HIDDEN;
        size_t attention_used =
            (size_t)dit->reduced_sequence * HIDDEN;
        int state_ok = 1;
        if (mode == 2) {
            dit->token_original_in_qkv = 0;
            dit->token_key_pool = h3_gpu_tensor_new_bf16(
                dit->gpu, (size_t)dit->reduced_sequence * INNER);
            dit->token_value_pool = h3_gpu_tensor_new_bf16(
                dit->gpu, (size_t)dit->reduced_sequence * INNER);
            state_ok = dit->token_key_pool && dit->token_value_pool;
        } else {
            dit->token_original_in_qkv =
                mode == 0 &&
                qkv_used <= qkv_capacity &&
                full_elements <= qkv_capacity - qkv_used &&
                qkv_used <= UINT32_MAX &&
                full_elements <= UINT32_MAX - qkv_used;
            if (dit->token_original_in_qkv)
                dit->token_original_offset = qkv_used;
            else
                dit->token_original = h3_gpu_tensor_new_bf16(
                    dit->gpu, full_elements);
            if (mode == 1)
                dit->token_branch = h3_gpu_tensor_new_bf16(
                    dit->gpu, full_elements);
            state_ok = (dit->token_original_in_qkv || dit->token_original) &&
                       (mode != 1 || dit->token_branch);
        }
        dit->token_baseline_offset = attention_used;
        if (attention_used > attention_capacity ||
            baseline_elements > attention_capacity - attention_used ||
            attention_used > UINT32_MAX ||
            baseline_elements > UINT32_MAX - attention_used ||
            !state_ok) {
            fail(error, error_size,
                 "cannot allocate token-reduction residual state: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->core_reuse_interval > 1) {
        dit->core_input = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        dit->core_residual = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        if (!dit->core_input || !dit->core_residual) {
            fail(error, error_size,
                 "cannot allocate DiT core residual cache: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return 1;
}

typedef struct {
    h3_dit_progress callback;
    void *opaque;
} schedule_progress;

static void pdd_release_heads(h3_dit *dit) {
    for (int block = 0; block < H3_DIT_PDD_MAX_BLOCKS; block++) {
        free_tensor(&dit->pdd_video_w[block]);
        free_tensor(&dit->pdd_video_b[block]);
        free_tensor(&dit->pdd_audio_w[block]);
        free_tensor(&dit->pdd_audio_b[block]);
    }
    dit->pdd_heads = 0;
    dit->pdd_fine_steps = 0;
}

static float pdd_fine_sigma(float shift, int fine_steps, int index) {
    double base = (double)(fine_steps - index) / (double)fine_steps;
    return (float)(shift * base / (1.0 + (shift - 1.0) * base));
}

/* Upload one fused head. The final-head kernels consume BF16 by default, so
 * mirror the conversion `load_core` applies to the released heads. */
static h3_gpu_tensor *pdd_upload_head(h3_dit *dit, const float *values,
                                      size_t elements) {
    h3_gpu_tensor *f32 = h3_gpu_tensor_from_f32(dit->gpu, values, elements);
    if (!f32) return NULL;
    if (!dit->bf16_final) return f32;
    h3_gpu_tensor *bf16 = h3_gpu_tensor_new_bf16(dit->gpu, elements);
    if (!bf16) {
        h3_gpu_tensor_free(f32);
        return NULL;
    }
    if (!h3_gpu_begin(dit->gpu) ||
        !h3_gpu_cast_f32_to_bf16(dit->gpu, bf16, f32,
                                 (uint32_t)elements) ||
        !h3_gpu_submit(dit->gpu)) {
        h3_gpu_tensor_free(f32);
        h3_gpu_tensor_free(bf16);
        return NULL;
    }
    h3_gpu_tensor_free(f32);
    return bf16;
}

static int pdd_head_steps_override(void) {
    const char *value = getenv("H3_PDD_HEAD_STEPS");
    if (!value || !*value) return 0;
    char *end = NULL;
    long steps = strtol(value, &end, 10);
    if (end == value || *end || steps < 1 || steps > H3_DIT_PDD_MAX_BLOCKS)
        return -1;
    return (int)steps;
}

/* Build the fused per-block heads for the sampler grid the DiT was prepared
 * with. A grid that does not start every block on a trained boundary keeps the
 * released single head: feeding the bank features it never saw renders noise.
 * H3_PDD_HEAD_STEPS=N is an experimental override for short refinement tails:
 * prepare the legal N-block bank, then select heads by the tail's sigma. */
static int pdd_prepare_heads(h3_dit *dit, char *error, size_t error_size) {
    pdd_release_heads(dit);
    if (!dit->lora || !h3_lora_has_pdd_heads(dit->lora)) return 1;
    int fine_steps = h3_lora_pdd_fine_steps(dit->lora);
    int override = pdd_head_steps_override();
    if (override < 0) {
        fail(error, error_size, "H3_PDD_HEAD_STEPS must be in [1, %d]",
             H3_DIT_PDD_MAX_BLOCKS);
        return 0;
    }
    int steps = override > 0 ? override : dit->sigmas.steps;
    int sliced = override > 0 && override != dit->sigmas.steps;
    int sizes[H3_DIT_PDD_MAX_BLOCKS];
    int count = 0;
    if (!h3_lora_pdd_partition(fine_steps, steps, sizes, &count) ||
        count > H3_DIT_PDD_MAX_BLOCKS) {
        fprintf(stderr,
                "h3: PDD head bank ignored: %d sampler steps is off the "
                "trained %d-interval grid\n", steps, fine_steps);
        return 1;
    }
    if (h3_lora_pdd_video_rows(dit->lora) != VIDEO_PATCH ||
        h3_lora_pdd_video_columns(dit->lora) != HIDDEN ||
        h3_lora_pdd_audio_rows(dit->lora) != AUDIO_CHANNELS ||
        h3_lora_pdd_audio_columns(dit->lora) != HIDDEN) {
        fprintf(stderr,
                "h3: PDD head bank ignored: head shape %dx%d / %dx%d does "
                "not match the final layer\n",
                h3_lora_pdd_video_rows(dit->lora),
                h3_lora_pdd_video_columns(dit->lora),
                h3_lora_pdd_audio_rows(dit->lora),
                h3_lora_pdd_audio_columns(dit->lora));
        return 1;
    }
    float video_shift = dit->sigmas.video_shift > 0.0f ?
        dit->sigmas.video_shift : (float)H3_VIDEO_SIGMA_SHIFT;
    if (override > 0) {
        float trained_shift = h3_lora_recommended_shift(dit->lora);
        if (trained_shift > 0.0f) video_shift = trained_shift;
    }
    float audio_shift = dit->sigmas.audio_shift > 0.0f ?
        dit->sigmas.audio_shift : (float)H3_AUDIO_SIGMA_SHIFT;
    int start = 0;
    for (int block = 0; block < count; block++) {
        float bound = pdd_fine_sigma(video_shift, fine_steps, start);
        dit->pdd_video_bounds[block] = bound;
        if (!sliced && fabsf(bound - dit->sigmas.video[block]) > 2e-4f) {
            fprintf(stderr,
                    "h3: PDD head bank ignored: sampler sigma %.5f does not "
                    "start trained block %d at %.5f\n",
                    dit->sigmas.video[block], block, bound);
            pdd_release_heads(dit);
            return 1;
        }
        start += sizes[block];
    }
    dit->pdd_video_bounds[count] = 0.0f;
    size_t video_elements = (size_t)VIDEO_PATCH * HIDDEN;
    size_t audio_elements = (size_t)AUDIO_CHANNELS * HIDDEN;
    float *video_w = malloc(video_elements * sizeof(*video_w));
    float *video_b = malloc(VIDEO_PATCH * sizeof(*video_b));
    float *audio_w = malloc(audio_elements * sizeof(*audio_w));
    float *audio_b = malloc(AUDIO_CHANNELS * sizeof(*audio_b));
    int ok = video_w && video_b && audio_w && audio_b;
    for (int block = 0; ok && block < count; block++) {
        if (!h3_lora_pdd_fuse(dit->lora, sizes, count, block, video_shift,
                              audio_shift, video_w, video_b, audio_w,
                              audio_b)) {
            fail(error, error_size, "cannot fuse PDD head block %d", block);
            ok = 0;
            break;
        }
        dit->pdd_video_w[block] = pdd_upload_head(dit, video_w, video_elements);
        dit->pdd_video_b[block] = pdd_upload_head(dit, video_b, VIDEO_PATCH);
        dit->pdd_audio_w[block] = pdd_upload_head(dit, audio_w, audio_elements);
        dit->pdd_audio_b[block] = pdd_upload_head(dit, audio_b, AUDIO_CHANNELS);
        ok = dit->pdd_video_w[block] && dit->pdd_video_b[block] &&
             dit->pdd_audio_w[block] && dit->pdd_audio_b[block];
        if (!ok) {
            fail(error, error_size, "cannot allocate PDD head block %d: %s",
                 block, h3_gpu_error(dit->gpu));
        }
    }
    free(video_w);
    free(video_b);
    free(audio_w);
    free(audio_b);
    if (!ok) {
        pdd_release_heads(dit);
        return 0;
    }
    dit->pdd_heads = count;
    dit->pdd_fine_steps = fine_steps;
    dit->pdd_video_shift = video_shift;
    dit->pdd_audio_shift = audio_shift;
    fprintf(stderr,
            "h3: PDD head bank: %d intervals -> %d blocks, video shift "
            "%.4g, audio shift %.4g\n",
            fine_steps, count, (double)video_shift, (double)audio_shift);
    if (sliced)
        fprintf(stderr,
                "h3: PDD head bank override: %d-block grid for %d sampler "
                "steps; heads selected by sigma\n",
                count, dit->sigmas.steps);
    return 1;
}

/* A draft or tail pass evaluates a slice of the grid the bank was built for, so
 * the same fused heads are the trained ones for those knots. Re-deriving the
 * bank from the slice's own step count looks for a different regrouping of the
 * trained intervals and would discard heads that match every knot exactly. */
static int pdd_covers_slice(const h3_dit *dit) {
    if (!dit->pdd_heads) return 0;
    if (fabsf(dit->sigmas.video_shift - dit->pdd_video_shift) > 1e-4f ||
        fabsf(dit->sigmas.audio_shift - dit->pdd_audio_shift) > 1e-4f) return 0;
    for (int step = 0; step < dit->sigmas.steps; step++) {
        int covered = 0;
        for (int block = 0; block < dit->pdd_heads; block++)
            if (fabsf(dit->sigmas.video[step] -
                      dit->pdd_video_bounds[block]) <= 2e-4f) covered = 1;
        if (!covered) return 0;
    }
    return 1;
}

/* Fused head of the block that owns a denoising step. The sampler evaluates
 * step i at the grid knot that starts block i, so the sigma identifies it even
 * on a non-uniform regrouping. */
static int pdd_block_for_step(const h3_dit *dit, int step) {
    if (!dit->pdd_heads) return -1;
    int steps = dit->sigmas.steps;
    if (step < 0) step = 0;
    if (step >= steps) step = steps - 1;
    float sigma = dit->sigmas.video[step];
    /* Mixed refiner grids can use another flow shift; select the PDD head in
     * the adapter's trained sigma space, not the sampler's shifted space. */
    if (dit->pdd_video_shift > 0.0f && dit->sigmas.video_shift > 0.0f &&
        fabsf(dit->sigmas.video_shift - dit->pdd_video_shift) > 1e-4f) {
        float shift = dit->sigmas.video_shift;
        float base = sigma / (shift - sigma * (shift - 1.0f));
        if (base < 0.0f) base = 0.0f;
        if (base > 1.0f) base = 1.0f;
        sigma = dit->pdd_video_shift * base /
            (1.0f + (dit->pdd_video_shift - 1.0f) * base);
    }
    int selected = -1;
    for (int block = 0; block < dit->pdd_heads; block++) {
        if (fabsf(sigma - dit->pdd_video_bounds[block]) <= 2e-4f) {
            selected = block;
            break;
        }
    }
    if (selected < 0 && sigma >= dit->pdd_video_bounds[0]) selected = 0;
    if (selected < 0) {
        for (int block = 0; block + 1 < dit->pdd_heads; block++) {
            if (sigma > dit->pdd_video_bounds[block + 1]) {
                selected = block;
                break;
            }
        }
    }
    if (selected < 0) selected = dit->pdd_heads - 1;
    if (getenv("H3_PDD_HEAD_STEPS"))
        fprintf(stderr,
                "h3: PDD head selection step %d: sampler sigma %.5f -> "
                "trained sigma %.5f -> block %d\n",
                step, dit->sigmas.video[step], sigma, selected);
    return selected;
}

static void schedule_report(int completed, int total, void *opaque) {
    schedule_progress *state = opaque;
    report(state->callback, state->opaque, "precompute AdaLN", completed, total);
}

static h3_dit *load_dit(const char *weight_directory,
                        const char *shader_source_path,
                        const h3_text_embedding *text,
                        const h3_layout *layout,
                        const h3_sigma_schedule *sigmas,
                        h3_lora *lora, h3_lora *adaln_lora,
                        const char *adaln_curve_path,
                        unsigned active_blocks,
                        unsigned core_reuse_interval,
                        int token_reduction,
                        int ssd_streaming,
                        float spatial_rope_scale, float cond_aug,
                        int use_slower_bf16_mlp,
                        int use_slower_bf16_qkv,
                        int use_slower_bf16_attention_output,
                        int use_slower_row_major_attention_output,
                        int use_slower_unfused_int8_inputs,
                        int use_slower_unfused_qkv_rope,
                        int use_slower_scalar_qkv_rms,
                        int use_slower_uncached_int8_scales,
                        int use_slower_dynamic_fc1_k,
                        int use_slower_grouped_quantizer,
                        int use_int8_row_fc2,
                        const float *condition_video_rows,
                        size_t condition_video_elements,
                        const float *condition_audio_rows,
                        size_t condition_audio_elements,
                        h3_dit_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !layout || !sigmas ||
        (ssd_streaming != 0 && ssd_streaming != 1) ||
        !isfinite(spatial_rope_scale) || spatial_rope_scale <= 0.0f ||
        !isfinite(cond_aug) || cond_aug < 0.0f || cond_aug > 1.0f ||
        active_blocks < H3_DIT_BLOCKS / 2 ||
        active_blocks > H3_DIT_BLOCKS || core_reuse_interval < 1 ||
        core_reuse_interval > 6) {
        fail(error, error_size, "invalid DiT load arguments");
        return NULL;
    }
    h3_dit *dit = calloc(1, sizeof(*dit));
    if (!dit) {
        fail(error, error_size, "out of memory creating DiT model");
        h3_lora_free(lora);
        if (adaln_lora != lora) h3_lora_free(adaln_lora);
        return NULL;
    }
    dit->lora = lora;
    dit->adaln_lora = adaln_lora;
    dit->fused_mlp = getenv("H3_DISABLE_FUSED_MLP") == NULL;
    /* The released final heads are F32, but their inputs are already BF16.
     * Converting these small weights once selects the Iris-derived tiled
     * linear and eliminates two full-width casts plus the scalar F32 kernel.
     * Keep the old path available for close-reference diagnosis. */
    dit->bf16_final = getenv("H3_DIT_F32_FINAL") == NULL;
    dit->core_reuse_interval = core_reuse_interval;
    dit->ssd_streaming = ssd_streaming;
    dit->spatial_rope_scale = spatial_rope_scale;
    dit->cond_aug = cond_aug;
    dit->ref_strength = 1.0f;
    dit->ref_weights = NULL;
    dit->ref_weight_count = 0;
    configure_active_blocks(dit, active_blocks);
    if (!copy_layout(dit, layout, error, error_size) ||
        !validate_layout(dit, text, error, error_size) ||
        !configure_token_reduction(dit, token_reduction,
                                   error, error_size)) goto failed;
    size_t wanted_video_condition =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio_condition =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video_condition ||
        condition_audio_elements != wanted_audio_condition ||
        (wanted_video_condition && !condition_video_rows) ||
        (wanted_audio_condition && !condition_audio_rows)) {
        fail(error, error_size,
             "condition row elements do not match the packed DiT layout");
        goto failed;
    }
    dit->sigmas = *sigmas;
    dit->weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!dit->weights) goto failed;
    if (adaln_curve_path) {
        dit->adaln_weights = h3_weight_store_open(adaln_curve_path, error,
                                                  error_size);
        if (!dit->adaln_weights) goto failed;
        const char *curve_keys[] = {
            "adaln_t_table", "diffusion_model.adaln_t_table",
            "transformer.adaln_t_table", "model.adaln_t_table"
        };
        int has_curve_table = 0;
        for (size_t index = 0; index < sizeof(curve_keys) /
                                       sizeof(curve_keys[0]); index++) {
            if (h3_weight_find(dit->adaln_weights, curve_keys[index], NULL)) {
                has_curve_table = 1;
                break;
            }
        }
        if (!has_curve_table) {
            fail(error, error_size,
                 "AdaLN curve model has no adaln_t_table: %s",
                 adaln_curve_path);
            goto failed;
        }
    }
    dit->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!dit->gpu) goto failed;
    dit->nax_mlp = dit->fused_mlp && h3_gpu_has_nax_mlp(dit->gpu);
    dit->int8_mlp = !dit->ssd_streaming && dit->fused_mlp &&
                    !use_slower_bf16_mlp &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_qkv = !dit->ssd_streaming && !use_slower_bf16_qkv &&
                    dit->sequence >= 128 &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_attention_out = !dit->ssd_streaming &&
                              !use_slower_bf16_attention_output &&
                              dit->sequence >= 128 &&
                              h3_gpu_has_int8_mlp(dit->gpu);
    dit->use_slower_row_major_attention_output =
        use_slower_row_major_attention_output;
    dit->use_slower_unfused_int8_inputs =
        use_slower_unfused_int8_inputs;
    dit->use_slower_unfused_qkv_rope =
        use_slower_unfused_qkv_rope;
    dit->use_slower_scalar_qkv_rms = use_slower_scalar_qkv_rms;
    dit->use_slower_uncached_int8_scales =
        use_slower_uncached_int8_scales;
    dit->use_slower_dynamic_fc1_k = use_slower_dynamic_fc1_k;
    dit->keep_bf16_attention_out = dit->int8_attention_out &&
        (getenv("H3_INT8_KEEP_BF16_ATTENTION_OUT") ||
         getenv("H3_BENCH_INT8_ATTENTION_OUT_AB"));
    dit->keep_bf16_qkv = dit->int8_qkv &&
        (getenv("H3_INT8_KEEP_BF16_QKV") ||
         getenv("H3_BENCH_INT8_QKV_AB"));
    dit->use_slower_grouped_quantizer = use_slower_grouped_quantizer;
    dit->use_int8_row_fc2 = dit->int8_mlp && use_int8_row_fc2;
    dit->keep_bf16_mlp = dit->int8_mlp &&
        (getenv("H3_INT8_KEEP_BF16_MLP") ||
         getenv("H3_BENCH_INT8_MLP_AB") ||
         getenv("H3_INT8_MLP_STAGE"));
    h3_gpu_profile_set_label(dit->gpu, "H3 DiT");
    report(progress, progress_opaque, "refine text", 0, 1);
    if (!refine_text(dit, text, error, error_size)) goto failed;
    report(progress, progress_opaque, "refine text", 1, 1);
    h3_gpu_profile_mark(dit->gpu, "refine text");
    schedule_progress schedule_state = {progress, progress_opaque};
    dit->schedule = h3_dit_schedule_precompute(
        dit->weights, dit->gpu, sigmas, dit->video_condition_rows != 0,
        dit->audio_condition_rows != 0, cond_aug,
        dit->lora, dit->adaln_lora, dit->adaln_weights,
        schedule_report, &schedule_state, error, error_size);
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active,
                              H3_DIT_BLOCKS);
    }
    h3_gpu_profile_mark(dit->gpu, "schedule precompute");
    int ok = dit->schedule && prepare_rope(dit, error, error_size);
    h3_gpu_profile_mark(dit->gpu, "rope");
    if (ok && text->tags && dit->text_rows) {
        dit->text_tags = malloc(dit->text_rows);
        if (!dit->text_tags) {
            fail(error, error_size, "out of memory copying text modality tags");
            ok = 0;
        } else {
            memcpy(dit->text_tags, text->tags, dit->text_rows);
        }
    }
    if (ok) ok = prepare_maps(dit, dit->text_tags, dit->text_rows, error,
                              error_size);
    if (ok) ok = prepare_projection_maps(dit, error, error_size);
    if (ok) ok = prepare_token_reduction_maps(dit, error, error_size);
    h3_gpu_profile_mark(dit->gpu, "row maps");
    if (ok) ok = load_core(dit, progress, progress_opaque, error, error_size);
    if (ok) ok = pdd_prepare_heads(dit, error, error_size);
    h3_gpu_profile_mark(dit->gpu, "weights and LoRA");
    if (ok) ok = allocate_activations(dit, error, error_size);
    h3_gpu_profile_mark(dit->gpu, "activations");
    if (!ok) goto failed;
    if (dit->lora && h3_lora_active(dit->lora) && !dit->ssd_streaming) {
        fprintf(stderr, "h3: LoRA merged into %zu DiT adapters\n",
                h3_lora_applied_count(dit->lora));
    }
    if ((wanted_video_condition && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows,
             wanted_video_condition)) ||
        (wanted_audio_condition && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows,
             wanted_audio_condition))) {
        fail(error, error_size, "cannot write persistent DiT condition rows");
        goto failed;
    }
    h3_gpu_profile_mark(dit->gpu, "load");
    return dit;
failed:
    h3_dit_free(dit);
    return NULL;
}

h3_dit *h3_dit_load_t2va(const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         h3_lora *lora, h3_lora *adaln_lora,
                         const char *adaln_curve_path,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale, float cond_aug,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    lora, adaln_lora, adaln_curve_path,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale, cond_aug,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    NULL, 0, NULL, 0, progress, progress_opaque,
                    error, error_size);
}

h3_dit *h3_dit_load_conditioned(
                         const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         h3_lora *lora, h3_lora *adaln_lora,
                         const char *adaln_curve_path,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale, float cond_aug,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         const float *condition_video_rows,
                         size_t condition_video_elements,
                         const float *condition_audio_rows,
                         size_t condition_audio_elements,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    lora, adaln_lora, adaln_curve_path,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale, cond_aug,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    condition_video_rows, condition_video_elements,
                    condition_audio_rows, condition_audio_elements,
                    progress, progress_opaque, error, error_size);
}

static int enter_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    int ok;
    if (dit->token_reduction_grouped)
        ok = h3_gpu_token_pool_group_bf16(
            dit->gpu, dit->attention_output, dit->hidden, 0,
            original, dit->token_original_offset, dit->attention_output,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_group_sources, dit->token_group_counts,
            dit->sequence, dit->reduced_sequence, dit->token_baseline_rows,
            HIDDEN, dit->group_stride);
    else
        ok = h3_gpu_token_pool_bf16(
            dit->gpu, dit->attention_output, dit->hidden, 0,
            original, dit->token_original_offset, dit->attention_output,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_pool_pairs, dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN);
    if (!gpu_op(dit, ok, error, error_size,
                "snapshot and pool video tokens")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int enter_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    int ok;
    if (dit->token_reduction_grouped)
        ok = h3_gpu_token_pool_group_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            dit->hidden, 0, original, dit->token_original_offset,
            dit->attention_output, dit->token_baseline_offset,
            dit->token_baseline_indices, dit->token_group_sources,
            dit->token_group_counts, weight->norm1, modulation,
            dit->reduced_row_maps[step], dit->sequence,
            dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
            SLOTS, 0, 1, dit->group_stride, 1e-5f);
    else
        ok = h3_gpu_token_pool_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            dit->hidden, 0, original, dit->token_original_offset,
            dit->attention_output, dit->token_baseline_offset,
            dit->token_baseline_indices, dit->token_pool_pairs,
            weight->norm1, modulation, dit->reduced_row_maps[step],
            dit->sequence, dit->reduced_sequence, dit->token_baseline_rows,
            HIDDEN, SLOTS, 0, 1, 1e-5f);
    if (!gpu_op(dit, ok, error, error_size,
                "snapshot, pool, and apply attention AdaLN")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int leave_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_expand_delta_bf16(
            dit->gpu, dit->mod_attention, original,
            dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, dit->sequence,
            dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
            dit->video_target_start,
            dit->token_reduction_scale), error, error_size,
            "restore full video-token grid")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->mod_attention;
    dit->mod_attention = swap;
    dit->token_reduction_active = 0;
    return 1;
}

static int leave_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_expand_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            original, dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, weight->norm1, modulation,
            dit->row_maps[step], dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN, dit->video_target_start,
            dit->token_reduction_scale, SLOTS, 0, 1, 1e-5f),
            error, error_size, "restore tokens and apply attention AdaLN"))
        return 0;
    h3_gpu_tensor *reduced = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = reduced;
    dit->token_reduction_active = 0;
    return 1;
}

/* True when `spec` ("0:0,25:3") lists this block/step pair. Shared by the QKV
 * dump and the dense diagnostic so a 100k-token run can score only a handful
 * of blocks instead of paying for a dense SDPA at every layer and step. */
static int sparse_at_matches(const char *spec, unsigned index, int step) {
    if (!spec || !*spec) return 1;
    char copy[256];
    snprintf(copy, sizeof(copy), "%s", spec);
    char *cursor = copy;
    while (cursor && *cursor) {
        char *comma = strchr(cursor, ',');
        if (comma) *comma = '\0';
        unsigned want_block = 0;
        int want_step = 0;
        if (sscanf(cursor, "%u:%d", &want_block, &want_step) == 2 &&
            want_block == index && want_step == step)
            return 1;
        cursor = comma ? comma + 1 : NULL;
    }
    return 0;
}

/* Dump one or more layer/step Q/K/V samples so an external reference can score
 * tail approximations against the exact attention. Off unless
 * H3_SPARSE_DUMP_QKV names a directory. H3_SPARSE_DUMP_AT lists captures as
 * block:step pairs ("0:0,25:3"); H3_SPARSE_DUMP_BLOCK/STEP still work and
 * default to 0:0 when neither is set. Each capture lands in its own subdir as
 * raw little-endian bf16 in [token][head][dim] order plus a meta.txt the loader
 * reads; the tensors themselves may be head-major, so the flag is recorded
 * rather than silently un-permuted. */
static int sparse_dump_qkv(h3_dit *dit, unsigned index, int step,
                           uint32_t rows, int head_major) {
    const char *root = getenv("H3_SPARSE_DUMP_QKV");
    if (!root || !*root) return 1;
    char spec[256];
    const char *at = getenv("H3_SPARSE_DUMP_AT");
    if (at && *at) {
        snprintf(spec, sizeof(spec), "%s", at);
    } else {
        const char *block_env = getenv("H3_SPARSE_DUMP_BLOCK");
        const char *step_env = getenv("H3_SPARSE_DUMP_STEP");
        snprintf(spec, sizeof(spec), "%d:%d",
                 block_env ? atoi(block_env) : 0,
                 step_env ? atoi(step_env) : 0);
    }
    int wanted = 0;
    char *cursor = spec;
    while (cursor && *cursor) {
        char *comma = strchr(cursor, ',');
        if (comma) *comma = '\0';
        unsigned want_block = 0;
        int want_step = 0;
        if (sscanf(cursor, "%u:%d", &want_block, &want_step) == 2 &&
            want_block == index && want_step == step)
            wanted = 1;
        cursor = comma ? comma + 1 : NULL;
        if (wanted) break;
    }
    if (!wanted) return 1;
    /* One capture per spec: with classifier-free guidance the block runs
     * twice per step, and a second write would silently replace the sample a
     * mass dump taken on the first pass refers to. */
    static unsigned dumped_block[16];
    static int dumped_step[16];
    static int dumped_slots;
    for (int known = 0; known < dumped_slots; known++)
        if (dumped_block[known] == index && dumped_step[known] == step)
            return 1;
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s/b%u_s%d", root, index, step);
    mkdir(dir, 0777);
    const size_t count = (size_t)rows * INNER;
    uint16_t *q = malloc(count * sizeof(*q));
    uint16_t *k = malloc(count * sizeof(*k));
    uint16_t *v = malloc(count * sizeof(*v));
    if (!q || !k || !v) {
        free(q); free(k); free(v);
        fprintf(stderr, "h3: sparse qkv dump: out of memory\n");
        return 0;
    }
    int ok = h3_gpu_submit(dit->gpu) &&
             h3_gpu_tensor_read_bf16(dit->query, q, count) &&
             h3_gpu_tensor_read_bf16(dit->key, k, count) &&
             h3_gpu_tensor_read_bf16(dit->value, v, count);
    if (ok && !h3_gpu_begin(dit->gpu)) ok = 0;
    if (ok) {
        char path[1024];
        struct { const char *name; const uint16_t *data; } parts[3] = {
            {"q.bin", q}, {"k.bin", k}, {"v.bin", v}
        };
        for (int i = 0; i < 3 && ok; i++) {
            snprintf(path, sizeof(path), "%s/%s", dir, parts[i].name);
            FILE *f = fopen(path, "wb");
            if (!f) { ok = 0; break; }
            ok = fwrite(parts[i].data, sizeof(uint16_t), count, f) == count;
            fclose(f);
        }
        if (ok) {
            snprintf(path, sizeof(path), "%s/meta.txt", dir);
            FILE *f = fopen(path, "w");
            if (!f) ok = 0;
            else {
                fprintf(f, "tokens %u\nheads %d\ndim %d\nhead_major %d\n"
                           "block %u\nstep %d\n",
                        rows, (int)HEADS, (int)HEAD_DIM, head_major,
                        index, step);
                fclose(f);
            }
        }
        if (ok) {
            fprintf(stderr, "h3: dumped qkv block %u step %d, %u tokens, "
                            "%zu MB each -> %s\n", index, step, rows,
                    count * sizeof(uint16_t) / (1024 * 1024), dir);
            if (dumped_slots < (int)(sizeof(dumped_block) / sizeof(*dumped_block))) {
                dumped_block[dumped_slots] = index;
                dumped_step[dumped_slots] = step;
                dumped_slots++;
            }
        }
    }
    free(q); free(k); free(v);
    if (!ok) fprintf(stderr, "h3: sparse qkv dump failed\n");
    return ok;
}

static int run_block(h3_dit *dit, unsigned index, int step,
                     h3_dit_block *weight,
                     int attention_adaln_ready,
                     int attention_input_quantized,
                     int fuse_next_attention, unsigned next_index,
                     int *next_attention_adaln_ready,
                     int *next_attention_input_quantized,
                     char *error, size_t error_size) {
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(dit->schedule,
                                                            index);
    /* Mode 2 (keys/values only) keeps every stage on the full grid and only
     * shrinks the SDPA key/value set; mode 1 also pools queries. */
    int kv_pool = dit->token_reduction_active &&
        dit->token_reduction_attention_only == 2;
    int reduced_rows = dit->token_reduction_active && !kv_pool;
    h3_gpu_tensor *row_map = reduced_rows ?
        dit->reduced_row_maps[step] : dit->row_maps[step];
    h3_gpu_tensor *rope_cos = reduced_rows ?
        dit->reduced_rope_cos : dit->rope_cos;
    h3_gpu_tensor *rope_sin = reduced_rows ?
        dit->reduced_rope_sin : dit->rope_sin;
    uint32_t rows = reduced_rows ?
        dit->reduced_sequence : dit->sequence;
    /* Attention-only merging keeps the residual stream and the MLP on the
     * full token grid; only the QKV/SDPA branch runs on pooled tokens. */
    int attention_only = dit->token_reduction_active &&
        dit->token_reduction_attention_only == 1;
#define OP(call, label) do {                                                    \
    double op_profile_start = (dit_op_profile_enabled() ||                      \
        dit_op_gpu_profile_enabled()) ? dit_op_profile_now() : 0.0;             \
    int op_profile_ok = (call);                                                \
    dit_op_profile_record(label, op_profile_start);                            \
    if (!gpu_op(dit, op_profile_ok, error, error_size, label)) return 0;       \
    if (dit_op_gpu_profile_enabled()) {                                       \
        h3_gpu_stats profile_before, profile_after;                           \
        double profile_wait_started = dit_op_profile_now();                  \
        if (!h3_gpu_get_stats(dit->gpu, &profile_before) ||                   \
            !h3_gpu_submit(dit->gpu) ||                                       \
            !h3_gpu_get_stats(dit->gpu, &profile_after) ||                    \
            !h3_gpu_begin(dit->gpu)) return 0;                                \
        dit_op_profile_record_gpu(                                           \
            label, profile_after.gpu_seconds - profile_before.gpu_seconds);  \
        dit_op_profile_record_wait(                                          \
            label, dit_op_profile_now() - profile_wait_started);             \
    }                                                                         \
} while (0)
    int broadcast_refresh = 1;
    if (dit->broadcast_attention && !dit->token_reduction_active) {
        unsigned steps = (unsigned)dit->sigmas.steps;
        unsigned warm = steps * 4u / 30u;
        if (warm < 1) warm = 1;
        if (warm > 4) warm = 4;
        unsigned tail = steps * 2u / 30u;
        if (tail < 1) tail = 1;
        if (tail > 2) tail = 2;
        broadcast_refresh = (unsigned)step < warm ||
            (unsigned)step + tail >= steps ||
            (((unsigned)step - warm) % dit->broadcast_k) == 0;
    }
    if (dit->broadcast_attention && !broadcast_refresh &&
        dit->broadcast_valid[index]) {
        OP(h3_gpu_copy_bf16(dit->gpu, dit->attention_output, 0,
            dit->broadcast_cache, (size_t)index * rows * HIDDEN,
            (size_t)rows * HIDDEN), "reuse attention broadcast");
    } else {
    if (!attention_adaln_ready) {
        if (attention_only) {
            h3_gpu_tensor *original = dit->token_original_in_qkv ?
                dit->qkv : dit->token_original;
            if (dit->token_reduction_grouped)
                OP(h3_gpu_token_pool_group_adaln_bf16(
                    dit->gpu, dit->attention_output, dit->mod_attention,
                    dit->hidden, 0, original, dit->token_original_offset,
                    dit->attention_output, dit->token_baseline_offset,
                    dit->token_baseline_indices, dit->token_group_sources,
                    dit->token_group_counts, weight->norm1, modulation,
                    dit->reduced_row_maps[step], dit->sequence,
                    dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
                    SLOTS, 0, 1, dit->group_stride, 1e-5f),
                   "pool attention tokens and apply AdaLN");
            else
                OP(h3_gpu_token_pool_adaln_bf16(
                    dit->gpu, dit->attention_output, dit->mod_attention,
                    dit->hidden, 0, original, dit->token_original_offset,
                    dit->attention_output, dit->token_baseline_offset,
                    dit->token_baseline_indices, dit->token_pool_pairs,
                    weight->norm1, modulation, dit->reduced_row_maps[step],
                    dit->sequence, dit->reduced_sequence,
                    dit->token_baseline_rows, HIDDEN, SLOTS, 0, 1, 1e-5f),
                   "pool attention tokens and apply AdaLN");
        } else
            OP(h3_gpu_adaln_bf16(dit->gpu, dit->mod_attention, dit->hidden,
                weight->norm1, modulation, row_map, rows, HIDDEN, SLOTS,
                0, 1, 1e-5f), "DiT attention AdaLN");
    }
    if (dit->int8_qkv && !getenv("H3_DISABLE_INT8_QKV")) {
        OP(h3_gpu_grouped_qkv_linear_rope_int8(
            dit->gpu, dit->query, dit->key, dit->value,
            dit->int8_activation, dit->int8_activation_scales,
            dit->mod_attention, weight->qkv_int8, weight->qkv_scales,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin,
            rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f,
            attention_input_quantized,
            dit->use_slower_unfused_qkv_rope,
            dit->use_slower_scalar_qkv_rms,
            dit->use_slower_uncached_int8_scales),
           "DiT int8 QKV projection/norm/RoPE");
    } else {
        OP(h3_gpu_grouped_qkv_linear_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            dit->mod_attention, weight->qkv, weight->q_norm, weight->k_norm,
            rope_cos, rope_sin, rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF,
            1e-5f), "DiT QKV projection/norm/RoPE");
    }
    /* Reference strength: ComfyUI scales the reference blocks' value rows in
     * self-attention (v[:, :hw] *= reference_strength) and nothing else. The
     * reference segments sit before the target streams (and token reduction
     * never pools them), so their [start, stop) indices are valid in the
     * projected value on both the full and reduced grids. Skip the exact path
     * at 1.0; the kernel reads the head-major flag the QKV projection set. */
    if (dit->ref_strength != 1.0f || dit->ref_weight_count) {
        for (size_t seg = 0; seg < dit->layout.segment_count; seg++) {
            const h3_segment *segment = &dit->layout.segments[seg];
            if (segment->kind != H3_SEG_REF_IMAGE &&
                segment->kind != H3_SEG_REF_AUDIO) continue;
            float strength = dit->ref_strength;
            if (segment->ref_index < dit->ref_weight_count &&
                dit->ref_weights[segment->ref_index] >= 0.0f)
                strength = dit->ref_weights[segment->ref_index];
            if (strength == 1.0f) continue;
            uint32_t begin = (uint32_t)segment->start;
            uint32_t end = (uint32_t)segment->stop;
            if (end > rows) end = rows;
            if (begin >= end) continue;
            OP(h3_gpu_scale_value_rows_bf16(
                dit->gpu, dit->value, rows, HEADS, HEAD_DIM, begin, end,
                strength), "DiT reference value strength");
        }
    }
    /* Keys/values only: pool after RoPE so the query grid, the residual
     * stream and the MLP stay full. The pending layout flag is consumed by
     * the SDPA call below, so read it here. */
    if (kv_pool) {
        int head_major_inputs =
            h3_gpu_head_major_attention_inputs(dit->gpu);
        if (dit->token_reduction_grouped) {
            OP(h3_gpu_token_pool_group_avg_bf16(
                dit->gpu, dit->token_key_pool, dit->key,
                dit->token_group_sources, dit->token_group_counts,
                rows, dit->reduced_sequence, INNER, HEAD_DIM,
                head_major_inputs, dit->group_stride), "pool attention keys");
            OP(h3_gpu_token_pool_group_avg_bf16(
                dit->gpu, dit->token_value_pool, dit->value,
                dit->token_group_sources, dit->token_group_counts,
                rows, dit->reduced_sequence, INNER, HEAD_DIM,
                head_major_inputs, dit->group_stride), "pool attention values");
        } else {
            OP(h3_gpu_token_pool_avg_bf16(
                dit->gpu, dit->token_key_pool, dit->key, dit->token_pool_pairs,
                rows, dit->reduced_sequence, INNER, HEAD_DIM,
                head_major_inputs), "pool attention keys");
            OP(h3_gpu_token_pool_avg_bf16(
                dit->gpu, dit->token_value_pool, dit->value,
                dit->token_pool_pairs, rows, dit->reduced_sequence, INNER,
                HEAD_DIM, head_major_inputs), "pool attention values");
        }
    }
    int int8_attention_output = dit->int8_attention_out &&
        !getenv("H3_DISABLE_INT8_ATTENTION_OUT");
    /* Sol-Attn replaces the dense SDPA on the tiles it routes. While token
     * reduction is active the running Q/K/V live on the merged grid, which is
     * shorter than the layout the sparse plan was built for; routing those
     * tiles would read past the merged tensor. The two reductions also stack
     * on the same video rows. Keep the merged window dense: token reduction
     * merges, Sol-Attn stays off there and resumes once the rows are restored.
     * The pooled key/value path of token reduction is a different reduction
     * and keeps its own SDPA as well. */
    const uint32_t sparse_fixed_blocks = dit->sparse_topk_blocks
        ? dit->sparse_topk_blocks : sparse_topk_blocks_from_env();
    const size_t sparse_tiles = (dit->layout.seq_len + H3_SPARSE_BLOCK - 1) /
                                H3_SPARSE_BLOCK;
    const uint32_t sparse_budget = sparse_fixed_blocks
        ? (sparse_fixed_blocks > sparse_tiles ? (uint32_t)sparse_tiles
                                              : sparse_fixed_blocks)
        : (uint32_t)ceil(dit->sparse_topk * (float)sparse_tiles);
    /* Selecting every tile leaves no approximation for the sparse path to make.
     * Its tile-wise online softmax still rounds differently from dense SDPA
     * (observed mean error grows from 0.000312 at block 0 to 0.002210 at block
     * 34 on a real 17,398-token canvas), and those differences can amplify over
     * a low-step diffusion run. Use the exact dense kernel for this opt-in
     * reference mode; it is also substantially faster than routing every tile. */
    const int sparse_all_tiles =
        (dit->sparse_topk > 0.0f || sparse_fixed_blocks) &&
        sparse_budget >= sparse_tiles;
    int sparse_attention = dit->sparse_enabled && !sparse_all_tiles &&
        !dit->token_reduction_active && !kv_pool &&
        (int)dit->layout.seq_len >= dit->sparse_min_tokens &&
        step + h3_dit_schedule_first_step(dit->schedule) >= dit->sparse_start &&
        index >= dit->sparse_block_start;
    if (getenv("H3_TRACE_BLOCK_SPARSE"))
        fprintf(stderr, "TRACE block %u step %d reduction %d sparse %d rows %u\n",
                index, step, dit->token_reduction_active, sparse_attention, rows);
    if (sparse_attention &&
        (!dit->sparse || !h3_sparse_plan_fits(dit->sparse, &dit->layout, HEADS,
                                              dit->sparse_tau))) {
        h3_sparse_plan_free(dit->sparse);
        dit->sparse = h3_sparse_plan_new(dit->gpu, &dit->layout, HEADS,
                                         dit->sparse_tau, error, error_size);
        if (!dit->sparse) return 0;
        h3_sparse_plan_set_topk(dit->sparse, dit->sparse_topk);
        h3_sparse_plan_set_key_mass(dit->sparse, dit->sparse_mass);
        h3_sparse_plan_set_reblock(dit->sparse, dit->reblock_enabled);
    }
    h3_sparse_plan *sparse = sparse_attention ? dit->sparse : NULL;
    int head_major_attention_output = int8_attention_output &&
        !dit->use_slower_row_major_attention_output &&
        !dit->use_slower_uncached_int8_scales &&
        !getenv("H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT");
    /* A diagnostic SDPA consumes the pending QKV layout flag. Capture it
     * before that happens so both the dense reference and the reblock gather
     * interpret the same Q/K/V buffer the same way. */
    int sparse_head_major_inputs =
        sparse_attention ? h3_gpu_head_major_attention_inputs(dit->gpu) : 0;
    if (sparse_attention) {
        int sparse_diag = getenv("H3_SPARSE_DIAG") != NULL;
        if (sparse_diag)
            sparse_diag =
                sparse_at_matches(getenv("H3_SPARSE_DIAG_AT"), index, step);
        size_t diag_count = sparse_diag ? (size_t)rows * INNER : 0;
        h3_gpu_tensor *dense_reference = sparse_diag ?
            h3_gpu_tensor_new_bf16(dit->gpu, diag_count) : NULL;
        if (sparse_diag && !dense_reference) return 0;
        if (sparse_diag) {
            if (sparse_head_major_inputs)
                OP(h3_gpu_sdpa_bf16_head_major_inputs(
                       dit->gpu, dense_reference, dit->query, dit->key,
                       dit->value, rows, HEADS, HEAD_DIM,
                       1.0f / sqrtf((float)HEAD_DIM)),
                   "sparse diagnosis dense reference (head-major inputs)");
            else
                OP(h3_gpu_sdpa_bf16(dit->gpu, dense_reference, dit->query,
                                    dit->key, dit->value, rows, HEADS,
                                    HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
                   "sparse diagnosis dense reference");
        }
        /* The measured Spark layout: queries and keys each get their own
         * capacity-constrained tree, so the tiles group tokens that interact
         * alike. The permuted copies keep the source QKV layout. */
        const h3_gpu_tensor *attn_query = dit->query;
        const h3_gpu_tensor *attn_key = dit->key;
        const h3_gpu_tensor *attn_value = dit->value;
        const h3_gpu_tensor *query_perm = NULL;
        if (dit->reblock_enabled) {
            if (!dit->reblock) {
                dit->reblock = h3_reblock_new(dit->gpu, &dit->layout, HEADS,
                                              error, error_size);
                if (!dit->reblock) return 0;
            }
            if (!h3_reblock_apply(dit->reblock, dit->query, dit->key,
                                  dit->value, HEADS,
                                  sparse_head_major_inputs,
                                  error, error_size))
                return 0;
            attn_query = h3_reblock_query(dit->reblock);
            attn_key = h3_reblock_key(dit->reblock);
            attn_value = h3_reblock_value(dit->reblock);
            query_perm = h3_reblock_perm(dit->reblock);
            h3_sparse_plan_set_reblock(sparse, 1);
        }
        h3_sparse_plan_set_tail_query(
            sparse, dit->sparse_tail_query ||
            getenv("H3_SPARSE_TAIL_QUERY") != NULL);
        const char *reweight = getenv("H3_SPARSE_REWEIGHT");
        h3_sparse_plan_set_reweight(sparse, reweight && atoi(reweight) > 0);
        h3_sparse_plan_set_topk_blocks(sparse, sparse_fixed_blocks);
        /* The following int8 projection consumes [head,token,dim] whenever
         * head_major_attention_output is set. Sparse attention must write that
         * same layout automatically: leaving it row-major transposes heads and
         * tokens at the projection boundary and collapses the rendered video.
         * The old opt-in flag is retained for API compatibility, but correctness
         * may not depend on a caller remembering it. Diagnostics keep row-major
         * output so the raw sparse and dense SDPA tensors remain comparable. */
        h3_sparse_plan_set_output_head_major(
            sparse, head_major_attention_output && sparse_head_major_inputs &&
            !sparse_diag);
        if (!h3_sparse_attention(sparse, dit->attention_heads,
                                 attn_query, attn_key, attn_value, query_perm,
                                 error, error_size))
            return 0;
        if (sparse_diag) {
            /* Both results were encoded into the same command buffer, so
             * read them together after the caller submits this step. The
             * comparison is deferred to the next step's entry. */
            if (!h3_gpu_submit(dit->gpu)) return 0;
            uint16_t *sparse_bits = malloc(diag_count * sizeof(*sparse_bits));
            uint16_t *dense_bits = malloc(diag_count * sizeof(*dense_bits));
            if (!sparse_bits || !dense_bits) {
                free(sparse_bits);
                free(dense_bits);
                return 0;
            }
            int readable =
                h3_gpu_tensor_read_bf16(dit->attention_heads, sparse_bits,
                                        diag_count) &&
                h3_gpu_tensor_read_bf16(dense_reference, dense_bits,
                                        diag_count);
            const char *dense_dump = getenv("H3_SPARSE_DUMP_DENSE");
            if (readable && dense_dump && *dense_dump) {
                FILE *df = fopen(dense_dump, "wb");
                if (df) {
                    const size_t wrote = fwrite(dense_bits, sizeof(uint16_t),
                                                diag_count, df);
                    fclose(df);
                    if (wrote == diag_count)
                        fprintf(stderr,
                                "h3: diag dense reference dumped (%zu)\n",
                                diag_count);
                }
            }
            if (readable) {
                double difference = 0.0, magnitude = 0.0, worst = 0.0;
                size_t over = 0;
                for (size_t d = 0; d < diag_count; d++) {
                    uint32_t a_bits = (uint32_t)sparse_bits[d] << 16;
                    uint32_t b_bits = (uint32_t)dense_bits[d] << 16;
                    float a, b;
                    memcpy(&a, &a_bits, sizeof(a));
                    memcpy(&b, &b_bits, sizeof(b));
                    double delta = fabs((double)a - (double)b);
                    difference += delta;
                    magnitude += (double)b * (double)b;
                    if (delta > worst) worst = delta;
                    if (delta > 0.1) over++;
                }
                fprintf(stderr,
                        "h3: H3_SPARSE_DIAG block %u step %d rows %u hm %d: "
                        "mean |sparse-dense| %.6f rms %.6f worst %.6f "
                        ">0.1 %zu/%zu\n",
                        index, step, rows, sparse_head_major_inputs,
                        difference / (double)diag_count,
                        sqrt(magnitude / (double)diag_count), worst, over,
                        diag_count);
            } else {
                fprintf(stderr, "h3: H3_SPARSE_DIAG step %d: read failed\n",
                        step);
            }
            free(sparse_bits);
            free(dense_bits);
            h3_gpu_tensor_free(dense_reference);
            if (!h3_gpu_begin(dit->gpu)) return 0;
        }
        if (!sparse_dump_qkv(dit, index, step, rows,
                             sparse_head_major_inputs)) return 0;
        if (h3_sparse_plan_args(sparse)->output_head_major)
            head_major_attention_output = 1;
        if (getenv("H3_SPARSE_STATS")) {
            double fraction = 0.0;
            if (h3_sparse_routed_fraction(sparse, &fraction))
                fprintf(stderr, "h3: Sol-Attn step %d routed %.1f%% of the "
                        "tiles\n", step, 100.0 * fraction);
            h3_sparse_route_diag(sparse, step);
        }
    } else if (kv_pool)
        OP(h3_gpu_sdpa_bf16_split(
            dit->gpu, dit->attention_heads, dit->query, dit->token_key_pool,
            dit->token_value_pool, rows, dit->reduced_sequence, HEADS,
            HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM),
            head_major_attention_output),
           "DiT pooled-key attention");
    else if (head_major_attention_output) {
        int head_batch_sdpa =
            (HEADS == 56 && HEAD_DIM == 128 && rows >= 12288 &&
             !getenv("H3_DISABLE_HEAD_BATCH_SDPA")) ||
            getenv("H3_DIT_HEAD_BATCH_SDPA") != NULL;
        if (head_batch_sdpa)
            OP(h3_gpu_sdpa_bf16_head_batch(
                dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
                rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
               "DiT head-batch full attention");
        else
            OP(h3_gpu_sdpa_bf16_head_major_output(
                dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
                rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
               "DiT head-major full attention");
    }
    else
        OP(h3_gpu_sdpa_bf16(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT full attention");
    if (int8_attention_output) {
        if (head_major_attention_output)
            OP(h3_gpu_linear_int8_head_major_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, HEADS, HEAD_DIM,
                HIDDEN), "DiT head-major int8 attention output");
        else
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, INNER, HIDDEN,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 attention output");
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->attention_output,
            dit->attention_heads, weight->out, NULL, rows, INNER, HIDDEN),
           "DiT attention output");
    }
    if (dit->broadcast_attention) {
        OP(h3_gpu_copy_bf16(dit->gpu, dit->broadcast_cache,
            (size_t)index * rows * HIDDEN, dit->attention_output, 0,
            (size_t)rows * HIDDEN), "store attention broadcast");
        dit->broadcast_valid[index] = 1;
    }
    }
    if (attention_only) {
        OP(h3_gpu_token_gather_bf16(
            dit->gpu, dit->token_branch, dit->attention_output,
            dit->token_expand_parents, dit->sequence, HIDDEN),
           "broadcast attention update onto full tokens");
        rows = dit->sequence;
        row_map = dit->row_maps[step];
    }
    h3_gpu_tensor *attention_branch = attention_only ?
        dit->token_branch : dit->attention_output;
    h3_gpu_tensor *attention_residual = attention_only ?
        dit->token_original : dit->hidden;
    int fused_int8_mlp_input = dit->int8_mlp &&
        !dit->use_slower_unfused_int8_inputs &&
        !getenv("H3_DISABLE_FUSED_INT8_MLP_INPUT") &&
        !getenv("H3_INT8_MLP_STAGE");
    if (fused_int8_mlp_input) {
        uint32_t padded_rows = (rows + 127u) & ~127u;
        OP(h3_gpu_gate_adaln_quantize_int8(
            dit->gpu, dit->hidden, dit->int8_activation,
            dit->int8_activation_scales, attention_residual,
            attention_branch, weight->norm2, modulation, modulation,
            row_map, rows, padded_rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate, MLP AdaLN and int8 quantization");
    } else if (!getenv("H3_DISABLE_FUSED_GATE_ADALN")) {
        OP(h3_gpu_gate_adaln_bf16(
            dit->gpu, dit->hidden, dit->mod_mlp, attention_residual,
            attention_branch, weight->norm2, modulation, modulation,
            row_map,
            rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate and MLP AdaLN");
    } else {
        OP(h3_gpu_gate_bf16(dit->gpu, dit->hidden, attention_residual,
            attention_branch, modulation, row_map, rows, HIDDEN,
            SLOTS, 2), "DiT attention gate");
        OP(h3_gpu_adaln_bf16(
            dit->gpu, dit->mod_mlp, dit->hidden, weight->norm2,
            modulation, row_map, rows, HIDDEN, SLOTS, 3, 4, 1e-5f),
           "DiT MLP AdaLN");
    }
    h3_gpu_tensor *mlp_output = dit->activation_aliases ?
        dit->attention_output : dit->mlp_output;
    if (dit->int8_mlp &&
        (!getenv("H3_DISABLE_INT8_MLP") ||
         !weight->fc1 || !weight->fc2)) {
        OP(h3_gpu_mlp_int8_bf16(
            dit->gpu, mlp_output, dit->activated, dit->int8_activation,
            dit->int8_activation_scales, dit->mod_mlp,
            weight->fc1_int8, weight->fc1_scales,
            weight->fc2_int8, weight->fc2_scales,
            weight->fc1, weight->fc2,
            rows, HIDDEN, FFN, HIDDEN,
            dit->use_slower_grouped_quantizer,
            dit->use_slower_dynamic_fc1_k, dit->use_int8_row_fc2,
            fused_int8_mlp_input),
           "DiT int8 fused MLP");
    } else if (dit->nax_mlp && !getenv("H3_DISABLE_NAX_MLP")) {
        OP(h3_gpu_mlp_nax_bf16(dit->gpu, mlp_output, dit->activated,
            dit->mod_mlp, weight->fc1, weight->fc2, rows, HIDDEN, FFN,
            HIDDEN), "DiT NAX fused MLP");
    } else if (dit->fused_mlp) {
        OP(h3_gpu_mlp_bf16(dit->gpu, mlp_output, dit->mod_mlp,
            weight->fc1, weight->fc2, rows, HIDDEN, FFN, HIDDEN),
           "DiT fused MLP");
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->fc1, dit->mod_mlp, weight->fc1,
            NULL, rows, HIDDEN, FFN * 2), "DiT MLP input");
        OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, rows, FFN),
           "DiT SwiGLU");
        OP(h3_gpu_linear_bf16(dit->gpu, mlp_output, dit->activated,
            weight->fc2, NULL, rows, FFN, HIDDEN), "DiT MLP output");
    }
    if (fuse_next_attention) {
        h3_dit_block *next_weight = &dit->blocks[next_index];
        const h3_gpu_tensor *next_modulation = h3_dit_schedule_block(
            dit->schedule, next_index);
        int fuse_int8_qkv_input = dit->int8_qkv &&
            !int8_qkv_hadamard_enabled() &&
            !dit->use_slower_unfused_int8_inputs &&
            !getenv("H3_DISABLE_INT8_QKV") &&
            !getenv("H3_DISABLE_FUSED_INT8_QKV_INPUT");
        if (fuse_int8_qkv_input) {
            uint32_t padded_rows = (rows + 127u) & ~127u;
            OP(h3_gpu_gate_adaln_quantize_int8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden, mlp_output,
                next_weight->norm1, modulation, next_modulation, row_map,
                rows, padded_rows, HIDDEN, SLOTS, 5, 0, 1, 1e-5f),
               "DiT fused MLP gate, next attention AdaLN and int8 quantization");
            *next_attention_input_quantized = 1;
        } else {
            OP(h3_gpu_gate_adaln_bf16(
                dit->gpu, dit->hidden, dit->mod_attention, dit->hidden,
                mlp_output, next_weight->norm1, modulation,
                next_modulation, row_map, rows, HIDDEN, SLOTS, 5, 0, 1,
                1e-5f), "DiT fused MLP gate and next attention AdaLN");
            *next_attention_input_quantized = 0;
        }
        *next_attention_adaln_ready = 1;
    } else {
        OP(h3_gpu_gate_bf16(
            dit->gpu, dit->hidden, dit->hidden, mlp_output,
            modulation, row_map, rows, HIDDEN, SLOTS, 5), "DiT MLP gate");
    }
#undef OP
    return 1;
}

static int encode_forward(h3_dit *dit, int step, int begin, int submit,
                          int disable_command_split, char *error,
                          size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    /* PDD swaps in the fused head of the current denoising block. When the LoRA
     * carries no bank (or the sampler grid is off the trained intervals) these
     * stay on the released single head. */
    const h3_gpu_tensor *final_video_w = dit->final_video_w;
    const h3_gpu_tensor *final_video_b = dit->final_video_b;
    const h3_gpu_tensor *final_audio_w = dit->final_audio_w;
    const h3_gpu_tensor *final_audio_b = dit->final_audio_b;
    int pdd_block = pdd_block_for_step(dit, step);
    if (pdd_block >= 0) {
        final_video_w = dit->pdd_video_w[pdd_block];
        final_video_b = dit->pdd_video_b[pdd_block];
        final_audio_w = dit->pdd_audio_w[pdd_block];
        final_audio_b = dit->pdd_audio_b[pdd_block];
    }
    if (begin) OP(h3_gpu_begin(dit->gpu), "begin DiT forward");
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (dit->fused_patch_pack) {
        if (dit->video_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->video_input, dit->video_patch_w,
                dit->video_patch_b, dit->video_projection_map, dit->sequence,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "project mapped video sources");
        if (dit->audio_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->audio_input, dit->audio_patch_w,
                dit->audio_patch_b, dit->audio_projection_map, dit->sequence,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "project mapped audio sources");
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                if (!dit->video_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->video_input,
                        video_offset * VIDEO_PATCH, dit->video_patch_w,
                        dit->video_patch_b, (uint32_t)segment_rows,
                        VIDEO_PATCH, HIDDEN), "project packed video source");
                video_offset += segment_rows;
            } else {
                if (!dit->audio_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->audio_input,
                        audio_offset * AUDIO_CHANNELS, dit->audio_patch_w,
                        dit->audio_patch_b, (uint32_t)segment_rows,
                        AUDIO_CHANNELS, HIDDEN),
                       "project packed audio source");
                audio_offset += segment_rows;
            }
        }
    } else {
        if (dit->fused_patch_projection) {
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->video_projected, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "fused video patch projection");
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->audio_projected, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "fused audio patch projection");
        } else {
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->video_projected_f32, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "video patch projection");
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->audio_projected_f32, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "audio patch projection");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->video_projected, dit->video_projected_f32,
                dit->video_total_rows * HIDDEN), "video BF16 cast");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->audio_projected, dit->audio_projected_f32,
                dit->audio_total_rows * HIDDEN), "audio BF16 cast");
        }
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->video_projected,
                    video_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack video source");
                video_offset += segment_rows;
            } else {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->audio_projected,
                    audio_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack audio source");
                audio_offset += segment_rows;
            }
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        fail(error, error_size, "DiT segment packing did not consume row sources");
        return 0;
    }
    int evaluate_core = dit->core_reuse_interval == 1 ||
        !dit->core_residual_ready ||
        dit->core_forward_count % dit->core_reuse_interval == 0 ||
        step == h3_dit_schedule_steps(dit->schedule) - 1;
    int use_token_reduction = evaluate_core && dit->token_reduction &&
        (unsigned)(step + h3_dit_schedule_first_step(dit->schedule)) >=
            dit->token_reduction_step_begin &&
        (unsigned)(step + h3_dit_schedule_first_step(dit->schedule)) <
            dit->token_reduction_step_end &&
        !getenv("H3_DISABLE_TOKEN_REDUCTION");
    unsigned early_steps = dit->token_reduction_early_steps;
    /* The deeper early stack was tuned on 20-step runs; at <16 steps it
     * otherwise covers the whole schedule and costs detail. Explicit
     * H3_TOKEN_REDUCTION_EARLY still wins for experiments. */
    if (dit->sigmas.steps < 16 && !getenv("H3_TOKEN_REDUCTION_EARLY"))
        early_steps = 0;
    unsigned token_reduction_end =
        early_steps && (unsigned)step < early_steps ?
            dit->token_reduction_early_end : dit->token_reduction_end;
    uint32_t hidden_elements = dit->sequence * HIDDEN;
    if (evaluate_core && dit->core_reuse_interval > 1)
        OP(h3_gpu_copy_bf16(dit->gpu, dit->core_input, 0, dit->hidden, 0,
                            hidden_elements), "save DiT core input");
    if (evaluate_core) {
        unsigned command_blocks = disable_command_split
            ? 0 : command_block_interval(dit);
        if (dit->ssd_streaming) command_blocks = 0;
        /* Batched command buffers by default on M5 (see
         * command_block_interval): the GPU runs one group of blocks while the
         * CPU encodes the next. H3_DIT_CONTINUE_EVERY_BLOCK=1 restores one
         * buffer per block. Streaming already submits one buffer per block,
         * and a multi-step sampler window keeps one buffer open across
         * evaluations, so the per-block continue is skipped in both cases. */
        const char *continue_env = getenv("H3_DIT_CONTINUE_EVERY_BLOCK");
        int continue_every_block = disable_command_split &&
            !dit->ssd_streaming &&
            !(continue_env && !strcmp(continue_env, "0"));
        unsigned completed_blocks = 0;
        int carried_attention_adaln = 0;
        int carried_attention_input_quantized = 0;
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
            int fused_token_adaln = carried_attention_adaln;
            int fused_attention_input_quantized =
                carried_attention_input_quantized;
            carried_attention_adaln = 0;
            carried_attention_input_quantized = 0;
            if (use_token_reduction &&
                block == dit->token_reduction_begin) {
                if (dit->token_reduction_attention_only) {
                    dit->token_reduction_active = 1;
                    if (dit->token_reduction_attention_only == 1)
                        fused_token_adaln = 0;
                } else {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_POOL_ADALN");
                if (fused_token_adaln) {
                    if (!enter_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!enter_token_reduction(
                               dit, error, error_size)) return 0;
                }
            }
            if (use_token_reduction && block == token_reduction_end) {
                if (dit->token_reduction_attention_only) {
                    dit->token_reduction_active = 0;
                } else {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_ADALN");
                if (fused_token_adaln) {
                    if (!leave_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!leave_token_reduction(
                               dit, error, error_size)) return 0;
                }
            }
            if (!dit->block_active[block]) continue;
            unsigned next_block = block + 1;
            /* Attention-only merging must pool at the start of every reduced
             * block, so no full-grid AdaLN may be fused into one. Pooling only
             * keys/values keeps every AdaLN on the full grid and needs no
             * boundary restriction. */
            int token_mode = dit->token_reduction_attention_only;
            int next_is_token_boundary = use_token_reduction &&
                (token_mode == 2 ? 0 :
                 token_mode == 1 ?
                     (next_block >= dit->token_reduction_begin &&
                      next_block < token_reduction_end) :
                     (next_block == dit->token_reduction_begin ||
                      next_block == token_reduction_end));
            int fuse_next_attention =
                !getenv("H3_DISABLE_FUSED_CROSS_BLOCK_ADALN") &&
                next_block < H3_DIT_BLOCKS &&
                dit->block_active[next_block] && !next_is_token_boundary;
            h3_dit_block streamed_weight;
            h3_dit_block *weight = &dit->blocks[block];
            h3_dit_stream_job stream_job;
            pthread_t stream_thread;
            int stream_started = 0;
            if (dit->ssd_streaming) {
                if (dit->stream_ready_layer != block ||
                    dit->stream_ready_slot > 1) {
                    fail(error, error_size,
                         "DiT SSD stream expected block %u, has block %u",
                         block, dit->stream_ready_layer);
                    return 0;
                }
                h3_dit_block *slot =
                    &dit->stream_slots[dit->stream_ready_slot];
                streamed_weight = dit->blocks[block];
                streamed_weight.qkv = slot->qkv;
                streamed_weight.out = slot->out;
                streamed_weight.fc1 = slot->fc1;
                streamed_weight.fc2 = slot->fc2;
                weight = &streamed_weight;

                unsigned future = next_active_block(dit, block);
                if (future == H3_DIT_BLOCKS)
                    future = first_active_block(dit);
                stream_job = (h3_dit_stream_job){
                    .dit = dit,
                    .layer = future,
                    .slot = dit->stream_ready_slot ^ 1u
                };
                int thread_error = pthread_create(
                    &stream_thread, NULL, read_stream_layer_thread,
                    &stream_job);
                if (thread_error) {
                    fail(error, error_size,
                         "cannot start DiT SSD prefetch for block %u: %s",
                         future, strerror(thread_error));
                    return 0;
                }
                stream_started = 1;
            }
            int block_ok = run_block(
                dit, block, step, weight, fused_token_adaln,
                fused_attention_input_quantized,
                fuse_next_attention, next_block,
                &carried_attention_adaln,
                &carried_attention_input_quantized,
                error, error_size);
            if (!block_ok) {
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            completed_blocks++;
            int should_continue = completed_blocks < dit->active_block_count &&
                (continue_every_block ||
                 (command_blocks && completed_blocks % command_blocks == 0));
            if (should_continue)
                OP(h3_gpu_continue(dit->gpu), "continue DiT command chain");
            if (stream_started) {
                int gpu_ok = gpu_op(dit, h3_gpu_submit(dit->gpu),
                                    error, error_size,
                                    "submit streamed DiT block");
                if (gpu_ok && dit->lora) h3_lora_flush(dit->lora);
                double wait_started = stream_now();
                int join_error = pthread_join(stream_thread, NULL);
                dit->stream_wait_seconds += stream_now() - wait_started;
                if (!gpu_ok) return 0;
                if (join_error) {
                    fail(error, error_size,
                         "cannot join DiT SSD prefetch: %s",
                         strerror(join_error));
                    return 0;
                }
                dit->stream_bytes += stream_job.bytes;
                dit->stream_read_seconds += stream_job.seconds;
                if (!stream_job.ok) {
                    fail(error, error_size,
                         "cannot stream DiT block %u: %s",
                         stream_job.layer, stream_job.error);
                    return 0;
                }
                dit->stream_ready_layer = stream_job.layer;
                dit->stream_ready_slot = stream_job.slot;
                OP(h3_gpu_begin(dit->gpu),
                   "continue after streamed DiT block");
                if (dit->lora && h3_lora_active(dit->lora)) {
                    char prefix[64];
                    char attn_scope[80];
                    char mlp_scope[80];
                    snprintf(prefix, sizeof(prefix), "blocks.%u.",
                             stream_job.layer);
                    snprintf(attn_scope, sizeof(attn_scope), "blocks.%u.attn",
                             stream_job.layer);
                    snprintf(mlp_scope, sizeof(mlp_scope), "blocks.%u.mlp",
                             stream_job.layer);
                    if (h3_lora_has_scope(dit->lora, attn_scope) ||
                        h3_lora_has_scope(dit->lora, mlp_scope)) {
                        if (!merge_lora_block(
                                dit, &dit->stream_slots[stream_job.slot],
                                prefix, error, error_size)) return 0;
                    }
                }
            }
        }
        if (use_token_reduction &&
            token_reduction_end == H3_DIT_BLOCKS) {
            if (dit->token_reduction_attention_only)
                dit->token_reduction_active = 0;
            else if (!leave_token_reduction(dit, error, error_size))
                return 0;
        }
        if (dit->core_reuse_interval > 1) {
            OP(h3_gpu_sub_bf16(dit->gpu, dit->core_residual, dit->hidden,
                               dit->core_input, hidden_elements),
               "cache DiT core residual");
            dit->core_residual_ready = 1;
        }
    } else {
        OP(h3_gpu_add_bf16(dit->gpu, dit->hidden, dit->hidden,
                           dit->core_residual, hidden_elements),
           "reuse DiT core residual");
    }
    dit->core_forward_count++;
    const h3_gpu_tensor *final = h3_dit_schedule_final(dit->schedule);
    int fused_final_head = dit->bf16_final &&
        !getenv("H3_DISABLE_FUSED_FINAL_HEAD") &&
        !getenv("H3_DISABLE_FUSED_FINAL_SLICE");
    if (fused_final_head) {
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->audio_output_bf16, dit->final_audio_inverse,
            dit->hidden, (size_t)dit->audio_target_start * HIDDEN,
            dit->final_norm, final, dit->final_audio_maps[step],
            final_audio_w, final_audio_b, dit->audio_rows, HIDDEN,
            AUDIO_CHANNELS, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final audio AdaLN/head");
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->video_output_bf16, dit->final_video_inverse,
            dit->hidden, (size_t)dit->video_target_start * HIDDEN,
            dit->final_norm, final, dit->final_video_maps[step],
            final_video_w, final_video_b, dit->video_rows, HIDDEN,
            VIDEO_PATCH, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final video AdaLN/head");
    } else if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_audio_input, 0, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN,
            (size_t)dit->audio_rows * HIDDEN), "slice final audio");
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_video_input, 0, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN,
            (size_t)dit->video_rows * HIDDEN), "slice final video");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_audio_norm,
            dit->final_audio_input, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final audio AdaLN");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_video_norm,
            dit->final_video_input, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final video AdaLN");
    } else {
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_audio_norm, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final audio slice/AdaLN");
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_video_norm, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final video slice/AdaLN");
    }
    if (dit->bf16_final && !fused_final_head) {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->audio_output_bf16,
            dit->final_audio_norm, final_audio_w, final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS),
           "BF16 final audio head");
        OP(h3_gpu_linear_bf16(dit->gpu, dit->video_output_bf16,
            dit->final_video_norm, final_video_w, final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH),
           "BF16 final video head");
    } else if (!dit->bf16_final) {
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_audio_f32,
            dit->final_audio_norm, dit->audio_rows * HIDDEN),
           "final audio F32 cast");
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_video_f32,
            dit->final_video_norm, dit->video_rows * HIDDEN),
           "final video F32 cast");
        OP(h3_gpu_linear_f32(dit->gpu, dit->audio_output,
            dit->final_audio_f32, final_audio_w, final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS), "final audio head");
        OP(h3_gpu_linear_f32(dit->gpu, dit->video_output,
            dit->final_video_f32, final_video_w, final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH), "final video head");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->audio_output_bf16,
            dit->audio_output, dit->audio_rows * AUDIO_CHANNELS),
           "final audio output cast");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->video_output_bf16,
            dit->video_output, dit->video_rows * VIDEO_PATCH),
           "final video output cast");
    }
    if (submit) OP(h3_gpu_submit(dit->gpu), "submit DiT forward");
#undef OP
    return 1;
}

void h3_dit_set_seed(h3_dit *dit, uint64_t seed) {
    if (dit) dit->run_seed = seed;
}

void h3_dit_set_reference_strength(h3_dit *dit, float strength) {
    if (dit) dit->ref_strength = strength;
}

void h3_dit_set_reference_weights(h3_dit *dit, const float *weights,
                                  size_t count) {
    if (!dit) return;
    free(dit->ref_weights);
    dit->ref_weights = NULL;
    dit->ref_weight_count = 0;
    if (!weights || !count) return;
    dit->ref_weights = malloc(count * sizeof(*dit->ref_weights));
    if (!dit->ref_weights) return;
    memcpy(dit->ref_weights, weights, count * sizeof(*weights));
    dit->ref_weight_count = count;
}

int h3_dit_set_sparse_attention(h3_dit *dit, int enabled, float tau,
                                int start_step, int min_tokens,
                                char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    unsigned block_start = 0;
    const char *block_start_env = getenv("H3_SPARSE_BLOCK_START");
    if (block_start_env) {
        char *end = NULL;
        long v = strtol(block_start_env, &end, 10);
        if (end == block_start_env || *end != '\0' || v < 0 ||
            v > H3_DIT_BLOCKS) {
            fail(error, error_size,
                 "H3_SPARSE_BLOCK_START must be an integer in [0, %d]",
                 H3_DIT_BLOCKS);
            return 0;
        }
        block_start = (unsigned)v;
    }
    dit->sparse_block_start = block_start;
    if (!enabled) {
        dit->sparse_enabled = 0;
        h3_sparse_plan_free(dit->sparse);
        dit->sparse = NULL;
        return 1;
    }
    if (!(tau >= 0.5f) || tau > 4.0f) {
        fail(error, error_size, "sparse tau must be in [0.5, 4]");
        return 0;
    }
    /* start_step is a global step index: run_block compares it against
     * step + h3_dit_schedule_first_step(), and the caller (h3_valid_params)
     * already bounds it by the full step count. The sliced schedule seen here
     * is only the current pass (draft or tail), so checking against its length
     * wrongly rejects a tail-only sparse window with draft steps. */
    if (start_step < 0) {
        fail(error, error_size, "sparse start must not be negative");
        return 0;
    }
    if (min_tokens < 0) {
        fail(error, error_size, "sparse minimum tokens must not be negative");
        return 0;
    }
    dit->sparse_enabled = 1;
    dit->sparse_tau = tau;
    dit->sparse_topk = 0.0f;
    dit->sparse_mass = 0;
    dit->reblock_enabled = 0;
    dit->sparse_tail_query = 0;
    dit->sparse_topk_blocks = 0;
    dit->sparse_output_head_major = 0;
    dit->sparse_start = start_step;
    dit->sparse_min_tokens = min_tokens;
    /* The plans belong to one canvas: drop whatever the last run left. */
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    h3_reblock_free(dit->reblock);
    dit->reblock = NULL;
    return 1;
}

int h3_dit_set_sparse_topk(h3_dit *dit, float ratio, char *error,
                           size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    if (!(ratio >= 0.0f) || ratio > 1.0f) {
        fail(error, error_size, "sparse topk must be in [0, 1]");
        return 0;
    }
    if (dit->sparse_topk == ratio) return 1;
    dit->sparse_topk = ratio;
    /* The routing rule is part of the plan: drop the old one so the next
     * eligible block rebuilds it with the new budget. */
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    return 1;
}

int h3_dit_set_sparse_mass(h3_dit *dit, int entropy, char *error,
                           size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    entropy = entropy ? 1 : 0;
    if (dit->sparse_mass == entropy) return 1;
    dit->sparse_mass = entropy;
    /* The tail model is part of the plan: drop it so the next eligible block
     * rebuilds with the new mass. */
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    return 1;
}

int h3_dit_set_sparse_reblock(h3_dit *dit, int enabled, char *error,
                              size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    enabled = enabled ? 1 : 0;
    if (dit->reblock_enabled == enabled) return 1;
    dit->reblock_enabled = enabled;
    /* The layout changes what the routing tables describe, so both the plan and
     * the per-canvas buffers are rebuilt. */
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    h3_reblock_free(dit->reblock);
    dit->reblock = NULL;
    return 1;
}

int h3_dit_set_sparse_tail_query(h3_dit *dit, int enabled, char *error,
                                 size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    enabled = enabled ? 1 : 0;
    if (dit->sparse_tail_query == enabled) return 1;
    dit->sparse_tail_query = enabled;
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    return 1;
}

int h3_dit_set_sparse_topk_blocks(h3_dit *dit, uint32_t blocks, char *error,
                                  size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    if (dit->sparse_topk_blocks == blocks) return 1;
    dit->sparse_topk_blocks = blocks;
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    return 1;
}

int h3_dit_set_sparse_output_head_major(h3_dit *dit, int enabled, char *error,
                                        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    enabled = enabled ? 1 : 0;
    if (dit->sparse_output_head_major == enabled) return 1;
    dit->sparse_output_head_major = enabled;
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    return 1;
}

const h3_sparse_plan *h3_dit_sparse_plan(const h3_dit *dit) {
    return dit && dit->sparse_enabled ? dit->sparse : NULL;
}

void h3_dit_sigma_end(const h3_dit *dit, float *video, float *audio) {
    if (video) *video = dit ? dit->sigmas.video[dit->sigmas.steps] : 0.0f;
    if (audio) *audio = dit ? dit->sigmas.audio[dit->sigmas.steps] : 0.0f;
}

size_t h3_dit_video_elements(const h3_dit *dit) {
    return dit ? (size_t)VIDEO_CHANNELS * (size_t)dit->latent_t *
        (size_t)dit->latent_h * (size_t)dit->latent_w : 0;
}

size_t h3_dit_audio_elements(const h3_dit *dit) {
    return dit ? (size_t)AUDIO_CHANNELS * AUDIO_STREAMS *
        (size_t)dit->audio_t : 0;
}

void h3_dit_latent_grid(const h3_dit *dit, h3_latent_grid *grid) {
    if (!grid) return;
    memset(grid, 0, sizeof(*grid));
    if (!dit) return;
    grid->video_channels = VIDEO_CHANNELS;
    grid->video_t = dit->latent_t;
    grid->video_h = dit->latent_h;
    grid->video_w = dit->latent_w;
    grid->audio_channels = AUDIO_CHANNELS;
    grid->audio_streams = AUDIO_STREAMS;
    grid->audio_t = dit->audio_t;
}

int h3_dit_reset_run(h3_dit *dit,
                     const float *condition_video_rows,
                     size_t condition_video_elements,
                     const float *condition_audio_rows,
                     size_t condition_audio_elements,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) {
        fail(error, error_size, "prepared DiT is absent");
        return 0;
    }
    size_t wanted_video =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video ||
        condition_audio_elements != wanted_audio ||
        (wanted_video && !condition_video_rows) ||
        (wanted_audio && !condition_audio_rows)) {
        fail(error, error_size, "prepared DiT condition rows do not match");
        return 0;
    }
    if ((wanted_video && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows, wanted_video)) ||
        (wanted_audio && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows, wanted_audio))) {
        fail(error, error_size, "cannot refresh prepared DiT conditions");
        return 0;
    }
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    return 1;
}

/* Point the dit at the steps `[first, first + sigmas->steps)` of the grid its
 * schedule was materialized for. The tables stay where they are, so a second
 * pass costs a row map instead of another fifty AdaLN projections and the
 * shard read that feeds them (measured 7.4 s of a 128 s run). */
int h3_dit_slice_schedule(h3_dit *dit, const h3_sigma_schedule *sigmas,
                          int first, char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !dit->schedule || !sigmas) {
        fail(error, error_size, "a schedule is required to slice the grid");
        return 0;
    }
    h3_dit_schedule *base =
        dit->schedule_owner ? dit->schedule_owner : dit->schedule;
    h3_dit_schedule *slice = h3_dit_schedule_slice(base, first, sigmas->steps);
    if (!slice) {
        fail(error, error_size,
             "the prepared schedule does not carry steps %d..%d", first,
             first + sigmas->steps);
        return 0;
    }
    if (dit->schedule && dit->schedule != base)
        h3_dit_schedule_free(dit->schedule);
    dit->schedule = slice;
    dit->schedule_owner = base;
    dit->sigmas = *sigmas;
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    if (pdd_covers_slice(dit)) return 1;
    if (!pdd_prepare_heads(dit, error, error_size)) return 0;
    return 1;
}

int h3_dit_reprepare_layout(h3_dit *dit, const h3_layout *layout,
                            const h3_sigma_schedule *sigmas,
                            int schedule_first_step,
                            const float *condition_video_rows,
                            size_t condition_video_elements,
                            const float *condition_audio_rows,
                            size_t condition_audio_elements,
                            const h3_text_embedding *text,
                            char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !layout) {
        fail(error, error_size, "prepared DiT and layout are required");
        return 0;
    }
    if (dit->ssd_streaming) {
        fail(error, error_size,
             "a canvas swap needs the resident blocks, not SSD streaming");
        return 0;
    }
    /* A text embedding here means a new prompt on a resident transformer: the
     * token refiner runs again (even at the same token count, the content is
     * what changed) and the text rows move with it. Without one the refined
     * text is canvas-independent and survives the swap, because the caller no
     * longer holds the embedding. */
    int have_text = text && text->values && text->tokens;
    const int token_reduction = dit->token_reduction;
    const uint32_t text_rows = have_text ? (uint32_t)text->tokens :
                                           dit->text_rows;
    /* Validate the incoming layout and the packed condition buffers BEFORE
     * tearing down the live run state. A mismatch used to leave a cached,
     * half-dismantled transformer behind: the draft pass had already been paid
     * for, and the next request with the same key repeated the same failure. */
    h3_layout_free(&dit->layout);
    if (!copy_layout(dit, layout, error, error_size)) return 0;
    dit->text_rows = text_rows;
    if (!validate_layout(dit, have_text ? text : NULL, error, error_size))
        return 0;
    size_t wanted_video = (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video ||
        condition_audio_elements != wanted_audio ||
        (wanted_video && !condition_video_rows) ||
        (wanted_audio && !condition_audio_rows)) {
        fail(error, error_size,
             "canvas condition rows do not match the packed layout "
             "(have %zu/%zu video/audio float, want %zu/%zu; "
             "condition rows %u/%u)",
             condition_video_elements, condition_audio_elements,
             wanted_video, wanted_audio,
             dit->video_condition_rows, dit->audio_condition_rows);
        return 0;
    }
    h3_gpu_tensor *refined_text = have_text ? NULL : dit->refined_text;
    dit->refined_text = NULL;
    free_run_state(dit);
    if (!have_text) dit->refined_text = refined_text;
    if (!configure_token_reduction(dit, token_reduction, error, error_size))
        return 0;
    if (have_text) {
        if (!refine_text(dit, text, error, error_size)) return 0;
        if (text->tags) {
            free(dit->text_tags);
            dit->text_tags = malloc(dit->text_rows);
            if (!dit->text_tags) {
                fail(error, error_size,
                     "out of memory copying text modality tags");
                return 0;
            }
            memcpy(dit->text_tags, text->tags, dit->text_rows);
        }
    }
    if (sigmas) {
        /* The passes of a draft run are slices of the grid the transformer was
         * prepared with, so the tables are reused instead of rebuilt. A cached
         * transformer prepared with another step count falls back to
         * materializing them again. */
        if (!h3_dit_slice_schedule(dit, sigmas, schedule_first_step, error,
                                   error_size)) {
            h3_dit_schedule_free(dit->schedule_owner);
            dit->schedule_owner = NULL;
            h3_dit_schedule_free(dit->schedule);
            dit->schedule = NULL;
            dit->sigmas = *sigmas;
            dit->schedule = h3_dit_schedule_precompute(
                dit->weights, dit->gpu, &dit->sigmas,
                dit->video_condition_rows != 0,
                dit->audio_condition_rows != 0, dit->cond_aug,
                dit->lora, dit->adaln_lora, dit->adaln_weights,
                NULL, NULL, error, error_size);
            if (!dit->schedule) return 0;
            configure_gate_ranked_blocks(dit);
            h3_dit_schedule_prune(dit->schedule, dit->block_active,
                                  H3_DIT_BLOCKS);
            if (!pdd_prepare_heads(dit, error, error_size)) return 0;
        }
    }
    int ok = prepare_rope(dit, error, error_size);
    if (ok) ok = prepare_maps(dit, dit->text_tags, dit->text_rows, error,
                              error_size);
    if (ok) ok = prepare_projection_maps(dit, error, error_size);
    if (ok) ok = prepare_token_reduction_maps(dit, error, error_size);
    if (ok) ok = allocate_activations(dit, error, error_size);
    if (!ok) return 0;
    if ((wanted_video && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows, wanted_video)) ||
        (wanted_audio && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows, wanted_audio))) {
        fail(error, error_size, "cannot write canvas condition rows");
        return 0;
    }
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    dit->token_reduction_active = 0;
    return 1;
}

int h3_dit_forward(h3_dit *dit, int step,
                   const float *video_latent, const float *audio_latent,
                   float *video_velocity, float *audio_velocity,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || step < 0 || step >= h3_dit_schedule_steps(dit->schedule) ||
        !video_latent || !audio_latent || !video_velocity || !audio_velocity) {
        fail(error, error_size, "invalid DiT forward arguments");
        return 0;
    }
    size_t video_row_elements = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_row_elements = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    float *video_rows = malloc(video_row_elements * sizeof(*video_rows));
    float *audio_rows = malloc(audio_row_elements * sizeof(*audio_rows));
    uint16_t *video_out = malloc(video_row_elements * sizeof(*video_out));
    uint16_t *audio_out = malloc(audio_row_elements * sizeof(*audio_out));
    float *video_f32 = malloc(video_row_elements * sizeof(*video_f32));
    float *audio_f32 = malloc(audio_row_elements * sizeof(*audio_f32));
    if (!video_rows || !audio_rows || !video_out || !audio_out ||
        !video_f32 || !audio_f32) {
        fail(error, error_size, "out of memory packing DiT latents");
        free(video_rows); free(audio_rows); free(video_out); free(audio_out);
        free(video_f32); free(audio_f32);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows,
        video_row_elements) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->video_input,
            (size_t)dit->video_condition_rows * VIDEO_PATCH,
            video_rows, video_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->audio_input,
            (size_t)dit->audio_condition_rows * AUDIO_CHANNELS,
            audio_rows, audio_row_elements);
    if (!ok) fail(error, error_size, "cannot pack/write DiT input latents");
    if (ok) ok = encode_forward(dit, step, 1, 1, 0, error, error_size);
    if (ok) ok = h3_gpu_tensor_read_bf16(dit->video_output_bf16, video_out,
                                         video_row_elements) &&
                 h3_gpu_tensor_read_bf16(dit->audio_output_bf16, audio_out,
                                         audio_row_elements);
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot read DiT output");
    if (ok) {
        for (size_t index = 0; index < video_row_elements; index++) {
            uint32_t bits = (uint32_t)video_out[index] << 16;
            memcpy(&video_f32[index], &bits, sizeof(bits));
        }
        for (size_t index = 0; index < audio_row_elements; index++) {
            uint32_t bits = (uint32_t)audio_out[index] << 16;
            memcpy(&audio_f32[index], &bits, sizeof(bits));
        }
    }
    if (ok) ok = h3_dit_unpatchify_video(video_f32, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_velocity,
        h3_dit_video_elements(dit)) &&
        h3_dit_unpack_audio(audio_f32, AUDIO_CHANNELS, dit->audio_t,
                            audio_velocity, h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot unpack DiT output");
    free(video_rows); free(audio_rows); free(video_out); free(audio_out);
    free(video_f32); free(audio_f32);
    return ok;
}

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats) {
    return dit && h3_gpu_get_stats(dit->gpu, stats);
}

static float extrapolation_ratio(float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) return 0.0f;
    float denominator = last_sigma - previous_sigma;
    float ratio = denominator != 0.0f
        ? (current_sigma - last_sigma) / denominator : 0.0f;
    /* Reuse intervals are deliberately small. This guard prevents malformed
     * custom schedules from turning one cached evaluation into an explosion. */
    if (ratio < -2.0f) ratio = -2.0f;
    if (ratio > 2.0f) ratio = 2.0f;
    return ratio;
}

static void extrapolate_velocity(float *output, const float *last,
                                 const float *previous, size_t count,
                                 float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) {
        memcpy(output, last, count * sizeof(*output));
        return;
    }
    float ratio = extrapolation_ratio(current_sigma, last_sigma,
                                      previous_sigma, have_previous);
    for (size_t index = 0; index < count; index++)
        output[index] = last[index] +
                        ratio * (last[index] - previous[index]);
}

int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count) {
    if (steps < 1 || reuse_interval < 1 || reuse_interval > 32 || !selected ||
        selected_count < (size_t)steps) return -1;
    memset(selected, 0, (size_t)steps);

    int count = 0;
    for (int step = 0; step < steps; step++) {
        if (reuse_interval == 1 || step == 0 || step == steps - 1 ||
            step % reuse_interval == 0) {
            selected[step] = 1;
            count++;
        }
    }
    return count;
}

static int parse_reuse_steps(int steps, uint8_t *selected) {
    const char *text = getenv("H3_REUSE_STEPS");
    if (!text || !*text) return 0;
    memset(selected, 0, (size_t)steps);
    int count = 0;
    int previous = -1;
    while (*text) {
        char *end = NULL;
        long value = strtol(text, &end, 10);
        if (end == text || value < 0 || value >= steps ||
            value <= previous) return -1;
        selected[value] = 1;
        previous = (int)value;
        count++;
        if (!*end) break;
        if (*end != ',') return -1;
        text = end + 1;
        if (!*text) return -1;
    }
    return selected[0] && selected[steps - 1] ? count : -1;
}

static int gpu_sampler_requested(const h3_dit *dit) {
    const char *cpu = getenv("H3_CPU_SAMPLER");
    if (cpu && *cpu && strcmp(cpu, "0")) return 0;
    /* Renoise only exists on the GPU sampler; forcing it here beats the
     * per-device default rather than silently falling back to Euler. */
    if (dit->renoise_sampler) return 1;
    const char *value = getenv("H3_GPU_SAMPLER");
    if (value) return *value && strcmp(value, "0");
    return h3_gpu_is_m5(dit->gpu);
}

static unsigned gpu_sampler_window(void) {
    const char *value = getenv("H3_GPU_SAMPLER_WINDOW");
    if (!value || !*value) return 1;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    return end != value && !*end && parsed >= 0 && parsed <= H3_MAX_STEPS
        ? (unsigned)parsed : 1;
}

/* H3_SAMPLER=ab2 switches the serving Euler step to a second-order
 * Adams-Bashforth update. It reuses the previous evaluation's velocity with
 * the step-size-ratio weight, costs no extra model evaluations, and reduces
 * the integration error that a plain Euler step accumulates. */
static int multistep_sampler_enabled(void) {
    const char *value = getenv("H3_SAMPLER");
    return value && !strcmp(value, "ab2");
}

static int ensure_previous_velocities(h3_dit *dit, char *error,
                                      size_t error_size) {
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    dit->previous_video_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->video_rows * VIDEO_PATCH);
    dit->previous_audio_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->audio_rows * AUDIO_CHANNELS);
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    fail(error, error_size, "cannot allocate GPU Euler velocity cache: %s",
         h3_gpu_error(dit->gpu));
    return 0;
}

static int denoise_euler_gpu(h3_dit *dit, float *video_latent,
                             float *audio_latent, int reuse_interval,
                             h3_dit_progress progress, void *progress_opaque,
                             h3_dit_preview preview, void *preview_opaque,
                             char *error, size_t error_size) {
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s GPU reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    unsigned window = gpu_sampler_window();
    /* Batched command buffers (see command_block_interval) are the default on
     * M5. H3_DIT_CONTINUE_EVERY_BLOCK=1 restores one buffer per block; other
     * GPUs keep the per-block default. A multi-step sampler window keeps one
     * buffer open across evaluations, so per-block continues are skipped. */
    const char *continue_env = getenv("H3_DIT_CONTINUE_EVERY_BLOCK");
    int per_block_command = !h3_gpu_is_m5(dit->gpu) ||
        (continue_env && *continue_env && strcmp(continue_env, "0") != 0);
    int disable_command_split = window == 1 && per_block_command;
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: GPU sampler encode window is %s; internal split "
                "%s\n", window ? "bounded" : "unbounded",
                disable_command_split ? "disabled" : "enabled");

    size_t video_count = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_count = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    size_t video_offset = (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t audio_offset = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    int ab2 = multistep_sampler_enabled() && reuse_interval == 1;
    int step_cache = 0;
    float step_cache_threshold = 0.0f;
    const char *sc_env = getenv("H3_STEP_CACHE");
    if (sc_env && *sc_env && reuse_interval == 1) {
        float parsed_sc = strtof(sc_env, NULL);
        if (parsed_sc > 0.0f && parsed_sc < 1.0f) {
            step_cache = 1;
            step_cache_threshold = parsed_sc;
        }
    }
    if (step_cache) ab2 = 0;
    int skip_cache = dit->skip_cache_sampler && reuse_interval == 1;
    if (skip_cache) step_cache = 0;
    int heun = dit->heun_sampler && reuse_interval == 1;
    if (heun) { ab2 = 0; step_cache = 0; }
    /* Renoise replaces the whole update, so every other multistep or caching
     * solver stands down while it is active. */
    /* A schedule that stops above zero is a partial pass handing its sample to
     * another canvas: the handoff is the clean endpoint the model predicts at the
     * transition, because interpolating a noisy state corrupts the noise field
     * and projecting after a renoise step counts the fresh noise twice. */
    int partial_pass = dit->sigmas.video[dit->sigmas.steps] > 0.0f ||
                       dit->sigmas.audio[dit->sigmas.steps] > 0.0f;
    int renoise = dit->renoise_sampler && reuse_interval == 1;
    if (renoise) {
        ab2 = 0; step_cache = 0; skip_cache = 0; heun = 0;
        /* Re-seeded per run so the same seed repeats the same trajectory. */
        h3_rng_seed(&dit->renoise_video_rng, dit->run_seed);
        h3_rng_seed(&dit->renoise_audio_rng, dit->run_seed);
    }
    if (video_count > UINT32_MAX || audio_count > UINT32_MAX ||
        video_offset > UINT32_MAX - video_count ||
        audio_offset > UINT32_MAX - audio_count ||
        ((reuse_interval > 1 || ab2 || step_cache || heun || skip_cache) &&
         !ensure_previous_velocities(dit, error, error_size))) return 0;

    float *video_rows = malloc(video_count * sizeof(*video_rows));
    float *audio_rows = malloc(audio_count * sizeof(*audio_rows));
    if (!video_rows || !audio_rows) {
        fail(error, error_size, "out of memory packing GPU Euler latents");
        free(video_rows);
        free(audio_rows);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows, video_count) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_count) &&
        h3_gpu_tensor_write_f32_range(dit->video_input, video_offset,
                                      video_rows, video_count) &&
        h3_gpu_tensor_write_f32_range(dit->audio_input, audio_offset,
                                      audio_rows, audio_count);
    if (!ok) fail(error, error_size, "cannot pack/write GPU Euler latents");

    int last_evaluated = -1;
    int previous_evaluated = -1;
    unsigned pending_evaluations = 0;
    int command_active = 0;
    int skip_valid = 0;
    double skip_ratio = 0.0;
    int skip_consecutive = 0;
    unsigned skip_skips = 0;
    uint32_t skip_groups_a = 0, skip_groups_b = 0;
    int heun_prev_valid = 0;
    int cache_valid = 0;
    int cache_consecutive = 0;
    double cache_accumulated = 0.0;
    unsigned cache_skips = 0;
    double cache_vmag = 0.0, cache_xmag = 0.0;
    unsigned cache_warmup = (unsigned)dit->sigmas.steps * 2u / 30u;
    if (cache_warmup < 1) cache_warmup = 1;
    if (cache_warmup > 2) cache_warmup = 2;
    const char *cache_warm_env = getenv("H3_STEP_CACHE_WARMUP");
    if (cache_warm_env && *cache_warm_env) {
        long parsed_warm = strtol(cache_warm_env, NULL, 10);
        if (parsed_warm >= 0 && parsed_warm < dit->sigmas.steps)
            cache_warmup = (unsigned)parsed_warm;
    }
    uint32_t partial_groups_x = 0, partial_groups_v = 0;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise enqueue", step,
               dit->sigmas.steps);
        if (!command_active) {
            ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                        "begin GPU Euler command chain");
            command_active = ok;
        }
        if (!ok) break;
        float video_delta = dit->sigmas.video[step] -
                            dit->sigmas.video[step + 1];
        float audio_delta = dit->sigmas.audio[step] -
                            dit->sigmas.audio[step + 1];
        /* TeaCache-style gate: reuse the cached velocity while the
         * accumulated relative sample move stays under the threshold. */
        int skip = 0;
        if (step_cache && cache_valid && (unsigned)step >= cache_warmup &&
            step + 1 < dit->sigmas.steps && cache_consecutive < 2) {
            double relative = fabs((double)video_delta) * cache_vmag /
                              fmax(cache_xmag, 1e-8);
            if (cache_accumulated + relative < (double)step_cache_threshold) {
                cache_accumulated += relative;
                cache_consecutive++;
                cache_skips++;
                skip = 1;
            }
        }
        if (!skip && skip_cache && skip_valid &&
            (unsigned)step >= dit->skip_cache_warmup &&
            (unsigned)step + dit->skip_cache_tail < (unsigned)dit->sigmas.steps &&
            skip_consecutive < 2 &&
            skip_ratio < (double)dit->skip_cache_threshold) {
            skip = 1;
            skip_consecutive++;
            skip_skips++;
        } else if (skip_cache && !skip) {
            skip_consecutive = 0;
        }
        int evaluate = selected[step] && !skip;
        if (skip_cache && ok)
            ok = gpu_op(dit, h3_gpu_copy_f32(
                    dit->gpu, dit->skip_prev_x, 0, dit->video_input,
                    video_offset, video_count), error, error_size,
                    "save adaptive-skip previous sample");
        if (evaluate) {
            if (last_evaluated >= 0 && (reuse_interval > 1 || ab2)) {
                ok = gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_video_velocity, 0,
                    dit->video_output_bf16, 0, video_count),
                    error, error_size, "cache previous video velocity") &&
                    gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_audio_velocity, 0,
                    dit->audio_output_bf16, 0, audio_count),
                    error, error_size, "cache previous audio velocity");
                if (ok) previous_evaluated = last_evaluated;
            }
            if (ok) ok = encode_forward(dit, step, 0, 0,
                                        disable_command_split,
                                        error, error_size);
            if (ok) {
                last_evaluated = step;
                pending_evaluations++;
                if (step_cache) {
                    ok = gpu_op(dit, h3_gpu_copy_bf16(
                        dit->gpu, dit->previous_video_velocity, 0,
                        dit->video_output_bf16, 0, video_count),
                        error, error_size, "refresh cached video velocity") &&
                        gpu_op(dit, h3_gpu_copy_bf16(
                        dit->gpu, dit->previous_audio_velocity, 0,
                        dit->audio_output_bf16, 0, audio_count),
                        error, error_size, "refresh cached audio velocity");
                    if (ok) {
                        previous_evaluated = step;
                        cache_consecutive = 0;
                        cache_accumulated = 0.0;
                        cache_valid = 1;
                    }
                }
                if (ok && heun) {
                    if (step > 0 && heun_prev_valid) {
                        float previous_delta = dit->sigmas.video[step - 1] -
                                               dit->sigmas.video[step];
                        float previous_audio_delta =
                            dit->sigmas.audio[step - 1] -
                            dit->sigmas.audio[step];
                        ok = gpu_op(dit, h3_gpu_heun_correct_f32(
                                dit->gpu, dit->video_input, video_offset,
                                dit->heun_video_x, dit->previous_video_velocity,
                                dit->video_output_bf16,
                                (uint32_t)video_count, previous_delta),
                                error, error_size,
                                "Heun video correction") &&
                             gpu_op(dit, h3_gpu_heun_correct_f32(
                                dit->gpu, dit->audio_input, audio_offset,
                                dit->heun_audio_x, dit->previous_audio_velocity,
                                dit->audio_output_bf16,
                                (uint32_t)audio_count, previous_audio_delta),
                                error, error_size,
                                "Heun audio correction");
                    }
                    if (ok) {
                        ok = gpu_op(dit, h3_gpu_copy_f32(
                                dit->gpu, dit->heun_video_x, 0,
                                dit->video_input, video_offset, video_count),
                                error, error_size,
                                "save Heun video sample") &&
                             gpu_op(dit, h3_gpu_copy_f32(
                                dit->gpu, dit->heun_audio_x, 0,
                                dit->audio_input, audio_offset, audio_count),
                                error, error_size,
                                "save Heun audio sample") &&
                             gpu_op(dit, h3_gpu_copy_bf16(
                                dit->gpu, dit->previous_video_velocity, 0,
                                dit->video_output_bf16, 0, video_count),
                                error, error_size,
                                "save Heun video velocity") &&
                             gpu_op(dit, h3_gpu_copy_bf16(
                                dit->gpu, dit->previous_audio_velocity, 0,
                                dit->audio_output_bf16, 0, audio_count),
                                error, error_size,
                                "save Heun audio velocity");
                        if (ok) {
                            previous_evaluated = step;
                            heun_prev_valid = 1;
                        }
                    }
                }
            }
        }
        if (!ok) break;

        float video_ratio = 0.0f, audio_ratio = 0.0f;
        if (!evaluate && !skip) {
            video_ratio = extrapolation_ratio(
                dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.video[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
            audio_ratio = extrapolation_ratio(
                dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.audio[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
        } else if (ab2 && previous_evaluated >= 0) {
            float previous_video_delta =
                dit->sigmas.video[previous_evaluated] -
                dit->sigmas.video[previous_evaluated + 1];
            float previous_audio_delta =
                dit->sigmas.audio[previous_evaluated] -
                dit->sigmas.audio[previous_evaluated + 1];
            float clamp = 1.0f;
            const char *clamp_env = getenv("H3_AB2_CLAMP");
            if (clamp_env && *clamp_env) {
                float parsed_clamp = strtof(clamp_env, NULL);
                if (parsed_clamp > 0.0f && parsed_clamp <= 4.0f)
                    clamp = parsed_clamp;
            }
            if (previous_video_delta != 0.0f) {
                video_ratio = 0.5f * video_delta / previous_video_delta;
                if (video_ratio > clamp) video_ratio = clamp;
                if (video_ratio < -clamp) video_ratio = -clamp;
            }
            if (previous_audio_delta != 0.0f) {
                audio_ratio = 0.5f * audio_delta / previous_audio_delta;
                if (audio_ratio > clamp) audio_ratio = clamp;
                if (audio_ratio < -clamp) audio_ratio = -clamp;
            }
        }
        const h3_gpu_tensor *last_video = skip ?
            dit->previous_video_velocity : dit->video_output_bf16;
        const h3_gpu_tensor *last_audio = skip ?
            dit->previous_audio_velocity : dit->audio_output_bf16;
        const h3_gpu_tensor *previous_video = skip ? dit->previous_video_velocity :
            (previous_evaluated >= 0 ? dit->previous_video_velocity :
                                       dit->video_output_bf16);
        const h3_gpu_tensor *previous_audio = skip ? dit->previous_audio_velocity :
            (previous_evaluated >= 0 ? dit->previous_audio_velocity :
                                       dit->audio_output_bf16);
        if (partial_pass && step + 1 == dit->sigmas.steps) {
            if (!evaluate) {
                ok = 0;
                fail(error, error_size,
                     "a partial pass cannot project a skipped final step");
            } else {
                /* Euler with delta = the current sigma and ratio 0 evaluates
                 * exactly x0 = x + sigma * velocity. */
                ok = gpu_op(dit, h3_gpu_euler_bf16(
                        dit->gpu, dit->video_input, video_offset,
                        dit->video_output_bf16, dit->video_output_bf16,
                        (uint32_t)video_count, dit->sigmas.video[step], 0.0f),
                        error, error_size,
                        "project the final video step to the clean latent") &&
                    gpu_op(dit, h3_gpu_euler_bf16(
                        dit->gpu, dit->audio_input, audio_offset,
                        dit->audio_output_bf16, dit->audio_output_bf16,
                        (uint32_t)audio_count, dit->sigmas.audio[step], 0.0f),
                        error, error_size,
                        "project the final audio step to the clean latent");
            }
        } else if (renoise) {
            h3_rng_fill_normal(&dit->renoise_video_rng,
                               dit->renoise_host_video, video_count);
            h3_rng_fill_normal(&dit->renoise_audio_rng,
                               dit->renoise_host_audio, audio_count);
            ok = gpu_op(dit, h3_gpu_tensor_write_f32_range(
                    dit->renoise_video_noise, 0, dit->renoise_host_video,
                    (uint32_t)video_count), error, error_size,
                    "upload renoise video noise") &&
                gpu_op(dit, h3_gpu_tensor_write_f32_range(
                    dit->renoise_audio_noise, 0, dit->renoise_host_audio,
                    (uint32_t)audio_count), error, error_size,
                    "upload renoise audio noise") &&
                gpu_op(dit, h3_gpu_renoise_bf16(
                    dit->gpu, dit->video_input, video_offset,
                    dit->video_output_bf16, dit->renoise_video_noise,
                    (uint32_t)video_count, dit->sigmas.video[step],
                    dit->sigmas.video[step + 1]), error, error_size,
                    "GPU video renoise step") &&
                gpu_op(dit, h3_gpu_renoise_bf16(
                    dit->gpu, dit->audio_input, audio_offset,
                    dit->audio_output_bf16, dit->renoise_audio_noise,
                    (uint32_t)audio_count, dit->sigmas.audio[step],
                    dit->sigmas.audio[step + 1]), error, error_size,
                    "GPU audio renoise step");
        } else {
            ok = gpu_op(dit, h3_gpu_euler_bf16(
                    dit->gpu, dit->video_input, video_offset,
                    last_video, previous_video, (uint32_t)video_count,
                    video_delta, video_ratio), error, error_size,
                    "GPU video Euler step") &&
                gpu_op(dit, h3_gpu_euler_bf16(
                    dit->gpu, dit->audio_input, audio_offset,
                    last_audio, previous_audio, (uint32_t)audio_count,
                    audio_delta, audio_ratio), error, error_size,
                    "GPU audio Euler step");
        }
        if (ok && skip_cache) {
            ok = gpu_op(dit, h3_gpu_copy_f32(
                    dit->gpu, dit->skip_cur_x, 0, dit->video_input,
                    video_offset, video_count), error, error_size,
                    "save adaptive-skip current sample") &&
                 gpu_op(dit, h3_gpu_norm2_f32(
                    dit->gpu, dit->skip_prev_x, dit->skip_partials_a, 0,
                    (uint32_t)video_count, &skip_groups_a),
                    error, error_size, "adaptive-skip previous norm") &&
                 gpu_op(dit, h3_gpu_diff_norm2_f32(
                    dit->gpu, dit->skip_cur_x, dit->skip_prev_x,
                    dit->skip_partials_b, 0, (uint32_t)video_count,
                    &skip_groups_b), error, error_size,
                    "adaptive-skip delta norm");
        }
        if (ok && step_cache) {
            /* The packed layout may place fixed conditioning rows before the
             * denoised video; measure only the video slice. */
            ok = gpu_op(dit, h3_gpu_mean_abs_f32(
                    dit->gpu, dit->video_input, dit->step_cache_partials_x,
                    (uint32_t)video_offset, (uint32_t)video_count,
                    &partial_groups_x),
                    error, error_size, "GPU step-cache sample metric") &&
                 gpu_op(dit, h3_gpu_mean_abs_bf16(
                    dit->gpu, dit->previous_video_velocity,
                    dit->step_cache_partials_v, 0, (uint32_t)video_count,
                    &partial_groups_v), error, error_size,
                    "GPU step-cache velocity metric");
        }
        int finished = 0;
        if (ok && (evaluate || preview || skip)) {
            int finish = preview || step + 1 == dit->sigmas.steps ||
                         (window && pending_evaluations >= window) ||
                         skip || step_cache || skip_cache;
            ok = gpu_op(dit, finish ? h3_gpu_submit(dit->gpu)
                                    : h3_gpu_continue(dit->gpu),
                        error, error_size,
                        finish ? "submit GPU Euler window"
                               : "continue GPU Euler command chain");
            if (ok && finish) {
                command_active = 0;
                pending_evaluations = 0;
                finished = 1;
            }
        }
        if (ok && skip_cache && finished) {
            float norm_prev = 0.0f, norm_diff = 0.0f;
            if (skip_groups_a &&
                h3_gpu_tensor_read_f32(dit->skip_partials_a, dit->skip_host_a,
                                       skip_groups_a) &&
                skip_groups_b &&
                h3_gpu_tensor_read_f32(dit->skip_partials_b, dit->skip_host_b,
                                       skip_groups_b)) {
                for (uint32_t g = 0; g < skip_groups_a; g++)
                    norm_prev += dit->skip_host_a[g];
                for (uint32_t g = 0; g < skip_groups_b; g++)
                    norm_diff += dit->skip_host_b[g];
                if (norm_prev > 0.0f) {
                    skip_ratio = sqrt((double)norm_diff / (double)norm_prev);
                    skip_valid = 1;
                }
                if (getenv("H3_PROFILE"))
                    fprintf(stderr, "h3: skip step %d ratio %.5f "
                            "(norm %.4g diff %.4g)\n", step, skip_ratio,
                            norm_prev, norm_diff);
            }
        }
        if (ok && step_cache && finished) {
            float sum_x = 0.0f, sum_v = 0.0f;
            if (partial_groups_x &&
                h3_gpu_tensor_read_f32(dit->step_cache_partials_x,
                                       dit->step_cache_host_x,
                                       partial_groups_x) &&
                partial_groups_v &&
                h3_gpu_tensor_read_f32(dit->step_cache_partials_v,
                                       dit->step_cache_host_v,
                                       partial_groups_v)) {
                for (uint32_t g = 0; g < partial_groups_x; g++)
                    sum_x += dit->step_cache_host_x[g];
                for (uint32_t g = 0; g < partial_groups_v; g++)
                    sum_v += dit->step_cache_host_v[g];
                cache_xmag = sum_x / (double)video_count;
                cache_vmag = sum_v / (double)video_count;
                cache_valid = 1;
            }
        }
        if (ok && preview) {
            ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent,
                     h3_dit_video_elements(dit));
            if (!ok) {
                fail(error, error_size,
                     "cannot read GPU Euler preview latent at step %d", step);
            } else if (preview(step + 1, dit->sigmas.steps, video_latent,
                               h3_dit_video_elements(dit), preview_opaque)) {
                fail(error, error_size,
                     "denoising preview stopped at step %d", step + 1);
                ok = 0;
            }
        }
        if (ok) report(progress, progress_opaque, "denoise enqueue", step + 1,
                       dit->sigmas.steps);
    }
    if (skip_cache && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: adaptive skip cached %u of %d evaluations\n",
                skip_skips, dit->sigmas.steps);
    if (step_cache && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: step cache skipped %u of %d evaluations\n",
                cache_skips, dit->sigmas.steps);
    if (ok && command_active)
        ok = gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit GPU Euler denoise");
    if (ok) ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_gpu_tensor_read_f32_range(
                     dit->audio_input, audio_offset, audio_rows, audio_count);
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot read GPU Euler latents");
    if (ok) ok = h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent, h3_dit_video_elements(dit)) &&
                 h3_dit_unpack_audio(audio_rows, AUDIO_CHANNELS, dit->audio_t,
                                     audio_latent,
                                     h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot unpack GPU Euler latents");
    free(video_rows);
    free(audio_rows);
    if (ok) report(progress, progress_opaque, "denoise", dit->sigmas.steps,
                   dit->sigmas.steps);
    h3_gpu_profile_mark(dit->gpu, "GPU Euler denoise");
    return ok;
}

int h3_dit_denoise(h3_dit *dit, float *video_latent, float *audio_latent,
                   h3_dit_progress progress, void *progress_opaque,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid DiT denoising arguments");
        return 0;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *video_denoised = malloc(video_count * sizeof(*video_denoised));
    float *audio_denoised = malloc(audio_count * sizeof(*audio_denoised));
    float *old_video = malloc(video_count * sizeof(*old_video));
    float *old_audio = malloc(audio_count * sizeof(*old_audio));
    float *video_next = malloc(video_count * sizeof(*video_next));
    float *audio_next = malloc(audio_count * sizeof(*audio_next));
    if (!video_velocity || !audio_velocity || !video_denoised ||
        !audio_denoised || !old_video || !old_audio || !video_next ||
        !audio_next) {
        fail(error, error_size, "out of memory allocating RES solver state");
        free(video_velocity); free(audio_velocity); free(video_denoised);
        free(audio_denoised); free(old_video); free(old_audio);
        free(video_next); free(audio_next);
        return 0;
    }
    int ok = 1;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                            video_velocity, audio_velocity,
                            error, error_size);
        float sigma = dit->sigmas.video[step];
        float timestep = 1.0f - sigma;
        float sigma_from_timestep = 1.0f - timestep;
        float audio_slope = (float)h3_time_shift_slope(
            sigma, dit->sigmas.video_shift > 0.0f ?
                dit->sigmas.video_shift : (float)H3_VIDEO_SIGMA_SHIFT,
            dit->sigmas.audio_shift > 0.0f ?
                dit->sigmas.audio_shift : (float)H3_AUDIO_SIGMA_SHIFT);
        if (ok) {
            for (size_t index = 0; index < video_count; index++)
                video_denoised[index] = video_latent[index] +
                    sigma_from_timestep * video_velocity[index];
            for (size_t index = 0; index < audio_count; index++)
                audio_denoised[index] = audio_latent[index] +
                    sigma_from_timestep * audio_velocity[index] * audio_slope;
            ok = h3_res_step(video_next, video_latent, video_denoised,
                             step ? old_video : NULL, video_count,
                             dit->sigmas.video, step, dit->sigmas.steps) &&
                 h3_res_step(audio_next, audio_latent, audio_denoised,
                             step ? old_audio : NULL, audio_count,
                             dit->sigmas.video, step, dit->sigmas.steps);
            if (!ok) fail(error, error_size, "RES solver rejected step %d", step);
        }
        if (ok) {
            memcpy(video_latent, video_next,
                   video_count * sizeof(*video_latent));
            memcpy(audio_latent, audio_next,
                   audio_count * sizeof(*audio_latent));
            memcpy(old_video, video_denoised,
                   video_count * sizeof(*old_video));
            memcpy(old_audio, audio_denoised,
                   audio_count * sizeof(*old_audio));
            report(progress, progress_opaque, "denoise", step + 1,
                   dit->sigmas.steps);
        }
    }
    free(video_velocity); free(audio_velocity); free(video_denoised);
    free(audio_denoised); free(old_video); free(old_audio);
    free(video_next); free(audio_next);
    h3_gpu_profile_mark(dit->gpu, "RES denoise");
    return ok;
}

int h3_dit_denoise_euler_preview(
                         h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent || reuse_interval < 1 ||
        reuse_interval > 32 ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid Euler denoising arguments");
        return 0;
    }
    if (gpu_sampler_requested(dit))
        return denoise_euler_gpu(dit, video_latent, audio_latent,
                                 reuse_interval, progress, progress_opaque,
                                 preview, preview_opaque,
                                 error, error_size);
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *last_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*last_video)) : NULL;
    float *previous_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*previous_video)) : NULL;
    float *last_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*last_audio)) : NULL;
    float *previous_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*previous_audio)) : NULL;
    if (!video_velocity || !audio_velocity ||
        (reuse_interval > 1 &&
         (!last_video || !previous_video || !last_audio || !previous_audio))) {
        fail(error, error_size, "out of memory allocating Euler velocities");
        free(video_velocity);
        free(audio_velocity);
        free(last_video);
        free(previous_video);
        free(last_audio);
        free(previous_audio);
        return 0;
    }
    int ok = 1;
    int last_evaluated = -1;
    int previous_evaluated = -1;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        int evaluate = selected[step];
        if (evaluate) {
            ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                                video_velocity, audio_velocity,
                                error, error_size);
            if (ok && reuse_interval > 1) {
                if (last_evaluated >= 0) {
                    memcpy(previous_video, last_video,
                           video_count * sizeof(*previous_video));
                    memcpy(previous_audio, last_audio,
                           audio_count * sizeof(*previous_audio));
                    previous_evaluated = last_evaluated;
                }
                memcpy(last_video, video_velocity,
                       video_count * sizeof(*last_video));
                memcpy(last_audio, audio_velocity,
                       audio_count * sizeof(*last_audio));
                last_evaluated = step;
            }
        } else {
            extrapolate_velocity(
                video_velocity, last_video, previous_video, video_count,
                dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.video[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
            extrapolate_velocity(
                audio_velocity, last_audio, previous_audio, audio_count,
                dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.audio[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
        }
        if (ok) {
            ok = h3_euler_velocity_step(
                     video_latent, video_velocity, video_count,
                     dit->sigmas.video[step], dit->sigmas.video[step + 1]) &&
                 h3_euler_velocity_step(
                     audio_latent, audio_velocity, audio_count,
                     dit->sigmas.audio[step], dit->sigmas.audio[step + 1]);
            if (!ok) fail(error, error_size,
                          "Euler solver rejected step %d", step);
        }
        if (ok && preview &&
            preview(step + 1, dit->sigmas.steps, video_latent, video_count,
                    preview_opaque)) {
            fail(error, error_size, "denoising preview stopped at step %d",
                 step + 1);
            ok = 0;
        }
        if (ok) report(progress, progress_opaque, "denoise", step + 1,
                       dit->sigmas.steps);
    }
    free(video_velocity);
    free(audio_velocity);
    free(last_video);
    free(previous_video);
    free(last_audio);
    free(previous_audio);
    h3_gpu_profile_mark(dit->gpu, "Euler denoise");
    return ok;
}

int h3_dit_denoise_euler(h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return h3_dit_denoise_euler_preview(
        dit, video_latent, audio_latent, reuse_interval,
        progress, progress_opaque, NULL, NULL, error, error_size);
}

/* Release every tensor whose shape comes from the packed layout, the
 * sequence or the sigma schedule. The block weights, the patch and final
 * heads and the schedule itself are canvas independent and survive, which
 * is what lets a draft-steps run swap canvases without re-reading them. */
static void free_run_state(h3_dit *dit) {
    /* Everything whose size comes from the packed layout, the sequence or the
     * sigma schedule. */
    const int steps = h3_dit_schedule_steps(dit->schedule);    if (dit->row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->row_maps[step]);
    if (dit->reduced_row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->reduced_row_maps[step]);
    if (dit->final_audio_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_audio_maps[step]);
    if (dit->final_video_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_video_maps[step]);
    free(dit->row_maps); dit->row_maps = NULL;
    free(dit->reduced_row_maps); dit->reduced_row_maps = NULL;
    /* The routing plan and Reblock buffers are sized by the sequence, so a
     * canvas swap rebuilds them lazily on the first sparse step. */
    h3_sparse_plan_free(dit->sparse);
    dit->sparse = NULL;
    h3_reblock_free(dit->reblock);
    dit->reblock = NULL;
    free(dit->final_audio_maps); dit->final_audio_maps = NULL;
    free(dit->final_video_maps); dit->final_video_maps = NULL;
    free_tensor(&dit->refined_text);
    free_tensor(&dit->rope_cos);
    free_tensor(&dit->rope_sin);
    free_tensor(&dit->reduced_rope_cos);
    free_tensor(&dit->reduced_rope_sin);
#define FREE(field) free_tensor(&dit->field)
    /* Aliased views must not be freed twice. */
    if (dit->activation_aliases) {
        dit->attention_heads = NULL;
        dit->mod_mlp = NULL;
    }
    FREE(video_input); FREE(audio_input);
    FREE(video_projected_f32); FREE(audio_projected_f32);
    FREE(video_projected); FREE(audio_projected);
    FREE(video_projection_map); FREE(audio_projection_map); FREE(hidden);
    FREE(core_input); FREE(core_residual);
    FREE(mod_attention); FREE(qkv); FREE(query); FREE(key); FREE(value);
    FREE(attention_heads); FREE(attention_output);
    FREE(skip_prev_x); FREE(skip_cur_x);
    FREE(skip_partials_a); FREE(skip_partials_b);
    free(dit->skip_host_a); dit->skip_host_a = NULL;
    free(dit->skip_host_b); dit->skip_host_b = NULL;
    dit->skip_cache_sampler = 0;
    FREE(heun_video_x); FREE(heun_audio_x);
    dit->heun_sampler = 0;
    FREE(renoise_video_noise); FREE(renoise_audio_noise);
    free(dit->renoise_host_video); dit->renoise_host_video = NULL;
    free(dit->renoise_host_audio); dit->renoise_host_audio = NULL;
    dit->renoise_sampler = 0;
    FREE(broadcast_cache);
    free(dit->broadcast_valid); dit->broadcast_valid = NULL;
    dit->broadcast_attention = 0;
    dit->broadcast_k = 0;
    FREE(step_cache_partials_x); FREE(step_cache_partials_v);
    free(dit->step_cache_host_x); dit->step_cache_host_x = NULL;
    free(dit->step_cache_host_v); dit->step_cache_host_v = NULL;
    FREE(token_pool_pairs); FREE(token_group_sources);
    FREE(token_group_counts); FREE(token_baseline_indices);
    FREE(token_expand_parents); FREE(token_branch); FREE(token_key_pool);
    FREE(token_value_pool); FREE(token_original);
    dit->token_original_in_qkv = 0;
    dit->token_original_offset = 0;
    dit->token_baseline_offset = 0;
    FREE(mod_mlp); FREE(fc1);
    FREE(activated); FREE(mlp_output); FREE(int8_activation);
    FREE(int8_activation_scales); FREE(final_audio_input);
    FREE(final_video_input); FREE(final_audio_inverse);
    FREE(final_video_inverse); FREE(final_audio_norm); FREE(final_video_norm);
    FREE(final_audio_f32); FREE(final_video_f32); FREE(audio_output);
    FREE(video_output);
    FREE(audio_output_bf16); FREE(video_output_bf16);
    FREE(previous_audio_velocity); FREE(previous_video_velocity);
#undef FREE
}

void h3_dit_free(h3_dit *dit) {
    if (!dit) return;
    dit_op_profile_report();
    free(dit->ref_weights);
    dit->ref_weights = NULL;
    free_run_state(dit);
    h3_dit_schedule_free(dit->schedule);
    dit->schedule = NULL;
    h3_dit_schedule_free(dit->schedule_owner);
    dit->schedule_owner = NULL;
    /* Weight-owned state: the block matrices with the LoRA already merged in,
     * the patch and final heads, and the loaders underneath them. */
    free(dit->text_tags);
    dit->text_tags = NULL;
    free_tensor(&dit->video_patch_w); free_tensor(&dit->video_patch_b);
    free_tensor(&dit->audio_patch_w); free_tensor(&dit->audio_patch_b);
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        free_block(&dit->blocks[block]);
    free_block(&dit->stream_slots[0]);
    free_block(&dit->stream_slots[1]);
    free_tensor(&dit->final_norm);
    free_tensor(&dit->final_video_w); free_tensor(&dit->final_video_b);
    free_tensor(&dit->final_audio_w); free_tensor(&dit->final_audio_b);
    pdd_release_heads(dit);
    if (dit->lora && getenv("H3_PROFILE") &&
        h3_lora_merge_count(dit->lora)) {
        fprintf(stderr,
                "h3: LoRA merged %zu matrices in %.3fs of host time\n",
                h3_lora_merge_count(dit->lora),
                h3_lora_merge_seconds(dit->lora));
    }
    if (dit->ssd_streaming && getenv("H3_PROFILE")) {
        double gib = (double)dit->stream_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr,
                "h3: BF16 SSD stream %.3f GiB read in %.3fs (%.3f GiB/s), "
                "unhidden wait %.3fs\n",
                gib, dit->stream_read_seconds,
                dit->stream_read_seconds > 0.0
                    ? gib / dit->stream_read_seconds : 0.0,
                dit->stream_wait_seconds);
    }
    if (getenv("H3_PROFILE") && dit->gpu) {
        h3_gpu_stats stats = {0};
        if (h3_gpu_get_stats(dit->gpu, &stats))
            fprintf(stderr,
                    "h3: GPU %llu submissions, encode %.3fs, wait %.3fs, "
                    "gpu %.3fs, signal %.3fs (%llu waits)\n",
                    (unsigned long long)stats.submissions,
                    stats.command_encode_seconds, stats.command_wait_seconds,
                    stats.gpu_seconds, stats.signal_wait_seconds,
                    (unsigned long long)stats.signal_waits);
    }
    h3_gpu_free(dit->gpu);
    h3_weight_store_free(dit->weights);
    if (dit->adaln_weights != dit->weights)
        h3_weight_store_free(dit->adaln_weights);
    h3_lora_free(dit->lora);
    if (dit->adaln_lora != dit->lora) h3_lora_free(dit->adaln_lora);
    h3_layout_free(&dit->layout);
    free(dit->group_source_host);
    free(dit->group_count_host);
    free(dit);
}

static int video_shape(int channels, int time, int height, int width,
                       size_t *latent_count, size_t *row_count) {
    if (channels < 1 || time < 1 || height < 2 || width < 2 ||
        height % 2 || width % 2) return 0;
    size_t c = (size_t)channels, t = (size_t)time;
    size_t h = (size_t)height, w = (size_t)width;
    if (c > SIZE_MAX / t || c * t > SIZE_MAX / h ||
        c * t * h > SIZE_MAX / w) return 0;
    *latent_count = c * t * h * w;
    *row_count = t * (h / 2) * (w / 2) * c * 4;
    return 1;
}

int h3_dit_patchify_video(const float *latent, int channels, int time,
                          int height, int width, float *rows,
                          size_t row_elements) {
    size_t latent_count, expected;
    if (!latent || !rows ||
        !video_shape(channels, time, height, width, &latent_count, &expected) ||
        row_elements != expected || latent_count != expected) return 0;
    size_t output = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t input = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            rows[output++] = latent[input];
                        }
    return output == row_elements;
}

int h3_dit_unpatchify_video(const float *rows, int channels, int time,
                            int height, int width, float *latent,
                            size_t latent_elements) {
    size_t expected, row_count;
    if (!rows || !latent ||
        !video_shape(channels, time, height, width, &expected, &row_count) ||
        latent_elements != expected || row_count != expected) return 0;
    size_t input = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t output = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            latent[output] = rows[input++];
                        }
    return input == row_count;
}

int h3_dit_pack_audio(const float *latent, int channels, int time,
                      float *rows, size_t row_elements) {
    if (!latent || !rows || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        row_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t output = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t input = ((size_t)channel * 2 + (size_t)stream) *
                               (size_t)time + (size_t)t;
                rows[output++] = latent[input];
            }
    return output == row_elements;
}

int h3_dit_unpack_audio(const float *rows, int channels, int time,
                        float *latent, size_t latent_elements) {
    if (!rows || !latent || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        latent_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t input = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t output = ((size_t)channel * 2 + (size_t)stream) *
                                (size_t)time + (size_t)t;
                latent[output] = rows[input++];
            }
    return input == latent_elements;
}
