/* Sol-Attn numeric gate (h3_sparse.c against the mmh3 reference).
 *
 * The mmh3 core carries an f64 `reference` of the same routing (see
 * crates/mmh3-core/src/dit/sparse.rs), which the example `sparse_ref` runs on
 * a case file this test writes. Two modes:
 *
 *   h3_sparse_test gen  CASE REF   write the case, print the cargo command
 *   h3_sparse_test check CASE REF  run the Metal plan, compare against REF
 *
 * The case is a deterministic field, so the reference and this test never
 * have to share a process. The inputs are rounded to BF16 before either side
 * sees them, because the Metal path reads BF16 tensors: both sides must work
 * from the same numbers. */
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_sparse.h"

#include <math.h>
#include <stdint.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOKENS 1024
#define HEADS 8
#define DIM 128
#define TAU 0.35f

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_sparse.c: %s\n", message);
    exit(1);
}

/* The same generator on both sides: state = state * A + C over u64, and the
 * top bits scaled into [-1, 1). */
static uint64_t rng_state = 0x123456789abcdef0ull;

static float rng_next(void) {
    rng_state = rng_state * 6364136223846793005ull +
                1442695040888963407ull;
    uint32_t word = (uint32_t)(rng_state >> 33);
    return (float)word * (1.0f / 2147483648.0f) - 1.0f;
}

/* Round through BF16, which is what the Metal path stores. */
static uint16_t to_bf16(float value) {
    uint32_t raw;
    memcpy(&raw, &value, sizeof(raw));
    uint32_t lsb = (raw >> 16) & 1u;
    raw += 0x7fffu + lsb;
    return (uint16_t)(raw >> 16);
}

static float from_bf16(uint16_t bits) {
    uint32_t raw = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &raw, sizeof(value));
    return value;
}

static void write_u32(FILE *file, uint32_t value) {
    fwrite(&value, sizeof(value), 1, file);
}

static void write_f32(FILE *file, float value) {
    fwrite(&value, sizeof(value), 1, file);
}

static uint32_t read_u32(FILE *file) {
    uint32_t value = 0;
    if (fread(&value, sizeof(value), 1, file) != 1) die("short case file");
    return value;
}

static float read_f32(FILE *file) {
    float value = 0.0f;
    if (fread(&value, sizeof(value), 1, file) != 1) die("short case file");
    return value;
}

static float *read_block(FILE *file, size_t count) {
    float *values = malloc(count * sizeof(*values));
    if (!values) die("out of memory");
    for (size_t i = 0; i < count; i++) values[i] = read_f32(file);
    return values;
}

static size_t segment_start(const h3_layout *layout, h3_segment_kind kind) {
    for (size_t i = 0; i < layout->segment_count; i++)
        if (layout->segments[i].kind == kind)
            return layout->segments[i].start;
    die("layout has no audio or video segment");
    return 0;
}

/* A small packed layout: text, audio, video, in the DiT's order. The sinks
 * the reference derives from it must be the ones the plan derives. */
static void build_layout(h3_layout *layout) {
    h3_layout_spec spec = {
        .text_len = 64,
        .latent_t = 6,
        .latent_h = 16,
        .latent_w = 16,
        .audio_t = 25,
        .frame_count = 22,
        .keyframes = NULL,
        .keyframe_count = 0,
        .references = NULL,
        .reference_count = 0,
    };
    char error[256] = {0};
    if (!h3_layout_build(&spec, layout, error, sizeof(error)))
        die(error[0] ? error : "cannot build the layout");
}

static void write_case(const char *case_path) {
    h3_layout layout;
    build_layout(&layout);
    size_t tokens = layout.seq_len;
    printf("layout seq_len %zu (text+audio before video start %zu, audio "
           "start %zu)\n", tokens, segment_start(&layout, H3_SEG_VIDEO),
           segment_start(&layout, H3_SEG_AUDIO));
    size_t count = tokens * HEADS * DIM;
    float *query = malloc(count * sizeof(*query));
    float *key = malloc(count * sizeof(*key));
    float *value = malloc(count * sizeof(*value));
    if (!query || !key || !value) die("out of memory");
    for (size_t i = 0; i < count; i++) query[i] = rng_next();
    for (size_t i = 0; i < count; i++) key[i] = rng_next();
    for (size_t i = 0; i < count; i++) value[i] = rng_next();
    /* Both sides see the values the BF16 tensors actually store. */
    for (size_t i = 0; i < count; i++) {
        query[i] = from_bf16(to_bf16(query[i]));
        key[i] = from_bf16(to_bf16(key[i]));
        value[i] = from_bf16(to_bf16(value[i]));
    }
    FILE *file = fopen(case_path, "wb");
    if (!file) die("cannot write the case");
    write_u32(file, (uint32_t)tokens);
    write_u32(file, HEADS);
    write_u32(file, DIM);
    write_f32(file, TAU);
    write_f32(file, 1.0f / sqrtf((float)DIM));
    write_u32(file, (uint32_t)segment_start(&layout, H3_SEG_VIDEO));
    write_u32(file, (uint32_t)segment_start(&layout, H3_SEG_AUDIO));
    for (size_t i = 0; i < count; i++) write_f32(file, query[i]);
    for (size_t i = 0; i < count; i++) write_f32(file, key[i]);
    for (size_t i = 0; i < count; i++) write_f32(file, value[i]);
    fclose(file);
    free(query);
    free(key);
    free(value);
    printf("wrote %s; run:\n"
           "  cargo run --release -p mmh3-core --example sparse_ref -- "
           "%s %s\n", case_path, case_path, "<ref output>");
}

static void check(const char *case_path, const char *ref_path) {
    FILE *file = fopen(case_path, "rb");
    if (!file) die("cannot read the case");
    uint32_t tokens = read_u32(file);
    uint32_t heads = read_u32(file);
    uint32_t dim = read_u32(file);
    (void)read_f32(file); /* tau */
    (void)read_f32(file); /* scale */
    (void)read_u32(file);
    (void)read_u32(file);
    if (dim != DIM || heads != HEADS) die("case header mismatch");
    size_t count = (size_t)tokens * heads * dim;
    float *query = read_block(file, count);
    float *key = read_block(file, count);
    float *value = read_block(file, count);
    fclose(file);

    /* The reference's answer, written by the sparse_ref example. */
    FILE *ref_file = fopen(ref_path, "rb");
    if (!ref_path || !ref_file)
        die("run the sparse_ref example first: it writes the reference");
    float routed_reference = read_f32(ref_file);
    float *reference = read_block(ref_file, count);
    fclose(ref_file);

    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) die(error[0] ? error : "no Metal context");

    uint16_t *q_bits = malloc(count * sizeof(*q_bits));
    uint16_t *k_bits = malloc(count * sizeof(*k_bits));
    uint16_t *v_bits = malloc(count * sizeof(*v_bits));
    uint16_t *o_bits = malloc(count * sizeof(*o_bits));
    if (!q_bits || !k_bits || !v_bits || !o_bits) die("out of memory");
    for (size_t i = 0; i < count; i++) {
        q_bits[i] = to_bf16(query[i]);
        k_bits[i] = to_bf16(key[i]);
        v_bits[i] = to_bf16(value[i]);
    }
    h3_gpu_tensor *q = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *k = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *v = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *o = h3_gpu_tensor_new_bf16(gpu, count);
    if (!q || !k || !v || !o) die("cannot allocate attention tensors");
    if (!h3_gpu_tensor_write_bf16(q, q_bits, count) ||
        !h3_gpu_tensor_write_bf16(k, k_bits, count) ||
        !h3_gpu_tensor_write_bf16(v, v_bits, count))
        die("cannot upload the attention tensors");

    h3_layout layout;
    build_layout(&layout);
    if (layout.seq_len != tokens) die("layout and case disagree on tokens");

    h3_sparse_plan *plan = h3_sparse_plan_new(gpu, &layout, HEADS, TAU, error,
                                              sizeof(error));
    if (!plan) die(error[0] ? error : "no sparse plan");
    if (!h3_gpu_begin(gpu)) die("cannot begin a command buffer");
    if (!h3_sparse_attention(plan, o, q, k, v, NULL, error, sizeof(error)))
        die(error[0] ? error : "sparse attention failed");
    if (!h3_gpu_submit(gpu)) die("cannot submit the attention pass");
    if (!h3_gpu_tensor_read_bf16(o, o_bits, count))
        die("cannot read the attention output");

    double difference = 0.0, magnitude = 0.0, worst = 0.0;
    for (size_t i = 0; i < count; i++) {
        double got = from_bf16(o_bits[i]);
        double want = reference[i];
        double delta = fabs(got - want);
        difference += delta;
        magnitude += want * want;
        if (delta > worst) worst = delta;
    }
    double rms = sqrt(magnitude / (double)count);
    double mad = difference / (double)count;
    printf("output rms %.5f | mean |gpu - reference| %.6f | worst %.6f | "
           "routed reference %.4f\n", rms, mad, worst, routed_reference);

    double routed = 0.0;
    if (!h3_sparse_routed_fraction(plan, &routed))
        die("cannot read the routed fraction");
    printf("routed fraction gpu %.4f\n", routed);
    /* BF16 output rounding is 2^-8 of the value; the tail merge adds a little
     * more. Two percent of the rms is well above both and far below anything
     * a wrong route, a missed sink or a broken offset would produce. */
    if (mad > 0.02 * rms + 1e-5) {
        fprintf(stderr, "FAIL: the Metal plan deviates from the reference\n");
        exit(1);
    }
    printf("PASS tests/test_sparse.c\n");
}

/* Top-K budget gate: same case, but route a fixed fraction of key tiles and
 * compare the output against dense SDPA. The static-exact sink/adjacent/dense
 * rows are outside the budget, so the routed fraction must land between the
 * budget and budget plus that baseline. No external reference is needed. */
static void check_topk(const char *case_path, float ratio) {
    FILE *file = fopen(case_path, "rb");
    if (!file) die("cannot read the case");
    uint32_t tokens = read_u32(file), heads = read_u32(file);
    uint32_t dim = read_u32(file);
    (void)read_f32(file);
    const float scale = read_f32(file);
    (void)read_u32(file);
    (void)read_u32(file);
    if (dim != DIM || heads != HEADS) die("case header mismatch");
    size_t count = (size_t)tokens * heads * dim;
    float *query = read_block(file, count), *key = read_block(file, count);
    float *value = read_block(file, count);
    fclose(file);

    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) die(error[0] ? error : "no Metal context");
    uint16_t *bits[4];
    for (int i = 0; i < 4; i++) {
        bits[i] = malloc(count * sizeof(uint16_t));
        if (!bits[i]) die("out of memory");
    }
    for (size_t i = 0; i < count; i++) {
        bits[0][i] = to_bf16(query[i]);
        bits[1][i] = to_bf16(key[i]);
        bits[2][i] = to_bf16(value[i]);
    }
    h3_gpu_tensor *q = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *k = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *v = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *dense_out = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *sparse_out = h3_gpu_tensor_new_bf16(gpu, count);
    if (!q || !k || !v || !dense_out || !sparse_out)
        die("cannot allocate attention tensors");
    if (!h3_gpu_tensor_write_bf16(q, bits[0], count) ||
        !h3_gpu_tensor_write_bf16(k, bits[1], count) ||
        !h3_gpu_tensor_write_bf16(v, bits[2], count))
        die("cannot upload the attention tensors");

    h3_layout layout;
    build_layout(&layout);
    h3_sparse_plan *plan = h3_sparse_plan_new(gpu, &layout, HEADS, TAU, error,
                                              sizeof(error));
    if (!plan) die(error[0] ? error : "no sparse plan");
    h3_sparse_plan_set_topk(plan, ratio);
    if (!h3_gpu_begin(gpu)) die("cannot begin a command buffer");
    if (!h3_gpu_sdpa_bf16(gpu, dense_out, q, k, v, tokens, heads, dim, scale) ||
        !h3_sparse_attention(plan, sparse_out, q, k, v, NULL, error, sizeof(error)))
        die(error[0] ? error : "attention failed");
    if (!h3_gpu_submit(gpu)) die("cannot submit attention");
    if (!h3_gpu_tensor_read_bf16(dense_out, bits[3], count))
        die("cannot read the dense output");
    if (!h3_gpu_tensor_read_bf16(sparse_out, bits[0], count))
        die("cannot read the sparse output");

    double difference = 0.0, worst = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < count; i++) {
        double got = from_bf16(bits[0][i]), want = from_bf16(bits[3][i]);
        double delta = fabs(got - want);
        if (!isfinite(got)) die("topk output is not finite");
        difference += delta;
        magnitude += want * want;
        if (delta > worst) worst = delta;
    }
    double rms = sqrt(magnitude / (double)count);
    double mad = difference / (double)count;
    double routed = 0.0;
    if (!h3_sparse_routed_fraction(plan, &routed))
        die("cannot read the routed fraction");
    /* Upper bound: budget on every row plus the static-exact baseline. */
    const uint32_t tiles = h3_sparse_plan_tiles(plan);
    const uint32_t budget = (uint32_t)ceilf(ratio * (float)tiles);
    const uint32_t sink_tiles = h3_sparse_plan_args(plan)->sink_key_end;
    const double upper = ((double)budget + sink_tiles + 3.0) / (double)tiles;
    printf("topk ratio %.2f | budget %u/%u | routed %.4f (<= %.4f) | "
           "dense rms %.5f | MAD %.6f | worst %.6f\n",
           ratio, budget, tiles, routed, upper, rms, mad, worst);
    if (routed < (double)budget / tiles - 1e-6 || routed > upper + 1e-6)
        die("topk routed fraction is outside the expected band");
    if (mad > 0.5 * rms) die("topk output deviates too far from dense");
    printf("PASS tests/test_sparse.c (topk)\n");
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "topk")) {
        if (argc != 4) {
            fprintf(stderr, "usage: %s topk CASE RATIO\n", argv[0]);
            return 2;
        }
        char *end = NULL;
        float ratio = strtof(argv[3], &end);
        if (end == argv[3] || *end || !(ratio > 0.0f) || ratio > 1.0f)
            die("ratio must be in (0, 1]");
        check_topk(argv[2], ratio);
        return 0;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: %s gen|check CASE REF | topk CASE RATIO\n",
                argv[0]);
        return 2;
    }
    if (!strcmp(argv[1], "gen")) write_case(argv[2]);
    else if (!strcmp(argv[1], "check")) check(argv[2], argv[3]);
    else die("unknown mode");
    return 0;
}
