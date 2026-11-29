#include <metal_stdlib>
#ifdef H3_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#ifdef H3_METAL_HAS_TENSOR
using namespace mpp::tensor_ops;
#endif

inline float h3_bf16_to_f32(ushort value) {
    return as_type<float>(uint(value) << 16);
}

inline ushort h3_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

inline float4 h3_bf16x4_to_f32(ushort4 value) {
    return as_type<float4>(uint4(value) << 16);
}

inline ushort4 h3_f32x4_to_bf16(float4 value) {
    uint4 bits = as_type<uint4>(value);
    bits += uint4(0x7fffu) + ((bits >> 16) & uint4(1u));
    return ushort4(bits >> 16);
}

struct linear_args {
    uint rows;
    uint input_dim;
    uint output_dim;
    uint has_bias;
};

struct int8_quant_args {
    uint rows;
    uint columns;
    float clip;
};

struct int8_head_major_quant_args {
    uint rows;
    uint padded_rows;
    uint heads;
    uint head_dim;
    float clip;
};

struct int8_group_quant_args {
    uint rows;
    uint columns;
    uint group_size;
    uint groups;
};

kernel void h3_linear_f32(device const float *input [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          constant linear_args &args [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.output_dim) return;
    float sum = args.has_bias ? bias[column] : 0.0f;
    device const float *x = input + row * args.input_dim;
    device const float *w = weight + column * args.input_dim;
    for (uint k = 0; k < args.input_dim; k++) sum = fma(x[k], w[k], sum);
    output[row * args.output_dim + column] = sum;
}

kernel void h3_linear_f32_tiled(device const float *input [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device float *output [[buffer(3)]],
                                constant linear_args &args [[buffer(4)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = sum;
}

kernel void h3_linear_f32_tiled_bf16(
                                device const float *input [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device ushort *output [[buffer(3)]],
                                constant linear_args &args [[buffer(4)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = h3_f32_to_bf16(sum);
}

kernel void h3_linear_f32_tiled_bf16_map(
                                device const float *input [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device ushort *output [[buffer(3)]],
                                constant linear_args &args [[buffer(4)]],
                                device const uint *row_map [[buffer(5)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    threadgroup uint output_rows[16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    if (tid.x == 0)
        output_rows[tid.y] = row < args.rows ? row_map[row] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[output_rows[tid.y] * args.output_dim + column] =
            h3_f32_to_bf16(sum);
}

kernel void h3_silu_f32(device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant uint &count [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = input[gid];
    output[gid] = value / (1.0f + exp(-value));
}

/* Latent-upscaler group norm + SiLU. Unlike the VAE encoder's per-plane norm,
 * the upscaler takes the statistics of the whole clip: one threadgroup per
 * channel group, over every frame. Activations are channels-last. */
struct latent_norm_args {
    uint32_t depth;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t groups;
    float epsilon;
};

kernel void h3_latent_group_norm_silu_f32(
                        device const float *input [[buffer(0)]],
                        device const float *weight [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device float *output [[buffer(3)]],
                        constant latent_norm_args &args [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint width [[threads_per_threadgroup]]) {
    if (group >= args.groups) return;
    uint span = args.channels / args.groups;
    uint64_t pixels = (uint64_t)args.depth * args.height * args.width;
    uint64_t elements = pixels * span;
    uint channel_base = group * span;
    threadgroup float reductions[256];
    float local = 0.0f;
    for (uint64_t index = tid; index < elements; index += width) {
        uint64_t pixel = index / span;
        uint channel = channel_base + index % span;
        local += input[pixel * args.channels + channel];
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = width / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    for (uint64_t index = tid; index < elements; index += width) {
        uint64_t pixel = index / span;
        uint channel = channel_base + index % span;
        float centered = input[pixel * args.channels + channel] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = width / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    for (uint64_t index = tid; index < elements; index += width) {
        uint64_t pixel = index / span;
        uint channel = channel_base + index % span;
        uint64_t offset = pixel * args.channels + channel;
        float value = (input[offset] - mean) * inverse * weight[channel] +
                      bias[channel];
        output[offset] = value / (1.0f + exp(-value));
    }
}

/* Latent-upscaler depthwise temporal convolution. Tensors are channels-last
 * [batch, depth, height, width, channels]; each channel has its own odd-length
 * kernel along the depth axis and the clip is zero padded in time. */
struct latent_temporal_conv_args {
    uint32_t depth;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t taps;
    uint32_t pad;
};

kernel void h3_depthwise_conv3d_temporal_f32(
                        device const float *input [[buffer(0)]],
                        device const float *weight [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device float *output [[buffer(3)]],
                        constant latent_temporal_conv_args &args [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    uint channels = args.channels;
    uint64_t spatial = (uint64_t)args.height * args.width;
    uint64_t total = (uint64_t)args.depth * spatial * channels;
    if (gid >= total) return;
    uint channel = gid % channels;
    uint64_t pixel = gid / channels;
    uint frame = pixel / spatial;
    float sum = bias[channel];
    for (uint tap = 0; tap < args.taps; tap++) {
        int source = (int)frame + (int)tap - (int)args.pad;
        if (source < 0 || source >= (int)args.depth) continue;
        uint64_t offset = ((uint64_t)source * spatial + pixel % spatial) *
                          channels + channel;
        sum = fma(weight[channel * args.taps + tap], input[offset], sum);
    }
    output[gid] = sum;
}

/* Latent-upscaler enlargement: per-frame spatial bilinear 2x with
 * align_corners = false and edge clamping, channels-last. */
struct latent_resize_args {
    uint32_t depth;
    uint32_t height;
    uint32_t width;
    uint32_t out_height;
    uint32_t out_width;
    uint32_t channels;
};

kernel void h3_latent_resize_bilinear2x_f32(
                        device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant latent_resize_args &args [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    uint channels = args.channels;
    uint64_t out_plane = (uint64_t)args.out_height * args.out_width;
    uint64_t total = (uint64_t)args.depth * out_plane * channels;
    if (gid >= total) return;
    uint channel = gid % channels;
    uint64_t pixel = gid / channels;
    uint frame = pixel / out_plane;
    uint spatial = pixel % out_plane;
    uint row = spatial / args.out_width;
    uint column = spatial % args.out_width;
    /* source = (destination + 0.5) * (in / out) - 0.5, out = 2 in. */
    float source_y = (float(row) + 0.5f) * 0.5f - 0.5f;
    float source_x = (float(column) + 0.5f) * 0.5f - 0.5f;
    int y0 = (int)floor(source_y);
    int x0 = (int)floor(source_x);
    float wy = source_y - (float)y0;
    float wx = source_x - (float)x0;
    int y1 = y0 + 1, x1 = x0 + 1;
    y0 = clamp(y0, 0, (int)args.height - 1);
    y1 = clamp(y1, 0, (int)args.height - 1);
    x0 = clamp(x0, 0, (int)args.width - 1);
    x1 = clamp(x1, 0, (int)args.width - 1);
    uint64_t plane = (uint64_t)args.height * args.width;
    uint64_t base = (uint64_t)frame * plane * channels;
    float top_left = input[base + ((uint64_t)y0 * args.width + x0) * channels +
                           channel];
    float top_right = input[base + ((uint64_t)y0 * args.width + x1) * channels +
                            channel];
    float bottom_left = input[base + ((uint64_t)y1 * args.width + x0) *
                              channels + channel];
    float bottom_right = input[base + ((uint64_t)y1 * args.width + x1) *
                               channels + channel];
    float top = top_left + (top_right - top_left) * wx;
    float bottom = bottom_left + (bottom_right - bottom_left) * wx;
    output[gid] = top + (bottom - top) * wy;
}


/* Merge a low-rank LoRA update into a BF16 weight matrix in one pass.
 * The down matrix holds the scattered up-projection rows [rows, rank] and
 * the up matrix holds the transposed down-projection [columns, rank]. The
 * base and the output may be the same buffer. */
struct lora_merge_args {
    uint32_t rows;
    uint32_t columns;
    uint32_t rank;
    float scale;
};

kernel void h3_lora_merge_bf16(device const ushort *base [[buffer(0)]],
                               device const float *down [[buffer(1)]],
                               device const float *up [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant lora_merge_args &args [[buffer(4)]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint2 group [[threadgroup_position_in_grid]]) {
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    if (row >= args.rows || column >= args.columns) return;
    float sum = 0.0f;
    for (uint index = 0; index < args.rank; index++)
        sum = fma(down[row * args.rank + index],
                  up[column * args.rank + index], sum);
    uint offset = row * args.columns + column;
    float value = h3_bf16_to_f32(base[offset]) + args.scale * sum;
    output[offset] = h3_f32_to_bf16(value);
}

kernel void h3_cast_f32_to_bf16(device const float *input [[buffer(0)]],
                                device ushort *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = h3_f32_to_bf16(input[gid]);
}

kernel void h3_cast_bf16_to_f32(device const ushort *input [[buffer(0)]],
                                device float *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = h3_bf16_to_f32(input[gid]);
}

struct norm_args {
    uint rows;
    uint width;
    float epsilon;
};

struct qkv_args {
    uint sequence;
    uint heads;
    uint head_dim;
    uint rope_half;
    uint grouped;
    float epsilon;
};

kernel void h3_rms_norm_f32(device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant norm_args &args [[buffer(3)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const float *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads)
        local_sum = fma(x[k], x[k], local_sum);
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads)
        output[row * args.width + column] = x[column] * inverse * weight[column];
}

struct scale_add_args { uint rows; uint width; };

kernel void h3_scale_add_f32(device const float *residual [[buffer(0)]],
                             device const float *branch [[buffer(1)]],
                             device const float *scale [[buffer(2)]],
                             device float *output [[buffer(3)]],
                             constant scale_add_args &args [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint index = row * args.width + column;
    output[index] = residual[index] + branch[index] * scale[column];
}

kernel void h3_scale_add_bf16(device const ushort *residual [[buffer(0)]],
                              device const ushort *branch [[buffer(1)]],
                              device const ushort *scale [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant scale_add_args &args [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint index = row * args.width + column;
    float value = h3_bf16_to_f32(residual[index]) +
        h3_bf16_to_f32(branch[index]) * h3_bf16_to_f32(scale[column]);
    output[index] = h3_f32_to_bf16(value);
}

/* Reference-strength: scale the value rows of one attention tensor in place.
 * row-major V is [token, heads*head_dim]; head-major V is [head, token,
 * head_dim]. Only tokens in [begin, end) — the ordered reference blocks —
 * are scaled, matching ComfyUI's v[:, :hw] *= reference_strength. */
struct scale_value_rows_args {
    uint tokens;
    uint heads;
    uint head_dim;
    uint begin;
    uint end;
    uint head_major;
    float strength;
};

kernel void h3_scale_value_rows_bf16(
        device ushort *value [[buffer(0)]],
        constant scale_value_rows_args &args [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint column = gid.x;
    uint width = args.heads * args.head_dim;
    if (row >= args.end || column >= width) return;
    if (row < args.begin) return;
    uint index = args.head_major
        ? (column / args.head_dim) * args.tokens * args.head_dim +
              row * args.head_dim + (column % args.head_dim)
        : row * width + column;
    value[index] = h3_f32_to_bf16(h3_bf16_to_f32(value[index]) * args.strength);
}

kernel void h3_layer_norm_f32(device const float *input [[buffer(0)]],
                              device const float *weight [[buffer(1)]],
                              device const float *bias [[buffer(2)]],
                              device float *output [[buffer(3)]],
                              constant norm_args &args [[buffer(4)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint3 thread_position [[thread_position_in_threadgroup]],
                              uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const float *x = input + row * args.width;
    float local = 0.0f;
    for (uint k = tid; k < args.width; k += threads) local += x[k];
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(args.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    local = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float centered = x[k] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads)
        output[row * args.width + column] =
            (x[column] - mean) * inverse * weight[column] + bias[column];
}

kernel void h3_video_qkv_rope_f32(
                            device const float *qkv [[buffer(0)]],
                            device const float *rope_cos [[buffer(1)]],
                            device const float *rope_sin [[buffer(2)]],
                            device float *query [[buffer(3)]],
                            device float *key [[buffer(4)]],
                            device float *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint base = (row * args.heads + head) * args.head_dim * 3;
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = qkv[base + d];
        float k = qkv[base + args.head_dim + d];
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float qi = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float ki = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = qkv[base + dimension] * qi;
    float k0 = qkv[base + args.head_dim + dimension] * ki;
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = qkv[base + pair] * qi;
        float k1 = qkv[base + args.head_dim + pair] * ki;
        float c = rope_cos[row * args.rope_half + dimension];
        float s = rope_sin[row * args.rope_half + dimension];
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = qkv[base + pair] * qi;
        float k1 = qkv[base + args.head_dim + pair] * ki;
        float c = rope_cos[row * args.rope_half + pair];
        float s = rope_sin[row * args.rope_half + pair];
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = q0;
    key[output_index] = k0;
    value[output_index] = qkv[base + args.head_dim * 2 + dimension];
}

kernel void h3_video_qkv_rope_bf16(
                            device const ushort *qkv [[buffer(0)]],
                            device const ushort *rope_cos [[buffer(1)]],
                            device const ushort *rope_sin [[buffer(2)]],
                            device ushort *query [[buffer(3)]],
                            device ushort *key [[buffer(4)]],
                            device ushort *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint base = (row * args.heads + head) * args.head_dim * 3;
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = h3_bf16_to_f32(qkv[base + d]);
        float k = h3_bf16_to_f32(qkv[base + args.head_dim + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float qi = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float ki = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = h3_bf16_to_f32(qkv[base + dimension]) * qi;
    float k0 = h3_bf16_to_f32(qkv[base + args.head_dim + dimension]) * ki;
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[base + pair]) * qi;
        float k1 = h3_bf16_to_f32(qkv[base + args.head_dim + pair]) * ki;
        float c = h3_bf16_to_f32(rope_cos[row * args.rope_half + dimension]);
        float s = h3_bf16_to_f32(rope_sin[row * args.rope_half + dimension]);
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[base + pair]) * qi;
        float k1 = h3_bf16_to_f32(qkv[base + args.head_dim + pair]) * ki;
        float c = h3_bf16_to_f32(rope_cos[row * args.rope_half + pair]);
        float s = h3_bf16_to_f32(rope_sin[row * args.rope_half + pair]);
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = h3_f32_to_bf16(q0);
    key[output_index] = h3_f32_to_bf16(k0);
    value[output_index] = qkv[base + args.head_dim * 2 + dimension];
}

/* VAE uses head_dim=64. One SIMD group per head caches Q/K once and lane zero
 * keeps the original scalar FMA order, replacing 64 redundant RMS reductions. */
kernel void h3_video_qkv_rope_bf16_coop64(
                            device const ushort *qkv [[buffer(0)]],
                            device const ushort *rope_cos [[buffer(1)]],
                            device const ushort *rope_sin [[buffer(2)]],
                            device ushort *query [[buffer(3)]],
                            device ushort *key [[buffer(4)]],
                            device ushort *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 64;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim * 3;
    uint k_base = q_base + args.head_dim;
    uint v_base = k_base + args.head_dim;

    threadgroup ushort q_values[HEADS_PER_GROUP * WIDTH];
    threadgroup ushort k_values[HEADS_PER_GROUP * WIDTH];
    uint cache_base = simdgroup * WIDTH;
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        q_values[cache_base + dimension] = qkv[q_base + dimension];
        k_values[cache_base + dimension] = qkv[k_base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f, k_sum = 0.0f;
        for (uint dimension = 0; dimension < WIDTH; dimension++) {
            float q = h3_bf16_to_f32(q_values[cache_base + dimension]);
            float k = h3_bf16_to_f32(k_values[cache_base + dimension]);
            q_sum = fma(q, q, q_sum);
            k_sum = fma(k, k, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = h3_bf16_to_f32(q_values[cache_base + dimension]) *
                   q_inverse[simdgroup];
        float k0 = h3_bf16_to_f32(k_values[cache_base + dimension]) *
                   k_inverse[simdgroup];
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = h3_bf16_to_f32(q_values[cache_base + pair]) *
                       q_inverse[simdgroup];
            float k1 = h3_bf16_to_f32(k_values[cache_base + pair]) *
                       k_inverse[simdgroup];
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + dimension]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = h3_bf16_to_f32(q_values[cache_base + pair]) *
                       q_inverse[simdgroup];
            float k1 = h3_bf16_to_f32(k_values[cache_base + pair]) *
                       k_inverse[simdgroup];
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + pair]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = h3_f32_to_bf16(q0);
        key[output_index] = h3_f32_to_bf16(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

struct adaln_args {
    uint rows;
    uint width;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

kernel void h3_adaln_f32(device const float *input [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device const float *modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device float *output [[buffer(4)]],
                         constant adaln_args &args [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    device const float *x = input + row * args.width;
    float sum = 0.0f;
    for (uint k = 0; k < args.width; k++) sum = fma(x[k], x[k], sum);
    float normalized = x[column] * rsqrt(sum / float(args.width) + args.epsilon) * weight[column];
    uint modulation_row = row_map[row];
    uint base = modulation_row * args.slots * args.width;
    float shift = modulation[base + args.shift_slot * args.width + column];
    float scale = modulation[base + args.scale_slot * args.width + column];
    output[row * args.width + column] = normalized * (1.0f + scale) + shift;
}

struct gate_args {
    uint rows;
    uint width;
    uint slots;
    uint gate_slot;
};

kernel void h3_gate_f32(device const float *residual [[buffer(0)]],
                        device const float *branch [[buffer(1)]],
                        device const float *modulation [[buffer(2)]],
                        device const uint *row_map [[buffer(3)]],
                        device float *output [[buffer(4)]],
                        constant gate_args &args [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row_map[row] * args.slots * args.width;
    float gate = modulation[base + args.gate_slot * args.width + column];
    uint index = row * args.width + column;
    output[index] = residual[index] + branch[index] * gate;
}

kernel void h3_qkv_rope_f32(device const float *qkv [[buffer(0)]],
                            device const float *q_weight [[buffer(1)]],
                            device const float *k_weight [[buffer(2)]],
                            device const float *rope_cos [[buffer(3)]],
                            device const float *rope_sin [[buffer(4)]],
                            device float *query [[buffer(5)]],
                            device float *key [[buffer(6)]],
                            device float *value [[buffer(7)]],
                            constant qkv_args &args [[buffer(8)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = qkv[q_base + d];
        float k = qkv[k_base + d];
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = qkv[q_base + dimension] * q_inverse * q_weight[dimension];
    float k0 = qkv[k_base + dimension] * k_inverse * k_weight[dimension];
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = qkv[q_base + pair] * q_inverse * q_weight[pair];
        float k1 = qkv[k_base + pair] * k_inverse * k_weight[pair];
        float c = rope_cos[row * args.rope_half + dimension];
        float s = rope_sin[row * args.rope_half + dimension];
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = qkv[q_base + pair] * q_inverse * q_weight[pair];
        float k1 = qkv[k_base + pair] * k_inverse * k_weight[pair];
        float c = rope_cos[row * args.rope_half + pair];
        float s = rope_sin[row * args.rope_half + pair];
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = q0;
    key[output_index] = k0;
    value[output_index] = qkv[v_base + dimension];
}

struct swiglu_args {
    uint rows;
    uint width;
};

kernel void h3_swiglu_f32(device const float *fused [[buffer(0)]],
                          device float *output [[buffer(1)]],
                          constant swiglu_args &args [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row * args.width * 2;
    float gate = fused[base + column];
    float up = fused[base + args.width + column];
    output[row * args.width + column] = gate / (1.0f + exp(-gate)) * up;
}

struct vae_encoder_pad_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint depth_front;
    uint height_before;
    uint height_after;
    uint width_before;
    uint width_after;
};

static int h3_reflect_coordinate(int coordinate, int length) {
    if (coordinate < 0) return -coordinate;
    if (coordinate >= length) return 2 * length - coordinate - 2;
    return coordinate;
}

kernel void h3_vae_encoder_pad_f32(
                            device const float *input [[buffer(0)]],
                            device float *output [[buffer(1)]],
                            constant vae_encoder_pad_args &args [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint channel = gid.x;
    uint out_x = gid.y;
    uint out_height = args.height + args.height_before + args.height_after;
    uint out_width = args.width + args.width_before + args.width_after;
    uint out_depth = args.depth + args.depth_front;
    uint plane = gid.z;
    if (channel >= args.channels || out_x >= out_width ||
        plane >= args.batch * out_depth * out_height) return;
    uint out_y = plane % out_height;
    uint temporal_plane = plane / out_height;
    uint out_t = temporal_plane % out_depth;
    uint batch = temporal_plane / out_depth;
    size_t destination = ((((size_t)batch * out_depth + out_t) * out_height +
                           out_y) * out_width + out_x) * args.channels +
                         channel;
    if (out_t < args.depth_front) {
        output[destination] = 0.0f;
        return;
    }
    int source_y = h3_reflect_coordinate(
        int(out_y) - int(args.height_before), int(args.height));
    int source_x = h3_reflect_coordinate(
        int(out_x) - int(args.width_before), int(args.width));
    uint source_t = out_t - args.depth_front;
    size_t source = ((((size_t)batch * args.depth + source_t) * args.height +
                      uint(source_y)) * args.width + uint(source_x)) *
                    args.channels + channel;
    output[destination] = input[source];
}

struct vae_encoder_norm_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint groups;
    float epsilon;
};

kernel void h3_vae_encoder_group_norm_silu_f32(
                            device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant vae_encoder_norm_args &args [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint rows = args.batch * args.depth * args.groups;
    if (row >= rows) return;
    uint channels_per_group = args.channels / args.groups;
    uint group_index = row % args.groups;
    uint temporal_plane = row / args.groups;
    uint elements = args.height * args.width * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        local += input[source];
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        float centered = input[source] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t destination =
            ((size_t)temporal_plane * args.height * args.width + spatial) *
            args.channels + channel;
        float value = (input[destination] - mean) * inverse * weight[channel] +
                      bias[channel];
        output[destination] = value / (1.0f + exp(-value));
    }
}

struct weight_norm_args {
    uint outer;
    uint inner;
};

kernel void h3_weight_norm_f32(device const float *vector [[buffer(0)]],
                               device const float *magnitude [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant weight_norm_args &args [[buffer(3)]],
                               uint row [[thread_position_in_grid]]) {
    if (row >= args.outer) return;
    uint base = row * args.inner;
    float square_sum = 0.0f;
    for (uint index = 0; index < args.inner; index++) {
        float value = vector[base + index];
        square_sum = fma(value, value, square_sum);
    }
    float scale = magnitude[row] * rsqrt(square_sum);
    for (uint index = 0; index < args.inner; index++)
        output[base + index] = vector[base + index] * scale;
}

/* Weight-precision screening: round an F32 tensor in place onto the BF16 grid
 * (round-to-nearest-even, same rule as the host-side round_bf16). */
kernel void h3_weight_bf16_round_f32(device float *values [[buffer(0)]],
                                     constant uint &count [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid < count)
        values[gid] = h3_bf16_to_f32(h3_f32_to_bf16(values[gid]));
}

struct weight_int8_round_args {
    uint outer;
    uint inner;
};

/* Weight-precision screening: round each row of an F32 tensor in place onto
 * that row's symmetric int8 grid (scale = amax/127, clamp to [-127, 127]).
 * One thread per row keeps the two passes over the row in program order. */
kernel void h3_weight_int8_round_f32(device float *values [[buffer(0)]],
                                     constant weight_int8_round_args &args [[buffer(1)]],
                                     uint row [[thread_position_in_grid]]) {
    if (row >= args.outer) return;
    uint base = row * args.inner;
    float amax = 0.0f;
    for (uint index = 0; index < args.inner; index++) {
        float magnitude = fabs(values[base + index]);
        if (magnitude > amax) amax = magnitude;
    }
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    float inverse = 1.0f / scale;
    for (uint index = 0; index < args.inner; index++) {
        float rounded = round(values[base + index] * inverse);
        rounded = clamp(rounded, -127.0f, 127.0f);
        values[base + index] = rounded * scale;
    }
}

struct add_scaled_args {
    uint elements;
    float left_scale;
    float right_scale;
};

kernel void h3_add_scaled_f32(device const float *left [[buffer(0)]],
                              device const float *right [[buffer(1)]],
                              device float *output [[buffer(2)]],
                              constant add_scaled_args &args [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = left[index] * args.left_scale +
                        right[index] * args.right_scale;
}

struct audio_activation_args {
    uint batch;
    uint length;
    uint channels;
};

/* BigVGAN's fixed 2x upsample -> SnakeBeta -> 2x low-pass downsample is
 * fused at the original rate. This avoids materializing the doubled waveform
 * for each of the decoder's 127 alias-free activations. */
kernel void h3_alias_free_snake_f32(
        device const float *input [[buffer(0)]],
        device const float *alpha_log [[buffer(1)]],
        device const float *beta_log [[buffer(2)]],
        device const float *upsample_filter [[buffer(3)]],
        device const float *downsample_filter [[buffer(4)]],
        device float *output [[buffer(5)]],
        constant audio_activation_args &args [[buffer(6)]],
        uint3 gid [[thread_position_in_grid]]) {
    uint channel = gid.x;
    uint time = gid.y;
    uint batch = gid.z;
    if (channel >= args.channels || time >= args.length ||
        batch >= args.batch) return;
    float alpha = exp(alpha_log[channel]);
    float beta = exp(beta_log[channel]);
    float result = 0.0f;
    for (int down_k = 0; down_k < 12; down_k++) {
        int up_time = int(time * 2) + down_k - 5;
        up_time = clamp(up_time, 0, int(args.length * 2) - 1);
        int raw_time = up_time + 15;
        float upsampled = 0.0f;
        for (int up_k = 0; up_k < 12; up_k++) {
            int numerator = raw_time - up_k;
            if (numerator < 0 || (numerator & 1)) continue;
            int padded_time = numerator / 2;
            int source_time = clamp(padded_time - 5, 0,
                                    int(args.length) - 1);
            uint source = (batch * args.length + uint(source_time)) *
                          args.channels + channel;
            upsampled = fma(input[source], 2.0f * upsample_filter[up_k],
                            upsampled);
        }
        float sine = sin(alpha * upsampled);
        float activated = upsampled + sine * sine / (beta + 1e-9f);
        result = fma(activated, downsample_filter[down_k], result);
    }
    uint destination = (batch * args.length + time) * args.channels + channel;
    output[destination] = result;
}

kernel void h3_snake1d_f32(device const float *input [[buffer(0)]],
                           device const float *alpha [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant audio_activation_args &args [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = args.batch * args.length * args.channels;
    if (gid >= count) return;
    float a = alpha[gid % args.channels];
    float x = input[gid];
    float wave = sin(a * x);
    output[gid] = x + wave * wave / (a + 1e-9f);
}

struct audio_qkv_args {
    uint batch;
    uint length;
    uint heads;
    uint head_dim;
};

kernel void h3_audio_qkv_split_f32(
                           device const float *qkv [[buffer(0)]],
                           device const float *q_bias [[buffer(1)]],
                           device const float *k_bias [[buffer(2)]],
                           device const float *v_bias [[buffer(3)]],
                           device float *query [[buffer(4)]],
                           device float *key [[buffer(5)]],
                           device float *value [[buffer(6)]],
                           constant audio_qkv_args &args [[buffer(7)]],
                           uint gid [[thread_position_in_grid]]) {
    uint width = args.heads * args.head_dim;
    uint count = args.batch * args.length * width;
    if (gid >= count) return;
    uint column = gid % width;
    uint row = gid / width;
    uint base = row * width * 3;
    query[gid] = qkv[base + column] + q_bias[column];
    key[gid] = qkv[base + width + column] + k_bias[column];
    value[gid] = qkv[base + width * 2 + column] + v_bias[column];
}

struct audio_pool_args {
    uint batch;
    uint length;
    uint heads;
    uint head_dim;
    uint output_dim;
};

kernel void h3_audio_attention_pool_f32(
                           device const float *attended [[buffer(0)]],
                           device float *output [[buffer(1)]],
                           constant audio_pool_args &args [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = args.batch * args.length * args.output_dim;
    if (gid >= count) return;
    uint column = gid % args.output_dim;
    uint row = gid / args.output_dim;
    uint pool = args.head_dim / args.output_dim;
    float sum = 0.0f;
    for (uint head = 0; head < args.heads; head++) {
        uint base = (row * args.heads + head) * args.head_dim + column * pool;
        for (uint item = 0; item < pool; item++) sum += attended[base + item];
    }
    output[gid] = sum / float(args.heads * pool);
}

kernel void h3_geglu_f32(device const float *gate [[buffer(0)]],
                          device const float *linear [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint &count [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float x = gate[gid];
    float cube = x * x * x;
    float gelu = 0.5f * x *
        (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * cube)));
    output[gid] = gelu * linear[gid];
}

struct clip_args {
    uint elements;
    float minimum;
    float maximum;
};

kernel void h3_clip_f32(device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant clip_args &args [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = clamp(input[index], args.minimum, args.maximum);
}

kernel void h3_linear_bf16(device const ushort *input [[buffer(0)]],
                           device const ushort *weight [[buffer(1)]],
                           device const ushort *bias [[buffer(2)]],
                           device ushort *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint2 tid [[thread_position_in_threadgroup]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        h3_bf16_to_f32(bias[column]) : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            h3_bf16_to_f32(input[row * args.input_dim + input_k]) : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            h3_bf16_to_f32(weight[column * args.input_dim + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++) {
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim) {
        output[row * args.output_dim + column] = h3_f32_to_bf16(sum);
    }
}

/* Draw Things/ccv-style dynamic symmetric row reduction. This helper is also
 * used by portable fused epilogues, so keep it outside the Metal 4 guard. */
inline float h3_int8_reduce_max(float value, threadgroup float *scratch,
                                ushort simdgroup, ushort lane) {
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    if (lane == 0) scratch[simdgroup] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        value = lane < 8 ? scratch[lane] : 0.0f;
        value = max(value, simd_shuffle_xor(value, 16));
        value = max(value, simd_shuffle_xor(value, 8));
        value = max(value, simd_shuffle_xor(value, 4));
        value = max(value, simd_shuffle_xor(value, 2));
        value = max(value, simd_shuffle_xor(value, 1));
        if (lane == 0) scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

#ifdef H3_METAL_HAS_TENSOR
/* Draw Things' Metal 4 matmul schedules neighboring row/column tiles in
 * Morton order. The decoder is adapted from ccv's BSD-3-Clause NAMatMul;
 * see THIRD_PARTY_NOTICES.md. Keep it local so the ordinary Metal path stays
 * buildable on pre-Metal-4 systems. */
inline uint h3_compact_morton_even_bits(uint value) {
    value &= 0x55555555u;
    value = (value | (value >> 1)) & 0x33333333u;
    value = (value | (value >> 2)) & 0x0f0f0f0fu;
    value = (value | (value >> 4)) & 0x00ff00ffu;
    value = (value | (value >> 8)) & 0x0000ffffu;
    return value;
}

inline uint h3_lower_bits_mask(uint bits) {
    return bits ? (1u << bits) - 1u : 0u;
}

inline uint2 h3_morton_decode_rectangular(uint code, uint x_bits,
                                          uint y_bits) {
    uint paired_bits = min(x_bits, y_bits);
    uint paired_code = code & h3_lower_bits_mask(paired_bits * 2);
    uint2 tile = uint2(h3_compact_morton_even_bits(paired_code),
                       h3_compact_morton_even_bits(paired_code >> 1));
    uint tail = code >> (paired_bits * 2);
    if (x_bits > paired_bits) {
        uint extra = x_bits - paired_bits;
        tile.x |= (tail & h3_lower_bits_mask(extra)) << paired_bits;
        tail >>= extra;
    }
    if (y_bits > paired_bits) tile.y |= tail << paired_bits;
    return tile;
}

/* Compact four-column Morton blocks. Full 4x4 row blocks use a true Morton
 * code; the final 1-3 row strip is packed without launching empty groups. */
inline uint2 h3_morton_decode_compact4(uint code, uint row_tiles) {
    uint groups_per_column_block = row_tiles * 4;
    uint column_block = code / groups_per_column_block;
    uint local = code - column_block * groups_per_column_block;
    uint full_rows = row_tiles & ~3u;
    uint full_groups = full_rows * 4;
    if (local < full_groups) {
        uint row_block = local >> 4;
        uint2 tile = uint2(h3_compact_morton_even_bits(local & 15u),
                           h3_compact_morton_even_bits((local & 15u) >> 1));
        return uint2(row_block * 4 + tile.x,
                     column_block * 4 + tile.y);
    }
    uint tail_rows = row_tiles - full_rows;
    uint tail = local - full_groups;
    return uint2(full_rows + tail % tail_rows,
                 column_block * 4 + tail / tail_rows);
}

/* Exact compact Morton walk for a final 1-3 column strip as well. */
inline uint2 h3_morton_decode_compact(uint code, uint row_tiles,
                                      uint column_tiles) {
    uint full_columns = column_tiles & ~3u;
    uint full_groups = row_tiles * full_columns;
    if (code < full_groups)
        return h3_morton_decode_compact4(code, row_tiles);
    uint tail_columns = column_tiles - full_columns;
    uint tail = code - full_groups;
    return uint2(tail / tail_columns,
                 full_columns + tail % tail_columns);
}

/*
 * M5 Metal 4/TensorOps path for the large H3 matrices.  This follows the
 * retained direct-RHS design in ds4.c: the contiguous dimension comes first
 * in Metal tensor extents, checkpoint weights are transposed logically rather
 * than copied, and TensorOps handles the final partial row tile.  Native
 * bfloat inputs avoid both a format conversion and a duplicate weight arena.
 */
kernel void h3_linear_bf16_nax_r128(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        output,
        dextents<int32_t, 2>((int)args.output_dim, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * 128);
    auto mw = w.slice(0, (int)group.y * 64);
    auto my = y.slice((int)group.y * 64, (int)group.x * 128);
    matmul2d<matmul2d_descriptor(128, 64, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

kernel void h3_linear_bf16_nax_r128_morton(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint code [[threadgroup_position_in_grid]]) {
    uint row_tiles = (args.rows + 127) / 128;
    uint column_tiles = (args.output_dim + 63) / 64;
    uint row_bits = row_tiles <= 1 ? 0 : 32 - clz(row_tiles - 1);
    uint column_bits = column_tiles <= 1 ? 0 : 32 - clz(column_tiles - 1);
    uint2 group = h3_morton_decode_rectangular(
        code, row_bits, column_bits);
    if (group.x >= row_tiles || group.y >= column_tiles) return;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        output,
        dextents<int32_t, 2>((int)args.output_dim, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * 128);
    auto mw = w.slice(0, (int)group.y * 64);
    auto my = y.slice((int)group.y * 64, (int)group.x * 128);
    matmul2d<matmul2d_descriptor(128, 64, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

kernel void h3_linear_bf16_nax_r128_morton4(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint code [[threadgroup_position_in_grid]]) {
    uint row_tiles = (args.rows + 127) / 128;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        output,
        dextents<int32_t, 2>((int)args.output_dim, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * 128);
    auto mw = w.slice(0, (int)group.y * 64);
    auto my = y.slice((int)group.y * 64, (int)group.x * 128);
    matmul2d<matmul2d_descriptor(128, 64, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

struct h3_qkv_project_rope_args {
    uint rows;
    uint input_dim;
    uint heads;
    uint head_dim;
    uint rope_half;
    uint head_major;
    float epsilon;
};

/* Preserve the successful direct 128x64 TensorOps matmul, but route each
 * grouped checkpoint tile directly to its Q, K, or V destination. The six
 * 64-column tiles of every head align exactly with Q0/Q1/K0/K1/V0/V1. */
kernel void h3_qkv_project_split_bf16_nax_r128_morton4(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *query [[buffer(2)]],
                           device bfloat *key [[buffer(3)]],
                           device bfloat *value [[buffer(4)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    constexpr int HEAD_DIM = 128;
    constexpr int TILES_PER_HEAD = 6;
    uint row_tiles = (args.rows + ROW_TILE - 1) / ROW_TILE;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    uint head = group.y / TILES_PER_HEAD;
    uint head_tile = group.y - head * TILES_PER_HEAD;
    uint stream = head_tile >> 1;
    uint tile_half = head_tile & 1;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    if (args.head_major) destination += head * args.rows * HEAD_DIM;
    int output_width = args.head_major ? HEAD_DIM :
        (int)args.heads * HEAD_DIM;
    int output_column = (args.head_major ? 0 : (int)head * HEAD_DIM) +
        (int)tile_half * COLUMN_TILE;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * HEAD_DIM * 3));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        destination, dextents<int32_t, 2>(output_width, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw = w.slice(0, (int)group.y * COLUMN_TILE);
    auto my = y.slice(output_column, (int)group.x * ROW_TILE);
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

/* Q and K already have the requested attention layout. Cache both 128-wide
 * heads, retain the oracle's lane-zero scalar RMS order, and overwrite them
 * with the rounded normalized/RoPE result. V needs no second pass. */
kernel void h3_qk_rope_bf16_nax_inplace(
                           device bfloat *query [[buffer(0)]],
                           device bfloat *key [[buffer(1)]],
                           device bfloat *q_weight [[buffer(2)]],
                           device bfloat *k_weight [[buffer(3)]],
                           device bfloat *rope_cos [[buffer(4)]],
                           device bfloat *rope_sin [[buffer(5)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(6)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HEAD_DIM = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.rows) return;
    uint base = args.head_major ?
        (head * args.rows + row) * HEAD_DIM :
        (row * args.heads + head) * HEAD_DIM;
    threadgroup bfloat q_values[HEADS_PER_GROUP * HEAD_DIM];
    threadgroup bfloat k_values[HEADS_PER_GROUP * HEAD_DIM];
    uint cache_base = simdgroup * HEAD_DIM;
    for (uint dimension = lane; dimension < HEAD_DIM; dimension += 32) {
        q_values[cache_base + dimension] = query[base + dimension];
        k_values[cache_base + dimension] = key[base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint dimension = 0; dimension < HEAD_DIM; dimension++) {
            float q_element = (float)q_values[cache_base + dimension];
            float k_element = (float)k_values[cache_base + dimension];
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < HEAD_DIM; dimension += 32) {
        float q0 = (float)q_values[cache_base + dimension] *
                   q_inverse[simdgroup] * (float)q_weight[dimension];
        float k0 = (float)k_values[cache_base + dimension] *
                   k_inverse[simdgroup] * (float)k_weight[dimension];
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = (float)q_values[cache_base + pair] *
                       q_inverse[simdgroup] * (float)q_weight[pair];
            float k1 = (float)k_values[cache_base + pair] *
                       k_inverse[simdgroup] * (float)k_weight[pair];
            float c = (float)rope_cos[row * args.rope_half + dimension];
            float s = (float)rope_sin[row * args.rope_half + dimension];
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = (float)q_values[cache_base + pair] *
                       q_inverse[simdgroup] * (float)q_weight[pair];
            float k1 = (float)k_values[cache_base + pair] *
                       k_inverse[simdgroup] * (float)k_weight[pair];
            float c = (float)rope_cos[row * args.rope_half + pair];
            float s = (float)rope_sin[row * args.rope_half + pair];
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        query[base + dimension] = (bfloat)q0;
        key[base + dimension] = (bfloat)k0;
    }
}

/* Pair the two FC1 halves while the TensorOps accumulators are still local.
 * Only the post-SwiGLU [rows, hidden_dim] tensor reaches device memory. */
kernel void h3_fc1_swiglu_bf16_nax_r128(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           constant linear_args &args [[buffer(3)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            float gate = (float)gate_tile[index];
            float up = (float)up_tile[index];
            float activated = gate / (1.0f + exp(-gate)) * up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

/* VAE-specific FC1 + bias + SwiGLU. This avoids the unusually expensive
 * MPSGraph encode for the 2048 -> 16384 projection and never materializes FC1. */
inline void h3_video_vae_fc1_swiglu_body(
                           device bfloat *input,
                           device bfloat *weight,
                           device bfloat *bias,
                           device bfloat *output,
                           constant linear_args &args,
                           threadgroup bfloat *tiles,
                           uint2 group, ushort tid) {
    constexpr int ROW_TILE = 64;
    constexpr int COLUMN_TILE = 128;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            /* Match the old BF16 linear -> BF16 SwiGLU boundary. */
            bfloat gate = (bfloat)((float)gate_tile[index] +
                                   (float)bias[column]);
            bfloat up = (bfloat)((float)up_tile[index] +
                                 (float)bias[args.output_dim + column]);
            float activated = (float)gate /
                (1.0f + exp(-(float)gate)) * (float)up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

kernel void h3_video_vae_fc1_swiglu_bf16_nax_r128(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *bias [[buffer(2)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    h3_video_vae_fc1_swiglu_body(input, weight, bias, output, args, tiles,
                                 group, tid);
}

kernel void h3_video_vae_fc1_swiglu_bf16_nax_r128_morton4(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *bias [[buffer(2)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    uint row_tiles = (args.rows + 63) / 64;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    h3_video_vae_fc1_swiglu_body(input, weight, bias, output, args, tiles,
                                 group, tid);
}

/* VAE FC2/attention-output projection with bias and scaled residual fused into
 * the epilogue. The BF16 branch tensor is never materialized in device memory. */
inline void h3_video_vae_linear_residual_body(
                           device bfloat *input,
                           device bfloat *weight,
                           device bfloat *bias,
                           device bfloat *residual,
                           device bfloat *scale,
                           device bfloat *output,
                           constant linear_args &args,
                           threadgroup bfloat *tile,
                           uint2 group, ushort tid) {
    constexpr int ROW_TILE = 64;
    constexpr int COLUMN_TILE = 128;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw = w.slice(0, (int)group.y * COLUMN_TILE);
    auto tg = tensor(tile, dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw, accum);
        accum.store(tg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            bfloat branch = (bfloat)((float)tile[index] +
                                     (float)bias[column]);
            uint out_index = row * args.output_dim + column;
            float value = (float)residual[out_index] +
                (float)branch * (float)scale[column];
            output[out_index] = (bfloat)value;
        }
    }
}

kernel void h3_video_vae_linear_residual_bf16_nax_r128(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *bias [[buffer(2)]],
                           device bfloat *residual [[buffer(3)]],
                           device bfloat *scale [[buffer(4)]],
                           device bfloat *output [[buffer(5)]],
                           constant linear_args &args [[buffer(6)]],
                           threadgroup bfloat *tile [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    h3_video_vae_linear_residual_body(input, weight, bias, residual, scale,
                                      output, args, tile, group, tid);
}

kernel void h3_video_vae_linear_residual_bf16_nax_r128_morton4(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *bias [[buffer(2)]],
                           device bfloat *residual [[buffer(3)]],
                           device bfloat *scale [[buffer(4)]],
                           device bfloat *output [[buffer(5)]],
                           constant linear_args &args [[buffer(6)]],
                           threadgroup bfloat *tile [[threadgroup(0)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    uint row_tiles = (args.rows + 63) / 64;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    h3_video_vae_linear_residual_body(input, weight, bias, residual, scale,
                                      output, args, tile, group, tid);
}

kernel void h3_fc1_swiglu_bf16_nax_r128_morton(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           constant linear_args &args [[buffer(3)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    uint row_tiles = (args.rows + ROW_TILE - 1) / ROW_TILE;
    uint column_tiles = (args.output_dim + COLUMN_TILE - 1) / COLUMN_TILE;
    uint row_bits = row_tiles <= 1 ? 0 : 32 - clz(row_tiles - 1);
    uint column_bits = column_tiles <= 1 ? 0 : 32 - clz(column_tiles - 1);
    uint2 group = h3_morton_decode_rectangular(
        code, row_bits, column_bits);
    if (group.x >= row_tiles || group.y >= column_tiles) return;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            float gate = (float)gate_tile[index];
            float up = (float)up_tile[index];
            float activated = gate / (1.0f + exp(-gate)) * up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

kernel void h3_fc1_swiglu_bf16_nax_r128_morton4(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           constant linear_args &args [[buffer(3)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    uint row_tiles = (args.rows + ROW_TILE - 1) / ROW_TILE;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            float gate = (float)gate_tile[index];
            float up = (float)up_tile[index];
            float activated = gate / (1.0f + exp(-gate)) * up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

/* Eight independent normalized block-128 Hadamard transforms. Each thread owns
 * one block and two butterfly pairs per stage, so the 1024-value group needs
 * only seven threadgroup barriers. */
inline void h3_hadamard128_x8(threadgroup float *tile, uint tid) {
    const uint block = tid % 8;
    const uint pair0 = tid / 8;
    const uint base = block * 128;
    for (uint stride = 1; stride < 128; stride <<= 1) {
        for (uint pair = pair0; pair < 64; pair += 32) {
            const uint i = (pair / stride) * (2 * stride) +
                           (pair & (stride - 1));
            const uint j = i + stride;
            const float a = tile[base + i];
            const float b = tile[base + j];
            tile[base + i] = a + b;
            tile[base + j] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void h3_hadamard_rotate_bf16_blocks128(
                           device bfloat *weight [[buffer(0)]],
                           constant linear_args &args [[buffer(1)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
    if (row >= args.rows || args.input_dim % 1024 != 0) return;
    threadgroup float tile[1024];
    const uint groups = args.input_dim / 1024;
    const float inverse = rsqrt(128.0f);
    for (uint group = 0; group < groups; group++) {
        const uint start = row * args.input_dim + group * 1024;
        for (uint index = tid; index < 1024; index += 256)
            tile[index] = float(weight[start + index]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h3_hadamard128_x8(tile, tid);
        for (uint index = tid; index < 1024; index += 256)
            weight[start + index] = bfloat(tile[index] * inverse);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void h3_hadamard_many128(threadgroup float *tile, uint blocks,
                                uint tid) {
    const uint pairs = blocks * 64;
    for (uint stride = 1; stride < 128; stride <<= 1) {
        for (uint linear = tid; linear < pairs; linear += 256) {
            const uint block = linear / 64;
            const uint pair = linear % 64;
            const uint i = (pair / stride) * (2 * stride) +
                           (pair & (stride - 1));
            const uint j = i + stride;
            const uint base = block * 128;
            const float a = tile[base + i];
            const float b = tile[base + j];
            tile[base + i] = a + b;
            tile[base + j] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void h3_hadamard_rotate_bf16_qkv(
                           device bfloat *weight [[buffer(0)]],
                           constant linear_args &args [[buffer(1)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
    if (row >= args.rows || args.input_dim != 5376) return;
    threadgroup float tile[5376];
    const uint start = row * args.input_dim;
    for (uint index = tid; index < args.input_dim; index += 256)
        tile[index] = float(weight[start + index]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h3_hadamard_many128(tile, 42, tid);
    const float inverse = rsqrt(128.0f);
    for (uint index = tid; index < args.input_dim; index += 256)
        weight[start + index] = bfloat(tile[index] * inverse);
}

kernel void h3_quantize_bf16_int8_rows_hadamard_qkv(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_quant_args &args [[buffer(3)]],
                           uint tid [[thread_position_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    if (row >= args.rows) {
        device char4 *output4 = reinterpret_cast<device char4 *>(output);
        const uint vectors = args.columns / 4;
        for (uint vector = tid; vector < vectors; vector += 256)
            output4[row * vectors + vector] = char4(0);
        if (tid == 0) scales[row] = 1.0f / 127.0f;
        return;
    }
    threadgroup float tile[5376];
    threadgroup float scratch[8];
    const uint start = row * args.columns;
    for (uint index = tid; index < args.columns; index += 256)
        tile[index] = float(input[start + index]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h3_hadamard_many128(tile, 42, tid);
    const float inverse = rsqrt(128.0f);
    float local_max = 0.0f;
    for (uint index = tid; index < args.columns; index += 256)
        local_max = max(local_max, fabs(tile[index] * inverse));
    const float max_abs = h3_int8_reduce_max(
        local_max, scratch, simdgroup, lane);
    const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    const float quant_inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0) scales[row] = scale;
    device char4 *output4 = reinterpret_cast<device char4 *>(output);
    const uint vectors = args.columns / 4;
    for (uint vector = tid; vector < vectors; vector += 256) {
        const uint index = vector * 4;
        const int4 value = int4(rint(float4(
            tile[index], tile[index + 1], tile[index + 2], tile[index + 3]) *
            (quant_inverse * inverse)));
        output4[start / 4 + vector] =
            char4(clamp(value, int4(-127), int4(127)));
    }
}

/* Draw Things/ccv-style dynamic symmetric row quantization. Weight rows are
 * checkpoint output channels; activation rows include zero-padded M tails so
 * the int8 matmuls can keep a fully static 128x128x128 descriptor. */
kernel void h3_quantize_bf16_int8_rows(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint base = row * args.columns;
    if (row >= args.rows) {
        if ((args.columns & 3u) == 0) {
            device char4 *output4 =
                reinterpret_cast<device char4 *>(output);
            uint vector_base = row * (args.columns / 4);
            for (uint column = tid; column < args.columns / 4;
                 column += 256)
                output4[vector_base + column] = char4(0);
        } else {
            for (uint column = tid; column < args.columns; column += 256)
                output[base + column] = 0;
        }
        if (tid == 0) scales[row] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    float local_max = 0.0f;
    if ((args.columns & 3u) == 0) {
        device const bfloat4 *input4 =
            reinterpret_cast<device const bfloat4 *>(input);
        uint vectors_per_row = args.columns / 4;
        uint vector_base = row * vectors_per_row;
        for (uint column = tid; column < vectors_per_row; column += 256) {
            float4 value = float4(input4[vector_base + column]);
            local_max = max(local_max,
                max(max(fabs(value.x), fabs(value.y)),
                    max(fabs(value.z), fabs(value.w))));
        }
    } else {
        for (uint column = tid; column < args.columns; column += 256)
            local_max = max(local_max, fabs((float)input[base + column]));
    }
    float max_abs = h3_int8_reduce_max(
        local_max, scratch, simdgroup, lane);
    float clipped_max = max_abs * args.clip;
    float scale = clipped_max > 0.0f ? clipped_max / 127.0f : 1.0f / 127.0f;
    float inverse = clipped_max > 0.0f ? 127.0f / clipped_max : 127.0f;
    if (tid == 0) scales[row] = scale;
    if ((args.columns & 3u) == 0) {
        device const bfloat4 *input4 =
            reinterpret_cast<device const bfloat4 *>(input);
        device char4 *output4 =
            reinterpret_cast<device char4 *>(output);
        uint vectors_per_row = args.columns / 4;
        uint vector_base = row * vectors_per_row;
        for (uint column = tid; column < vectors_per_row; column += 256) {
            int4 quantized = int4(rint(
                float4(input4[vector_base + column]) * inverse));
            output4[vector_base + column] =
                char4(clamp(quantized, int4(-127), int4(127)));
        }
    } else {
        for (uint column = tid; column < args.columns; column += 256) {
            int quantized = (int)rint((float)input[base + column] * inverse);
            output[base + column] =
                (int8_t)clamp(quantized, -127, 127);
        }
    }
}

/* Retained only for crossed kernel measurements against the vec4 path. */
kernel void h3_quantize_bf16_int8_rows_scalar(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += 256)
            output[base + column] = 0;
        if (tid == 0) scales[row] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    float local_max = 0.0f;
    for (uint column = tid; column < args.columns; column += 256)
        local_max = max(local_max, fabs((float)input[base + column]));
    float max_abs = h3_int8_reduce_max(
        local_max, scratch, simdgroup, lane);
    float clipped_max = max_abs * args.clip;
    float scale = clipped_max > 0.0f ? clipped_max / 127.0f : 1.0f / 127.0f;
    float inverse = clipped_max > 0.0f ? 127.0f / clipped_max : 127.0f;
    if (tid == 0) scales[row] = scale;
    for (uint column = tid; column < args.columns; column += 256) {
        int quantized = (int)rint((float)input[base + column] * inverse);
        output[base + column] = (int8_t)clamp(quantized, -127, 127);
    }
}

/* Convert SDPA's head-major source directly to the row-major int8 layout used
 * by the projection. The gather replaces the removed BF16 transpose while
 * preserving fully coalesced int8 stores and the proven projection kernel. */
kernel void h3_quantize_bf16_int8_head_major_to_rows_cached(
                           device const bfloat4 *input [[buffer(0)]],
                           device char4 *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_head_major_quant_args &args
                               [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    constexpr uint THREADS = 256;
    constexpr uint VECTORS = 7;
    constexpr uint VECTORS_PER_HEAD = 32;
    constexpr uint VECTORS_PER_ROW = 56 * VECTORS_PER_HEAD;
    if (row >= args.rows) {
        for (uint slot = 0; slot < VECTORS; slot++) {
            uint linear = tid + slot * THREADS;
            output[row * VECTORS_PER_ROW + linear] = char4(0);
        }
        if (tid == 0) scales[row] = 1.0f;
        return;
    }
    thread bfloat4 values[VECTORS];
    threadgroup float scratch[8];
    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < VECTORS; slot++) {
        uint linear = tid + slot * THREADS;
        uint head = linear >> 5;
        uint vector = linear & (VECTORS_PER_HEAD - 1);
        bfloat4 value = input[
            (head * args.rows + row) * VECTORS_PER_HEAD + vector];
        values[slot] = value;
        float4 f = float4(value);
        local_max = max(local_max,
            max(max(fabs(f.x), fabs(f.y)), max(fabs(f.z), fabs(f.w))));
    }
    float max_abs = h3_int8_reduce_max(
        local_max, scratch, simdgroup, lane);
    float clipped_max = max_abs * args.clip;
    float scale = clipped_max > 0.0f ? clipped_max / 127.0f : 1.0f / 127.0f;
    float inverse = clipped_max > 0.0f ? 127.0f / clipped_max : 127.0f;
    if (tid == 0) scales[row] = scale;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < VECTORS; slot++) {
        uint linear = tid + slot * THREADS;
        int4 quantized = int4(rint(float4(values[slot]) * inverse));
        output[row * VECTORS_PER_ROW + linear] =
            char4(clamp(quantized, int4(-127), int4(127)));
    }
}

kernel void h3_quantize_bf16_int8_groups(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint vectors_per_row = args.columns / 4;
    uint vectors_per_group = args.group_size / 4;
    uint vector_base = row * vectors_per_row;
    device const bfloat4 *input4 =
        reinterpret_cast<device const bfloat4 *>(input);
    device char4 *output4 = reinterpret_cast<device char4 *>(output);
    if (row >= args.rows) {
        for (uint column = tid; column < vectors_per_row; column += 256)
            output4[vector_base + column] = char4(0);
        for (uint group = tid; group < args.groups; group += 256)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    for (uint group = 0; group < args.groups; group++) {
        uint start = vector_base + group * vectors_per_group;
        float local_max = 0.0f;
        for (uint local = tid; local < vectors_per_group; local += 256) {
            float4 value = float4(input4[start + local]);
            local_max = max(local_max,
                max(max(fabs(value.x), fabs(value.y)),
                    max(fabs(value.z), fabs(value.w))));
        }
        float max_abs = h3_int8_reduce_max(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        for (uint local = tid; local < vectors_per_group; local += 256) {
            int4 quantized = int4(rint(float4(input4[start + local]) *
                                       inverse));
            output4[start + local] =
                char4(clamp(quantized, int4(-127), int4(127)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void h3_quantize_bf16_int8_groups_hadamard128(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_position_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    const uint vectors_per_row = args.columns / 4;
    const uint vectors_per_group = args.group_size / 4;
    const uint vector_base = row * vectors_per_row;
    device const bfloat4 *input4 =
        reinterpret_cast<device const bfloat4 *>(input);
    device char4 *output4 = reinterpret_cast<device char4 *>(output);
    if (row >= args.rows) {
        for (uint column = tid; column < vectors_per_row; column += 256)
            output4[vector_base + column] = char4(0);
        for (uint group = tid; group < args.groups; group += 256)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float tile[1024];
    threadgroup float scratch[8];
    const float inverse = rsqrt(128.0f);
    for (uint group = 0; group < args.groups; group++) {
        const uint start = vector_base + group * vectors_per_group;
        const float4 value = float4(input4[start + tid]);
        tile[tid * 4] = value.x * inverse;
        tile[tid * 4 + 1] = value.y * inverse;
        tile[tid * 4 + 2] = value.z * inverse;
        tile[tid * 4 + 3] = value.w * inverse;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h3_hadamard128_x8(tile, tid);
        float local_max = max(max(fabs(tile[tid * 4]), fabs(tile[tid * 4 + 1])),
                              max(fabs(tile[tid * 4 + 2]), fabs(tile[tid * 4 + 3])));
        const float max_abs = h3_int8_reduce_max(
            local_max, scratch, simdgroup, lane);
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        const float quant_inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        const int4 quantized = int4(rint(float4(
            tile[tid * 4], tile[tid * 4 + 1],
            tile[tid * 4 + 2], tile[tid * 4 + 3]) * quant_inverse));
        output4[start + tid] = char4(clamp(quantized, int4(-127), int4(127)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Retained only for crossed kernel measurements against the vec4 path. */
kernel void h3_quantize_bf16_int8_groups_scalar(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint row_base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += 256)
            output[row_base + column] = 0;
        for (uint group = tid; group < args.groups; group += 256)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    for (uint group = 0; group < args.groups; group++) {
        uint start = group * args.group_size;
        float local_max = 0.0f;
        for (uint local = tid; local < args.group_size; local += 256)
            local_max = max(local_max,
                fabs((float)input[row_base + start + local]));
        float max_abs = h3_int8_reduce_max(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        for (uint local = tid; local < args.group_size; local += 256) {
            int quantized = (int)rint(
                (float)input[row_base + start + local] * inverse);
            output[row_base + start + local] =
                (int8_t)clamp(quantized, -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float h3_int8_reduce_max4(float value, threadgroup float *scratch,
                                 ushort simdgroup, ushort lane) {
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    if (lane == 0) scratch[simdgroup] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        value = lane < 4 ? scratch[lane] : 0.0f;
        value = max(value, simd_shuffle_xor(value, 16));
        value = max(value, simd_shuffle_xor(value, 8));
        value = max(value, simd_shuffle_xor(value, 4));
        value = max(value, simd_shuffle_xor(value, 2));
        value = max(value, simd_shuffle_xor(value, 1));
        if (lane == 0) scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

/* Exact 128-thread form of the selected scalar grouped quantizer. */
kernel void h3_quantize_bf16_int8_groups_scalar128(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    constexpr uint THREADS = 128;
    uint row_base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += THREADS)
            output[row_base + column] = 0;
        for (uint group = tid; group < args.groups; group += THREADS)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[4];
    for (uint group = 0; group < args.groups; group++) {
        uint start = group * args.group_size;
        float local_max = 0.0f;
        for (uint local = tid; local < args.group_size; local += THREADS)
            local_max = max(local_max,
                fabs((float)input[row_base + start + local]));
        float max_abs = h3_int8_reduce_max4(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        for (uint local = tid; local < args.group_size; local += THREADS) {
            int quantized = (int)rint(
                (float)input[row_base + start + local] * inverse);
            output[row_base + start + local] =
                (int8_t)clamp(quantized, -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* The selected 1,024-wide grouped quantizer assigns exactly eight values to
 * each of 128 threads. Keep them private across max reduction and emission so
 * the quantization pass does not reread the BF16 activation row. */
kernel void h3_quantize_bf16_int8_groups_scalar128_cached(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    constexpr uint THREADS = 128;
    constexpr uint VALUES = 8;
    uint row_base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += THREADS)
            output[row_base + column] = 0;
        for (uint group = tid; group < args.groups; group += THREADS)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[4];
    for (uint group = 0; group < args.groups; group++) {
        uint start = group * args.group_size;
        thread bfloat values[VALUES];
        float local_max = 0.0f;
        #pragma clang loop unroll(full)
        for (uint slot = 0; slot < VALUES; slot++) {
            uint local = tid + slot * THREADS;
            bfloat value = input[row_base + start + local];
            values[slot] = value;
            local_max = max(local_max, fabs((float)value));
        }
        float max_abs = h3_int8_reduce_max4(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        #pragma clang loop unroll(full)
        for (uint slot = 0; slot < VALUES; slot++) {
            uint local = tid + slot * THREADS;
            int quantized = (int)rint((float)values[slot] * inverse);
            output[row_base + start + local] =
                (int8_t)clamp(quantized, -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Int8 H3 QKV projection. Checkpoint columns are grouped as
 * [head, q/k/v, dimension], so each 128-column TensorOps tile writes one
 * complete stream/head directly in head-major SDPA layout. */
kernel void h3_qkv_project_split_int8_nax_r128_morton4(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *query [[buffer(4)]],
                           device bfloat *key [[buffer(5)]],
                           device bfloat *value [[buffer(6)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(7)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    constexpr uint STREAMS = 3;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.heads * STREAMS;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint checkpoint_column = group.y * TILE;
    uint head = group.y / STREAMS;
    uint stream = group.y - head * STREAMS;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    destination += head * args.rows * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * (int)TILE * 3));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
    auto first_b = w.slice<TILE, TILE>(0, (int)checkpoint_column);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += TILE) {
        auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
        auto b = w.slice<TILE, TILE>((int)k, (int)checkpoint_column);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = (uint)index[0];
        if (row < args.rows)
            destination[row * TILE + column] =
                (bfloat)((float)accum[element] * input_scales[row] *
                         weight_scales[checkpoint_column + column]);
    }
}

/* Keep each projected Q/K 128x128 tile resident in its owning threadgroup.
 * After the TensorOps epilogue has rounded to BF16, one thread computes each
 * row's exact scalar RMS order; all threads then normalize and apply RoPE in
 * disjoint dimension pairs. The temporary device tile is the final head-major
 * output itself, so this adds only 512 bytes of threadgroup storage and removes
 * the separate per-row/per-four-head Q/K kernel dispatch. */
template<uint K_TILE>
kernel void h3_qkv_project_split_int8_rope_nax_r128_morton4_impl(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *query [[buffer(4)]],
                           device bfloat *key [[buffer(5)]],
                           device bfloat *value [[buffer(6)]],
                           device const bfloat *q_weight [[buffer(7)]],
                           device const bfloat *k_weight [[buffer(8)]],
                           device const bfloat *rope_cos [[buffer(9)]],
                           device const bfloat *rope_sin [[buffer(10)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(11)]],
                           uint code [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    constexpr uint STREAMS = 3;
    constexpr uint ROPE_PAIRS = 48;
    constexpr uint NORMALIZED_UNITS = ROPE_PAIRS +
        (TILE - ROPE_PAIRS * 2);
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.heads * STREAMS;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint checkpoint_column = group.y * TILE;
    uint head = group.y / STREAMS;
    uint stream = group.y - head * STREAMS;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    destination += head * args.rows * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * (int)TILE * 3));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
    auto first_b = w.slice<K_TILE, TILE>(0, (int)checkpoint_column);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += K_TILE) {
        auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
        auto b = w.slice<K_TILE, TILE>((int)k, (int)checkpoint_column);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = (uint)index[0];
        if (row < args.rows)
            destination[row * TILE + column] =
                (bfloat)((float)accum[element] * input_scales[row] *
                         weight_scales[checkpoint_column + column]);
    }
    if (stream < 2) {
        threadgroup float inverse[TILE];
        threadgroup_barrier(mem_flags::mem_device);
        uint row = row_start + tid;
        if (tid < TILE && row < args.rows) {
            float sum = 0.0f;
            if (args.head_major & 2u) {
                device const bfloat4 *destination4 =
                    reinterpret_cast<device const bfloat4 *>(destination);
                uint vector_base = row * (TILE / 4);
                for (uint vector = 0; vector < TILE / 4; vector++) {
                    float4 elements = float4(destination4[vector_base + vector]);
                    sum = fma(elements.x, elements.x, sum);
                    sum = fma(elements.y, elements.y, sum);
                    sum = fma(elements.z, elements.z, sum);
                    sum = fma(elements.w, elements.w, sum);
                }
            } else {
                for (uint dimension = 0; dimension < TILE; dimension++) {
                    float element =
                        (float)destination[row * TILE + dimension];
                    sum = fma(element, element, sum);
                }
            }
            inverse[tid] = rsqrt(sum / float(TILE) + args.epsilon);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const bfloat *norm_weight = stream == 0 ? q_weight : k_weight;
        if (args.head_major & 4u) {
            constexpr uint PACKED_UNITS = NORMALIZED_UNITS / 4;
            device ushort4 *destination4 =
                reinterpret_cast<device ushort4 *>(destination);
            device const ushort4 *norm_weight4 =
                reinterpret_cast<device const ushort4 *>(norm_weight);
            device const ushort4 *rope_cos4 =
                reinterpret_cast<device const ushort4 *>(rope_cos);
            device const ushort4 *rope_sin4 =
                reinterpret_cast<device const ushort4 *>(rope_sin);
            for (uint unit = tid; unit < TILE * PACKED_UNITS; unit += 256) {
                uint local_row = unit / PACKED_UNITS;
                uint part = unit - local_row * PACKED_UNITS;
                uint global_row = row_start + local_row;
                if (global_row >= args.rows) continue;
                uint base4 = global_row * (TILE / 4);
                float inv = inverse[local_row];
                if (part < ROPE_PAIRS / 4) {
                    uint upper = part + ROPE_PAIRS / 4;
                    ushort4 lower_bits = destination4[base4 + part];
                    ushort4 upper_bits = destination4[base4 + upper];
                    ushort4 lower_norm = norm_weight4[part];
                    ushort4 upper_norm = norm_weight4[upper];
                    float4 lower_value = h3_bf16x4_to_f32(lower_bits) * inv *
                        h3_bf16x4_to_f32(lower_norm);
                    float4 upper_value = h3_bf16x4_to_f32(upper_bits) * inv *
                        h3_bf16x4_to_f32(upper_norm);
                    uint rope_base = global_row * (args.rope_half / 4);
                    ushort4 cosine_bits = rope_cos4[rope_base + part];
                    ushort4 sine_bits = rope_sin4[rope_base + part];
                    float4 cosine = h3_bf16x4_to_f32(cosine_bits);
                    float4 sine = h3_bf16x4_to_f32(sine_bits);
                    float4 lower_output = lower_value * cosine -
                        upper_value * sine;
                    float4 upper_output = upper_value * cosine +
                        lower_value * sine;
                    destination4[base4 + part] =
                        h3_f32x4_to_bf16(lower_output);
                    destination4[base4 + upper] =
                        h3_f32x4_to_bf16(upper_output);
                } else {
                    uint dimension = part + ROPE_PAIRS / 4;
                    ushort4 value_bits = destination4[base4 + dimension];
                    ushort4 norm_bits = norm_weight4[dimension];
                    destination4[base4 + dimension] = h3_f32x4_to_bf16(
                        h3_bf16x4_to_f32(value_bits) * inv *
                        h3_bf16x4_to_f32(norm_bits));
                }
            }
        } else for (uint unit = tid; unit < TILE * NORMALIZED_UNITS;
                    unit += 256) {
            uint local_row = unit / NORMALIZED_UNITS;
            uint part = unit - local_row * NORMALIZED_UNITS;
            uint global_row = row_start + local_row;
            if (global_row >= args.rows) continue;
            uint base = global_row * TILE;
            float inv = inverse[local_row];
            if (part < ROPE_PAIRS) {
                uint upper = part + ROPE_PAIRS;
                float lower_value = (float)destination[base + part] * inv *
                                    (float)norm_weight[part];
                float upper_value = (float)destination[base + upper] * inv *
                                    (float)norm_weight[upper];
                float c = (float)rope_cos[
                    global_row * args.rope_half + part];
                float s = (float)rope_sin[
                    global_row * args.rope_half + part];
                destination[base + part] =
                    (bfloat)(lower_value * c - upper_value * s);
                destination[base + upper] =
                    (bfloat)(upper_value * c + lower_value * s);
            } else {
                uint dimension = part + ROPE_PAIRS;
                destination[base + dimension] = (bfloat)(
                    (float)destination[base + dimension] * inv *
                    (float)norm_weight[dimension]);
            }
        }
    }
}

typedef decltype(h3_qkv_project_split_int8_rope_nax_r128_morton4_impl<128>)
    h3_qkv_project_split_int8_rope_nax_r128_morton4_t;
template [[host_name("h3_qkv_project_split_int8_rope_nax_r128_morton4")]]
kernel h3_qkv_project_split_int8_rope_nax_r128_morton4_t
    h3_qkv_project_split_int8_rope_nax_r128_morton4_impl<128>;
template [[host_name("h3_qkv_project_split_int8_rope_nax_r128_k5376_morton4")]]
kernel h3_qkv_project_split_int8_rope_nax_r128_morton4_t
    h3_qkv_project_split_int8_rope_nax_r128_morton4_impl<5376>;

/* QKV variant that caches the row and checkpoint-column scale vectors. After
 * every cooperative fragment has consumed the scales, the first half is
 * recycled for inverse RMS and the second half for Q/K normalization weights. */
template<uint K_TILE>
kernel void h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_impl(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *query [[buffer(4)]],
                           device bfloat *key [[buffer(5)]],
                           device bfloat *value [[buffer(6)]],
                           device const bfloat *q_weight [[buffer(7)]],
                           device const bfloat *k_weight [[buffer(8)]],
                           device const bfloat *rope_cos [[buffer(9)]],
                           device const bfloat *rope_sin [[buffer(10)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(11)]],
                           uint code [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    constexpr uint STREAMS = 3;
    constexpr uint ROPE_PAIRS = 48;
    constexpr uint NORMALIZED_UNITS = ROPE_PAIRS +
        (TILE - ROPE_PAIRS * 2);
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.heads * STREAMS;
    uint2 group = h3_morton_decode_compact(code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint checkpoint_column = group.y * TILE;
    uint head = group.y / STREAMS;
    uint stream = group.y - head * STREAMS;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    destination += head * args.rows * TILE;
    threadgroup float scratch[TILE * 2];
    if (tid < TILE) {
        scratch[tid] = input_scales[row_start + tid];
        scratch[TILE + tid] = weight_scales[checkpoint_column + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * (int)TILE * 3));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
    auto first_b = w.slice<K_TILE, TILE>(0, (int)checkpoint_column);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += K_TILE) {
        auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
        auto b = w.slice<K_TILE, TILE>((int)k, (int)checkpoint_column);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = (uint)index[0];
        if (row < args.rows)
            destination[row * TILE + column] =
                (bfloat)((float)accum[element] * scratch[(uint)index[1]] *
                         scratch[TILE + column]);
    }
    if (stream < 2) {
        device const bfloat *norm_weight = stream == 0 ? q_weight : k_weight;
        threadgroup_barrier(mem_flags::mem_device |
                            mem_flags::mem_threadgroup);
        uint row = row_start + tid;
        if (tid < TILE) {
            scratch[TILE + tid] = (float)norm_weight[tid];
            if (row < args.rows) {
                float sum = 0.0f;
                if (args.head_major & 2u) {
                    device const bfloat4 *destination4 =
                        reinterpret_cast<device const bfloat4 *>(destination);
                    uint vector_base = row * (TILE / 4);
                    for (uint vector = 0; vector < TILE / 4; vector++) {
                        float4 elements =
                            float4(destination4[vector_base + vector]);
                        sum = fma(elements.x, elements.x, sum);
                        sum = fma(elements.y, elements.y, sum);
                        sum = fma(elements.z, elements.z, sum);
                        sum = fma(elements.w, elements.w, sum);
                    }
                } else {
                    for (uint dimension = 0; dimension < TILE; dimension++) {
                        float element =
                            (float)destination[row * TILE + dimension];
                        sum = fma(element, element, sum);
                    }
                }
                scratch[tid] = rsqrt(sum / float(TILE) + args.epsilon);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (args.head_major & 4u) {
            constexpr uint PACKED_UNITS = NORMALIZED_UNITS / 4;
            device ushort4 *destination4 =
                reinterpret_cast<device ushort4 *>(destination);
            device const ushort4 *rope_cos4 =
                reinterpret_cast<device const ushort4 *>(rope_cos);
            device const ushort4 *rope_sin4 =
                reinterpret_cast<device const ushort4 *>(rope_sin);
            threadgroup float4 *norm_weight4 =
                reinterpret_cast<threadgroup float4 *>(scratch + TILE);
            for (uint unit = tid; unit < TILE * PACKED_UNITS; unit += 256) {
                uint local_row = unit / PACKED_UNITS;
                uint part = unit - local_row * PACKED_UNITS;
                uint global_row = row_start + local_row;
                if (global_row >= args.rows) continue;
                uint base4 = global_row * (TILE / 4);
                float inv = scratch[local_row];
                if (part < ROPE_PAIRS / 4) {
                    uint upper = part + ROPE_PAIRS / 4;
                    ushort4 lower_bits = destination4[base4 + part];
                    ushort4 upper_bits = destination4[base4 + upper];
                    float4 lower_value = h3_bf16x4_to_f32(lower_bits) * inv *
                        norm_weight4[part];
                    float4 upper_value = h3_bf16x4_to_f32(upper_bits) * inv *
                        norm_weight4[upper];
                    uint rope_base = global_row * (args.rope_half / 4);
                    ushort4 cosine_bits = rope_cos4[rope_base + part];
                    ushort4 sine_bits = rope_sin4[rope_base + part];
                    float4 cosine = h3_bf16x4_to_f32(cosine_bits);
                    float4 sine = h3_bf16x4_to_f32(sine_bits);
                    float4 lower_output = lower_value * cosine -
                        upper_value * sine;
                    float4 upper_output = upper_value * cosine +
                        lower_value * sine;
                    destination4[base4 + part] =
                        h3_f32x4_to_bf16(lower_output);
                    destination4[base4 + upper] =
                        h3_f32x4_to_bf16(upper_output);
                } else {
                    uint dimension = part + ROPE_PAIRS / 4;
                    ushort4 value_bits = destination4[base4 + dimension];
                    destination4[base4 + dimension] = h3_f32x4_to_bf16(
                        h3_bf16x4_to_f32(value_bits) * inv *
                        norm_weight4[dimension]);
                }
            }
        } else for (uint unit = tid; unit < TILE * NORMALIZED_UNITS;
                    unit += 256) {
            uint local_row = unit / NORMALIZED_UNITS;
            uint part = unit - local_row * NORMALIZED_UNITS;
            uint global_row = row_start + local_row;
            if (global_row >= args.rows) continue;
            uint base = global_row * TILE;
            float inv = scratch[local_row];
            if (part < ROPE_PAIRS) {
                uint upper = part + ROPE_PAIRS;
                float lower_value = (float)destination[base + part] * inv *
                                    scratch[TILE + part];
                float upper_value = (float)destination[base + upper] * inv *
                                    scratch[TILE + upper];
                float c = (float)rope_cos[
                    global_row * args.rope_half + part];
                float s = (float)rope_sin[
                    global_row * args.rope_half + part];
                destination[base + part] =
                    (bfloat)(lower_value * c - upper_value * s);
                destination[base + upper] =
                    (bfloat)(upper_value * c + lower_value * s);
            } else {
                uint dimension = part + ROPE_PAIRS;
                destination[base + dimension] = (bfloat)(
                    (float)destination[base + dimension] * inv *
                    scratch[TILE + dimension]);
            }
        }
    }
}

typedef decltype(
    h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_impl<128>)
    h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_t;
template [[host_name(
    "h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4")]]
kernel h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_t
    h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_impl<128>;
template [[host_name(
    "h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4")]]
kernel h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_t
    h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4_impl<5376>;

/* INPUT_DIM=5376 lets Metal schedule H3's fixed FC1 K loop without unrolling
 * its 42 TensorOps slices; zero retains the generic runtime-bound fallback. */
template<uint INPUT_DIM, uint K_TILE>
kernel void h3_fc1_swiglu_int8_nax_r128_impl(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.output_dim / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    uint input_dim = INPUT_DIM ? INPUT_DIM : args.input_dim;
    constexpr bool FULL_PRODUCT = INPUT_DIM != 0 && K_TILE == INPUT_DIM;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)input_dim,
                                     (int)args.output_dim * 2));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, K_TILE, false, true, true,
        FULL_PRODUCT ? matmul2d_descriptor::mode::multiply :
                       matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    threadgroup bfloat gate_tile[TILE * TILE];
    {
        auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
        auto first_b = w.slice<K_TILE, TILE>(0, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        if constexpr (!FULL_PRODUCT) {
            #pragma clang loop unroll(full)
            for (ushort element = 0; element < accum.get_capacity(); element++)
                if (accum.is_valid_element(element)) accum[element] = 0;
        }
        if (INPUT_DIM) {
            for (uint k = 0; k < INPUT_DIM; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>((int)k, (int)column_start);
                mm.run(a, b, accum);
            }
        } else {
            for (uint k = 0; k < input_dim; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>((int)k, (int)column_start);
                mm.run(a, b, accum);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] * input_scales[row] *
                          weight_scales[column];
            gate_tile[(uint)index[1] * TILE + (uint)index[0]] =
                (bfloat)value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
        auto first_b = w.slice<K_TILE, TILE>(
            0, (int)args.output_dim + (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        if constexpr (!FULL_PRODUCT) {
            #pragma clang loop unroll(full)
            for (ushort element = 0; element < accum.get_capacity(); element++)
                if (accum.is_valid_element(element)) accum[element] = 0;
        }
        if (INPUT_DIM) {
            for (uint k = 0; k < INPUT_DIM; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>(
                    (int)k, (int)args.output_dim + (int)column_start);
                mm.run(a, b, accum);
            }
        } else {
            for (uint k = 0; k < input_dim; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>(
                    (int)k, (int)args.output_dim + (int)column_start);
                mm.run(a, b, accum);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint local = (uint)index[1] * TILE + (uint)index[0];
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            if (row >= args.rows) continue;
            float gate = (float)gate_tile[local];
            float up = (float)accum[element] * input_scales[row] *
                       weight_scales[args.output_dim + column];
            output[row * args.output_dim + column] =
                (bfloat)(gate / (1.0f + exp(-gate)) * up);
        }
    }
}

typedef decltype(h3_fc1_swiglu_int8_nax_r128_impl<0, 128>)
    h3_fc1_swiglu_int8_nax_r128_t;
template [[host_name("h3_fc1_swiglu_int8_nax_r128")]]
kernel h3_fc1_swiglu_int8_nax_r128_t
    h3_fc1_swiglu_int8_nax_r128_impl<0, 128>;
template [[host_name("h3_fc1_swiglu_int8_nax_r128_k5376")]]
kernel h3_fc1_swiglu_int8_nax_r128_t
    h3_fc1_swiglu_int8_nax_r128_impl<5376, 128>;
template [[host_name("h3_fc1_swiglu_int8_nax_r128_full_k5376")]]
kernel h3_fc1_swiglu_int8_nax_r128_t
    h3_fc1_swiglu_int8_nax_r128_impl<5376, 5376>;

/* Gate and up use the same cooperative-fragment mapping. Preserve the gate's
 * existing BF16 rounding point in thread-private storage, then consume it
 * after the up projection without a 32 KiB threadgroup tile or barrier. */
kernel void h3_fc1_swiglu_int8_local_nax_r128(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.output_dim / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim * 2));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    thread bfloat gate_values[FRAGMENT_CAPACITY];
    {
        auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
        auto first_b = w.slice<TILE, TILE>(0, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        for (uint k = 0; k < args.input_dim; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] * input_scales[row] *
                          weight_scales[column];
            gate_values[element] = (bfloat)value;
        }
    }
    {
        auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
        auto first_b = w.slice<TILE, TILE>(
            0, (int)args.output_dim + (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        for (uint k = 0; k < args.input_dim; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>(
                (int)k, (int)args.output_dim + (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            if (row >= args.rows) continue;
            float gate = (float)gate_values[element];
            float up = (float)accum[element] * input_scales[row] *
                       weight_scales[args.output_dim + column];
            output[row * args.output_dim + column] =
                (bfloat)(gate / (1.0f + exp(-gate)) * up);
        }
    }
}

kernel void h3_linear_int8_nax_r128(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.output_dim / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
    auto first_b = w.slice<TILE, TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += TILE) {
        auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
        auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * args.output_dim + column] =
                (bfloat)((float)accum[element] * input_scales[row] *
                         weight_scales[column]);
    }
}

/* One-scale FC2 path. A static full-K product lets NAX own the
 * complete 14336-wide reduction; scale loads overlap that long operation. */
kernel void h3_linear_int8_nax_r128_full_k14336(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    constexpr uint INPUT_DIM = 14336;
    constexpr uint OUTPUT_DIM = 5376;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, OUTPUT_DIM / TILE);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    threadgroup float local_input_scales[TILE];
    threadgroup float local_weight_scales[TILE];
    if (tid < TILE) {
        local_input_scales[tid] = input_scales[row_start + tid];
        local_weight_scales[tid] = weight_scales[column_start + tid];
    }
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)INPUT_DIM,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)INPUT_DIM,
                                     (int)OUTPUT_DIM));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, INPUT_DIM, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto a = x.slice<TILE, INPUT_DIM>(0, (int)row_start);
    auto b = w.slice<INPUT_DIM, TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(a), decltype(b), int32_t>();
    mm.run(a, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * OUTPUT_DIM + column] =
                (bfloat)((float)accum[element] *
                    local_input_scales[(uint)index[1]] *
                    local_weight_scales[(uint)index[0]]);
    }
}

kernel void h3_linear_int8_nax_r128x256_full_k14336(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 256;
    constexpr uint INPUT_DIM = 14336;
    constexpr uint OUTPUT_DIM = 5376;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, OUTPUT_DIM / COLUMN_TILE);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    threadgroup float local_input_scales[ROW_TILE];
    threadgroup float local_weight_scales[COLUMN_TILE];
    if (tid < COLUMN_TILE) {
        if (tid < ROW_TILE)
            local_input_scales[tid] = input_scales[row_start + tid];
        local_weight_scales[tid] = weight_scales[column_start + tid];
    }
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)INPUT_DIM,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)INPUT_DIM,
                                     (int)OUTPUT_DIM));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, INPUT_DIM, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<16>> mm;
    auto a = x.slice<ROW_TILE, INPUT_DIM>(0, (int)row_start);
    auto b = w.slice<INPUT_DIM, COLUMN_TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(a), decltype(b), int32_t>();
    mm.run(a, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * OUTPUT_DIM + column] =
                (bfloat)((float)accum[element] *
                    local_input_scales[(uint)index[1]] *
                    local_weight_scales[(uint)index[0]]);
    }
}

/* Cache the two 128-value dequantization vectors once per projection tile.
 * The cooperative output fragment otherwise rereads them for every element. */
template<uint INPUT_DIM, uint OUTPUT_DIM>
kernel void h3_linear_int8_local_scales_nax_r128_impl(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint output_dim = OUTPUT_DIM ? OUTPUT_DIM : args.output_dim;
    uint column_tiles = output_dim / TILE;
    uint2 group = h3_morton_decode_compact(code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    uint input_dim = INPUT_DIM ? INPUT_DIM : args.input_dim;
    threadgroup float local_input_scales[TILE];
    threadgroup float local_weight_scales[TILE];
    if (tid < TILE) {
        local_input_scales[tid] = input_scales[row_start + tid];
        local_weight_scales[tid] = weight_scales[column_start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)input_dim,
                                     (int)output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto first_descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    matmul2d<first_descriptor, execution_simdgroups<8>> first_mm;
    auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
    auto first_b = w.slice<TILE, TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    first_mm.run(first_a, first_b, accum);
    if (INPUT_DIM) {
        for (uint k = TILE; k < INPUT_DIM; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
            mm.run(a, b, accum);
        }
    } else {
        for (uint k = TILE; k < input_dim; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
            mm.run(a, b, accum);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * output_dim + column] =
                (bfloat)((float)accum[element] *
                         local_input_scales[(uint)index[1]] *
                         local_weight_scales[(uint)index[0]]);
    }
}

typedef decltype(h3_linear_int8_local_scales_nax_r128_impl<0, 0>)
    h3_linear_int8_local_scales_nax_r128_t;
template [[host_name("h3_linear_int8_local_scales_nax_r128")]]
kernel h3_linear_int8_local_scales_nax_r128_t
    h3_linear_int8_local_scales_nax_r128_impl<0, 0>;
template [[host_name("h3_linear_int8_local_scales_nax_r128_k7168")]]
kernel h3_linear_int8_local_scales_nax_r128_t
    h3_linear_int8_local_scales_nax_r128_impl<7168, 5376>;

/* FC2 is more sensitive to a single scale spanning all 14336 activated
 * channels.  Retain one activation scale per 1024-wide K group, accumulate
 * each group's exact int32 product separately, then apply its scale before
 * adding it to the FP32 tile.  The 128x64 tile keeps that FP32 tile within
 * the M5 threadgroup-memory limit. */
kernel void h3_linear_int8_grouped_nax_r128x64(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 64;
    constexpr uint K_TILE = 128;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> mm;
    threadgroup float totals[ROW_TILE * COLUMN_TILE];
    for (uint scale_group = 0; scale_group < scale_groups; scale_group++) {
        uint k_start = scale_group * SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)k_start, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)k_start, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        #pragma clang loop unroll(full)
        for (uint k_tile = 0; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = k_start + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint local = (uint)index[1] * COLUMN_TILE +
                         (uint)index[0];
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] *
                input_scales[row * scale_groups + scale_group] *
                weight_scales[column];
            if (scale_group == 0) totals[local] = value;
            else totals[local] += value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint local = tid; local < ROW_TILE * COLUMN_TILE; local += 128) {
        uint row = row_start + local / COLUMN_TILE;
        uint column = column_start + local % COLUMN_TILE;
        if (row < args.rows)
            output[row * args.output_dim + column] = (bfloat)totals[local];
    }
}

/* Same scaled K-group arithmetic as the threadgroup-tile version, but the
 * cooperative tensor assigns the same fragment element to the same thread
 * for every K slice. Keep those 64 FP32 totals private and issue two
 * 512-wide scale-group products before draining either fragment. */
kernel void h3_linear_int8_grouped_local_nax_r128x64(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 64;
    constexpr uint K_TILE = 512;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    constexpr uint SCALE_GROUPS = 14;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    threadgroup float local_input_scales[ROW_TILE * SCALE_GROUPS];
    threadgroup float local_weight_scales[COLUMN_TILE];
    for (uint local = tid; local < ROW_TILE * SCALE_GROUPS; local += 256) {
        uint row = row_start + local / SCALE_GROUPS;
        uint scale_group = local % SCALE_GROUPS;
        local_input_scales[local] =
            input_scales[row * SCALE_GROUPS + scale_group];
    }
    if (tid < COLUMN_TILE)
        local_weight_scales[tid] = weight_scales[column_start + tid];
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto first_descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    matmul2d<first_descriptor, execution_simdgroups<8>> first_mm;
    thread float totals[FRAGMENT_CAPACITY];
    for (uint scale_group = 0; scale_group < scale_groups;
         scale_group += 2) {
        uint first_k = scale_group * SCALE_GROUP;
        uint second_k = first_k + SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)first_k, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)first_k, (int)column_start);
        auto first_accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        first_mm.run(first_a, first_b, first_accum);
        #pragma clang loop unroll(full)
        for (uint k_tile = 1; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = first_k + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, first_accum);
        }
        auto second_a = x.slice<ROW_TILE, K_TILE>(
            (int)second_k, (int)row_start);
        auto second_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)second_k, (int)column_start);
        auto second_accum = mm.template get_destination_cooperative_tensor<
            decltype(second_a), decltype(second_b), int32_t>();
        first_mm.run(second_a, second_b, second_accum);
        #pragma clang loop unroll(full)
        for (uint k_tile = 1; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = second_k + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, second_accum);
        }
        if (scale_group == 0)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < first_accum.get_capacity();
             element++) {
            if (!first_accum.is_valid_element(element)) continue;
            auto index = first_accum.get_multidimensional_index(element);
            float value = (float)first_accum[element] *
                local_input_scales[(uint)index[1] * SCALE_GROUPS +
                                   scale_group] *
                local_weight_scales[(uint)index[0]];
            if (scale_group == 0) totals[element] = value;
            else totals[element] += value;
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < second_accum.get_capacity();
             element++) {
            if (!second_accum.is_valid_element(element)) continue;
            auto index = second_accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)second_accum[element] *
                local_input_scales[(uint)index[1] * SCALE_GROUPS +
                                   scale_group + 1] *
                local_weight_scales[(uint)index[0]];
            totals[element] += value;
            if (scale_group + 2 == scale_groups && row < args.rows)
                output[row * args.output_dim + column] =
                    (bfloat)totals[element];
        }
    }
}

/* Wider-output form: the doubled tile uses eight SIMD groups, so each thread
 * still owns 64 output elements while the grid launches half as many FC2
 * workgroups. */
kernel void h3_linear_int8_grouped_local_nax_r128x128(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 128;
    constexpr uint K_TILE = 128;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    thread float totals[FRAGMENT_CAPACITY];
    for (uint scale_group = 0; scale_group < scale_groups; scale_group++) {
        uint k_start = scale_group * SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)k_start, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)k_start, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        #pragma clang loop unroll(full)
        for (uint k_tile = 0; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = k_start + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] *
                input_scales[row * scale_groups + scale_group] *
                weight_scales[column];
            if (scale_group == 0) totals[element] = value;
            else totals[element] += value;
            if (scale_group + 1 == scale_groups && row < args.rows)
                output[row * args.output_dim + column] =
                    (bfloat)totals[element];
        }
    }
}

/* A 256-column tile with sixteen SIMD groups keeps 64 FP32 totals per
 * thread while halving FC2 workgroups and reusing each input K tile twice. */
kernel void h3_linear_int8_grouped_local_nax_r128x256(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 256;
    constexpr uint K_TILE = 512;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    constexpr uint SCALE_GROUPS = 14;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    threadgroup float local_input_scales[ROW_TILE * SCALE_GROUPS];
    threadgroup float local_weight_scales[COLUMN_TILE];
    for (uint local = tid; local < ROW_TILE * SCALE_GROUPS; local += 512) {
        uint row = row_start + local / SCALE_GROUPS;
        uint scale_group = local % SCALE_GROUPS;
        local_input_scales[local] =
            input_scales[row * SCALE_GROUPS + scale_group];
    }
    for (uint local = tid; local < COLUMN_TILE; local += 512)
        local_weight_scales[local] = weight_scales[column_start + local];
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto first_descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<16>> mm;
    matmul2d<first_descriptor, execution_simdgroups<16>> first_mm;
    thread float totals[FRAGMENT_CAPACITY];
    for (uint scale_group = 0; scale_group < scale_groups; scale_group += 2) {
        uint first_k = scale_group * SCALE_GROUP;
        uint second_k = first_k + SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)first_k, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)first_k, (int)column_start);
        auto first_accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        first_mm.run(first_a, first_b, first_accum);
#pragma unroll
        for (uint k_tile = 1; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = first_k + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, first_accum);
        }
        auto second_a = x.slice<ROW_TILE, K_TILE>(
            (int)second_k, (int)row_start);
        auto second_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)second_k, (int)column_start);
        auto second_accum = mm.template get_destination_cooperative_tensor<
            decltype(second_a), decltype(second_b), int32_t>();
        first_mm.run(second_a, second_b, second_accum);
#pragma unroll
        for (uint k_tile = 1; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = second_k + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, second_accum);
        }
        if (scale_group == 0)
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (ushort element = 0; element < first_accum.get_capacity();
             element++) {
            if (!first_accum.is_valid_element(element)) continue;
            auto index = first_accum.get_multidimensional_index(element);
            float value = (float)first_accum[element] *
                local_input_scales[(uint)index[1] * SCALE_GROUPS +
                                   scale_group] *
                local_weight_scales[(uint)index[0]];
            if (scale_group == 0) totals[element] = value;
            else totals[element] += value;
        }
#pragma clang loop unroll(full)
        for (ushort element = 0; element < second_accum.get_capacity();
             element++) {
            if (!second_accum.is_valid_element(element)) continue;
            auto index = second_accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)second_accum[element] *
                local_input_scales[(uint)index[1] * SCALE_GROUPS +
                                   scale_group + 1] *
                local_weight_scales[(uint)index[0]];
            totals[element] += value;
            if (scale_group + 2 == scale_groups && row < args.rows)
                output[row * args.output_dim + column] =
                    (bfloat)totals[element];
        }
    }
}
#endif

kernel void h3_silu_bf16(device const ushort *input [[buffer(0)]],
                         device ushort *output [[buffer(1)]],
                         constant uint &count [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = h3_bf16_to_f32(input[gid]);
    output[gid] = h3_f32_to_bf16(value / (1.0f + exp(-value)));
}

kernel void h3_rms_norm_bf16(device const ushort *input [[buffer(0)]],
                             device const ushort *weight [[buffer(1)]],
                             device ushort *output [[buffer(2)]],
                             constant norm_args &args [[buffer(3)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint3 thread_position [[thread_position_in_threadgroup]],
                             uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = h3_bf16_to_f32(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(x[column]) * inverse;
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * h3_bf16_to_f32(weight[column]));
    }
}

kernel void h3_layer_norm_bf16(device const ushort *input [[buffer(0)]],
                               device const ushort *weight [[buffer(1)]],
                               device const ushort *bias [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant norm_args &args [[buffer(4)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 thread_position [[thread_position_in_threadgroup]],
                               uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads)
        local_sum += h3_bf16_to_f32(x[column]);
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(args.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_square = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        float centered = h3_bf16_to_f32(x[column]) - mean;
        local_square = fma(centered, centered, local_square);
    }
    reductions[tid] = local_square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = (h3_bf16_to_f32(x[column]) - mean) * inverse;
        float value = fma(normalized, h3_bf16_to_f32(weight[column]),
                          h3_bf16_to_f32(bias[column]));
        output[row * args.width + column] = h3_f32_to_bf16(value);
    }
}

struct gelu_bf16_args {
    uint elements;
    uint approximate;
};

inline float h3_erf_approx(float value) {
    float sign = value < 0.0f ? -1.0f : 1.0f;
    float x = abs(value);
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float polynomial = (((((1.061405429f * t - 1.453152027f) * t) +
                           1.421413741f) * t - 0.284496736f) * t +
                           0.254829592f) * t;
    return sign * (1.0f - polynomial * exp(-x * x));
}

kernel void h3_gelu_bf16(device const ushort *input [[buffer(0)]],
                         device ushort *output [[buffer(1)]],
                         constant gelu_bf16_args &args [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
    if (index >= args.elements) return;
    float value = h3_bf16_to_f32(input[index]);
    float activated;
    if (args.approximate) {
        float inner = 0.7978845608028654f *
            (value + 0.044715f * value * value * value);
        /* Apple GPU tanh may return NaN for large finite arguments under the
         * runtime compiler's fast-math mode. Saturation is already exact at
         * BF16 precision outside this range. */
        activated = inner <= -10.0f ? 0.0f :
                    inner >= 10.0f ? value :
                    0.5f * value * (1.0f + tanh(inner));
    } else {
        activated = value <= -10.0f ? 0.0f :
                    value >= 10.0f ? value :
                    0.5f * value *
                    (1.0f + h3_erf_approx(value * 0.7071067811865475f));
    }
    output[index] = h3_f32_to_bf16(activated);
}

kernel void h3_vision_qkv_rope_bf16(
                            device const ushort *qkv [[buffer(0)]],
                            device const ushort *rope_cos [[buffer(1)]],
                            device const ushort *rope_sin [[buffer(2)]],
                            device ushort *query [[buffer(3)]],
                            device ushort *key [[buffer(4)]],
                            device ushort *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads ||
        row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = row_base + inner + head * args.head_dim;
    uint v_base = row_base + inner * 2 + head * args.head_dim;
    uint half_dim = args.rope_half;
    uint rope_index = row * half_dim + dimension % half_dim;
    float c = h3_bf16_to_f32(rope_cos[rope_index]);
    float s = h3_bf16_to_f32(rope_sin[rope_index]);
    uint pair = dimension < half_dim ? dimension + half_dim :
                dimension - half_dim;
    float q0 = h3_bf16_to_f32(qkv[q_base + dimension]);
    float k0 = h3_bf16_to_f32(qkv[k_base + dimension]);
    float q1 = h3_bf16_to_f32(qkv[q_base + pair]);
    float k1 = h3_bf16_to_f32(qkv[k_base + pair]);
    float qr = dimension < half_dim ? q0 * c - q1 * s : q0 * c + q1 * s;
    float kr = dimension < half_dim ? k0 * c - k1 * s : k0 * c + k1 * s;
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = h3_f32_to_bf16(qr);
    key[output_index] = h3_f32_to_bf16(kr);
    value[output_index] = qkv[v_base + dimension];
}

kernel void h3_adaln_bf16(device const ushort *input [[buffer(0)]],
                          device const ushort *weight [[buffer(1)]],
                          device const ushort *modulation [[buffer(2)]],
                          device const uint *row_map [[buffer(3)]],
                          device ushort *output [[buffer(4)]],
                          constant adaln_args &args [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = h3_bf16_to_f32(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(x[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* Preserve the standalone AdaLN reduction tree while emitting only the one
 * F32 inverse RMS scalar needed by the fused final projection. */
kernel void h3_rms_inverse_bf16(
                          device const ushort *input [[buffer(0)]],
                          device float *inverse [[buffer(1)]],
                          constant norm_args &args [[buffer(2)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size
                              [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = h3_bf16_to_f32(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0)
        inverse[row] = rsqrt(reductions[0] / float(args.width) +
                             args.epsilon);
}

struct h3_adaln_linear_args {
    uint rows;
    uint width;
    uint output_dim;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    uint has_bias;
};

/* Apply final AdaLN while loading the existing 16x16 linear tiles. The
 * normalized value is rounded to BF16 before the dot product, retaining the
 * exact arithmetic boundary and accumulation order of AdaLN + linear. */
kernel void h3_adaln_linear_bf16(
                          device const ushort *input [[buffer(0)]],
                          device const float *inverse [[buffer(1)]],
                          device const ushort *norm_weight [[buffer(2)]],
                          device const ushort *modulation [[buffer(3)]],
                          device const uint *row_map [[buffer(4)]],
                          device const ushort *weight [[buffer(5)]],
                          device const ushort *bias [[buffer(6)]],
                          device ushort *output [[buffer(7)]],
                          constant h3_adaln_linear_args &args [[buffer(8)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup ushort input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        h3_bf16_to_f32(bias[column]) : 0.0f;
    uint base = row < args.rows ?
        row_map[row] * args.slots * args.width : 0;
    uint tile_count = (args.width + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        ushort normalized = 0;
        if (row < args.rows && input_k < args.width) {
            float value = h3_bf16_to_f32(
                input[row * args.width + input_k]);
            float shift = h3_bf16_to_f32(
                modulation[base + args.shift_slot * args.width + input_k]);
            float scale = h3_bf16_to_f32(
                modulation[base + args.scale_slot * args.width + input_k]);
            float normed = value * inverse[row] *
                h3_bf16_to_f32(norm_weight[input_k]);
            normalized = h3_f32_to_bf16(normed * (1.0f + scale) + shift);
        }
        input_tile[tid.y][tid.x] = normalized;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.width ?
            h3_bf16_to_f32(weight[column * args.width + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(h3_bf16_to_f32(input_tile[tid.y][k]),
                      weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = h3_f32_to_bf16(sum);
}

kernel void h3_gate_bf16(device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device ushort *output [[buffer(4)]],
                         constant gate_args &args [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row_map[row] * args.slots * args.width;
    float gate = h3_bf16_to_f32(modulation[base + args.gate_slot * args.width + column]);
    uint index = row * args.width + column;
    float value = h3_bf16_to_f32(residual[index]) +
                  h3_bf16_to_f32(branch[index]) * gate;
    output[index] = h3_f32_to_bf16(value);
}

struct h3_gate_adaln_args {
    uint rows;
    uint width;
    uint slots;
    uint gate_slot;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

/* Preserve the gate's BF16 rounding boundary while retaining that rounded row
 * in threadgroup memory for the immediately following AdaLN. */
kernel void h3_gate_adaln_bf16(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device ushort *output [[buffer(7)]],
                         constant h3_gate_adaln_args &args [[buffer(8)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort gated_values[5376];
    uint base = row_map[row] * args.slots * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint index = row * args.width + column;
        float gate = h3_bf16_to_f32(
            gate_modulation[base + args.gate_slot * args.width + column]);
        ushort gated = h3_f32_to_bf16(
            h3_bf16_to_f32(residual[index]) +
            h3_bf16_to_f32(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = h3_bf16_to_f32(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(gated_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            norm_modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* Preserve the exact 256-way reduction tree, but perform its final five
 * stages with SIMD shuffles after the cross-SIMD stages have completed. */
kernel void h3_gate_adaln_bf16_exact_simd(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device ushort *output [[buffer(7)]],
                         constant h3_gate_adaln_args &args [[buffer(8)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort gated_values[5376];
    uint base = row_map[row] * args.slots * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint index = row * args.width + column;
        float gate = h3_bf16_to_f32(
            gate_modulation[base + args.gate_slot * args.width + column]);
        ushort gated = h3_f32_to_bf16(
            h3_bf16_to_f32(residual[index]) +
            h3_bf16_to_f32(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = h3_bf16_to_f32(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = reductions[0];
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(gated_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            norm_modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* M5 int8 projections consume AdaLN through a dynamic per-row quantizer. Fold
 * that quantizer into the preceding gated-residual/AdaLN pass. The rounded
 * gated row is overwritten in-place by the rounded AdaLN row once its RMS is
 * known, so exact standalone-quantizer bytes need only one 10.5 KiB row in
 * threadgroup memory and never round-trip through device BF16 memory. */
kernel void h3_gate_adaln_quantize_int8_scalar(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device int8_t *quantized [[buffer(7)]],
                         device float *quantized_scales [[buffer(8)]],
                         constant h3_gate_adaln_args &args [[buffer(9)]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort simdgroup [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         uint row [[threadgroup_position_in_grid]]) {
    if (row >= args.rows) {
        uint quantized_base = row * args.width;
        for (uint column = tid; column < args.width; column += 256)
            quantized[quantized_base + column] = 0;
        if (tid == 0) quantized_scales[row] = 1.0f;
        return;
    }
    threadgroup float reductions[256];
    threadgroup ushort gated_values[5376];
    threadgroup float max_scratch[8];
    uint base = row_map[row] * args.slots * args.width;
    uint row_base = row * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += 256) {
        uint index = row_base + column;
        float gate = h3_bf16_to_f32(
            gate_modulation[base + args.gate_slot * args.width + column]);
        ushort gated = h3_f32_to_bf16(
            h3_bf16_to_f32(residual[index]) +
            h3_bf16_to_f32(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = h3_bf16_to_f32(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = reductions[0];
    float local_max = 0.0f;
    for (uint column = tid; column < args.width; column += 256) {
        float normalized = h3_bf16_to_f32(gated_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            norm_modulation[base + args.scale_slot * args.width + column]);
        ushort value = h3_f32_to_bf16(
            normalized * (1.0f + scale) + shift);
        gated_values[column] = value;
        local_max = max(local_max, fabs(h3_bf16_to_f32(value)));
    }
    float max_abs = h3_int8_reduce_max(
        local_max, max_scratch, simdgroup, lane);
    float output_scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    float quantize_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0) quantized_scales[row] = output_scale;
    for (uint column = tid; column < args.width; column += 256) {
        int value = (int)rint(
            h3_bf16_to_f32(gated_values[column]) * quantize_scale);
        quantized[row_base + column] = (int8_t)clamp(value, -127, 127);
    }
}

/* The full H3 width is a multiple of four. Load every row stream as four
 * adjacent BF16 values so each pass issues a quarter as many memory
 * instructions while retaining the same BF16 rounding boundaries. */
kernel void h3_gate_adaln_quantize_int8(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device int8_t *quantized [[buffer(7)]],
                         device float *quantized_scales [[buffer(8)]],
                         constant h3_gate_adaln_args &args [[buffer(9)]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort simdgroup [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         uint row [[threadgroup_position_in_grid]]) {
    constexpr uint VECTOR_WIDTH = 5376 / 4;
    if (row >= args.rows) {
        device char4 *quantized4 =
            reinterpret_cast<device char4 *>(quantized);
        uint quantized_base = row * VECTOR_WIDTH;
        for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256)
            quantized4[quantized_base + vector] = char4(0);
        if (tid == 0) quantized_scales[row] = 1.0f;
        return;
    }
    threadgroup float reductions[256];
    threadgroup ushort4 gated_values[VECTOR_WIDTH];
    threadgroup float max_scratch[8];
    uint base = row_map[row] * args.slots * args.width;
    uint vector_base = row * VECTOR_WIDTH;
    uint modulation_base = base / 4;
    device const ushort4 *residual4 =
        reinterpret_cast<device const ushort4 *>(residual);
    device const ushort4 *branch4 =
        reinterpret_cast<device const ushort4 *>(branch);
    device const ushort4 *gate4 =
        reinterpret_cast<device const ushort4 *>(gate_modulation);
    device ushort4 *gated_residual4 =
        reinterpret_cast<device ushort4 *>(gated_residual);
    for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256) {
        ushort4 residual_bits = residual4[vector_base + vector];
        ushort4 branch_bits = branch4[vector_base + vector];
        ushort4 gate_bits = gate4[modulation_base +
            args.gate_slot * VECTOR_WIDTH + vector];
        float4 gated_float = h3_bf16x4_to_f32(residual_bits) +
            h3_bf16x4_to_f32(branch_bits) * h3_bf16x4_to_f32(gate_bits);
        ushort4 gated = h3_f32x4_to_bf16(gated_float);
        gated_residual4[vector_base + vector] = gated;
        gated_values[vector] = gated;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ushort *gated_scalars =
        reinterpret_cast<threadgroup ushort *>(gated_values);
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += 256) {
        float value = h3_bf16_to_f32(gated_scalars[column]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const ushort4 *weight4 =
        reinterpret_cast<device const ushort4 *>(weight);
    device const ushort4 *norm_modulation4 =
        reinterpret_cast<device const ushort4 *>(norm_modulation);
    float inverse = reductions[0];
    float local_max = 0.0f;
    for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256) {
        ushort4 gated = gated_values[vector];
        ushort4 norm_bits = weight4[vector];
        ushort4 shift_bits = norm_modulation4[modulation_base +
            args.shift_slot * VECTOR_WIDTH + vector];
        ushort4 scale_bits = norm_modulation4[modulation_base +
            args.scale_slot * VECTOR_WIDTH + vector];
        float4 normalized = h3_bf16x4_to_f32(gated) * inverse *
            h3_bf16x4_to_f32(norm_bits);
        float4 value_float = normalized *
            (float4(1.0f) + h3_bf16x4_to_f32(scale_bits)) +
            h3_bf16x4_to_f32(shift_bits);
        ushort4 value = h3_f32x4_to_bf16(value_float);
        gated_values[vector] = value;
        float4 rounded = h3_bf16x4_to_f32(value);
        local_max = max(local_max,
            max(max(fabs(rounded.x), fabs(rounded.y)),
                max(fabs(rounded.z), fabs(rounded.w))));
    }
    float max_abs = h3_int8_reduce_max(
        local_max, max_scratch, simdgroup, lane);
    float output_scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    float quantize_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0) quantized_scales[row] = output_scale;
    device char4 *quantized4 = reinterpret_cast<device char4 *>(quantized);
    for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256) {
        ushort4 bits = gated_values[vector];
        int4 value = int4(rint(
            h3_bf16x4_to_f32(bits) * quantize_scale));
        quantized4[vector_base + vector] =
            char4(clamp(value, int4(-127), int4(127)));
    }
}

kernel void h3_qkv_rope_bf16(device const ushort *qkv [[buffer(0)]],
                             device const ushort *q_weight [[buffer(1)]],
                             device const ushort *k_weight [[buffer(2)]],
                             device const ushort *rope_cos [[buffer(3)]],
                             device const ushort *rope_sin [[buffer(4)]],
                             device ushort *query [[buffer(5)]],
                             device ushort *key [[buffer(6)]],
                             device ushort *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = h3_bf16_to_f32(qkv[q_base + d]);
        float k = h3_bf16_to_f32(qkv[k_base + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = h3_bf16_to_f32(qkv[q_base + dimension]) * q_inverse *
               h3_bf16_to_f32(q_weight[dimension]);
    float k0 = h3_bf16_to_f32(qkv[k_base + dimension]) * k_inverse *
               h3_bf16_to_f32(k_weight[dimension]);
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[q_base + pair]) * q_inverse *
                   h3_bf16_to_f32(q_weight[pair]);
        float k1 = h3_bf16_to_f32(qkv[k_base + pair]) * k_inverse *
                   h3_bf16_to_f32(k_weight[pair]);
        float c = h3_bf16_to_f32(rope_cos[row * args.rope_half + dimension]);
        float s = h3_bf16_to_f32(rope_sin[row * args.rope_half + dimension]);
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[q_base + pair]) * q_inverse *
                   h3_bf16_to_f32(q_weight[pair]);
        float k1 = h3_bf16_to_f32(qkv[k_base + pair]) * k_inverse *
                   h3_bf16_to_f32(k_weight[pair]);
        float c = h3_bf16_to_f32(rope_cos[row * args.rope_half + pair]);
        float s = h3_bf16_to_f32(rope_sin[row * args.rope_half + pair]);
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = h3_f32_to_bf16(q0);
    key[output_index] = h3_f32_to_bf16(k0);
    value[output_index] = qkv[v_base + dimension];
}

/* One SIMD group owns one (row, head), so a 128-thread threadgroup processes
 * four heads.  Lane zero forms its head's norm once in the oracle's original
 * scalar order.  Each lane then owns four dimensions; the +/-64 RoPE partner
 * stays in that same lane.  This removes duplicate reductions while keeping
 * every floating-point expression and rounding boundary unchanged. */
kernel void h3_qkv_rope_bf16_coop_uncached(
                             device const ushort *qkv [[buffer(0)]],
                             device const ushort *q_weight [[buffer(1)]],
                             device const ushort *k_weight [[buffer(2)]],
                             device const ushort *rope_cos [[buffer(3)]],
                             device const ushort *rope_sin [[buffer(4)]],
                             device ushort *query [[buffer(5)]],
                             device ushort *key [[buffer(6)]],
                             device ushort *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint d = 0; d < WIDTH; d++) {
            float q_element = h3_bf16_to_f32(qkv[q_base + d]);
            float k_element = h3_bf16_to_f32(qkv[k_base + d]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = h3_bf16_to_f32(qkv[q_base + dimension]) *
                   q_inverse[simdgroup] *
                   h3_bf16_to_f32(q_weight[dimension]);
        float k0 = h3_bf16_to_f32(qkv[k_base + dimension]) *
                   k_inverse[simdgroup] *
                   h3_bf16_to_f32(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = h3_bf16_to_f32(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + dimension]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = h3_bf16_to_f32(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + pair]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = h3_f32_to_bf16(q0);
        key[output_index] = h3_f32_to_bf16(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

/* Exact cooperative kernel with a per-threadgroup Q/K cache. Coalesced lanes
 * load every projected value once; lane zero retains the oracle's scalar RMS
 * order, and the RoPE epilogue reuses the cached values. Each SIMD group owns
 * disjoint storage, so only SIMD-local barriers are required. */
kernel void h3_qkv_rope_bf16_coop(
                             device const ushort *qkv [[buffer(0)]],
                             device const ushort *q_weight [[buffer(1)]],
                             device const ushort *k_weight [[buffer(2)]],
                             device const ushort *rope_cos [[buffer(3)]],
                             device const ushort *rope_sin [[buffer(4)]],
                             device ushort *query [[buffer(5)]],
                             device ushort *key [[buffer(6)]],
                             device ushort *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup ushort q_values[HEADS_PER_GROUP * WIDTH];
    threadgroup ushort k_values[HEADS_PER_GROUP * WIDTH];
    uint cache_base = simdgroup * WIDTH;
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        q_values[cache_base + dimension] = qkv[q_base + dimension];
        k_values[cache_base + dimension] = qkv[k_base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint dimension = 0; dimension < WIDTH; dimension++) {
            float q_element =
                h3_bf16_to_f32(q_values[cache_base + dimension]);
            float k_element =
                h3_bf16_to_f32(k_values[cache_base + dimension]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = h3_bf16_to_f32(q_values[cache_base + dimension]) *
                   q_inverse[simdgroup] *
                   h3_bf16_to_f32(q_weight[dimension]);
        float k0 = h3_bf16_to_f32(k_values[cache_base + dimension]) *
                   k_inverse[simdgroup] *
                   h3_bf16_to_f32(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = h3_bf16_to_f32(q_values[cache_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(k_values[cache_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + dimension]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = h3_bf16_to_f32(q_values[cache_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(k_values[cache_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + pair]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = h3_f32_to_bf16(q0);
        key[output_index] = h3_f32_to_bf16(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

kernel void h3_swiglu_bf16(device const ushort *fused [[buffer(0)]],
                           device ushort *output [[buffer(1)]],
                           constant swiglu_args &args [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row * args.width * 2;
    float gate = h3_bf16_to_f32(fused[base + column]);
    float up = h3_bf16_to_f32(fused[base + args.width + column]);
    output[row * args.width + column] =
        h3_f32_to_bf16(gate / (1.0f + exp(-gate)) * up);
}

struct embedding_args {
    uint tokens;
    uint vocab_size;
    uint width;
};

kernel void h3_embedding_bf16(device const ushort *weight [[buffer(0)]],
                              device const uint *token_ids [[buffer(1)]],
                              device ushort *output [[buffer(2)]],
                              constant embedding_args &args [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint token = gid.y;
    if (token >= args.tokens || column >= args.width) return;
    uint identifier = token_ids[token];
    output[token * args.width + column] = identifier < args.vocab_size ?
        weight[identifier * args.width + column] : ushort(0);
}

struct text_rope_args {
    uint sequence;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    float epsilon;
};

kernel void h3_text_qk_rope_bf16(
        device const ushort *query_input [[buffer(0)]],
        device const ushort *key_input [[buffer(1)]],
        device const ushort *q_weight [[buffer(2)]],
        device const ushort *k_weight [[buffer(3)]],
        device const ushort *rope_cos [[buffer(4)]],
        device const ushort *rope_sin [[buffer(5)]],
        device ushort *query_output [[buffer(6)]],
        device ushort *key_output [[buffer(7)]],
        constant text_rope_args &args [[buffer(8)]],
        uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.query_heads || row >= args.sequence) return;
    uint half_dim = args.head_dim / 2;
    uint pair = dimension < half_dim ? dimension + half_dim : dimension - half_dim;
    float c = h3_bf16_to_f32(rope_cos[row * half_dim + (dimension % half_dim)]);
    float s = h3_bf16_to_f32(rope_sin[row * half_dim + (dimension % half_dim)]);

    uint q_base = (row * args.query_heads + head) * args.head_dim;
    float q_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float value = h3_bf16_to_f32(query_input[q_base + d]);
        q_sum = fma(value, value, q_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float q0 = h3_bf16_to_f32(query_input[q_base + dimension]) * q_inverse *
               h3_bf16_to_f32(q_weight[dimension]);
    float q1 = h3_bf16_to_f32(query_input[q_base + pair]) * q_inverse *
               h3_bf16_to_f32(q_weight[pair]);
    float q_rotated = dimension < half_dim ? q0 * c - q1 * s : q0 * c + q1 * s;
    query_output[q_base + dimension] = h3_f32_to_bf16(q_rotated);

    if (head < args.kv_heads) {
        uint k_base = (row * args.kv_heads + head) * args.head_dim;
        float k_sum = 0.0f;
        for (uint d = 0; d < args.head_dim; d++) {
            float value = h3_bf16_to_f32(key_input[k_base + d]);
            k_sum = fma(value, value, k_sum);
        }
        float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
        float k0 = h3_bf16_to_f32(key_input[k_base + dimension]) * k_inverse *
                   h3_bf16_to_f32(k_weight[dimension]);
        float k1 = h3_bf16_to_f32(key_input[k_base + pair]) * k_inverse *
                   h3_bf16_to_f32(k_weight[pair]);
        float k_rotated = dimension < half_dim ? k0 * c - k1 * s : k0 * c + k1 * s;
        key_output[k_base + dimension] = h3_f32_to_bf16(k_rotated);
    }
}

struct gqa_args {
    uint sequence;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
};

struct head_norm_args {
    uint sequence;
    uint heads;
    uint head_dim;
    float epsilon;
};

/* Adapted from Iris's Qwen3 BF16 per-head norm: a single thread owns a
 * complete head, making in-place normalization race-free. */
kernel void h3_head_rms_norm_bf16(
        device ushort *tensor [[buffer(0)]],
        device const ushort *weight [[buffer(1)]],
        constant head_norm_args &args [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint head = gid.y;
    if (row >= args.sequence || head >= args.heads) return;
    uint base = (row * args.heads + head) * args.head_dim;
    float sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float value = h3_bf16_to_f32(tensor[base + d]);
        sum = fma(value, value, sum);
    }
    float inverse = rsqrt(sum / float(args.head_dim) + args.epsilon);
    for (uint d = 0; d < args.head_dim; d++) {
        float value = h3_bf16_to_f32(tensor[base + d]);
        tensor[base + d] = h3_f32_to_bf16(
            value * inverse * h3_bf16_to_f32(weight[d]));
    }
}

struct text_rope_inplace_args {
    uint sequence;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
};

/* Iris-style text RoPE. F32 tables avoid compounding table quantization while
 * Q/K remain BF16 at the operation boundary. */
kernel void h3_rope_text_bf16(
        device ushort *query [[buffer(0)]],
        device ushort *key [[buffer(1)]],
        device const float *rope_cos [[buffer(2)]],
        device const float *rope_sin [[buffer(3)]],
        constant text_rope_inplace_args &args [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint head = gid.y;
    if (row >= args.sequence) return;
    uint half_dim = args.head_dim / 2;
    if (head < args.query_heads) {
        uint base = (row * args.query_heads + head) * args.head_dim;
        for (uint d = 0; d < half_dim; d++) {
            float first = h3_bf16_to_f32(query[base + d]);
            float second = h3_bf16_to_f32(query[base + half_dim + d]);
            float c = rope_cos[row * half_dim + d];
            float s = rope_sin[row * half_dim + d];
            query[base + d] = h3_f32_to_bf16(first * c - second * s);
            query[base + half_dim + d] = h3_f32_to_bf16(second * c + first * s);
        }
    }
    if (head < args.kv_heads) {
        uint base = (row * args.kv_heads + head) * args.head_dim;
        for (uint d = 0; d < half_dim; d++) {
            float first = h3_bf16_to_f32(key[base + d]);
            float second = h3_bf16_to_f32(key[base + half_dim + d]);
            float c = rope_cos[row * half_dim + d];
            float s = rope_sin[row * half_dim + d];
            key[base + d] = h3_f32_to_bf16(first * c - second * s);
            key[base + half_dim + d] = h3_f32_to_bf16(second * c + first * s);
        }
    }
}

kernel void h3_gqa_causal_bf16(
        device const ushort *query [[buffer(0)]],
        device const ushort *key [[buffer(1)]],
        device const ushort *value [[buffer(2)]],
        device ushort *output [[buffer(3)]],
        constant gqa_args &args [[buffer(4)]],
        threadgroup float *scores [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint3 thread_position [[thread_position_in_threadgroup]],
        uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    uint query_row = group.x;
    uint query_head = group.y;
    if (query_row >= args.sequence || query_head >= args.query_heads) return;
    uint kv_head = query_head / (args.query_heads / args.kv_heads);
    uint q_base = (query_row * args.query_heads + query_head) * args.head_dim;
    uint key_count = query_row + 1;
    threadgroup float reductions[128];
    threadgroup float shared_query[128];

    for (uint d = tid; d < args.head_dim; d += threads) {
        /* MLX's fused SDPA applies the scale to Q before the tiled QK
         * contraction. Matching that order matters at sharp late-layer
         * attention boundaries. */
        shared_query[d] = h3_bf16_to_f32(h3_f32_to_bf16(
            h3_bf16_to_f32(query[q_base + d]) * args.scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint key_row = tid; key_row < key_count; key_row += threads) {
        uint k_base = (key_row * args.kv_heads + kv_head) * args.head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < args.head_dim; d++) {
            dot = fma(shared_query[d], h3_bf16_to_f32(key[k_base + d]), dot);
        }
        float score = dot;
        scores[key_row] = score;
        local_max = max(local_max, score);
    }
    reductions[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] = max(reductions[tid], reductions[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maximum = reductions[0];
    float local_sum = 0.0f;
    for (uint key_row = tid; key_row < key_count; key_row += threads) {
        float probability = exp(scores[key_row] - maximum);
        scores[key_row] = probability;
        local_sum += probability;
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse_sum = 1.0f / reductions[0];
    for (uint d = tid; d < args.head_dim; d += threads) {
        float sum = 0.0f;
        for (uint key_row = 0; key_row < key_count; key_row++) {
            uint v_index = (key_row * args.kv_heads + kv_head) * args.head_dim + d;
            sum = fma(scores[key_row] * inverse_sum,
                      h3_bf16_to_f32(value[v_index]), sum);
        }
        output[q_base + d] = h3_f32_to_bf16(sum);
    }
}

kernel void h3_add_bf16(device const ushort *left [[buffer(0)]],
                         device const ushort *right [[buffer(1)]],
                         device ushort *output [[buffer(2)]],
                         constant uint &count [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = h3_f32_to_bf16(h3_bf16_to_f32(left[gid]) +
                                  h3_bf16_to_f32(right[gid]));
}

kernel void h3_sub_bf16(device const ushort *left [[buffer(0)]],
                         device const ushort *right [[buffer(1)]],
                         device ushort *output [[buffer(2)]],
                         constant uint &count [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = h3_f32_to_bf16(h3_bf16_to_f32(left[gid]) -
                                  h3_bf16_to_f32(right[gid]));
}

struct h3_token_pool_args {
    uint input_offset;
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
};

/* The pair table is [output row, {first, second}]. Singleton rows repeat their
 * source index so non-video prefixes remain bit exact. */
kernel void h3_token_pool_bf16(
                         device const ushort *input [[buffer(0)]],
                         device const uint2 *pairs [[buffer(1)]],
                         device ushort *output [[buffer(2)]],
                         device ushort *baseline [[buffer(3)]],
                         device const uint *baseline_indices [[buffer(4)]],
                         device ushort *original [[buffer(5)]],
                         constant h3_token_pool_args &args [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint2 pair = pairs[row];
    ushort first = input[args.input_offset + pair.x * args.width + column];
    original[args.original_offset + pair.x * args.width + column] = first;
    ushort pooled = first;
    if (pair.x != pair.y) {
        ushort second = input[
            args.input_offset + pair.y * args.width + column];
        original[args.original_offset + pair.y * args.width + column] = second;
        float average = (h3_bf16_to_f32(first) +
                         h3_bf16_to_f32(second)) * 0.5f;
        pooled = h3_f32_to_bf16(average);
    }
    output[row * args.width + column] = pooled;
    uint baseline_index = baseline_indices[row];
    if (baseline_index != 0xffffffffu)
        baseline[args.baseline_offset + baseline_index * args.width + column] =
            pooled;
}

struct h3_token_gather_args {
    uint rows;
    uint width;
};

/* Attention-only merging runs the attention branch on pooled rows; broadcast
 * that row's update to every full-resolution child. */
kernel void h3_token_gather_bf16(
                         device const ushort *reduced [[buffer(0)]],
                         device const uint *parents [[buffer(1)]],
                         device ushort *output [[buffer(2)]],
                         constant h3_token_gather_args &args [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    output[row * args.width + column] =
        reduced[parents[row] * args.width + column];
}

struct h3_token_pool_avg_args {
    uint rows;
    uint width;
    uint input_rows;
    uint head_dim;
    uint head_major;
};

/* Average paired rows without snapshot or baseline side effects. Head-major
 * buffers store [head][row][dimension], so the token axis is the middle one. */
kernel void h3_token_pool_avg_bf16(
                         device const ushort *input [[buffer(0)]],
                         device const uint2 *pairs [[buffer(1)]],
                         device ushort *output [[buffer(2)]],
                         constant h3_token_pool_avg_args &args
                             [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint2 pair = pairs[row];
    uint first_index, second_index, destination;
    if (args.head_major) {
        uint head = column / args.head_dim;
        uint lane = column % args.head_dim;
        first_index = (head * args.input_rows + pair.x) * args.head_dim + lane;
        second_index = (head * args.input_rows + pair.y) * args.head_dim + lane;
        destination = (head * args.rows + row) * args.head_dim + lane;
    } else {
        first_index = pair.x * args.width + column;
        second_index = pair.y * args.width + column;
        destination = row * args.width + column;
    }
    ushort first = input[first_index];
    if (pair.x == pair.y) {
        output[destination] = first;
        return;
    }
    ushort second = input[second_index];
    output[destination] = h3_f32_to_bf16(
        (h3_bf16_to_f32(first) + h3_bf16_to_f32(second)) * 0.5f);
}

struct h3_token_pool_adaln_args {
    uint input_offset;
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

/* Pool and snapshot the full token grid while immediately producing the first
 * reduced block's attention AdaLN. Keeping the pooled BF16 row in threadgroup
 * memory avoids rereading the residual from global memory. */
kernel void h3_token_pool_adaln_bf16(
                         device const ushort *input [[buffer(0)]],
                         device const uint2 *pairs [[buffer(1)]],
                         device ushort *residual [[buffer(2)]],
                         device ushort *baseline [[buffer(3)]],
                         device const uint *baseline_indices [[buffer(4)]],
                         device ushort *original [[buffer(5)]],
                         device const ushort *weight [[buffer(6)]],
                         device const ushort *modulation [[buffer(7)]],
                         device const uint *row_map [[buffer(8)]],
                         device ushort *output [[buffer(9)]],
                         constant h3_token_pool_adaln_args &args
                             [[buffer(10)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort pooled_values[5376];
    uint2 pair = pairs[row];
    uint baseline_index = baseline_indices[row];
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint first_index = args.input_offset +
            pair.x * args.width + column;
        ushort first = input[first_index];
        original[args.original_offset + pair.x * args.width + column] = first;
        ushort pooled = first;
        if (pair.x != pair.y) {
            ushort second = input[args.input_offset +
                pair.y * args.width + column];
            original[args.original_offset +
                     pair.y * args.width + column] = second;
            pooled = h3_f32_to_bf16((h3_bf16_to_f32(first) +
                                     h3_bf16_to_f32(second)) * 0.5f);
        }
        uint destination = row * args.width + column;
        residual[destination] = pooled;
        pooled_values[column] = pooled;
        if (baseline_index != 0xffffffffu)
            baseline[args.baseline_offset +
                     baseline_index * args.width + column] = pooled;
        float value = h3_bf16_to_f32(pooled);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(pooled_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

struct h3_token_expand_args {
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint exact_prefix_rows;
    float update_scale;
};

/* Restore the full grid while retaining the original within-pair detail. The
 * reduced stack contributes only its update relative to the pooled baseline. */
kernel void h3_token_expand_delta_bf16(
                         device const ushort *original [[buffer(0)]],
                         device const ushort *reduced [[buffer(1)]],
                         device const ushort *baseline [[buffer(2)]],
                         device const uint *baseline_indices [[buffer(3)]],
                         device const uint *parents [[buffer(4)]],
                         device ushort *output [[buffer(5)]],
                         constant h3_token_expand_args &args [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint parent = parents[row];
    uint destination = row * args.width + column;
    uint reduced_index = parent * args.width + column;
    if (row < args.exact_prefix_rows) {
        output[destination] = reduced[reduced_index];
    } else {
        uint baseline_row = baseline_indices[parent];
        if (baseline_row == 0xffffffffu) {
            output[destination] = reduced[reduced_index];
            return;
        }
        uint baseline_index = args.baseline_offset +
            baseline_row * args.width + column;
        float update = h3_bf16_to_f32(reduced[reduced_index]) -
                       h3_bf16_to_f32(baseline[baseline_index]);
        output[destination] = h3_f32_to_bf16(
            h3_bf16_to_f32(original[args.original_offset + destination]) +
            args.update_scale * update);
    }
}

struct h3_token_expand_adaln_args {
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint exact_prefix_rows;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    float update_scale;
    float epsilon;
};

/* H3's hidden width is 5376. Keep the restored BF16 row in 10.5 KiB of
 * threadgroup memory across the reduction instead of writing and then
 * rereading the residual globally. The host caps width at 5376. */
kernel void h3_token_expand_adaln_bf16(
                         device const ushort *original [[buffer(0)]],
                         device const ushort *reduced [[buffer(1)]],
                         device const ushort *baseline [[buffer(2)]],
                         device const uint *baseline_indices [[buffer(3)]],
                         device const uint *parents [[buffer(4)]],
                         device ushort *residual [[buffer(5)]],
                         device const ushort *weight [[buffer(6)]],
                         device const ushort *modulation [[buffer(7)]],
                         device const uint *row_map [[buffer(8)]],
                         device ushort *output [[buffer(9)]],
                         constant h3_token_expand_adaln_args &args
                             [[buffer(10)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort restored_values[5376];
    uint parent = parents[row];
    uint baseline_row = baseline_indices[parent];
    bool direct = row < args.exact_prefix_rows ||
                  baseline_row == 0xffffffffu;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint destination = row * args.width + column;
        uint reduced_index = parent * args.width + column;
        ushort restored = reduced[reduced_index];
        if (!direct) {
            uint baseline_index = args.baseline_offset +
                baseline_row * args.width + column;
            float update = h3_bf16_to_f32(restored) -
                           h3_bf16_to_f32(baseline[baseline_index]);
            restored = h3_f32_to_bf16(
                h3_bf16_to_f32(
                    original[args.original_offset + destination]) +
                args.update_scale * update);
        }
        restored_values[column] = restored;
        residual[destination] = restored;
        float value = h3_bf16_to_f32(restored);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(restored_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* Generalized N:1 token pooling. Unlike the fixed 2:1 pair kernels above,
 * these read a per-reduced-row source list (`sources[row * stride + k]`) and
 * a per-reduced-row source count. The 2:1 path keeps using the original
 * kernels byte-for-byte; these are only selected when group > 2 or when a
 * similarity map overrides the spatial pair table. */
struct h3_token_group_args {
    uint input_offset;
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint stride;
};

kernel void h3_token_pool_group_bf16(
                         device const ushort *input [[buffer(0)]],
                         device const uint *sources [[buffer(1)]],
                         device const uint *counts [[buffer(2)]],
                         device ushort *output [[buffer(3)]],
                         device ushort *baseline [[buffer(4)]],
                         device const uint *baseline_indices [[buffer(5)]],
                         device ushort *original [[buffer(6)]],
                         constant h3_token_group_args &args [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint count = counts[row];
    float sum = 0.0f;
    for (uint k = 0; k < count; ++k) {
        uint source = sources[row * args.stride + k];
        ushort value = input[args.input_offset + source * args.width + column];
        original[args.original_offset + source * args.width + column] = value;
        sum += h3_bf16_to_f32(value);
    }
    ushort pooled = count == 1 ? input[args.input_offset +
        sources[row * args.stride] * args.width + column] :
        h3_f32_to_bf16(sum / float(count));
    output[row * args.width + column] = pooled;
    uint baseline_index = baseline_indices[row];
    if (baseline_index != 0xffffffffu)
        baseline[args.baseline_offset + baseline_index * args.width + column] =
            pooled;
}

struct h3_token_pool_group_avg_args {
    uint rows;
    uint width;
    uint input_rows;
    uint head_dim;
    uint head_major;
    uint stride;
};

/* KV-only group pooling: same source list, no snapshot or baseline side
 * effects. Handles row-major and head-major Q/K/V layouts. */
kernel void h3_token_pool_group_avg_bf16(
                         device const ushort *input [[buffer(0)]],
                         device const uint *sources [[buffer(1)]],
                         device const uint *counts [[buffer(2)]],
                         device ushort *output [[buffer(3)]],
                         constant h3_token_pool_group_avg_args &args
                             [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint count = counts[row];
    float sum = 0.0f;
    for (uint k = 0; k < count; ++k) {
        uint source = sources[row * args.stride + k];
        uint index;
        if (args.head_major) {
            uint head = column / args.head_dim;
            uint lane = column % args.head_dim;
            index = (head * args.input_rows + source) * args.head_dim + lane;
        } else {
            index = source * args.width + column;
        }
        sum += h3_bf16_to_f32(input[index]);
    }
    uint destination;
    if (args.head_major) {
        uint head = column / args.head_dim;
        uint lane = column % args.head_dim;
        destination = (head * args.rows + row) * args.head_dim + lane;
    } else {
        destination = row * args.width + column;
    }
    output[destination] = count == 1 ?
        input[args.head_major ?
            ((column / args.head_dim) * args.input_rows +
             sources[row * args.stride]) * args.head_dim +
             column % args.head_dim :
             sources[row * args.stride] * args.width + column] :
        h3_f32_to_bf16(sum / float(count));
}

struct h3_token_pool_group_adaln_args {
    uint input_offset;
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    uint stride;
    float epsilon;
};

/* Fused pool + snapshot + attention AdaLN for generalized groups. */
kernel void h3_token_pool_group_adaln_bf16(
                         device const ushort *input [[buffer(0)]],
                         device const uint *sources [[buffer(1)]],
                         device const uint *counts [[buffer(2)]],
                         device ushort *residual [[buffer(3)]],
                         device ushort *baseline [[buffer(4)]],
                         device const uint *baseline_indices [[buffer(5)]],
                         device ushort *original [[buffer(6)]],
                         device const ushort *weight [[buffer(7)]],
                         device const ushort *modulation [[buffer(8)]],
                         device const uint *row_map [[buffer(9)]],
                         device ushort *output [[buffer(10)]],
                         constant h3_token_pool_group_adaln_args &args
                             [[buffer(11)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort pooled_values[5376];
    uint count = counts[row];
    uint baseline_index = baseline_indices[row];
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        float sum = 0.0f;
        for (uint k = 0; k < count; ++k) {
            uint source = sources[row * args.stride + k];
            ushort value = input[args.input_offset + source * args.width +
                                 column];
            original[args.original_offset + source * args.width + column] =
                value;
            sum += h3_bf16_to_f32(value);
        }
        ushort pooled = count == 1 ? input[args.input_offset +
            sources[row * args.stride] * args.width + column] :
            h3_f32_to_bf16(sum / float(count));
        uint destination = row * args.width + column;
        residual[destination] = pooled;
        pooled_values[column] = pooled;
        if (baseline_index != 0xffffffffu)
            baseline[args.baseline_offset +
                     baseline_index * args.width + column] = pooled;
        float value = h3_bf16_to_f32(pooled);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(pooled_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

struct h3_euler_args {
    uint sample_offset;
    uint elements;
    float delta;
    float ratio;
};

kernel void h3_euler_bf16(device float *sample [[buffer(0)]],
                           device const ushort *last [[buffer(1)]],
                           device const ushort *previous [[buffer(2)]],
                           constant h3_euler_args &args [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= args.elements) return;
    float last_value = h3_bf16_to_f32(last[gid]);
    float velocity = fma(args.ratio,
                         last_value - h3_bf16_to_f32(previous[gid]),
                         last_value);
    uint sample_index = args.sample_offset + gid;
    sample[sample_index] = fma(args.delta, velocity, sample[sample_index]);
}

struct h3_renoise_args {
    uint sample_offset;
    uint elements;
    float sigma;
    float sigma_next;
};

/* Stochastic renoise step. The transformer velocity is defined so that the
 * Euler update sample += (sigma - sigma_next) * velocity keeps the original
 * noise field; this variant instead projects to the clean estimate
 * x0 = sample + sigma * velocity and re-noises it with fresh noise at
 * sigma_next, which is the released renoise schedule. With sigma_next = 0 it
 * degenerates to the final Euler jump, and with sigma = sigma_next = 0 the
 * sample passes through untouched. */
kernel void h3_renoise_bf16(device float *sample [[buffer(0)]],
                            device const ushort *velocity [[buffer(1)]],
                            device const float *noise [[buffer(2)]],
                            constant h3_renoise_args &args [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= args.elements) return;
    float v = h3_bf16_to_f32(velocity[gid]);
    uint sample_index = args.sample_offset + gid;
    float clean = fma(args.sigma, v, sample[sample_index]);
    sample[sample_index] = fma(args.sigma_next, noise[gid],
                               (1.0f - args.sigma_next) * clean);
}

kernel void h3_silu_mul_bf16(device const ushort *gate [[buffer(0)]],
                              device const ushort *up [[buffer(1)]],
                              device ushort *output [[buffer(2)]],
                              constant uint &count [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = h3_bf16_to_f32(gate[gid]);
    float other = h3_bf16_to_f32(up[gid]);
    output[gid] = h3_f32_to_bf16(value / (1.0f + exp(-value)) * other);
}

struct mean_args { uint offset; uint elements; };

kernel void h3_mean_abs_f32(device const float *x [[buffer(0)]],
                            device float *partials [[buffer(1)]],
                            constant mean_args &args [[buffer(2)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256];
    uint base = gid * 2048u;
    uint end = min(base + 2048u, args.elements);
    float sum = 0.0f;
    for (uint i = base + tid; i < end; i += 256)
        sum += fabs(x[args.offset + i]);
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partials[gid] = sums[0];
}

kernel void h3_mean_abs_bf16(device const ushort *x [[buffer(0)]],
                             device float *partials [[buffer(1)]],
                             constant mean_args &args [[buffer(2)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256];
    uint base = gid * 2048u;
    uint end = min(base + 2048u, args.elements);
    float sum = 0.0f;
    for (uint i = base + tid; i < end; i += 256)
        sum += fabs(h3_bf16_to_f32(x[args.offset + i]));
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partials[gid] = sums[0];
}

struct heun_args { uint offset; uint elements; float delta; };

kernel void h3_heun_correct_f32(device float *sample [[buffer(0)]],
                                device const float *previous [[buffer(1)]],
                                device const ushort *v_previous [[buffer(2)]],
                                device const ushort *v_current [[buffer(3)]],
                                constant heun_args &args [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= args.elements) return;
    float velocity = 0.5f * (h3_bf16_to_f32(v_previous[gid]) +
                             h3_bf16_to_f32(v_current[gid]));
    sample[args.offset + gid] = fma(args.delta, velocity, previous[gid]);
}

kernel void h3_norm2_f32(device const float *x [[buffer(0)]],
                         device const float *unused [[buffer(1)]],
                         device float *partials [[buffer(2)]],
                         constant mean_args &args [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256];
    uint base = gid * 2048u;
    uint end = min(base + 2048u, args.elements);
    float sum = 0.0f;
    for (uint i = base + tid; i < end; i += 256)
        sum = fma(x[args.offset + i], x[args.offset + i], sum);
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partials[gid] = sums[0];
}

kernel void h3_diff_norm2_f32(device const float *current [[buffer(0)]],
                              device const float *previous [[buffer(1)]],
                              device float *partials [[buffer(2)]],
                              constant mean_args &args [[buffer(3)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256];
    uint base = gid * 2048u;
    uint end = min(base + 2048u, args.elements);
    float sum = 0.0f;
    for (uint i = base + tid; i < end; i += 256) {
        float delta = current[args.offset + i] - previous[args.offset + i];
        sum = fma(delta, delta, sum);
    }
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partials[gid] = sums[0];
}


/* --- Latent upscaler (LBH-123-AI 3D CNN) -------------------------------- */

struct h3_upscaler_norm_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint groups;
    float epsilon;
};

/* GroupNorm over the whole clip (all frames share one mean/variance) followed
 * by SiLU. The released upscaler normalizes the clip, not each frame, so this
 * cannot reuse the per-frame VAE encoder norm. */
kernel void h3_upscaler_group_norm_silu_f32(
                            device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant h3_upscaler_norm_args &args [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    if (row >= args.batch * args.groups) return;
    uint channels_per_group = args.channels / args.groups;
    uint group_index = row % args.groups;
    uint batch_index = row / args.groups;
    uint plane = args.height * args.width;
    uint frame_values = plane * args.channels;
    uint group_values = plane * channels_per_group;
    uint elements = args.depth * group_values;
    size_t base = (size_t)batch_index * args.depth * frame_values;
    threadgroup float reductions[256];
    float local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint time = index / group_values;
        uint inner = index % group_values;
        uint spatial = inner / channels_per_group;
        uint channel = group_index * channels_per_group +
                       inner % channels_per_group;
        local += input[base + (size_t)time * frame_values +
                       (size_t)spatial * args.channels + channel];
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint time = index / group_values;
        uint inner = index % group_values;
        uint spatial = inner / channels_per_group;
        uint channel = group_index * channels_per_group +
                       inner % channels_per_group;
        size_t source = base + (size_t)time * frame_values +
                        (size_t)spatial * args.channels + channel;
        float centered = input[source] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint time = index / group_values;
        uint inner = index % group_values;
        uint spatial = inner / channels_per_group;
        uint channel = group_index * channels_per_group +
                       inner % channels_per_group;
        size_t destination = base + (size_t)time * frame_values +
                             (size_t)spatial * args.channels + channel;
        float value = (input[destination] - mean) * inverse * weight[channel] +
                      bias[channel];
        output[destination] = value / (1.0f + exp(-value));
    }
}

struct h3_upscaler_temporal_args {
    uint frames;
    uint pixels;
    uint channels;
    uint ksize;   /* 原字段名 kernel 是 Metal 保留字，整份文件会编译不过 */
};

/* Depthwise convolution along time with zeros past either end:
 * y[t,p,c] = b[c] + sum_k w[c,k] * x[t + k - kernel/2, p, c]. */
kernel void h3_upscaler_temporal_f32(
                            device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant h3_upscaler_temporal_args &args [[buffer(4)]],
                            uint index [[thread_position_in_grid]]) {
    uint frame_values = args.pixels * args.channels;
    if (index >= args.frames * frame_values) return;
    uint channel = index % args.channels;
    uint inner = index % frame_values;
    int frame = int(index / frame_values);
    int frames = int(args.frames);
    float sum = bias[channel];
    for (uint tap = 0; tap < args.ksize; tap++) {
        int source = frame + int(tap) - int(args.ksize / 2);
        if (source >= 0 && source < frames)
            sum = fma(weight[channel * args.ksize + tap],
                      input[(size_t)source * frame_values + inner], sum);
    }
    output[index] = sum;
}

struct h3_upscaler_resize_args {
    uint frames;
    uint height;
    uint width;
    uint channels;
    uint output_height;
    uint output_width;
};

/* Bilinear resize of every frame with pixel centers aligned as
 * align_corners=False aligns them, edges clamped. */
kernel void h3_upscaler_resize_f32(
                            device const float *input [[buffer(0)]],
                            device float *output [[buffer(1)]],
                            constant h3_upscaler_resize_args &args [[buffer(2)]],
                            uint index [[thread_position_in_grid]]) {
    uint output_values = args.frames * args.output_height * args.output_width *
                         args.channels;
    if (index >= output_values) return;
    uint channel = index % args.channels;
    uint pixel = index / args.channels;
    uint column = pixel % args.output_width;
    uint row = pixel / args.output_width % args.output_height;
    uint frame = pixel / (args.output_width * args.output_height);
    float sy = max((float(row) + 0.5f) * float(args.height) /
                   float(args.output_height) - 0.5f, 0.0f);
    float sx = max((float(column) + 0.5f) * float(args.width) /
                   float(args.output_width) - 0.5f, 0.0f);
    uint top = min(uint(sy), args.height - 1);
    uint bottom = min(top + 1, args.height - 1);
    uint left = min(uint(sx), args.width - 1);
    uint right = min(left + 1, args.width - 1);
    float down = sy - float(top);
    float across = sx - float(left);
    size_t plane = (size_t)frame * args.height * args.width * args.channels +
                   channel;
    size_t stride = args.channels;
    float upper = input[plane + (size_t)(top * args.width + left) * stride] *
                      (1.0f - across) +
                  input[plane + (size_t)(top * args.width + right) * stride] *
                      across;
    float lower = input[plane + (size_t)(bottom * args.width + left) * stride] *
                      (1.0f - across) +
                  input[plane + (size_t)(bottom * args.width + right) * stride] *
                      across;
    output[index] = upper * (1.0f - down) + lower * down;
}

/* 2D latent resizer: arbitrary-ratio per-frame bilinear resize, align_corners
 * = false, edges clamped, channels-last. Unlike h3_latent_resize_bilinear2x_f32
 * this computes the source coordinate from the actual in/out ratio. */
kernel void h3_up2d_resize_f32(
                        device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant latent_resize_args &args [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    uint channels = args.channels;
    uint64_t out_plane = (uint64_t)args.out_height * args.out_width;
    uint64_t total = (uint64_t)args.depth * out_plane * channels;
    if (gid >= total) return;
    uint channel = gid % channels;
    uint64_t pixel = gid / channels;
    uint frame = pixel / out_plane;
    uint spatial = pixel % out_plane;
    uint row = spatial / args.out_width;
    uint column = spatial % args.out_width;
    float source_y = (float(row) + 0.5f) * float(args.height) /
                     float(args.out_height) - 0.5f;
    float source_x = (float(column) + 0.5f) * float(args.width) /
                     float(args.out_width) - 0.5f;
    if (source_y < 0.0f) source_y = 0.0f;
    if (source_x < 0.0f) source_x = 0.0f;
    int y0 = int(source_y), x0 = int(source_x);
    int y1 = y0 + 1, x1 = x0 + 1;
    y0 = clamp(y0, 0, int(args.height) - 1);
    y1 = clamp(y1, 0, int(args.height) - 1);
    x0 = clamp(x0, 0, int(args.width) - 1);
    x1 = clamp(x1, 0, int(args.width) - 1);
    float wy = source_y - float(y0);
    float wx = source_x - float(x0);
    uint64_t plane = (uint64_t)args.height * args.width;
    uint64_t base = (uint64_t)frame * plane * channels;
    float top = input[base + ((uint64_t)y0 * args.width + x0) * channels + channel] *
                    (1.0f - wx) +
                input[base + ((uint64_t)y0 * args.width + x1) * channels + channel] * wx;
    float bottom = input[base + ((uint64_t)y1 * args.width + x0) * channels + channel] *
                       (1.0f - wx) +
                   input[base + ((uint64_t)y1 * args.width + x1) * channels + channel] * wx;
    output[gid] = top * (1.0f - wy) + bottom * wy;
}

/* 2D latent resizer: per-frame GroupNorm WITHOUT SiLU (ResBlockEmb out_norm).
 * Identical reduction layout to h3_vae_encoder_group_norm_silu_f32, but leaves
 * the affine result unactivated; the following modulate kernel applies SiLU. */
kernel void h3_up2d_group_norm_f32(
                            device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant vae_encoder_norm_args &args [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint rows = args.batch * args.depth * args.groups;
    if (row >= rows) return;
    uint channels_per_group = args.channels / args.groups;
    uint group_index = row % args.groups;
    uint temporal_plane = row / args.groups;
    uint elements = args.height * args.width * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group + index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        local += input[source];
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group + index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        float centered = input[source] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group + index % channels_per_group;
        size_t dest = ((size_t)temporal_plane * args.height * args.width +
                       spatial) * args.channels + channel;
        output[dest] = (input[dest] - mean) * inverse * weight[channel] + bias[channel];
    }
}

/* 2D latent resizer: per-element h = SiLU(h * (1 + scale[c]) + shift[c]).
 * Channels-last [frame*height*width][channels]; scale/shift are [channels].
 * This is the ResBlockEmb out_norm modulation followed by the out_layers SiLU. */
struct up2d_modulate_args {
    uint channels;
};
kernel void h3_up2d_modulate_f32(
                            device float *data [[buffer(0)]],
                            device const float *scale [[buffer(1)]],
                            device const float *shift [[buffer(2)]],
                            constant up2d_modulate_args &args [[buffer(3)]],
                            uint index [[thread_position_in_grid]]) {
    uint channel = index % args.channels;
    float value = data[index] * (1.0f + scale[channel]) + shift[channel];
    data[index] = value / (1.0f + exp(-value));
}

/* Sol-Attn, the training-free block-sparse attention mmh3 runs when a
 * sequence is long (arXiv 2607.24027), over the DiT's heads of 128.
 *
 * The sequence is cut into tiles of 64 consecutive tokens, and each query tile
 * attends token by token only the tiles it routes: its neighbours, the
 * conditioning prefix, and every tile whose pooled score clears tau standard
 * deviations of the query tile's pooled score distribution. The tiles it skips
 * still contribute one pooled term each, the mean key scored against the query
 * tile's mean key and carrying the summed values, weighted by the tile's
 * length, so the softmax covers the whole sequence at a fraction of the work.
 *
 * 1. h3_sparse_pool_bf16: per head and tile, the mean query, the mean key and
 *    the summed value.
 * 2. h3_sparse_center_keys_f32: per head, the mean and variance of the tile
 *    keys, which are then centered, so the pooled scores of unrelated tiles
 *    stay near zero.
 * 3. h3_sol_route_f32: per head and query tile, the pooled scores, the routed
 *    tiles in ascending order, and the merged softmax state of every skipped
 *    tile: its maximum, its weight sum and its weighted value sum.
 * 4. h3_sparse_attention_simdmat_bf16: attention over the routed tiles, merged
 *    with the pooled tail.
 *
 * A (head, query tile) row lives at head * tiles + tile. The tail of a row
 * holds 128 values, then its maximum and its weight sum. `starts` and
 * `lengths` are implicit: Sol-Attn tiles are exactly 64 tokens from a multiple
 * of 64, and only the last one can be shorter.
 */
constant constexpr uint h3_sparse_head = 128;
constant constexpr uint h3_sparse_block = 64;
/* Tiles a routing threadgroup scores in threadgroup memory. 2048 tiles are
 * 131072 tokens, far past the longest sequence the DiT runs. */
constant constexpr uint h3_sparse_max_tiles = 2048;
constant constexpr uint h3_sparse_tail = h3_sparse_head + 2;

struct h3_sparse_args {
    uint32_t tokens;
    uint32_t heads;
    uint32_t tiles;
    /* Key tiles every query attends exactly: the text and audio prefix. */
    uint32_t sink_key_begin;
    uint32_t sink_key_end;
    /* Query tiles that attend every key exactly: the audio rows. */
    uint32_t sink_query_begin;
    uint32_t sink_query_end;
    float tau;
    float log2_scale;
    /* Q/K/V are [token,head,dim] when zero and [head,token,dim] when one.
     * The int8 and M5 NAX QKV paths write head-major tensors; without this
     * flag the sparse kernels read unrelated values and produce noise. */
    uint32_t head_major;
    /* 0 keeps Sol-Attn's tau * std threshold. Above zero selects Spark-style
     * fixed-budget routing: ceil(topk_ratio * tiles) key tiles per row by
     * pooled score, with the static exact tiles outside the budget. */
    float topk_ratio;
    /* 0: a tail tile weighs its softmax mass as log|B| per key (Sol-Attn and
     * Spark's "none"). 1: it weighs the log-sum-exp of the pooled key against
     * its own keys, i.e. the entropy of that within-tile softmax (Spark's
     * "bias_only"), and the value pool stops being scaled by the tile length.
     * Keep in sync with h3_sparse_args in h3_gpu.h. */
    uint32_t key_mass;
    /* 1: the sequence was reblocked, so the self/adjacent shortcut carries no
     * spatial meaning and the query rows are permuted. */
    uint32_t reblock;
    /* 1 computes the pooled tail for each real query in the attention kernel.
     * 0 retains the legacy query-tile tail. */
    uint32_t tail_query;
    /* Output layout: 0 row-major, 1 head-major. */
    uint32_t output_head_major;
    /* Fixed score-driven block budget; zero uses topk_ratio. */
    uint32_t topk_blocks;
    /* Opt-in global-anchor Reweight: virtual KV summaries use the mean query
     * over [video_begin, video_end), with their own anchor-softmax log-mass. */
    uint32_t reweight;
    uint32_t video_begin;
    uint32_t video_end;
};

/* Linear index into a Q/K/V tensor for one (token, head, dimension). */
inline uint64_t h3_sparse_qkv_index(uint32_t token, uint32_t head, uint32_t d,
                                    uint32_t heads, uint32_t tokens,
                                    uint32_t head_major) {
    return head_major
        ? (uint64_t)head * tokens * h3_sparse_head +
              (uint64_t)token * h3_sparse_head + d
        : (uint64_t)token * heads * h3_sparse_head +
              (uint64_t)head * h3_sparse_head + d;
}

inline float h3_sparse_tile_length(uint32_t tokens, uint tile) {
    return float(min(h3_sparse_block, tokens - tile * h3_sparse_block));
}

inline float h3_sparse_load(device const ushort *values, uint64_t index) {
    return h3_bf16_to_f32(values[index]);
}

/* The sum or the maximum over a threadgroup of eight SIMD groups, which every
 * thread gets. */
template <bool MAXIMUM>
inline float h3_sparse_reduce(float value, threadgroup float *scratch,
                              uint simd, uint lane) {
    value = MAXIMUM ? simd_max(value) : simd_sum(value);
    if (lane == 0) scratch[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* The eight partials are identical for every thread. Reduce them once in
     * SIMD0/lane0, preserving the original left-to-right arithmetic order. */
    if (simd == 0 && lane == 0) {
        float result = scratch[0];
        for (uint i = 1; i < 8; i++)
            result = MAXIMUM ? max(result, scratch[i]) : result + scratch[i];
        scratch[0] = result;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float result = scratch[0];
    /* Protect scratch[0] from the next reduction's SIMD0 write. */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

/* Sixteen heads a threadgroup, eight channels a thread.
 *
 * The original mapped one thread to one channel, so every load moved two bytes
 * and a 64-row tile cost a thread 192 dependent 16-bit loads. The pool was
 * therefore bandwidth-starved at a few percent of the GPU's ceiling — 0.53 s
 * per call at 768p, 38% of the whole sparse path, more than the attention
 * kernel itself. Reading eight channels per thread turns each load into 16
 * bytes: sixteen threads cover one head's 128 channels, so one 256-thread
 * group pools sixteen heads and the row loop feeds six independent float4
 * accumulators instead of three scalars. The arithmetic is unchanged, and so
 * is every value written. */
kernel void h3_sparse_pool_bf16(device const ushort *query [[buffer(0)]],
                                device const ushort *key [[buffer(1)]],
                                device const ushort *value [[buffer(2)]],
                                device float *pooled_query [[buffer(3)]],
                                device float *pooled_key [[buffer(4)]],
                                device float *pooled_value [[buffer(5)]],
                                constant h3_sparse_args &args [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint per_thread = 8;
    constexpr uint lanes_per_head = h3_sparse_head / per_thread;
    constexpr uint heads_per_group = 256 / lanes_per_head;
    const uint tiles = args.tiles, heads = args.heads;
    const uint tile = group % tiles;
    const uint head = group / tiles * heads_per_group + tid / lanes_per_head;
    const uint d = (tid % lanes_per_head) * per_thread;
    if (head >= heads) return;
    const uint start = tile * h3_sparse_block;
    const uint rows = min(h3_sparse_block, args.tokens - start);
    float4 qlo = float4(0.0f), qhi = float4(0.0f);
    float4 klo = float4(0.0f), khi = float4(0.0f);
    float4 vlo = float4(0.0f), vhi = float4(0.0f);
    for (uint r = 0; r < rows; r++) {
        const uint64_t at = h3_sparse_qkv_index(
            start + r, head, d, heads, args.tokens, args.head_major);
        qlo += h3_bf16x4_to_f32(*(const device ushort4 *)(query + at));
        qhi += h3_bf16x4_to_f32(*(const device ushort4 *)(query + at + 4));
        klo += h3_bf16x4_to_f32(*(const device ushort4 *)(key + at));
        khi += h3_bf16x4_to_f32(*(const device ushort4 *)(key + at + 4));
        vlo += h3_bf16x4_to_f32(*(const device ushort4 *)(value + at));
        vhi += h3_bf16x4_to_f32(*(const device ushort4 *)(value + at + 4));
    }
    const uint64_t out = ((uint64_t)head * tiles + tile) * h3_sparse_head + d;
    const float inverse = 1.0f / float(rows);
    *(device float4 *)(pooled_query + out) = qlo * inverse;
    *(device float4 *)(pooled_query + out + 4) = qhi * inverse;
    *(device float4 *)(pooled_key + out) = klo * inverse;
    *(device float4 *)(pooled_key + out + 4) = khi * inverse;
    /* The value pool is left un-normalised: the routing kernel multiplies it
     * by the softmax weights, and the tile length cancels in the final divide.
     */
    *(device float4 *)(pooled_value + out) = vlo;
    *(device float4 *)(pooled_value + out + 4) = vhi;
}

kernel void h3_sparse_center_keys_f32(
                                device float *pooled_key [[buffer(0)]],
                                device float *key_mean [[buffer(1)]],
                                device float *key_variance [[buffer(2)]],
                                constant h3_sparse_args &args [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    const uint tiles = args.tiles, heads = args.heads;
    const uint head = group * 2 + tid / h3_sparse_head;
    const uint d = tid % h3_sparse_head;
    if (head >= heads) return;
    device float *keys = pooled_key + (uint64_t)head * tiles * h3_sparse_head + d;
    float sum = 0.0f;
    for (uint t = 0; t < tiles; t++)
        sum += keys[(uint64_t)t * h3_sparse_head];
    const float mean = sum / float(tiles);
    float squares = 0.0f;
    for (uint t = 0; t < tiles; t++) {
        const float centered = keys[(uint64_t)t * h3_sparse_head] - mean;
        keys[(uint64_t)t * h3_sparse_head] = centered;
        squares = fma(centered, centered, squares);
    }
    key_mean[head * h3_sparse_head + d] = mean;
    key_variance[head * h3_sparse_head + d] = squares / float(tiles);
}

/* Convert query-tail summaries once per sparse call instead of once per query
 * tile in the attention kernel. The arithmetic order matches the old inline
 * conversion exactly, including Reweight's mean removal and entropy V scaling. */
kernel void h3_sparse_tail_cast_bf16(
                                device const float *pooled_key [[buffer(0)]],
                                device const float *pooled_value [[buffer(1)]],
                                device const float *key_mean [[buffer(2)]],
                                device ushort *tail_key [[buffer(3)]],
                                device ushort *tail_value [[buffer(4)]],
                                constant h3_sparse_args &args [[buffer(5)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    const uint total = args.heads * args.tiles * h3_sparse_head;
    const uint index = group * 256 + tid;
    if (index >= total) return;
    const uint d = index % h3_sparse_head;
    const uint row = index / h3_sparse_head;
    const uint tile = row % args.tiles;
    const uint head = row / args.tiles;
    const float length = h3_sparse_tile_length(args.tokens, tile);
    float k = pooled_key[index];
    float v = pooled_value[index];
    if (args.reweight) {
        k -= key_mean[head * h3_sparse_head + d];
    } else if (args.key_mass) {
        v /= length;
    }
    tail_key[index] = h3_f32_to_bf16(k);
    tail_value[index] = h3_f32_to_bf16(v);
}

/* Per-(head, tile) log-mass for the entropy tail: log sum_i exp(kbar . k_i /
 * sqrt(d)) - |kbar|^2 / sqrt(d), where kbar is the tile's mean key. By the
 * first-order expansion of log-sum-exp around q = kbar this is the block's
 * log-mass at the anchor kbar, and it equals the entropy of the within-tile
 * softmax (Spark's derivation, docs/spark_reweight_derivation.md). One SIMD
 * group per (head, tile): four channels a lane, one row at a time, so the
 * running log-sum-exp lives in two registers and the key tile is read once. */
kernel void h3_sparse_key_mass_f32(device const ushort *key [[buffer(0)]],
                                   device const float *pooled_key [[buffer(1)]],
                                   device float *key_mass [[buffer(2)]],
                                   constant h3_sparse_args &args [[buffer(3)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    const uint tiles = args.tiles, heads = args.heads;
    const uint head = group / tiles, tile = group % tiles;
    const uint start = tile * h3_sparse_block;
    const uint rows = min(h3_sparse_block, args.tokens - start);
    const uint d = lane * 4;
    if (head >= heads || rows == 0) return;
    const uint64_t base = (uint64_t)head * tiles * h3_sparse_head + d;
    const float4 kbar = *(device const float4 *)(pooled_key + base + (uint64_t)tile * h3_sparse_head);
    float maximum = -INFINITY, total = 0.0f;
    for (uint r = 0; r < rows; r++) {
        const uint64_t at = h3_sparse_qkv_index(start + r, head, d, heads,
                                                args.tokens, args.head_major);
        const float4 k = h3_bf16x4_to_f32(*(const device ushort4 *)(key + at));
        float partial = k.x * kbar.x + k.y * kbar.y + k.z * kbar.z + k.w * kbar.w;
        const float z = simd_sum(partial) * rsqrt(float(h3_sparse_head));
        const float next = max(maximum, z);
        total = total * exp(maximum - next) + exp(z - next);
        maximum = next;
    }
    const float norm = kbar.x * kbar.x + kbar.y * kbar.y +
                       kbar.z * kbar.z + kbar.w * kbar.w;
    const float self = simd_sum(norm) * rsqrt(float(h3_sparse_head));
    if (lane == 0)
        key_mass[(uint64_t)head * tiles + tile] = maximum + log(total) - self;
}

/* Spark-H3 global virtual-query Reweight. The anchor is the mean target-video
 * query. Each tile then becomes a virtual KV pair weighted by the softmax of
 * its keys around that anchor, with log-mass
 *   m + log2(sum exp2(score - m)) - scale * anchor . weighted_key.
 * This is the missing half of Spark's tail: plain tile means preserve mass but
 * not which keys inside an unrouted tile carry it. */
kernel void h3_sparse_reweight_anchor_bf16(
                                device const ushort *query [[buffer(0)]],
                                device float *anchor [[buffer(1)]],
                                constant h3_sparse_args &args [[buffer(2)]],
                                device const int *query_perm [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint per_thread = 8;
    constexpr uint lanes_per_head = h3_sparse_head / per_thread;
    constexpr uint heads_per_group = 256 / lanes_per_head;
    const uint head = group * heads_per_group + tid / lanes_per_head;
    const uint d = (tid % lanes_per_head) * per_thread;
    if (head >= args.heads) return;
    float4 lo = float4(0.0f), hi = float4(0.0f);
    uint selected = 0;
    const uint begin = args.reblock ? 0u : args.video_begin;
    const uint end = args.reblock ? args.tokens : args.video_end;
    for (uint token = begin; token < end; token++) {
        /* Reblocking moves video tokens across the original video boundary.
         * The official anchor is over original video Q, so select through the
         * new-row -> original-row permutation instead of a post-reblock slice. */
        const uint source = args.reblock
            ? uint(query_perm[(uint64_t)head * args.tokens + token]) : token;
        if (source < args.video_begin || source >= args.video_end) continue;
        const uint64_t at = h3_sparse_qkv_index(
            token, head, d, args.heads, args.tokens, args.head_major);
        lo += h3_bf16x4_to_f32(*(const device ushort4 *)(query + at));
        hi += h3_bf16x4_to_f32(*(const device ushort4 *)(query + at + 4));
        selected++;
    }
    const float inverse = 1.0f / float(max(selected, 1u));
    device float4 *out = (device float4 *)(anchor +
        (uint64_t)head * h3_sparse_head + d);
    *out = lo * inverse;
    out[1] = hi * inverse;
}

kernel void h3_sparse_reweight_summary_f32(
                                device const ushort *key [[buffer(0)]],
                                device const ushort *value [[buffer(1)]],
                                device const float *anchor [[buffer(2)]],
                                device float *weighted_key [[buffer(3)]],
                                device float *weighted_value [[buffer(4)]],
                                device float *weighted_mass [[buffer(5)]],
                                constant h3_sparse_args &args [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = args.tiles, heads = args.heads;
    const uint head = group / tiles, tile = group % tiles;
    const uint start = tile * h3_sparse_block;
    const uint rows = uint(h3_sparse_tile_length(args.tokens, tile));
    const uint d = lane * 4;
    const uint warp = tid / 32;
    threadgroup float scores[h3_sparse_block];
    threadgroup float dot_partial[h3_sparse_block * 4];
    threadgroup float score_max, denominator;
    const float4 a = *(device const float4 *)(anchor +
        (uint64_t)head * h3_sparse_head + d);

    /* Four warps cover four key rows per pass. Each warp reduces its dot over
     * all 128 channels; only lane zero publishes the row score. */
    for (uint r = warp; r < rows; r += 4) {
        const uint64_t at = h3_sparse_qkv_index(
            start + r, head, d, heads, args.tokens, args.head_major);
        const float4 k = h3_bf16x4_to_f32(*(const device ushort4 *)(key + at));
        const float partial = simd_sum(k.x * a.x + k.y * a.y +
                                      k.z * a.z + k.w * a.w);
        if (lane == 0) dot_partial[r * 4 + warp] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint r = 0; r < rows; r++) {
            const float dot = dot_partial[r * 4] + dot_partial[r * 4 + 1] +
                              dot_partial[r * 4 + 2] + dot_partial[r * 4 + 3];
            scores[r] = dot * args.log2_scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = -INFINITY;
        for (uint r = 0; r < rows; r++) m = max(m, scores[r]);
        float sum = 0.0f;
        for (uint r = 0; r < rows; r++) {
            scores[r] = exp2(scores[r] - m);
            sum += scores[r];
        }
        score_max = m;
        denominator = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 sk = float4(0.0f), sv = float4(0.0f);
    for (uint r = 0; r < rows; r++) {
        const uint64_t at = h3_sparse_qkv_index(
            start + r, head, d, heads, args.tokens, args.head_major);
        const float w = scores[r];
        sk += w * h3_bf16x4_to_f32(*(const device ushort4 *)(key + at));
        sv += w * h3_bf16x4_to_f32(*(const device ushort4 *)(value + at));
    }
    sk /= denominator;
    sv /= denominator;
    const uint64_t out = ((uint64_t)head * tiles + tile) * h3_sparse_head + d;
    *(device float4 *)(weighted_key + out) = sk;
    *(device float4 *)(weighted_value + out) = sv;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0) {
        float correction = 0.0f;
        const uint64_t base = (uint64_t)head * tiles * h3_sparse_head +
                              (uint64_t)tile * h3_sparse_head;
        for (uint channel = 0; channel < h3_sparse_head; channel++)
            correction += anchor[(uint64_t)head * h3_sparse_head + channel] *
                          weighted_key[base + channel];
        weighted_mass[(uint64_t)head * tiles + tile] =
            score_max + log2(denominator) - correction * args.log2_scale;
    }
}

/* scores[t] = (query . pooled[t]) * scale for every tile, a SIMD group a
 * tile at a time. */
inline void h3_sparse_pooled_scores(threadgroup const float *query,
                                    device const float *pooled, uint tiles,
                                    float scale, threadgroup float *scores,
                                    uint simd, uint lane) {
    for (uint t = simd; t < tiles; t += 8) {
        device const float *row = pooled + (uint64_t)t * h3_sparse_head;
        float partial = 0.0f;
        for (uint c = 0; c < h3_sparse_head; c += 32)
            partial += query[lane + c] * row[lane + c];
        const float score = simd_sum(partial) * scale;
        if (lane == 0) scores[t] = score;
    }
}

/* sum(weights[t] * values[t]) for this thread's dimension, the two halves of
 * the threadgroup taking every other tile. The first half answers. */
inline float h3_sparse_weighted_values(threadgroup const float *weights,
                                       device const float *values, uint tiles,
                                       threadgroup float *halves, uint tid) {
    const uint d = tid % h3_sparse_head;
    float sum = 0.0f;
    for (uint t = tid / h3_sparse_head; t < tiles; t += 2)
        sum = fma(weights[t], values[(uint64_t)t * h3_sparse_head + d], sum);
    if (tid >= h3_sparse_head) halves[d] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum + halves[d];
}

/* A threadgroup a query tile of one head. The scores are in log2 units. */
kernel void h3_sol_route_f32(device const float *pooled_query [[buffer(0)]],
                             device const float *pooled_key [[buffer(1)]],
                             device const float *pooled_value [[buffer(2)]],
                             device const float *key_variance [[buffer(3)]],
                             device ushort *routes [[buffer(4)]],
                             device float *counts [[buffer(5)]],
                             device float *tails [[buffer(6)]],
                             device const float *key_mass [[buffer(7)]],
                             constant h3_sparse_args &args [[buffer(8)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[h3_sparse_max_tiles];
    threadgroup uchar exact[h3_sparse_max_tiles];
    threadgroup float centroid[h3_sparse_head], halves[h3_sparse_head];
    threadgroup float scratch[8];
    const uint tiles = args.tiles;
    const float tau = args.tau, log2_scale = args.log2_scale;
    const uint query = group % tiles, head = group / tiles, row = group;
    const bool dense_query =
        query >= args.sink_query_begin && query < args.sink_query_end;

    float spread = 0.0f;
    if (tid < h3_sparse_head) {
        const float c = pooled_query[(uint64_t)row * h3_sparse_head + tid];
        centroid[tid] = c;
        spread = c * c * key_variance[head * h3_sparse_head + tid];
    }
    spread = h3_sparse_reduce<false>(spread, scratch, simd, lane);
    const float threshold = tau * sqrt(spread * log2_scale * log2_scale + 1e-6f);
    h3_sparse_pooled_scores(centroid,
                            pooled_key + (uint64_t)head * tiles * h3_sparse_head,
                            tiles, log2_scale, scores, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* The log-mass joins the score before routing, so the budget and the tail
     * weights see the same block estimate: q . kbar / sqrt(d) + m. */
    if (args.key_mass)
        for (uint t = tid; t < tiles; t += 256)
            scores[t] += key_mass[(uint64_t)head * tiles + t] * 1.4426950408889634f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -FLT_MAX;
    for (uint t = tid; t < tiles; t += 256) {
        const bool flag = dense_query || scores[t] > threshold ||
                          (!args.reblock &&
                           max(query, t) - min(query, t) <= 1) ||
                          (t >= args.sink_key_begin && t < args.sink_key_end);
        exact[t] = flag ? 1 : 0;
        if (!flag) maximum = max(maximum, scores[t]);
    }
    if (!args.tail_query) {
        maximum = h3_sparse_reduce<true>(maximum, scratch, simd, lane);
        float sum = 0.0f;
        for (uint t = tid; t < tiles; t += 256) {
            const float length = h3_sparse_tile_length(args.tokens, t);
            const float weight = exact[t] ? 0.0f : exp2(scores[t] - maximum);
            /* The value pool is the tile's unnormalised sum, so the tail value
             * needs the per-key weight. With log|B| mass the softmax weight of
             * the whole block is weight * |B|; with the entropy mass the block
             * already carries its own length, hence the divide. */
            const float value_weight = args.key_mass ? weight / length : weight;
            scores[t] = value_weight;
            sum = fma(value_weight, length, sum);
        }
        sum = h3_sparse_reduce<false>(sum, scratch, simd, lane);

        const float tail = h3_sparse_weighted_values(
            scores, pooled_value + (uint64_t)head * tiles * h3_sparse_head, tiles,
            halves, tid);
        device float *out = tails + (uint64_t)row * h3_sparse_tail;
        if (tid < h3_sparse_head) out[tid] = tail;
        if (tid == 0) {
            out[h3_sparse_head] = maximum;
            out[h3_sparse_head + 1] = sum;
        }
    }

    /* exact[] is written by all eight SIMD groups above and read only by SIMD 0
     * below. The tail branch supplies a barrier through h3_sparse_reduce(); when
     * tail_query is set that branch is skipped, so make the handoff explicit
     * here (as h3_topk_route_f32 does before its route scan). */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        device ushort *route = routes + (uint64_t)row * tiles;
        uint count = 0;
        for (uint first = 0; first < tiles; first += 32) {
            const uint t = first + lane;
            const uint flag = t < tiles && exact[t];
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag) route[count + before] = ushort(t);
            count += simd_sum(flag);
        }
        if (lane == 0) counts[row] = float(count);
    }
}

/* Spark-style fixed-budget routing. Sol-Attn's tau * std rule lets flat early
 * attention collapse most query rows into the tail, which costs more than dense
 * SDPA; a fixed budget avoids that. The budget is ceil(topk_ratio * tiles)
 * score-driven tiles per (head, query tile); the sink prefix, the self and
 * adjacent tiles, and dense query rows stay exact outside the budget, as in
 * Spark-H3's fixed Top-K configuration. Everything after the exact mask is
 * identical to h3_sol_route_f32, so routes/counts/tails and the attention
 * kernel are shared unchanged.
 *
 * The k-th largest score is found by bisection over the pooled scores (log2
 * units): 20 steps resolve a float score to well below the bf16 rounding of
 * the pool, and each step is one 256-thread reduction over the already-scored
 * threadgroup array. Twelve steps resolve the 2048-score range to 1/4096 of
 * its span, below the bf16 rounding of the pooled scores; twenty steps only
 * added ~9% to the full chain without changing a single route.
 */
kernel void h3_topk_route_f32(device const float *pooled_query [[buffer(0)]],
                              device const float *pooled_key [[buffer(1)]],
                              device const float *pooled_value [[buffer(2)]],
                              device const float *key_variance [[buffer(3)]],
                              device ushort *routes [[buffer(4)]],
                              device float *counts [[buffer(5)]],
                              device float *tails [[buffer(6)]],
                              device const float *key_mass [[buffer(7)]],
                              constant h3_sparse_args &args [[buffer(8)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[h3_sparse_max_tiles];
    threadgroup uchar exact[h3_sparse_max_tiles];
    threadgroup float centroid[h3_sparse_head], halves[h3_sparse_head];
    threadgroup float scratch[8];
    const uint tiles = args.tiles;
    const float log2_scale = args.log2_scale;
    const uint query = group % tiles, head = group / tiles, row = group;
    const bool dense_query =
        query >= args.sink_query_begin && query < args.sink_query_end;

    if (tid < h3_sparse_head)
        centroid[tid] = pooled_query[(uint64_t)row * h3_sparse_head + tid];
    /* h3_sparse_pooled_scores has no entry barrier: all eight SIMD groups read
     * the 128 centroid lanes. The tau kernel gets this barrier for free from
     * its preceding h3_sparse_reduce(spread); without it here, groups 1..7 can
     * read centroid before group 0 has filled it, and the race changes which
     * tiles the bisection routes (0.9% of route slots per launch). That tiny
     * difference is then amplified by the six-step diffusion into a different
     * image even at a fixed seed. */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h3_sparse_pooled_scores(centroid,
                            pooled_key + (uint64_t)head * tiles * h3_sparse_head,
                            tiles, log2_scale, scores, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* Same estimate as the tau kernel: the log-mass is part of the block
     * score for both the budget and the tail weights. */
    if (args.key_mass)
        for (uint t = tid; t < tiles; t += 256)
            scores[t] += key_mass[(uint64_t)head * tiles + t] * 1.4426950408889634f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < tiles; t += 256) {
        const bool flag = dense_query ||
                          (!args.reblock &&
                           max(query, t) - min(query, t) <= 1) ||
                          (t >= args.sink_key_begin && t < args.sink_key_end);
        exact[t] = flag ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint budget = args.topk_blocks
        ? min(args.topk_blocks, tiles) : (uint)ceil(args.topk_ratio * (float)tiles);
    if (budget > tiles) budget = tiles;
    const float need = dense_query ? 0.0f : (float)budget;
    float threshold = FLT_MAX;
    if (need > 0.0f) {
        float local_min = FLT_MAX, local_max = -FLT_MAX;
        for (uint t = tid; t < tiles; t += 256) {
            if (!exact[t]) {
                local_min = min(local_min, scores[t]);
                local_max = max(local_max, scores[t]);
            }
        }
        /* Low stays at the minimum when there are fewer eligible tiles than
         * the budget, which then selects every eligible tile below. */
        float low = -h3_sparse_reduce<true>(-local_min, scratch, simd, lane);
        float high = h3_sparse_reduce<true>(local_max, scratch, simd, lane);
        for (uint step = 0; step < 12; step++) {
            const float mid = 0.5f * (low + high);
            float above = 0.0f;
            for (uint t = tid; t < tiles; t += 256)
                if (!exact[t] && scores[t] > mid) above += 1.0f;
            above = h3_sparse_reduce<false>(above, scratch, simd, lane);
            if (above >= need) low = mid;
            else high = mid;
        }
        threshold = low;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < tiles; t += 256)
        if (!exact[t] && scores[t] >= threshold) exact[t] = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!args.tail_query) {
        float maximum = -FLT_MAX;
        for (uint t = tid; t < tiles; t += 256)
            if (!exact[t]) maximum = max(maximum, scores[t]);
        maximum = h3_sparse_reduce<true>(maximum, scratch, simd, lane);
        float sum = 0.0f;
        for (uint t = tid; t < tiles; t += 256) {
            const float length = h3_sparse_tile_length(args.tokens, t);
            const float weight = exact[t] ? 0.0f : exp2(scores[t] - maximum);
            /* The value pool is the tile's unnormalised sum, so the tail value
             * needs the per-key weight. With log|B| mass the softmax weight of
             * the whole block is weight * |B|; with the entropy mass the block
             * already carries its own length, hence the divide. */
            const float value_weight = args.key_mass ? weight / length : weight;
            scores[t] = value_weight;
            sum = fma(value_weight, length, sum);
        }
        sum = h3_sparse_reduce<false>(sum, scratch, simd, lane);

        const float tail = h3_sparse_weighted_values(
            scores, pooled_value + (uint64_t)head * tiles * h3_sparse_head, tiles,
            halves, tid);
        device float *out = tails + (uint64_t)row * h3_sparse_tail;
        if (tid < h3_sparse_head) out[tid] = tail;
        if (tid == 0) {
            out[h3_sparse_head] = maximum;
            out[h3_sparse_head + 1] = sum;
        }
    }

    if (simd == 0) {
        device ushort *route = routes + (uint64_t)row * tiles;
        uint count = 0;
        for (uint first = 0; first < tiles; first += 32) {
            const uint t = first + lane;
            const uint flag = t < tiles && exact[t];
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag) route[count + before] = ushort(t);
            count += simd_sum(flag);
        }
        if (lane == 0) counts[row] = float(count);
    }
}

/* ---------------------------- Spark-Attn reblock ----------------------------
 *
 * Reblock re-groups the video tokens so each 64-token attention tile holds
 * tokens that interact alike, then routes and summarises those tiles. The engine
 * measured it against dense attention on real Q/K/V (outputs/spark_full): at a
 * 10% budget it cuts the tail error by 34% in the median, but only when BOTH
 * sides move -- reblocking keys without queries, or queries without keys, is
 * worse than leaving the sequence alone. So `perm` is built twice, once for the
 * query layout and once for the key/value layout.
 *
 * The layout is a capacity-constrained binary tree. Every node owns a contiguous
 * run of a per-head index array; splitting a node assigns exactly
 * `left_leaves * 64` tokens to the left child, so every leaf is one full tile.
 * The split direction is the node's own first principal direction in the
 * second-moment space of the OPPOSITE side (K features use Q's second moment and
 * vice versa), which is Spark's M2 transform: x = k L_Q, L_Q L_Q^T = M2_Q.
 *
 * h3.c never materialises x. A projection of x onto v is a projection of k onto
 * L_Q v, and a matvec by X^T X is `L^T (sum z_i k_i)`, so every kernel below
 * touches the raw bf16 keys and one 128x128 factor per head. That keeps the
 * whole reblock pass to one extra read of K per tree level.
 */

struct h3_reblock_args {
    uint32_t tokens;
    uint32_t heads;
    /* First token of the reblocked region: the tile boundary after the text and
     * audio prefix, which stays put so the sink tiles keep their meaning. */
    uint32_t start;
    uint32_t region;
    uint32_t head_major;
    /* Active nodes per head at this level, and where their table entries begin. */
    uint32_t nodes;
    uint32_t node_base;
    /* Sample stride for the node statistics: 0 means every token of the node. */
    uint32_t stride;
    /* Tokens the tree actually partitions: leaves * 64. The remainder of the
     * region keeps its sequence position, so the copy-back must not touch it. */
    uint32_t span;
    float ridge;
};

/* M2 per head over the region, sampled: E[k k^T]. One threadgroup per head,
 * 256 threads, an 8x8 output block a thread, one sampled token staged in
 * threadgroup memory at a time. */
kernel void h3_reblock_m2_f32(device const ushort *key [[buffer(0)]],
                              device float *m2 [[buffer(1)]],
                              constant h3_reblock_args &args [[buffer(2)]],
                              uint head [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
    /* Eight rows per barrier pair. The old one-row loop paid two threadgroup
     * barriers per sampled token (2048 tokens per head at the M2 sampling
     * rate), which dominated this kernel on small canvases. */
    threadgroup float rows[8][h3_sparse_head];
    const uint rb = tid / 16, cb = tid % 16;
    float acc[64];
    for (uint i = 0; i < 64; i++) acc[i] = 0.0f;
    const uint count = (args.region + args.stride - 1) / args.stride;
    for (uint base = 0; base < count; base += 8) {
        const uint batch = min(8u, count - base);
        for (uint i = tid; i < 8 * h3_sparse_head; i += 256) {
            const uint k = i / h3_sparse_head, d = i % h3_sparse_head;
            float value = 0.0f;
            if (k < batch) {
                const uint token = args.start + (base + k) * args.stride;
                value = h3_sparse_load(key, h3_sparse_qkv_index(
                    token, head, d, args.heads, args.tokens, args.head_major));
            }
            rows[k][d] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < batch; k++) {
            float r[8], c[8];
            for (uint i = 0; i < 8; i++) {
                r[i] = rows[k][rb * 8 + i];
                c[i] = rows[k][cb * 8 + i];
            }
            for (uint i = 0; i < 8; i++)
                for (uint j = 0; j < 8; j++)
                    acc[i * 8 + j] = fma(r[i], c[j], acc[i * 8 + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *out = m2 + (uint64_t)head * h3_sparse_head * h3_sparse_head;
    /* A second moment, so the sample count has to come out: without it the
     * ridge and the factor are 500x the values numpy works with, which hides
     * every scale error in the reference comparison. */
    const float scale = 1.0f / float(max(count, 1u));
    for (uint i = 0; i < 8; i++)
        for (uint j = 0; j < 8; j++)
            out[(rb * 8 + i) * h3_sparse_head + cb * 8 + j] =
                acc[i * 8 + j] * scale;
}

/* Ridge plus in-place Cholesky: A <- L with L L^T = A + ridge * tr(A) / d * I.
 * 128 threads, one column a thread, the sequential sweep every dense factorisation
 * has; the per-head parallelism is across threadgroups. */
kernel void h3_reblock_cholesky_f32(device float *m2 [[buffer(0)]],
                                    constant h3_reblock_args &args [[buffer(1)]],
                                    uint head [[threadgroup_position_in_grid]],
                                    uint tid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    device float *a = m2 + (uint64_t)head * h3_sparse_head * h3_sparse_head;
    const uint d = tid;
    float trace = a[d * h3_sparse_head + d];
    trace = simd_sum(trace);
    threadgroup float partial[4];
    if (lane == 0) partial[simd] = trace;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trace = partial[0] + partial[1] + partial[2] + partial[3];
    const float ridge = args.ridge * trace / float(h3_sparse_head) + 1e-8f;
    for (uint j = 0; j < h3_sparse_head; j++) {
        if (d == j) {
            float sum = 0.0f;
            for (uint c = 0; c < j; c++)
                sum = fma(a[j * h3_sparse_head + c], a[j * h3_sparse_head + c],
                          sum);
            a[j * h3_sparse_head + j] =
                sqrt(max(a[j * h3_sparse_head + j] + ridge - sum, 1e-8f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d > j) {
            float sum = 0.0f;
            for (uint c = 0; c < j; c++)
                sum = fma(a[d * h3_sparse_head + c], a[j * h3_sparse_head + c],
                          sum);
            a[d * h3_sparse_head + j] =
                (a[d * h3_sparse_head + j] - sum) / a[j * h3_sparse_head + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* The sweep only writes the lower triangle; the upper one still holds the
     * original second moment, and `w = L v` reads whole rows, so it has to be
     * cleared or the split directions are noise. */
    for (uint c = d + 1; c < h3_sparse_head; c++)
        a[d * h3_sparse_head + c] = 0.0f;
}

/* Node initialisation, once per level: the mean of the node's sampled tokens in
 * raw-key space, the power-iteration seed v = 1/sqrt(d), and the first split
 * direction w = L v / bias = mean . w fused in. The seed makes the first
 * direction the node's mean-centred data direction rather than an axis; fusing
 * the direction pass removes one dispatch per level and side. */
kernel void h3_reblock_init_f32(device const ushort *key [[buffer(0)]],
                                device float *node_v [[buffer(1)]],
                                device float *node_mean [[buffer(2)]],
                                device const int *node_offset [[buffer(3)]],
                                device const int *node_count [[buffer(4)]],
                                device const int *idx [[buffer(5)]],
                                device const float *factor [[buffer(6)]],
                                device float *node_w [[buffer(7)]],
                                device float *node_bias [[buffer(8)]],
                                constant h3_reblock_args &args [[buffer(9)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    const uint head = group % args.heads, slot = group / args.heads;
    const int offset = node_offset[args.node_base + slot];
    const int count = node_count[args.node_base + slot];
    if (count <= 0 || count > int(args.region) || offset < 0 ||
        offset + count > int(args.region)) return;
    const uint64_t row = (uint64_t)head * args.nodes + slot;
    node_v[row * h3_sparse_head + tid] = rsqrt(float(h3_sparse_head));
    /* The node's members are wherever the previous level left them in `idx`,
     * not the sequence positions [offset, offset + count): reading the latter
     * silently summarised an unrelated token set at every level below the root. */
    const device int *members = idx + (uint64_t)head * args.region;
    const uint step = (uint)max(1u, args.stride);
    if (tid < 32) {
        const uint dim = tid * 4;
        float4 sum = float4(0.0f);
        uint taken = 0;
        for (int i = 0; i < count; i += (int)step) {
            const uint token = uint(members[offset + i]);
            const uint64_t at = h3_sparse_qkv_index(
                args.start + token, head, dim, args.heads, args.tokens,
                args.head_major);
            sum += h3_bf16x4_to_f32(*(const device ushort4 *)(key + at));
            taken++;
        }
        *(device float4 *)(node_mean + row * h3_sparse_head + dim) =
            sum / float(max(taken, 1u));
    }
    /* Fuse the first direction pass (formerly h3_reblock_direction_f32) into
     * init: w = L v and bias = mean . w. This removes one dispatch per level
     * and side, which is pure fixed cost on small canvases. */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float *l = factor + (uint64_t)head * h3_sparse_head *
                            h3_sparse_head;
    float w = 0.0f;
    for (uint c = 0; c < h3_sparse_head; c++)
        w = fma(l[tid * h3_sparse_head + c],
                node_v[row * h3_sparse_head + c], w);
    node_w[row * h3_sparse_head + tid] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bias = node_mean[row * h3_sparse_head + tid] *
                 node_w[row * h3_sparse_head + tid];
    threadgroup float partial[4];
    bias = simd_sum(bias);
    if (tid % 32 == 0) partial[tid / 32] = bias;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        node_bias[row] = partial[0] + partial[1] + partial[2] + partial[3];
}

/* w = L v and bias = mean . w: the split direction in raw-key space, so every
 * projection below is a dot product with the keys the engine already holds.
 * One threadgroup a node, a channel a thread. */
kernel void h3_reblock_direction_f32(device const float *factor [[buffer(0)]],
                                     device const float *node_v [[buffer(1)]],
                                     device float *node_w [[buffer(2)]],
                                     device float *node_bias [[buffer(3)]],
                                     device const float *node_mean [[buffer(4)]],
                                     device const int *node_count [[buffer(5)]],
                                     constant h3_reblock_args &args [[buffer(6)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
    const uint head = group % args.heads, slot = group / args.heads;
    const int span = node_count[args.node_base + slot];
    if (span <= 0 || span > int(args.region)) return;
    if (tid >= h3_sparse_head) return;
    const uint64_t row = (uint64_t)head * args.nodes + slot;
    const device float *l = factor + (uint64_t)head * h3_sparse_head *
                            h3_sparse_head;
    float w = 0.0f;
    for (uint c = 0; c < h3_sparse_head; c++)
        w = fma(l[tid * h3_sparse_head + c],
                node_v[row * h3_sparse_head + c], w);
    node_w[row * h3_sparse_head + tid] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bias = node_mean[row * h3_sparse_head + tid] *
                 node_w[row * h3_sparse_head + tid];
    threadgroup float partial[4];
    bias = simd_sum(bias);
    if (tid % 32 == 0) partial[tid / 32] = bias;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        node_bias[row] = partial[0] + partial[1] + partial[2] + partial[3];
}

/* z_i = (k_i - mean) . w for every token of every node. One thread a token, the
 * node found by a binary search over the level's offsets, which are sorted. */
kernel void h3_reblock_project_f32(device const ushort *key [[buffer(0)]],
                                   device const float *node_w [[buffer(1)]],
                                   device const float *node_bias [[buffer(2)]],
                                   device const int *node_offset [[buffer(3)]],
                                   device const int *node_count [[buffer(4)]],
                                   device float *projection [[buffer(5)]],
                                   device const int *idx [[buffer(6)]],
                                   constant h3_reblock_args &args [[buffer(7)]],
                                   uint gid [[thread_position_in_grid]]) {
    const uint position = gid % args.region, head = gid / args.region;
    if (head >= args.heads) return;
    /* The power-iteration passes only need the sampled tokens; the final pass
     * (stride 1) writes every position for the capacity cut. */
    if (args.stride > 1 && (position & (args.stride - 1u)) != 0) return;
    int low = 0, high = (int)args.nodes - 1, slot = -1;
    while (low <= high) {
        const int mid = (low + high) / 2;
        const int begin = node_offset[args.node_base + mid];
        const int end = begin + node_count[args.node_base + mid];
        if ((int)position < begin) high = mid - 1;
        else if ((int)position >= end) low = mid + 1;
        else { slot = mid; break; }
    }
    if (slot < 0) return;
    const uint64_t row = (uint64_t)head * args.nodes + slot;
    /* Position `p` of the layout holds token idx[p] of the sequence. */
    const uint token = uint(idx[(uint64_t)head * args.region + position]);
    const uint64_t at = h3_sparse_qkv_index(args.start + token, head, 0,
                                            args.heads, args.tokens,
                                            args.head_major);
    const device ushort *k = key + at;
    float z = 0.0f;
    for (uint c = 0; c < h3_sparse_head; c += 4) {
        const float4 value = h3_bf16x4_to_f32(*(const device ushort4 *)(k + c));
        const float4 w4 = *(device const float4 *)(node_w + row * h3_sparse_head + c);
        z = fma(value.x, w4.x, z);
        z = fma(value.y, w4.y, z);
        z = fma(value.z, w4.z, z);
        z = fma(value.w, w4.w, z);
    }
    projection[(uint64_t)head * args.tokens + args.start + position] =
        z - node_bias[row];
}

/* One power iteration: u = sum z_i (k_i - mean), v = normalize(L^T u),
 * w = L v, bias = mean . w. One threadgroup a node; four 128-lane subgroups
 * walk the node's sampled tokens in parallel (tid / 128 picks the subgroup,
 * tid % 128 the channel), then the four partial u vectors are summed. The
 * root used to serialize thousands of rows on one subgroup. */
kernel void h3_reblock_iterate_f32(device const ushort *key [[buffer(0)]],
                                   device const float *factor [[buffer(1)]],
                                   device const float *node_mean [[buffer(2)]],
                                   device const float *projection [[buffer(3)]],
                                   device float *node_v [[buffer(4)]],
                                   device float *node_w [[buffer(5)]],
                                   device float *node_bias [[buffer(6)]],
                                   device const int *node_offset [[buffer(7)]],
                                   device const int *node_count [[buffer(8)]],
                                   device const int *idx [[buffer(9)]],
                                   constant h3_reblock_args &args [[buffer(10)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]]) {
    const uint head = group % args.heads, slot = group / args.heads;
    const int offset = node_offset[args.node_base + slot];
    const int count = node_count[args.node_base + slot];
    if (count <= 0 || count > int(args.region) || offset < 0 ||
        offset + count > int(args.region)) return;
    if (tid >= h3_sparse_head) return;
    const uint sub = tid / 32;
    const uint dim = (tid % 32) * 4;
    const uint64_t row = (uint64_t)head * args.nodes + slot;
    const device float *mean = node_mean + row * h3_sparse_head;
    device const float *z = projection + (uint64_t)head * args.tokens +
                            args.start + offset;
    const device int *members = idx + (uint64_t)head * args.region;
    /* A node's direction is estimated from at most 512 sampled tokens: the
     * root would otherwise walk thousands of rows serially while its 128
     * channels wait on one coalesced load each step. Deep nodes are below the
     * budget and keep the caller's stride. The stride stays a multiple of
     * args.stride so every z[i] read here was written by project. */
    const uint base_step = (uint)max(1u, args.stride);
    uint step = base_step;
    if (count / (int)step > 512) {
        const uint needed = (uint)count / 512u;
        step = ((needed + base_step - 1u) / base_step) * base_step;
    }
    float4 u = float4(0.0f);
    for (int i = (int)(sub * step); i < count; i += (int)(4u * step)) {
        const float weight = z[i];
        const uint token = uint(members[offset + i]);
        const uint64_t at = h3_sparse_qkv_index(
            args.start + token, head, dim, args.heads, args.tokens,
            args.head_major);
        const float4 value = h3_bf16x4_to_f32(
            *(const device ushort4 *)(key + at));
        const float4 center = *(device const float4 *)(mean + dim);
        u = fma(weight, value - center, u);
    }
    threadgroup float tu_all[4][h3_sparse_head];
    threadgroup float tu[h3_sparse_head];
    threadgroup float tv[h3_sparse_head];
    threadgroup float scratch[4];
    tu_all[sub][dim] = u.x;
    tu_all[sub][dim + 1] = u.y;
    tu_all[sub][dim + 2] = u.z;
    tu_all[sub][dim + 3] = u.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < h3_sparse_head)
        tu[tid] = tu_all[0][tid] + tu_all[1][tid] + tu_all[2][tid] +
                  tu_all[3][tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float *l = factor + (uint64_t)head * h3_sparse_head *
                            h3_sparse_head;
    /* v = L^T u: column `dim` of the factor against the reduced u. */
    if (tid < h3_sparse_head) {
        float v = 0.0f;
        for (uint c = 0; c < h3_sparse_head; c++)
            v = fma(l[c * h3_sparse_head + tid], tu[c], v);
        tv[tid] = v;
        float norm = simd_sum(v * v);
        if (tid % 32 == 0) scratch[tid / 32] = norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < h3_sparse_head) {
        const float norm = sqrt(scratch[0] + scratch[1] + scratch[2] +
                                scratch[3]);
        float v = tv[tid];
        if (!(norm > 1e-12f)) v = rsqrt(float(h3_sparse_head));
        else v /= norm;
        node_v[row * h3_sparse_head + tid] = v;
        tv[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* w = L v, so the next projection pass only touches raw keys. */
    if (tid < h3_sparse_head) {
        float w = 0.0f;
        for (uint c = 0; c < h3_sparse_head; c++)
            w = fma(l[tid * h3_sparse_head + c], tv[c], w);
        node_w[row * h3_sparse_head + tid] = w;
        float bias = mean[tid] * w;
        bias = simd_sum(bias);
        if (tid % 32 == 0) scratch[tid / 32] = bias;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        node_bias[row] = scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

/* Capacity-exact stable partition of one node: the left child takes the
 * `left_cap` tokens with the largest projection, ties broken by position. The
 * threshold is the `left_cap`-th largest value found by bisection (no sort), and
 * tokens equal to it are accepted in index order until the child is full -- the
 * video latents contain long runs of identical rows, so a strict "greater than"
 * cut alone overflows the left child and corrupts the layout. */
kernel void h3_reblock_partition_f32(device const float *projection [[buffer(0)]],
                                     device const int *idx [[buffer(1)]],
                                     device int *tmp [[buffer(2)]],
                                     device const int *node_offset [[buffer(3)]],
                                     device const int *node_count [[buffer(4)]],
                                     device const int *node_left [[buffer(5)]],
                                     constant h3_reblock_args &args [[buffer(6)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group % args.heads, slot = group / args.heads;
    const int offset = node_offset[args.node_base + slot];
    const int count = node_count[args.node_base + slot];
    const int left_cap = node_left[args.node_base + slot];
    threadgroup float scratch[8];
    threadgroup uint above_scan[256], tie_scan[256];
    /* A layout table that disagrees with the canvas would otherwise turn the
     * chunk loop below into a multi-billion-iteration hang. */
    if (count <= 0 || count > int(args.region) || left_cap <= 0 ||
        left_cap >= count || offset < 0 || offset + count > int(args.region))
        return;
    device const float *z = projection + (uint64_t)head * args.tokens +
                            args.start + offset;
    device const int *source = idx + (uint64_t)head * args.region;
    device int *target = tmp + (uint64_t)head * args.region;
    /* Bisection for the largest value with #{z >= value} >= left_cap, i.e. the
     * left_cap-th largest projection. The bracket must be strict on both ends:
     * starting at the maximum leaves `high` outside the predicate whenever the
     * top value is not repeated, and the cut then picks nothing at all. */
    float low = -FLT_MAX, high = -FLT_MAX;
    for (int i = (int)tid; i < count; i += 256) high = max(high, z[i]);
    high = h3_sparse_reduce<true>(high, scratch, simd, lane) + 1.0f;
    for (int i = (int)tid; i < count; i += 256) low = max(low, -z[i]);
    low = -h3_sparse_reduce<true>(low, scratch, simd, lane) - 1.0f;
    const float need = float(left_cap);
    const float span = max(high - low, 1e-6f);
    for (uint step = 0; step < 40; step++) {
        const float mid = 0.5f * (low + high);
        /* The bracket has collapsed to adjacent floats: every further probe
         * rounds back to an endpoint, so `low` can no longer move. */
        if (mid <= low || mid >= high) break;
        float at_least = 0.0f;
        for (int i = (int)tid; i < count; i += 256)
            if (z[i] >= mid) at_least += 1.0f;
        at_least = h3_sparse_reduce<false>(at_least, scratch, simd, lane);
        if (at_least >= need) low = mid;
        else high = mid;
    }
    const float threshold = low;
    (void)span;
    /* Chunked stable partition: a thread owns count/256 consecutive tokens. */
    const uint chunk = (uint(count) + 255u) / 256u;
    const uint begin = (uint)offset + tid * chunk;
    uint end = begin + chunk;
    if (end > uint(offset + count)) end = uint(offset + count);
    uint mine_above = 0, mine_tie = 0;
    for (uint i = begin; i < end; i++) {
        const float value = z[i - uint(offset)];
        if (value > threshold) mine_above++;
        else if (value == threshold) mine_tie++;
    }
    threadgroup uint above_counts[256], tie_counts[256];
    above_counts[tid] = mine_above;
    tie_counts[tid] = mine_tie;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint running = 0;
        for (uint i = 0; i < 256; i++) {
            above_scan[i] = running;
            running += above_counts[i];
        }
        running = 0;
        for (uint i = 0; i < 256; i++) {
            tie_scan[i] = running;
            running += tie_counts[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint above_total = above_scan[255] + above_counts[255];
    const int spare = left_cap - int(above_total);
    uint above_seen = 0, tie_seen = 0;
    for (uint i = begin; i < end; i++) {
        const uint item = uint(source[i]);
        const float value = z[i - uint(offset)];
        const uint local = i - uint(offset);
        bool left = false;
        uint rank = 0;
        if (value > threshold) {
            rank = above_scan[tid] + above_seen;
            left = true;
            above_seen++;
        } else if (value == threshold) {
            const uint tie_rank = tie_scan[tid] + tie_seen;
            tie_seen++;
            if (spare > 0 && tie_rank < uint(spare)) {
                rank = above_total + tie_rank;
                left = true;
            }
        }
        if (left) {
            target[(uint)offset + rank] = int(item);
        } else {
            const uint accepted = spare > 0 ? uint(spare) : 0u;
            const uint tied = tie_scan[tid] + tie_seen;
            const uint lefts_before = above_scan[tid] + above_seen +
                (tied < accepted ? tied : accepted);
            target[(uint)offset + uint(left_cap) + local - lefts_before] =
                int(item);
        }
    }
}

/* Copy the partitioned index array back, so every level reads one canonical
 * layout instead of ping-ponging two. */
kernel void h3_reblock_copy_idx(device int *idx [[buffer(0)]],
                                device const int *tmp [[buffer(1)]],
                                constant h3_reblock_args &args [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint position = gid % args.region, head = gid / args.region;
    if (head >= args.heads || position >= args.span) return;
    idx[(uint64_t)head * args.region + position] =
        tmp[(uint64_t)head * args.region + position];
}

/* Identity layout for one tree: idx[p] = p, the starting order every level
 * then refines by splitting. */
kernel void h3_reblock_reset_idx(device int *idx [[buffer(0)]],
                                 constant h3_reblock_args &args [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint position = gid % args.region, head = gid / args.region;
    if (head >= args.heads) return;
    idx[(uint64_t)head * args.region + position] = int(position);
}

/* Per-head identity permutation over the whole sequence, then the region's
 * leaves numbered in tree order: `perm[head][start + t] = start + idx[t]`. */
kernel void h3_reblock_perm_f32(device int *perm [[buffer(0)]],
                                device const int *idx [[buffer(1)]],
                                constant h3_reblock_args &args [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint token = gid % args.tokens, head = gid / args.tokens;
    if (head >= args.heads) return;
    const uint64_t row = (uint64_t)head * args.tokens + token;
    if (token < args.start || token >= args.start + args.region) {
        perm[row] = int(token);
        return;
    }
    perm[row] = int(args.start +
                    uint(idx[(uint64_t)head * args.region + token - args.start]));
}

/* Gather the reblocked rows: out[token][head][:] = in[perm[head][token]][head][:].
 * Threads are laid out one 16-byte chunk at a time so consecutive lanes read and
 * write contiguous halves of a row. */
kernel void h3_reblock_gather_bf16(device const ushort *source [[buffer(0)]],
                                   device ushort *target [[buffer(1)]],
                                   device const int *perm [[buffer(2)]],
                                   constant h3_reblock_args &args [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    constexpr uint chunks = h3_sparse_head / 8;   /* 16 bytes a chunk */
    const uint chunk = gid % chunks;
    const uint rest = gid / chunks;
    const uint token = rest % args.tokens, head = rest / args.tokens;
    if (head >= args.heads) return;
    const uint from = uint(perm[(uint64_t)head * args.tokens + token]);
    /* The permuted copy keeps the source layout (head-major QKV stays
     * head-major) so the sparse plan's recorded flag stays valid. */
    const uint64_t dst = h3_sparse_qkv_index(token, head, chunk * 8, args.heads,
                                             args.tokens, args.head_major);
    const uint64_t src = h3_sparse_qkv_index(from, head, chunk * 8, args.heads,
                                             args.tokens, args.head_major);
    *(device ushort4 *)(target + dst) = *(device const ushort4 *)(source + src);
    *(device ushort4 *)(target + dst + 4) = *(device const ushort4 *)(source + src + 4);
}

/* One-pass tensor-core sparse attention — the only sparse attention kernel.
 * Mirrors mmh3's mpp_sparse_attention_128 design within simdgroup_matrix: the
 * online-softmax output lives in PLAIN float2 registers (acc_reg), not in a
 * simdgroup_matrix, so the per-block rescale `acc_reg *= corr` persists
 * (thread_elements() writes to a matrix do not persist on this toolchain).
 * P is rounded to bf16 and V is read straight from device memory as bf16, so
 * P@V is a bf16xbf16 MMA with no f32 V staging and no second QK pass. The
 * ~0.4% bf16 rounding of P is far below the pooled-tail approximation error.
 * One threadgroup of 256 threads (8 SIMD groups) covers a 64-row query tile of
 * one head; each SIMD group handles eight query rows. Q/K/V are read through a
 * head-major-aware base pointer + row stride (the int8/NAX QKV paths write
 * head-major tensors); the output stays row-major [token,head,dim]. */
template <bool TAIL_QUERY>
inline void h3_sparse_attention_body(
                        device const ushort *query,
                        device const ushort *key,
                        device const ushort *value,
                        device ushort *output,
                        device const ushort *routes,
                        device const float *counts,
                        device const float *tails,
                        device const float *key_mean,
                        device const int *query_perm,
                        constant h3_sparse_args &args,
                        device const ushort *pooled_key,
                        device const ushort *pooled_value,
                        device const float *key_mass,
                        device const float *weighted_key,
                        device const float *weighted_value,
                        device const float *weighted_mass,
                        threadgroup bfloat (*pbuf)[64],
                        threadgroup bfloat (*kvbuf)[32 * h3_sparse_head],
                        threadgroup uchar *tail_exact,
                        threadgroup bfloat *tail_k,
                        threadgroup bfloat *tail_v,
                        uint group, uint tid, uint lane, uint simd) {
    /* K and V for one 32-key batch are staged once by the caller and then read
     * by all eight SIMD groups. The eight groups otherwise pull the same tile
     * from device memory independently; staging cuts that traffic by eight. */
    constexpr uint D = h3_sparse_head;
    const uint tiles = args.tiles, heads = args.heads;
    const uint head = group / tiles, tile = group % tiles;
    const uint qrow0 = tile * h3_sparse_block + simd * 8;
    const uint qbase = min(qrow0, args.tokens >= 8 ? args.tokens - 8 : 0u);
    const bool live = qrow0 < args.tokens;

    const uint row = head * tiles + tile;
    const uint lane_row = (lane % 8) / 2 + (lane / 16) * 4;
    const uint col_base = ((lane % 16) / 8) * 4 + (lane % 2) * 2;
    const float scale = args.log2_scale;
    const bool hm = args.head_major != 0;

    const ulong head_off = hm ? (ulong)head * args.tokens * D : 0;
    const device bfloat *q = (const device bfloat *)query + head_off;
    const ulong row_stride = hm ? (ulong)D : (ulong)heads * D;
    const ulong kvcol = hm ? 0 : (ulong)head * D;

    simdgroup_bfloat8x8 qmat[16];
    for (uint j = 0; j < 16; j++)
        simdgroup_load(qmat[j], q, row_stride,
                       ulong2(kvcol + j * 8, qbase), false);

    float offset = 0.0f;
    for (uint j = 0; j < 16; j++) {
        auto qe = qmat[j].thread_elements();
        const uint d0 = j * 8 + col_base;
        offset += float(qe.x) * key_mean[head * D + d0] +
                  float(qe.y) * key_mean[head * D + d0 + 1];
    }
    offset += simd_shuffle_xor(offset, (ushort)1);
    offset += simd_shuffle_xor(offset, (ushort)8);
    offset *= scale;

    /* Output fragments in plain registers so the online-softmax rescale
     * persists; each lane holds its row's two columns of every 8-dim block. */
    float2 acc_reg[16];
    for (uint j = 0; j < 16; j++) acc_reg[j] = float2(0.0f);
    float m = -INFINITY, s = 0.0f;

    /* Query-granularity tail (ComfyUI Spark's default). The legacy route pass
     * writes one tail per 64-query tile from the pooled query. Here each real
     * query scores every pooled key itself. Work stays O(tiles), not O(tokens^2),
     * and the result is merged immediately: no [head][token][128] tail buffer. */
    float tail_m = -INFINITY, tail_s = 0.0f;
    float2 tail_reg[16];
    for (uint j = 0; j < 16; j++) tail_reg[j] = float2(0.0f);
    if constexpr (TAIL_QUERY) {
        for (uint t = tid; t < h3_sparse_max_tiles; t += 256)
            tail_exact[t] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint route_count = uint(counts[row]);
        device const ushort *tail_route = routes + (uint64_t)row * tiles;
        for (uint i = tid; i < route_count; i += 256)
            tail_exact[uint(tail_route[i])] = 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const bfloat *pk = (device const bfloat *)pooled_key +
            (uint64_t)head * tiles * D;
        device const bfloat *pv = (device const bfloat *)pooled_value +
            (uint64_t)head * tiles * D;
        device const float *mass = (args.reweight ? weighted_mass : key_mass) +
            (uint64_t)head * tiles;
        for (uint tb = 0; tb < tiles; tb += 8) {
            /* Tail K/V were converted once by h3_sparse_tail_cast_bf16. Stage
             * eight BF16 tiles for this query tile's tensor-core QK/PV. */
            for (uint i = tid; i < 8 * D; i += 256) {
                const uint t = tb + i / D;
                tail_k[i] = t < tiles ? pk[(uint64_t)tb * D + i] : bfloat(0.0f);
                tail_v[i] = t < tiles ? pv[(uint64_t)tb * D + i] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> score0 =
                make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> score1 =
                make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> score2 =
                make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> score3 =
                make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_bfloat8x8 km;
            for (uint j = 0; j < 16; j += 4) {
                simdgroup_load(km, tail_k, D, ulong2(j * 8, 0), true);
                simdgroup_multiply_accumulate(score0, qmat[j], km, score0);
                simdgroup_load(km, tail_k, D, ulong2((j + 1) * 8, 0), true);
                simdgroup_multiply_accumulate(score1, qmat[j + 1], km, score1);
                simdgroup_load(km, tail_k, D, ulong2((j + 2) * 8, 0), true);
                simdgroup_multiply_accumulate(score2, qmat[j + 2], km, score2);
                simdgroup_load(km, tail_k, D, ulong2((j + 3) * 8, 0), true);
                simdgroup_multiply_accumulate(score3, qmat[j + 3], km, score3);
            }
            const auto e0 = score0.thread_elements();
            const auto e1 = score1.thread_elements();
            const auto e2 = score2.thread_elements();
            const auto e3 = score3.thread_elements();
            const uint tc0 = tb + col_base, tc1 = tc0 + 1;
            /* The exact branch is centered by q . key_mean. Keep the pooled
             * branch in that same score origin: adding the offset here would
             * make the two online-softmax states incomparable at merge time. */
            float v0 = (e0.x + e1.x + e2.x + e3.x) * scale;
            float v1 = (e0.y + e1.y + e2.y + e3.y) * scale;
            if (args.reweight || args.key_mass) {
                if (tc0 < tiles) v0 += mass[tc0] * 1.4426950408889634f;
                if (tc1 < tiles) v1 += mass[tc1] * 1.4426950408889634f;
            }
            if (tc0 >= tiles || tail_exact[tc0]) v0 = -INFINITY;
            if (tc1 >= tiles || tail_exact[tc1]) v1 = -INFINITY;
            float lm = max(v0, v1);
            lm = max(lm, simd_shuffle_xor(lm, (ushort)1));
            lm = max(lm, simd_shuffle_xor(lm, (ushort)8));
            const float nm = max(tail_m, lm);
            const float shift = nm == -INFINITY ? 0.0f : nm;
            const float corr = tail_m == -INFINITY ? 0.0f : exp2(tail_m - shift);
            const float p0 = exp2(v0 - shift), p1 = exp2(v1 - shift);
            float ls = args.reweight || args.key_mass ? p0 + p1 :
                p0 * h3_sparse_tile_length(args.tokens, tc0) +
                p1 * h3_sparse_tile_length(args.tokens, tc1);
            ls += simd_shuffle_xor(ls, (ushort)1);
            ls += simd_shuffle_xor(ls, (ushort)8);
            tail_s = tail_s * corr + ls;
            tail_m = nm;
            for (uint j = 0; j < 16; j++) tail_reg[j] *= corr;
            pbuf[simd][lane_row * 8 + col_base] = bfloat(p0);
            pbuf[simd][lane_row * 8 + col_base + 1] = bfloat(p1);
            /* pbuf[simd] is private to this SIMD group; no cross-group barrier
             * is needed before its own simdgroup_load. */
            simdgroup_bfloat8x8 pm;
            simdgroup_load(pm, pbuf[simd], 8, ulong2(0, 0), false);
            simdgroup_bfloat8x8 vm0, vm1, vm2, vm3;
            for (uint j = 0; j < 16; j += 4) {
                simdgroup_load(vm0, tail_v, D, ulong2(j * 8, 0), false);
                simdgroup_load(vm1, tail_v, D, ulong2((j + 1) * 8, 0), false);
                simdgroup_load(vm2, tail_v, D, ulong2((j + 2) * 8, 0), false);
                simdgroup_load(vm3, tail_v, D, ulong2((j + 3) * 8, 0), false);
                simdgroup_matrix<float, 8, 8> t0 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> t1 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> t2 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> t3 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(t0, pm, vm0, t0);
                simdgroup_multiply_accumulate(t1, pm, vm1, t1);
                simdgroup_multiply_accumulate(t2, pm, vm2, t2);
                simdgroup_multiply_accumulate(t3, pm, vm3, t3);
                const auto te0 = t0.thread_elements();
                const auto te1 = t1.thread_elements();
                const auto te2 = t2.thread_elements();
                const auto te3 = t3.thread_elements();
                tail_reg[j].x += te0.x; tail_reg[j].y += te0.y;
                tail_reg[j + 1].x += te1.x; tail_reg[j + 1].y += te1.y;
                tail_reg[j + 2].x += te2.x; tail_reg[j + 2].y += te2.y;
                tail_reg[j + 3].x += te3.x; tail_reg[j + 3].y += te3.y;
            }
            /* The encompassing barrier also protects tail_k/tail_v before the
             * next batch overwrites them. */
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device const ushort *route = routes + (uint64_t)row * tiles;
    for (uint entry = 0; entry < uint(counts[row]); entry++) {
        const uint ktile = uint(route[entry]);
        const uint kstart = ktile * h3_sparse_block;
        const uint nkey = uint(h3_sparse_tile_length(args.tokens, ktile));
        for (uint kb0 = 0; kb0 < nkey; kb0 += 32) {
            const uint nb = min(32u, nkey - kb0);
            /* 256 threads move 32 rows of 128 channels: eight threads to a
             * row, sixteen channels each, four 16-byte reads apiece. */
            const uint srow = tid / 8;
            const uint scol = (tid % 8) * 16;
            if (srow < nb) {
                const uint64_t at = h3_sparse_qkv_index(
                    kstart + kb0 + srow, head, scol, heads, args.tokens, hm);
                threadgroup ushort4 *kd =
                    (threadgroup ushort4 *)(kvbuf[0] + srow * D + scol);
                threadgroup ushort4 *vd =
                    (threadgroup ushort4 *)(kvbuf[1] + srow * D + scol);
                for (uint e = 0; e < 4; e++) {
                    kd[e] = *(const device ushort4 *)(key + at + e * 4);
                    vd[e] = *(const device ushort4 *)(value + at + e * 4);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kb = kb0; kb < kb0 + nb; kb += 8) {
                const uint kbb = kb - kb0;
                /* Four accumulators, not one: each MMA depends on the
                 * previous one when the chain is single, so the sixteen
                 * multiply-accumulates of the reduction serialise their
                 * latency. Four chains keep the tensor core fed. */
                simdgroup_matrix<float, 8, 8> score0 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> score1 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> score2 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> score3 =
                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_bfloat8x8 km;
                for (uint j = 0; j < 16; j += 4) {
                    simdgroup_load(km, kvbuf[0], D, ulong2(j * 8, kbb), true);
                    simdgroup_multiply_accumulate(score0, qmat[j], km, score0);
                    simdgroup_load(km, kvbuf[0], D, ulong2((j + 1) * 8, kbb),
                                   true);
                    simdgroup_multiply_accumulate(score1, qmat[j + 1], km,
                                                  score1);
                    simdgroup_load(km, kvbuf[0], D, ulong2((j + 2) * 8, kbb),
                                   true);
                    simdgroup_multiply_accumulate(score2, qmat[j + 2], km,
                                                  score2);
                    simdgroup_load(km, kvbuf[0], D, ulong2((j + 3) * 8, kbb),
                                   true);
                    simdgroup_multiply_accumulate(score3, qmat[j + 3], km,
                                                  score3);
                }
                /* Fold the four chains as scalars, never through
                 * thread_elements(): writing back to a matrix through that
                 * accessor does not persist on this toolchain, which silently
                 * drops three quarters of the reduction. */
                const auto e0 = score0.thread_elements();
                const auto e1 = score1.thread_elements();
                const auto e2 = score2.thread_elements();
                const auto e3 = score3.thread_elements();
                /* The staged batch holds `nb` keys, so the bound is the batch
                 * tail rather than the end of the sequence. */
                const uint kc0 = kbb + col_base, kc1 = kc0 + 1;
                const float raw0 = kc0 < nb ?
                    (e0.x + e1.x + e2.x + e3.x) * scale : -INFINITY;
                const float raw1 = kc1 < nb ?
                    (e0.y + e1.y + e2.y + e3.y) * scale : -INFINITY;
                const float v0 = raw0 - offset, v1 = raw1 - offset;
                float lm = max(v0, v1);
                lm = max(lm, simd_shuffle_xor(lm, (ushort)1));
                lm = max(lm, simd_shuffle_xor(lm, (ushort)8));
                const float nm = max(m, lm);
                const float shift = nm == -INFINITY ? 0.0f : nm;
                const float corr = m == -INFINITY ? 0.0f : exp2(m - shift);
                const float p0 = exp2(v0 - shift), p1 = exp2(v1 - shift);
                float ls = p0 + p1;
                ls += simd_shuffle_xor(ls, (ushort)1);
                ls += simd_shuffle_xor(ls, (ushort)8);
                s = s * corr + ls;
                m = nm;
                for (uint j = 0; j < 16; j++) acc_reg[j] *= corr;

                pbuf[simd][lane_row * 8 + col_base] = bfloat(p0);
                pbuf[simd][lane_row * 8 + col_base + 1] = bfloat(p1);
                /* pbuf[simd] is this group's own 64-element patch, so only
                 * the group's lanes have to agree on it. A threadgroup-wide
                 * barrier here made all eight groups wait for the slowest one
                 * 16 times per routed tile — the cost that survived after the
                 * K/V staging removed the bandwidth ceiling. */
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_bfloat8x8 pm;
                simdgroup_load(pm, pbuf[simd], 8, ulong2(0, 0), false);
                /* Four V fragments for the same reason as the QK side: one
                 * variable makes the four loads wait on each other. */
                simdgroup_bfloat8x8 vm0, vm1, vm2, vm3;
                for (uint j = 0; j < 16; j += 4) {
                    simdgroup_load(vm0, kvbuf[1], D, ulong2(j * 8, kbb), false);
                    simdgroup_load(vm1, kvbuf[1], D, ulong2((j + 1) * 8, kbb),
                                   false);
                    simdgroup_load(vm2, kvbuf[1], D, ulong2((j + 2) * 8, kbb),
                                   false);
                    simdgroup_load(vm3, kvbuf[1], D, ulong2((j + 3) * 8, kbb),
                                   false);
                    simdgroup_matrix<float, 8, 8> t0 =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> t1 =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> t2 =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> t3 =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(t0, pm, vm0, t0);
                    simdgroup_multiply_accumulate(t1, pm, vm1, t1);
                    simdgroup_multiply_accumulate(t2, pm, vm2, t2);
                    simdgroup_multiply_accumulate(t3, pm, vm3, t3);
                    const auto e0 = t0.thread_elements();
                    const auto e1 = t1.thread_elements();
                    const auto e2 = t2.thread_elements();
                    const auto e3 = t3.thread_elements();
                    acc_reg[j].x += e0.x; acc_reg[j].y += e0.y;
                    acc_reg[j + 1].x += e1.x; acc_reg[j + 1].y += e1.y;
                    acc_reg[j + 2].x += e2.x; acc_reg[j + 2].y += e2.y;
                    acc_reg[j + 3].x += e3.x; acc_reg[j + 3].y += e3.y;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            /* Nothing may overwrite the staged batch until every group is done
             * reading it. */
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device const float *tail = tails + (uint64_t)row * h3_sparse_tail;
    const uint token = qrow0 + lane_row;
    float merged, routed, pooled, denom;
    if constexpr (TAIL_QUERY) {
        merged = max(m, tail_m);
        routed = m == -INFINITY ? 0.0f : exp2(m - merged);
        pooled = tail_m == -INFINITY ? 0.0f : exp2(tail_m - merged);
        denom = s * routed + tail_s * pooled;
    } else {
        merged = max(m, tail[D]);
        routed = m == -INFINITY ? 0.0f : exp2(m - merged);
        pooled = tail[D] == -FLT_MAX ? 0.0f : exp2(tail[D] - merged);
        denom = s * routed + tail[D + 1] * pooled;
    }
    if (live && token < args.tokens) {
        /* A reblocked pass consumed permuted query rows, so the output row for
         * permuted token `t` is the token the layout came from. */
        const uint row_out = args.reblock
            ? uint(query_perm[(uint64_t)head * args.tokens + token]) : token;
        for (uint j = 0; j < 16; j++) {
            const uint d0 = j * 8 + col_base;
            const uint64_t at = args.output_head_major
                ? ((uint64_t)head * args.tokens + row_out) * D + d0
                : ((uint64_t)row_out * heads + head) * D + d0;
            float r0 = 0.0f, r1 = 0.0f;
            if (denom > 0.0f) {
                if constexpr (TAIL_QUERY) {
                    r0 = (acc_reg[j].x * routed + tail_reg[j].x * pooled) / denom;
                    r1 = (acc_reg[j].y * routed + tail_reg[j].y * pooled) / denom;
                } else {
                    r0 = (acc_reg[j].x * routed + tail[d0] * pooled) / denom;
                    r1 = (acc_reg[j].y * routed + tail[d0 + 1] * pooled) / denom;
                }
            }
            output[at] = h3_f32_to_bf16(r0);
            output[at + 1] = h3_f32_to_bf16(r1);
        }
    }
}

/* Compile-time specialization keeps the default legacy-tail kernel free of
 * query-tail's 16 float2 accumulators and 6 KiB threadgroup staging arrays. */
kernel void h3_sparse_attention_simdmat_bf16(
                        device const ushort *query [[buffer(0)]],
                        device const ushort *key [[buffer(1)]],
                        device const ushort *value [[buffer(2)]],
                        device ushort *output [[buffer(3)]],
                        device const ushort *routes [[buffer(4)]],
                        device const float *counts [[buffer(5)]],
                        device const float *tails [[buffer(6)]],
                        device const float *key_mean [[buffer(7)]],
                        device const int *query_perm [[buffer(8)]],
                        constant h3_sparse_args &args [[buffer(9)]],
                        device const ushort *pooled_key [[buffer(10)]],
                        device const ushort *pooled_value [[buffer(11)]],
                        device const float *key_mass [[buffer(12)]],
                        device const float *weighted_key [[buffer(13)]],
                        device const float *weighted_value [[buffer(14)]],
                        device const float *weighted_mass [[buffer(15)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = h3_sparse_head;
    threadgroup bfloat pbuf[8][64];
    threadgroup bfloat kvbuf[2][32 * D];
    h3_sparse_attention_body<false>(query, key, value, output, routes, counts,
        tails, key_mean, query_perm, args, pooled_key, pooled_value, key_mass,
        weighted_key, weighted_value, weighted_mass, pbuf, kvbuf,
        (threadgroup uchar *)0, (threadgroup bfloat *)0, (threadgroup bfloat *)0,
        group, tid, lane, simd);
}

kernel void h3_sparse_attention_tail_query_bf16(
                        device const ushort *query [[buffer(0)]],
                        device const ushort *key [[buffer(1)]],
                        device const ushort *value [[buffer(2)]],
                        device ushort *output [[buffer(3)]],
                        device const ushort *routes [[buffer(4)]],
                        device const float *counts [[buffer(5)]],
                        device const float *tails [[buffer(6)]],
                        device const float *key_mean [[buffer(7)]],
                        device const int *query_perm [[buffer(8)]],
                        constant h3_sparse_args &args [[buffer(9)]],
                        device const ushort *pooled_key [[buffer(10)]],
                        device const ushort *pooled_value [[buffer(11)]],
                        device const float *key_mass [[buffer(12)]],
                        device const float *weighted_key [[buffer(13)]],
                        device const float *weighted_value [[buffer(14)]],
                        device const float *weighted_mass [[buffer(15)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = h3_sparse_head;
    threadgroup bfloat pbuf[8][64];
    threadgroup bfloat kvbuf[2][32 * D];
    threadgroup uchar tail_exact[h3_sparse_max_tiles];
    threadgroup bfloat tail_k[8 * D], tail_v[8 * D];
    h3_sparse_attention_body<true>(query, key, value, output, routes, counts,
        tails, key_mean, query_perm, args, pooled_key, pooled_value, key_mass,
        weighted_key, weighted_value, weighted_mass, pbuf, kvbuf,
        tail_exact, tail_k, tail_v, group, tid, lane, simd);
}
