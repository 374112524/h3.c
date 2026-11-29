#include "h3_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 2
#define COLUMNS 1024
#define BLOCK 128

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static float from_bf16(uint16_t bits) {
    uint32_t value = (uint32_t)bits << 16;
    float result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

static void fwht(float *values) {
    for (uint32_t stride = 1; stride < BLOCK; stride <<= 1)
        for (uint32_t base = 0; base < BLOCK; base += 2 * stride)
            for (uint32_t i = base; i < base + stride; i++) {
                float a = values[i];
                float b = values[i + stride];
                values[i] = a + b;
                values[i + stride] = a - b;
            }
}

static int test_qkv_rotation(void) {
    const uint32_t rows = 1, columns = 5376;
    const size_t count = (size_t)rows * columns;
    uint16_t *input = malloc(count * sizeof(*input));
    uint16_t *output = malloc(count * sizeof(*output));
    if (!input || !output) return 1;
    for (uint32_t column = 0; column < columns; column++) {
        float value = (column % BLOCK) == 0 ? 32.0f :
            sinf((float)column * 0.13f) * 0.2f;
        input[column] = to_bf16(value);
    }
    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "FAIL tests/test_hadamard.c QKV: %s\n", error);
        return 1;
    }
    h3_gpu_tensor *weight = h3_gpu_tensor_from_bf16(gpu, input, count);
    if (!weight || !h3_gpu_tensor_write_bf16(weight, input, count) ||
        !h3_gpu_begin(gpu) ||
        !h3_gpu_hadamard_rotate_bf16_qkv(gpu, weight, rows, columns) ||
        !h3_gpu_submit(gpu) ||
        !h3_gpu_tensor_read_bf16(weight, output, count)) {
        fprintf(stderr, "FAIL tests/test_hadamard.c QKV: %s\n",
                h3_gpu_error(gpu));
        return 1;
    }
    double max_error = 0.0, max_dot_error = 0.0;
    for (uint32_t block = 0; block < columns / BLOCK; block++) {
        float want[BLOCK], x[BLOCK], rx[BLOCK];
        double before = 0.0, after = 0.0;
        for (uint32_t i = 0; i < BLOCK; i++) {
            const uint32_t index = block * BLOCK + i;
            want[i] = from_bf16(input[index]);
            x[i] = rx[i] = sinf((float)i * 0.07f) +
                            ((i % 11) == 0 ? 1.5f : 0.0f);
            before += (double)x[i] * want[i];
        }
        fwht(want);
        fwht(rx);
        for (uint32_t i = 0; i < BLOCK; i++) {
            const uint32_t index = block * BLOCK + i;
            want[i] *= 1.0f / sqrtf((float)BLOCK);
            rx[i] *= 1.0f / sqrtf((float)BLOCK);
            float rounded = from_bf16(to_bf16(want[i]));
            double delta = fabs((double)from_bf16(output[index]) - rounded);
            if (delta > max_error) max_error = delta;
            after += (double)rx[i] * from_bf16(output[index]);
        }
        double dot_error = fabs(before - after) / fmax(1.0, fabs(before));
        if (dot_error > max_dot_error) max_dot_error = dot_error;
    }
    h3_gpu_tensor_free(weight);
    h3_gpu_free(gpu);
    free(input);
    free(output);
    if (max_error > 2e-3 || max_dot_error > 4e-3) {
        fprintf(stderr,
                "FAIL tests/test_hadamard.c QKV: value %.6g dot %.6g\n",
                max_error, max_dot_error);
        return 1;
    }
    printf("PASS tests/test_hadamard.c QKV: value %.6g dot %.6g\n",
           max_error, max_dot_error);
    return 0;
}

int main(void) {
    if (test_qkv_rotation()) return 1;
    const size_t count = (size_t)ROWS * COLUMNS;
    uint16_t *input = malloc(count * sizeof(*input));
    uint16_t *output = malloc(count * sizeof(*output));
    if (!input || !output) return 1;
    for (uint32_t row = 0; row < ROWS; row++)
        for (uint32_t column = 0; column < COLUMNS; column++) {
            float value = (column % BLOCK) == 0 ? 40.0f + (float)row :
                sinf((float)column * 0.17f + (float)row) * 0.25f;
            input[row * COLUMNS + column] = to_bf16(value);
        }

    char error[512] = {0};
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "FAIL tests/test_hadamard.c: %s\n", error);
        return 1;
    }
    h3_gpu_tensor *weight = h3_gpu_tensor_from_bf16(gpu, input, count);
    if (!weight || !h3_gpu_tensor_write_bf16(weight, input, count) ||
        !h3_gpu_begin(gpu) ||
        !h3_gpu_hadamard_rotate_bf16_blocks128(gpu, weight, ROWS, COLUMNS) ||
        !h3_gpu_submit(gpu) ||
        !h3_gpu_tensor_read_bf16(weight, output, count)) {
        fprintf(stderr, "FAIL tests/test_hadamard.c: %s\n", h3_gpu_error(gpu));
        return 1;
    }

    double max_error = 0.0;
    double max_dot_error = 0.0;
    for (uint32_t row = 0; row < ROWS; row++) {
        float x[BLOCK], rx[BLOCK];
        for (uint32_t i = 0; i < BLOCK; i++)
            x[i] = rx[i] = sinf((float)i * 0.11f + (float)row) +
                               ((i % 17) == 0 ? 2.0f : 0.0f);
        fwht(rx);
        for (uint32_t i = 0; i < BLOCK; i++) rx[i] *= 1.0f / sqrtf((float)BLOCK);
        for (uint32_t block = 0; block < COLUMNS / BLOCK; block++) {
            float want[BLOCK], rw[BLOCK];
            double before = 0.0, after = 0.0;
            for (uint32_t i = 0; i < BLOCK; i++) {
                const uint32_t index = row * COLUMNS + block * BLOCK + i;
                want[i] = rw[i] = from_bf16(input[index]);
                before += (double)x[i] * want[i];
            }
            fwht(rw);
            for (uint32_t i = 0; i < BLOCK; i++) {
                const uint32_t index = row * COLUMNS + block * BLOCK + i;
                rw[i] *= 1.0f / sqrtf((float)BLOCK);
                float rounded = from_bf16(to_bf16(rw[i]));
                double delta = fabs((double)from_bf16(output[index]) - rounded);
                if (delta > max_error) max_error = delta;
                after += (double)rx[i] * from_bf16(output[index]);
            }
            double dot_error = fabs(before - after) /
                               fmax(1.0, fabs(before));
            if (dot_error > max_dot_error) max_dot_error = dot_error;
        }
    }
    h3_gpu_tensor_free(weight);
    h3_gpu_free(gpu);
    free(input);
    free(output);
    if (max_error > 2e-3 || max_dot_error > 2e-3) {
        fprintf(stderr,
                "FAIL tests/test_hadamard.c: max value error %.6g, dot error %.6g\n",
                max_error, max_dot_error);
        return 1;
    }
    printf("PASS tests/test_hadamard.c: max value error %.6g, dot error %.6g\n",
           max_error, max_dot_error);
    return 0;
}
