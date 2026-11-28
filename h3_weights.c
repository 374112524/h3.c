#include "h3_weights.h"

#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int safetensors_name(const char *name) {
    static const char suffix[] = ".safetensors";
    size_t length = strlen(name);
    return length > sizeof(suffix) - 1 &&
           strcmp(name + length - (sizeof(suffix) - 1), suffix) == 0;
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    struct stat path_status;
    if (stat(directory, &path_status) == 0 && S_ISREG(path_status.st_mode)) {
        h3_weight_store *store = calloc(1, sizeof(*store));
        if (!store) {
            fail(error, error_size, "out of memory creating weight store");
            return NULL;
        }
        store->headers = calloc(1, sizeof(*store->headers));
        if (!store->headers) {
            h3_weight_store_free(store);
            fail(error, error_size, "out of memory creating weight store");
            return NULL;
        }
        store->count = 1;
        char detail[384];
        if (!h3_st_read_header(directory, &store->headers[0], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            h3_weight_store_free(store);
            return NULL;
        }
        return store;
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!safetensors_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count) {
        fail(error, error_size, "no safetensors shards in %s", directory);
        free(paths);
        return NULL;
    }
    qsort(paths, count, sizeof(*paths), compare_paths);
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        if (!h3_st_read_header(paths[index], &store->headers[index], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    return store;
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    for (size_t index = 0; index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    return NULL;
}

const char *h3_weight_store_path(const h3_weight_store *store, size_t index) {
    if (!store || index >= store->count || !store->headers[index].path)
        return NULL;
    return store->headers[index].path;
}

/* Finds a tensor and validates its dtype, rank and shape. */
static int find_validated(const h3_weight_store *store, const char *name,
                          int ndim, const uint64_t *shape, h3_dtype dtype,
                          const h3_st_header **header,
                          const h3_st_tensor **tensor, size_t *elements_out,
                          char *error, size_t error_size) {
    *header = NULL;
    *tensor = h3_weight_find(store, name, header);
    if (!*tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return 0;
    }
    if ((*tensor)->dtype != H3_DTYPE_UNKNOWN && (*tensor)->dtype != dtype) {
        fail(error, error_size, "weight %s has dtype/rank %s/%d, expected %s/%d",
             name, h3_dtype_name((*tensor)->dtype), (*tensor)->ndim,
             h3_dtype_name(dtype), ndim);
        return 0;
    }
    if ((*tensor)->ndim != ndim) {
        fail(error, error_size, "weight %s has rank %d, expected %d",
             name, (*tensor)->ndim, ndim);
        return 0;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if ((*tensor)->shape[dimension] != shape[dimension]) {
            fail(error, error_size, "weight %s shape mismatch at dimension %d",
                 name, dimension);
            return 0;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return 0;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process", name);
        return 0;
    }
    *elements_out = (size_t)elements;
    return 1;
}

static h3_gpu_tensor *load_tensor(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape, h3_dtype dtype,
                                  char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = NULL;
    size_t elements = 0;
    if (!find_validated(store, name, ndim, shape, dtype, &header, &tensor,
                        &elements, error, error_size))
        return NULL;
    h3_gpu_tensor *result = dtype == H3_DTYPE_BF16 ?
        h3_gpu_tensor_load_bf16(gpu, header->path, tensor->file_offset,
                                elements) :
        h3_gpu_tensor_load_f32(gpu, header->path, tensor->file_offset,
                               elements);
    if (!result) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

/* Round-to-nearest-even, matching h3_f32_to_bf16 in the shaders. */
static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

/* Reads an F32 payload straight into a BF16 shared buffer. The conversion runs
 * on the host in fixed-size chunks, so a large weight never occupies both an
 * F32 and a BF16 buffer on the GPU, and the round-to-nearest-even rule is the
 * same one the Metal cast kernel applies. */
h3_gpu_tensor *h3_weight_load_f32_as_bf16(const h3_weight_store *store,
                                          h3_gpu *gpu, const char *name,
                                          int ndim, const uint64_t *shape,
                                          char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = NULL;
    size_t elements = 0;
    if (!find_validated(store, name, ndim, shape, H3_DTYPE_F32, &header,
                        &tensor, &elements, error, error_size))
        return NULL;
    if (elements > SIZE_MAX / sizeof(uint16_t)) {
        fail(error, error_size, "weight %s is too large to convert", name);
        return NULL;
    }
    enum { CHUNK_ELEMENTS = 1u << 23 };
    uint16_t *values = malloc(elements * sizeof(*values));
    float *scratch = malloc((size_t)CHUNK_ELEMENTS * sizeof(*scratch));
    if (!values || !scratch) {
        free(values);
        free(scratch);
        fail(error, error_size, "out of memory converting %s to BF16", name);
        return NULL;
    }
    if (!elements) {
        free(values);
        free(scratch);
        fail(error, error_size, "weight %s is empty", name);
        return NULL;
    }
    int ok = 1;
    for (size_t done = 0; ok && done < elements; ) {
        size_t count = elements - done < (size_t)CHUNK_ELEMENTS ?
            elements - done : (size_t)CHUNK_ELEMENTS;
        ok = h3_st_read_data_range(header, tensor,
                                   (uint64_t)done * sizeof(float), scratch,
                                   count * sizeof(float), error, error_size);
        for (size_t index = 0; ok && index < count; index++)
            values[done + index] = f32_to_bf16(scratch[index]);
        done += count;
    }
    free(scratch);
    h3_gpu_tensor *result = ok ?
        h3_gpu_tensor_from_bf16(gpu, values, elements) : NULL;
    free(values);
    if (!result && ok)
        fail(error, error_size, "cannot upload %s: %s", name, h3_gpu_error(gpu));
    return result;
}

h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_BF16,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                       error, error_size);
}

static float bf16_to_f32(uint16_t bits) {
    uint32_t value = (uint32_t)bits << 16;
    float result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

static float f16_to_f32(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exponent = (bits >> 10) & 0x1fu;
    uint32_t mantissa = bits & 0x3ffu;
    uint32_t value;
    if (exponent == 0) {
        if (!mantissa) {
            value = sign;
        } else {
            exponent = 127 - 15 + 1;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3ffu;
            value = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        value = sign | 0x7f800000u | (mantissa << 13);
    } else {
        value = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

int h3_weight_read_f32(const h3_weight_store *store, const char *name,
                       int ndim, const uint64_t *shape, float **values,
                       char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = NULL;
    size_t elements = 0;
    if (!values) return 0;
    *values = NULL;
    if (!find_validated(store, name, ndim, shape, H3_DTYPE_UNKNOWN, &header,
                        &tensor, &elements, error, error_size))
        return 0;
    if (!elements || elements > SIZE_MAX / sizeof(float)) {
        fail(error, error_size, "weight %s has an invalid element count", name);
        return 0;
    }
    float *data = malloc(elements * sizeof(*data));
    if (!data) {
        fail(error, error_size, "out of memory reading %s", name);
        return 0;
    }
    if (tensor->dtype == H3_DTYPE_F32) {
        if (!h3_st_read_data(header, tensor, data, elements * sizeof(*data),
                             error, error_size)) {
            free(data);
            return 0;
        }
    } else if (tensor->dtype == H3_DTYPE_BF16 || tensor->dtype == H3_DTYPE_F16) {
        uint16_t *raw = malloc(elements * sizeof(*raw));
        if (!raw) {
            free(data);
            fail(error, error_size, "out of memory reading %s", name);
            return 0;
        }
        if (!h3_st_read_data(header, tensor, raw,
                             elements * sizeof(*raw), error, error_size)) {
            free(raw);
            free(data);
            return 0;
        }
        for (size_t index = 0; index < elements; index++)
            data[index] = tensor->dtype == H3_DTYPE_BF16 ?
                bf16_to_f32(raw[index]) : f16_to_f32(raw[index]);
        free(raw);
    } else {
        free(data);
        fail(error, error_size, "weight %s must be F32, BF16 or F16", name);
        return 0;
    }
    *values = data;
    return 1;
}
