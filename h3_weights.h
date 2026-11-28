#ifndef H3_WEIGHTS_H
#define H3_WEIGHTS_H

#include "h3_gpu.h"
#include "h3_safetensors.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_weight_store h3_weight_store;

/* Open every safetensors header in a component directory without reading
 * tensor payloads. */
h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size);
void h3_weight_store_free(h3_weight_store *store);
size_t h3_weight_store_shards(const h3_weight_store *store);

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header);
/* Path of one shard, for cache keys that must notice a replaced checkpoint. */
const char *h3_weight_store_path(const h3_weight_store *store, size_t index);

/* Validate an exact BF16 shape, allocate a shared Metal buffer, and read the
 * payload directly into that buffer with no intermediate host allocation. */
h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size);
h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size);
int h3_weight_read_f32(const h3_weight_store *store, const char *name,
                       int ndim, const uint64_t *shape, float **values,
                       char *error, size_t error_size);
/* Load an F32 payload directly as BF16, converting on the host while reading
 * so the GPU never holds both representations. */
h3_gpu_tensor *h3_weight_load_f32_as_bf16(const h3_weight_store *store,
                                          h3_gpu *gpu, const char *name,
                                          int ndim, const uint64_t *shape,
                                          char *error, size_t error_size);

#endif
