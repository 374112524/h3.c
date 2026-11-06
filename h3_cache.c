#include "h3_cache.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint64_t cache_hash_update(uint64_t hash, const void *data, size_t size) {
    const unsigned char *bytes = data;
    for (size_t index = 0; index < size; index++) {
        hash ^= bytes[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static uint64_t cache_hash_text(uint64_t hash, const char *text) {
    if (!text) text = "";
    return cache_hash_update(hash, text, strlen(text));
}

static uint64_t cache_hash_number(uint64_t hash, long long value) {
    return cache_hash_update(hash, &value, sizeof(value));
}

static int cache_root(const char *base, const char *namespace_text,
                      uint64_t *hash, char *directory, size_t size) {
    if (!directory || !size || !base || !*base || strlen(base) + 32 > size)
        return 0;
    *hash = cache_hash_text(UINT64_C(1469598103934665603), namespace_text);
    return 1;
}

int h3_cache_base_dir(const char *base_env, char *directory, size_t size) {
    if (!directory || !size) return 0;
    const char *base = base_env ? getenv(base_env) : NULL;
    if (base && *base) return snprintf(directory, size, "%s", base) < (int)size;
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) return snprintf(directory, size, "%s/h3", xdg) < (int)size;
    const char *home = getenv("HOME");
    if (home && *home)
        return snprintf(directory, size, "%s/.cache/h3", home) < (int)size;
    return 0;
}

int h3_cache_directory_text(const char *base_env, const char *namespace_text,
                            const char *identity, char *directory,
                            size_t size) {
    if (!base_env || !namespace_text) return 0;
    char base[512];
    if (!h3_cache_base_dir(base_env, base, sizeof(base))) return 0;
    /* The namespace doubles as the directory h3_cache_trim bounds, so it has to
     * be one safe path component: drop the trailing separator the hashing
     * convention carries and refuse anything that will not fit. */
    size_t length = strlen(namespace_text);
    while (length && (namespace_text[length - 1] == '|' ||
                      namespace_text[length - 1] == ' ')) length--;
    if (!length || length > 128) return 0;
    char namespace_dir[132];
    memcpy(namespace_dir, namespace_text, length);
    namespace_dir[length] = '\0';
    uint64_t hash = cache_hash_text(UINT64_C(1469598103934665603),
                                   namespace_text);
    hash = cache_hash_text(hash, identity);
    return snprintf(directory, size, "%s/%s/%016llx", base, namespace_dir,
                    (unsigned long long)hash) < (int)size;
}

int h3_cache_directory(const h3_weight_store *store, const char *variant,
                       char *directory, size_t size) {
    const char *base = getenv("H3_INT8_CACHE");
    uint64_t hash = 0;
    if (!cache_root(base, "h3-cache-v1|", &hash, directory, size)) return 0;
    hash = cache_hash_text(hash, variant);
    for (size_t index = 0;; index++) {
        const char *path = h3_weight_store_path(store, index);
        if (!path) break;
        hash = cache_hash_text(hash, path);
        struct stat status;
        if (stat(path, &status) != 0) {
            hash = cache_hash_number(hash, -1);
            continue;
        }
        hash = cache_hash_number(hash, (long long)status.st_size);
        hash = cache_hash_number(hash, (long long)status.st_mtimespec.tv_sec);
        hash = cache_hash_number(hash, (long long)status.st_mtimespec.tv_nsec);
    }
    snprintf(directory, size, "%s/%016llx", base, (unsigned long long)hash);
    return 1;
}

int h3_cache_env_flag(const char *name) {
    const char *value = name ? getenv(name) : NULL;
    return value && (!strcmp(value, "1") || !strcasecmp(value, "yes"));
}

int h3_cache_writes_enabled(void) { return h3_cache_env_flag("H3_INT8_CACHE_WRITE"); }

int h3_cache_prepare(const char *directory, char *error, size_t error_size) {
    if (!directory || !*directory) return 0;
    /* Create every component, not just the leaf. A cache root the caller
     * pointed at but never made should still work; a single mkdir here used to
     * fail with ENOENT and every writer that ignores the error text then
     * silently disabled itself. */
    char path[1024];
    const size_t length = strlen(directory);
    if (length >= sizeof(path)) {
        if (error && error_size)
            snprintf(error, error_size, "cache directory path is too long");
        return 0;
    }
    memcpy(path, directory, length + 1);
    for (size_t index = 1; index <= length; index++) {
        if (path[index] != '/' && path[index] != '\0') continue;
        const char stopped = path[index];
        path[index] = '\0';
        if (mkdir(path, 0777) != 0 && errno != EEXIST) {
            if (error && error_size)
                snprintf(error, error_size, "cannot create cache directory %s: %s",
                         path, strerror(errno));
            return 0;
        }
        path[index] = stopped;
    }
    struct stat status;
    if (stat(directory, &status) == 0 && S_ISDIR(status.st_mode)) return 1;
    if (error && error_size)
        snprintf(error, error_size, "%s is not a directory", directory);
    return 0;
}

int h3_cache_path(const char *directory, const char *name,
                  char *path, size_t size) {
    if (!directory || !name || !path || !size) return 0;
    int written = snprintf(path, size, "%s/%s", directory, name);
    return written > 0 && (size_t)written < size;
}

#define H3_CACHE_TRIM_SCAN_LIMIT 4096

typedef struct {
    char name[256];
    time_t written;
} h3_cache_entry;

static int h3_cache_entry_compare(const void *left, const void *right) {
    const h3_cache_entry *a = left, *b = right;
    if (a->written < b->written) return -1;
    if (a->written > b->written) return 1;
    return strcmp(a->name, b->name);
}

/* Removes every file in the entry directory, then the directory itself. A
 * nested directory is left alone rather than deleted recursively: an entry we
 * do not fully understand is not ours to remove. */
static int h3_cache_entry_remove(const char *path) {
    DIR *dir = opendir(path);
    if (!dir) return 0;
    struct dirent *item;
    int clean = 1;
    while ((item = readdir(dir))) {
        if (!strcmp(item->d_name, ".") || !strcmp(item->d_name, "..")) continue;
        char child[1024];
        struct stat status;
        if (snprintf(child, sizeof(child), "%s/%s", path, item->d_name) >=
                (int)sizeof(child) ||
            lstat(child, &status) != 0 || S_ISDIR(status.st_mode) ||
            unlink(child) != 0) {
            clean = 0;
            break;
        }
    }
    closedir(dir);
    return clean && rmdir(path) == 0;
}

size_t h3_cache_trim(const char *base, const char *namespace_dir,
                     size_t max_entries) {
    if (!base || !*base || !namespace_dir || !*namespace_dir) return 0;
    char root[640];
    if (snprintf(root, sizeof(root), "%s/%s", base, namespace_dir) >=
        (int)sizeof(root)) return 0;
    DIR *dir = opendir(root);
    if (!dir) return 0;
    static h3_cache_entry entries[H3_CACHE_TRIM_SCAN_LIMIT];
    size_t count = 0, overflowed = 0;
    struct dirent *item;
    while ((item = readdir(dir))) {
        if (item->d_name[0] == '.') continue;
        char path[1024];
        struct stat status;
        if (snprintf(path, sizeof(path), "%s/%s", root, item->d_name) >=
                (int)sizeof(path) ||
            stat(path, &status) != 0 || !S_ISDIR(status.st_mode)) continue;
        if (count == H3_CACHE_TRIM_SCAN_LIMIT || strlen(item->d_name) >=
                sizeof(entries[0].name)) {
            overflowed++;
            continue;
        }
        memcpy(entries[count].name, item->d_name, strlen(item->d_name) + 1);
        entries[count].written = status.st_mtimespec.tv_sec;
        count++;
    }
    closedir(dir);
    /* If the scan could not hold every entry, the ordering is incomplete and
     * deleting "the oldest" would be a guess. Leave the cache untouched. */
    if (overflowed) return 0;
    if (count <= max_entries) return 0;
    qsort(entries, count, sizeof(*entries), h3_cache_entry_compare);
    size_t removed = 0, need = count - max_entries;
    for (size_t index = 0; index < count && removed < need; index++) {
        char path[1024];
        if (snprintf(path, sizeof(path), "%s/%s", root,
                    entries[index].name) >= (int)sizeof(path)) continue;
        if (h3_cache_entry_remove(path)) removed++;
    }
    return removed;
}
