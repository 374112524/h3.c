/* Resident HTTP server for h3 (`h3 serve`). One process keeps the model — the
 * DiT, the encoders and the resident decoders — mapped across requests, which
 * is what makes back-to-back jobs skip the tens of seconds of checkpoint
 * loading a fresh run pays every time.
 *
 *   GET  /v1/status    what is loaded, the last job, the idle timer
 *   POST /v1/generate  a flat JSON of h3_params (see serve_params below)
 *   POST /v1/unload    free every resident model
 *   POST /v1/load      {"model_dir": "..."} switch checkpoints
 *
 * Requests are handled one at a time, in the order they arrive, which matches
 * what one GPU can run anyway. An idle thread frees the models after
 * --idle-unload seconds without a job (default 300). */
#include "h3_serve.h"
#include "h3.h"
#include "h3_host.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define SERVE_BODY_LIMIT (1u << 20)
#define SERVE_REFERENCES 12

typedef struct {
    h3_ctx *ctx;
    char model_dir[4096];
    pthread_mutex_t lock;
    time_t last_used;
    int idle_seconds;
    int jobs_ok;
    int jobs_failed;
    char last_error[512];
    char last_output[4096];
    volatile int stopping;
} serve_state;

static serve_state server = {
    NULL, {0}, PTHREAD_MUTEX_INITIALIZER, 0, 300, 0, 0, {0}, {0}, 0
};

/* ------------------------------------------------------------ tiny JSON -- */

/* A flat object reader: walks "key": value pairs, where a value is a string,
 * a number, a boolean or an array of strings. Enough for the generation
 * parameters; deliberately not a general parser. */

static const char *json_skip_space(const char *cursor) {
    while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n' ||
           *cursor == '\r')
        cursor++;
    return cursor;
}

/* Forward `cursor` past one JSON value of any shape. */
static const char *json_skip_value(const char *cursor) {
    cursor = json_skip_space(cursor);
    if (*cursor == '"') {
        cursor++;
        while (*cursor && *cursor != '"') {
            if (*cursor == '\\' && cursor[1]) cursor++;
            cursor++;
        }
        return *cursor == '"' ? cursor + 1 : cursor;
    }
    if (*cursor == '[' || *cursor == '{') {
        char open = *cursor, close = open == '[' ? ']' : '}';
        int depth = 0;
        while (*cursor) {
            if (*cursor == '"') { /* strings may hold brackets */
                cursor = json_skip_value(cursor);
                continue;
            }
            if (*cursor == open) depth++;
            if (*cursor == close && --depth == 0) return cursor + 1;
            cursor++;
        }
        return cursor;
    }
    while (*cursor && *cursor != ',' && *cursor != '}' && *cursor != ']')
        cursor++;
    return cursor;
}

/* Copy a JSON string literal into `out`. */
static int json_string_value(const char *cursor, char *out, size_t capacity) {
    cursor = json_skip_space(cursor);
    if (*cursor != '"') return 0;
    cursor++;
    size_t used = 0;
    while (*cursor && *cursor != '"') {
        char value = *cursor;
        if (value == '\\' && cursor[1]) {
            cursor++;
            switch (*cursor) {
                case 'n': value = '\n'; break;
                case 't': value = '\t'; break;
                case 'r': value = '\r'; break;
                case '"': value = '"'; break;
                case '\\': value = '\\'; break;
                case '/': value = '/'; break;
                default: value = *cursor; break;
            }
        }
        if (used + 1 < capacity) out[used++] = value;
        cursor++;
    }
    out[used] = '\0';
    return *cursor == '"';
}

static const char *json_find(const char *json, const char *key) {
    char quoted[128];
    snprintf(quoted, sizeof(quoted), "\"%s\"", key);
    const char *cursor = strstr(json, quoted);
    if (!cursor) return NULL;
    cursor += strlen(quoted);
    cursor = json_skip_space(cursor);
    if (*cursor != ':') return NULL;
    return json_skip_space(cursor + 1);
}

static int json_get_string(const char *json, const char *key, char *out,
                           size_t capacity) {
    const char *value = json_find(json, key);
    return value && json_string_value(value, out, capacity);
}

static int json_get_number(const char *json, const char *key, double *out) {
    const char *value = json_find(json, key);
    if (!value || *value == '"' || *value == 'n' || *value == 't' ||
        *value == 'f')
        return 0;
    char *end = NULL;
    double parsed = strtod(value, &end);
    if (end == value || !isfinite(parsed)) return 0;
    *out = parsed;
    return 1;
}

static int json_get_bool(const char *json, const char *key, int *out) {
    const char *value = json_find(json, key);
    if (!value) return 0;
    if (!strncmp(value, "true", 4)) { *out = 1; return 1; }
    if (!strncmp(value, "false", 5)) { *out = 0; return 1; }
    return 0;
}

/* Reads an array of strings (or a single string) into `out`; returns the
 * count, or -1 when the key holds something else. */
static int json_get_strings(const char *json, const char *key,
                            char out[][4096], int max) {
    const char *value = json_find(json, key);
    if (!value) return -1;
    char single[4096];
    if (json_string_value(value, single, sizeof(single))) {
        snprintf(out[0], 4096, "%s", single);
        return 1;
    }
    if (*value != '[') return -1;
    value++;
    int count = 0;
    while (count < max) {
        value = json_skip_space(value);
        if (*value == ']') return count;
        char item[4096];
        if (!json_string_value(value, item, sizeof(item))) return count;
        snprintf(out[count++], 4096, "%s", item);
        value = json_skip_value(value);
        value = json_skip_space(value);
        if (*value == ',') value++;
    }
    return count;
}

/* -------------------------------------------------------------- requests -- */

static void respond(int fd, int status, const char *content_type,
                    const char *body) {
    char header[512];
    int length = (int)strlen(body);
    const char *reason = status == 200 ? "OK" :
                         status == 400 ? "Bad Request" :
                         status == 404 ? "Not Found" :
                         status == 405 ? "Method Not Allowed" :
                                         "Internal Server Error";
    int header_length = snprintf(header, sizeof(header),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\n"
        "Connection: close\r\n\r\n", status, reason, content_type, length);
    (void)!write(fd, header, (size_t)header_length);
    (void)!write(fd, body, (size_t)length);
}

static void respond_json(int fd, int status, const char *format, ...) {
    char body[2048];
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(body, sizeof(body), format, arguments);
    va_end(arguments);
    respond(fd, status, "application/json", body);
}

static void touch_used(void) {
    server.last_used = time(NULL);
}

/* Fill params from the request. Returns NULL on success or the message. */
static const char *serve_params(const char *body, h3_params *params,
                                const char **prompt, char *prompt_buffer,
                                size_t prompt_capacity,
                                h3_reference *references,
                                size_t *reference_count, char *output,
                                size_t output_capacity) {
    static char reference_paths[SERVE_REFERENCES][4096];
    double number = 0;
    int flag = 0;

    if (!json_get_string(body, "prompt", prompt_buffer, prompt_capacity) ||
        !*prompt_buffer)
        return "the request needs a prompt";
    *prompt = prompt_buffer;

    json_get_string(body, "output", output, output_capacity);
    if (!*output) snprintf(output, output_capacity, "outputs/h3.mp4");

    if (json_get_number(body, "width", &number))
        params->width = number < 64 ? 64 : (int)number;
    if (json_get_number(body, "height", &number))
        params->height = number < 64 ? 64 : (int)number;
    if (json_get_number(body, "frames", &number) && number >= 1)
        params->frames = (int)number;
    if (json_get_number(body, "seconds", &number) && number > 0)
        params->frames = (int)(number * (double)H3_FPS + 0.5);
    if (json_get_number(body, "steps", &number) && number >= 1)
        params->steps = (int)number;
    if (json_get_number(body, "seed", &number)) params->seed = (uint64_t)number;
    if (json_get_number(body, "reuse", &number))
        params->denoise_reuse = number < 1 ? 1 :
            (number > H3_MAX_DENOISE_REUSE ? H3_MAX_DENOISE_REUSE
                                           : (int)number);
    if (json_get_number(body, "layers", &number) && number >= 1)
        params->dit_layers = (int)number;
    if (json_get_number(body, "core-reuse", &number))
        params->core_reuse = number < 0 ? 0 : (unsigned)number;
    if (json_get_number(body, "draft-steps", &number))
        params->draft_steps = number < 0 ? 0 : (int)number;
    if (json_get_number(body, "draft-width", &number))
        params->draft_width = number < 0 ? 0 : (int)number;
    if (json_get_number(body, "draft-height", &number))
        params->draft_height = number < 0 ? 0 : (int)number;
    if (json_get_number(body, "draft-sharpness", &number))
        params->draft_sharpness = number < 0 ? 0 : (int)number;
    if (json_get_number(body, "sparse-start", &number))
        params->sparse_start = (int)number;
    if (json_get_number(body, "sparse-tau", &number))
        params->sparse_tau = (float)number;
    if (json_get_number(body, "sparse-topk", &number))
        params->sparse_topk = (float)number;
    if (json_get_number(body, "sparse-topk-blocks", &number) && number >= 0 &&
        number <= (double)UINT32_MAX)
        params->sparse_topk_blocks = (uint32_t)number;
    if (json_get_bool(body, "sparse-tail-query", &flag))
        params->sparse_tail_query = flag ? 1 : 0;
    if (json_get_bool(body, "sparse-output-head-major", &flag))
        params->sparse_output_head_major = flag ? 1 : 0;
    if (json_get_bool(body, "sparse-reblock", &flag))
        params->sparse_reblock = flag ? 1 : 0;
    if (json_get_number(body, "lora-scale", &number))
        params->lora_scale = (float)number;
    if (json_get_number(body, "adaln-lora-scale", &number))
        params->adaln_lora_scale = (float)number;
    if (json_get_number(body, "ref-strength", &number))
        params->ref_strength = (float)number;
    if (json_get_number(body, "cond-aug", &number))
        params->cond_aug = (float)number;

    char text[4096];
    if (json_get_string(body, "sparse-mass", text, sizeof(text))) {
        if (!strcmp(text, "entropy")) params->sparse_mass = 1;
        else if (!strcmp(text, "tile")) params->sparse_mass = 0;
        else return "sparse-mass must be tile or entropy";
    }
    if (json_get_string(body, "sampler", text, sizeof(text))) {
        if (strcmp(text, "euler") && strcmp(text, "ab2") &&
            strcmp(text, "heun") && strcmp(text, "renoise"))
            return "sampler must be euler, ab2, heun or renoise";
        setenv("H3_SAMPLER", text, 1);
    }
    if (json_get_string(body, "shift", text, sizeof(text)))
        setenv("H3_SIGMA_SHIFT", text, 1);
    if (json_get_string(body, "video-shift", text, sizeof(text)))
        setenv("H3_SIGMA_SHIFT", text, 1);
    if (json_get_string(body, "audio-shift", text, sizeof(text)))
        setenv("H3_AUDIO_SHIFT", text, 1);
    if (json_get_string(body, "knots", text, sizeof(text)))
        setenv("H3_SIGMA_KNOTS", text, 1);
    if (json_get_string(body, "attention", text, sizeof(text))) {
        if (!strcmp(text, "sol")) params->sparse_attention = 1;
        else if (!strcmp(text, "dense")) params->sparse_attention = 0;
        else return "attention must be dense or sol";
    }
    if (json_get_string(body, "lora", text, sizeof(text)))
        params->lora_path = strdup(text);
    if (json_get_string(body, "adaln-lora", text, sizeof(text)))
        params->adaln_lora_path = strdup(text);
    if (json_get_string(body, "adaln-curve-model", text, sizeof(text)))
        params->adaln_curve_path = strdup(text);
    if (json_get_string(body, "latent-upscaler", text, sizeof(text)))
        params->latent_upscaler_path = strdup(text);
    if (json_get_string(body, "first-frame", text, sizeof(text)))
        params->first_frame = strdup(text);
    if (json_get_string(body, "last-frame", text, sizeof(text)))
        params->last_frame = strdup(text);
    if (json_get_bool(body, "still", &flag) && flag) params->still = 1;
    /* Pass 2 freezes by default with no env var. Let the field express both
     * states so a client can opt out explicitly, as with vae-bf16. */
    if (json_get_bool(body, "audio-frozen", &flag))
        setenv("H3_AUDIO_FROZEN", flag ? "1" : "0", 1);
    if (json_get_bool(body, "token-reduction", &flag) && flag)
        params->token_reduction = 1;
    if (json_get_bool(body, "int8-row-fc2", &flag) && flag)
        params->use_int8_row_fc2 = 1;
    if (json_get_bool(body, "vae-bf16", &flag))
        setenv("H3_VAE_COMPUTE_MODE", flag ? "bf16" : "f32", 1);

    static const struct {
        const char *key;
        int kind;
        int embedded_audio;
    } kinds[] = {
        {"ref-image", H3_REFERENCE_IMAGE, 0},
        {"ref-video", H3_REFERENCE_VIDEO, 1},
        {"ref-silent-video", H3_REFERENCE_VIDEO, 0},
        {"ref-audio", H3_REFERENCE_AUDIO, 0},
    };
    for (size_t kind = 0; kind < sizeof(kinds) / sizeof(*kinds); kind++) {
        int count = json_get_strings(body, kinds[kind].key, reference_paths,
                                     SERVE_REFERENCES);
        for (int index = 0; index < count &&
             *reference_count < SERVE_REFERENCES; index++) {
            h3_reference *reference =
                &references[(*reference_count)++];
            reference->kind = kinds[kind].kind;
            reference->path = strdup(reference_paths[index]);
            reference->include_embedded_audio =
                kinds[kind].embedded_audio;
            reference->audio_path = NULL;
            /* -1 = use the global ref strength; 0 would explicitly zero the
             * reference's value rows in DiT self-attention. */
            reference->weight = -1.0f;
        }
    }
    /* Optional per-reference weights, in the same order as the references
     * appended above. Values outside [-1,2] are ignored (negative = global). */
    if (*reference_count) {
        char weight_key[64];
        for (size_t index = 0; index < *reference_count; index++) {
            double per_ref = 0;
            snprintf(weight_key, sizeof(weight_key),
                     "ref-weight-%zu", index + 1);
            if (json_get_number(body, weight_key, &per_ref) &&
                per_ref >= -1.0 && per_ref <= 2.0)
                references[index].weight = (float)per_ref;
        }
    }
    return NULL;
}

static void run_generate(int fd, const char *body) {
    h3_params params = H3_PARAMS_DEFAULT;
    h3_reference references[SERVE_REFERENCES];
    memset(references, 0, sizeof(references));
    size_t reference_count = 0;
    char prompt[8192], output[4096];
    const char *prompt_text = NULL;
    const char *problem = serve_params(body, &params, &prompt_text, prompt,
                                       sizeof(prompt), references,
                                       &reference_count, output,
                                       sizeof(output));
    if (problem) {
        respond_json(fd, 400, "{\"ok\":false,\"error\":\"%s\"}", problem);
        return;
    }
    params.references = reference_count ? references : NULL;
    params.reference_count = reference_count;
    params.output_path = params.still ? "" : output;
    h3_cache_set_enabled(server.ctx, 1);
    h3_result *result = h3_generate(server.ctx, prompt_text, &params);
    if (!result) {
        snprintf(server.last_error, sizeof(server.last_error), "%s",
                 h3_last_error(server.ctx));
        server.jobs_failed++;
        respond_json(fd, 500, "{\"ok\":false,\"error\":\"%s\"}",
                     server.last_error);
        return;
    }
    h3_result_free(result);
    server.jobs_ok++;
    snprintf(server.last_output, sizeof(server.last_output), "%s", output);
    respond_json(fd, 200,
                 "{\"ok\":true,\"output\":\"%s\",\"jobs_ok\":%d,"
                 "\"jobs_failed\":%d}", output, server.jobs_ok,
                 server.jobs_failed);
}

static void run_unload(int fd) {
    pthread_mutex_lock(&server.lock);
    if (server.ctx) {
        h3_free(server.ctx);
        server.ctx = NULL;
        server.model_dir[0] = '\0';
        respond_json(fd, 200, "{\"ok\":true,\"loaded\":false}");
    } else {
        respond_json(fd, 200, "{\"ok\":true,\"loaded\":false}");
    }
    pthread_mutex_unlock(&server.lock);
}

static void run_load(int fd, const char *body) {
    char model_dir[4096];
    if (!json_get_string(body, "model_dir", model_dir, sizeof(model_dir)) ||
        !*model_dir) {
        /* Without a directory, (re)load what the server started with. */
        snprintf(model_dir, sizeof(model_dir), "%s",
                 server.model_dir[0] ? server.model_dir : ".");
    }
    pthread_mutex_lock(&server.lock);
    if (server.ctx) {
        h3_free(server.ctx);
        server.ctx = NULL;
    }
    server.ctx = h3_load_dir(model_dir);
    if (!server.ctx) {
        snprintf(server.last_error, sizeof(server.last_error), "%s",
                 h3_last_error(NULL));
        respond_json(fd, 500, "{\"ok\":false,\"error\":\"%s\"}",
                     server.last_error);
    } else {
        snprintf(server.model_dir, sizeof(server.model_dir), "%s", model_dir);
        respond_json(fd, 200, "{\"ok\":true,\"model_dir\":\"%s\"}",
                     model_dir);
    }
    pthread_mutex_unlock(&server.lock);
}

static void run_status(int fd) {
    h3_cache_info info;
    memset(&info, 0, sizeof(info));
    int loaded = 0;
    pthread_mutex_lock(&server.lock);
    loaded = server.ctx != NULL;
    if (server.ctx) h3_cache_get_info(server.ctx, &info);
    long idle = server.last_used ? (long)(time(NULL) - server.last_used) : 0;
    respond_json(fd, 200,
        "{\"ok\":true,\"loaded\":%s,\"model_dir\":\"%s\",\"idle_seconds\":%ld,"
        "\"idle_unload_seconds\":%d,\"jobs_ok\":%d,\"jobs_failed\":%d,"
        "\"embedding_cache_entries\":%zu,\"resident_dit\":%s,"
        "\"resident_video_decoder\":%s,\"last_output\":\"%s\","
        "\"last_error\":\"%s\"}",
        loaded ? "true" : "false", server.model_dir, idle,
        server.idle_seconds, server.jobs_ok, server.jobs_failed,
        info.embedding_entries,
        info.prepared_dit ? "true" : "false",
        info.video_decoder ? "true" : "false",
        server.last_output, server.last_error);
    pthread_mutex_unlock(&server.lock);
}

/* Read one request. Returns 0 on a clean read, -1 on a socket error. */
static int read_request(int fd, char *method, size_t method_capacity,
                        char *path, size_t path_capacity, char **body) {
    char buffer[8192];
    size_t used = 0;
    ssize_t received;
    size_t header_end = 0;
    while (used < sizeof(buffer) - 1) {
        received = read(fd, buffer + used, sizeof(buffer) - 1 - used);
        if (received <= 0) return -1;
        used += (size_t)received;
        buffer[used] = '\0';
        const char *split = strstr(buffer, "\r\n\r\n");
        if (split) {
            header_end = (size_t)(split - buffer) + 4;
            break;
        }
    }
    if (!header_end) return -1;
    /* Content-Length from the header block, before the request-line parsing
     * truncates it. */
    size_t content_length = 0;
    const char *length_header = strcasestr(buffer, "content-length:");
    if (length_header && length_header < buffer + header_end)
        content_length = (size_t)strtoul(length_header +
                                         strlen("content-length:"), NULL, 10);
    if (content_length > SERVE_BODY_LIMIT) return -1;
    char *line_end = strstr(buffer, "\r\n");
    if (!line_end) return -1;
    *line_end = '\0';
    /* "METHOD PATH HTTP/1.x" */
    char *space = strchr(buffer, ' ');
    if (!space) return -1;
    *space = '\0';
    snprintf(method, method_capacity, "%s", buffer);
    char *path_start = space + 1;
    space = strchr(path_start, ' ');
    if (!space) return -1;
    *space = '\0';
    snprintf(path, path_capacity, "%s", path_start);

    *body = malloc(content_length + 1);
    if (!*body) return -1;
    size_t have = used - header_end;
    if (have > content_length) have = content_length;
    memcpy(*body, buffer + header_end, have);
    while (have < content_length) {
        received = read(fd, *body + have, content_length - have);
        if (received <= 0) {
            free(*body);
            *body = NULL;
            return -1;
        }
        have += (size_t)received;
    }
    (*body)[have] = '\0';
    if (getenv("H3_SERVE_DEBUG"))
        fprintf(stderr, "h3: serve %s %s header_end=%zu used=%zu "
                "content_length=%zu have=%zu body[0]=%02x\n", method, path,
                header_end, used, content_length, have,
                (unsigned)(unsigned char)(*body)[0]);
    return 0;
}

/* ------------------------------------------------------------ idle watch -- */

static void *idle_watch(void *opaque) {
    (void)opaque;
    while (!server.stopping) {
        sleep(1);
        if (!server.idle_seconds || !server.ctx) continue;
        pthread_mutex_lock(&server.lock);
        if (server.ctx && server.last_used &&
            time(NULL) - server.last_used >= server.idle_seconds) {
            fprintf(stderr, "h3: idle %d s, unloading %s\n",
                    server.idle_seconds, server.model_dir);
            h3_free(server.ctx);
            server.ctx = NULL;
        }
        pthread_mutex_unlock(&server.lock);
    }
    return NULL;
}

/* ------------------------------------------------------------------ serve -- */

int h3_serve_run(const char *model_dir, int port, int idle_seconds) {
    signal(SIGPIPE, SIG_IGN);
    server.idle_seconds = idle_seconds;
    server.last_used = time(NULL);
    snprintf(server.model_dir, sizeof(server.model_dir), "%s", model_dir);
    server.ctx = h3_load_dir(model_dir);
    if (!server.ctx) {
        fprintf(stderr, "h3: %s\n", h3_last_error(NULL));
        return 1;
    }
    fprintf(stderr, "h3: serving %s on port %d, idle unload %d s\n",
            model_dir, port, idle_seconds);

    pthread_t watcher;
    if (pthread_create(&watcher, NULL, idle_watch, NULL) != 0) {
        fprintf(stderr, "h3: cannot start the idle watcher\n");
        return 1;
    }

    int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        fprintf(stderr, "h3: socket: %s\n", strerror(errno));
        return 1;
    }
    int reuse = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in address = {
        .sin_family = AF_INET,
        .sin_addr.s_addr = htonl(INADDR_LOOPBACK),
        .sin_port = htons((uint16_t)port),
    };
    if (bind(listener, (struct sockaddr *)&address, sizeof(address)) != 0) {
        fprintf(stderr, "h3: cannot bind port %d: %s\n", port,
                strerror(errno));
        return 1;
    }
    if (listen(listener, 8) != 0) {
        fprintf(stderr, "h3: listen: %s\n", strerror(errno));
        return 1;
    }
    while (!server.stopping) {
        int connection = accept(listener, NULL, NULL);
        if (connection < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "h3: accept: %s\n", strerror(errno));
            break;
        }
        char method[16], path[256];
        char *body = NULL;
        if (read_request(connection, method, sizeof(method), path,
                         sizeof(path), &body) == 0) {
            touch_used();
            if (!strcmp(path, "/v1/status") && !strcmp(method, "GET")) {
                run_status(connection);
            } else if (!strcmp(path, "/v1/generate") &&
                       !strcmp(method, "POST")) {
                pthread_mutex_lock(&server.lock);
                if (server.ctx) run_generate(connection, body ? body : "{}");
                else respond_json(connection, 503,
                                  "{\"ok\":false,\"error\":\"no model "
                                  "loaded; POST /v1/load first\"}");
                pthread_mutex_unlock(&server.lock);
            } else if (!strcmp(path, "/v1/unload") &&
                       !strcmp(method, "POST")) {
                run_unload(connection);
            } else if (!strcmp(path, "/v1/load") && !strcmp(method, "POST")) {
                run_load(connection, body ? body : "{}");
            } else {
                respond_json(connection, 404,
                             "{\"ok\":false,\"error\":\"unknown route\"}");
            }
            free(body);
        }
        close(connection);
    }
    close(listener);
    return 0;
}
