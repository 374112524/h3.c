#ifndef H3_SERVE_H
#define H3_SERVE_H

/* Resident HTTP server (`h3 serve`, h3_serve.c). Loads `model_dir` once and
 * answers jobs until killed or unloaded. */

/* Run in the foreground; returns when the listener fails or the process is
 * signalled. `idle_seconds` of no traffic frees every model (0 disables). */
int h3_serve_run(const char *model_dir, int port, int idle_seconds);

#endif
