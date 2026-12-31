#ifndef KNG_SUPERVISOR_H
#define KNG_SUPERVISOR_H

#include "gpu_backend.h"
#include "protocol.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Multi-Process GPU Rig Supervisor (`--devices all` / `--devices 0,1` / names)
 *   - Spawns one isolated child process per GPU with per-PCI checkpoint/receipts
 *   - Fault isolation: crashing GPU restarts with bounded exponential backoff
 *     (5s, 15s, 30s, 60s, 60s; max 5 restarts / 10 min) without touching siblings
 *   - Centralized update check + line-buffered prefixed logging + 30s rig summary
 *   - Graceful SIGINT cascade (45s SIGINT -> 5s SIGTERM -> SIGKILL)
 * ============================================================================ */

#define KNG_SUP_MAX_WORKERS          16
#define KNG_SUP_MAX_RESTARTS_WINDOW  5u
#define KNG_SUP_RESTART_WINDOW_MS    600000ULL /* 10 minutes */
#define KNG_SUP_SUMMARY_INTERVAL_MS  30000ULL  /* 30 seconds */
#define KNG_SUP_TOKEN_ENV            "KNG_SUP_TOKEN"

typedef struct {
    uint64_t crash_timestamps_ms[KNG_SUP_MAX_RESTARTS_WINDOW];
    uint32_t count;
    uint32_t consecutive_failures;
} kng_sup_backoff_t;

typedef struct {
    double   gops;
    uint64_t total_steps;
    uint64_t session_steps;
    uint64_t full_dps;
    uint64_t micro_dps;
    int32_t  temp_c;
    int32_t  fan_pct;
    double   power_w;
    double   vram_mib;
    double   duty_pct;
    double   slice_ms;
    char     state[32];
    bool     valid;
} kng_sup_metric_t;

typedef struct {
    const char *devices_spec;
    const char *checkpoint_dir;
    const char *checkpoint_path;   /* explicit --checkpoint, or NULL */
    const char *receipts_path;     /* explicit --receipts, or NULL */
    const char *pool_url;
    const char *owner_norm;
    const char *engine_name;
    const char *profile_label;
    bool        dry_run;
    bool        allow_insecure_http;
    bool        offline_bench;
    bool        gpu_verify;
    bool        no_update_check;
    bool        seed_explicit;
    uint64_t    rng_seed;
    bool        force_tui;
    bool        no_tui;
} kng_sup_config_t;

/* Pure helpers (also unit-tested in verify_parity.c) */
void kng_sup_sanitize_pci(char *dst, size_t dst_cap, const char *pci_bus_id);
void kng_sup_short_gpu_name(char *dst, size_t dst_cap, const char *full_name);

/* Parse `--devices` spec ("all" or comma-separated indices / case-insensitive name substrings).
 * Returns count written to out_indices (>= 1), or -1 on error (writing message to err_buf). */
int kng_sup_parse_devices_spec(
    const char *spec,
    const kng_gpu_device_info_t *all_devs,
    int all_count,
    int *out_indices,
    int max_out,
    char *err_buf,
    size_t err_cap
);

/* Derive a unique per-GPU file path for checkpoint or receipts. */
bool kng_sup_derive_per_gpu_path(
    char *out,
    size_t out_cap,
    const char *base_dir,
    const char *explicit_path,
    const char *default_stem,
    const char *default_ext,
    const char *pci_bus_id,
    int32_t device_index
);

/* Deterministic per-GPU seed derivation so multi-GPU cards never collide on initial walkers. */
uint64_t kng_sup_derive_child_seed(uint64_t base_seed, int32_t device_index);

/* Record a child crash at `now_ms`. Returns true + backoff delay in `out_delay_ms`
 * if restart is permitted within the 5-restarts / 10-minute sliding window. */
bool kng_sup_backoff_record_crash(
    kng_sup_backoff_t *b,
    uint64_t now_ms,
    uint64_t *out_delay_ms
);

/* Parse `[sup-metric] ...` / `[sup-metric:<token>] ...` telemetry marker emitted by `--supervisor-child`. */
bool kng_sup_parse_metric_line(const char *line, kng_sup_metric_t *out);
bool kng_sup_parse_metric_line_auth(
    const char *line,
    const char *expected_token,
    kng_sup_metric_t *out
);
bool kng_sup_parse_halt_line_auth(
    const char *line,
    const char *expected_token,
    const char **out_reason
);

/* Windows CommandLineToArgvW-compatible argument quoting & child argv flag stripping. */
bool kng_sup_append_win_quoted_arg(char *dst, size_t cap, size_t *pos, const char *arg);
void kng_sup_strip_arg_flag(char **argv, int *inout_argc, const char *flag);

/* Create directory (recursively) if missing; returns false if path exists as non-directory or fails. */
bool kng_sup_ensure_dir(const char *dir_path);

/* Prominent non-fatal update banner shared by single-GPU client and supervisor. */
void kng_sup_print_update_notice(const kng_client_version_info_t *vi);

/* Run multi-process supervisor across all selected GPUs.
 * Returns 0 on clean completion, 2 on fatal CLI/config error, 1 on runtime/GPU failure. */
int kng_supervisor_run(
    int argc,
    char **argv,
    const kng_sup_config_t *cfg,
    const kng_gpu_vtable_t *vt
);

#ifdef __cplusplus
}
#endif

#endif /* KNG_SUPERVISOR_H */
