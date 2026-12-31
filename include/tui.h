#ifndef KNG_TUI_H
#define KNG_TUI_H

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Cross-Platform Split-Screen TUI for BTCroo Native Client
 *   - Pure C11, zero external dependencies (Windows ConPTY/Win32, macOS, Linux)
 *   - TrueColor (#2C394E / #F4F6FA / #F59E0B / #34D399 / #38BDF8 / #F87171)
 *     with automatic ANSI-256 fallback
 *   - Works in both single-GPU standalone mode and multi-GPU supervisor mode
 *   - 2 Hz double-buffered rendering, live resize, stderr capture pipe,
 *     500-entry log ring buffer, and clean 'q'/Ctrl+C shutdown + atexit restore
 * ============================================================================ */

#define KNG_TUI_MAX_GPUS 16u
#define KNG_TUI_MAX_LOGS 500u

typedef enum {
    KNG_TUI_COLOR_TRUECOLOR = 0,
    KNG_TUI_COLOR_ANSI256   = 1
} kng_tui_color_mode_t;

typedef enum {
    KNG_TUI_LOG_INFO    = 0,
    KNG_TUI_LOG_SUCCESS = 1,
    KNG_TUI_LOG_WARN    = 2,
    KNG_TUI_LOG_ERROR   = 3
} kng_tui_log_level_t;

typedef struct {
    int32_t  id;
    char     name[128];
    double   gops;       /* current Gops/s */
    double   duty_pct;   /* 0..100, or < 0 if N/A */
    double   slice_ms;   /* last GPU slice duration in ms, or < 0 */
    int32_t  temp_c;     /* < 0 if telemetry unavailable */
    int32_t  fan_pct;    /* < 0 if telemetry unavailable */
    double   power_w;    /* < 0 if telemetry unavailable */
    uint64_t full_dps;
    uint64_t micro_dps;
    uint64_t steps;
    uint32_t walkers;
    char     state[32];  /* "running", "starting", "restarting", "paused_*", "failed", "done" */
} kng_tui_gpu_row_t;

typedef struct {
    char              version[32];
    char              puzzle_label[64];
    char              backend[24];
    char              pool_endpoint[128];
    char              payout_addr[128];
    bool              is_demo_addr;
    char              profile_label[40];
    uint64_t          uptime_sec;
    uint64_t          total_steps;
    uint64_t          total_full_dps;
    uint64_t          total_micro_dps;
    double            total_gops;
    double            total_power_w; /* < 0 if unavailable across all GPUs */
    char              status_banner[256];
    bool              status_banner_error;
    size_t            gpu_count;
    kng_tui_gpu_row_t gpus[KNG_TUI_MAX_GPUS];
} kng_tui_snapshot_t;

typedef struct {
    char                timestamp[16]; /* "HH:MM:SS" */
    char                tag[24];
    char                message[512];
    kng_tui_log_level_t level;
} kng_tui_log_entry_t;

typedef struct kng_tui_s kng_tui_t;

/* Pure formatting & frame rendering helpers (unit-tested offline without a GPU) */
void kng_tui_shorten_gpu_name(const char *raw, char *out, size_t out_cap);
void kng_tui_shorten_address(const char *addr, char *out, size_t out_cap);
void kng_tui_format_uptime(uint64_t seconds, char *out, size_t out_cap);
void kng_tui_format_steps(uint64_t steps, char *out, size_t out_cap);
void kng_tui_format_power(int watts, char *out, size_t out_cap);
void kng_tui_format_local_hms(char *out, size_t out_cap);
void kng_tui_strip_ansi(const char *in, char *out, size_t out_cap);
size_t kng_tui_utf8_width(const char *s);

kng_tui_color_mode_t kng_tui_detect_color_mode(void);
bool kng_tui_is_interactive_tty(void);
bool kng_tui_query_size(int *out_cols, int *out_rows);
bool kng_tui_should_enable(bool force_tui, bool no_tui_flag, bool child_worker, bool eligible_mode);

/* Render a complete TUI frame as `rows` newline-separated lines (no trailing newline,
 * no cursor-home escapes) sized strictly to (cols, rows). For cols < 80 or rows < 16,
 * emits a compact borderless fallback that never overflows cols.
 * Returns byte length written to out_buf (excluding NUL). */
size_t kng_tui_render_frame(
    const kng_tui_snapshot_t *snap,
    const kng_tui_log_entry_t *logs,
    size_t log_count,
    int cols,
    int rows,
    kng_tui_color_mode_t color_mode,
    char *out_buf,
    size_t out_cap
);

/* Live TUI controller lifecycle */
kng_tui_t *kng_tui_create(volatile sig_atomic_t *stop_flag);
bool kng_tui_start(kng_tui_t *tui, const kng_tui_snapshot_t *initial_snap, uint64_t start_mono_ms);
void kng_tui_stop(kng_tui_t *tui, bool dump_recent_on_error);
void kng_tui_destroy(kng_tui_t *tui);
bool kng_tui_is_active(const kng_tui_t *tui);

void kng_tui_update_snapshot(kng_tui_t *tui, const kng_tui_snapshot_t *snap);
void kng_tui_set_banner(kng_tui_t *tui, const char *banner, bool is_error);
void kng_tui_push_log(kng_tui_t *tui, kng_tui_log_level_t level, const char *tag, const char *message);
void kng_tui_push_raw_line(kng_tui_t *tui, const char *line, const char *default_tag);

#if defined(__GNUC__) || defined(__clang__)
void kng_tui_logf(kng_tui_t *tui, kng_tui_log_level_t level, const char *tag, const char *fmt, ...)
    __attribute__((format(printf, 4, 5)));
#else
void kng_tui_logf(kng_tui_t *tui, kng_tui_log_level_t level, const char *tag, const char *fmt, ...);
#endif

#ifdef __cplusplus
}
#endif

#endif /* KNG_TUI_H */
