#ifndef KNG_SAFETY_WATCHDOG_H
#define KNG_SAFETY_WATCHDOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Ironclad Anti-Brick / Anti-Crash Safety Watchdog
 *   - Strictly READ-ONLY NVML telemetry via dynamic dlopen / LoadLibraryA
 *   - ZERO hardware mutations (never sets clocks, voltages, power limits, fans)
 *   - Hard WDDM TDR kernel slice cap (<= 28ms default, <= 35ms max)
 *   - 4 Safety Profiles: eco, balanced (default), high, rig (requires opt-in)
 *   - PI Thermal Governor + 0-RPM Fan Fault Guard + NVML-Unavailable Fail-Safe
 *   - Battery Guard (Linux /sys/class/power_supply + Windows GetSystemPowerStatus)
 * ============================================================================ */

typedef enum {
    KNG_PROFILE_ECO      = 0,
    KNG_PROFILE_BALANCED = 1,
    KNG_PROFILE_HIGH     = 2,
    KNG_PROFILE_RIG      = 3
} kng_safety_profile_id_t;

typedef struct {
    kng_safety_profile_id_t id;
    const char             *name;
    double                  max_duty;        /* [0.10 .. 0.95] */
    int32_t                 target_temp_c;   /* PI setpoint */
    int32_t                 hard_pause_c;    /* Immediate 30s thermal pause */
    int32_t                 resume_temp_c;   /* Hysteresis resume threshold */
    double                  target_slice_ms; /* Default <= 28.0 ms */
    double                  max_slice_ms;    /* Hard ceiling <= 35.0 ms */
} kng_safety_profile_t;

typedef struct {
    bool     nvml_ok;          /* True if telemetry was read from NVML */
    bool     temp_supported;
    bool     fan_supported;
    bool     power_supported;
    bool     util_supported;
    int32_t  temp_c;
    int32_t  fan_pct;          /* 0..100 */
    uint32_t power_mw;
    uint32_t gpu_util_pct;
    bool     on_battery;
} kng_telemetry_t;

typedef enum {
    KNG_WD_RUN             = 0,
    KNG_WD_PAUSE_THERMAL   = 1,
    KNG_WD_PAUSE_FAN_FAULT = 2,
    KNG_WD_PAUSE_BATTERY   = 3
} kng_watchdog_action_t;

typedef struct {
    kng_safety_profile_t  profile;
    bool                  allow_battery;
    bool                  ignore_fan_zero;
    bool                  nvml_loaded;
    bool                  nvml_warned;
    int32_t               nvml_device_idx;
    char                  pci_bus_id[32];

    /* PI Thermal Governor State */
    double                current_duty;
    double                pi_integral;
    uint64_t              last_poll_ms;
    uint64_t              pause_until_ms;
    kng_watchdog_action_t emergency_pause_kind; /* Sticky THERMAL or FAN_FAULT latch */
    kng_watchdog_action_t last_action;
    kng_telemetry_t       last_telemetry;

    /* Dynamic Slice Tuner State */
    double                ema_slice_ms;
    uint32_t              consecutive_over_cap;

    /* Macro-Window Burst Duty Accumulator (prevents GPU SMU clock collapse on micro-PWM sleeps) */
    double                burst_busy_ms;
    double                burst_rest_debt_ms;

    /* Opaque NVML dynamic library handle & device handle */
    void                 *nvml_lib;
    void                 *nvml_dev;
} kng_watchdog_t;

/* Constants */
#define KNG_FAILSAFE_DUTY_CAP          0.45
#define KNG_MIN_DUTY                   0.10
#define KNG_THERMAL_PAUSE_MS           30000ULL
#define KNG_FAN_FAULT_MIN_TEMP_C       65
#define KNG_POLL_INTERVAL_MS           1000ULL
#define KNG_DEFAULT_TARGET_SLICE_MS    28.0
#define KNG_HARD_MAX_SLICE_MS          35.0

/* Profile Lookup & Validation */
bool kng_safety_profile_by_name(const char *name, kng_safety_profile_t *out);
void kng_safety_profile_get(kng_safety_profile_id_t id, kng_safety_profile_t *out);

/* Lifecycle */
bool kng_watchdog_init(
    kng_watchdog_t *wd,
    kng_safety_profile_id_t profile_id,
    bool accept_rig_mode,
    int32_t max_temp_override_c, /* <= 0 to use profile default */
    bool allow_battery,
    const char *pci_bus_id,      /* preferred: matches exact CUDA GPU */
    int32_t fallback_nvml_index  /* used only if pci_bus_id is NULL/empty */
);
void kng_watchdog_shutdown(kng_watchdog_t *wd);
void kng_watchdog_set_ignore_fan_zero(kng_watchdog_t *wd, bool ignore);

/* Live Hardware Read-Only Polling (NVML + OS Battery Check) */
bool kng_watchdog_read_battery(void);
bool kng_watchdog_read_battery_sysfs(const char *sysfs_dir);
void kng_watchdog_poll_hw(kng_watchdog_t *wd, kng_telemetry_t *out_tel);

/* Pure Deterministic PI Governor Step (used both live AND by unit self-tests!) */
kng_watchdog_action_t kng_watchdog_step(
    kng_watchdog_t *wd,
    const kng_telemetry_t *tel,
    uint64_t now_ms
);

/* Convenience live poll + step (rate-limited to 1 Hz internally) */
kng_watchdog_action_t kng_watchdog_tick(kng_watchdog_t *wd, uint64_t now_ms);

/* Hard TDR Kernel Slice Cap Tuner (holds slice_ms <= target_slice_ms <= 35 ms) */
uint32_t kng_watchdog_tune_steps(
    kng_watchdog_t *wd,
    uint32_t current_steps,
    double measured_slice_ms,
    uint32_t min_steps,
    uint32_t max_steps
);

/* Duty-Cycle Rest Calculator (returns ms to sleep after a busy slice) */
double kng_watchdog_rest_ms(const kng_watchdog_t *wd, double busy_slice_ms);

/* Macro-window duty-cycle rest accumulator: executes back-to-back TDR-safe slices up to
 * min_burst_busy_ms before sleeping the accumulated rest debt, preserving exact average duty
 * cycle and <=28ms WDDM preemption while letting GPU boost clocks reach P0. */
double kng_watchdog_burst_rest_ms(
    kng_watchdog_t *wd,
    double busy_slice_ms,
    double min_burst_busy_ms
);

/* Monotonic Millisecond Clock & Interruptible Sleep */
uint64_t kng_monotonic_ms(void);
void     kng_sleep_ms(uint32_t ms);

#ifdef __cplusplus
}
#endif

#endif /* KNG_SAFETY_WATCHDOG_H */
