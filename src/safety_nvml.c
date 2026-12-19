#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "safety_watchdog.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <dirent.h>
#  include <dlfcn.h>
#  include <time.h>
#  include <unistd.h>
#endif

/* ============================================================================
 * Strictly Read-Only NVML Function Pointer Types (ZERO Hardware Mutation APIs!)
 * ============================================================================ */

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;

typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

#define NVML_SUCCESS         0
#define NVML_TEMPERATURE_GPU 0

typedef nvmlReturn_t (*fn_nvmlInit_v2)(void);
typedef nvmlReturn_t (*fn_nvmlShutdown)(void);
typedef nvmlReturn_t (*fn_nvmlDeviceGetHandleByIndex_v2)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetHandleByPciBusId_v2)(const char *, nvmlDevice_t *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetTemperature)(nvmlDevice_t, int, unsigned int *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetFanSpeed)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetPowerUsage)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetUtilizationRates)(nvmlDevice_t, nvmlUtilization_t *);

typedef struct {
    void *lib_handle;
    fn_nvmlInit_v2                      init_fn;
    fn_nvmlShutdown                     shutdown_fn;
    fn_nvmlDeviceGetHandleByIndex_v2    by_index_fn;
    fn_nvmlDeviceGetHandleByPciBusId_v2 by_pci_fn;
    fn_nvmlDeviceGetTemperature         get_temp_fn;
    fn_nvmlDeviceGetFanSpeed            get_fan_fn;
    fn_nvmlDeviceGetPowerUsage          get_power_fn;
    fn_nvmlDeviceGetUtilizationRates    get_util_fn;
} kng_nvml_api_t;

/* ==================== Safety Profiles ==================== */

static const kng_safety_profile_t SAFETY_PROFILES[4] = {
    { KNG_PROFILE_ECO,      "eco",      0.40, 66, 74, 64, 24.0, 32.0 },
    { KNG_PROFILE_BALANCED, "balanced", 0.65, 72, 80, 69, 28.0, 35.0 },
    { KNG_PROFILE_HIGH,     "high",     0.80, 76, 82, 72, 28.0, 35.0 },
    { KNG_PROFILE_RIG,      "rig",      0.95, 80, 84, 74, 28.0, 35.0 }
};

void kng_safety_profile_get(kng_safety_profile_id_t id, kng_safety_profile_t *out) {
    int idx = (int)id;
    if (idx < 0 || idx > 3) idx = (int)KNG_PROFILE_BALANCED;
    *out = SAFETY_PROFILES[idx];
}

static bool str_eq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

bool kng_safety_profile_by_name(const char *name, kng_safety_profile_t *out) {
    for (int i = 0; i < 4; ++i) {
        if (str_eq_ci(name, SAFETY_PROFILES[i].name)) {
            *out = SAFETY_PROFILES[i];
            return true;
        }
    }
    return false;
}

/* ==================== Dynamic Read-Only NVML Loader ==================== */

static void *dyn_sym(void *lib, const char *name) {
#if defined(_WIN32)
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

static void dyn_close(void *lib) {
    if (!lib) return;
#if defined(_WIN32)
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

static kng_nvml_api_t *nvml_try_load(void) {
    void *lib = NULL;
#if defined(_WIN32)
#  ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#    define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#  endif
    char sys_dir[MAX_PATH];
    UINT slen = GetSystemDirectoryA(sys_dir, (UINT)sizeof(sys_dir));
    if (slen > 0u && slen < sizeof(sys_dir) - 16u) {
        char nvml_path[MAX_PATH];
        int pn = snprintf(nvml_path, sizeof(nvml_path), "%s\\nvml.dll", sys_dir);
        if (pn > 0 && (size_t)pn < sizeof(nvml_path)) {
            lib = (void *)LoadLibraryExA(nvml_path, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
    }
    if (!lib) {
        lib = (void *)LoadLibraryExA("nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
#elif defined(__linux__)
    static const char *const NVML_LIBS[] = {
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
        "/usr/lib/libnvidia-ml.so.1",
        "/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
        "/lib64/libnvidia-ml.so.1",
        "/lib/libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/nvidia/current/libnvidia-ml.so.1",
        "/usr/lib/wsl/lib/libnvidia-ml.so.1",
        NULL
    };
    for (int i = 0; NVML_LIBS[i] && !lib; ++i) {
        lib = dlopen(NVML_LIBS[i], RTLD_LAZY | RTLD_LOCAL);
    }
#else
    /* macOS: no NVIDIA NVML */
    lib = NULL;
#endif
    if (!lib) return NULL;

    kng_nvml_api_t *api = (kng_nvml_api_t *)calloc(1, sizeof(kng_nvml_api_t));
    if (!api) {
        dyn_close(lib);
        return NULL;
    }
    api->lib_handle = lib;

    /* Load strictly read-only functions via memcpy to satisfy ISO C pedantic casts */
    void *p = NULL;
    p = dyn_sym(lib, "nvmlInit_v2");
    if (!p) p = dyn_sym(lib, "nvmlInit");
    memcpy(&api->init_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlShutdown");
    memcpy(&api->shutdown_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlDeviceGetHandleByIndex_v2");
    if (!p) p = dyn_sym(lib, "nvmlDeviceGetHandleByIndex");
    memcpy(&api->by_index_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
    if (!p) p = dyn_sym(lib, "nvmlDeviceGetHandleByPciBusId");
    memcpy(&api->by_pci_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlDeviceGetTemperature");
    memcpy(&api->get_temp_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlDeviceGetFanSpeed");
    memcpy(&api->get_fan_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlDeviceGetPowerUsage");
    memcpy(&api->get_power_fn, &p, sizeof(p));

    p = dyn_sym(lib, "nvmlDeviceGetUtilizationRates");
    memcpy(&api->get_util_fn, &p, sizeof(p));

    if (!api->init_fn || !api->get_temp_fn || (!api->by_index_fn && !api->by_pci_fn)) {
        dyn_close(lib);
        free(api);
        return NULL;
    }
    if (api->init_fn() != NVML_SUCCESS) {
        dyn_close(lib);
        free(api);
        return NULL;
    }
    return api;
}

static bool wd_is_non_nvidia_host_managed(const char *pci_bus_id) {
    if (!pci_bus_id || !pci_bus_id[0]) return false;
    return strncmp(pci_bus_id, "apple-uma:", 10) == 0 ||
           strncmp(pci_bus_id, "cpu", 3) == 0;
}

/* ==================== Lifecycle ==================== */

bool kng_watchdog_init(
    kng_watchdog_t *wd,
    kng_safety_profile_id_t profile_id,
    bool accept_rig_mode,
    int32_t max_temp_override_c,
    bool allow_battery,
    const char *pci_bus_id,
    int32_t fallback_nvml_index
) {
    memset(wd, 0, sizeof(*wd));
    if (profile_id == KNG_PROFILE_RIG && !accept_rig_mode) {
        fprintf(stderr,
                "[safety] REFUSED: 'rig' profile (95%% duty / 84C cap) requires explicit --i-accept-rig-mode.\n");
        return false;
    }

    kng_safety_profile_get(profile_id, &wd->profile);
    if (max_temp_override_c > 0) {
        /* Only allow lowering or clamping safely within [55..84] */
        int32_t clamped = max_temp_override_c;
        if (clamped < 55) clamped = 55;
        if (clamped > wd->profile.hard_pause_c) clamped = wd->profile.hard_pause_c;
        wd->profile.hard_pause_c  = clamped;
        if (wd->profile.target_temp_c > clamped - 4) {
            wd->profile.target_temp_c = clamped - 4;
        }
        if (wd->profile.resume_temp_c > wd->profile.target_temp_c - 2) {
            wd->profile.resume_temp_c = wd->profile.target_temp_c - 2;
        }
    }

    wd->allow_battery   = allow_battery;
    wd->nvml_device_idx = (fallback_nvml_index >= 0) ? fallback_nvml_index : 0;
    if (pci_bus_id && pci_bus_id[0]) {
        snprintf(wd->pci_bus_id, sizeof(wd->pci_bus_id), "%s", pci_bus_id);
    }

    bool host_managed = wd_is_non_nvidia_host_managed(wd->pci_bus_id);

    /* Skip dlopen("libnvidia-ml.so.1") and /dev/nvidiactl ioctls when no physical NVIDIA GPU is bound */
    kng_nvml_api_t *api = (!host_managed && ((pci_bus_id && pci_bus_id[0]) || fallback_nvml_index >= 0))
        ? nvml_try_load() : NULL;
    if (api) {
        nvmlDevice_t dev = NULL;
        nvmlReturn_t rc = -1;
        const char *cvd = getenv("CUDA_VISIBLE_DEVICES");
        bool cvd_set = (cvd != NULL && cvd[0] != '\0');
        if (wd->pci_bus_id[0] && api->by_pci_fn) {
            rc = api->by_pci_fn(wd->pci_bus_id, &dev);
            if (rc != NVML_SUCCESS && cvd_set) {
                fprintf(stderr,
                        "[safety] WARNING: NVML PCI lookup failed for '%s' under CUDA_VISIBLE_DEVICES; "
                        "skipping index fallback to avoid reading wrong physical GPU.\n",
                        wd->pci_bus_id);
            }
        }
        if (rc != NVML_SUCCESS && !cvd_set && api->by_index_fn) {
            rc = api->by_index_fn((unsigned int)wd->nvml_device_idx, &dev);
        }
        if (rc == NVML_SUCCESS && dev != NULL) {
            wd->nvml_lib    = api;
            wd->nvml_dev    = dev;
            wd->nvml_loaded = true;
        } else {
            if (api->shutdown_fn) api->shutdown_fn();
            dyn_close(api->lib_handle);
            free(api);
        }
    }

    if (wd->nvml_loaded || host_managed) {
        wd->current_duty = wd->profile.max_duty;
    } else {
        wd->current_duty = (wd->profile.max_duty < KNG_FAILSAFE_DUTY_CAP)
            ? wd->profile.max_duty : KNG_FAILSAFE_DUTY_CAP;
        wd->nvml_warned = true;
        fprintf(stderr,
                "[safety] WARNING: Read-only NVML telemetry unavailable; "
                "failing safe to <= %.0f%% duty cap.\n",
                wd->current_duty * 100.0);
    }

    wd->ema_slice_ms         = 0.0;
    wd->emergency_pause_kind = KNG_WD_RUN;
    wd->last_action          = KNG_WD_RUN;
    return true;
}

void kng_watchdog_shutdown(kng_watchdog_t *wd) {
    if (!wd) return;
    if (wd->nvml_lib) {
        kng_nvml_api_t *api = (kng_nvml_api_t *)wd->nvml_lib;
        if (api->shutdown_fn) api->shutdown_fn();
        dyn_close(api->lib_handle);
        free(api);
        wd->nvml_lib = NULL;
        wd->nvml_dev = NULL;
        wd->nvml_loaded = false;
    }
}

void kng_watchdog_set_ignore_fan_zero(kng_watchdog_t *wd, bool ignore) {
    if (wd) wd->ignore_fan_zero = ignore;
}

/* ==================== Battery Guard ==================== */

bool kng_watchdog_read_battery_sysfs(const char *sysfs_dir) {
#if defined(_WIN32)
    (void)sysfs_dir;
    return false;
#else
    if (!sysfs_dir || !sysfs_dir[0]) return false;
    DIR *dir = opendir(sysfs_dir);
    if (!dir) return false;
    bool has_battery             = false;
    bool ac_online               = false;
    bool any_battery_status_read = false;
    bool any_battery_discharging = false;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char path[1024];
        char buf[64];
        int pn = snprintf(path, sizeof(path), "%s/%s/scope", sysfs_dir, ent->d_name);
        if (pn <= 0 || (size_t)pn >= sizeof(path)) continue;
        FILE *sfp = fopen(path, "r");
        if (sfp) {
            bool is_device = (fgets(buf, sizeof(buf), sfp) != NULL && strncmp(buf, "Device", 6) == 0);
            fclose(sfp);
            if (is_device) continue;
        }
        pn = snprintf(path, sizeof(path), "%s/%s/type", sysfs_dir, ent->d_name);
        if (pn <= 0 || (size_t)pn >= sizeof(path)) continue;
        FILE *fp = fopen(path, "r");
        if (!fp) continue;
        if (fgets(buf, sizeof(buf), fp)) {
            if (strncmp(buf, "Battery", 7) == 0) {
                has_battery = true;
                fclose(fp);
                fp = NULL;
                pn = snprintf(path, sizeof(path), "%s/%s/status", sysfs_dir, ent->d_name);
                if (pn > 0 && (size_t)pn < sizeof(path)) {
                    FILE *st_fp = fopen(path, "r");
                    if (st_fp) {
                        if (fgets(buf, sizeof(buf), st_fp)) {
                            any_battery_status_read = true;
                            if (strncmp(buf, "Discharging", 11) == 0) {
                                any_battery_discharging = true;
                            }
                        }
                        fclose(st_fp);
                    }
                }
            } else if (strncmp(buf, "Mains", 5) == 0 || strncmp(buf, "USB", 3) == 0) {
                fclose(fp);
                fp = NULL;
                pn = snprintf(path, sizeof(path), "%s/%s/online", sysfs_dir, ent->d_name);
                if (pn > 0 && (size_t)pn < sizeof(path)) {
                    fp = fopen(path, "r");
                    if (fp && fgets(buf, sizeof(buf), fp)) {
                        if (buf[0] == '1') ac_online = true;
                    }
                }
            }
        }
        if (fp) fclose(fp);
    }
    closedir(dir);
    if (!has_battery || ac_online) return false;
    if (any_battery_status_read && !any_battery_discharging) return false;
    return true;
#endif
}

bool kng_watchdog_read_battery(void) {
#if defined(_WIN32)
    SYSTEM_POWER_STATUS sps;
    if (GetSystemPowerStatus(&sps)) {
        /* ACLineStatus: 0 = Offline (battery), 1 = Online (AC), 255 = Unknown */
        return sps.ACLineStatus == 0;
    }
    return false;
#elif defined(__linux__)
    return kng_watchdog_read_battery_sysfs("/sys/class/power_supply");
#else
    return false;
#endif
}

/* ==================== Live Read-Only Telemetry Poll ==================== */

void kng_watchdog_poll_hw(kng_watchdog_t *wd, kng_telemetry_t *out_tel) {
    memset(out_tel, 0, sizeof(*out_tel));
    out_tel->on_battery = kng_watchdog_read_battery();

    if (!wd || !wd->nvml_loaded || !wd->nvml_lib || !wd->nvml_dev) {
        out_tel->nvml_ok = false;
        return;
    }

    kng_nvml_api_t *api = (kng_nvml_api_t *)wd->nvml_lib;
    nvmlDevice_t dev = wd->nvml_dev;

    unsigned int temp = 0;
    if (api->get_temp_fn && api->get_temp_fn(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
        out_tel->nvml_ok = true;
        out_tel->temp_supported = true;
        out_tel->temp_c = (int32_t)temp;
    }

    unsigned int fan = 0;
    if (api->get_fan_fn && api->get_fan_fn(dev, &fan) == NVML_SUCCESS) {
        out_tel->fan_supported = true;
        out_tel->fan_pct = (int32_t)fan;
    }

    unsigned int power = 0;
    if (api->get_power_fn && api->get_power_fn(dev, &power) == NVML_SUCCESS) {
        out_tel->power_supported = true;
        out_tel->power_mw = power;
    }

    nvmlUtilization_t util;
    memset(&util, 0, sizeof(util));
    if (api->get_util_fn && api->get_util_fn(dev, &util) == NVML_SUCCESS) {
        out_tel->util_supported = true;
        out_tel->gpu_util_pct = util.gpu;
    }
}

/* ==================== Deterministic PI Thermal Governor ==================== */

kng_watchdog_action_t kng_watchdog_step(
    kng_watchdog_t *wd,
    const kng_telemetry_t *tel,
    uint64_t now_ms
) {
    wd->last_telemetry = *tel;
    wd->last_poll_ms   = now_ms;

    /* 1. Battery guard preserves emergency_pause_kind instead of clearing it */
    if (tel->on_battery && !wd->allow_battery) {
        wd->current_duty = 0.0;
        wd->last_action  = KNG_WD_PAUSE_BATTERY;
        return KNG_WD_PAUSE_BATTERY;
    }

    /* 2. Fail CLOSED if an emergency thermal/fan pause is active when NVML fails */
    if (!tel->nvml_ok || !tel->temp_supported) {
        if (wd->emergency_pause_kind != KNG_WD_RUN || now_ms < wd->pause_until_ms) {
            wd->current_duty = 0.0;
            wd->pi_integral  = 0.0;
            wd->last_action  = (wd->emergency_pause_kind != KNG_WD_RUN)
                ? wd->emergency_pause_kind : KNG_WD_PAUSE_THERMAL;
            return wd->last_action;
        }
        double cap = wd->profile.max_duty;
        if (!wd_is_non_nvidia_host_managed(wd->pci_bus_id) && cap > KNG_FAILSAFE_DUTY_CAP) {
            cap = KNG_FAILSAFE_DUTY_CAP;
        }
        wd->current_duty = cap;
        wd->pi_integral  = 0.0;
        wd->last_action  = KNG_WD_RUN;
        return KNG_WD_RUN;
    }

    /* 3. Fan-health emergency fault: 0% fan while GPU >= 65C (unless ignore_fan_zero is set) */
    if (!wd->ignore_fan_zero && tel->fan_supported && tel->fan_pct == 0 && tel->temp_c >= KNG_FAN_FAULT_MIN_TEMP_C) {
        wd->pause_until_ms       = now_ms + KNG_THERMAL_PAUSE_MS;
        wd->current_duty         = 0.0;
        wd->pi_integral          = 0.0;
        wd->emergency_pause_kind = KNG_WD_PAUSE_FAN_FAULT;
        wd->last_action          = KNG_WD_PAUSE_FAN_FAULT;
        return KNG_WD_PAUSE_FAN_FAULT;
    }

    /* 4. Hard thermal ceiling emergency pause (30s) */
    if (tel->temp_c >= wd->profile.hard_pause_c) {
        wd->pause_until_ms = now_ms + KNG_THERMAL_PAUSE_MS;
        wd->current_duty   = 0.0;
        wd->pi_integral    = 0.0;
        if (wd->emergency_pause_kind != KNG_WD_PAUSE_FAN_FAULT) {
            wd->emergency_pause_kind = KNG_WD_PAUSE_THERMAL;
        }
        wd->last_action = wd->emergency_pause_kind;
        return wd->last_action;
    }

    /* 5. Active emergency cooldown hold + hysteresis resume */
    if (wd->emergency_pause_kind != KNG_WD_RUN) {
        bool timer_active = (now_ms < wd->pause_until_ms);
        bool too_warm     = (tel->temp_c > wd->profile.resume_temp_c);
        bool fan_still_0  = (!wd->ignore_fan_zero
                             && wd->emergency_pause_kind == KNG_WD_PAUSE_FAN_FAULT
                             && (!tel->fan_supported || tel->fan_pct == 0)
                             && tel->temp_c >= 60);
        if (timer_active || too_warm || fan_still_0) {
            wd->current_duty = 0.0;
            wd->last_action  = wd->emergency_pause_kind;
            return wd->emergency_pause_kind;
        }
        /* Hysteresis cleared: gently resume at min(max_duty, 0.35) */
        wd->current_duty         = (wd->profile.max_duty < 0.35) ? wd->profile.max_duty : 0.35;
        wd->pi_integral          = 0.0;
        wd->emergency_pause_kind = KNG_WD_RUN;
        wd->last_action          = KNG_WD_RUN;
        return KNG_WD_RUN;
    }

    /* 6. Smooth PI Thermal Governor around profile.target_temp_c with conditional anti-windup */
    double err = (double)(wd->profile.target_temp_c - tel->temp_c); /* >0 cool, <0 hot */
    const double kp = 0.035;
    const double ki = 0.008;

    /* Reset positive integral immediately upon crossing above target so thermal shed has zero lag */
    if (err < 0.0 && wd->pi_integral > 0.0) {
        wd->pi_integral = 0.0;
    }

    /* Conditional integration: do not wind up integral while already saturated at duty limits */
    bool sat_hi = (wd->current_duty >= wd->profile.max_duty - 1e-9) && (err > 0.0);
    bool sat_lo = (wd->current_duty <= KNG_MIN_DUTY + 1e-9) && (err < 0.0);
    if (!sat_hi && !sat_lo) {
        wd->pi_integral += err;
        if (wd->pi_integral > 20.0)  wd->pi_integral = 20.0;
        if (wd->pi_integral < -40.0) wd->pi_integral = -40.0;
    }

    double next_duty;
    if (err >= 3.0) {
        /* Cool: ramp gently toward max_duty (+3% per 1s tick) */
        next_duty = wd->current_duty + 0.03;
    } else {
        double delta = kp * err + ki * wd->pi_integral;
        /* Limit single-tick upward ramp, allow faster downward thermal shed */
        if (delta > 0.025) delta = 0.025;
        if (delta < -0.15) delta = -0.15;
        next_duty = wd->current_duty + delta;
    }

    if (next_duty > wd->profile.max_duty) next_duty = wd->profile.max_duty;
    if (next_duty < KNG_MIN_DUTY)         next_duty = KNG_MIN_DUTY;
    wd->current_duty = next_duty;
    wd->last_action  = KNG_WD_RUN;
    return KNG_WD_RUN;
}

kng_watchdog_action_t kng_watchdog_tick(kng_watchdog_t *wd, uint64_t now_ms) {
    if (wd->last_poll_ms != 0 && now_ms < wd->last_poll_ms + KNG_POLL_INTERVAL_MS) {
        return wd->last_action;
    }
    kng_telemetry_t tel;
    kng_watchdog_poll_hw(wd, &tel);
    return kng_watchdog_step(wd, &tel, now_ms);
}

/* ==================== WDDM TDR Slice Cap Tuner (<= 28ms target, <= 35ms hard) ==================== */

uint32_t kng_watchdog_tune_steps(
    kng_watchdog_t *wd,
    uint32_t current_steps,
    double measured_slice_ms,
    uint32_t min_steps,
    uint32_t max_steps
) {
    if (min_steps < 1u) min_steps = 1u;
    if (max_steps < min_steps) max_steps = min_steps;
    if (current_steps < min_steps) current_steps = min_steps;
    if (!isfinite(measured_slice_ms) || measured_slice_ms <= 0.0) {
        wd->consecutive_over_cap++;
        uint32_t next_safe = current_steps / 2u;
        if (next_safe < min_steps) next_safe = min_steps;
        if (next_safe > max_steps) next_safe = max_steps;
        return next_safe;
    }

    wd->ema_slice_ms = (wd->ema_slice_ms <= 0.0)
        ? measured_slice_ms
        : (0.65 * wd->ema_slice_ms + 0.35 * measured_slice_ms);

    double target = wd->profile.target_slice_ms;
    double hard   = wd->profile.max_slice_ms;
    if (target > KNG_DEFAULT_TARGET_SLICE_MS) target = KNG_DEFAULT_TARGET_SLICE_MS;
    if (hard   > KNG_HARD_MAX_SLICE_MS)       hard   = KNG_HARD_MAX_SLICE_MS;

    uint32_t next = current_steps;
    if (measured_slice_ms > hard) {
        /* Immediate fast backoff well below Windows 2,000ms WDDM TDR */
        wd->consecutive_over_cap++;
        double ratio = (target * 0.80) / measured_slice_ms;
        if (ratio > 0.65) ratio = 0.65;
        next = (uint32_t)floor((double)current_steps * ratio);
    } else if (measured_slice_ms > target) {
        wd->consecutive_over_cap++;
        double ratio = (target * 0.92) / measured_slice_ms;
        next = (uint32_t)floor((double)current_steps * ratio);
        if (next >= current_steps && current_steps > min_steps) next = current_steps - 1u;
    } else {
        wd->consecutive_over_cap = 0;
        if (wd->ema_slice_ms < target * 0.82) {
            double ref_ms = (wd->ema_slice_ms < target * 0.25 && measured_slice_ms > wd->ema_slice_ms)
                ? measured_slice_ms : wd->ema_slice_ms;
            double ratio = (target * 0.90) / ref_ms;
            double max_ratio = (wd->ema_slice_ms < target * 0.25) ? 8.0 : 1.25;
            if (ratio > max_ratio) ratio = max_ratio;
            next = (uint32_t)ceil((double)current_steps * ratio);
        }
    }

    if (next < min_steps) next = min_steps;
    if (next > max_steps) next = max_steps;
    return next;
}

double kng_watchdog_rest_ms(const kng_watchdog_t *wd, double busy_slice_ms) {
    if (!wd || !isfinite(busy_slice_ms) || busy_slice_ms <= 0.0) return 0.0;
    double duty = wd->current_duty;
    if (duty <= 0.0) return 250.0;
    if (duty >= 0.995) return 0.0;
    double rest = busy_slice_ms * ((1.0 / duty) - 1.0);
    if (rest < 0.0) rest = 0.0;
    if (rest > 1000.0) rest = 1000.0;
    return rest;
}

/* ==================== Clock & Sleep ==================== */

uint64_t kng_monotonic_ms(void) {
#if defined(_WIN32)
    return (uint64_t)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

void kng_sleep_ms(uint32_t ms) {
    if (ms == 0u) return;
#if defined(_WIN32)
    Sleep(ms);
#else
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000u);
    req.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&req, NULL);
#endif
}
