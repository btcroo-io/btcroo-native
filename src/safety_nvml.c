#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "kng_safety_nvml.h"
#include "safety_watchdog.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#    define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#  endif
#else
#  include <dirent.h>
#  include <dlfcn.h>
#  include <pthread.h>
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

typedef enum {
    TELEM_NVML            = 0,
    TELEM_AMD_LINUX_SYSFS = 1,
    TELEM_AMD_WIN_ADLX    = 2
} kng_telem_kind_t;

typedef struct kng_adlx_gpu kng_adlx_gpu_t;
typedef struct kng_adlx_gpu_list kng_adlx_gpu_list_t;
typedef struct kng_adlx_gpu_metrics kng_adlx_gpu_metrics_t;
typedef struct kng_adlx_perf_mon kng_adlx_perf_mon_t;
typedef struct kng_adlx_sys kng_adlx_sys_t;

typedef struct {
    kng_telem_kind_t kind;
    union {
        struct {
            kng_nvml_api_t *api;
            nvmlDevice_t    dev;
        } nvml;
        struct {
            char hwmon_dir[512];
            char device_dir[512];
        } amd_sysfs;
        struct {
            void                 *lib_handle;
#if defined(_WIN32)
            int (__cdecl         *terminate_fn)(void);
#else
            void                 *terminate_fn;
#endif
            kng_adlx_sys_t       *sys;
            kng_adlx_perf_mon_t  *perf;
            kng_adlx_gpu_t       *gpu;
        } amd_adlx;
    } u;
} kng_telem_ctx_t;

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

/* ==================== Dynamic Read-Only AMD Telemetry Loaders ==================== */

#if defined(__linux__)
static bool wd_looks_like_pci_bdf(const char *s) {
    if (!s || !s[0]) return false;
    bool has_colon = false;
    bool has_dot = false;
    for (const char *p = s; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == ':') {
            has_colon = true;
        } else if (c == '.') {
            has_dot = true;
        } else if (!isxdigit(c)) {
            return false;
        }
    }
    return has_colon && has_dot;
}

static bool sysfs_read_i64(const char *dir, const char *name, int64_t *out_val) {
    char path[600];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return false;
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char buf[64];
    bool ok = false;
    if (fgets(buf, sizeof(buf), fp)) {
        char *endp = NULL;
        long long v = strtoll(buf, &endp, 10);
        if (endp != buf) {
            *out_val = (int64_t)v;
            ok = true;
        }
    }
    fclose(fp);
    return ok;
}

static kng_telem_ctx_t *amd_linux_sysfs_try_open(const char *pci_bus_id, int32_t fallback_index) {
    DIR *drm = opendir("/sys/class/drm");
    if (!drm) return NULL;

    typedef struct {
        int  card_num;
        char device_dir[512];
        char pci_slot[64];
    } amd_drm_card_t;

    amd_drm_card_t cards[64];
    int n_cards = 0;

    struct dirent *ent;
    while ((ent = readdir(drm)) != NULL && n_cards < 64) {
        if (strncmp(ent->d_name, "card", 4) != 0 || !isdigit((unsigned char)ent->d_name[4])) {
            continue;
        }
        bool digits_only = true;
        for (const char *p = ent->d_name + 4; *p; ++p) {
            if (!isdigit((unsigned char)*p)) {
                digits_only = false;
                break;
            }
        }
        if (!digits_only) continue;

        char dev_dir[512];
        int dn = snprintf(dev_dir, sizeof(dev_dir), "/sys/class/drm/%s/device", ent->d_name);
        if (dn <= 0 || (size_t)dn >= sizeof(dev_dir)) continue;

        char vpath[560];
        int vn = snprintf(vpath, sizeof(vpath), "%s/vendor", dev_dir);
        if (vn <= 0 || (size_t)vn >= sizeof(vpath)) continue;
        FILE *vfp = fopen(vpath, "r");
        if (!vfp) continue;
        char vbuf[64];
        bool is_amd = false;
        if (fgets(vbuf, sizeof(vbuf), vfp)) {
            if (strtoul(vbuf, NULL, 16) == 0x1002UL) {
                is_amd = true;
            }
        }
        fclose(vfp);
        if (!is_amd) continue;

        amd_drm_card_t c;
        memset(&c, 0, sizeof(c));
        c.card_num = atoi(ent->d_name + 4);
        snprintf(c.device_dir, sizeof(c.device_dir), "%s", dev_dir);

        char upath[560];
        int un = snprintf(upath, sizeof(upath), "%s/uevent", dev_dir);
        if (un > 0 && (size_t)un < sizeof(upath)) {
            FILE *ufp = fopen(upath, "r");
            if (ufp) {
                char uline[256];
                while (fgets(uline, sizeof(uline), ufp)) {
                    if (strncmp(uline, "PCI_SLOT_NAME=", 14) == 0) {
                        const char *val = uline + 14;
                        size_t len = strlen(val);
                        while (len > 0u &&
                               (val[len - 1u] == '\n' || val[len - 1u] == '\r' ||
                                val[len - 1u] == ' ' || val[len - 1u] == '\t')) {
                            len--;
                        }
                        if (len >= sizeof(c.pci_slot)) len = sizeof(c.pci_slot) - 1u;
                        memcpy(c.pci_slot, val, len);
                        c.pci_slot[len] = '\0';
                        break;
                    }
                }
                fclose(ufp);
            }
        }
        cards[n_cards++] = c;
    }
    closedir(drm);

    if (n_cards == 0) return NULL;

    for (int i = 1; i < n_cards; ++i) {
        amd_drm_card_t key = cards[i];
        int j = i - 1;
        while (j >= 0 && cards[j].card_num > key.card_num) {
            cards[j + 1] = cards[j];
            j--;
        }
        cards[j + 1] = key;
    }

    const amd_drm_card_t *sel = NULL;
    if (wd_looks_like_pci_bdf(pci_bus_id)) {
        size_t req_len = strlen(pci_bus_id);
        for (int i = 0; i < n_cards; ++i) {
            if (!cards[i].pci_slot[0]) continue;
            if (str_eq_ci(cards[i].pci_slot, pci_bus_id)) {
                sel = &cards[i];
                break;
            }
            if (req_len == 7u && strlen(cards[i].pci_slot) == 12u &&
                cards[i].pci_slot[4] == ':' && str_eq_ci(cards[i].pci_slot + 5, pci_bus_id)) {
                sel = &cards[i];
                break;
            }
        }
    } else if (fallback_index >= 0 && fallback_index < n_cards) {
        sel = &cards[fallback_index];
    }
    if (!sel) return NULL;

    char hw_root[560];
    int hn = snprintf(hw_root, sizeof(hw_root), "%s/hwmon", sel->device_dir);
    if (hn <= 0 || (size_t)hn >= sizeof(hw_root)) return NULL;

    DIR *hw = opendir(hw_root);
    if (!hw) return NULL;

    char chosen_hwmon[512] = "";
    while ((ent = readdir(hw)) != NULL) {
        if (strncmp(ent->d_name, "hwmon", 5) != 0 || !isdigit((unsigned char)ent->d_name[5])) {
            continue;
        }
        char cand[512];
        int cn = snprintf(cand, sizeof(cand), "%s/%s", hw_root, ent->d_name);
        if (cn <= 0 || (size_t)cn >= sizeof(cand)) continue;
        int64_t dummy = 0;
        if (sysfs_read_i64(cand, "temp1_input", &dummy) ||
            sysfs_read_i64(cand, "temp2_input", &dummy)) {
            snprintf(chosen_hwmon, sizeof(chosen_hwmon), "%s", cand);
            break;
        }
    }
    closedir(hw);

    if (!chosen_hwmon[0]) return NULL;

    kng_telem_ctx_t *ctx = (kng_telem_ctx_t *)calloc(1u, sizeof(kng_telem_ctx_t));
    if (!ctx) return NULL;
    ctx->kind = TELEM_AMD_LINUX_SYSFS;
    snprintf(ctx->u.amd_sysfs.hwmon_dir, sizeof(ctx->u.amd_sysfs.hwmon_dir), "%s", chosen_hwmon);
    snprintf(ctx->u.amd_sysfs.device_dir, sizeof(ctx->u.amd_sysfs.device_dir), "%s", sel->device_dir);
    return ctx;
}
#endif

#if defined(_WIN32)
/* Exact C ABI vtables from official GPUOpen ADLX headers (strictly read-only slots used) */
#define KNG_ADLX_OK               0
#define KNG_ADLX_GPUTYPE_DISCRETE 2

typedef int (__cdecl *fn_ADLXQueryFullVersion)(uint64_t *fullVersion);
typedef int (__cdecl *fn_ADLXInitialize)(uint64_t version, kng_adlx_sys_t **ppSystem);
typedef int (__cdecl *fn_ADLXTerminate)(void);

typedef struct {
    long (__stdcall *Acquire)(kng_adlx_gpu_t *pThis);                  /* slot 0 */
    long (__stdcall *Release)(kng_adlx_gpu_t *pThis);                  /* slot 1 */
    int  (__stdcall *QueryInterface)(kng_adlx_gpu_t *, const wchar_t *, void **); /* slot 2 */
    int  (__stdcall *VendorId)(kng_adlx_gpu_t *pThis, const char **);  /* slot 3 */
    int  (__stdcall *ASICFamilyType)(kng_adlx_gpu_t *pThis, int *);    /* slot 4 */
    int  (__stdcall *Type)(kng_adlx_gpu_t *pThis, int32_t *gpuType);   /* slot 5 */
    int  (__stdcall *IsExternal)(kng_adlx_gpu_t *pThis, uint8_t *);    /* slot 6 */
    int  (__stdcall *Name)(kng_adlx_gpu_t *pThis, const char **name);  /* slot 7 */
    void *reserved_8_to_17[10];                                        /* slots 8..17 */
    int  (__stdcall *UniqueId)(kng_adlx_gpu_t *pThis, int32_t *id);    /* slot 18 */
} kng_adlx_gpu_vtbl_t;

struct kng_adlx_gpu {
    const kng_adlx_gpu_vtbl_t *pVtbl;
};

typedef struct {
    long     (__stdcall *Acquire)(kng_adlx_gpu_list_t *pThis);         /* slot 0 */
    long     (__stdcall *Release)(kng_adlx_gpu_list_t *pThis);         /* slot 1 */
    int      (__stdcall *QueryInterface)(kng_adlx_gpu_list_t *, const wchar_t *, void **); /* slot 2 */
    uint32_t (__stdcall *Size)(kng_adlx_gpu_list_t *pThis);            /* slot 3 */
    void     *reserved_4_to_10[7];                                     /* slots 4..10 */
    int      (__stdcall *At_GPUList)(kng_adlx_gpu_list_t *pThis, uint32_t loc, kng_adlx_gpu_t **ppItem); /* slot 11 */
} kng_adlx_gpu_list_vtbl_t;

struct kng_adlx_gpu_list {
    const kng_adlx_gpu_list_vtbl_t *pVtbl;
};

typedef struct {
    long (__stdcall *Acquire)(kng_adlx_gpu_metrics_t *pThis);                         /* slot 0 */
    long (__stdcall *Release)(kng_adlx_gpu_metrics_t *pThis);                         /* slot 1 */
    int  (__stdcall *QueryInterface)(kng_adlx_gpu_metrics_t *, const wchar_t *, void **); /* slot 2 */
    int  (__stdcall *TimeStamp)(kng_adlx_gpu_metrics_t *pThis, int64_t *ms);          /* slot 3 */
    int  (__stdcall *GPUUsage)(kng_adlx_gpu_metrics_t *pThis, double *data);          /* slot 4 */
    void *reserved_5_6[2];                                                            /* slots 5..6 */
    int  (__stdcall *GPUTemperature)(kng_adlx_gpu_metrics_t *pThis, double *data);    /* slot 7 */
    int  (__stdcall *GPUHotspotTemperature)(kng_adlx_gpu_metrics_t *pThis, double *data); /* slot 8 */
    int  (__stdcall *GPUPower)(kng_adlx_gpu_metrics_t *pThis, double *data);          /* slot 9 */
    int  (__stdcall *GPUTotalBoardPower)(kng_adlx_gpu_metrics_t *pThis, double *data); /* slot 10 */
    int  (__stdcall *GPUFanSpeed)(kng_adlx_gpu_metrics_t *pThis, int32_t *data);      /* slot 11 */
} kng_adlx_gpu_metrics_vtbl_t;

struct kng_adlx_gpu_metrics {
    const kng_adlx_gpu_metrics_vtbl_t *pVtbl;
};

typedef struct {
    long (__stdcall *Acquire)(kng_adlx_perf_mon_t *pThis);             /* slot 0 */
    long (__stdcall *Release)(kng_adlx_perf_mon_t *pThis);             /* slot 1 */
    int  (__stdcall *QueryInterface)(kng_adlx_perf_mon_t *, const wchar_t *, void **); /* slot 2 */
    void *reserved_3_to_17[15];                                        /* slots 3..17 */
    int  (__stdcall *GetCurrentGPUMetrics)(kng_adlx_perf_mon_t *pThis, kng_adlx_gpu_t *pGPU, kng_adlx_gpu_metrics_t **ppMetrics); /* slot 18 */
} kng_adlx_perf_mon_vtbl_t;

struct kng_adlx_perf_mon {
    const kng_adlx_perf_mon_vtbl_t *pVtbl;
};

typedef struct {
    void *reserved_0;                                                  /* slot 0 */
    int  (__stdcall *GetGPUs)(kng_adlx_sys_t *pThis, kng_adlx_gpu_list_t **ppGPUs); /* slot 1 */
    void *reserved_2_to_8[7];                                          /* slots 2..8 */
    int  (__stdcall *GetPerformanceMonitoringServices)(kng_adlx_sys_t *pThis, kng_adlx_perf_mon_t **ppPerf); /* slot 9 */
} kng_adlx_sys_vtbl_t;

struct kng_adlx_sys {
    const kng_adlx_sys_vtbl_t *pVtbl;
};

static kng_telem_ctx_t *amd_win_adlx_try_load(const char *pci_bus_id, int32_t fallback_index) {
    (void)pci_bus_id;
    void *lib = NULL;
    char sys_dir[MAX_PATH];
    UINT slen = GetSystemDirectoryA(sys_dir, (UINT)sizeof(sys_dir));
    if (slen > 0u && slen < sizeof(sys_dir) - 20u) {
        char adlx_path[MAX_PATH];
        int pn = snprintf(adlx_path, sizeof(adlx_path), "%s\\amdadlx64.dll", sys_dir);
        if (pn > 0 && (size_t)pn < sizeof(adlx_path)) {
            lib = (void *)LoadLibraryExA(adlx_path, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
    }
    if (!lib) {
        lib = (void *)LoadLibraryExA("amdadlx64.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (!lib) return NULL;

    fn_ADLXQueryFullVersion query_ver = NULL;
    fn_ADLXInitialize       init_fn   = NULL;
    fn_ADLXTerminate        term_fn   = NULL;
    void *p_ver  = dyn_sym(lib, "ADLXQueryFullVersion");
    void *p_init = dyn_sym(lib, "ADLXInitialize");
    void *p_term = dyn_sym(lib, "ADLXTerminate");
    memcpy(&query_ver, &p_ver, sizeof(query_ver));
    memcpy(&init_fn, &p_init, sizeof(init_fn));
    memcpy(&term_fn, &p_term, sizeof(term_fn));

    if (!query_ver || !init_fn || !term_fn) {
        dyn_close(lib);
        return NULL;
    }

    uint64_t full_ver = 0ULL;
    if (query_ver(&full_ver) != KNG_ADLX_OK || (full_ver >> 48) != 1ULL) {
        dyn_close(lib);
        return NULL;
    }

    kng_adlx_sys_t *sys = NULL;
    if (init_fn(full_ver, &sys) != KNG_ADLX_OK || !sys) {
        dyn_close(lib);
        return NULL;
    }

    kng_adlx_gpu_list_t *gpu_list = NULL;
    kng_adlx_perf_mon_t *perf     = NULL;
    kng_adlx_gpu_t      *sel_gpu  = NULL;

    if (sys->pVtbl->GetGPUs(sys, &gpu_list) != KNG_ADLX_OK || !gpu_list) {
        term_fn();
        dyn_close(lib);
        return NULL;
    }

    uint32_t n_gpus = gpu_list->pVtbl->Size(gpu_list);
    if (n_gpus == 0u) {
        gpu_list->pVtbl->Release(gpu_list);
        term_fn();
        dyn_close(lib);
        return NULL;
    }

    uint32_t target_idx = 0u;
    if (n_gpus > 1u) {
        uint32_t req = (fallback_index >= 0) ? (uint32_t)fallback_index : 0u;
        uint32_t discrete_indices[64];
        uint32_t n_discrete = 0u;
        for (uint32_t i = 0u; i < n_gpus && n_discrete < 64u; ++i) {
            kng_adlx_gpu_t *g = NULL;
            if (gpu_list->pVtbl->At_GPUList(gpu_list, i, &g) == KNG_ADLX_OK && g) {
                int32_t gtype = 0;
                if (g->pVtbl->Type(g, &gtype) == KNG_ADLX_OK && gtype == KNG_ADLX_GPUTYPE_DISCRETE) {
                    discrete_indices[n_discrete++] = i;
                }
                g->pVtbl->Release(g);
            }
        }
        if (n_discrete > 0u) {
            target_idx = (req < n_discrete) ? discrete_indices[req] : discrete_indices[0];
        } else {
            target_idx = (req < n_gpus) ? req : 0u;
        }
    }

    if (gpu_list->pVtbl->At_GPUList(gpu_list, target_idx, &sel_gpu) != KNG_ADLX_OK || !sel_gpu) {
        gpu_list->pVtbl->Release(gpu_list);
        term_fn();
        dyn_close(lib);
        return NULL;
    }
    gpu_list->pVtbl->Release(gpu_list);
    gpu_list = NULL;

    if (sys->pVtbl->GetPerformanceMonitoringServices(sys, &perf) != KNG_ADLX_OK || !perf) {
        sel_gpu->pVtbl->Release(sel_gpu);
        term_fn();
        dyn_close(lib);
        return NULL;
    }

    kng_telem_ctx_t *ctx = (kng_telem_ctx_t *)calloc(1u, sizeof(kng_telem_ctx_t));
    if (!ctx) {
        perf->pVtbl->Release(perf);
        sel_gpu->pVtbl->Release(sel_gpu);
        term_fn();
        dyn_close(lib);
        return NULL;
    }

    ctx->kind                     = TELEM_AMD_WIN_ADLX;
    ctx->u.amd_adlx.lib_handle    = lib;
    ctx->u.amd_adlx.terminate_fn  = term_fn;
    ctx->u.amd_adlx.sys           = sys;
    ctx->u.amd_adlx.perf          = perf;
    ctx->u.amd_adlx.gpu           = sel_gpu;
    return ctx;
}
#endif

static kng_telem_ctx_t *amd_telem_try_open(const char *pci_bus_id, int32_t fallback_index) {
#if defined(__linux__)
    return amd_linux_sysfs_try_open(pci_bus_id, fallback_index);
#elif defined(_WIN32)
    return amd_win_adlx_try_load(pci_bus_id, fallback_index);
#else
    (void)pci_bus_id;
    (void)fallback_index;
    return NULL;
#endif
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
    bool try_hw = (!host_managed && ((pci_bus_id && pci_bus_id[0]) || fallback_nvml_index >= 0));

    /* 1. Try read-only NVML first (skip dlopen/ioctls when no physical GPU is bound) */
    kng_nvml_api_t *api = try_hw ? nvml_try_load() : NULL;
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
            kng_telem_ctx_t *ctx = (kng_telem_ctx_t *)calloc(1u, sizeof(kng_telem_ctx_t));
            if (ctx) {
                ctx->kind      = TELEM_NVML;
                ctx->u.nvml.api = api;
                ctx->u.nvml.dev = dev;
                wd->nvml_lib    = ctx;
                wd->nvml_dev    = dev;
                wd->nvml_loaded = true;
            } else {
                if (api->shutdown_fn) api->shutdown_fn();
                dyn_close(api->lib_handle);
                free(api);
            }
        } else {
            if (api->shutdown_fn) api->shutdown_fn();
            dyn_close(api->lib_handle);
            free(api);
        }
    }

    /* 2. If NVML did not bind a device, try strictly read-only AMD telemetry */
    if (!wd->nvml_loaded && try_hw) {
        kng_telem_ctx_t *amd_ctx = amd_telem_try_open(wd->pci_bus_id, wd->nvml_device_idx);
        if (amd_ctx) {
            wd->nvml_lib    = amd_ctx;
            wd->nvml_dev    = NULL;
            wd->nvml_loaded = true;
        }
    }

    if (wd->nvml_loaded || host_managed) {
        wd->current_duty = wd->profile.max_duty;
    } else {
        wd->current_duty = (wd->profile.max_duty < KNG_FAILSAFE_DUTY_CAP)
            ? wd->profile.max_duty : KNG_FAILSAFE_DUTY_CAP;
        wd->nvml_warned = true;
        fprintf(stderr,
                "[safety] WARNING: Read-only NVML/AMD telemetry unavailable; "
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
        kng_telem_ctx_t *ctx = (kng_telem_ctx_t *)wd->nvml_lib;
        if (ctx->kind == TELEM_NVML && ctx->u.nvml.api) {
            if (ctx->u.nvml.api->shutdown_fn) ctx->u.nvml.api->shutdown_fn();
            dyn_close(ctx->u.nvml.api->lib_handle);
            free(ctx->u.nvml.api);
        }
#if defined(_WIN32)
        else if (ctx->kind == TELEM_AMD_WIN_ADLX) {
            if (ctx->u.amd_adlx.gpu) ctx->u.amd_adlx.gpu->pVtbl->Release(ctx->u.amd_adlx.gpu);
            if (ctx->u.amd_adlx.perf) ctx->u.amd_adlx.perf->pVtbl->Release(ctx->u.amd_adlx.perf);
            if (ctx->u.amd_adlx.terminate_fn) ctx->u.amd_adlx.terminate_fn();
            if (ctx->u.amd_adlx.lib_handle) dyn_close(ctx->u.amd_adlx.lib_handle);
        }
#endif
        free(ctx);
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

static void nvml_poll_device_metrics(
    const kng_nvml_api_t *api,
    nvmlDevice_t dev,
    kng_telemetry_t *out_tel
) {
    if (!api || !dev || !out_tel) return;

    unsigned int temp = 0;
    if (api->get_temp_fn && api->get_temp_fn(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
        out_tel->nvml_ok = true;
        out_tel->temp_supported = true;
        out_tel->temp_c = (int32_t)temp;
    }

    unsigned int fan = 0;
    if (api->get_fan_fn && api->get_fan_fn(dev, &fan) == NVML_SUCCESS) {
        out_tel->nvml_ok = true;
        out_tel->fan_supported = true;
        out_tel->fan_pct = (int32_t)fan;
    }

    unsigned int power = 0;
    if (api->get_power_fn && api->get_power_fn(dev, &power) == NVML_SUCCESS) {
        out_tel->nvml_ok = true;
        out_tel->power_supported = true;
        out_tel->power_mw = power;
    }

    nvmlUtilization_t util;
    memset(&util, 0, sizeof(util));
    if (api->get_util_fn && api->get_util_fn(dev, &util) == NVML_SUCCESS) {
        out_tel->nvml_ok = true;
        out_tel->util_supported = true;
        out_tel->gpu_util_pct = util.gpu;
    }
}

void kng_watchdog_poll_hw(kng_watchdog_t *wd, kng_telemetry_t *out_tel) {
    memset(out_tel, 0, sizeof(*out_tel));
    out_tel->on_battery = kng_watchdog_read_battery();

    if (!wd || !wd->nvml_loaded || !wd->nvml_lib) {
        out_tel->nvml_ok = false;
        return;
    }

    kng_telem_ctx_t *ctx = (kng_telem_ctx_t *)wd->nvml_lib;
    if (ctx->kind == TELEM_NVML) {
        kng_nvml_api_t *api = ctx->u.nvml.api;
        nvmlDevice_t dev = ctx->u.nvml.dev;
        if (!api || !dev) {
            out_tel->nvml_ok = false;
            return;
        }

        nvml_poll_device_metrics(api, dev, out_tel);
        return;
    }

#if defined(__linux__)
    if (ctx->kind == TELEM_AMD_LINUX_SYSFS) {
        int64_t t_mdeg = 0;
        if ((sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "temp1_input", &t_mdeg) ||
             sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "temp2_input", &t_mdeg)) &&
            t_mdeg > -50000LL && t_mdeg < 200000LL) {
            out_tel->nvml_ok = true;
            out_tel->temp_supported = true;
            out_tel->temp_c = (int32_t)(t_mdeg / 1000LL);
        }

        int64_t pwm1 = 0, pwm1_max = 255;
        if (sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "pwm1", &pwm1) && pwm1 >= 0) {
            if (!sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "pwm1_max", &pwm1_max) || pwm1_max <= 0) {
                pwm1_max = 255;
            }
            int64_t pct = (pwm1 * 100LL) / pwm1_max;
            if (pct < 0) pct = 0;
            if (pct > 100) pct = 100;
            out_tel->fan_supported = true;
            out_tel->fan_pct = (int32_t)pct;
        } else {
            int64_t fan_rpm = 0, fan_max = 0;
            if (sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "fan1_input", &fan_rpm) &&
                sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "fan1_max", &fan_max) &&
                fan_rpm >= 0 && fan_max > 0) {
                int64_t pct = (fan_rpm * 100LL) / fan_max;
                if (pct < 0) pct = 0;
                if (pct > 100) pct = 100;
                out_tel->fan_supported = true;
                out_tel->fan_pct = (int32_t)pct;
            }
        }

        int64_t pwr_uw = 0;
        if ((sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "power1_average", &pwr_uw) ||
             sysfs_read_i64(ctx->u.amd_sysfs.hwmon_dir, "power1_input", &pwr_uw)) &&
            pwr_uw >= 0) {
            uint64_t mw = (uint64_t)pwr_uw / 1000ULL;
            if (mw > (uint64_t)UINT32_MAX) mw = (uint64_t)UINT32_MAX;
            out_tel->power_supported = true;
            out_tel->power_mw = (uint32_t)mw;
        }

        int64_t busy = 0;
        if (sysfs_read_i64(ctx->u.amd_sysfs.device_dir, "gpu_busy_percent", &busy) &&
            busy >= 0 && busy <= 100) {
            out_tel->util_supported = true;
            out_tel->gpu_util_pct = (uint32_t)busy;
        }
        return;
    }
#endif

#if defined(_WIN32)
    if (ctx->kind == TELEM_AMD_WIN_ADLX && ctx->u.amd_adlx.perf && ctx->u.amd_adlx.gpu) {
        kng_adlx_gpu_metrics_t *m = NULL;
        if (ctx->u.amd_adlx.perf->pVtbl->GetCurrentGPUMetrics(ctx->u.amd_adlx.perf,
                                                              ctx->u.amd_adlx.gpu, &m) == KNG_ADLX_OK && m) {
            double temp_c = 0.0;
            if ((m->pVtbl->GPUTemperature(m, &temp_c) == KNG_ADLX_OK ||
                 m->pVtbl->GPUHotspotTemperature(m, &temp_c) == KNG_ADLX_OK) &&
                isfinite(temp_c) && temp_c > -50.0 && temp_c < 200.0) {
                out_tel->nvml_ok = true;
                out_tel->temp_supported = true;
                out_tel->temp_c = (int32_t)llround(temp_c);
            }

            int32_t fan_rpm = -1;
            if (m->pVtbl->GPUFanSpeed(m, &fan_rpm) == KNG_ADLX_OK && fan_rpm >= 0) {
                int32_t pct = (fan_rpm == 0) ? 0 : ((fan_rpm * 100 + 1250) / 2500);
                if (fan_rpm > 0 && pct < 1) pct = 1;
                if (pct > 100) pct = 100;
                out_tel->fan_supported = true;
                out_tel->fan_pct = pct;
            }

            double watts = 0.0;
            if ((m->pVtbl->GPUTotalBoardPower(m, &watts) == KNG_ADLX_OK ||
                 m->pVtbl->GPUPower(m, &watts) == KNG_ADLX_OK) &&
                isfinite(watts) && watts >= 0.0) {
                double mw = watts * 1000.0;
                if (mw > (double)UINT32_MAX) mw = (double)UINT32_MAX;
                out_tel->power_supported = true;
                out_tel->power_mw = (uint32_t)llround(mw);
            }

            double usage = 0.0;
            if (m->pVtbl->GPUUsage(m, &usage) == KNG_ADLX_OK &&
                isfinite(usage) && usage >= 0.0 && usage <= 100.0) {
                out_tel->util_supported = true;
                out_tel->gpu_util_pct = (uint32_t)llround(usage);
            }

            m->pVtbl->Release(m);
        }
        return;
    }
#endif

    out_tel->nvml_ok = false;
}

/* ==================== Persistent Process-Wide Cached NVML Telemetry ==================== */

#define KNG_CACHED_NVML_MAX_DEVICES 64u

typedef struct {
    int          device_idx;
    char         pci_bus_id[32];
    nvmlDevice_t dev;
} kng_cached_nvml_entry_t;

static struct {
    bool                    init_attempted;
    kng_nvml_api_t         *api;
    size_t                  entry_count;
    kng_cached_nvml_entry_t entries[KNG_CACHED_NVML_MAX_DEVICES];
} g_cached_nvml;

#if defined(_WIN32)
static SRWLOCK g_cached_nvml_lock = SRWLOCK_INIT;
static void cached_nvml_lock(void)   { AcquireSRWLockExclusive(&g_cached_nvml_lock); }
static void cached_nvml_unlock(void) { ReleaseSRWLockExclusive(&g_cached_nvml_lock); }
#else
static pthread_mutex_t g_cached_nvml_lock = PTHREAD_MUTEX_INITIALIZER;
static void cached_nvml_lock(void)   { pthread_mutex_lock(&g_cached_nvml_lock); }
static void cached_nvml_unlock(void) { pthread_mutex_unlock(&g_cached_nvml_lock); }
#endif

static nvmlDevice_t cached_nvml_resolve_device_locked(int device_idx, const char *pci_norm) {
    for (size_t i = 0u; i < g_cached_nvml.entry_count; ++i) {
        if (g_cached_nvml.entries[i].device_idx == device_idx &&
            strcmp(g_cached_nvml.entries[i].pci_bus_id, pci_norm) == 0) {
            return g_cached_nvml.entries[i].dev;
        }
    }

    kng_nvml_api_t *api = g_cached_nvml.api;
    nvmlDevice_t dev = NULL;
    nvmlReturn_t rc = -1;
    const char *cvd = getenv("CUDA_VISIBLE_DEVICES");
    bool cvd_set = (cvd != NULL && cvd[0] != '\0');

    if (pci_norm[0] && api->by_pci_fn) {
        rc = api->by_pci_fn(pci_norm, &dev);
    }
    if (rc != NVML_SUCCESS && !cvd_set && device_idx >= 0 && api->by_index_fn) {
        rc = api->by_index_fn((unsigned int)device_idx, &dev);
    }
    if (rc != NVML_SUCCESS) {
        dev = NULL;
    }

    if (g_cached_nvml.entry_count < KNG_CACHED_NVML_MAX_DEVICES) {
        kng_cached_nvml_entry_t *ent = &g_cached_nvml.entries[g_cached_nvml.entry_count++];
        ent->device_idx = device_idx;
        snprintf(ent->pci_bus_id, sizeof(ent->pci_bus_id), "%s", pci_norm);
        ent->dev = dev;
    }
    return dev;
}

bool kng_nvml_telemetry_poll_cached(
    int device_idx,
    const char *pci_bus_id,
    kng_telemetry_t *out_tel
) {
    if (!out_tel) return false;
    memset(out_tel, 0, sizeof(*out_tel));

    char pci_norm[32];
    pci_norm[0] = '\0';
    if (pci_bus_id && pci_bus_id[0]) {
        snprintf(pci_norm, sizeof(pci_norm), "%s", pci_bus_id);
    }
    if (wd_is_non_nvidia_host_managed(pci_norm)) {
        return false;
    }

    cached_nvml_lock();
    if (!g_cached_nvml.init_attempted) {
        g_cached_nvml.init_attempted = true;
        g_cached_nvml.api = nvml_try_load();
    }
    if (!g_cached_nvml.api) {
        cached_nvml_unlock();
        return false;
    }

    nvmlDevice_t dev = cached_nvml_resolve_device_locked(device_idx, pci_norm);
    if (!dev) {
        cached_nvml_unlock();
        return false;
    }

    nvml_poll_device_metrics(g_cached_nvml.api, dev, out_tel);
    cached_nvml_unlock();
    return out_tel->nvml_ok;
}

void kng_nvml_telemetry_shutdown(void) {
    cached_nvml_lock();
    if (g_cached_nvml.api) {
        if (g_cached_nvml.api->shutdown_fn) {
            g_cached_nvml.api->shutdown_fn();
        }
        dyn_close(g_cached_nvml.api->lib_handle);
        free(g_cached_nvml.api);
    }
    memset(&g_cached_nvml, 0, sizeof(g_cached_nvml));
    cached_nvml_unlock();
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

double kng_watchdog_burst_rest_ms(
    kng_watchdog_t *wd,
    double busy_slice_ms,
    double min_burst_busy_ms
) {
    if (!wd || !isfinite(busy_slice_ms) || busy_slice_ms <= 0.0) return 0.0;
    double duty = wd->current_duty;
    if (duty >= 0.995) {
        wd->burst_busy_ms = 0.0;
        wd->burst_rest_debt_ms = 0.0;
        return 0.0;
    }
    double slice_rest = kng_watchdog_rest_ms(wd, busy_slice_ms);
    /* High-duty profiles (>= 90%, e.g. rig=95%) only sleep ~1.3ms per slice — short enough that
     * GPU SMU/DPM clocks stay locked at P0 without macro-window batching. */
    if (min_burst_busy_ms <= 0.0 || duty <= 0.15 || duty >= 0.90) {
        double out = wd->burst_rest_debt_ms + slice_rest;
        wd->burst_busy_ms = 0.0;
        wd->burst_rest_debt_ms = 0.0;
        if (out > 2000.0) out = 2000.0;
        return out;
    }
    wd->burst_busy_ms += busy_slice_ms;
    wd->burst_rest_debt_ms += slice_rest;
    bool near_thermal_cap = wd->last_telemetry.nvml_ok &&
                            wd->last_telemetry.temp_supported &&
                            wd->last_telemetry.temp_c >= wd->profile.target_temp_c;
    if (!near_thermal_cap &&
        wd->burst_busy_ms < min_burst_busy_ms &&
        wd->burst_rest_debt_ms < 2000.0) {
        return 0.0;
    }
    double out = wd->burst_rest_debt_ms;
    wd->burst_busy_ms = 0.0;
    wd->burst_rest_debt_ms = 0.0;
    if (out > 2500.0) out = 2500.0;
    return out;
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
#  ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#    define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002u
#  endif
    HANDLE timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (timer) {
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)ms * 10000LL; /* relative 100-ns intervals */
        if (SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE)) {
            WaitForSingleObject(timer, INFINITE);
            CloseHandle(timer);
            return;
        }
        CloseHandle(timer);
    }
    Sleep(ms);
#else
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000u);
    req.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&req, NULL);
#endif
}
