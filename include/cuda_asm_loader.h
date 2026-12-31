#ifndef KNG_CUDA_ASM_LOADER_H
#define KNG_CUDA_ASM_LOADER_H

/* ============================================================================
 * Dynamic CUDA Driver API Loader for Pure-PTX/CUBIN ASM Kernels
 *   - Zero link-time `-lcuda` dependency (`dlopen("libcuda.so.1")` / `nvcuda.dll`)
 *   - Supports engine modes: auto (0), asm (1), cuda (2) via CLI or KNG_CUDA_ENGINE
 *   - Caches loaded CUmodule / CUfunction per (device_index, sm_ver, kernel_id)
 *   - Exposes `cuModuleGetGlobal_v2` so P71 uploads `.const` directly to ASM CUmodule
 *   - Fails loudly if mode == asm and no matching cubin exists or load fails
 * ============================================================================ */

#include <ctype.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#  include <pthread.h>
#endif

#if defined(__has_include)
#  if __has_include("cuda_asm_embedded.h")
#    include "cuda_asm_embedded.h"
#  endif
#elif defined(KNG_CUDA_ASM_EMBEDDED)
#  include "cuda_asm_embedded.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef KNG_CUDA_ASM_EMBEDDED
#define KNG_CUDA_ASM_EMBEDDED 0
#define KNG_CUDA_ASM_HAS_ENTRIES 0
typedef struct {
    int            sm_ver;
    const char    *kernel_id;
    const char    *entry_name;
    const uint8_t *cubin;
    size_t         cubin_len;
    uint32_t       regs;
    uint32_t       smem_bytes;
    uint32_t       m_param;
    uint32_t       bblk_param;
    uint32_t       threads;
    uint32_t       min_blocks;
} kng_cuda_asm_entry_t;
static const kng_cuda_asm_entry_t KNG_CUDA_ASM_ENTRIES[1] = {
    { 0, NULL, NULL, NULL, 0u, 0u, 0u, 0u, 0u, 0u, 0u }
};
static const size_t KNG_CUDA_ASM_ENTRY_COUNT = 0u;
#endif

enum {
    KNG_CUDA_ENGINE_AUTO = 0,
    KNG_CUDA_ENGINE_ASM  = 1,
    KNG_CUDA_ENGINE_CUDA = 2
};

/* Minimal CUDA Driver API ABI definitions (zero <cuda.h> link dependency) */
typedef int      KngCUresult;
typedef void    *KngCUcontext;
typedef void    *KngCUmodule;
typedef void    *KngCUfunction;
typedef void    *KngCUstream;
typedef uint64_t KngCUdeviceptr;

#define KNG_CUDA_SUCCESS                                       0
#define KNG_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES    8
#define KNG_CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT 9

#if defined(_WIN32)
#  define KNG_CUDAAPI __stdcall
#else
#  define KNG_CUDAAPI
#endif

typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuInit)(unsigned int flags);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuCtxGetCurrent)(KngCUcontext *pctx);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuModuleLoadDataEx)(
    KngCUmodule *mod, const void *image, unsigned int num_opts, int *opts, void **opt_vals);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuModuleUnload)(KngCUmodule mod);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuModuleGetFunction)(
    KngCUfunction *hfunc, KngCUmodule mod, const char *name);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuModuleGetGlobal_v2)(
    KngCUdeviceptr *dptr, size_t *bytes, KngCUmodule mod, const char *name);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuFuncSetAttribute)(
    KngCUfunction hfunc, int attrib, int value);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuLaunchKernel)(
    KngCUfunction f,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int block_y, unsigned int block_z,
    unsigned int shared_mem_bytes,
    KngCUstream stream,
    void **kernel_params,
    void **extra);
typedef KngCUresult (KNG_CUDAAPI *kng_pfn_cuGetErrorString)(KngCUresult err, const char **pstr);

#define KNG_CUDA_ASM_MAX_MODULES 64u
#define KNG_CUDA_ASM_MAX_FUNCS   128u

typedef struct {
    int                          loaded;
    int                          init_attempted;
    void                        *lib;
    kng_pfn_cuInit               cuInit;
    kng_pfn_cuCtxGetCurrent      cuCtxGetCurrent;
    kng_pfn_cuModuleLoadDataEx   cuModuleLoadDataEx;
    kng_pfn_cuModuleUnload       cuModuleUnload;
    kng_pfn_cuModuleGetFunction  cuModuleGetFunction;
    kng_pfn_cuModuleGetGlobal_v2 cuModuleGetGlobal_v2;
    kng_pfn_cuFuncSetAttribute   cuFuncSetAttribute;
    kng_pfn_cuLaunchKernel       cuLaunchKernel;
    kng_pfn_cuGetErrorString     cuGetErrorString;
} kng_cuda_drv_api_t;

typedef struct {
    int            in_use;
    int            dev_index;
    int            sm_ver;
    const uint8_t *cubin;
    uint64_t       cubin_gen;
    KngCUmodule    mod;
} kng_cuda_asm_mod_slot_t;

typedef struct {
    int                          in_use;
    int                          dev_index;
    int                          sm_ver;
    const char                  *kernel_id;
    uint64_t                     cubin_gen;
    const kng_cuda_asm_entry_t  *entry;
    KngCUmodule                  mod;
    KngCUfunction                fn;
} kng_cuda_asm_fn_slot_t;

typedef struct {
    int                  initialized;
    int                  sm_ver;
    uint64_t             cubin_gen;
    char                 kernel_id[128];
    char                 entry_name[128];
    char                 cubin_path[1024];
    char                 meta_sig[256];
    char                 load_err[256];
    uint8_t             *cubin_buf;
    size_t               cubin_len;
    kng_cuda_asm_entry_t entry;
} kng_cuda_asm_override_state_t;

typedef struct {
    int                          dev_index;
    int                          sm_ver;
    const kng_cuda_asm_entry_t  *entry;
    KngCUmodule                  mod;
    KngCUfunction                fn;
} KngCudaAsmHandle;

static kng_cuda_drv_api_t            g_kng_cuda_drv;
static kng_cuda_asm_mod_slot_t       g_kng_asm_mods[KNG_CUDA_ASM_MAX_MODULES];
static kng_cuda_asm_fn_slot_t        g_kng_asm_fns[KNG_CUDA_ASM_MAX_FUNCS];
static kng_cuda_asm_override_state_t g_kng_asm_override;
static uint64_t                      g_kng_asm_next_gen = 1u;
#if !defined(_WIN32)
static pthread_mutex_t          g_kng_asm_mu = PTHREAD_MUTEX_INITIALIZER;
#endif

static inline void kng_cuda_asm_lock(void) {
#if !defined(_WIN32)
    pthread_mutex_lock(&g_kng_asm_mu);
#endif
}

static inline void kng_cuda_asm_unlock(void) {
#if !defined(_WIN32)
    pthread_mutex_unlock(&g_kng_asm_mu);
#endif
}

static inline int kng_cuda_asm_streq_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        ++a;
        ++b;
    }
    return (*a == '\0' && *b == '\0');
}

static inline int kng_cuda_parse_engine_mode(const char *raw, int32_t *out_mode) {
    if (!raw || !raw[0] || !out_mode) return 0;
    if (kng_cuda_asm_streq_ci(raw, "auto")) {
        *out_mode = KNG_CUDA_ENGINE_AUTO;
        return 1;
    }
    if (kng_cuda_asm_streq_ci(raw, "asm") || kng_cuda_asm_streq_ci(raw, "pure-asm")) {
        *out_mode = KNG_CUDA_ENGINE_ASM;
        return 1;
    }
    if (kng_cuda_asm_streq_ci(raw, "cuda") || kng_cuda_asm_streq_ci(raw, "cpp")) {
        *out_mode = KNG_CUDA_ENGINE_CUDA;
        return 1;
    }
    return 0;
}

static inline int32_t kng_cuda_resolve_engine_mode(int32_t cli_mode) {
    if (cli_mode == KNG_CUDA_ENGINE_ASM || cli_mode == KNG_CUDA_ENGINE_CUDA) {
        return cli_mode;
    }
    const char *env = getenv("KNG_CUDA_ENGINE");
    int32_t parsed = KNG_CUDA_ENGINE_AUTO;
    if (env && env[0]) {
        if (kng_cuda_parse_engine_mode(env, &parsed)) {
            return parsed;
        }
        fprintf(stderr, "[cuda] WARNING: invalid KNG_CUDA_ENGINE='%s' (expected auto|asm|cuda); defaulting to auto.\n", env);
    }
    return KNG_CUDA_ENGINE_AUTO;
}

static inline const char *kng_cuda_drv_err_str(KngCUresult rc) {
    if (g_kng_cuda_drv.cuGetErrorString) {
        const char *s = NULL;
        if (g_kng_cuda_drv.cuGetErrorString(rc, &s) == KNG_CUDA_SUCCESS && s) {
            return s;
        }
    }
    return "CUDA driver error";
}

static inline void kng_cuda_asm_set_err(char *err, size_t err_cap, const char *msg) {
    if (err && err_cap > 0u) {
        snprintf(err, err_cap, "%s", msg ? msg : "unknown error");
    }
}

static inline int kng_cuda_drv_load_locked(char *err, size_t err_cap) {
    if (g_kng_cuda_drv.loaded) return 1;
    if (g_kng_cuda_drv.init_attempted) {
        kng_cuda_asm_set_err(err, err_cap, "CUDA Driver API (libcuda) previously failed to load");
        return 0;
    }
    g_kng_cuda_drv.init_attempted = 1;

#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    if (!lib) {
        kng_cuda_asm_set_err(err, err_cap, "LoadLibraryA(\"nvcuda.dll\") failed");
        return 0;
    }
    g_kng_cuda_drv.lib                  = (void *)lib;
    g_kng_cuda_drv.cuInit               = (kng_pfn_cuInit)GetProcAddress(lib, "cuInit");
    g_kng_cuda_drv.cuCtxGetCurrent      = (kng_pfn_cuCtxGetCurrent)GetProcAddress(lib, "cuCtxGetCurrent");
    g_kng_cuda_drv.cuModuleLoadDataEx   = (kng_pfn_cuModuleLoadDataEx)GetProcAddress(lib, "cuModuleLoadDataEx");
    g_kng_cuda_drv.cuModuleUnload       = (kng_pfn_cuModuleUnload)GetProcAddress(lib, "cuModuleUnload");
    g_kng_cuda_drv.cuModuleGetFunction  = (kng_pfn_cuModuleGetFunction)GetProcAddress(lib, "cuModuleGetFunction");
    g_kng_cuda_drv.cuModuleGetGlobal_v2 = (kng_pfn_cuModuleGetGlobal_v2)GetProcAddress(lib, "cuModuleGetGlobal_v2");
    g_kng_cuda_drv.cuFuncSetAttribute   = (kng_pfn_cuFuncSetAttribute)GetProcAddress(lib, "cuFuncSetAttribute");
    g_kng_cuda_drv.cuLaunchKernel       = (kng_pfn_cuLaunchKernel)GetProcAddress(lib, "cuLaunchKernel");
    g_kng_cuda_drv.cuGetErrorString     = (kng_pfn_cuGetErrorString)GetProcAddress(lib, "cuGetErrorString");
#else
    void *lib = dlopen("libcuda.so.1", RTLD_LOCAL | RTLD_LAZY);
    if (!lib) {
        if (err && err_cap > 0u) {
            const char *dl = dlerror();
            snprintf(err, err_cap, "dlopen(\"libcuda.so.1\") failed: %s", dl ? dl : "unknown");
        }
        return 0;
    }
    g_kng_cuda_drv.lib                  = lib;
    g_kng_cuda_drv.cuInit               = (kng_pfn_cuInit)dlsym(lib, "cuInit");
    g_kng_cuda_drv.cuCtxGetCurrent      = (kng_pfn_cuCtxGetCurrent)dlsym(lib, "cuCtxGetCurrent");
    g_kng_cuda_drv.cuModuleLoadDataEx   = (kng_pfn_cuModuleLoadDataEx)dlsym(lib, "cuModuleLoadDataEx");
    g_kng_cuda_drv.cuModuleUnload       = (kng_pfn_cuModuleUnload)dlsym(lib, "cuModuleUnload");
    g_kng_cuda_drv.cuModuleGetFunction  = (kng_pfn_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
    g_kng_cuda_drv.cuModuleGetGlobal_v2 = (kng_pfn_cuModuleGetGlobal_v2)dlsym(lib, "cuModuleGetGlobal_v2");
    g_kng_cuda_drv.cuFuncSetAttribute   = (kng_pfn_cuFuncSetAttribute)dlsym(lib, "cuFuncSetAttribute");
    g_kng_cuda_drv.cuLaunchKernel       = (kng_pfn_cuLaunchKernel)dlsym(lib, "cuLaunchKernel");
    g_kng_cuda_drv.cuGetErrorString     = (kng_pfn_cuGetErrorString)dlsym(lib, "cuGetErrorString");
#endif

    if (!g_kng_cuda_drv.cuInit ||
        !g_kng_cuda_drv.cuCtxGetCurrent ||
        !g_kng_cuda_drv.cuModuleLoadDataEx ||
        !g_kng_cuda_drv.cuModuleUnload ||
        !g_kng_cuda_drv.cuModuleGetFunction ||
        !g_kng_cuda_drv.cuModuleGetGlobal_v2 ||
        !g_kng_cuda_drv.cuFuncSetAttribute ||
        !g_kng_cuda_drv.cuLaunchKernel) {
        kng_cuda_asm_set_err(err, err_cap, "missing required CUDA Driver API symbol(s) in libcuda");
        return 0;
    }

    KngCUresult rc = g_kng_cuda_drv.cuInit(0u);
    if (rc != KNG_CUDA_SUCCESS) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "cuInit(0) failed (%d): %s", rc, kng_cuda_drv_err_str(rc));
        }
        return 0;
    }

    g_kng_cuda_drv.loaded = 1;
    return 1;
}

static inline const kng_cuda_asm_entry_t *kng_cuda_asm_find_embedded_entry(int sm_ver, const char *kernel_id) {
    if (!kernel_id || !kernel_id[0]) return NULL;
    for (size_t i = 0u; i < KNG_CUDA_ASM_ENTRY_COUNT; ++i) {
        const kng_cuda_asm_entry_t *e = &KNG_CUDA_ASM_ENTRIES[i];
        if (e->sm_ver == sm_ver && e->kernel_id && e->entry_name && e->cubin && e->cubin_len > 0u &&
            strcmp(e->kernel_id, kernel_id) == 0) {
            return e;
        }
    }
    return NULL;
}

static inline int kng_cuda_asm_env_u32(
    const char *env_name,
    int *out_present,
    uint32_t *out_val,
    char *err,
    size_t err_cap
) {
    *out_present = 0;
    const char *raw = getenv(env_name);
    if (!raw || !raw[0]) return 1;
    if (!isdigit((unsigned char)raw[0])) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "invalid unsigned integer for %s='%s'", env_name, raw);
        }
        return 0;
    }
    char *endp = NULL;
    unsigned long v = strtoul(raw, &endp, 10);
    if (!endp || *endp != '\0' || v > 0xFFFFFFFFul) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "invalid/out-of-range unsigned integer for %s='%s'", env_name, raw);
        }
        return 0;
    }
    *out_present = 1;
    *out_val = (uint32_t)v;
    return 1;
}

static inline const kng_cuda_asm_entry_t *kng_cuda_asm_resolve_override_locked(
    int sm_ver,
    const char *kernel_id,
    const char *cubin_path,
    uint64_t *out_gen
) {
    const char *env_entry = getenv("KNG_CUDA_ASM_ENTRY");
    const char *env_m     = getenv("KNG_CUDA_ASM_M");
    const char *env_bblk  = getenv("KNG_CUDA_ASM_BBLK");
    const char *env_thr   = getenv("KNG_CUDA_ASM_THREADS");
    const char *env_mblk  = getenv("KNG_CUDA_ASM_MIN_BLOCKS");
    const char *env_smem  = getenv("KNG_CUDA_ASM_SMEM");
    char meta_sig[256];
    snprintf(meta_sig, sizeof(meta_sig), "%s|%s|%s|%s|%s|%s",
             env_entry ? env_entry : "",
             env_m ? env_m : "",
             env_bblk ? env_bblk : "",
             env_thr ? env_thr : "",
             env_mblk ? env_mblk : "",
             env_smem ? env_smem : "");

    if (g_kng_asm_override.initialized &&
        g_kng_asm_override.sm_ver == sm_ver &&
        strcmp(g_kng_asm_override.kernel_id, kernel_id) == 0 &&
        strcmp(g_kng_asm_override.cubin_path, cubin_path) == 0 &&
        strcmp(g_kng_asm_override.meta_sig, meta_sig) == 0) {
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }

    if (g_kng_asm_override.cubin_buf) {
        free(g_kng_asm_override.cubin_buf);
        g_kng_asm_override.cubin_buf = NULL;
    }
    memset(&g_kng_asm_override, 0, sizeof(g_kng_asm_override));
    g_kng_asm_override.initialized = 1;
    g_kng_asm_override.sm_ver = sm_ver;
    g_kng_asm_override.cubin_gen = g_kng_asm_next_gen++;
    snprintf(g_kng_asm_override.kernel_id, sizeof(g_kng_asm_override.kernel_id), "%s", kernel_id);
    snprintf(g_kng_asm_override.cubin_path, sizeof(g_kng_asm_override.cubin_path), "%s", cubin_path);
    snprintf(g_kng_asm_override.meta_sig, sizeof(g_kng_asm_override.meta_sig), "%s", meta_sig);

    const kng_cuda_asm_entry_t *base = kng_cuda_asm_find_embedded_entry(sm_ver, kernel_id);
    if (base) {
        g_kng_asm_override.entry = *base;
    } else {
        g_kng_asm_override.entry.sm_ver     = sm_ver;
        g_kng_asm_override.entry.min_blocks = 1u;
    }
    g_kng_asm_override.entry.sm_ver    = sm_ver;
    g_kng_asm_override.entry.kernel_id = g_kng_asm_override.kernel_id;
    g_kng_asm_override.entry.cubin     = NULL;
    g_kng_asm_override.entry.cubin_len = 0u;

    if (env_entry && env_entry[0]) {
        snprintf(g_kng_asm_override.entry_name, sizeof(g_kng_asm_override.entry_name), "%s", env_entry);
        g_kng_asm_override.entry.entry_name = g_kng_asm_override.entry_name;
    } else if (base && base->entry_name && base->entry_name[0]) {
        snprintf(g_kng_asm_override.entry_name, sizeof(g_kng_asm_override.entry_name), "%s", base->entry_name);
        g_kng_asm_override.entry.entry_name = g_kng_asm_override.entry_name;
    } else {
        snprintf(g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err),
                 "KNG_CUDA_ASM_CUBIN_PATH='%s' requires KNG_CUDA_ASM_ENTRY (no embedded entry for sm_%d kernel_id='%s')",
                 cubin_path, sm_ver, kernel_id);
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }

    int has_val = 0;
    uint32_t val = 0u;
    if (!kng_cuda_asm_env_u32("KNG_CUDA_ASM_M", &has_val, &val,
                              g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err))) {
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    if (has_val) g_kng_asm_override.entry.m_param = val;

    if (!kng_cuda_asm_env_u32("KNG_CUDA_ASM_BBLK", &has_val, &val,
                              g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err))) {
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    if (has_val) g_kng_asm_override.entry.bblk_param = val;

    if (!kng_cuda_asm_env_u32("KNG_CUDA_ASM_THREADS", &has_val, &val,
                              g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err))) {
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    if (has_val) g_kng_asm_override.entry.threads = val;

    if (!kng_cuda_asm_env_u32("KNG_CUDA_ASM_MIN_BLOCKS", &has_val, &val,
                              g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err))) {
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    if (has_val) g_kng_asm_override.entry.min_blocks = val;

    if (!kng_cuda_asm_env_u32("KNG_CUDA_ASM_SMEM", &has_val, &val,
                              g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err))) {
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    if (has_val) g_kng_asm_override.entry.smem_bytes = val;

    FILE *fp = fopen(cubin_path, "rb");
    if (!fp) {
        snprintf(g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err),
                 "failed to open KNG_CUDA_ASM_CUBIN_PATH='%s'", cubin_path);
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        snprintf(g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err),
                 "fseek failed for KNG_CUDA_ASM_CUBIN_PATH='%s'", cubin_path);
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    long fsz = ftell(fp);
    if (fsz <= 0 || fsz > (64L * 1024L * 1024L)) {
        fclose(fp);
        snprintf(g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err),
                 "invalid size (%ld bytes) for KNG_CUDA_ASM_CUBIN_PATH='%s'", fsz, cubin_path);
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) {
        fclose(fp);
        snprintf(g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err),
                 "out of memory reading KNG_CUDA_ASM_CUBIN_PATH='%s' (%ld bytes)", cubin_path, fsz);
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }
    size_t nread = fread(buf, 1u, (size_t)fsz, fp);
    fclose(fp);
    if (nread != (size_t)fsz) {
        free(buf);
        snprintf(g_kng_asm_override.load_err, sizeof(g_kng_asm_override.load_err),
                 "short read (%zu/%ld bytes) for KNG_CUDA_ASM_CUBIN_PATH='%s'", nread, fsz, cubin_path);
        if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
        return &g_kng_asm_override.entry;
    }

    g_kng_asm_override.cubin_buf       = buf;
    g_kng_asm_override.cubin_len       = (size_t)fsz;
    g_kng_asm_override.entry.cubin     = buf;
    g_kng_asm_override.entry.cubin_len = (size_t)fsz;
    if (out_gen) *out_gen = g_kng_asm_override.cubin_gen;
    return &g_kng_asm_override.entry;
}

static inline const kng_cuda_asm_entry_t *kng_cuda_asm_find_entry(int sm_ver, const char *kernel_id) {
    if (!kernel_id || !kernel_id[0]) return NULL;
    const char *cubin_path = getenv("KNG_CUDA_ASM_CUBIN_PATH");
    if (cubin_path && cubin_path[0]) {
        kng_cuda_asm_lock();
        const kng_cuda_asm_entry_t *ov =
            kng_cuda_asm_resolve_override_locked(sm_ver, kernel_id, cubin_path, NULL);
        kng_cuda_asm_unlock();
        return ov;
    }
    return kng_cuda_asm_find_embedded_entry(sm_ver, kernel_id);
}

static inline int kng_cuda_asm_load(
    int dev_index,
    int sm_ver,
    const char *kernel_id,
    KngCudaAsmHandle *out,
    char *err,
    size_t err_cap
) {
    if (!out || !kernel_id || !kernel_id[0]) {
        kng_cuda_asm_set_err(err, err_cap, "invalid arguments to kng_cuda_asm_load");
        return 0;
    }
    memset(out, 0, sizeof(*out));

    kng_cuda_asm_lock();
    const kng_cuda_asm_entry_t *entry = NULL;
    uint64_t cubin_gen = 0u;
    const char *cubin_path = getenv("KNG_CUDA_ASM_CUBIN_PATH");
    if (cubin_path && cubin_path[0]) {
        entry = kng_cuda_asm_resolve_override_locked(sm_ver, kernel_id, cubin_path, &cubin_gen);
        if (g_kng_asm_override.load_err[0] || !entry->cubin || entry->cubin_len == 0u) {
            kng_cuda_asm_set_err(err, err_cap,
                                 g_kng_asm_override.load_err[0]
                                     ? g_kng_asm_override.load_err
                                     : "override cubin missing bytes");
            kng_cuda_asm_unlock();
            return 0;
        }
    } else {
        entry = kng_cuda_asm_find_embedded_entry(sm_ver, kernel_id);
        if (!entry) {
            if (err && err_cap > 0u) {
                snprintf(err, err_cap,
                         "no embedded pure-ASM cubin for sm_%d kernel_id='%s' (embedded entries=%zu)",
                         sm_ver, kernel_id, KNG_CUDA_ASM_ENTRY_COUNT);
            }
            kng_cuda_asm_unlock();
            return 0;
        }
    }

    if (!kng_cuda_drv_load_locked(err, err_cap)) {
        kng_cuda_asm_unlock();
        return 0;
    }

    KngCUcontext cur_ctx = NULL;
    KngCUresult rc = g_kng_cuda_drv.cuCtxGetCurrent(&cur_ctx);
    if (rc != KNG_CUDA_SUCCESS || !cur_ctx) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "cuCtxGetCurrent failed (%d): %s (ensure cudaSetDevice ran first)",
                     rc, kng_cuda_drv_err_str(rc));
        }
        kng_cuda_asm_unlock();
        return 0;
    }

    /* Fast path: cached function */
    for (size_t i = 0u; i < KNG_CUDA_ASM_MAX_FUNCS; ++i) {
        if (g_kng_asm_fns[i].in_use &&
            g_kng_asm_fns[i].dev_index == dev_index &&
            g_kng_asm_fns[i].sm_ver == sm_ver &&
            g_kng_asm_fns[i].cubin_gen == cubin_gen &&
            g_kng_asm_fns[i].kernel_id &&
            strcmp(g_kng_asm_fns[i].kernel_id, kernel_id) == 0) {
            out->dev_index = dev_index;
            out->sm_ver    = sm_ver;
            out->entry     = g_kng_asm_fns[i].entry;
            out->mod       = g_kng_asm_fns[i].mod;
            out->fn        = g_kng_asm_fns[i].fn;
            kng_cuda_asm_unlock();
            return 1;
        }
    }

    /* Lookup or load shared CUmodule for this (dev_index, sm_ver, cubin, cubin_gen) */
    KngCUmodule mod = NULL;
    for (size_t i = 0u; i < KNG_CUDA_ASM_MAX_MODULES; ++i) {
        if (g_kng_asm_mods[i].in_use &&
            g_kng_asm_mods[i].dev_index == dev_index &&
            g_kng_asm_mods[i].sm_ver == sm_ver &&
            g_kng_asm_mods[i].cubin == entry->cubin &&
            g_kng_asm_mods[i].cubin_gen == cubin_gen) {
            mod = g_kng_asm_mods[i].mod;
            break;
        }
    }
    if (!mod) {
        size_t free_mod = KNG_CUDA_ASM_MAX_MODULES;
        for (size_t i = 0u; i < KNG_CUDA_ASM_MAX_MODULES; ++i) {
            if (!g_kng_asm_mods[i].in_use) {
                free_mod = i;
                break;
            }
        }
        if (free_mod == KNG_CUDA_ASM_MAX_MODULES) {
            kng_cuda_asm_set_err(err, err_cap, "pure-ASM CUmodule cache full");
            kng_cuda_asm_unlock();
            return 0;
        }
        rc = g_kng_cuda_drv.cuModuleLoadDataEx(&mod, entry->cubin, 0u, NULL, NULL);
        if (rc != KNG_CUDA_SUCCESS || !mod) {
            if (err && err_cap > 0u) {
                snprintf(err, err_cap, "cuModuleLoadDataEx(sm_%d, %s) failed (%d): %s",
                         sm_ver, kernel_id, rc, kng_cuda_drv_err_str(rc));
            }
            kng_cuda_asm_unlock();
            return 0;
        }
        g_kng_asm_mods[free_mod].in_use    = 1;
        g_kng_asm_mods[free_mod].dev_index = dev_index;
        g_kng_asm_mods[free_mod].sm_ver    = sm_ver;
        g_kng_asm_mods[free_mod].cubin     = entry->cubin;
        g_kng_asm_mods[free_mod].cubin_gen = cubin_gen;
        g_kng_asm_mods[free_mod].mod       = mod;
    }

    KngCUfunction fn = NULL;
    rc = g_kng_cuda_drv.cuModuleGetFunction(&fn, mod, entry->entry_name);
    if (rc != KNG_CUDA_SUCCESS || !fn) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "cuModuleGetFunction('%s', sm_%d) failed (%d): %s",
                     entry->entry_name, sm_ver, rc, kng_cuda_drv_err_str(rc));
        }
        kng_cuda_asm_unlock();
        return 0;
    }

    for (size_t i = 0u; i < KNG_CUDA_ASM_MAX_FUNCS; ++i) {
        if (!g_kng_asm_fns[i].in_use) {
            g_kng_asm_fns[i].in_use    = 1;
            g_kng_asm_fns[i].dev_index = dev_index;
            g_kng_asm_fns[i].sm_ver    = sm_ver;
            g_kng_asm_fns[i].kernel_id = entry->kernel_id;
            g_kng_asm_fns[i].cubin_gen = cubin_gen;
            g_kng_asm_fns[i].entry     = entry;
            g_kng_asm_fns[i].mod       = mod;
            g_kng_asm_fns[i].fn        = fn;
            break;
        }
    }

    out->dev_index = dev_index;
    out->sm_ver    = sm_ver;
    out->entry     = entry;
    out->mod       = mod;
    out->fn        = fn;
    kng_cuda_asm_unlock();
    return 1;
}

static inline int kng_cuda_asm_set_smem(
    const KngCudaAsmHandle *h,
    uint32_t dyn_smem_bytes,
    int carveout_pct,
    char *err,
    size_t err_cap
) {
    if (!h || !h->fn || !g_kng_cuda_drv.cuFuncSetAttribute) {
        kng_cuda_asm_set_err(err, err_cap, "invalid handle in kng_cuda_asm_set_smem");
        return 0;
    }
    if (carveout_pct >= 0 && h->sm_ver >= 70) {
        KngCUresult rc = g_kng_cuda_drv.cuFuncSetAttribute(
            h->fn, KNG_CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
        if (rc != KNG_CUDA_SUCCESS && dyn_smem_bytes > 49152u) {
            if (err && err_cap > 0u) {
                snprintf(err, err_cap, "cuFuncSetAttribute(carveout=%d, sm_%d, %s) failed (%d): %s",
                         carveout_pct, h->sm_ver, h->entry->kernel_id, rc, kng_cuda_drv_err_str(rc));
            }
            return 0;
        }
    }
    if (dyn_smem_bytes > 0u && h->sm_ver >= 70) {
        KngCUresult rc = g_kng_cuda_drv.cuFuncSetAttribute(
            h->fn, KNG_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)dyn_smem_bytes);
        if (rc != KNG_CUDA_SUCCESS) {
            if (err && err_cap > 0u) {
                snprintf(err, err_cap, "cuFuncSetAttribute(max_dyn_smem=%u, sm_%d, %s) failed (%d): %s",
                         dyn_smem_bytes, h->sm_ver, h->entry->kernel_id, rc, kng_cuda_drv_err_str(rc));
            }
            return 0;
        }
    }
    return 1;
}

static inline int kng_cuda_asm_get_global(
    KngCUmodule mod,
    const char *name,
    KngCUdeviceptr *out_dptr,
    size_t *out_bytes,
    char *err,
    size_t err_cap
) {
    if (!mod || !name || !out_dptr || !g_kng_cuda_drv.cuModuleGetGlobal_v2) {
        kng_cuda_asm_set_err(err, err_cap, "invalid args to kng_cuda_asm_get_global");
        return 0;
    }
    size_t bytes = 0u;
    KngCUdeviceptr dptr = 0u;
    KngCUresult rc = g_kng_cuda_drv.cuModuleGetGlobal_v2(&dptr, &bytes, mod, name);
    if (rc != KNG_CUDA_SUCCESS || dptr == 0u) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "cuModuleGetGlobal_v2('%s') failed (%d): %s",
                     name, rc, kng_cuda_drv_err_str(rc));
        }
        return 0;
    }
    *out_dptr = dptr;
    if (out_bytes) *out_bytes = bytes;
    return 1;
}

static inline int kng_cuda_asm_launch(
    const KngCudaAsmHandle *h,
    uint32_t grid_x,
    uint32_t block_x,
    uint32_t dyn_smem_bytes,
    void *cuda_stream,
    void **kernel_params,
    char *err,
    size_t err_cap
) {
    if (!h || !h->fn || !g_kng_cuda_drv.cuLaunchKernel) {
        kng_cuda_asm_set_err(err, err_cap, "invalid handle in kng_cuda_asm_launch");
        return 0;
    }
    KngCUresult rc = g_kng_cuda_drv.cuLaunchKernel(
        h->fn,
        grid_x, 1u, 1u,
        block_x, 1u, 1u,
        dyn_smem_bytes,
        (KngCUstream)cuda_stream,
        kernel_params,
        NULL);
    if (rc != KNG_CUDA_SUCCESS) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "cuLaunchKernel('%s', sm_%d, grid=%u, blk=%u, smem=%u) failed (%d): %s",
                     h->entry ? h->entry->entry_name : "?", h->sm_ver,
                     grid_x, block_x, dyn_smem_bytes, rc, kng_cuda_drv_err_str(rc));
        }
        return 0;
    }
    return 1;
}

static inline void kng_cuda_asm_print_banner(const KngCudaAsmHandle *h) {
    if (!h || !h->entry) return;
    const char *cubin_path = getenv("KNG_CUDA_ASM_CUBIN_PATH");
    if (cubin_path && cubin_path[0]) {
        fprintf(stderr,
                "[cuda] Engine=PURE-ASM (sm_%d, kernel=%s, entry=%s, regs=%u, smem=%u, cubin=%s)\n",
                h->sm_ver, h->entry->kernel_id, h->entry->entry_name,
                h->entry->regs, h->entry->smem_bytes, cubin_path);
    } else {
        fprintf(stderr,
                "[cuda] Engine=PURE-ASM (sm_%d, kernel=%s, entry=%s, regs=%u, smem=%u)\n",
                h->sm_ver, h->entry->kernel_id, h->entry->entry_name,
                h->entry->regs, h->entry->smem_bytes);
    }
}

static inline void kng_cuda_cpp_print_banner(void) {
    fprintf(stderr, "[cuda] Engine=CUDA-CPP\n");
}

#ifdef __cplusplus
}
#endif

#endif /* KNG_CUDA_ASM_LOADER_H */
