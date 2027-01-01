#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "gpu_backend.h"
#include "hip_abi.h"
#include "hip_hsaco_embedded.h"
#include "hip_loader.h"

#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#  include <time.h>
#endif

/* ============================================================================
 * Zero-SDK AMD RDNA 4 (gfx1201) HIP Runtime Backend (`src/hip_backend.c`)
 *
 *   - Dynamic runtime loading via `include/hip_loader.h` (`amdhip64_7.dll` /
 *     `amdhip64_6.dll` / `amdhip64.dll` / `libamdhip64.so`), zero ROCm SDK build dependency
 *   - Embedded gfx1201 HSACO ELF (`include/hip_hsaco_embedded.h`)
 *   - Wave32 28-cacheline (`3,584 B`) `w_hot` tile layout + canonical 8-plane
 *     `pts` and 22-plane `meta` SoA state transfers
 *   - Adaptive <= 28 ms TDR-safe single-submit `walk_slice` + chunked
 *     `spawn_step` (`16384` walkers/launch) for Windows WDDM safety
 * ============================================================================ */

#define KNG_HIP_MAX_ENUM_DEVICES    32u
#define KNG_HIP_SPAWN_CHUNK_WALKERS 16384u
#define KNG_HIP_MARK_CHUNK_WALKERS  65536u
#define KNG_HIP_STAGING_BYTES       (16u * 1024u * 1024u)
#define KNG_HIP_DEFAULT_WALKERS     786432u /* 512 WGs x 64 thr x 26 b_th (8 WGs/CU) */
#define KNG_HIP_MAX_BATCH_COPIES    32u

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(kng_hip_params_t) == 112u, "kng_hip_params_t must be 112 bytes");
#endif

typedef struct {
    int                   raw_device_id;
    kng_gpu_device_info_t info;
    int                   max_threads_per_block;
    int                   warp_size;
    int                   max_shared_per_block;
    int                   l2_cache_bytes;
} kng_hip_enum_dev_t;

typedef struct {
    kng_hip_fn_t            fn;
    int                     raw_device_id;
    hipStream_t             stream;
    hipModule_t             module;
    hipFunction_t           fn_mark_dead;
    hipFunction_t           fn_spawn;
    hipFunction_t           fn_walk;
    uint32_t                variant_id;

    hipDeviceptr_t          d_pts;
    hipDeviceptr_t          d_meta;
    hipDeviceptr_t          d_lut;
    hipDeviceptr_t          d_sched;
    hipDeviceptr_t          d_whot;
    hipDeviceptr_t          d_ring;

    kng_hip_output_ring_t  *h_dp_readback;
    void                   *h_staging;
    size_t                  staging_size;
    bool                    staging_is_pinned;

    kng_puzzle_config_t     puzzle;
    kng_sched_meta_t        sched_meta;
    uint32_t                num_walkers;
    size_t                  pts_words;
    size_t                  meta_words;
    uint32_t                local_x;
    uint32_t                b_th;
    uint32_t                k_br_mask;
    uint64_t                max_trail_ticks;
    uint64_t                batch_base;
    uint32_t                max_steps_per_submit;
    bool                    enable_micro_dp;
} kng_hip_ctx_t;

/* ==================== Portable Helpers ==================== */

static double hip_now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static bool hip_substr_ci(const char *hay, const char *needle) {
    if (!needle || !needle[0]) return true;
    if (!hay) return false;
    size_t hlen = strlen(hay);
    size_t nlen = strlen(needle);
    if (nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) {
            j++;
        }
        if (j == nlen) return true;
    }
    return false;
}

static bool hip_streq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static const char *hip_getenv_buf(const char *name, char *buf, size_t buf_sz) {
#if defined(_WIN32)
    DWORD len = GetEnvironmentVariableA(name, buf, (DWORD)buf_sz);
    if (len == 0u || len >= (DWORD)buf_sz) return NULL;
    return buf;
#else
    (void)buf;
    (void)buf_sz;
    return getenv(name);
#endif
}

static bool hip_parse_env_u32(const char *name, uint32_t min_v, uint32_t max_v, uint32_t *out) {
    char buf[64];
    const char *s = hip_getenv_buf(name, buf, sizeof(buf));
    if (!s || !s[0]) return false;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (end == s || (end && *end != '\0')) return false;
    if (val < (unsigned long long)min_v) val = (unsigned long long)min_v;
    if (val > (unsigned long long)max_v) val = (unsigned long long)max_v;
    *out = (uint32_t)val;
    return true;
}

static uint32_t hip_resolve_variant_env(void) {
    char buf[64];
    const char *s = hip_getenv_buf("KNG_HIP_VARIANT", buf, sizeof(buf));
    if (!s || !s[0]) return KNG_HIP_VARIANT_AUTO;
    if (hip_streq_ci(s, "auto") || strcmp(s, "0") == 0) return KNG_HIP_VARIANT_AUTO;
    if (hip_streq_ci(s, "ref") || hip_streq_ci(s, "hip_ref") ||
        hip_streq_ci(s, "kng_hip_walk_ref") || strcmp(s, "1") == 0) {
        return KNG_HIP_VARIANT_HIP_REF;
    }
    if (hip_streq_ci(s, "k1") || hip_streq_ci(s, "asm_k1") ||
        hip_streq_ci(s, "kng_rdna4_walk_asm_k1") || strcmp(s, "2") == 0) {
        return KNG_HIP_VARIANT_ASM_K1;
    }
    if (hip_streq_ci(s, "comba") || hip_streq_ci(s, "asm_comba") ||
        hip_streq_ci(s, "kng_rdna4_walk_asm_comba") || strcmp(s, "3") == 0) {
        return KNG_HIP_VARIANT_ASM_COMBA;
    }
    if (hip_streq_ci(s, "tuned") || hip_streq_ci(s, "kng_rdna4_walk_tuned") || strcmp(s, "4") == 0) {
        return KNG_HIP_VARIANT_TUNED;
    }
    return KNG_HIP_VARIANT_AUTO;
}

static void hip_resolve_launch_config(
    int max_threads_per_block,
    uint32_t variant_id,
    uint32_t *out_local_x,
    uint32_t *out_b_th
) {
    uint32_t local_x = KNG_HIP_DEFAULT_LOCAL_X;
    uint32_t b_th = KNG_HIP_DEFAULT_B_TH;
    uint32_t max_wg_x = (max_threads_per_block > 0) ? (uint32_t)max_threads_per_block : KNG_HIP_MAX_LOCAL_X;
    uint32_t v = 0u;

    if (hip_parse_env_u32("KNG_HIP_BLOCK_THREADS", 64u, KNG_HIP_MAX_LOCAL_X, &v) ||
        hip_parse_env_u32("KNG_HIP_LOCAL_X", 64u, KNG_HIP_MAX_LOCAL_X, &v)) {
        if (v < 96u) local_x = 64u;
        else if (v < 192u) local_x = 128u;
        else local_x = 256u;
    }
    /* Wave64 RDNA 4 kernels use amdgpu_flat_work_group_size(64, 64) and s_sg[512] (7,936 B LDS -> 8 WGs/CU). */
    if (variant_id != KNG_HIP_VARIANT_HIP_REF && max_wg_x > 64u) {
        max_wg_x = 64u;
    }
    while (local_x > 64u && local_x > max_wg_x) {
        local_x >>= 1u;
    }
    if (hip_parse_env_u32("KNG_HIP_B_TH", 1u, KNG_HIP_MAX_B_TH, &v)) {
        b_th = v;
    }

    *out_local_x = local_x;
    *out_b_th = b_th;
}

/* Cache loaded HIP runtime symbols for the process lifetime so destroy->create
 * retries or list_devices->create never dlclose/FreeLibrary the ROCm CLR. */
static kng_hip_fn_t g_hip_fn;
static bool         g_hip_init_attempted = false;
static bool         g_hip_ready = false;

static bool hip_ensure_runtime(kng_hip_fn_t *out_fn) {
    if (!g_hip_init_attempted) {
        g_hip_init_attempted = true;
        if (kng_hip_load(&g_hip_fn)) {
            if (g_hip_fn.hipInit(0u) == hipSuccess) {
                g_hip_ready = true;
            } else {
                kng_hip_unload(&g_hip_fn);
            }
        }
    }
    if (!g_hip_ready) return false;
    if (out_fn) *out_fn = g_hip_fn;
    return true;
}

static uint32_t hip_enumerate_rdna4_devices(
    const kng_hip_fn_t *fn,
    kng_hip_enum_dev_t *out_devs,
    uint32_t max_devs,
    int *out_raw_count
) {
    int raw_count = 0;
    if (fn->hipGetDeviceCount(&raw_count) != hipSuccess || raw_count <= 0) {
        if (out_raw_count) *out_raw_count = 0;
        return 0u;
    }
    if (out_raw_count) *out_raw_count = raw_count;

    uint32_t count = 0u;
    for (int raw_idx = 0; raw_idx < raw_count && count < max_devs; ++raw_idx) {
        int cc_major = 0;
        int cc_minor = 0;
        if (fn->hipDeviceGetAttribute(&cc_major, hipDeviceAttributeComputeCapabilityMajor, raw_idx) != hipSuccess) {
            continue;
        }
        (void)fn->hipDeviceGetAttribute(&cc_minor, hipDeviceAttributeComputeCapabilityMinor, raw_idx);

        /* Embedded HSACO targets gfx1201 (RDNA 4, cc_major == 12). */
        if (cc_major != 12) continue;

        int mp_count = 0;
        int max_threads = 0;
        int warp_size = 32;
        int max_shared = 0;
        int l2_bytes = 0;
        int pci_dom = 0;
        int pci_bus = 0;
        int pci_dev = 0;

        (void)fn->hipDeviceGetAttribute(&mp_count, hipDeviceAttributeMultiprocessorCount, raw_idx);
        (void)fn->hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, raw_idx);
        (void)fn->hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, raw_idx);
        (void)fn->hipDeviceGetAttribute(&max_shared, hipDeviceAttributeMaxSharedMemoryPerBlock, raw_idx);
        (void)fn->hipDeviceGetAttribute(&l2_bytes, hipDeviceAttributeL2CacheSize, raw_idx);
        (void)fn->hipDeviceGetAttribute(&pci_dom, hipDeviceAttributePciDomainId, raw_idx);
        (void)fn->hipDeviceGetAttribute(&pci_bus, hipDeviceAttributePciBusId, raw_idx);
        (void)fn->hipDeviceGetAttribute(&pci_dev, hipDeviceAttributePciDeviceId, raw_idx);

        size_t vram_bytes = 0u;
        (void)fn->hipDeviceTotalMem(&vram_bytes, raw_idx);

        kng_hip_enum_dev_t entry;
        memset(&entry, 0, sizeof(entry));
        entry.raw_device_id         = raw_idx;
        entry.max_threads_per_block = max_threads;
        entry.warp_size             = warp_size;
        entry.max_shared_per_block  = max_shared;
        entry.l2_cache_bytes        = l2_bytes;

        entry.info.device_index  = (int32_t)count;
        entry.info.compute_major = (uint32_t)cc_major;
        entry.info.compute_minor = (uint32_t)((cc_minor >= 0) ? cc_minor : 0);
        entry.info.vram_bytes    = (uint64_t)vram_bytes;

        /* On gfx12 WGP mode, MP_COUNT=32 -> multiply by 2 when cc_major==12 for 64 CUs. */
        uint32_t sm_count = (mp_count > 0) ? (uint32_t)mp_count : 0u;
        if (cc_major == 12 && sm_count > 0u) {
            sm_count *= 2u;
        }
        entry.info.sm_count = sm_count;

        if (fn->hipDeviceGetName(entry.info.name, (int)sizeof(entry.info.name), raw_idx) != hipSuccess ||
            entry.info.name[0] == '\0') {
            snprintf(entry.info.name, sizeof(entry.info.name), "AMD RDNA4 HIP GPU #%d", raw_idx);
        }

        if (fn->hipDeviceGetPCIBusId(entry.info.pci_bus_id, (int)sizeof(entry.info.pci_bus_id), raw_idx) != hipSuccess ||
            entry.info.pci_bus_id[0] == '\0') {
            if (pci_dom != 0 || pci_bus != 0 || pci_dev != 0) {
                snprintf(entry.info.pci_bus_id, sizeof(entry.info.pci_bus_id),
                         "%04x:%02x:%02x.0",
                         (unsigned)(pci_dom & 0xFFFF),
                         (unsigned)(pci_bus & 0xFF),
                         (unsigned)(pci_dev & 0x1F));
            } else {
                snprintf(entry.info.pci_bus_id, sizeof(entry.info.pci_bus_id), "hip:%u", count);
            }
        }

        uint32_t local_x = 0u, b_th = 0u;
        hip_resolve_launch_config(max_threads, hip_resolve_variant_env(), &local_x, &b_th);
        entry.info.block_threads = local_x;
        entry.info.walkers_per_thread = b_th;

        uint32_t walkers_per_wg = local_x * b_th;
        uint32_t rec = KNG_HIP_DEFAULT_WALKERS;
        rec = ((rec + walkers_per_wg - 1u) / walkers_per_wg) * walkers_per_wg;
        entry.info.recommended_walkers = rec;

        out_devs[count++] = entry;
    }

    return count;
}

static void hip_fill_params(const kng_hip_ctx_t *ctx, kng_hip_params_t *p) {
    memset(p, 0, sizeof(*p));
    p->num_walkers        = ctx->num_walkers;
    p->dp_thresh_hi       = ctx->puzzle.dp_thresh_hi;
    p->dp_thresh_lo       = ctx->puzzle.dp_thresh_lo;
    p->micro_dp_hi        = ctx->puzzle.micro_dp_hi;
    p->micro_dp_lo        = ctx->puzzle.micro_dp_lo;
    p->enable_micro_dp    = ctx->enable_micro_dp ? 1u : 0u;
    p->k_br_mask          = ctx->k_br_mask;
    p->batch_base_lo      = (uint32_t)ctx->batch_base;
    p->batch_base_hi      = (uint32_t)(ctx->batch_base >> 32u);
    p->max_trail_ticks_lo = (uint32_t)ctx->max_trail_ticks;
    p->max_trail_ticks_hi = (uint32_t)(ctx->max_trail_ticks >> 32u);
    p->sched_L            = ctx->sched_meta.L;
    p->sched_R            = ctx->sched_meta.R;
    p->sched_NbT          = ctx->sched_meta.NbT;
    p->sched_NbW          = ctx->sched_meta.NbW;
    p->sched_S            = ctx->sched_meta.S;
    p->sched_NV           = ctx->sched_meta.NV;
    p->sched_tame_mode    = ctx->sched_meta.tame_mode;
    p->b_th               = ctx->b_th;
    p->local_x            = ctx->local_x;
    p->use_w_hot          = 1u;
}

static bool hip_init_dead_and_rng_meta(kng_hip_ctx_t *ctx, uint64_t seed) {
    uint32_t nw = ctx->num_walkers;
    uint32_t dead = kng_dead_flags();
    uint32_t chunk_cap = (uint32_t)(ctx->staging_size / (3u * sizeof(uint32_t)));
    if (chunk_cap == 0u) return false;
    if (chunk_cap > nw) chunk_cap = nw;

    uint32_t *st = (uint32_t *)ctx->h_staging;
    for (uint32_t off = 0u; off < nw; off += chunk_cap) {
        uint32_t cnt = nw - off;
        if (cnt > chunk_cap) cnt = chunk_cap;

        uint32_t *p_flags = st;
        uint32_t *p_rlo   = st + cnt;
        uint32_t *p_rhi   = st + 2u * cnt;
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint32_t idx = off + i;
            uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 1ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            uint32_t rlo = (uint32_t)z;
            uint32_t rhi = (uint32_t)(z >> 32u);
            if (rlo == 0u && rhi == 0u) rlo = 1u;
            p_flags[i] = dead;
            p_rlo[i]   = rlo;
            p_rhi[i]   = rhi;
        }

        size_t bytes = (size_t)cnt * sizeof(uint32_t);
        size_t off_flags = ((size_t)KNG_META_FLAGS  * nw + off) * sizeof(uint32_t);
        size_t off_rlo   = ((size_t)KNG_META_RNG_LO * nw + off) * sizeof(uint32_t);
        size_t off_rhi   = ((size_t)KNG_META_RNG_HI * nw + off) * sizeof(uint32_t);

        if (ctx->fn.hipMemcpyHtoDAsync((uint8_t *)ctx->d_meta + off_flags, p_flags, bytes, ctx->stream) != hipSuccess ||
            ctx->fn.hipMemcpyHtoDAsync((uint8_t *)ctx->d_meta + off_rlo,   p_rlo,   bytes, ctx->stream) != hipSuccess ||
            ctx->fn.hipMemcpyHtoDAsync((uint8_t *)ctx->d_meta + off_rhi,   p_rhi,   bytes, ctx->stream) != hipSuccess ||
            ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
            return false;
        }
    }
    return true;
}

static bool hip_select_walk_kernel(kng_hip_ctx_t *ctx) {
    uint32_t req = hip_resolve_variant_env();
    ctx->variant_id = req;

    if (req == KNG_HIP_VARIANT_ASM_K1) {
        if (ctx->fn.hipModuleGetFunction(&ctx->fn_walk, ctx->module, "kng_rdna4_walk_asm_k1") == hipSuccess &&
            ctx->fn_walk) {
            return true;
        }
        fprintf(stderr, "[hip] KNG_HIP_VARIANT=asm_k1 requested, but kng_rdna4_walk_asm_k1 is not in HSACO; falling back to kng_hip_walk_ref.\n");
    } else if (req == KNG_HIP_VARIANT_ASM_COMBA) {
        if (ctx->fn.hipModuleGetFunction(&ctx->fn_walk, ctx->module, "kng_rdna4_walk_asm_comba") == hipSuccess &&
            ctx->fn_walk) {
            return true;
        }
        fprintf(stderr, "[hip] KNG_HIP_VARIANT=asm_comba requested, but kng_rdna4_walk_asm_comba is not in HSACO; falling back to kng_hip_walk_ref.\n");
    } else if (req == KNG_HIP_VARIANT_TUNED) {
        if (ctx->fn.hipModuleGetFunction(&ctx->fn_walk, ctx->module, "kng_rdna4_walk_tuned") == hipSuccess &&
            ctx->fn_walk) {
            return true;
        }
        fprintf(stderr, "[hip] KNG_HIP_VARIANT=tuned requested, but kng_rdna4_walk_tuned is not in HSACO; falling back to kng_hip_walk_ref.\n");
    } else if (req == KNG_HIP_VARIANT_AUTO) {
        if (ctx->fn.hipModuleGetFunction(&ctx->fn_walk, ctx->module, "kng_rdna4_walk_tuned") == hipSuccess &&
            ctx->fn_walk) {
            ctx->variant_id = KNG_HIP_VARIANT_TUNED;
            return true;
        }
        if (ctx->fn.hipModuleGetFunction(&ctx->fn_walk, ctx->module, "kng_rdna4_walk_asm_k1") == hipSuccess &&
            ctx->fn_walk) {
            ctx->variant_id = KNG_HIP_VARIANT_ASM_K1;
            return true;
        }
    }

    if (ctx->fn.hipModuleGetFunction(&ctx->fn_walk, ctx->module, "kng_hip_walk_ref") == hipSuccess &&
        ctx->fn_walk) {
        ctx->variant_id = KNG_HIP_VARIANT_HIP_REF;
        return true;
    }

    return false;
}

/* ==================== Vtable Implementation ==================== */

static int hip_vt_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    if (!out_devs || max_devices <= 0) return 0;

    kng_hip_fn_t fn;
    if (!hip_ensure_runtime(&fn)) return 0;

    kng_hip_enum_dev_t found[KNG_HIP_MAX_ENUM_DEVICES];
    uint32_t n = hip_enumerate_rdna4_devices(&fn, found, KNG_HIP_MAX_ENUM_DEVICES, NULL);
    int out_n = ((int)n < max_devices) ? (int)n : max_devices;
    for (int i = 0; i < out_n; ++i) {
        out_devs[i] = found[i].info;
    }
    return out_n;
}

static void hip_vt_destroy(void *raw) {
    if (!raw) return;
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;

    if (ctx->stream && ctx->fn.hipStreamSynchronize) {
        (void)ctx->fn.hipStreamSynchronize(ctx->stream);
    }

    if (ctx->h_dp_readback && ctx->fn.hipHostFree) {
        (void)ctx->fn.hipHostFree(ctx->h_dp_readback);
    }
    if (ctx->h_staging) {
        if (ctx->staging_is_pinned && ctx->fn.hipHostFree) {
            (void)ctx->fn.hipHostFree(ctx->h_staging);
        } else {
            free(ctx->h_staging);
        }
    }

    if (ctx->d_ring  && ctx->fn.hipFree) (void)ctx->fn.hipFree(ctx->d_ring);
    if (ctx->d_whot  && ctx->fn.hipFree) (void)ctx->fn.hipFree(ctx->d_whot);
    if (ctx->d_sched && ctx->fn.hipFree) (void)ctx->fn.hipFree(ctx->d_sched);
    if (ctx->d_lut   && ctx->fn.hipFree) (void)ctx->fn.hipFree(ctx->d_lut);
    if (ctx->d_meta  && ctx->fn.hipFree) (void)ctx->fn.hipFree(ctx->d_meta);
    if (ctx->d_pts   && ctx->fn.hipFree) (void)ctx->fn.hipFree(ctx->d_pts);

    if (ctx->stream && ctx->fn.hipStreamDestroy) {
        (void)ctx->fn.hipStreamDestroy(ctx->stream);
    }
    if (ctx->module && ctx->fn.hipModuleUnload) {
        (void)ctx->fn.hipModuleUnload(ctx->module);
    }

    free(ctx);
}

static void *hip_vt_create(
    const kng_gpu_init_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_tables_t *tables,
    kng_gpu_device_info_t *out_selected_dev
) {
    if (!puzzle || !tables || !tables->lut_words || !tables->sched_words) return NULL;
    if (tables->lut_word_count == 0u || tables->sched_word_count == 0u) return NULL;

    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)calloc(1, sizeof(kng_hip_ctx_t));
    if (!ctx) return NULL;

    if (!hip_ensure_runtime(&ctx->fn)) {
        fprintf(stderr, "[hip] Failed to load AMD HIP runtime (amdhip64_7.dll / amdhip64_6.dll / amdhip64.dll / libamdhip64.so).\n");
        free(ctx);
        return NULL;
    }

    int runtime_ver = 0;
    (void)ctx->fn.hipRuntimeGetVersion(&runtime_ver);

    kng_hip_enum_dev_t devs[KNG_HIP_MAX_ENUM_DEVICES];
    int raw_count = 0;
    uint32_t n_devs = hip_enumerate_rdna4_devices(&ctx->fn, devs, KNG_HIP_MAX_ENUM_DEVICES, &raw_count);
    if (n_devs == 0u) {
        if (raw_count > 0) {
            fprintf(stderr,
                    "[hip] Found %d HIP device(s), but none are RDNA 4 (cc_major == 12, gfx120x) required by the embedded gfx1201 HSACO.\n",
                    raw_count);
        } else {
            fprintf(stderr, "[hip] No HIP GPU devices found (HIP runtime version %d).\n", runtime_ver);
        }
        hip_vt_destroy(ctx);
        return NULL;
    }

    uint32_t sel_idx = 0u;
    if (opts && opts->device_index >= 0) {
        if ((uint32_t)opts->device_index >= n_devs) {
            fprintf(stderr, "[hip] Requested device index %d out of range (found %u RDNA 4 device(s)).\n",
                    opts->device_index, n_devs);
            hip_vt_destroy(ctx);
            return NULL;
        }
        sel_idx = (uint32_t)opts->device_index;
    } else if (opts && opts->device_name_substr && opts->device_name_substr[0]) {
        bool matched = false;
        for (uint32_t i = 0u; i < n_devs; ++i) {
            if (hip_substr_ci(devs[i].info.name, opts->device_name_substr)) {
                sel_idx = i;
                matched = true;
                break;
            }
        }
        if (!matched) {
            fprintf(stderr, "[hip] No RDNA 4 HIP device matching \"%s\".\n", opts->device_name_substr);
            hip_vt_destroy(ctx);
            return NULL;
        }
    }

    const kng_hip_enum_dev_t *sel = &devs[sel_idx];
    ctx->raw_device_id = sel->raw_device_id;

    if (ctx->fn.hipSetDevice(ctx->raw_device_id) != hipSuccess) {
        fprintf(stderr, "[hip] hipSetDevice(%d) failed on \"%s\".\n",
                ctx->raw_device_id, sel->info.name);
        hip_vt_destroy(ctx);
        return NULL;
    }

    if (ctx->fn.hipStreamCreate(&ctx->stream) != hipSuccess || !ctx->stream) {
        fprintf(stderr, "[hip] hipStreamCreate failed on \"%s\".\n", sel->info.name);
        hip_vt_destroy(ctx);
        return NULL;
    }

    if ((size_t)KNG_HIP_HSACO_GFX1201_BYTES < 64u ||
        ctx->fn.hipModuleLoadData(&ctx->module, KNG_HIP_HSACO_GFX1201) != hipSuccess ||
        !ctx->module) {
        fprintf(stderr, "[hip] hipModuleLoadData failed for embedded gfx1201 HSACO (%zu bytes).\n",
                (size_t)KNG_HIP_HSACO_GFX1201_BYTES);
        hip_vt_destroy(ctx);
        return NULL;
    }

    if (ctx->fn.hipModuleGetFunction(&ctx->fn_mark_dead, ctx->module, "kng_hip_mark_dead") != hipSuccess ||
        !ctx->fn_mark_dead ||
        ctx->fn.hipModuleGetFunction(&ctx->fn_spawn, ctx->module, "kng_hip_spawn") != hipSuccess ||
        !ctx->fn_spawn ||
        !hip_select_walk_kernel(ctx)) {
        fprintf(stderr, "[hip] Failed to resolve required HSACO kernels (kng_hip_mark_dead / kng_hip_spawn / walk).\n");
        hip_vt_destroy(ctx);
        return NULL;
    }

    hip_resolve_launch_config(sel->max_threads_per_block, ctx->variant_id, &ctx->local_x, &ctx->b_th);
    uint32_t walkers_per_wg = ctx->local_x * ctx->b_th;

    uint32_t req_nw = sel->info.recommended_walkers;
    uint32_t env_nw = 0u;
    if (opts && opts->num_walkers > 0u) {
        req_nw = opts->num_walkers;
    } else if (hip_parse_env_u32("KNG_HIP_WALKERS", 1u, KNG_MAX_GPU_WALKERS, &env_nw)) {
        req_nw = env_nw;
    } else {
        req_nw = ((req_nw + walkers_per_wg - 1u) / walkers_per_wg) * walkers_per_wg;
    }
    if (req_nw == 0u) req_nw = walkers_per_wg;
    if (req_nw > KNG_MAX_GPU_WALKERS) req_nw = KNG_MAX_GPU_WALKERS;

    ctx->puzzle               = *puzzle;
    ctx->sched_meta           = tables->meta;
    ctx->num_walkers          = req_nw;
    ctx->pts_words            = (size_t)req_nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
    ctx->meta_words           = (size_t)req_nw * KNG_WALKER_META_WORDS;
    ctx->enable_micro_dp      = opts ? opts->enable_micro_dp : false;
    ctx->max_steps_per_submit = 32u;
    ctx->batch_base           = 0ULL;
    ctx->staging_size         = KNG_HIP_STAGING_BYTES;

    {
        uint32_t k_br = (ctx->puzzle.bit_width - 1u <= 48u) ? 8u : 16u;
        double max_steps = 24.0 * pow(2.0, ctx->puzzle.dp_shift);
        uint64_t max_ticks = (uint64_t)ceil(max_steps / (double)k_br);
        if (max_ticks < 1ULL) max_ticks = 1ULL;
        ctx->k_br_mask       = k_br - 1u;
        ctx->max_trail_ticks = max_ticks;
    }

    size_t pts_bytes   = ctx->pts_words  * sizeof(uint32_t);
    size_t meta_bytes  = ctx->meta_words * sizeof(uint32_t);
    size_t lut_bytes   = tables->lut_word_count * sizeof(uint32_t);
    size_t sched_bytes = tables->sched_word_count * sizeof(uint32_t);
    size_t whot_bytes  = ((size_t)(req_nw + 31u) / 32u) * (size_t)KNG_HIP_WHOT_TILE_BYTES;
    size_t ring_bytes  = sizeof(kng_hip_output_ring_t);

    if (ctx->fn.hipMalloc(&ctx->d_pts,   pts_bytes)   != hipSuccess ||
        ctx->fn.hipMalloc(&ctx->d_meta,  meta_bytes)  != hipSuccess ||
        ctx->fn.hipMalloc(&ctx->d_lut,   lut_bytes)   != hipSuccess ||
        ctx->fn.hipMalloc(&ctx->d_sched, sched_bytes) != hipSuccess ||
        ctx->fn.hipMalloc(&ctx->d_whot,  whot_bytes)  != hipSuccess ||
        ctx->fn.hipMalloc(&ctx->d_ring,  ring_bytes)  != hipSuccess) {
        fprintf(stderr, "[hip] hipMalloc failed allocating device buffers (walkers=%u).\n", req_nw);
        hip_vt_destroy(ctx);
        return NULL;
    }

    if (ctx->fn.hipHostMalloc((void **)&ctx->h_dp_readback, ring_bytes, hipHostMallocDefault) != hipSuccess ||
        !ctx->h_dp_readback) {
        fprintf(stderr, "[hip] hipHostMalloc failed for DP readback buffer.\n");
        hip_vt_destroy(ctx);
        return NULL;
    }
    memset(ctx->h_dp_readback, 0, ring_bytes);

    if (ctx->fn.hipHostMalloc(&ctx->h_staging, ctx->staging_size, hipHostMallocDefault) == hipSuccess &&
        ctx->h_staging) {
        ctx->staging_is_pinned = true;
    } else {
        ctx->h_staging = malloc(ctx->staging_size);
        ctx->staging_is_pinned = false;
        if (!ctx->h_staging) {
            fprintf(stderr, "[hip] Failed to allocate %zu-byte staging buffer.\n", ctx->staging_size);
            hip_vt_destroy(ctx);
            return NULL;
        }
    }

    if (ctx->fn.hipMemcpyHtoD(ctx->d_lut,   tables->lut_words,   lut_bytes)   != hipSuccess ||
        ctx->fn.hipMemcpyHtoD(ctx->d_sched, tables->sched_words, sched_bytes) != hipSuccess ||
        ctx->fn.hipMemsetD32Async(ctx->d_pts,  0, pts_bytes  / sizeof(uint32_t), ctx->stream) != hipSuccess ||
        ctx->fn.hipMemsetD32Async(ctx->d_meta, 0, meta_bytes / sizeof(uint32_t), ctx->stream) != hipSuccess ||
        ctx->fn.hipMemsetD32Async(ctx->d_whot, 0, whot_bytes / sizeof(uint32_t), ctx->stream) != hipSuccess ||
        ctx->fn.hipMemsetD32Async(ctx->d_ring, 0, ring_bytes / sizeof(uint32_t), ctx->stream) != hipSuccess ||
        ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
        fprintf(stderr, "[hip] Failed initial device buffer upload/zeroing.\n");
        hip_vt_destroy(ctx);
        return NULL;
    }

    uint64_t seed = (opts && opts->rng_seed) ? opts->rng_seed : 0x243F6A8885A308D3ULL;
    if (!hip_init_dead_and_rng_meta(ctx, seed)) {
        fprintf(stderr, "[hip] Failed to seed walker metadata.\n");
        hip_vt_destroy(ctx);
        return NULL;
    }

    if (out_selected_dev) {
        *out_selected_dev = sel->info;
        out_selected_dev->block_threads = ctx->local_x;
        out_selected_dev->walkers_per_thread = ctx->b_th;
        out_selected_dev->recommended_walkers = ctx->num_walkers;
    }
    return ctx;
}

/* ==================== Chunked State Upload & Download ==================== */

typedef struct {
    uint8_t *host_ptr;
    size_t   staging_off;
    size_t   size;
} kng_hip_dl_patch_t;

static bool hip_transfer_planes_upload(
    kng_hip_ctx_t *ctx,
    hipDeviceptr_t dst_buf,
    uint32_t n_planes,
    size_t elem_bytes,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *host_words
) {
    const uint32_t nw = ctx->num_walkers;
    const uint8_t *src = (const uint8_t *)host_words;
    size_t plane_bytes = (size_t)walker_count * elem_bytes;

    size_t staging_used = 0u;
    uint32_t pending = 0u;

    for (uint32_t p = 0u; p < n_planes; ++p) {
        const uint8_t *host_plane = src + (size_t)p * plane_bytes;
        size_t dev_plane_off = ((size_t)p * nw + walker_offset) * elem_bytes;
        size_t done = 0u;
        while (done < plane_bytes) {
            size_t avail = ctx->staging_size - staging_used;
            if (avail == 0u || pending == KNG_HIP_MAX_BATCH_COPIES) {
                if (ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) return false;
                staging_used = 0u;
                pending = 0u;
                avail = ctx->staging_size;
            }
            size_t chunk = plane_bytes - done;
            if (chunk > avail) chunk = avail;
            uint8_t *st_ptr = (uint8_t *)ctx->h_staging + staging_used;
            memcpy(st_ptr, host_plane + done, chunk);
            if (ctx->fn.hipMemcpyHtoDAsync((uint8_t *)dst_buf + dev_plane_off + done,
                                           st_ptr, chunk, ctx->stream) != hipSuccess) {
                return false;
            }
            staging_used += chunk;
            pending++;
            done += chunk;
        }
    }
    if (pending > 0u) {
        if (ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) return false;
    }
    return true;
}

static bool hip_flush_download_batch(
    kng_hip_ctx_t *ctx,
    uint32_t n_patches,
    const kng_hip_dl_patch_t *patches
) {
    if (n_patches == 0u) return true;
    if (ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) return false;
    const uint8_t *base = (const uint8_t *)ctx->h_staging;
    for (uint32_t i = 0u; i < n_patches; ++i) {
        memcpy(patches[i].host_ptr, base + patches[i].staging_off, patches[i].size);
    }
    return true;
}

static bool hip_transfer_planes_download(
    kng_hip_ctx_t *ctx,
    hipDeviceptr_t src_buf,
    uint32_t n_planes,
    size_t elem_bytes,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *host_words
) {
    const uint32_t nw = ctx->num_walkers;
    uint8_t *dst = (uint8_t *)host_words;
    size_t plane_bytes = (size_t)walker_count * elem_bytes;

    kng_hip_dl_patch_t patches[KNG_HIP_MAX_BATCH_COPIES];
    uint32_t n_pat = 0u;
    size_t staging_used = 0u;

    for (uint32_t p = 0u; p < n_planes; ++p) {
        uint8_t *host_plane = dst + (size_t)p * plane_bytes;
        size_t dev_plane_off = ((size_t)p * nw + walker_offset) * elem_bytes;
        size_t done = 0u;
        while (done < plane_bytes) {
            size_t avail = ctx->staging_size - staging_used;
            if (avail == 0u || n_pat == KNG_HIP_MAX_BATCH_COPIES) {
                if (!hip_flush_download_batch(ctx, n_pat, patches)) return false;
                n_pat = 0u;
                staging_used = 0u;
                avail = ctx->staging_size;
            }
            size_t chunk = plane_bytes - done;
            if (chunk > avail) chunk = avail;
            if (ctx->fn.hipMemcpyDtoHAsync((uint8_t *)ctx->h_staging + staging_used,
                                           (uint8_t *)src_buf + dev_plane_off + done,
                                           chunk, ctx->stream) != hipSuccess) {
                return false;
            }
            patches[n_pat].host_ptr    = host_plane + done;
            patches[n_pat].staging_off = staging_used;
            patches[n_pat].size        = chunk;
            n_pat++;
            staging_used += chunk;
            done += chunk;
        }
    }
    return hip_flush_download_batch(ctx, n_pat, patches);
}

static bool hip_whot_upload_range(
    kng_hip_ctx_t *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words
) {
    if (walker_count == 0u || (!pts_words && !meta_words)) return true;
    const size_t tile_bytes = (size_t)KNG_HIP_WHOT_TILE_BYTES; /* 3584 B = 896 uint32s */
    uint32_t t_first = walker_offset / 32u;
    uint32_t t_last  = (walker_offset + walker_count - 1u) / 32u;
    uint32_t max_tc  = (uint32_t)(ctx->staging_size / tile_bytes);
    if (max_tc == 0u) return false;

    for (uint32_t t0 = t_first; t0 <= t_last; t0 += max_tc) {
        uint32_t tc = (t_last - t0) + 1u;
        if (tc > max_tc) tc = max_tc;
        size_t dev_off = (size_t)t0 * tile_bytes;
        size_t chunk_bytes = (size_t)tc * tile_bytes;

        bool full_overwrite = (pts_words != NULL) && (meta_words != NULL) &&
                              (t0 * 32u >= walker_offset) &&
                              ((t0 + tc) * 32u <= walker_offset + walker_count);
        if (!full_overwrite) {
            if (ctx->fn.hipMemcpyDtoHAsync(ctx->h_staging,
                                           (uint8_t *)ctx->d_whot + dev_off,
                                           chunk_bytes, ctx->stream) != hipSuccess ||
                ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
                return false;
            }
        }

        uint32_t w_lo = t0 * 32u;
        uint32_t w_hi = (t0 + tc) * 32u;
        if (w_lo < walker_offset) w_lo = walker_offset;
        if (w_hi > walker_offset + walker_count) w_hi = walker_offset + walker_count;
        uint32_t *st = (uint32_t *)ctx->h_staging;

        for (uint32_t w = w_lo; w < w_hi; ++w) {
            uint32_t rel = w - walker_offset;
            uint32_t ti  = (w / 32u) - t0;
            uint32_t ln  = w & 31u;
            uint32_t *tile_u32 = st + (size_t)ti * KNG_HIP_WHOT_TILE_U32;
            if (pts_words) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t *src4 = pts_words + ((size_t)p * walker_count + rel) * 4u;
                    uint32_t *dst4 = tile_u32 + ((size_t)p * 32u + ln) * 4u;
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            }
            if (meta_words) {
                uint32_t *dst4 = tile_u32 + (128u + ln) * 4u;
                dst4[0] = meta_words[(size_t)KNG_META_DL0 * walker_count + rel];
                dst4[1] = meta_words[(size_t)KNG_META_DL1 * walker_count + rel];
                dst4[2] = meta_words[(size_t)KNG_META_DL2 * walker_count + rel];
                dst4[3] = meta_words[(size_t)KNG_META_DL3 * walker_count + rel];
            }
        }

        if (ctx->fn.hipMemcpyHtoDAsync((uint8_t *)ctx->d_whot + dev_off,
                                       ctx->h_staging,
                                       chunk_bytes, ctx->stream) != hipSuccess ||
            ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
            return false;
        }
    }
    return true;
}

static bool hip_whot_download_range(
    kng_hip_ctx_t *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words
) {
    if (walker_count == 0u || (!pts_words && !meta_words)) return true;
    const size_t tile_bytes = (size_t)KNG_HIP_WHOT_TILE_BYTES;
    uint32_t t_first = walker_offset / 32u;
    uint32_t t_last  = (walker_offset + walker_count - 1u) / 32u;
    uint32_t max_tc  = (uint32_t)(ctx->staging_size / tile_bytes);
    if (max_tc == 0u) return false;

    for (uint32_t t0 = t_first; t0 <= t_last; t0 += max_tc) {
        uint32_t tc = (t_last - t0) + 1u;
        if (tc > max_tc) tc = max_tc;
        size_t dev_off = (size_t)t0 * tile_bytes;
        size_t chunk_bytes = (size_t)tc * tile_bytes;

        if (ctx->fn.hipMemcpyDtoHAsync(ctx->h_staging,
                                       (uint8_t *)ctx->d_whot + dev_off,
                                       chunk_bytes, ctx->stream) != hipSuccess ||
            ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
            return false;
        }

        uint32_t w_lo = t0 * 32u;
        uint32_t w_hi = (t0 + tc) * 32u;
        if (w_lo < walker_offset) w_lo = walker_offset;
        if (w_hi > walker_offset + walker_count) w_hi = walker_offset + walker_count;
        const uint32_t *st = (const uint32_t *)ctx->h_staging;

        for (uint32_t w = w_lo; w < w_hi; ++w) {
            uint32_t rel = w - walker_offset;
            uint32_t ti  = (w / 32u) - t0;
            uint32_t ln  = w & 31u;
            const uint32_t *tile_u32 = st + (size_t)ti * KNG_HIP_WHOT_TILE_U32;
            if (pts_words) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t *src4 = tile_u32 + ((size_t)p * 32u + ln) * 4u;
                    uint32_t *dst4 = pts_words + ((size_t)p * walker_count + rel) * 4u;
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            }
            if (meta_words) {
                const uint32_t *src4 = tile_u32 + (128u + ln) * 4u;
                meta_words[(size_t)KNG_META_DL0 * walker_count + rel] = src4[0];
                meta_words[(size_t)KNG_META_DL1 * walker_count + rel] = src4[1];
                meta_words[(size_t)KNG_META_DL2 * walker_count + rel] = src4[2];
                meta_words[(size_t)KNG_META_DL3 * walker_count + rel] = src4[3];
            }
        }
    }
    return true;
}

static bool hip_vt_upload_state_range(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words,
    uint64_t batch_base
) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    if (walker_count == 0u) {
        ctx->batch_base = batch_base;
        return true;
    }
    if (pts_words) {
        const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
        if (!hip_transfer_planes_upload(ctx, ctx->d_pts, n_planes, 16u,
                                        walker_offset, walker_count, pts_words)) {
            return false;
        }
    }
    if (meta_words) {
        if (!hip_transfer_planes_upload(ctx, ctx->d_meta, KNG_WALKER_META_WORDS, 4u,
                                        walker_offset, walker_count, meta_words)) {
            return false;
        }
    }
    if (!hip_whot_upload_range(ctx, walker_offset, walker_count, pts_words, meta_words)) {
        return false;
    }
    ctx->batch_base = batch_base;
    return true;
}

static bool hip_vt_download_state_range(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words,
    uint64_t *out_batch_base
) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    if (walker_count > 0u) {
        if (pts_words) {
            const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
            if (!hip_transfer_planes_download(ctx, ctx->d_pts, n_planes, 16u,
                                              walker_offset, walker_count, pts_words)) {
                return false;
            }
        }
        if (meta_words) {
            if (!hip_transfer_planes_download(ctx, ctx->d_meta, KNG_WALKER_META_WORDS, 4u,
                                              walker_offset, walker_count, meta_words)) {
                return false;
            }
        }
        if (!hip_whot_download_range(ctx, walker_offset, walker_count, pts_words, meta_words)) {
            return false;
        }
    }
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static bool hip_vt_upload_state(
    void *raw,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t batch_base
) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx || !pts_words || !meta_words) return false;
    if (pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    return hip_vt_upload_state_range(raw, 0u, ctx->num_walkers, pts_words, meta_words, batch_base);
}

static bool hip_vt_download_state(
    void *raw,
    uint32_t *pts_words,
    size_t pts_word_count,
    uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t *out_batch_base
) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx || !pts_words || !meta_words) return false;
    if (pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    return hip_vt_download_state_range(raw, 0u, ctx->num_walkers, pts_words, meta_words, out_batch_base);
}

/* ==================== Execution: mark_range_dead, spawn_step, walk_slice ==================== */

static bool hip_vt_mark_range_dead(void *raw, uint32_t walker_offset, uint32_t walker_count) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    if (walker_count == 0u) return true;

    for (uint32_t rel = 0u; rel < walker_count; rel += KNG_HIP_MARK_CHUNK_WALKERS) {
        uint32_t cnt = walker_count - rel;
        if (cnt > KNG_HIP_MARK_CHUNK_WALKERS) cnt = KNG_HIP_MARK_CHUNK_WALKERS;

        kng_hip_params_t p;
        hip_fill_params(ctx, &p);
        p.mark_offset = walker_offset + rel;
        p.mark_count  = cnt;

        uint32_t groups = (cnt + KNG_HIP_MARK_DEAD_LOCAL_X - 1u) / KNG_HIP_MARK_DEAD_LOCAL_X;
        void *args[2] = { &ctx->d_meta, &p };
        if (ctx->fn.hipModuleLaunchKernel(
                ctx->fn_mark_dead,
                groups, 1u, 1u,
                KNG_HIP_MARK_DEAD_LOCAL_X, 1u, 1u,
                0u, ctx->stream, args, NULL) != hipSuccess ||
            ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
            return false;
        }
    }
    return true;
}

static bool hip_vt_spawn_step(void *raw, uint32_t stage, double *out_ms) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx) return false;

    double t0 = hip_now_ms();
    for (uint32_t rel = 0u; rel < ctx->num_walkers; rel += KNG_HIP_SPAWN_CHUNK_WALKERS) {
        uint32_t cnt = ctx->num_walkers - rel;
        if (cnt > KNG_HIP_SPAWN_CHUNK_WALKERS) cnt = KNG_HIP_SPAWN_CHUNK_WALKERS;

        kng_hip_params_t p;
        hip_fill_params(ctx, &p);
        p.stage        = stage;
        p.spawn_offset = rel;
        p.spawn_count  = cnt;

        uint32_t groups = (cnt + KNG_HIP_SPAWN_LOCAL_X - 1u) / KNG_HIP_SPAWN_LOCAL_X;
        void *args[6] = { &ctx->d_pts, &ctx->d_meta, &ctx->d_lut, &ctx->d_sched, &ctx->d_whot, &p };
        if (ctx->fn.hipModuleLaunchKernel(
                ctx->fn_spawn,
                groups, 1u, 1u,
                KNG_HIP_SPAWN_LOCAL_X, 1u, 1u,
                0u, ctx->stream, args, NULL) != hipSuccess ||
            ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
            return false;
        }
    }

    if (out_ms) *out_ms = hip_now_ms() - t0;
    return true;
}

static bool hip_vt_walk_slice(
    void *raw,
    uint32_t steps_per_dispatch,
    uint32_t stage,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    kng_dp_record_t *out_micro_dps,
    size_t max_micro_dps,
    kng_dispatch_stats_t *out_stats
) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx || steps_per_dispatch == 0u) return false;

    double slice_t0 = hip_now_ms();
    kng_dispatch_stats_t tot;
    memset(&tot, 0, sizeof(tot));
    size_t nf = 0u, nm = 0u;
    bool any_full_dp = false;

    uint32_t walkers_per_wg = ctx->local_x * ctx->b_th;
    uint32_t n_wgs = (ctx->num_walkers + walkers_per_wg - 1u) / walkers_per_wg;

    uint32_t done = 0u;
    while (done < steps_per_dispatch) {
        uint32_t sub = steps_per_dispatch - done;
        if (sub > ctx->max_steps_per_submit) sub = ctx->max_steps_per_submit;

        uint64_t sub_base = ctx->batch_base + (uint64_t)done;
        kng_hip_params_t p;
        hip_fill_params(ctx, &p);
        p.steps_per_dispatch = sub;
        p.batch_base_lo      = (uint32_t)sub_base;
        p.batch_base_hi      = (uint32_t)(sub_base >> 32u);
        p.stage              = stage;

        void *args[5] = { &ctx->d_whot, &ctx->d_meta, &ctx->d_lut, &ctx->d_ring, &p };

        double sub_t0 = hip_now_ms();

        /* 1. Zero 32-byte dp_ring header (8 x uint32_t) */
        if (ctx->fn.hipMemsetD32Async(ctx->d_ring, 0, 8u, ctx->stream) != hipSuccess ||
            ctx->fn.hipModuleLaunchKernel(
                ctx->fn_walk,
                n_wgs, 1u, 1u,
                ctx->local_x, 1u, 1u,
                0u, ctx->stream, args, NULL) != hipSuccess ||
            ctx->fn.hipMemcpyDtoHAsync(
                ctx->h_dp_readback, ctx->d_ring, sizeof(kng_hip_output_ring_t), ctx->stream) != hipSuccess ||
            ctx->fn.hipStreamSynchronize(ctx->stream) != hipSuccess) {
            return false;
        }

        double sub_ms = hip_now_ms() - sub_t0;
        if (sub_ms > 29.0 && ctx->max_steps_per_submit > 1u) {
            uint32_t next = (uint32_t)floor((double)sub * 25.0 / sub_ms);
            ctx->max_steps_per_submit = (next < 1u) ? 1u : next;
        } else if (sub_ms > 0.0 && sub_ms < 25.5 &&
                   sub == ctx->max_steps_per_submit && ctx->max_steps_per_submit < 256u) {
            uint32_t next = (sub_ms > 1.0) ? (uint32_t)floor((double)sub * 28.0 / sub_ms) : (sub * 4u);
            if (next <= ctx->max_steps_per_submit) next = ctx->max_steps_per_submit + 1u;
            ctx->max_steps_per_submit = (next > 256u) ? 256u : next;
        }

        const kng_hip_output_ring_t *ring = ctx->h_dp_readback;
        tot.ord_steps    += (uint64_t)ring->ord_steps;
        tot.esc_steps    += (uint64_t)ring->esc_steps;
        tot.brent_steps  += (uint64_t)ring->brent_steps;
        tot.seed_steps   += (uint64_t)ring->seed_steps;
        tot.ovf_respawns += (uint64_t)ring->ovf_respawns;

        uint32_t take_f = ring->dp_count;
        if (take_f > KNG_FULL_DP_RING_CAP) {
            fprintf(stderr, "[hip] WARNING: Full-DP ring overflow (%u > %u) in dispatch!\n",
                    take_f, KNG_FULL_DP_RING_CAP);
            take_f = KNG_FULL_DP_RING_CAP;
        }
        if (take_f > 0u) any_full_dp = true;
        for (uint32_t i = 0u; i < take_f && nf < max_dps; ++i) {
            if (ring->dps[i].is_micro == 0u) {
                if (out_dps) out_dps[nf] = ring->dps[i];
                nf++;
            }
        }

        uint32_t take_m = ring->micro_count;
        if (take_m > KNG_MICRO_DP_RING_CAP) take_m = KNG_MICRO_DP_RING_CAP;
        for (uint32_t i = 0u; i < take_m && nm < max_micro_dps; ++i) {
            const kng_dp_record_t *rec = &ring->dps[KNG_FULL_DP_RING_CAP + i];
            if (rec->is_micro != 0u) {
                if (out_micro_dps) out_micro_dps[nm] = *rec;
                nm++;
            }
        }

        done += sub;
    }

    ctx->batch_base += (uint64_t)steps_per_dispatch;
    tot.slice_ms       = hip_now_ms() - slice_t0;
    tot.dp_count       = nf;
    tot.micro_dp_count = nm;
    if (out_stats) *out_stats = tot;

    if (any_full_dp || tot.ovf_respawns > 0ULL) {
        double sp_ms = 0.0;
        if (!hip_vt_spawn_step(raw, stage, &sp_ms)) return false;
    }
    return true;
}

static void hip_vt_get_layout(
    void *raw,
    uint32_t *out_num_walkers,
    size_t *out_pts_words,
    size_t *out_meta_words
) {
    kng_hip_ctx_t *ctx = (kng_hip_ctx_t *)raw;
    if (!ctx) {
        if (out_num_walkers) *out_num_walkers = 0u;
        if (out_pts_words)   *out_pts_words   = 0u;
        if (out_meta_words)  *out_meta_words  = 0u;
        return;
    }
    if (out_num_walkers) *out_num_walkers = ctx->num_walkers;
    if (out_pts_words)   *out_pts_words   = ctx->pts_words;
    if (out_meta_words)  *out_meta_words  = ctx->meta_words;
}

static const kng_gpu_vtable_t HIP_AMD_VTABLE = {
    .engine_name          = "hip",
    .list_devices         = hip_vt_list_devices,
    .create               = hip_vt_create,
    .destroy              = hip_vt_destroy,
    .upload_state         = hip_vt_upload_state,
    .download_state       = hip_vt_download_state,
    .spawn_step           = hip_vt_spawn_step,
    .walk_slice           = hip_vt_walk_slice,
    .get_layout           = hip_vt_get_layout,
    .download_state_range = hip_vt_download_state_range,
    .upload_state_range   = hip_vt_upload_state_range,
    .mark_range_dead      = hip_vt_mark_range_dead
};

const kng_gpu_vtable_t *kng_hip_amd_backend_vtable(void) {
    return &HIP_AMD_VTABLE;
}
