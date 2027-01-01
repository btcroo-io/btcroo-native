#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "glv6_engine.h"
#include "gpu_backend.h"
#include "p71_engine.h"
#include "protocol.h"
#include "safety_watchdog.h"
#include "supervisor.h"
#include "tui.h"
#include "webui_bridge.h"
#include <ctype.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
static double monotonic_sec(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
}
#else
#  include <time.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <sys/prctl.h>
#  endif
static double monotonic_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#if !defined(_WIN32) && (defined(KNG_ENABLE_CUDA) || defined(P71_ENABLE_CUDA))
__attribute__((constructor(101)))
static void kng_enable_lazy_cuda_module_loading(void) {
    (void)setenv("CUDA_MODULE_LOADING", "LAZY", 0);
}
#endif

/* ============================================================================
 * BTCroo Native GPU Client CLI (Puzzle #140)
 *   - Pluggable GPU backend (`cuda` for NVIDIA sm_61..sm_120, `vulkan` AMD stub)
 *   - Ironclad read-only NVML thermal watchdog + WDDM TDR <= 28ms slice cap
 *   - Streaming atomic local checkpoint every 600s (0 cloud trail bandwidth)
 *   - Verified pool checkpoints (Full 2^40.5 DPs + Native 2^36 Micro-DPs)
 *   - Graceful SIGINT/SIGTERM: finishes <= 28ms slice, saves checkpoint, flushes DPs
 * ============================================================================ */

static volatile sig_atomic_t g_stop_requested = 0;
static volatile int g_bridge_stop = 0;

static void handle_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
    g_bridge_stop = 1;
}

#if defined(_WIN32)
static BOOL WINAPI win_console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop_requested = 1;
        return TRUE;
    }
    return FALSE;
}
#endif

#ifndef KNG_ENABLE_CUDA
static int cuda_stub_list(kng_gpu_device_info_t *out, int max_devs) { (void)out; (void)max_devs; return 0; }
static void *cuda_stub_create(const kng_gpu_init_opts_t *o, const kng_puzzle_config_t *p,
                              const kng_tables_t *t, kng_gpu_device_info_t *d) {
    (void)o; (void)p; (void)t; (void)d;
    fprintf(stderr, "[cuda] This binary was compiled without CUDA (`make cuda` on an NVIDIA host).\n");
    return NULL;
}
static void cuda_stub_destroy(void *c) { (void)c; }
static bool cuda_stub_up(void *c, const uint32_t *a, size_t b, const uint32_t *d, size_t e, uint64_t f) {
    (void)c; (void)a; (void)b; (void)d; (void)e; (void)f; return false;
}
static bool cuda_stub_dn(void *c, uint32_t *a, size_t b, uint32_t *d, size_t e, uint64_t *f) {
    (void)c; (void)a; (void)b; (void)d; (void)e; (void)f; return false;
}
static bool cuda_stub_sp(void *c, uint32_t s, double *m) { (void)c; (void)s; (void)m; return false; }
static bool cuda_stub_wk(void *c, uint32_t s, uint32_t st, kng_dp_record_t *a, size_t b,
                         kng_dp_record_t *d, size_t e, kng_dispatch_stats_t *f) {
    (void)c; (void)s; (void)st; (void)a; (void)b; (void)d; (void)e; (void)f; return false;
}
static void cuda_stub_ly(void *c, uint32_t *n, size_t *p, size_t *m) {
    (void)c; if (n) *n = 0; if (p) *p = 0; if (m) *m = 0;
}
static bool cuda_stub_dn_range(void *c, uint32_t o, uint32_t n, uint32_t *p, uint32_t *m, uint64_t *b) {
    (void)c; (void)o; (void)n; (void)p; (void)m; (void)b; return false;
}
static bool cuda_stub_up_range(void *c, uint32_t o, uint32_t n, const uint32_t *p, const uint32_t *m, uint64_t b) {
    (void)c; (void)o; (void)n; (void)p; (void)m; (void)b; return false;
}
static bool cuda_stub_mark_dead(void *c, uint32_t o, uint32_t n) {
    (void)c; (void)o; (void)n; return false;
}
static const kng_gpu_vtable_t CUDA_DISABLED_VTABLE = {
    "cuda", cuda_stub_list, cuda_stub_create, cuda_stub_destroy,
    cuda_stub_up, cuda_stub_dn, cuda_stub_sp, cuda_stub_wk, cuda_stub_ly,
    cuda_stub_dn_range, cuda_stub_up_range, cuda_stub_mark_dead
};
const kng_gpu_vtable_t *kng_cuda_backend_vtable(void) { return &CUDA_DISABLED_VTABLE; }
int kng_run_wormhole_cuda_bench(uint32_t bench_seconds, int32_t device_index, const char *device_name_substr) {
    (void)bench_seconds; (void)device_index; (void)device_name_substr;
    fprintf(stderr, "[cuda] This binary was compiled without CUDA (`make cuda` on an NVIDIA host); use --cpu.\n");
    return 1;
}
#endif

typedef struct {
    char                    address[128];
    char                    pool_url[256];
    char                    schedule_path[512];
    char                    checkpoint_path[512];
    char                    checkpoint_dir[512];
    char                    receipts_path[512];
    char                    backend_name[32];
    char                    cuda_engine[16];
    char                    device_name[128];
    char                    devices_spec[256];
    int32_t                 device_index;
    kng_safety_profile_id_t profile_id;
    bool                    accept_rig_mode;
    int32_t                 max_temp_c;
    bool                    allow_battery;
    bool                    ignore_fan_zero;
    uint32_t                num_walkers;
    bool                    walkers_explicit;
    bool                    schedule_explicit;
    bool                    checkpoint_explicit;
    bool                    receipts_explicit;
    bool                    reset_checkpoint;
    bool                    no_update_check;
    bool                    seed_explicit;
    uint64_t                rng_seed;
    bool                    supervisor_child;
    uint32_t                ckpt_interval_sec;
    bool                    dry_run;
    bool                    allow_insecure_http;
    bool                    offline_bench;
    uint32_t                bench_seconds;
    bool                    wormhole_bench;
    uint32_t                cpu_threads;
    bool                    selftest;
    bool                    gpu_verify;
    bool                    list_devices;
    bool                    address_explicit;
    bool                    webui_bridge;
    uint16_t                bridge_port;
    bool                    allow_dev_origin;
    char                    webui_url[256];
    bool                    open_browser;
    bool                    force_tui;
    bool                    no_tui;
} cli_opts_t;

static void print_usage(const char *prog) {
    printf(
        "BTCroo Unified Native Solver v%s (Puzzle #140 Kangaroo + Puzzle #71 P2PKH + 256-Bit GLV-6 ECDLP)\n"
        "Usage:\n"
        "  %s [--puzzle 140] [options]          Attack Bitcoin Puzzle #140 (default)\n"
        "  %s --puzzle 71 [p71-options]         Attack Bitcoin Puzzle #71 (see --puzzle 71 --help)\n"
        "  %s glv6 [glv6-options]               Full-Curve 256-Bit Covariant GLV-6 ECDLP (see glv6 --help)\n"
        "\n"
        "Puzzle #140 Options:\n"
        "  --puzzle <140|71|256> Target engine: 140 (Kangaroo) | 71 (P2PKH fan-out) | 256 (GLV-6 ECDLP)\n"
        "  --address <btc>       Mainnet BTC payout address (Bech32/Bech32m/Base58Check)\n"
        "  --profile <name>      Safety profile: eco | balanced (default) | high | rig\n"
        "  --i-accept-rig-mode   Required explicit acknowledgement for 'rig' (95%% / 84C)\n"
        "  --max-temp <C>        Lower thermal hard-pause ceiling (55..84, capped by profile)\n"
        "  --allow-battery       Allow running on laptop battery power\n"
        "  --ignore-fan-zero     Ignore 0-RPM fan fault (for water-cooled/passive GPUs; thermal cap stays active)\n"
        "  --backend <name>      Compute backend: auto (default) | cuda | metal | cpu | vulkan | hip\n"
        "  --cuda-engine <mode>  CUDA kernel engine: auto (default) | asm | cuda (env KNG_CUDA_ENGINE)\n"
        "  --cpu                 Shorthand for --backend cpu (multi-threaded CPU Kangaroo)\n"
        "  --webui-bridge        Run local loopback HTTP/SSE bridge for btcroo.io web console\n"
        "  --bridge-port <port>  Loopback bridge port (default: %u, range 1024..65535)\n"
        "  --allow-dev-origin    Allow http://127.0.0.1:<port> and http://localhost:<port> origins\n"
        "  --webui-url <url>     Pairing web console URL (default: https://btcroo.io)\n"
        "  --open                Open pairing URL in default browser on bridge startup\n"
        "  --threads <T>         CPU worker thread count for --backend cpu / --wormhole-bench\n"
        "  --device <idx>        Single GPU index (default: 0)\n"
        "  --device-name <str>   Select single GPU by substring match (e.g. \"2070\")\n"
        "  --devices <spec>      Multi-GPU supervisor: 'all' or comma-separated indices/names (e.g. '0,1' or '1070,2070')\n"
        "  --list-devices        List detected GPUs and exit\n"
        "  --walkers <N>         Override walker count (0 = GPU optimal default, max %u)\n"
        "  --seed <u64>          Optional RNG seed (decimal or 0x hex; derived per-GPU in --devices mode)\n"
        "  --pool <url>          Pool HTTPS API base URL (default: %s)\n"
        "  --allow-insecure-http Allow http:// ONLY for loopback pools (localhost/127.0.0.1/[::1])\n"
        "  --no-update-check     Disable startup & periodic client version update checks\n"
        "  --schedule <path>     Optional external %s override (built-in by default)\n"
        "  --checkpoint <path>   Local atomic checkpoint path (default: checkpoint.bin, or checkpoint_<pci>.bin on multi-GPU)\n"
        "  --checkpoint-dir <d>  Directory for auto-scoped per-PCI checkpoint & receipts files\n"
        "  --reset-checkpoint    Explicitly discard an incompatible or corrupted existing checkpoint\n"
        "  --ckpt-interval <s>   Periodic checkpoint save interval in sec (default: 600, 0=exit only)\n"
        "  --receipts <path>     Local Ed25519 receipt log (default: receipts.jsonl)\n"
        "  --dry-run             Offline mode (zero network requests, local walk only)\n"
        "  --offline-bench [sec] Run timed offline Puzzle #140 benchmark (default: 15s)\n"
        "  --wormhole-bench [s]  Run SOTA Implicit-y + Two-Layer Kronecker-6 Sign-Oracle GPU/CPU benchmark\n"
        "  --selftest            Run quick host crypto/address/watchdog self-test & exit\n"
        "  --gpu-verify          Verify GPU/CPU walk vs independent host secp256k1 & DP oracle\n"
        "  --tui                 Enable split-screen GPU performance TUI (auto on interactive terminals)\n"
        "  --no-tui              Disable TUI and emit plain scrolling log lines (or set BTCROO_NO_TUI=1)\n"
        "  -V, --version         Print client version and exit\n"
        "  -h, --help            Show this help message (use --puzzle 71 --help or glv6 --help for mode options)\n",
        KNG_NATIVE_CLIENT_VERSION, prog, prog, prog, KNG_BRIDGE_DEFAULT_PORT, KNG_MAX_GPU_WALKERS, KNG_DEFAULT_POOL_URL, KNG_SCHEDULE_FILENAME
    );
}

static bool copy_cli_str(char *dst, size_t dst_cap, const char *src, const char *flag_name) {
    if (!src || !src[0]) {
        fprintf(stderr, "Option %s requires a non-empty value\n", flag_name);
        return false;
    }
    if (strlen(src) >= dst_cap) {
        fprintf(stderr, "Option %s value exceeds %zu bytes\n", flag_name, dst_cap - 1u);
        return false;
    }
    snprintf(dst, dst_cap, "%s", src);
    return true;
}

static bool parse_strict_i32(
    const char *s,
    int32_t min_v,
    int32_t max_v,
    const char *flag_name,
    int32_t *out
) {
    if (!s || !s[0] || (!isdigit((unsigned char)s[0]) && s[0] != '-')) {
        fprintf(stderr, "Invalid integer for %s: \"%s\"\n", flag_name, s ? s : "");
        return false;
    }
    char *endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v < (long)min_v || v > (long)max_v) {
        fprintf(stderr, "Out-of-range/invalid integer for %s: \"%s\" (expected %d..%d)\n",
                flag_name, s, (int)min_v, (int)max_v);
        return false;
    }
    *out = (int32_t)v;
    return true;
}

static bool parse_strict_u32(
    const char *s,
    uint32_t min_v,
    uint32_t max_v,
    const char *flag_name,
    uint32_t *out
) {
    if (!s || !s[0] || !isdigit((unsigned char)s[0])) {
        fprintf(stderr, "Invalid unsigned integer for %s: \"%s\"\n", flag_name, s ? s : "");
        return false;
    }
    char *endp = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v < (unsigned long)min_v || v > (unsigned long)max_v) {
        fprintf(stderr, "Out-of-range/invalid unsigned integer for %s: \"%s\" (expected %u..%u)\n",
                flag_name, s, min_v, max_v);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_strict_u64(const char *s, const char *flag_name, uint64_t *out) {
    if (!s || !s[0] || !isdigit((unsigned char)s[0])) {
        fprintf(stderr, "Invalid unsigned 64-bit integer for %s: \"%s\"\n", flag_name, s ? s : "");
        return false;
    }
    int base = (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
    if (base == 16 && !isxdigit((unsigned char)s[2])) {
        fprintf(stderr, "Invalid hex integer for %s: \"%s\"\n", flag_name, s);
        return false;
    }
    char *endp = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &endp, base);
    if (errno != 0 || !endp || *endp != '\0') {
        fprintf(stderr, "Out-of-range/invalid unsigned 64-bit integer for %s: \"%s\"\n", flag_name, s);
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool parse_args(int argc, char **argv, cli_opts_t *o) {
    memset(o, 0, sizeof(*o));
    snprintf(o->address, sizeof(o->address), "%s", KNG_DEMO_BTC_ADDRESS);
    snprintf(o->pool_url, sizeof(o->pool_url), "%s", KNG_DEFAULT_POOL_URL);
    o->schedule_path[0]  = '\0';
    snprintf(o->checkpoint_path, sizeof(o->checkpoint_path), "checkpoint.bin");
    snprintf(o->receipts_path, sizeof(o->receipts_path), "receipts.jsonl");
    snprintf(o->backend_name, sizeof(o->backend_name), "auto");
    o->device_index      = -1;
    o->profile_id        = KNG_PROFILE_BALANCED;
    o->ckpt_interval_sec = 600u;
    o->bench_seconds     = 15u;
    o->bridge_port       = KNG_BRIDGE_DEFAULT_PORT;
    snprintf(o->webui_url, sizeof(o->webui_url), "https://btcroo.io");

    int start_i = 1;
    if (argc > 1 && (strcmp(argv[1], "p140") == 0 || strcmp(argv[1], "puzzle140") == 0)) {
        start_i = 2;
    }

    for (int i = start_i; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            exit(0);
        } else if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
            printf("btcroo-native v%s\n", KNG_NATIVE_CLIENT_VERSION);
            exit(0);
        } else if (strcmp(arg, "--puzzle") == 0 && i + 1 < argc) {
            uint32_t pnum = 0u;
            if (!parse_strict_u32(argv[++i], 1u, 256u, "--puzzle", &pnum) || pnum != 140u) {
                fprintf(stderr, "Unsupported --puzzle %u in Kangaroo mode (expected 140 or 71)\n", pnum);
                return false;
            }
        } else if (strcmp(arg, "--address") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->address, sizeof(o->address), argv[++i], "--address")) return false;
            o->address_explicit = true;
        } else if (strcmp(arg, "--pool") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->pool_url, sizeof(o->pool_url), argv[++i], "--pool")) return false;
        } else if (strcmp(arg, "--allow-insecure-http") == 0) {
            o->allow_insecure_http = true;
        } else if (strcmp(arg, "--no-update-check") == 0) {
            o->no_update_check = true;
        } else if (strcmp(arg, "--schedule") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->schedule_path, sizeof(o->schedule_path), argv[++i], "--schedule")) return false;
            o->schedule_explicit = true;
        } else if (strcmp(arg, "--checkpoint") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->checkpoint_path, sizeof(o->checkpoint_path), argv[++i], "--checkpoint")) return false;
            o->checkpoint_explicit = true;
        } else if (strcmp(arg, "--checkpoint-dir") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->checkpoint_dir, sizeof(o->checkpoint_dir), argv[++i], "--checkpoint-dir")) return false;
        } else if (strcmp(arg, "--reset-checkpoint") == 0) {
            o->reset_checkpoint = true;
        } else if (strcmp(arg, "--ckpt-interval") == 0 && i + 1 < argc) {
            if (!parse_strict_u32(argv[++i], 0u, 86400u * 30u, "--ckpt-interval", &o->ckpt_interval_sec)) {
                return false;
            }
        } else if (strcmp(arg, "--receipts") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->receipts_path, sizeof(o->receipts_path), argv[++i], "--receipts")) return false;
            o->receipts_explicit = true;
        } else if (strcmp(arg, "--backend") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->backend_name, sizeof(o->backend_name), argv[++i], "--backend")) return false;
            if (strcmp(o->backend_name, "auto") != 0 &&
                strcmp(o->backend_name, "cuda") != 0 &&
                strcmp(o->backend_name, "metal") != 0 &&
                strcmp(o->backend_name, "cpu") != 0 &&
                strcmp(o->backend_name, "vulkan") != 0 &&
                strcmp(o->backend_name, "hip") != 0) {
                fprintf(stderr, "Unknown --backend \"%s\" (expected auto|cuda|metal|cpu|vulkan|hip)\n", o->backend_name);
                return false;
            }
        } else if (strcmp(arg, "--cuda-engine") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->cuda_engine, sizeof(o->cuda_engine), argv[++i], "--cuda-engine")) return false;
            if (strcmp(o->cuda_engine, "auto") != 0 &&
                strcmp(o->cuda_engine, "asm") != 0 &&
                strcmp(o->cuda_engine, "cuda") != 0) {
                fprintf(stderr, "Unknown --cuda-engine \"%s\" (expected auto|asm|cuda)\n", o->cuda_engine);
                return false;
            }
        } else if (strcmp(arg, "--webui-bridge") == 0) {
            o->webui_bridge = true;
        } else if (strcmp(arg, "--bridge-port") == 0 && i + 1 < argc) {
            uint32_t bp = 0u;
            if (!parse_strict_u32(argv[++i], 1024u, 65535u, "--bridge-port", &bp)) return false;
            o->bridge_port = (uint16_t)bp;
        } else if (strcmp(arg, "--allow-dev-origin") == 0) {
            o->allow_dev_origin = true;
        } else if (strcmp(arg, "--webui-url") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->webui_url, sizeof(o->webui_url), argv[++i], "--webui-url")) return false;
            size_t ulen = strlen(o->webui_url);
            while (ulen > 1u && o->webui_url[ulen - 1u] == '/') {
                o->webui_url[--ulen] = '\0';
            }
        } else if (strcmp(arg, "--open") == 0) {
            o->open_browser = true;
        } else if (strcmp(arg, "--cpu") == 0) {
            snprintf(o->backend_name, sizeof(o->backend_name), "cpu");
        } else if (strcmp(arg, "--threads") == 0 && i + 1 < argc) {
            if (!parse_strict_u32(argv[++i], 1u, 256u, "--threads", &o->cpu_threads)) return false;
        } else if (strcmp(arg, "--device") == 0 && i + 1 < argc) {
            if (!parse_strict_i32(argv[++i], 0, 1024, "--device", &o->device_index)) return false;
        } else if (strcmp(arg, "--device-name") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->device_name, sizeof(o->device_name), argv[++i], "--device-name")) return false;
        } else if (strcmp(arg, "--devices") == 0 && i + 1 < argc) {
            if (!copy_cli_str(o->devices_spec, sizeof(o->devices_spec), argv[++i], "--devices")) return false;
        } else if (strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            if (!parse_strict_u64(argv[++i], "--seed", &o->rng_seed)) return false;
            o->seed_explicit = true;
        } else if (strcmp(arg, "--supervisor-child") == 0) {
            o->supervisor_child = true;
        } else if (strcmp(arg, "--profile") == 0 && i + 1 < argc) {
            kng_safety_profile_t p;
            const char *pname = argv[++i];
            if (!kng_safety_profile_by_name(pname, &p)) {
                fprintf(stderr, "Unknown --profile \"%s\" (expected eco|balanced|high|rig)\n", pname);
                return false;
            }
            o->profile_id = p.id;
        } else if (strcmp(arg, "--i-accept-rig-mode") == 0) {
            o->accept_rig_mode = true;
        } else if (strcmp(arg, "--max-temp") == 0 && i + 1 < argc) {
            if (!parse_strict_i32(argv[++i], 55, 84, "--max-temp", &o->max_temp_c)) return false;
        } else if (strcmp(arg, "--allow-battery") == 0) {
            o->allow_battery = true;
        } else if (strcmp(arg, "--ignore-fan-zero") == 0) {
            o->ignore_fan_zero = true;
        } else if (strcmp(arg, "--walkers") == 0 && i + 1 < argc) {
            if (!parse_strict_u32(argv[++i], 0u, KNG_MAX_GPU_WALKERS, "--walkers", &o->num_walkers)) return false;
            o->walkers_explicit = (o->num_walkers > 0u);
        } else if (strcmp(arg, "--dry-run") == 0) {
            o->dry_run = true;
        } else if (strcmp(arg, "--offline-bench") == 0) {
            o->offline_bench = true;
            o->dry_run = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!parse_strict_u32(argv[++i], 1u, 86400u, "--offline-bench", &o->bench_seconds)) {
                    return false;
                }
            }
        } else if (strcmp(arg, "--wormhole-bench") == 0) {
            o->wormhole_bench = true;
            o->dry_run = true;
            o->bench_seconds = 5u;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!parse_strict_u32(argv[++i], 1u, 86400u, "--wormhole-bench", &o->bench_seconds)) {
                    return false;
                }
            }
        } else if (strcmp(arg, "--selftest") == 0) {
            o->selftest = true;
        } else if (strcmp(arg, "--gpu-verify") == 0) {
            o->gpu_verify = true;
            o->dry_run = true;
        } else if (strcmp(arg, "--list-devices") == 0) {
            o->list_devices = true;
        } else if (strcmp(arg, "--tui") == 0) {
            o->force_tui = true;
            o->no_tui = false;
        } else if (strcmp(arg, "--no-tui") == 0) {
            o->no_tui = true;
            o->force_tui = false;
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", arg);
            return false;
        }
    }

    if (o->webui_bridge) {
        bool is_https = (strncmp(o->webui_url, "https://", 8u) == 0);
        bool is_dev_ip = (strncmp(o->webui_url, "http://127.0.0.1", 16u) == 0) &&
            (o->webui_url[16] == '\0' || o->webui_url[16] == ':' || o->webui_url[16] == '/');
        bool is_dev_lh = (strncmp(o->webui_url, "http://localhost", 16u) == 0) &&
            (o->webui_url[16] == '\0' || o->webui_url[16] == ':' || o->webui_url[16] == '/');
        bool is_dev_http = o->allow_dev_origin && (is_dev_ip || is_dev_lh);
        if (!is_https && !is_dev_http) {
            fprintf(stderr,
                    "Invalid --webui-url \"%s\": must use https:// (or http://127.0.0.1 / http://localhost with --allow-dev-origin)\n",
                    o->webui_url);
            return false;
        }
    }

    if (o->devices_spec[0]) {
        if (o->device_index >= 0 || o->device_name[0] || o->selftest ||
            o->list_devices || o->supervisor_child) {
            fprintf(stderr,
                    "Option --devices cannot be combined with --device, --device-name, "
                    "--selftest, --list-devices, or --supervisor-child.\n");
            return false;
        }
    }

    {
        kng_pool_client_t tmp_pool;
        if (!kng_pool_init_with_opts(&tmp_pool, o->pool_url, o->address, o->backend_name,
                                     o->receipts_path, o->dry_run, o->allow_insecure_http)) {
            fprintf(stderr,
                    "Invalid --pool URL \"%s\": must use https:// (or http:// on loopback only with --allow-insecure-http)\n",
                    o->pool_url);
            return false;
        }
    }
    return true;
}

static int run_quick_selftest(void) {
    printf("[selftest] Verifying BTC address validator, secp256k1 species, LUT, and safety watchdog...\n");
    if (!kng_btc_address_valid(KNG_DEMO_BTC_ADDRESS) ||
        !kng_btc_address_valid(KNG_PUZZLE_ADDR) ||
        kng_btc_address_valid("bc1q5l2ur80xdry7774esfmp5vwswx7z2qsaulnhpz")) {
        fprintf(stderr, "[selftest] FAIL: BTC address checksum self-test failed!\n");
        return 1;
    }

    kng_puzzle_config_t puzzle;
    kng_puzzle_default_140(&puzzle);
    kng_tables_t tables;
    if (!kng_build_tables(&tables, &puzzle, NULL, 0)) {
        fprintf(stderr, "[selftest] FAIL: LUT build failed!\n");
        return 1;
    }
    char q0x[65];
    kng_fe_to_hex(q0x, &tables.species_pts[1].x);
    printf("[selftest] OK: Q0.x = %.16s... | LUT words=%zu | sched words=%zu\n",
           q0x, tables.lut_word_count, tables.sched_word_count);
    kng_free_tables(&tables);

    kng_watchdog_t wd;
    if (kng_watchdog_init(&wd, KNG_PROFILE_RIG, false, 0, false, NULL, -1)) {
        fprintf(stderr, "[selftest] FAIL: rig profile should fail without --i-accept-rig-mode!\n");
        return 1;
    }
    if (!kng_watchdog_init(&wd, KNG_PROFILE_BALANCED, false, 0, false, NULL, -1)) {
        fprintf(stderr, "[selftest] FAIL: balanced watchdog init failed!\n");
        return 1;
    }
    kng_telemetry_t hot = { true, true, true, false, false, 83, 60, 0, 0, false };
    if (kng_watchdog_step(&wd, &hot, 1000ULL) != KNG_WD_PAUSE_THERMAL) {
        fprintf(stderr, "[selftest] FAIL: 83C did not trigger thermal pause!\n");
        kng_watchdog_shutdown(&wd);
        return 1;
    }
    kng_watchdog_shutdown(&wd);
    printf("[selftest] ALL CHECKS PASSED.\n");
    return 0;
}

/* ==================== Independent Host GPU-vs-CPU Exactness Oracle ==================== */

typedef struct {
    kng_fe256_t wx, wy;
    kng_s192_t  s0;
    kng_u128_t  dl;
    uint32_t    flags;
    uint32_t    r0, r1, r2, r3, r4, r5, r6, r7, r8;
} verify_walker_t;

static void verify_load_walker(
    verify_walker_t *w,
    const uint32_t *pts,
    const uint32_t *meta,
    uint32_t stride,
    uint32_t idx
) {
    for (int i = 0; i < 4; ++i) {
        w->wx.d[i]     = pts[((size_t)(KNG_PTS_WX + 0u) * stride + idx) * 4u + (size_t)i];
        w->wx.d[i + 4] = pts[((size_t)(KNG_PTS_WX + 1u) * stride + idx) * 4u + (size_t)i];
        w->wy.d[i]     = pts[((size_t)(KNG_PTS_WY + 0u) * stride + idx) * 4u + (size_t)i];
        w->wy.d[i + 4] = pts[((size_t)(KNG_PTS_WY + 1u) * stride + idx) * 4u + (size_t)i];
    }
    for (int i = 0; i < 6; ++i) w->s0.w[i] = meta[(size_t)(KNG_META_S0_0 + (uint32_t)i) * stride + idx];
    for (int i = 0; i < 4; ++i) w->dl.w[i] = meta[(size_t)(KNG_META_DL0 + (uint32_t)i) * stride + idx];
    w->flags = meta[(size_t)KNG_META_FLAGS  * stride + idx];
    w->r0    = meta[(size_t)KNG_META_RARE_0 * stride + idx];
    w->r1    = meta[(size_t)KNG_META_RARE_1 * stride + idx];
    w->r2    = meta[(size_t)KNG_META_RARE_2 * stride + idx];
    w->r3    = meta[(size_t)KNG_META_RARE_3 * stride + idx];
    w->r4    = meta[(size_t)KNG_META_RARE_4 * stride + idx];
    w->r5    = meta[(size_t)KNG_META_RARE_5 * stride + idx];
    w->r6    = meta[(size_t)KNG_META_RARE_6 * stride + idx];
    w->r7    = meta[(size_t)KNG_META_RARE_7 * stride + idx];
    w->r8    = meta[(size_t)KNG_META_RARE_8 * stride + idx];
}

static bool verify_cpu_step_one(
    verify_walker_t *w,
    const uint32_t *lut,
    uint64_t batch_idx,
    kng_fe256_t *out_dp_x
) {
    const bool do_rare = ((batch_idx & 15ULL) == 0ULL);
    kng_wh_ref_step_one(
        &w->wx, &w->wy, &w->dl, &w->flags,
        &w->r0, &w->r1, &w->r2, &w->r3, &w->r4, &w->r5, &w->r6, &w->r7, &w->r8,
        lut, do_rare, 0ULL, out_dp_x, NULL, NULL);
    return true;
}

static void verify_set_thresh_from_prob(double p, uint32_t *out_hi, uint32_t *out_lo) {
    if (p < 0.0) p = 0.0;
    if (p > 0.5) p = 0.5;
    double scaled_hi = p * 4294967296.0;
    uint32_t hi = (uint32_t)scaled_hi;
    double rem = scaled_hi - (double)hi;
    uint32_t lo = (uint32_t)(rem * 4294967296.0);
    if (hi == 0u && lo == 0u) lo = 1u;
    *out_hi = hi;
    *out_lo = lo;
}

static void verify_configure_dp_thresholds(
    kng_puzzle_config_t *dp_puz,
    uint32_t dp_nw,
    uint32_t dp_steps
) {
    double n_steps = (double)dp_nw * (double)dp_steps;
    if (n_steps < 1.0) n_steps = 1.0;
    /* Target ~48 Full DPs/slice (< KNG_FULL_DP_RING_CAP=128) and ~144 net Micro-DPs/slice (< 384) */
    double p_full  = 48.0 / n_steps;
    double p_micro = 192.0 / n_steps; /* disjoint from Full DP -> ~144 net Micro-DPs/slice */
    if (p_full > 0.05) p_full = 0.05;
    if (p_micro > 0.20) p_micro = 0.20;
    verify_set_thresh_from_prob(p_full, &dp_puz->dp_thresh_hi, &dp_puz->dp_thresh_lo);
    verify_set_thresh_from_prob(p_micro, &dp_puz->micro_dp_hi, &dp_puz->micro_dp_lo);
}

static int run_gpu_verify(const cli_opts_t *opts, const kng_gpu_vtable_t *vt) {
    printf("[gpu-verify] Starting independent GPU-vs-Host exactness & DP oracle...\n");
    kng_puzzle_config_t puzzle;
    kng_puzzle_default_140(&puzzle);

    kng_tables_t tables;
    if (opts->schedule_explicit) {
        FILE *sfp = fopen(opts->schedule_path, "rb");
        if (!sfp) {
            fprintf(stderr, "[gpu-verify] FAIL: explicit --schedule \"%s\" cannot be opened.\n", opts->schedule_path);
            return 1;
        }
        fclose(sfp);
    }
    if (!kng_build_tables_from_file(&tables, &puzzle, opts->schedule_explicit ? opts->schedule_path : NULL)) {
        fprintf(stderr, "[gpu-verify] FAIL: table build failed.\n");
        return 1;
    }

    kng_gpu_init_opts_t gopts;
    memset(&gopts, 0, sizeof(gopts));
    gopts.device_index       = opts->device_index;
    gopts.device_name_substr = opts->device_name[0] ? opts->device_name : NULL;
    gopts.num_walkers        = opts->num_walkers;
    gopts.rng_seed           = 0x1337beefcafebabeULL;
    gopts.enable_micro_dp    = true;

    kng_gpu_device_info_t dev_info;
    memset(&dev_info, 0, sizeof(dev_info));
    void *ctx = vt->create(&gopts, &puzzle, &tables, &dev_info);
    if (!ctx) {
        fprintf(stderr, "[gpu-verify] FAIL: GPU context creation failed.\n");
        kng_free_tables(&tables);
        return 1;
    }

    uint32_t nw = 0;
    size_t pts_words = 0, meta_words = 0;
    vt->get_layout(ctx, &nw, &pts_words, &meta_words);
    printf("[gpu-verify] GPU [%d] %s | nw=%u\n", dev_info.device_index, dev_info.name, nw);

    double spawn_ms = 0.0;
    if (!vt->spawn_step(ctx, 0u, &spawn_ms)) {
        fprintf(stderr, "[gpu-verify] FAIL: spawn_step failed.\n");
        vt->destroy(ctx);
        kng_free_tables(&tables);
        return 1;
    }

    uint32_t *pts0  = (uint32_t *)malloc(pts_words * sizeof(uint32_t));
    uint32_t *meta0 = (uint32_t *)malloc(meta_words * sizeof(uint32_t));
    uint32_t *pts1  = (uint32_t *)malloc(pts_words * sizeof(uint32_t));
    uint32_t *meta1 = (uint32_t *)malloc(meta_words * sizeof(uint32_t));
    uint64_t bb0 = 0, bb1 = 0;
    if (!pts0 || !meta0 || !pts1 || !meta1 ||
        !vt->download_state(ctx, pts0, pts_words, meta0, meta_words, &bb0)) {
        fprintf(stderr, "[gpu-verify] FAIL: initial state download failed.\n");
        free(pts0); free(meta0); free(pts1); free(meta1);
        vt->destroy(ctx);
        kng_free_tables(&tables);
        return 1;
    }

    /* Run 4 non-power-of-2 slices (7 + 10 + 15 + 32 = 64 steps) with a mid-walk
     * checkpoint download_state -> upload_state round-trip at step 7 (non-zero jlog_phase=7) */
    static const uint32_t SLICE_PLAN[4] = { 7u, 10u, 15u, 32u };
    kng_dp_record_t slice_dps[KNG_MAX_DPS_PER_DISPATCH];
    kng_dp_record_t slice_micro[KNG_MAX_DPS_PER_DISPATCH];
    for (int s = 0; s < 4; ++s) {
        kng_dispatch_stats_t st;
        memset(&st, 0, sizeof(st));
        if (!vt->walk_slice(ctx, SLICE_PLAN[s], 0u, slice_dps, KNG_MAX_DPS_PER_DISPATCH,
                            slice_micro, KNG_MAX_DPS_PER_DISPATCH, &st)) {
            fprintf(stderr, "[gpu-verify] FAIL: walk_slice %d failed.\n", s);
            free(pts0); free(meta0); free(pts1); free(meta1);
            vt->destroy(ctx);
            kng_free_tables(&tables);
            return 1;
        }
        uint64_t got_steps = st.ord_steps + st.esc_steps + st.brent_steps;
        if (got_steps == 0ULL) {
            fprintf(stderr, "[gpu-verify] FAIL: walk_slice %d reported 0 steps.\n", s);
            free(pts0); free(meta0); free(pts1); free(meta1);
            vt->destroy(ctx);
            kng_free_tables(&tables);
            return 1;
        }
        if (s == 0) {
            uint64_t bb_mid = 0ULL;
            if (!vt->download_state(ctx, pts1, pts_words, meta1, meta_words, &bb_mid) ||
                bb_mid != 7ULL) {
                fprintf(stderr, "[gpu-verify] FAIL: mid-walk download failed or batch_base=%llu != 7.\n",
                        (unsigned long long)bb_mid);
                free(pts0); free(meta0); free(pts1); free(meta1);
                vt->destroy(ctx);
                kng_free_tables(&tables);
                return 1;
            }
            if (!vt->upload_state(ctx, pts1, pts_words, meta1, meta_words, bb_mid)) {
                fprintf(stderr, "[gpu-verify] FAIL: mid-walk upload round-trip failed at step 7.\n");
                free(pts0); free(meta0); free(pts1); free(meta1);
                vt->destroy(ctx);
                kng_free_tables(&tables);
                return 1;
            }
            printf("[gpu-verify] Mid-walk checkpoint round-trip OK at step 7 (batch_base=%llu, jlog_phase=%llu)\n",
                   (unsigned long long)bb_mid, (unsigned long long)(bb_mid & 15ULL));
        }
    }

    if (!vt->download_state(ctx, pts1, pts_words, meta1, meta_words, &bb1) || bb1 != 64ULL) {
        fprintf(stderr, "[gpu-verify] FAIL: final download failed or batch_base=%llu != 64.\n",
                (unsigned long long)bb1);
        free(pts0); free(meta0); free(pts1); free(meta1);
        vt->destroy(ctx);
        kng_free_tables(&tables);
        return 1;
    }

    /* Check A: 256 sampled walkers across all blocks & batch indices satisfy Wormhole V2 curve invariant */
    int inv_checked = 0, inv_failed = 0;
    for (uint32_t k = 0; k < 256u; ++k) {
        uint32_t idx = (k == 0u) ? 0u
                     : (k == 255u) ? (nw - 1u)
                     : (uint32_t)(((uint64_t)k * 2654435761ULL) % (uint64_t)nw);
        verify_walker_t w1;
        verify_load_walker(&w1, pts1, meta1, nw, idx);
        if (kng_flag_mode(w1.flags) == KNG_MODE_DEAD) continue;
        inv_checked++;

        bool ok = kng_verify_wh_state_invariant(
            tables.lut_words, tables.species_pts,
            &w1.wx, &w1.wy, &w1.s0, &w1.dl, w1.flags, tables.meta.L);
        if (!ok) {
            fprintf(stderr, "[gpu-verify] FAIL: Wormhole V2 curve invariant violated at walker idx=%u\n", idx);
            inv_failed++;
            if (inv_failed >= 5) break;
        }
    }

    /* Check B: 32 walkers bit-exact step-by-step parity (wx, wlam, dl, flags, AND w_rare r0..r8)
     * across the step-7 mid-walk checkpoint round-trip vs independent host CPU reference */
    int parity_checked = 0, parity_failed = 0;
    for (uint32_t k = 0; k < 32u; ++k) {
        uint32_t idx = (k == 0u) ? 0u
                     : (k == 31u) ? (nw - 1u)
                     : (uint32_t)(((uint64_t)k * 1000003ULL + 17ULL) % (uint64_t)nw);
        verify_walker_t w0, w1;
        verify_load_walker(&w0, pts0, meta0, nw, idx);
        verify_load_walker(&w1, pts1, meta1, nw, idx);
        if (kng_flag_mode(w0.flags) == KNG_MODE_DEAD || kng_flag_mode(w1.flags) == KNG_MODE_DEAD) continue;

        /* Skip rare walker if it hit a DP during 64 steps (re-spawned) */
        bool hit_dp = false;
        for (uint64_t step = 0; step < 64ULL; ++step) {
            kng_fe256_t dp_x;
            verify_cpu_step_one(&w0, tables.lut_words, bb0 + step, &dp_x);
            if (kng_is_thresh_hit(&dp_x, puzzle.dp_thresh_hi, puzzle.dp_thresh_lo)) {
                hit_dp = true;
                break;
            }
        }
        if (hit_dp) continue;
        parity_checked++;

        bool rare_match = (w0.r0 == w1.r0) && (w0.r1 == w1.r1) && (w0.r2 == w1.r2)
                       && (w0.r3 == w1.r3) && (w0.r4 == w1.r4) && (w0.r5 == w1.r5)
                       && (w0.r6 == w1.r6) && (w0.r7 == w1.r7) && (w0.r8 == w1.r8);
        bool match = kng_fe_eq(&w0.wx, &w1.wx)
                  && kng_fe_eq(&w0.wy, &w1.wy)
                  && (memcmp(w0.dl.w, w1.dl.w, 16) == 0)
                  && (w0.flags == w1.flags)
                  && rare_match;
        if (!match) {
            char gx[65], cx[65];
            kng_fe_to_hex(gx, &w1.wx);
            kng_fe_to_hex(cx, &w0.wx);
            fprintf(stderr,
                    "[gpu-verify] FAIL: bit-parity mismatch at idx=%u\n"
                    "  GPU wx=%s flags=0x%08x dl=%08x:%08x:%08x:%08x\n"
                    "      rare=%08x:%08x:%08x:%08x:%08x:%08x:%08x:%08x:%08x\n"
                    "  CPU wx=%s flags=0x%08x dl=%08x:%08x:%08x:%08x\n"
                    "      rare=%08x:%08x:%08x:%08x:%08x:%08x:%08x:%08x:%08x\n",
                    idx,
                    gx, w1.flags, w1.dl.w[3], w1.dl.w[2], w1.dl.w[1], w1.dl.w[0],
                    w1.r0, w1.r1, w1.r2, w1.r3, w1.r4, w1.r5, w1.r6, w1.r7, w1.r8,
                    cx, w0.flags, w0.dl.w[3], w0.dl.w[2], w0.dl.w[1], w0.dl.w[0],
                    w0.r0, w0.r1, w0.r2, w0.r3, w0.r4, w0.r5, w0.r6, w0.r7, w0.r8);
            parity_failed++;
            if (parity_failed >= 5) break;
        }
    }

    free(pts0); free(meta0); free(pts1); free(meta1);
    vt->destroy(ctx);

    if (inv_failed > 0 || parity_failed > 0 || inv_checked < 200 || parity_checked < 24) {
        fprintf(stderr, "[gpu-verify] FAIL: inv=%d/%d bad, parity=%d/%d bad\n",
                inv_failed, inv_checked, parity_failed, parity_checked);
        kng_free_tables(&tables);
        return 1;
    }

    /* Check C: High-density GPU DP + Micro-DP + Respawn Exactness Test.
     * Scale DP thresholds to the actual rounded-up walker count so large-SM GPUs
     * (e.g. RTX 4090/5090) never spuriously overflow the 128/384 DP output rings. */
    const uint32_t dp_steps = 3u;
    uint32_t sm_c = (dev_info.sm_count > 0u) ? dev_info.sm_count : 1u;
    uint32_t bt_c = (dev_info.block_threads > 0u) ? dev_info.block_threads : 512u;
    uint64_t dp_nw_req64 = (uint64_t)sm_c * (uint64_t)bt_c * 4ULL;
    if (dp_nw_req64 < 16384ULL) dp_nw_req64 = 16384ULL;
    if (dp_nw_req64 > (uint64_t)KNG_MAX_GPU_WALKERS) dp_nw_req64 = (uint64_t)KNG_MAX_GPU_WALKERS;
    uint32_t dp_nw_req = (uint32_t)dp_nw_req64;

    kng_puzzle_config_t dp_puz = puzzle;
    verify_configure_dp_thresholds(&dp_puz, dp_nw_req, dp_steps);

    kng_gpu_init_opts_t dp_opts = gopts;
    dp_opts.num_walkers = dp_nw_req;
    dp_opts.rng_seed    = 0xdeadbeef01234567ULL;

    void *dp_ctx = vt->create(&dp_opts, &dp_puz, &tables, NULL);
    if (!dp_ctx) {
        fprintf(stderr, "[gpu-verify] FAIL: DP-test context creation failed.\n");
        kng_free_tables(&tables);
        return 1;
    }
    uint32_t actual_dp_nw = 0u;
    vt->get_layout(dp_ctx, &actual_dp_nw, NULL, NULL);
    if (actual_dp_nw > 0u &&
        (actual_dp_nw > dp_nw_req * 2u || actual_dp_nw * 2u < dp_nw_req)) {
        vt->destroy(dp_ctx);
        verify_configure_dp_thresholds(&dp_puz, actual_dp_nw, dp_steps);
        dp_opts.num_walkers = actual_dp_nw;
        dp_ctx = vt->create(&dp_opts, &dp_puz, &tables, NULL);
        if (!dp_ctx) {
            fprintf(stderr, "[gpu-verify] FAIL: DP-test resized context creation failed.\n");
            kng_free_tables(&tables);
            return 1;
        }
    }
    if (!vt->spawn_step(dp_ctx, 0u, &spawn_ms)) {
        fprintf(stderr, "[gpu-verify] FAIL: DP-test spawn failed.\n");
        vt->destroy(dp_ctx);
        kng_free_tables(&tables);
        return 1;
    }

    size_t total_full_dp = 0, total_micro_dp = 0, dp_bad = 0;
    for (int r = 0; r < 2; ++r) {
        kng_dispatch_stats_t st;
        memset(&st, 0, sizeof(st));
        if (!vt->walk_slice(dp_ctx, dp_steps, 0u, slice_dps, KNG_MAX_DPS_PER_DISPATCH,
                            slice_micro, KNG_MAX_DPS_PER_DISPATCH, &st)) {
            fprintf(stderr, "[gpu-verify] FAIL: DP-test walk_slice failed.\n");
            vt->destroy(dp_ctx);
            kng_free_tables(&tables);
            return 1;
        }
        for (size_t i = 0; i < st.dp_count; ++i) {
            total_full_dp++;
            if (!kng_is_thresh_hit(&slice_dps[i].x, dp_puz.dp_thresh_hi, dp_puz.dp_thresh_lo) ||
                !kng_verify_dp_invariant(tables.species_pts, &slice_dps[i].x, &slice_dps[i].s, slice_dps[i].a_cur)) {
                dp_bad++;
            }
        }
        for (size_t i = 0; i < st.micro_dp_count; ++i) {
            total_micro_dp++;
            if (!kng_is_thresh_hit(&slice_micro[i].x, dp_puz.micro_dp_hi, dp_puz.micro_dp_lo) ||
                !kng_verify_dp_invariant(tables.species_pts, &slice_micro[i].x, &slice_micro[i].s, slice_micro[i].a_cur)) {
                dp_bad++;
            }
        }
    }
    vt->destroy(dp_ctx);
    kng_free_tables(&tables);

    if (dp_bad > 0 || total_full_dp < 16 || total_micro_dp < 16) {
        fprintf(stderr, "[gpu-verify] FAIL: DP check bad=%zu full=%zu micro=%zu (nw=%u)\n",
                dp_bad, total_full_dp, total_micro_dp, actual_dp_nw);
        return 1;
    }

    printf("[gpu-verify] PASS: %d/%d curve invariants | %d/%d bit-exact 64-step parity (incl. w_rare + step-7 ckpt round-trip) | %zu Full DPs + %zu Micro-DPs 100%% exact!\n",
           inv_checked, inv_checked, parity_checked, parity_checked, total_full_dp, total_micro_dp);
    return 0;
}

static void interruptible_sleep(uint32_t ms) {
    uint32_t rem = ms;
    while (rem > 0u && !g_stop_requested) {
        uint32_t chunk = (rem > 100u) ? 100u : rem;
        kng_sleep_ms(chunk);
        rem -= chunk;
    }
}

typedef struct {
    kng_dp_record_t items[KNG_MAX_PENDING_DPS];
    size_t          count;
} dp_stage_queue_t;

static void queue_push(dp_stage_queue_t *q, const kng_dp_record_t *recs, size_t n, const char *label) {
    size_t dropped = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (q->count < KNG_MAX_PENDING_DPS) {
            q->items[q->count++] = recs[i];
        } else {
            dropped++;
        }
    }
    if (dropped > 0u && label) {
        fprintf(stderr, "[pool] WARNING: %s stage queue full (%u); %zu record(s) dropped.\n",
                label, (unsigned int)KNG_MAX_PENDING_DPS, dropped);
    }
}

static void queue_drop_front(dp_stage_queue_t *q, size_t n) {
    if (n >= q->count) {
        q->count = 0;
        return;
    }
    memmove(q->items, q->items + n, (q->count - n) * sizeof(kng_dp_record_t));
    q->count -= n;
}

static void queue_drop_masked(dp_stage_queue_t *q, size_t prefix_len, uint64_t mask) {
    if (!q || q->count == 0u || prefix_len == 0u || mask == 0ULL) return;
    if (prefix_len > q->count) prefix_len = q->count;
    if (prefix_len > 64u) prefix_len = 64u;
    size_t write_idx = 0u;
    for (size_t i = 0; i < prefix_len; ++i) {
        if ((mask & (1ULL << i)) == 0ULL) {
            q->items[write_idx++] = q->items[i];
        }
    }
    size_t tail = q->count - prefix_len;
    if (tail > 0u && write_idx < prefix_len) {
        memmove(&q->items[write_idx], &q->items[prefix_len], tail * sizeof(kng_dp_record_t));
    }
    q->count = write_idx + tail;
}

static bool file_exists(const char *path) {
    if (!path || !path[0]) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    fclose(fp);
    return true;
}

static bool str_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *h = haystack; *h; ++h) {
        size_t i = 0u;
        while (i < nlen && h[i] &&
               tolower((unsigned char)h[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

static void resolve_default_checkpoint_path(
    const cli_opts_t *opts,
    const kng_gpu_vtable_t *vt,
    char *out_path,
    size_t out_cap
) {
    if (opts->checkpoint_explicit || opts->offline_bench) {
        snprintf(out_path, out_cap, "%s", opts->checkpoint_path);
        return;
    }

    const char *base_dir = opts->checkpoint_dir[0] ? opts->checkpoint_dir : NULL;
    char default_single[512];
    if (base_dir) {
        size_t dlen = strlen(base_dir);
        while (dlen > 1u && (base_dir[dlen - 1u] == '/' || base_dir[dlen - 1u] == '\\')) --dlen;
        bool has_sep = (base_dir[dlen - 1u] == '/' || base_dir[dlen - 1u] == '\\');
        int dn = snprintf(default_single, sizeof(default_single), "%.*s%scheckpoint.bin",
                          (int)dlen, base_dir, has_sep ? "" : "/");
        if (dn < 0 || (size_t)dn >= sizeof(default_single)) {
            snprintf(default_single, sizeof(default_single), "%s", opts->checkpoint_path);
        }
    } else {
        snprintf(default_single, sizeof(default_single), "%s", opts->checkpoint_path);
    }
    snprintf(out_path, out_cap, "%s", default_single);

    kng_gpu_device_info_t devs[16];
    int n_devs = vt->list_devices(devs, 16);
    if (n_devs <= 1) return;

    const kng_gpu_device_info_t *target = NULL;
    if (opts->device_index >= 0) {
        for (int i = 0; i < n_devs; ++i) {
            if (devs[i].device_index == opts->device_index) {
                target = &devs[i];
                break;
            }
        }
    } else if (opts->device_name[0]) {
        for (int i = 0; i < n_devs; ++i) {
            if (str_contains_ci(devs[i].name, opts->device_name)) {
                target = &devs[i];
                break;
            }
        }
    } else {
        target = &devs[0];
    }
    if (!target) return;

    bool explicit_gpu_select = (opts->device_index >= 0) || (opts->device_name[0] != '\0');
    if (explicit_gpu_select || !file_exists(default_single)) {
        if (kng_sup_derive_per_gpu_path(out_path, out_cap, base_dir, NULL,
                                        "checkpoint", ".bin",
                                        target->pci_bus_id, target->device_index)) {
            printf("[ckpt] Multi-GPU host (%d GPUs): auto-scoped checkpoint to %s\n",
                   n_devs, out_path);
        }
    }
}

typedef struct {
    const kng_gpu_vtable_t *vt;
    void                   *gpu_ctx;
    uint64_t                batch_base;
} ckpt_stream_ctx_t;

static bool ckpt_read_chunk_cb(
    void *user,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_buf,
    uint32_t *meta_buf
) {
    ckpt_stream_ctx_t *s = (ckpt_stream_ctx_t *)user;
    return s->vt->download_state_range(
        s->gpu_ctx, walker_offset, walker_count, pts_buf, meta_buf, &s->batch_base);
}

static bool ckpt_write_chunk_cb(
    void *user,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_buf,
    uint32_t *meta_buf
) {
    ckpt_stream_ctx_t *s = (ckpt_stream_ctx_t *)user;
    return s->vt->upload_state_range(
        s->gpu_ctx, walker_offset, walker_count, pts_buf, meta_buf, s->batch_base);
}

static bool save_checkpoint_streaming(
    const kng_gpu_vtable_t *vt,
    void *gpu_ctx,
    const char *path,
    kng_checkpoint_meta_t *ckpt_meta,
    size_t pts_words,
    size_t meta_words
) {
    if (vt->download_state_range) {
        ckpt_stream_ctx_t sctx = { vt, gpu_ctx, ckpt_meta->batch_base };
        return kng_checkpoint_save_streamed(path, ckpt_meta, ckpt_read_chunk_cb, &sctx);
    }
    uint32_t *tmp_pts  = (uint32_t *)malloc(pts_words * sizeof(uint32_t));
    uint32_t *tmp_meta = (uint32_t *)malloc(meta_words * sizeof(uint32_t));
    bool ok = false;
    if (tmp_pts && tmp_meta &&
        vt->download_state(gpu_ctx, tmp_pts, pts_words, tmp_meta, meta_words, &ckpt_meta->batch_base)) {
        ok = kng_checkpoint_save(path, ckpt_meta, tmp_pts, pts_words, tmp_meta, meta_words);
    }
    free(tmp_pts);
    free(tmp_meta);
    return ok;
}

static void emit_sup_metric(
    const char *sup_token,
    double gops,
    uint64_t total_steps,
    uint64_t session_steps,
    uint64_t full_dps,
    uint64_t micro_dps,
    const kng_telemetry_t *tel,
    double vram_mib,
    double duty_pct,
    double slice_ms,
    const char *state
) {
    int32_t temp = (tel && tel->temp_supported) ? tel->temp_c : -1;
    int32_t fan  = (tel && tel->fan_supported) ? tel->fan_pct : -1;
    double  pwr  = (tel && tel->power_supported) ? ((double)tel->power_mw / 1000.0) : -1.0;
    if (sup_token && sup_token[0]) {
        printf("[sup-metric:%s] gops=%.4f steps=%llu session_steps=%llu full_dp=%llu micro_dp=%llu "
               "temp=%d fan=%d power=%.1f vram_mib=%.0f duty=%.0f slice=%.1f state=%s\n",
               sup_token,
               gops,
               (unsigned long long)total_steps,
               (unsigned long long)session_steps,
               (unsigned long long)full_dps,
               (unsigned long long)micro_dps,
               (int)temp, (int)fan, pwr, vram_mib, duty_pct, slice_ms,
               state ? state : "running");
    } else {
        printf("[sup-metric] gops=%.4f steps=%llu session_steps=%llu full_dp=%llu micro_dp=%llu "
               "temp=%d fan=%d power=%.1f vram_mib=%.0f duty=%.0f slice=%.1f state=%s\n",
               gops,
               (unsigned long long)total_steps,
               (unsigned long long)session_steps,
               (unsigned long long)full_dps,
               (unsigned long long)micro_dps,
               (int)temp, (int)fan, pwr, vram_mib, duty_pct, slice_ms,
               state ? state : "running");
    }
    fflush(stdout);
}

static void main_build_tui_snapshot(
    const cli_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_gpu_vtable_t *vt,
    const kng_gpu_device_info_t *dev_info,
    const kng_watchdog_t *wd,
    const char *owner_norm,
    uint32_t num_walkers,
    double gops,
    double slice_ms,
    uint64_t total_steps,
    uint64_t total_dps,
    uint64_t total_udps,
    const char *gpu_state,
    kng_tui_snapshot_t *out
) {
    memset(out, 0, sizeof(*out));
    snprintf(out->version, sizeof(out->version), "%s", KNG_NATIVE_CLIENT_VERSION);
    snprintf(out->puzzle_label, sizeof(out->puzzle_label), "Puzzle #140 (%.48s)", puzzle->epoch);

    const char *eng = (vt && vt->engine_name && vt->engine_name[0]) ? vt->engine_name : "gpu";
    for (size_t i = 0u; eng[i] && i + 1u < sizeof(out->backend); ++i) {
        out->backend[i] = (char)toupper((unsigned char)eng[i]);
    }
    snprintf(out->pool_endpoint, sizeof(out->pool_endpoint), "%.127s",
             opts->dry_run ? "DRY-RUN" : opts->pool_url);
    snprintf(out->payout_addr, sizeof(out->payout_addr), "%s", owner_norm);
    out->is_demo_addr = (strcmp(owner_norm, KNG_DEMO_BTC_ADDRESS) == 0);
    snprintf(out->profile_label, sizeof(out->profile_label), "%s (%.0f%%)",
             wd->profile.name, wd->profile.max_duty * 100.0);

    out->gpu_count       = 1u;
    out->total_gops      = gops;
    out->total_steps     = total_steps;
    out->total_full_dps  = total_dps;
    out->total_micro_dps = total_udps;

    kng_tui_gpu_row_t *g = &out->gpus[0];
    g->id        = dev_info->device_index;
    snprintf(g->name, sizeof(g->name), "%s", dev_info->name[0] ? dev_info->name : eng);
    g->gops      = gops;
    g->duty_pct  = (strcmp(eng, "cpu") == 0) ? 100.0 : (wd->current_duty * 100.0);
    g->slice_ms  = slice_ms;
    g->temp_c    = wd->last_telemetry.temp_supported ? wd->last_telemetry.temp_c : -1;
    g->fan_pct   = wd->last_telemetry.fan_supported ? wd->last_telemetry.fan_pct : -1;
    g->power_w   = wd->last_telemetry.power_supported
                 ? ((double)wd->last_telemetry.power_mw / 1000.0) : -1.0;
    g->full_dps  = total_dps;
    g->micro_dps = total_udps;
    g->steps     = total_steps;
    g->walkers   = num_walkers;
    snprintf(g->state, sizeof(g->state), "%s", (gpu_state && gpu_state[0]) ? gpu_state : "running");

    out->total_power_w = g->power_w;
}

static void emit_sup_halt(const char *sup_token, const char *reason) {
    const char *r = (reason && reason[0]) ? reason : "halt";
    if (sup_token && sup_token[0]) {
        printf("[sup-halt:%s] %s\n", sup_token, r);
    } else {
        printf("[sup-halt] %s\n", r);
    }
    fflush(stdout);
}

static bool should_route_to_glv6(int argc, char **argv) {
    if (argc <= 1) return false;
    if (strcmp(argv[1], "glv6") == 0 ||
        strcmp(argv[1], "ecdlp") == 0 ||
        strcmp(argv[1], "puzzle256") == 0) {
        return true;
    }
    bool explicit_other = (strcmp(argv[1], "p140") == 0 ||
                           strcmp(argv[1], "puzzle140") == 0 ||
                           strcmp(argv[1], "p71") == 0 ||
                           strcmp(argv[1], "puzzle71") == 0);
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--glv6") == 0) return true;
        if (strcmp(a, "--puzzle") == 0 && i + 1 < argc) {
            if (strcmp(argv[i + 1], "256") == 0) return true;
            if (strcmp(argv[i + 1], "140") == 0 || strcmp(argv[i + 1], "71") == 0) {
                explicit_other = true;
            }
            ++i;
            continue;
        }
        if (!explicit_other &&
            (strcmp(a, "--pubkey") == 0 ||
             strcmp(a, "--eisenstein-bits") == 0 ||
             strcmp(a, "--challenge-bits") == 0 ||
             strcmp(a, "--dp-bits") == 0 ||
             strcmp(a, "--max-steps") == 0)) {
            return true;
        }
    }
    return false;
}

static bool should_route_to_p71(int argc, char **argv) {
    if (argc <= 1) return false;
    if (strcmp(argv[1], "p71") == 0 || strcmp(argv[1], "puzzle71") == 0) {
        return true;
    }
    bool explicit_p140 = (strcmp(argv[1], "p140") == 0 || strcmp(argv[1], "puzzle140") == 0);
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--puzzle") == 0 && i + 1 < argc) {
            if (strcmp(argv[i + 1], "71") == 0) return true;
            if (strcmp(argv[i + 1], "140") == 0) explicit_p140 = true;
            ++i;
            continue;
        }
        if (!explicit_p140 &&
            (strcmp(a, "--bits") == 0 ||
             strcmp(a, "--hash160") == 0 ||
             strcmp(a, "--start-hex") == 0 ||
             strcmp(a, "--end-hex") == 0 ||
             strcmp(a, "--skip-start-pct") == 0 ||
             strcmp(a, "--skip-end-pct") == 0 ||
             strcmp(a, "--trim-edges") == 0 ||
             strcmp(a, "--random") == 0 ||
             strcmp(a, "--middle-out") == 0 ||
             strcmp(a, "--min-radius-pct") == 0 ||
             strcmp(a, "--max-radius-pct") == 0 ||
             strcmp(a, "--expand-hours") == 0 ||
             strcmp(a, "--chunk-bits") == 0 ||
             strcmp(a, "--max-keys") == 0 ||
             strcmp(a, "--self-test") == 0 ||
             strcmp(a, "--bench") == 0)) {
            return true;
        }
    }
    return false;
}

int main(int argc, char **argv) {
#if !defined(_WIN32) && (defined(KNG_ENABLE_CUDA) || defined(P71_ENABLE_CUDA))
    (void)setenv("CUDA_MODULE_LOADING", "LAZY", 0);
#endif
    if (should_route_to_glv6(argc, argv)) {
        return glv6_cli_run(argc, argv);
    }
    if (should_route_to_p71(argc, argv)) {
        return p71_cli_run(argc, argv);
    }

    cli_opts_t opts;
    if (!parse_args(argc, argv, &opts)) {
        print_usage(argv[0]);
        return 2;
    }

    if (opts.cuda_engine[0]) {
#if defined(_WIN32)
        _putenv_s("KNG_CUDA_ENGINE", opts.cuda_engine);
#else
        (void)setenv("KNG_CUDA_ENGINE", opts.cuda_engine, 1);
#endif
    }

    if (opts.cpu_threads > 0u) {
        kng_cpu_backend_set_threads(opts.cpu_threads);
    }

    if (opts.selftest) {
        return run_quick_selftest();
    }

    if (opts.wormhole_bench) {
        if (strcmp(opts.backend_name, "cpu") == 0) {
            return kng_run_wormhole_cpu_bench(opts.bench_seconds, opts.cpu_threads);
        }
        return kng_run_wormhole_cuda_bench(opts.bench_seconds, opts.device_index, opts.device_name);
    }

    const kng_gpu_vtable_t *vt = NULL;
    if (strcmp(opts.backend_name, "cuda") == 0) {
        vt = kng_cuda_backend_vtable();
    } else if (strcmp(opts.backend_name, "metal") == 0) {
        vt = kng_metal_backend_vtable();
    } else if (strcmp(opts.backend_name, "vulkan") == 0) {
        vt = kng_vulkan_amd_backend_vtable();
    } else if (strcmp(opts.backend_name, "hip") == 0) {
        vt = kng_hip_amd_backend_vtable();
    } else if (strcmp(opts.backend_name, "cpu") == 0) {
        vt = kng_cpu_backend_vtable();
    } else {
        kng_gpu_device_info_t probe[1];
        if (kng_cuda_backend_vtable()->list_devices(probe, 1) > 0) {
            vt = kng_cuda_backend_vtable();
        } else if (kng_metal_backend_vtable()->list_devices(probe, 1) > 0) {
            vt = kng_metal_backend_vtable();
        } else if (kng_hip_amd_backend_vtable()->list_devices(probe, 1) > 0) {
            vt = kng_hip_amd_backend_vtable();
        } else if (kng_vulkan_amd_backend_vtable()->list_devices(probe, 1) > 0) {
            vt = kng_vulkan_amd_backend_vtable();
        } else {
            vt = kng_cpu_backend_vtable();
        }
    }

    if (opts.list_devices) {
        kng_gpu_device_info_t devs[16];
        int n = vt->list_devices(devs, 16);
        const bool is_cuda   = (strcmp(vt->engine_name, "cuda") == 0);
        const bool is_vulkan = (strcmp(vt->engine_name, "vulkan") == 0);
        const bool is_hip    = (strcmp(vt->engine_name, "hip") == 0);
        const bool is_cpu    = (strcmp(vt->engine_name, "cpu") == 0);
        const char *arch_pfx  = is_cuda ? "sm_" : (is_vulkan ? "vk_" : (is_hip ? "hip_" : "v"));
        const char *arch_sep  = is_cuda ? "" : ".";
        const char *unit_name = is_cuda ? "SMs" : (is_cpu ? "threads" : "CUs");
        printf("Detected %d '%s' GPU(s):\n", n, vt->engine_name);
        for (int i = 0; i < n; ++i) {
            printf("  [%d] %s | %s%u%s%u | %u %s | %.2f GiB VRAM | PCI %s | rec_walkers=%u\n",
                   devs[i].device_index, devs[i].name,
                   arch_pfx, devs[i].compute_major, arch_sep, devs[i].compute_minor,
                   devs[i].sm_count, unit_name,
                   (double)devs[i].vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   devs[i].pci_bus_id, devs[i].recommended_walkers);
        }
        return 0;
    }

    if (opts.webui_bridge) {
        char norm_addr[128] = "";
        if (opts.address_explicit &&
            !kng_btc_address_normalize(norm_addr, sizeof(norm_addr), opts.address)) {
            fprintf(stderr,
                    "[error] Invalid Bitcoin mainnet payout address for --address: \"%s\"\n",
                    opts.address);
            return 2;
        }
        signal(SIGINT, handle_signal);
        signal(SIGTERM, handle_signal);
        kng_bridge_config_t bcfg;
        memset(&bcfg, 0, sizeof(bcfg));
        bcfg.port               = opts.bridge_port;
        bcfg.allow_dev_origin   = opts.allow_dev_origin;
        bcfg.open_browser       = opts.open_browser;
        snprintf(bcfg.webui_url, sizeof(bcfg.webui_url), "%s", opts.webui_url);
        if (opts.address_explicit) {
            snprintf(bcfg.pinned_address, sizeof(bcfg.pinned_address), "%s", norm_addr);
        }
        snprintf(bcfg.backend_name, sizeof(bcfg.backend_name), "%s", opts.backend_name);
        bcfg.vt                 = vt;
        bcfg.device_index       = (opts.device_index >= 0) ? (uint32_t)opts.device_index : 0u;
        bcfg.req_walkers        = opts.num_walkers;
        bcfg.deadman_timeout_ms = KNG_BRIDGE_DEADMAN_DEFAULT_MS;
        bcfg.stop_flag          = &g_bridge_stop;
        return kng_bridge_run(&bcfg);
    }

    /* Validate & normalize Bitcoin payout address BEFORE touching GPU, supervisor, or pool! */
    char owner_norm[128];
    if (!kng_btc_address_normalize(owner_norm, sizeof(owner_norm), opts.address)) {
        fprintf(stderr,
                "[error] Invalid Bitcoin mainnet payout address: \"%s\"\n"
                "[error] Refusing to start so no work is credited to a mistyped address.\n",
                opts.address);
        return 2;
    }

    /* Multi-GPU supervisor mode (`--devices all` or `--devices 0,1` / substrings) */
    if (opts.devices_spec[0]) {
        kng_safety_profile_t sp;
        kng_safety_profile_get(opts.profile_id, &sp);
        char prof_lbl[40];
        snprintf(prof_lbl, sizeof(prof_lbl), "%s (%.0f%%)", sp.name, sp.max_duty * 100.0);

        kng_sup_config_t scfg;
        memset(&scfg, 0, sizeof(scfg));
        scfg.devices_spec        = opts.devices_spec;
        scfg.checkpoint_dir      = opts.checkpoint_dir[0] ? opts.checkpoint_dir : NULL;
        scfg.checkpoint_path     = opts.checkpoint_explicit ? opts.checkpoint_path : NULL;
        scfg.receipts_path       = opts.receipts_explicit ? opts.receipts_path : NULL;
        scfg.pool_url            = opts.pool_url;
        scfg.owner_norm          = owner_norm;
        scfg.engine_name         = vt->engine_name;
        scfg.profile_label       = prof_lbl;
        scfg.dry_run             = opts.dry_run;
        scfg.allow_insecure_http = opts.allow_insecure_http;
        scfg.offline_bench       = opts.offline_bench;
        scfg.gpu_verify          = opts.gpu_verify;
        scfg.no_update_check     = opts.no_update_check;
        scfg.seed_explicit       = opts.seed_explicit;
        scfg.rng_seed            = opts.rng_seed;
        scfg.force_tui           = opts.force_tui;
        scfg.no_tui              = opts.no_tui;
        return kng_supervisor_run(argc, argv, &scfg, vt);
    }

    if (opts.gpu_verify) {
        return run_gpu_verify(&opts, vt);
    }

    if (opts.checkpoint_dir[0] && !opts.offline_bench) {
        if (!kng_sup_ensure_dir(opts.checkpoint_dir)) {
            fprintf(stderr, "[error] Cannot create/access --checkpoint-dir \"%s\".\n",
                    opts.checkpoint_dir);
            return 2;
        }
        if (!opts.receipts_explicit) {
            size_t dlen = strlen(opts.checkpoint_dir);
            while (dlen > 1u &&
                   (opts.checkpoint_dir[dlen - 1u] == '/' || opts.checkpoint_dir[dlen - 1u] == '\\')) {
                --dlen;
            }
            bool has_sep = (opts.checkpoint_dir[dlen - 1u] == '/' || opts.checkpoint_dir[dlen - 1u] == '\\');
            int rn = snprintf(opts.receipts_path, sizeof(opts.receipts_path), "%.*s%sreceipts.jsonl",
                              (int)dlen, opts.checkpoint_dir, has_sep ? "" : "/");
            if (rn < 0 || (size_t)rn >= sizeof(opts.receipts_path)) {
                fprintf(stderr, "[error] --checkpoint-dir path too long for receipts.jsonl.\n");
                return 2;
            }
        }
    }

    if (opts.supervisor_child) {
#if defined(__linux__)
        (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() == 1) {
            return 1;
        }
#endif
    }

    const char *sup_token = opts.supervisor_child ? getenv(KNG_SUP_TOKEN_ENV) : NULL;

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
#if defined(_WIN32)
    (void)SetConsoleCtrlHandler(NULL, FALSE);
    (void)SetConsoleCtrlHandler(win_console_ctrl_handler, TRUE);
#endif

    kng_puzzle_config_t puzzle;
    kng_puzzle_default_140(&puzzle);

    printf("[init] BTCroo Native Client v%s (epoch=%s, puzzle=%s)\n",
           KNG_NATIVE_CLIENT_VERSION, puzzle.epoch, puzzle.puzzle_id);
    printf("[init] Payout address: %s (%s)\n", owner_norm, opts.dry_run ? "DRY-RUN" : opts.pool_url);

    kng_pool_client_t pool;
    if (!kng_pool_init_with_opts(&pool, opts.pool_url, owner_norm, vt->engine_name,
                                 opts.receipts_path, opts.dry_run, opts.allow_insecure_http)) {
        fprintf(stderr, "[pool] Invalid pool configuration — exiting cleanly.\n");
        return 2;
    }

    uint64_t last_version_check_ms = 0ULL;
    uint64_t last_update_notice_ms = 0ULL;
    if (!opts.dry_run && !opts.offline_bench && !opts.no_update_check) {
        last_version_check_ms = kng_monotonic_ms();
        if (kng_pool_check_client_version(&pool) &&
            (pool.version_info.update_available || pool.version_info.below_minimum)) {
            kng_sup_print_update_notice(&pool.version_info);
            last_update_notice_ms = last_version_check_ms;
        }
    }

    if (!kng_pool_acquire_lease(&pool, &puzzle)) {
        fprintf(stderr, "[pool] Initial lease acquisition failed — exiting cleanly.\n");
        return 1;
    }

    kng_tables_t tables;
    if (opts.schedule_explicit) {
        FILE *sfp = fopen(opts.schedule_path, "rb");
        if (!sfp) {
            fprintf(stderr, "[error] Explicit --schedule \"%s\" cannot be opened.\n", opts.schedule_path);
            return 1;
        }
        fclose(sfp);
    }
    bool use_blinded = !opts.offline_bench && !opts.dry_run && pool.has_blinded_targets;
    if (!kng_build_tables_from_file_with_blinded(
            &tables, &puzzle,
            opts.schedule_explicit ? opts.schedule_path : NULL,
            pool.species_policy,
            use_blinded ? (const char (*)[68])pool.blinded_species_hex : NULL)) {
        fprintf(stderr, "[error] Failed to construct Design XIII LUT/schedule.\n");
        return 1;
    }
    char ckpt_epoch[64];
    if (!kng_checkpoint_format_epoch(
            ckpt_epoch, sizeof(ckpt_epoch), puzzle.epoch,
            use_blinded, pool.cohort_id,
            use_blinded ? (const char (*)[68])pool.blinded_species_hex : NULL)) {
        fprintf(stderr, "[error] Failed to derive checkpoint cohort epoch tag.\n");
        kng_free_tables(&tables);
        return 1;
    }
    if (use_blinded) {
        printf("[init] Tables ready: 512/64/32 LUT (k_shift=0), schedule=%s (%s, S=%u, NV=%u, barDiv=%.2f, policy=%s, cohort=%u, blinded=yes)\n",
               tables.meta.from_k13b ? "design-xiii-k13b" : "fallback-flat",
               opts.schedule_explicit ? opts.schedule_path : "embedded",
               tables.meta.S, tables.meta.NV, tables.meta.bar_div, pool.species_policy, pool.cohort_id);
    } else {
        printf("[init] Tables ready: 512/64/32 LUT (k_shift=0), schedule=%s (%s, S=%u, NV=%u, barDiv=%.2f, policy=%s)\n",
               tables.meta.from_k13b ? "design-xiii-k13b" : "fallback-flat",
               opts.schedule_explicit ? opts.schedule_path : "embedded",
               tables.meta.S, tables.meta.NV, tables.meta.bar_div, pool.species_policy);
    }

    /* Resolve checkpoint path (auto-scoped per PCI ID on multi-GPU hosts) and acquire advisory lock */
    char ckpt_path[512];
    resolve_default_checkpoint_path(&opts, vt, ckpt_path, sizeof(ckpt_path));

    kng_file_lock_t ckpt_lock;
    memset(&ckpt_lock, 0, sizeof(ckpt_lock));
    bool has_matching_ckpt = false;
    kng_checkpoint_meta_t peek_meta;
    memset(&peek_meta, 0, sizeof(peek_meta));

    if (!opts.offline_bench) {
        if (!kng_file_lock_acquire(&ckpt_lock, ckpt_path)) {
            fprintf(stderr,
                    "[ckpt] ERROR: Could not lock %s.lock — another solver instance may already own %s.\n"
                    "[ckpt] Use --checkpoint <path> or --device <idx> to isolate multiple instances.\n",
                    ckpt_path, ckpt_path);
            kng_free_tables(&tables);
            return 2;
        }

        if (file_exists(ckpt_path)) {
            if (opts.reset_checkpoint) {
                printf("[ckpt] --reset-checkpoint specified: ignoring existing %s and starting fresh.\n",
                       ckpt_path);
            } else if (kng_checkpoint_peek(ckpt_path, puzzle.puzzle_id, ckpt_epoch, &peek_meta)) {
                has_matching_ckpt = true;
                printf("[ckpt] Found compatible checkpoint %s (walkers=%u, batch_base=%llu, steps=%llu)\n",
                       ckpt_path, peek_meta.num_walkers,
                       (unsigned long long)peek_meta.batch_base,
                       (unsigned long long)peek_meta.total_steps);
            } else {
                kng_checkpoint_meta_t other_meta;
                memset(&other_meta, 0, sizeof(other_meta));
                if (kng_checkpoint_peek(ckpt_path, NULL, NULL, &other_meta)) {
                    printf("[ckpt] Ignoring %s (puzzle=%s epoch=%s != current %s / %s); starting fresh.\n",
                           ckpt_path, other_meta.puzzle_id, other_meta.epoch,
                           puzzle.puzzle_id, ckpt_epoch);
                } else {
                    fprintf(stderr,
                            "[ckpt] ERROR: Existing checkpoint %s is unreadable or corrupted.\n"
                            "[ckpt] Refusing to silently overwrite saved trails; pass --reset-checkpoint to start fresh.\n",
                            ckpt_path);
                    kng_file_lock_release(&ckpt_lock);
                    kng_free_tables(&tables);
                    return 2;
                }
            }
        }
    }

    kng_gpu_init_opts_t gopts;
    memset(&gopts, 0, sizeof(gopts));
    gopts.device_index       = opts.device_index;
    gopts.device_name_substr = opts.device_name[0] ? opts.device_name : NULL;
    gopts.num_walkers        = opts.num_walkers;
    gopts.rng_seed           = opts.seed_explicit
                             ? opts.rng_seed
                             : (kng_monotonic_ms() ^ 0x9e3779b97f4a7c15ULL);
    gopts.enable_micro_dp    = true;

    kng_gpu_device_info_t dev_info;
    memset(&dev_info, 0, sizeof(dev_info));
    void *gpu_ctx = vt->create(&gopts, &puzzle, &tables, &dev_info);
    if (!gpu_ctx) {
        kng_file_lock_release(&ckpt_lock);
        kng_free_tables(&tables);
        return 1;
    }

    uint32_t num_walkers = 0;
    size_t pts_words = 0, meta_words = 0;
    vt->get_layout(gpu_ctx, &num_walkers, &pts_words, &meta_words);

    /* Checkpoint walker-count safety: retry with ckpt_meta.num_walkers if user didn't pin --walkers;
     * NEVER silently wipe trails when GPU walker count < checkpoint walker count! */
    if (has_matching_ckpt && num_walkers < peek_meta.num_walkers) {
        uint32_t orig_nw = num_walkers;
        if (!opts.walkers_explicit) {
            printf("[ckpt] GPU default walkers (%u) < checkpoint walkers (%u); retrying GPU init with %u walkers...\n",
                   orig_nw, peek_meta.num_walkers, peek_meta.num_walkers);
            vt->destroy(gpu_ctx);
            gpu_ctx = NULL;
            gopts.num_walkers = peek_meta.num_walkers;
            gpu_ctx = vt->create(&gopts, &puzzle, &tables, &dev_info);
            if (gpu_ctx) {
                vt->get_layout(gpu_ctx, &num_walkers, &pts_words, &meta_words);
            }
        }
        if (!gpu_ctx || num_walkers < peek_meta.num_walkers) {
            fprintf(stderr,
                    "[ckpt] ERROR: Checkpoint %s has %u walkers, but GPU %s configured %u walkers.\n"
                    "[ckpt] Refusing to silently wipe saved trails!\n"
                    "[ckpt] Pass --walkers %u (if VRAM allows) or --reset-checkpoint to discard old trails.\n",
                    ckpt_path, peek_meta.num_walkers,
                    dev_info.name[0] ? dev_info.name : vt->engine_name,
                    gpu_ctx ? num_walkers : orig_nw,
                    peek_meta.num_walkers);
            if (gpu_ctx) vt->destroy(gpu_ctx);
            kng_file_lock_release(&ckpt_lock);
            kng_free_tables(&tables);
            return 2;
        }
    }

    printf("[gpu] Selected [%d] %s (PCI %s, %u SMs) | walkers=%u\n",
           dev_info.device_index, dev_info.name, dev_info.pci_bus_id,
           dev_info.sm_count, num_walkers);

    kng_watchdog_t wd;
    if (!kng_watchdog_init(&wd, opts.profile_id, opts.accept_rig_mode, opts.max_temp_c,
                           opts.allow_battery, dev_info.pci_bus_id, dev_info.device_index)) {
        vt->destroy(gpu_ctx);
        kng_file_lock_release(&ckpt_lock);
        kng_free_tables(&tables);
        return 2;
    }
    kng_watchdog_set_ignore_fan_zero(&wd, opts.ignore_fan_zero);
    printf("[safety] Profile '%s': max_duty=%.0f%% target<=%dC pause>=%dC slice<=%.0fms (TDR-safe)%s\n",
           wd.profile.name, wd.profile.max_duty * 100.0,
           wd.profile.target_temp_c, wd.profile.hard_pause_c, wd.profile.target_slice_ms,
           opts.ignore_fan_zero ? " | ignore_fan_zero=ON" : "");

    /* Stream-load compatible checkpoint (or lossless grow-resume when nw > ckpt.num_walkers) */
    kng_checkpoint_meta_t ckpt_meta;
    memset(&ckpt_meta, 0, sizeof(ckpt_meta));
    snprintf(ckpt_meta.puzzle_id, sizeof(ckpt_meta.puzzle_id), "%s", puzzle.puzzle_id);
    snprintf(ckpt_meta.epoch, sizeof(ckpt_meta.epoch), "%s", ckpt_epoch);
    ckpt_meta.num_walkers = num_walkers;

    bool resumed = false;
    if (has_matching_ckpt) {
        if (vt->upload_state_range) {
            ckpt_stream_ctx_t lctx = { vt, gpu_ctx, peek_meta.batch_base };
            kng_checkpoint_meta_t loaded;
            memset(&loaded, 0, sizeof(loaded));
            if (!kng_checkpoint_load_streamed(ckpt_path, puzzle.puzzle_id, ckpt_epoch,
                                              &loaded, ckpt_write_chunk_cb, &lctx)) {
                fprintf(stderr,
                        "[ckpt] ERROR: Failed to stream-load or verify CRC32C for %s.\n"
                        "[ckpt] Refusing to silently overwrite; pass --reset-checkpoint to start fresh.\n",
                        ckpt_path);
                kng_watchdog_shutdown(&wd);
                vt->destroy(gpu_ctx);
                kng_file_lock_release(&ckpt_lock);
                kng_free_tables(&tables);
                return 2;
            }
            ckpt_meta = loaded;
            ckpt_meta.num_walkers = num_walkers;

            if (num_walkers > loaded.num_walkers) {
                uint32_t delta = num_walkers - loaded.num_walkers;
                double spawn_ms = 0.0;
                if (!vt->mark_range_dead ||
                    !vt->mark_range_dead(gpu_ctx, loaded.num_walkers, delta) ||
                    !vt->spawn_step(gpu_ctx, 0u, &spawn_ms)) {
                    fprintf(stderr,
                            "[ckpt] ERROR: Lossless grow-resume (%u -> %u walkers) failed.\n",
                            loaded.num_walkers, num_walkers);
                    kng_watchdog_shutdown(&wd);
                    vt->destroy(gpu_ctx);
                    kng_file_lock_release(&ckpt_lock);
                    kng_free_tables(&tables);
                    return 1;
                }
                printf("[ckpt] Grow-resumed %s (%u -> %u walkers, spawned %u delta walkers in %.2f ms, total_steps=%llu, dps=%llu)\n",
                       ckpt_path, loaded.num_walkers, num_walkers, delta, spawn_ms,
                       (unsigned long long)ckpt_meta.total_steps,
                       (unsigned long long)ckpt_meta.total_dps);
            } else {
                printf("[ckpt] Resumed %s (walkers=%u, total_steps=%llu, dps=%llu)\n",
                       ckpt_path, num_walkers,
                       (unsigned long long)ckpt_meta.total_steps,
                       (unsigned long long)ckpt_meta.total_dps);
            }
            resumed = true;
        } else {
            if (num_walkers != peek_meta.num_walkers) {
                fprintf(stderr,
                        "[ckpt] ERROR: Backend does not support grow-resume (%u -> %u); pass --walkers %u or --reset-checkpoint.\n",
                        peek_meta.num_walkers, num_walkers, peek_meta.num_walkers);
                kng_watchdog_shutdown(&wd);
                vt->destroy(gpu_ctx);
                kng_file_lock_release(&ckpt_lock);
                kng_free_tables(&tables);
                return 2;
            }
            uint32_t *r_pts = NULL, *r_meta = NULL;
            size_t r_pts_n = 0, r_meta_n = 0;
            kng_checkpoint_meta_t loaded;
            if (!kng_checkpoint_load(ckpt_path, puzzle.puzzle_id, ckpt_epoch,
                                     &loaded, &r_pts, &r_pts_n, &r_meta, &r_meta_n) ||
                !vt->upload_state(gpu_ctx, r_pts, r_pts_n, r_meta, r_meta_n, loaded.batch_base)) {
                free(r_pts);
                free(r_meta);
                fprintf(stderr,
                        "[ckpt] ERROR: Failed to load %s; pass --reset-checkpoint to start fresh.\n",
                        ckpt_path);
                kng_watchdog_shutdown(&wd);
                vt->destroy(gpu_ctx);
                kng_file_lock_release(&ckpt_lock);
                kng_free_tables(&tables);
                return 2;
            }
            free(r_pts);
            free(r_meta);
            ckpt_meta = loaded;
            resumed = true;
            printf("[ckpt] Resumed %s (walkers=%u, total_steps=%llu, dps=%llu)\n",
                   ckpt_path, num_walkers,
                   (unsigned long long)ckpt_meta.total_steps,
                   (unsigned long long)ckpt_meta.total_dps);
        }
    }

    if (!resumed) {
        double spawn_ms = 0.0;
        if (!vt->spawn_step(gpu_ctx, 0u, &spawn_ms)) {
            fprintf(stderr, "[gpu] Initial walker spawn failed.\n");
            kng_watchdog_shutdown(&wd);
            vt->destroy(gpu_ctx);
            kng_file_lock_release(&ckpt_lock);
            kng_free_tables(&tables);
            return 1;
        }
        printf("[gpu] Spawned %u fresh walkers in %.2f ms (separate from walk slices)\n",
               num_walkers, spawn_ms);
    }

    dp_stage_queue_t *staged_dps   = (dp_stage_queue_t *)calloc(1u, sizeof(dp_stage_queue_t));
    dp_stage_queue_t *staged_micro = (dp_stage_queue_t *)calloc(1u, sizeof(dp_stage_queue_t));
    if (!staged_dps || !staged_micro) {
        fprintf(stderr, "[error] Out of host memory allocating DP stage queues.\n");
        free(staged_dps);
        free(staged_micro);
        kng_watchdog_shutdown(&wd);
        vt->destroy(gpu_ctx);
        kng_file_lock_release(&ckpt_lock);
        kng_free_tables(&tables);
        return 1;
    }

    if (!opts.offline_bench) {
        size_t restored_pending = 0u;
        kng_pending_dps_status_t pstat = kng_pending_dps_load(
            ckpt_path, puzzle.puzzle_id, ckpt_epoch,
            staged_dps->items, KNG_MAX_PENDING_DPS, &restored_pending);
        if (pstat == KNG_PENDING_DPS_OK && restored_pending > 0u) {
            staged_dps->count = restored_pending;
            printf("[ckpt] Restored %zu unconfirmed Full DP(s) from %s.pending-dps for pool submission.\n",
                   restored_pending, ckpt_path);
            fflush(stdout);
        } else if (pstat == KNG_PENDING_DPS_EPOCH_MISMATCH) {
            printf("[ckpt] Ignoring %s.pending-dps from prior puzzle/epoch/cohort; clearing stale journal.\n",
                   ckpt_path);
            (void)kng_pending_dps_save(ckpt_path, puzzle.puzzle_id, ckpt_epoch, NULL, 0u);
        } else if (pstat == KNG_PENDING_DPS_CORRUPT) {
            if (opts.reset_checkpoint) {
                fprintf(stderr,
                        "[ckpt] WARNING: %s.pending-dps is corrupted; discarding due to --reset-checkpoint.\n",
                        ckpt_path);
                (void)kng_pending_dps_save(ckpt_path, puzzle.puzzle_id, ckpt_epoch, NULL, 0u);
            } else {
                fprintf(stderr,
                        "[ckpt] ERROR: Pending Full-DP journal %s.pending-dps is unreadable or corrupted.\n"
                        "[ckpt] Refusing to start without --reset-checkpoint so unconfirmed Full DPs are never silently lost.\n",
                        ckpt_path);
                free(staged_dps);
                free(staged_micro);
                kng_watchdog_shutdown(&wd);
                vt->destroy(gpu_ctx);
                kng_file_lock_release(&ckpt_lock);
                kng_free_tables(&tables);
                return 2;
            }
        }
    }

    /* Start at 1 step/dispatch so weak/laptop GPUs ramp safely under the 28ms WDDM TDR cap */
    uint32_t steps_per_dispatch  = 1u;
    uint32_t pool_retry_failures = 0u;
    uint64_t start_ms           = kng_monotonic_ms();
    double   start_sec          = monotonic_sec();
    double   steady_start_sec   = 0.0;
    bool     in_steady          = false;
    uint64_t steady_steps       = 0ULL;
    double   steady_active_sec  = 0.0;
    double   steady_kern_ms     = 0.0;
    double   steady_max_slice   = 0.0;
    uint32_t steady_slices      = 0u;
    int32_t  steady_max_temp    = 0;
    double   steady_power_sum   = 0.0;
    uint32_t steady_power_n     = 0u;
    uint64_t last_ckpt_save_ms  = start_ms;
    uint64_t last_pool_sync_ms  = start_ms;
    uint64_t next_pool_retry_ms = 0ULL;
    uint64_t last_status_ms     = start_ms;
    uint64_t last_log_ms        = start_ms;
    uint64_t last_tui_ms        = start_ms;
    uint64_t last_sup_met_ms    = start_ms;
    uint64_t last_pause_met_ms  = 0ULL;
    uint64_t steps_since_sync   = 0ULL;
    uint64_t steps_since_log    = 0ULL;
    uint64_t steps_since_tui    = 0ULL;
    uint64_t steps_since_sup    = 0ULL;
    uint64_t session_steps      = 0ULL;
    uint64_t session_dps        = 0ULL;
    uint64_t session_micro_dps  = 0ULL;
    double   last_gops          = 0.0;
    double   last_slice_ms      = 0.0;
    bool     was_paused         = false;
    bool     runtime_error      = false;
    double   est_vram_mib       = ((double)(pts_words + meta_words) * 4.0) / (1024.0 * 1024.0);
    if (last_version_check_ms == 0ULL) last_version_check_ms = start_ms;

    kng_tui_t *tui = NULL;
    if (kng_tui_should_enable(opts.force_tui, opts.no_tui, opts.supervisor_child, !opts.offline_bench)) {
        tui = kng_tui_create(&g_stop_requested);
        if (tui) {
            (void)kng_watchdog_tick(&wd, start_ms);
            kng_tui_snapshot_t init_snap;
            main_build_tui_snapshot(&opts, &puzzle, vt, &dev_info, &wd, owner_norm,
                                    num_walkers, 0.0, 0.0,
                                    ckpt_meta.total_steps, ckpt_meta.total_dps, ckpt_meta.total_micro_dps,
                                    "running", &init_snap);
            if (!kng_tui_start(tui, &init_snap, start_ms)) {
                kng_tui_destroy(tui);
                tui = NULL;
            } else {
                kng_tui_logf(tui, KNG_TUI_LOG_INFO, "init",
                             "BTCroo Native Client v%s (epoch=%s, puzzle=%s)",
                             KNG_NATIVE_CLIENT_VERSION, puzzle.epoch, puzzle.puzzle_id);
                kng_tui_logf(tui, KNG_TUI_LOG_INFO, "gpu",
                             "Selected [%d] %s (PCI %s, %u CUs/SMs) | walkers=%u",
                             dev_info.device_index, dev_info.name, dev_info.pci_bus_id,
                             dev_info.sm_count, num_walkers);
                kng_tui_logf(tui, KNG_TUI_LOG_INFO, "safety",
                             "Profile '%s': max_duty=%.0f%% target<=%dC pause>=%dC slice<=%.0fms",
                             wd.profile.name, wd.profile.max_duty * 100.0,
                             wd.profile.target_temp_c, wd.profile.hard_pause_c, wd.profile.target_slice_ms);
                if (!opts.dry_run) {
                    kng_tui_logf(tui, KNG_TUI_LOG_SUCCESS, "pool",
                                 "Connected to %s (policy=%s, cohort=%u, blinded=%s)",
                                 opts.pool_url, pool.species_policy, pool.cohort_id,
                                 use_blinded ? "yes" : "no");
                }
                if (resumed) {
                    kng_tui_logf(tui, KNG_TUI_LOG_SUCCESS, "ckpt",
                                 "Resumed %s (walkers=%u, total_steps=%llu, DPs=%llu)",
                                 ckpt_path, num_walkers,
                                 (unsigned long long)ckpt_meta.total_steps,
                                 (unsigned long long)ckpt_meta.total_dps);
                }
                if (pool.version_info.available &&
                    (pool.version_info.update_available || pool.version_info.below_minimum)) {
                    char upd[384];
                    snprintf(upd, sizeof(upd), "Update available: v%s -> v%.31s (%.255s)",
                             KNG_NATIVE_CLIENT_VERSION, pool.version_info.latest_version,
                             pool.version_info.download_url);
                    kng_tui_set_banner(tui, upd, pool.version_info.below_minimum);
                }
            }
        }
    }

    double burst_ms = 2500.0;
    {
        const char *burst_env = getenv("KNG_BURST_MS");
        if (burst_env && burst_env[0]) {
            double v = strtod(burst_env, NULL);
            if (v >= 0.0 && v <= 5000.0) burst_ms = v;
        }
    }

    while (!g_stop_requested) {
        uint64_t now_ms = kng_monotonic_ms();
        if (opts.offline_bench && (now_ms - start_ms) >= (uint64_t)opts.bench_seconds * 1000ULL) {
            break;
        }

        kng_watchdog_action_t act = kng_watchdog_tick(&wd, now_ms);
        if (act != KNG_WD_RUN) {
            const char *reason = (act == KNG_WD_PAUSE_BATTERY) ? "ON BATTERY"
                               : (act == KNG_WD_PAUSE_FAN_FAULT) ? "FAN 0-RPM FAULT"
                               : "THERMAL CEILING";
            const char *pstate = (act == KNG_WD_PAUSE_BATTERY) ? "paused_battery"
                               : (act == KNG_WD_PAUSE_FAN_FAULT) ? "paused_fan"
                               : "paused_thermal";
            kng_tui_logf(tui, KNG_TUI_LOG_WARN, "safety",
                         "PAUSED (%s) temp=%dC fan=%d%% — waiting safely...",
                         reason, wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct);
            if (tui) {
                char pb[160];
                snprintf(pb, sizeof(pb), "PAUSED (%s) temp=%dC fan=%d%% — cooling down...",
                         reason, wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct);
                kng_tui_set_banner(tui, pb, true);
                kng_tui_snapshot_t psnap;
                main_build_tui_snapshot(&opts, &puzzle, vt, &dev_info, &wd, owner_norm,
                                        num_walkers, 0.0, last_slice_ms,
                                        ckpt_meta.total_steps, ckpt_meta.total_dps, ckpt_meta.total_micro_dps,
                                        pstate, &psnap);
                kng_tui_update_snapshot(tui, &psnap);
                was_paused = true;
            }
            if (opts.supervisor_child &&
                (last_pause_met_ms == 0ULL || (now_ms - last_pause_met_ms >= 5000ULL))) {
                emit_sup_metric(sup_token, 0.0, ckpt_meta.total_steps, session_steps,
                                ckpt_meta.total_dps, ckpt_meta.total_micro_dps,
                                &wd.last_telemetry, est_vram_mib, 0.0, last_slice_ms, pstate);
                last_pause_met_ms = now_ms;
            }
            interruptible_sleep(1000u);
            continue;
        }
        if (was_paused) {
            was_paused = false;
            if (tui) kng_tui_set_banner(tui, "", false);
        }

        double tau = (puzzle.expected_ops > 0.0)
            ? ((double)pool.verified_steps_total / puzzle.expected_ops) : 0.0;
        uint32_t stage = kng_stage_for_tau(&tables, tau);

        kng_dp_record_t slice_dps[KNG_MAX_DPS_PER_DISPATCH];
        kng_dp_record_t slice_micro[KNG_MAX_DPS_PER_DISPATCH];
        kng_dispatch_stats_t st;
        memset(&st, 0, sizeof(st));

        double t_slice0 = monotonic_sec();
        if (!vt->walk_slice(gpu_ctx, steps_per_dispatch, stage,
                            slice_dps, KNG_MAX_DPS_PER_DISPATCH,
                            slice_micro, KNG_MAX_DPS_PER_DISPATCH, &st)) {
            fprintf(stderr, "[gpu] walk_slice failed — stopping cleanly.\n");
            runtime_error = true;
            break;
        }
        double t_slice1 = monotonic_sec();

        uint64_t slice_steps = st.ord_steps + st.esc_steps + st.brent_steps;
        ckpt_meta.batch_base      += (uint64_t)steps_per_dispatch;
        ckpt_meta.total_steps     += slice_steps;
        ckpt_meta.total_dps       += st.dp_count;
        ckpt_meta.total_micro_dps += st.micro_dp_count;
        session_steps             += slice_steps;
        session_dps               += st.dp_count;
        session_micro_dps         += st.micro_dp_count;
        steps_since_sync          += slice_steps;
        steps_since_log           += slice_steps;
        steps_since_tui           += slice_steps;
        steps_since_sup           += slice_steps;
        last_slice_ms              = st.slice_ms;

        /* Warm-up 3.0s for GPU boost clocks & TDR slice tuner convergence, then accumulate steady metrics */
        if (opts.offline_bench && (t_slice0 - start_sec) >= 3.0) {
            if (!in_steady) {
                in_steady = true;
                steady_start_sec = t_slice0;
            }
            steady_steps      += slice_steps;
            steady_active_sec += (t_slice1 - t_slice0);
            steady_kern_ms    += st.slice_ms;
            if (st.slice_ms > steady_max_slice) steady_max_slice = st.slice_ms;
            steady_slices++;
            if (wd.last_telemetry.temp_c > steady_max_temp) steady_max_temp = wd.last_telemetry.temp_c;
            if (wd.last_telemetry.power_supported) {
                steady_power_sum += (double)wd.last_telemetry.power_mw / 1000.0;
                steady_power_n++;
            }
        }

        if (st.dp_count > 0u) {
            queue_push(staged_dps, slice_dps, st.dp_count, "Full DP");
            if (!opts.offline_bench && !opts.dry_run) {
                if (!kng_pending_dps_save(ckpt_path, puzzle.puzzle_id, ckpt_epoch,
                                          staged_dps->items, staged_dps->count)) {
                    fprintf(stderr,
                            "[ckpt] WARNING: Failed to persist %zu pending Full DP(s) to %s.pending-dps!\n",
                            staged_dps->count, ckpt_path);
                }
            }
        }
        queue_push(staged_micro, slice_micro, st.micro_dp_count, NULL);

        /* Tune steps_per_dispatch to enforce <= 28ms WDDM TDR slice cap */
        steps_per_dispatch = kng_watchdog_tune_steps(&wd, steps_per_dispatch, st.slice_ms, 1u, 8192u);
        if (steps_per_dispatch == 1u && wd.consecutive_over_cap >= 10u) {
            fprintf(stderr,
                    "[safety] WARNING: 1-step GPU slice exceeded TDR ceiling 10x consecutively — cooling down 5s.\n");
            interruptible_sleep(5000u);
            wd.consecutive_over_cap = 0u;
        }

        /* Macro-window duty-cycle rest to enforce exact profile thermal/power cap while letting
         * GPU SMU/DPM reach full P0 boost clocks across back-to-back <=28ms TDR-safe slices. */
        double rest_ms = (strcmp(vt->engine_name, "cpu") == 0)
            ? 0.0 : kng_watchdog_burst_rest_ms(&wd, st.slice_ms, burst_ms);
        if (rest_ms >= 1.0) {
            interruptible_sleep((uint32_t)rest_ms);
            /* On long sleeps (>= 80ms), GPU clocks may relax to idle P-state; trim the first
             * wake slice gently so it stays strictly <= 28ms WDDM TDR-safe while ramping back up. */
            if (rest_ms >= 80.0 && steps_per_dispatch > 4u) {
                steps_per_dispatch = (steps_per_dispatch * 60u) / 100u;
                if (steps_per_dispatch < 1u) steps_per_dispatch = 1u;
                wd.ema_slice_ms = 0.0;
            }
        }

        now_ms = kng_monotonic_ms();

        /* Live 1s TUI telemetry update (keeps GPU table & speed bar smooth without log spam) */
        if (tui && (now_ms - last_tui_ms >= 1000ULL)) {
            double dt_t = (double)(now_ms - last_tui_ms) / 1000.0;
            double inst_gops = (dt_t > 0.0) ? ((double)steps_since_tui / (dt_t * 1e9)) : last_gops;
            last_gops = (last_gops > 0.0) ? (0.4 * last_gops + 0.6 * inst_gops) : inst_gops;
            kng_tui_snapshot_t snap;
            main_build_tui_snapshot(&opts, &puzzle, vt, &dev_info, &wd, owner_norm,
                                    num_walkers, last_gops, st.slice_ms,
                                    ckpt_meta.total_steps, ckpt_meta.total_dps, ckpt_meta.total_micro_dps,
                                    "running", &snap);
            kng_tui_update_snapshot(tui, &snap);
            steps_since_tui = 0ULL;
            last_tui_ms = now_ms;
        }

        /* Supervisor child metric every 2s for responsive multi-GPU TUI */
        if (opts.supervisor_child && (now_ms - last_sup_met_ms >= 2000ULL)) {
            double dt_s = (double)(now_ms - last_sup_met_ms) / 1000.0;
            double gops_s = (dt_s > 0.0) ? ((double)steps_since_sup / (dt_s * 1e9)) : 0.0;
            double duty_pct = (strcmp(vt->engine_name, "cpu") == 0) ? 100.0 : (wd.current_duty * 100.0);
            emit_sup_metric(sup_token, gops_s, ckpt_meta.total_steps, session_steps,
                            ckpt_meta.total_dps, ckpt_meta.total_micro_dps,
                            &wd.last_telemetry, est_vram_mib, duty_pct, st.slice_ms, "running");
            steps_since_sup = 0ULL;
            last_sup_met_ms = now_ms;
        }

        /* Periodic telemetry line every 5s */
        if (now_ms - last_log_ms >= 5000ULL) {
            double dt = (double)(now_ms - last_log_ms) / 1000.0;
            double gops = (dt > 0.0) ? ((double)steps_since_log / (dt * 1e9)) : 0.0;
            last_gops = gops;
            kng_tui_logf(tui, KNG_TUI_LOG_INFO, "walk",
                         "%.3f Gops/s | slice=%.1fms (steps=%u) | duty=%.0f%% | temp=%dC fan=%d%% | DPs=%llu uDPs=%llu",
                         gops, st.slice_ms, steps_per_dispatch, wd.current_duty * 100.0,
                         wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct,
                         (unsigned long long)ckpt_meta.total_dps,
                         (unsigned long long)ckpt_meta.total_micro_dps);
            steps_since_log = 0ULL;
            last_log_ms = now_ms;
        }

        /* Pool checkpoint submission:
         *   - Immediately on Full DPs (`staged_dps->count > 0`),
         *   - Batched when Micro-DPs reach KNG_API_MAX_MICRO_DPS_PER_REQ (16),
         *   - Or on the normal 30s heartbeat interval (with 5s..60s exponential backoff + jitter). */
        if (!opts.dry_run && now_ms >= next_pool_retry_ms &&
            (staged_dps->count > 0u ||
             staged_micro->count >= KNG_API_MAX_MICRO_DPS_PER_REQ ||
             (now_ms - last_pool_sync_ms >= 30000ULL))) {
            double dt = (double)(now_ms - last_pool_sync_ms) / 1000.0;
            double ops_s = (dt > 0.0) ? ((double)steps_since_sync / dt) : 0.0;
            size_t send_dp = (staged_dps->count > KNG_API_MAX_DPS_PER_REQ) ? KNG_API_MAX_DPS_PER_REQ : staged_dps->count;
            size_t send_mu = (staged_micro->count > KNG_API_MAX_MICRO_DPS_PER_REQ) ? KNG_API_MAX_MICRO_DPS_PER_REQ : staged_micro->count;
            size_t acc_dp = 0, acc_mu = 0;
            bool ckpt_ok = kng_pool_submit_checkpoint(
                &pool, &puzzle, steps_since_sync, ops_s, false,
                staged_dps->items, send_dp, staged_micro->items, send_mu,
                &acc_dp, &acc_mu);
            if (pool.last_steps_accepted) {
                steps_since_sync  = 0ULL;
                last_pool_sync_ms = now_ms;
            }
            if (pool.last_confirmed_dp_mask != 0ULL) {
                queue_drop_masked(staged_dps, send_dp, pool.last_confirmed_dp_mask);
                if (!opts.offline_bench) {
                    if (!kng_pending_dps_save(ckpt_path, puzzle.puzzle_id, ckpt_epoch,
                                              staged_dps->items, staged_dps->count)) {
                        fprintf(stderr,
                                "[ckpt] WARNING: Failed to update %s.pending-dps (%zu unconfirmed remaining)!\n",
                                ckpt_path, staged_dps->count);
                    }
                }
            }
            if (ckpt_ok) {
                if (send_dp > 0 || send_mu > 0) {
                    kng_tui_logf(tui, KNG_TUI_LOG_SUCCESS, "pool",
                                 "Checkpoint OK: sent=%zu DP / %zu uDP -> pool-verified=%zu DP / %zu uDP",
                                 send_dp, send_mu, acc_dp, acc_mu);
                }
                queue_drop_front(staged_micro, send_mu);
                steps_since_sync    = 0ULL;
                last_pool_sync_ms   = now_ms;
                next_pool_retry_ms  = 0ULL;
                pool_retry_failures = 0u;
            } else if (pool.solved_on_chain || pool.epoch_conflict) {
                printf("[pool] %s — halting cleanly!\n",
                       pool.epoch_conflict
                           ? "Target parameters updated (HTTP 409)"
                           : "Puzzle #140 reported SOLVED/HALTED");
                if (opts.supervisor_child) {
                    emit_sup_halt(sup_token, pool.epoch_conflict ? "epoch_conflict" : "solved");
                }
                break;
            } else {
                if (acc_mu > 0u) queue_drop_front(staged_micro, acc_mu);
                pool_retry_failures++;
                uint64_t retry_delay = kng_pool_retry_backoff_ms(
                    pool_retry_failures, now_ms ^ gopts.rng_seed);
                next_pool_retry_ms = now_ms + retry_delay;
            }
        }

        /* Poll /api/status every 60s to auto-halt if Puzzle #140 solved on-chain (also refreshes version_info) */
        if (!opts.dry_run && (now_ms - last_status_ms >= 60000ULL)) {
            bool solved = false;
            if (kng_pool_check_status(&pool, &solved) && solved) {
                printf("[pool] Puzzle #140 reported SOLVED by pool/on-chain — halting cleanly!\n");
                if (opts.supervisor_child) {
                    emit_sup_halt(sup_token, "solved");
                }
                break;
            }
            last_status_ms = now_ms;
        }

        /* Periodic client version check (every KNG_VERSION_CHECK_INTERVAL_SEC = 3600s) & update notices */
        if (!opts.dry_run && !opts.offline_bench && !opts.no_update_check) {
            if (now_ms - last_version_check_ms >= (uint64_t)KNG_VERSION_CHECK_INTERVAL_SEC * 1000ULL) {
                (void)kng_pool_check_client_version(&pool);
                last_version_check_ms = now_ms;
            }
            if (pool.version_info.available &&
                (pool.version_info.update_available || pool.version_info.below_minimum)) {
                uint64_t notice_interval_ms = pool.version_info.below_minimum
                    ? 300000ULL
                    : ((uint64_t)KNG_UPDATE_NOTICE_INTERVAL_SEC * 1000ULL);
                if (last_update_notice_ms == 0ULL ||
                    (now_ms - last_update_notice_ms >= notice_interval_ms)) {
                    kng_sup_print_update_notice(&pool.version_info);
                    last_update_notice_ms = now_ms;
                }
            }
        }

        /* Streamed atomic local checkpoint every ckpt_interval_sec (default 600s, 0=exit only; ~28 MiB RAM) */
        if (!opts.offline_bench && opts.ckpt_interval_sec > 0u &&
            (now_ms - last_ckpt_save_ms >= (uint64_t)opts.ckpt_interval_sec * 1000ULL)) {
            if (save_checkpoint_streaming(vt, gpu_ctx, ckpt_path, &ckpt_meta, pts_words, meta_words)) {
                last_ckpt_save_ms = now_ms;
            }
        }
    }

    /* Graceful shutdown: save streamed atomic checkpoint & flush any staged DPs */
    if (tui) {
        kng_tui_set_banner(tui, "Graceful shutdown — saving checkpoint & flushing DPs...", false);
    }
    kng_tui_logf(tui, KNG_TUI_LOG_INFO, "exit", "Graceful shutdown initiated...");
    if (!opts.offline_bench && !runtime_error) {
        if (save_checkpoint_streaming(vt, gpu_ctx, ckpt_path, &ckpt_meta, pts_words, meta_words)) {
            kng_tui_logf(tui, KNG_TUI_LOG_SUCCESS, "exit", "Atomic checkpoint saved to %s.", ckpt_path);
        }
    }
    if (!opts.dry_run && !pool.solved_on_chain && !pool.epoch_conflict) {
        do {
            size_t send_dp = (staged_dps->count > KNG_API_MAX_DPS_PER_REQ) ? KNG_API_MAX_DPS_PER_REQ : staged_dps->count;
            size_t send_mu = (staged_micro->count > KNG_API_MAX_MICRO_DPS_PER_REQ) ? KNG_API_MAX_MICRO_DPS_PER_REQ : staged_micro->count;
            bool is_final_batch = (staged_dps->count <= send_dp && staged_micro->count <= send_mu);
            size_t acc_dp = 0, acc_mu = 0;
            bool flush_ok = kng_pool_submit_checkpoint(
                &pool, &puzzle, steps_since_sync, 0.0, is_final_batch,
                staged_dps->items, send_dp, staged_micro->items, send_mu,
                &acc_dp, &acc_mu);
            if (pool.last_steps_accepted) {
                steps_since_sync = 0ULL;
            }
            if (pool.last_confirmed_dp_mask != 0ULL) {
                queue_drop_masked(staged_dps, send_dp, pool.last_confirmed_dp_mask);
                if (!opts.offline_bench) {
                    (void)kng_pending_dps_save(ckpt_path, puzzle.puzzle_id, ckpt_epoch,
                                               staged_dps->items, staged_dps->count);
                }
            }
            if (!flush_ok) {
                if (acc_mu > 0u) queue_drop_front(staged_micro, acc_mu);
                break;
            }
            if (send_dp > 0 || send_mu > 0) {
                printf("[exit] Final flush OK: sent=%zu DP / %zu uDP -> pool-verified=%zu DP / %zu uDP\n",
                       send_dp, send_mu, acc_dp, acc_mu);
            }
            queue_drop_front(staged_micro, send_mu);
            steps_since_sync = 0ULL;
        } while (staged_dps->count > 0 || staged_micro->count > 0);
    }
    if (!opts.offline_bench && !opts.dry_run && staged_dps->count > 0u) {
        if (kng_pending_dps_save(ckpt_path, puzzle.puzzle_id, ckpt_epoch,
                                 staged_dps->items, staged_dps->count)) {
            fprintf(stderr,
                    "[exit] WARNING: %zu staged Full DP(s) unconfirmed by pool; durably saved to %s.pending-dps for next startup.\n",
                    staged_dps->count, ckpt_path);
        } else {
            fprintf(stderr,
                    "[exit] WARNING: %zu staged Full DP(s) could not be confirmed by pool OR saved to %s.pending-dps!\n",
                    staged_dps->count, ckpt_path);
        }
    }

    if (tui) {
        kng_tui_stop(tui, runtime_error);
        kng_tui_destroy(tui);
        tui = NULL;
    }

    double elapsed_s = (double)(kng_monotonic_ms() - start_ms) / 1000.0;
    if (elapsed_s > 0.0) {
        double session_avg_gops = (double)session_steps / (elapsed_s * 1e9);
        if (resumed) {
            printf("[exit] Completed %llu session steps in %.2f s (avg %.3f Gops/s, DPs=%llu, uDPs=%llu) | "
                   "cumulative=%llu steps (DPs=%llu, uDPs=%llu)\n",
                   (unsigned long long)session_steps, elapsed_s, session_avg_gops,
                   (unsigned long long)session_dps,
                   (unsigned long long)session_micro_dps,
                   (unsigned long long)ckpt_meta.total_steps,
                   (unsigned long long)ckpt_meta.total_dps,
                   (unsigned long long)ckpt_meta.total_micro_dps);
        } else {
            printf("[exit] Completed %llu steps in %.2f s (avg %.3f Gops/s, DPs=%llu, uDPs=%llu)\n",
                   (unsigned long long)session_steps, elapsed_s, session_avg_gops,
                   (unsigned long long)session_dps,
                   (unsigned long long)session_micro_dps);
        }
        if (opts.supervisor_child) {
            double duty_pct = (strcmp(vt->engine_name, "cpu") == 0) ? 100.0 : (wd.current_duty * 100.0);
            emit_sup_metric(sup_token, session_avg_gops, ckpt_meta.total_steps, session_steps,
                            ckpt_meta.total_dps, ckpt_meta.total_micro_dps,
                            &wd.last_telemetry, est_vram_mib, duty_pct, last_slice_ms, "exiting");
        }
    }
    if (opts.offline_bench && in_steady && steady_slices > 0u && steady_active_sec > 0.0) {
        double steady_wall_sec = monotonic_sec() - steady_start_sec;
        double active_gops     = (double)steady_steps / (steady_active_sec * 1e9);
        double kern_gops       = (steady_kern_ms > 0.0) ? ((double)steady_steps / (steady_kern_ms * 1e6)) : 0.0;
        double balanced_gops   = (steady_wall_sec > 0.0) ? ((double)steady_steps / (steady_wall_sec * 1e9)) : 0.0;
        double avg_slice_ms    = steady_kern_ms / (double)steady_slices;
        double avg_power_w     = (steady_power_n > 0u) ? (steady_power_sum / (double)steady_power_n) : 0.0;
        printf("[bench] active_gops_s=%.4f kern_gops_s=%.4f balanced_gops_s=%.4f "
               "avg_slice_ms=%.2f max_slice_ms=%.2f steps_per_disp=%u slices=%u "
               "max_temp_c=%d avg_power_w=%.2f walkers=%u\n",
               active_gops, kern_gops, balanced_gops,
               avg_slice_ms, steady_max_slice, steps_per_dispatch, steady_slices,
               steady_max_temp, avg_power_w, num_walkers);
    }

    free(staged_dps);
    free(staged_micro);
    kng_watchdog_shutdown(&wd);
    vt->destroy(gpu_ctx);
    kng_file_lock_release(&ckpt_lock);
    kng_free_tables(&tables);
    return runtime_error ? 1 : 0;
}
