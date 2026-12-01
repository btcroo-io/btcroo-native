#include "gpu_backend.h"
#include "protocol.h"
#include "safety_watchdog.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Kangaroo Native GPU Client CLI (Wave 38 — Puzzle #140 Class B)
 *   - Pluggable GPU backend (`cuda` for NVIDIA sm_75..sm_120, `vulkan` AMD stub)
 *   - Ironclad read-only NVML thermal watchdog + WDDM TDR <= 28ms slice cap
 *   - Atomic local checkpoint.bin every 60s (0 cloud trail bandwidth)
 *   - Verified pool checkpoints (Full 2^40.5 DPs + Native 2^36 Micro-DPs)
 *   - Graceful SIGINT/SIGTERM: finishes <= 28ms slice, saves checkpoint, flushes DPs
 * ============================================================================ */

static volatile sig_atomic_t g_stop_requested = 0;

static void handle_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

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
static const kng_gpu_vtable_t CUDA_DISABLED_VTABLE = {
    "cuda", cuda_stub_list, cuda_stub_create, cuda_stub_destroy,
    cuda_stub_up, cuda_stub_dn, cuda_stub_sp, cuda_stub_wk, cuda_stub_ly
};
const kng_gpu_vtable_t *kng_cuda_backend_vtable(void) { return &CUDA_DISABLED_VTABLE; }
#endif

typedef struct {
    char                    address[128];
    char                    pool_url[256];
    char                    schedule_path[512];
    char                    checkpoint_path[512];
    char                    receipts_path[512];
    char                    backend_name[32];
    char                    device_name[128];
    int32_t                 device_index;
    kng_safety_profile_id_t profile_id;
    bool                    accept_rig_mode;
    int32_t                 max_temp_c;
    bool                    allow_battery;
    uint32_t                num_walkers;
    bool                    dry_run;
    bool                    offline_bench;
    uint32_t                bench_seconds;
    bool                    selftest;
    bool                    list_devices;
} cli_opts_t;

static void print_usage(const char *prog) {
    printf(
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --address <btc>       Mainnet BTC payout address (Bech32/Bech32m/Base58Check)\n"
        "  --profile <name>      Safety profile: eco | balanced (default) | high | rig\n"
        "  --i-accept-rig-mode   Required explicit acknowledgement for 'rig' (95%% / 84C)\n"
        "  --max-temp <C>        Lower thermal hard-pause ceiling (55..profile max)\n"
        "  --allow-battery       Allow running on laptop battery power\n"
        "  --backend <name>      GPU backend: cuda (default) | vulkan\n"
        "  --device <idx>        GPU index (default: 0)\n"
        "  --device-name <str>   Select GPU by substring match (e.g. \"2070\")\n"
        "  --list-devices        List detected GPUs and exit\n"
        "  --walkers <N>         Override walker count (0 = GPU optimal default)\n"
        "  --pool <url>          Pool API base URL (default: %s)\n"
        "  --schedule <path>     Path to %s\n"
        "  --checkpoint <path>   Local atomic checkpoint path (default: checkpoint.bin)\n"
        "  --receipts <path>     Local Ed25519 receipt log (default: receipts.jsonl)\n"
        "  --dry-run             Offline mode (zero network requests, local walk only)\n"
        "  --offline-bench [sec] Run timed offline GPU benchmark (default: 15s)\n"
        "  --selftest            Run quick host crypto/address/watchdog self-test & exit\n"
        "  -h, --help            Show this help message\n",
        prog, KNG_DEFAULT_POOL_URL, KNG_SCHEDULE_FILENAME
    );
}

static bool parse_args(int argc, char **argv, cli_opts_t *o) {
    memset(o, 0, sizeof(*o));
    snprintf(o->address, sizeof(o->address), "%s", KNG_DEMO_BTC_ADDRESS);
    snprintf(o->pool_url, sizeof(o->pool_url), "%s", KNG_DEFAULT_POOL_URL);
    snprintf(o->schedule_path, sizeof(o->schedule_path), "%s", KNG_SCHEDULE_FILENAME);
    snprintf(o->checkpoint_path, sizeof(o->checkpoint_path), "checkpoint.bin");
    snprintf(o->receipts_path, sizeof(o->receipts_path), "receipts.jsonl");
    snprintf(o->backend_name, sizeof(o->backend_name), "cuda");
    o->device_index  = -1;
    o->profile_id    = KNG_PROFILE_BALANCED;
    o->bench_seconds = 15u;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            exit(0);
        } else if (strcmp(arg, "--address") == 0 && i + 1 < argc) {
            snprintf(o->address, sizeof(o->address), "%s", argv[++i]);
        } else if (strcmp(arg, "--pool") == 0 && i + 1 < argc) {
            snprintf(o->pool_url, sizeof(o->pool_url), "%s", argv[++i]);
        } else if (strcmp(arg, "--schedule") == 0 && i + 1 < argc) {
            snprintf(o->schedule_path, sizeof(o->schedule_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--checkpoint") == 0 && i + 1 < argc) {
            snprintf(o->checkpoint_path, sizeof(o->checkpoint_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--receipts") == 0 && i + 1 < argc) {
            snprintf(o->receipts_path, sizeof(o->receipts_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--backend") == 0 && i + 1 < argc) {
            snprintf(o->backend_name, sizeof(o->backend_name), "%s", argv[++i]);
        } else if (strcmp(arg, "--device") == 0 && i + 1 < argc) {
            o->device_index = (int32_t)atoi(argv[++i]);
        } else if (strcmp(arg, "--device-name") == 0 && i + 1 < argc) {
            snprintf(o->device_name, sizeof(o->device_name), "%s", argv[++i]);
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
            o->max_temp_c = (int32_t)atoi(argv[++i]);
        } else if (strcmp(arg, "--allow-battery") == 0) {
            o->allow_battery = true;
        } else if (strcmp(arg, "--walkers") == 0 && i + 1 < argc) {
            o->num_walkers = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--dry-run") == 0) {
            o->dry_run = true;
        } else if (strcmp(arg, "--offline-bench") == 0) {
            o->offline_bench = true;
            o->dry_run = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                o->bench_seconds = (uint32_t)strtoul(argv[++i], NULL, 10);
            }
        } else if (strcmp(arg, "--selftest") == 0) {
            o->selftest = true;
        } else if (strcmp(arg, "--list-devices") == 0) {
            o->list_devices = true;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg);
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
    if (kng_watchdog_init(&wd, KNG_PROFILE_RIG, false, 0, false, NULL, 0)) {
        fprintf(stderr, "[selftest] FAIL: rig profile should fail without --i-accept-rig-mode!\n");
        return 1;
    }
    if (!kng_watchdog_init(&wd, KNG_PROFILE_BALANCED, false, 0, false, NULL, 0)) {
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

static void interruptible_sleep(uint32_t ms) {
    uint32_t rem = ms;
    while (rem > 0u && !g_stop_requested) {
        uint32_t chunk = (rem > 100u) ? 100u : rem;
        kng_sleep_ms(chunk);
        rem -= chunk;
    }
}

typedef struct {
    kng_dp_record_t items[1024];
    size_t          count;
} dp_stage_queue_t;

static void queue_push(dp_stage_queue_t *q, const kng_dp_record_t *recs, size_t n) {
    for (size_t i = 0; i < n && q->count < 1024u; ++i) {
        q->items[q->count++] = recs[i];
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

int main(int argc, char **argv) {
    cli_opts_t opts;
    if (!parse_args(argc, argv, &opts)) {
        print_usage(argv[0]);
        return 1;
    }

    if (opts.selftest) {
        return run_quick_selftest();
    }

    const kng_gpu_vtable_t *vt = (strcmp(opts.backend_name, "vulkan") == 0)
        ? kng_vulkan_amd_backend_vtable()
        : kng_cuda_backend_vtable();

    if (opts.list_devices) {
        kng_gpu_device_info_t devs[16];
        int n = vt->list_devices(devs, 16);
        printf("Detected %d '%s' GPU(s):\n", n, vt->engine_name);
        for (int i = 0; i < n; ++i) {
            printf("  [%d] %s | sm_%u%u | %u SMs | %.2f GiB VRAM | PCI %s | rec_walkers=%u\n",
                   devs[i].device_index, devs[i].name,
                   devs[i].compute_major, devs[i].compute_minor,
                   devs[i].sm_count, (double)devs[i].vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   devs[i].pci_bus_id, devs[i].recommended_walkers);
        }
        return 0;
    }

    /* Validate & normalize Bitcoin payout address BEFORE touching GPU or pool! */
    char owner_norm[128];
    if (!kng_btc_address_normalize(owner_norm, sizeof(owner_norm), opts.address)) {
        fprintf(stderr,
                "[error] Invalid Bitcoin mainnet payout address: \"%s\"\n"
                "[error] Refusing to start so no work is credited to a mistyped address.\n",
                opts.address);
        return 1;
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    kng_puzzle_config_t puzzle;
    kng_puzzle_default_140(&puzzle);

    printf("[init] Kangaroo Native Client (epoch=%s, puzzle=%s)\n", puzzle.epoch, puzzle.puzzle_id);
    printf("[init] Payout address: %s (%s)\n", owner_norm, opts.dry_run ? "DRY-RUN" : opts.pool_url);

    kng_tables_t tables;
    if (!kng_build_tables_from_file(&tables, &puzzle, opts.schedule_path)) {
        fprintf(stderr, "[error] Failed to construct Design XIII LUT/schedule.\n");
        return 1;
    }
    printf("[init] Tables ready: 512/64/32 LUT (k_shift=0), schedule=%s (S=%u, NV=%u, barDiv=%.2f)\n",
           tables.meta.from_k13b ? "design-xiii-k13b" : "fallback-flat",
           tables.meta.S, tables.meta.NV, tables.meta.bar_div);

    kng_gpu_init_opts_t gopts;
    memset(&gopts, 0, sizeof(gopts));
    gopts.device_index       = opts.device_index;
    gopts.device_name_substr = opts.device_name[0] ? opts.device_name : NULL;
    gopts.num_walkers        = opts.num_walkers;
    gopts.rng_seed           = kng_monotonic_ms() ^ 0x9e3779b97f4a7c15ULL;
    gopts.enable_micro_dp    = true;

    kng_gpu_device_info_t dev_info;
    memset(&dev_info, 0, sizeof(dev_info));
    void *gpu_ctx = vt->create(&gopts, &puzzle, &tables, &dev_info);
    if (!gpu_ctx) {
        kng_free_tables(&tables);
        return 1;
    }

    uint32_t num_walkers = 0;
    size_t pts_words = 0, meta_words = 0;
    vt->get_layout(gpu_ctx, &num_walkers, &pts_words, &meta_words);
    printf("[gpu] Selected [%d] %s (PCI %s, %u SMs) | walkers=%u\n",
           dev_info.device_index, dev_info.name, dev_info.pci_bus_id,
           dev_info.sm_count, num_walkers);

    kng_watchdog_t wd;
    if (!kng_watchdog_init(&wd, opts.profile_id, opts.accept_rig_mode, opts.max_temp_c,
                           opts.allow_battery, dev_info.pci_bus_id, dev_info.device_index)) {
        vt->destroy(gpu_ctx);
        kng_free_tables(&tables);
        return 1;
    }
    printf("[safety] Profile '%s': max_duty=%.0f%% target<=%dC pause>=%dC slice<=%.0fms (TDR-safe)\n",
           wd.profile.name, wd.profile.max_duty * 100.0,
           wd.profile.target_temp_c, wd.profile.hard_pause_c, wd.profile.target_slice_ms);

    kng_pool_client_t pool;
    kng_pool_init(&pool, opts.pool_url, owner_norm, vt->engine_name, opts.receipts_path, opts.dry_run);
    if (!kng_pool_acquire_lease(&pool, &puzzle)) {
        fprintf(stderr, "[pool] Initial lease acquisition failed — exiting cleanly.\n");
        kng_watchdog_shutdown(&wd);
        vt->destroy(gpu_ctx);
        kng_free_tables(&tables);
        return 1;
    }

    /* Try resuming atomic local checkpoint.bin */
    kng_checkpoint_meta_t ckpt_meta;
    memset(&ckpt_meta, 0, sizeof(ckpt_meta));
    snprintf(ckpt_meta.puzzle_id, sizeof(ckpt_meta.puzzle_id), "%s", puzzle.puzzle_id);
    snprintf(ckpt_meta.epoch, sizeof(ckpt_meta.epoch), "%s", puzzle.epoch);
    ckpt_meta.num_walkers = num_walkers;

    bool resumed = false;
    {
        uint32_t *r_pts = NULL, *r_meta = NULL;
        size_t r_pts_n = 0, r_meta_n = 0;
        kng_checkpoint_meta_t loaded;
        if (!opts.offline_bench &&
            kng_checkpoint_load(opts.checkpoint_path, puzzle.puzzle_id, puzzle.epoch,
                                &loaded, &r_pts, &r_pts_n, &r_meta, &r_meta_n)) {
            if (loaded.num_walkers == num_walkers &&
                vt->upload_state(gpu_ctx, r_pts, r_pts_n, r_meta, r_meta_n, loaded.batch_base)) {
                ckpt_meta = loaded;
                resumed = true;
                printf("[ckpt] Resumed %s (walkers=%u, total_steps=%llu, dps=%llu)\n",
                       opts.checkpoint_path, num_walkers,
                       (unsigned long long)ckpt_meta.total_steps,
                       (unsigned long long)ckpt_meta.total_dps);
            }
            free(r_pts);
            free(r_meta);
        }
    }

    if (!resumed) {
        double spawn_ms = 0.0;
        if (!vt->spawn_step(gpu_ctx, 0u, &spawn_ms)) {
            fprintf(stderr, "[gpu] Initial walker spawn failed.\n");
            kng_watchdog_shutdown(&wd);
            vt->destroy(gpu_ctx);
            kng_free_tables(&tables);
            return 1;
        }
        printf("[gpu] Spawned %u fresh walkers in %.2f ms (separate from walk slices)\n",
               num_walkers, spawn_ms);
    }

    uint32_t *ckpt_pts_buf  = (uint32_t *)malloc(pts_words * sizeof(uint32_t));
    uint32_t *ckpt_meta_buf = (uint32_t *)malloc(meta_words * sizeof(uint32_t));
    dp_stage_queue_t staged_dps   = { .count = 0 };
    dp_stage_queue_t staged_micro = { .count = 0 };

    uint32_t steps_per_dispatch = 16u;
    uint64_t start_ms           = kng_monotonic_ms();
    uint64_t last_ckpt_save_ms  = start_ms;
    uint64_t last_pool_sync_ms  = start_ms;
    uint64_t last_status_ms     = start_ms;
    uint64_t last_log_ms        = start_ms;
    uint64_t steps_since_sync   = 0ULL;
    uint64_t steps_since_log    = 0ULL;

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
            fprintf(stderr, "[safety] PAUSED (%s) temp=%dC fan=%d%% — waiting safely...\n",
                    reason, wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct);
            interruptible_sleep(1000u);
            continue;
        }

        double tau = (puzzle.expected_ops > 0.0)
            ? ((double)pool.verified_steps_total / puzzle.expected_ops) : 0.0;
        uint32_t stage = kng_stage_for_tau(&tables, tau);

        kng_dp_record_t slice_dps[KNG_MAX_DPS_PER_DISPATCH];
        kng_dp_record_t slice_micro[KNG_MAX_DPS_PER_DISPATCH];
        kng_dispatch_stats_t st;
        memset(&st, 0, sizeof(st));

        if (!vt->walk_slice(gpu_ctx, steps_per_dispatch, stage,
                            slice_dps, KNG_MAX_DPS_PER_DISPATCH,
                            slice_micro, KNG_MAX_DPS_PER_DISPATCH, &st)) {
            fprintf(stderr, "[gpu] walk_slice failed — stopping cleanly.\n");
            break;
        }

        uint64_t slice_steps = st.ord_steps + st.esc_steps + st.brent_steps;
        ckpt_meta.total_steps     += slice_steps;
        ckpt_meta.total_dps       += st.dp_count;
        ckpt_meta.total_micro_dps += st.micro_dp_count;
        steps_since_sync          += slice_steps;
        steps_since_log           += slice_steps;

        queue_push(&staged_dps, slice_dps, st.dp_count);
        queue_push(&staged_micro, slice_micro, st.micro_dp_count);

        /* Tune steps_per_dispatch to enforce <= 28ms WDDM TDR slice cap */
        steps_per_dispatch = kng_watchdog_tune_steps(&wd, steps_per_dispatch, st.slice_ms, 1u, 1024u);

        /* Duty-cycle rest to enforce profile thermal/power cap */
        double rest_ms = kng_watchdog_rest_ms(&wd, st.slice_ms);
        if (rest_ms >= 1.0) {
            interruptible_sleep((uint32_t)rest_ms);
        }

        now_ms = kng_monotonic_ms();

        /* Periodic telemetry line every 5s */
        if (now_ms - last_log_ms >= 5000ULL) {
            double dt = (double)(now_ms - last_log_ms) / 1000.0;
            double gops = (dt > 0.0) ? ((double)steps_since_log / (dt * 1e9)) : 0.0;
            printf("[walk] %.3f Gops/s | slice=%.1fms (steps=%u) | duty=%.0f%% | temp=%dC fan=%d%% | DPs=%llu uDPs=%llu\n",
                   gops, st.slice_ms, steps_per_dispatch, wd.current_duty * 100.0,
                   wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct,
                   (unsigned long long)ckpt_meta.total_dps,
                   (unsigned long long)ckpt_meta.total_micro_dps);
            fflush(stdout);
            steps_since_log = 0ULL;
            last_log_ms = now_ms;
        }

        /* Pool checkpoint submission (immediately if Full DP found, or every 30s) */
        if (!opts.dry_run && (staged_dps.count > 0 || staged_micro.count > 0 || (now_ms - last_pool_sync_ms >= 30000ULL))) {
            double dt = (double)(now_ms - last_pool_sync_ms) / 1000.0;
            double ops_s = (dt > 0.0) ? ((double)steps_since_sync / dt) : 0.0;
            size_t send_dp = (staged_dps.count > KNG_API_MAX_DPS_PER_REQ) ? KNG_API_MAX_DPS_PER_REQ : staged_dps.count;
            size_t send_mu = (staged_micro.count > KNG_API_MAX_MICRO_DPS_PER_REQ) ? KNG_API_MAX_MICRO_DPS_PER_REQ : staged_micro.count;
            size_t acc_dp = 0, acc_mu = 0;
            if (kng_pool_submit_checkpoint(&pool, &puzzle, steps_since_sync, ops_s, false,
                                           staged_dps.items, send_dp, staged_micro.items, send_mu,
                                           &acc_dp, &acc_mu)) {
                if (send_dp > 0 || send_mu > 0) {
                    printf("[pool] Checkpoint OK: sent=%zu DP / %zu uDP -> Edge-verified=%zu DP / %zu uDP\n",
                           send_dp, send_mu, acc_dp, acc_mu);
                    fflush(stdout);
                }
                queue_drop_front(&staged_dps, send_dp);
                queue_drop_front(&staged_micro, send_mu);
                steps_since_sync = 0ULL;
                last_pool_sync_ms = now_ms;
            }
        }

        /* Poll /api/status every 60s to auto-halt if Puzzle #140 solved on-chain */
        if (!opts.dry_run && (now_ms - last_status_ms >= 60000ULL)) {
            bool solved = false;
            if (kng_pool_check_status(&pool, &solved) && solved) {
                printf("[pool] Puzzle #140 reported SOLVED on-chain/hive — halting cleanly!\n");
                break;
            }
            last_status_ms = now_ms;
        }

        /* Atomic local checkpoint.bin every 60s (0 cloud trail bandwidth) */
        if (!opts.offline_bench && ckpt_pts_buf && ckpt_meta_buf && (now_ms - last_ckpt_save_ms >= 60000ULL)) {
            if (vt->download_state(gpu_ctx, ckpt_pts_buf, pts_words, ckpt_meta_buf, meta_words, &ckpt_meta.batch_base)) {
                if (kng_checkpoint_save(opts.checkpoint_path, &ckpt_meta,
                                        ckpt_pts_buf, pts_words, ckpt_meta_buf, meta_words)) {
                    last_ckpt_save_ms = now_ms;
                }
            }
        }
    }

    /* Graceful shutdown: save atomic checkpoint.bin & flush any staged DPs */
    printf("[exit] Graceful shutdown initiated...\n");
    if (!opts.offline_bench && ckpt_pts_buf && ckpt_meta_buf) {
        if (vt->download_state(gpu_ctx, ckpt_pts_buf, pts_words, ckpt_meta_buf, meta_words, &ckpt_meta.batch_base)) {
            if (kng_checkpoint_save(opts.checkpoint_path, &ckpt_meta,
                                    ckpt_pts_buf, pts_words, ckpt_meta_buf, meta_words)) {
                printf("[exit] Atomic checkpoint saved to %s.\n", opts.checkpoint_path);
            }
        }
    }
    if (!opts.dry_run) {
        while (staged_dps.count > 0 || staged_micro.count > 0 || steps_since_sync > 0) {
            size_t send_dp = (staged_dps.count > KNG_API_MAX_DPS_PER_REQ) ? KNG_API_MAX_DPS_PER_REQ : staged_dps.count;
            size_t send_mu = (staged_micro.count > KNG_API_MAX_MICRO_DPS_PER_REQ) ? KNG_API_MAX_MICRO_DPS_PER_REQ : staged_micro.count;
            size_t acc_dp = 0, acc_mu = 0;
            if (!kng_pool_submit_checkpoint(&pool, &puzzle, steps_since_sync, 0.0, true,
                                            staged_dps.items, send_dp, staged_micro.items, send_mu,
                                            &acc_dp, &acc_mu)) {
                break;
            }
            queue_drop_front(&staged_dps, send_dp);
            queue_drop_front(&staged_micro, send_mu);
            steps_since_sync = 0ULL;
            if (staged_dps.count == 0 && staged_micro.count == 0) break;
        }
    }

    double elapsed_s = (double)(kng_monotonic_ms() - start_ms) / 1000.0;
    if (elapsed_s > 0.0) {
        printf("[exit] Completed %llu steps in %.2f s (avg %.3f Gops/s, DPs=%llu, uDPs=%llu)\n",
               (unsigned long long)ckpt_meta.total_steps, elapsed_s,
               (double)ckpt_meta.total_steps / (elapsed_s * 1e9),
               (unsigned long long)ckpt_meta.total_dps,
               (unsigned long long)ckpt_meta.total_micro_dps);
    }

    free(ckpt_pts_buf);
    free(ckpt_meta_buf);
    kng_watchdog_shutdown(&wd);
    vt->destroy(gpu_ctx);
    kng_free_tables(&tables);
    return 0;
}
