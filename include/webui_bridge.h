#ifndef KNG_WEBUI_BRIDGE_H
#define KNG_WEBUI_BRIDGE_H

#include "gpu_backend.h"
#include "protocol.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KNG_BRIDGE_DEFAULT_PORT         44240u
#define KNG_BRIDGE_TOKEN_BYTES          32u
#define KNG_BRIDGE_TOKEN_HEX_LEN        64u
#define KNG_BRIDGE_MAX_HTTP_BODY        (512u * 1024u)
#define KNG_BRIDGE_MAX_TRAILS           4096u
#define KNG_BRIDGE_DEADMAN_DEFAULT_MS   8000u

typedef struct {
    int32_t  species;
    char     s_hex[64];
    uint64_t steps;
} kng_bridge_trail_t;

typedef struct {
    uint16_t                port;               /* 1024..65535 (or 0 in unit tests for ephemeral port) */
    bool                    allow_dev_origin;   /* allow http://127.0.0.1:<any> and http://localhost:<any> */
    bool                    open_browser;       /* launch <webui_url>/#bridge=<port>:<token> on startup */
    char                    webui_url[256];     /* default "https://btcroo.io" */
    char                    pinned_address[128]; /* non-empty ONLY if user passed --address explicitly on CLI */
    char                    backend_name[16];   /* "auto", "cuda", "metal", "cpu", or "vulkan" */
    const kng_gpu_vtable_t *vt;                 /* resolved backend vtable (decouples bridge from CUDA stub) */
    uint32_t                device_index;       /* default 0 */
    uint32_t                req_walkers;        /* 0 = auto */
    uint32_t                deadman_timeout_ms; /* default 8000 */
    const char             *token_override_hex; /* NULL in prod (uses ~/.btcroo/bridge_token); set in tests */
    const char             *state_dir_override; /* NULL in prod (uses ~/.btcroo); set in tests */
    uint16_t               *out_bound_port;     /* optional: receives actual bound port for ephemeral tests */
    volatile int           *stop_flag;          /* external stop flag (e.g. test flag or main signal flag) */
} kng_bridge_config_t;

/* Constant-time 64-char hex token comparison (case-insensitive hex, zero early-exit). */
bool kng_bridge_ct_token_eq(const char *expected_64hex, const char *provided);

/* DNS-rebinding & CORS Origin validation. */
bool kng_bridge_validate_host(const char *host_hdr, uint16_t bound_port);
bool kng_bridge_validate_origin(const char *origin_hdr, bool allow_dev_origin, bool require_origin);

/* Convert browser CompactTrailState[] <-> canonical Wormhole V2 SoA walker ranges. */
size_t kng_bridge_seed_trails(
    const kng_tables_t *tables,
    const kng_puzzle_config_t *puzzle,
    const kng_bridge_trail_t *trails,
    size_t trail_count,
    uint64_t rng_seed,
    uint32_t *out_pts_words,
    uint32_t *out_meta_words
);

size_t kng_bridge_export_trails(
    const kng_tables_t *tables,
    const kng_puzzle_config_t *puzzle,
    const uint32_t *meta_words,
    uint32_t walker_count,
    kng_bridge_trail_t *out_trails,
    size_t max_out
);

/* Run blocking loopback HTTP/1.1 + SSE bridge server until *stop_flag != 0. Returns 0 on clean exit. */
int kng_bridge_run(const kng_bridge_config_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* KNG_WEBUI_BRIDGE_H */
