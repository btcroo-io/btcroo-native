#ifndef KNG_SAFETY_NVML_H
#define KNG_SAFETY_NVML_H

#include "safety_watchdog.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Process-wide cached read-only NVML telemetry poller (zero per-poll dlopen/nvmlInit).
 * Lazily initializes NVML once per process, caches per-GPU device handles, and falls back
 * cleanly when NVML is unavailable. */
bool kng_nvml_telemetry_poll_cached(
    int device_idx,
    const char *pci_bus_id,
    kng_telemetry_t *out_tel
);

/* Cleanly shuts down the process-wide cached NVML handle (thread-safe, idempotent). */
void kng_nvml_telemetry_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* KNG_SAFETY_NVML_H */
