#include "protocol.h"

#ifndef KNG_EMBEDDED_K13_PATH
#define KNG_EMBEDDED_K13_PATH "assets/sched_xiii_bal_7200_nb128.k13"
#endif

#if defined(KNG_EMBEDDED_K13_HEADER)
#include KNG_EMBEDDED_K13_HEADER
const uint8_t *kng_embedded_k13_bytes(size_t *out_len) {
    if (out_len) {
        *out_len = kng_embedded_k13_len;
    }
    return kng_embedded_k13_data;
}
#elif defined(__APPLE__)
__asm__(
    ".section __DATA,__const\n"
    ".balign 8\n"
    ".globl _kng_embedded_k13_start\n"
    "_kng_embedded_k13_start:\n"
    ".incbin \"" KNG_EMBEDDED_K13_PATH "\"\n"
    ".globl _kng_embedded_k13_end\n"
    "_kng_embedded_k13_end:\n"
    ".text\n"
);
extern const uint8_t kng_embedded_k13_start[];
extern const uint8_t kng_embedded_k13_end[];

const uint8_t *kng_embedded_k13_bytes(size_t *out_len) {
    if (out_len) {
        *out_len = (size_t)(kng_embedded_k13_end - kng_embedded_k13_start);
    }
    return kng_embedded_k13_start;
}
#elif defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
__asm__(
    ".section .rodata\n"
    ".balign 8\n"
    ".globl kng_embedded_k13_start\n"
    "kng_embedded_k13_start:\n"
    ".incbin \"" KNG_EMBEDDED_K13_PATH "\"\n"
    ".globl kng_embedded_k13_end\n"
    "kng_embedded_k13_end:\n"
    ".section .note.GNU-stack,\"\",@progbits\n"
    ".text\n"
);
extern const uint8_t kng_embedded_k13_start[];
extern const uint8_t kng_embedded_k13_end[];

const uint8_t *kng_embedded_k13_bytes(size_t *out_len) {
    if (out_len) {
        *out_len = (size_t)(kng_embedded_k13_end - kng_embedded_k13_start);
    }
    return kng_embedded_k13_start;
}
#elif defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
__asm__(
    ".section .rdata,\"dr\"\n"
    ".balign 8\n"
    ".globl kng_embedded_k13_start\n"
    "kng_embedded_k13_start:\n"
    ".incbin \"" KNG_EMBEDDED_K13_PATH "\"\n"
    ".globl kng_embedded_k13_end\n"
    "kng_embedded_k13_end:\n"
    ".text\n"
);
extern const uint8_t kng_embedded_k13_start[];
extern const uint8_t kng_embedded_k13_end[];

const uint8_t *kng_embedded_k13_bytes(size_t *out_len) {
    if (out_len) {
        *out_len = (size_t)(kng_embedded_k13_end - kng_embedded_k13_start);
    }
    return kng_embedded_k13_start;
}
#else
const uint8_t *kng_embedded_k13_bytes(size_t *out_len) {
    if (out_len) *out_len = 0u;
    return NULL;
}
#endif
