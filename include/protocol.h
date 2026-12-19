#ifndef KNG_PROTOCOL_H
#define KNG_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Locked BTCroo Protocol Constants (100% Parity with stack1-poc/protocol.ts)
 * Public-Key-Known Interval DLP: Q = k*G verified, N = 2^139.
 * ============================================================================ */

#define KNG_PUZZLE_ID                   "puzzle-140"
#define KNG_EPOCH                       "p140-v4"
#define KNG_NEXT_PUZZLE_ID              "puzzle-145"
#define KNG_PUZZLE_ADDR                 "1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo"
#define KNG_DEMO_BTC_ADDRESS            "bc1q5l2ur80xdry7774esfmp5vwswx7z2qsaulnhpu"
#define KNG_DEFAULT_POOL_URL            "https://api.btcroo.io"
#define KNG_SCHEDULE_FILENAME           "sched_xiii_bal_7200_nb128.k13"

#ifndef KNG_NATIVE_CLIENT_VERSION
#define KNG_NATIVE_CLIENT_VERSION       "0.5.0"
#endif
#define KNG_VERSION_CHECK_INTERVAL_SEC  3600u
#define KNG_UPDATE_NOTICE_INTERVAL_SEC  1800u

/* Pinned Pool Ed25519 Receipt Verification Key */
#define KNG_RECEIPT_KEY_ID              "ed25519-bb29dcf63868a542"
#define KNG_RECEIPT_PUBKEY_B64          "Ze/RBrEcyRpXn39ORpAcP1vKR3BuoJSzPO9OhC4CtCw="
#define KNG_RECEIPT_PUBKEY_HEX          "65efd106b11cc91a579f7f4e46901c3f5bca47706ea094b33cef4e842e02b42c"

#define KNG_BIT_WIDTH                   140u
#define KNG_PUBKEY_COMPRESSED_HEX \
    "031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640"

/* Disjoint DP Predicate on Fe256 words d[5], d[4] */
#define KNG_DP_SHIFT_X2                 81u  /* 40.5 * 2 */
#define KNG_DP_THRESH_HI                0u
#define KNG_DP_THRESH_LO                0x00b504f3u

/* Native Micro-DP Tier: 2^36 (trail continues uninterrupted!) */
#define KNG_MICRO_DP_NATIVE_SHIFT       36u
#define KNG_MICRO_DP_NATIVE_HI          0u
#define KNG_MICRO_DP_NATIVE_LO          0x10000000u

/* Universal Jump Parameters (p140-v4 Wormhole V2: 16 main + 4 esc + 32 brent, k_shift = 0) */
#define KNG_MODULUS_L                   7200u
#define KNG_JUMP_COUNT                  16u
#define KNG_ESCAPE_COUNT                4u
#define KNG_BRENT_COUNT                 32u
#define KNG_HOT_JUMP_TOT                (KNG_JUMP_COUNT + KNG_ESCAPE_COUNT)
#define KNG_LUT_TOT                     (KNG_HOT_JUMP_TOT + KNG_BRENT_COUNT)
#define KNG_GWIN_ENTRIES                (24u * 256u)
#define KNG_UNIVERSAL_JUMP_MAX_MULT_HEX "56cb485f6f831c85a824a127"
#define KNG_UNIVERSAL_JUMP_MAX_MULT_HI  0x0000000056cb485fULL
#define KNG_UNIVERSAL_JUMP_MAX_MULT_LO  0x6f831c85a824a127ULL
#define KNG_UNIVERSAL_JUMP_SEED_HEX     "9988776655442f02"
#define KNG_UNIVERSAL_JUMP_SEED         0x9988776655442f02ULL

/* Design XIII K13B Schedule & LUT layout constants */
#define KNG_K13B_MAGIC                  0x4233314bu /* "K13B" little-endian */
#define KNG_SCHED_HEADER_WORDS          (16u + 16u * 6u + 6u + 6u + 1024u)
#define KNG_LUT_WORDS                   110720u
#define KNG_GIBBS_OVERHANG_ALPHA        2.0

/* Canonical Min-X Stateless Cycle Exit Walker Metadata SoA Layout (22 planes) */
#define KNG_WALKER_PTS_WORDS_PER_WALKER 32u /* 8 vec4<u32>: wx(2), wy(2), wz(2), pref(2) */
#define KNG_WALKER_META_WORDS           22u

#define KNG_PTS_WX                      0u
#define KNG_PTS_WY                      2u
#define KNG_PTS_WLAM                    2u
#define KNG_PTS_WZ                      4u
#define KNG_PTS_PREF                    6u

#define KNG_META_DL0                    0u
#define KNG_META_DL1                    1u
#define KNG_META_DL2                    2u
#define KNG_META_DL3                    3u
#define KNG_META_FLAGS                  4u
#define KNG_META_RARE_0                 5u  /* tort_s_lo / anchor_lo */
#define KNG_META_RARE_1                 6u  /* tort_s_hi / anchor_hi */
#define KNG_META_RARE_2                 7u  /* tort_f_lo / min_x_lo  */
#define KNG_META_RARE_3                 8u  /* tort_f_hi / min_x_hi  */
#define KNG_META_RARE_4                 9u  /* mode0: blam[15:0]|reentry[20:16]|bpow[31:27]; mode1/2: cy_steps[15:0]|reentry[20:16] */
#define KNG_META_RARE_5                 10u /* trl_lo */
#define KNG_META_RARE_6                 11u /* trl_hi */
#define KNG_META_RARE_7                 12u /* prev_cmin_lo */
#define KNG_META_RARE_8                 13u /* prev_cmin_hi */
#define KNG_META_S0_0                   14u
#define KNG_META_S0_1                   15u
#define KNG_META_S0_2                   16u
#define KNG_META_S0_3                   17u
#define KNG_META_S0_4                   18u
#define KNG_META_S0_5                   19u
#define KNG_META_RNG_LO                 20u
#define KNG_META_RNG_HI                 21u

/* Canonical Min-X Walker Modes (bits 0..2 of META_FLAGS) */
#define KNG_MODE_NORM                   0u
#define KNG_MODE_CANON_FIND             1u
#define KNG_MODE_CANON_SEEK             2u
#define KNG_MODE_DEAD                   3u
#define KNG_MODE_CANON_ESC              4u

/* Walker allocation & checkpoint bounds (supports up to 256M GPU walkers) */
#define KNG_MAX_GPU_WALKERS             (1u << 28u)

/* Output ring capacity per dispatch: disjoint Full-DP [0..127] and Micro-DP [128..511] */
#define KNG_MAX_DPS_PER_DISPATCH        512u
#define KNG_FULL_DP_RING_CAP            128u
#define KNG_MICRO_DP_RING_CAP           384u

/* HTTP transport limits */
#define KNG_HTTP_MAX_RESP_BYTES         (1024u * 1024u)

/* API caps matching cf-worker edge limits */
#define KNG_API_MAX_DPS_PER_REQ         32u
#define KNG_API_MAX_MICRO_DPS_PER_REQ   16u

/* Basic 256-bit / 192-bit / 128-bit integer containers (little-endian 32-bit limbs) */
typedef struct {
    uint32_t d[8];
} kng_fe256_t;

typedef struct {
    uint32_t w[6];
} kng_s192_t;

typedef struct {
    uint32_t w[4];
} kng_u128_t;

typedef struct {
    kng_fe256_t x;
    kng_fe256_t y;
    uint32_t inf;
} kng_affine_t;

typedef struct {
    kng_fe256_t x;
    kng_fe256_t y;
    kng_fe256_t z;
    uint32_t inf;
} kng_jac_t;

/* Exact GPU/Host DP Record (20 uint32_t words = 80 bytes, 16-byte aligned) */
typedef struct {
    kng_fe256_t x;       /* 8 words */
    kng_s192_t  s;       /* 6 words */
    int32_t     a_cur;   /* 1 word: {-9,-3,-1,0,1,3,9} */
    uint32_t    walker_id;
    uint32_t    steps_lo;
    uint32_t    steps_hi;
    uint32_t    is_micro; /* 0 = Full DP, 1 = Native Micro-DP */
    uint32_t    pad1;
} kng_dp_record_t;

typedef struct {
    uint32_t dp_count;
    uint32_t ord_steps;
    uint32_t esc_steps;
    uint32_t brent_steps;
    uint32_t seed_steps;
    uint32_t ovf_respawns;
    uint32_t micro_count;
    uint32_t pad1;
    kng_dp_record_t dps[KNG_MAX_DPS_PER_DISPATCH];
} kng_output_ring_t;

typedef struct {
    char     puzzle_id[32];
    char     epoch[64];
    char     address[64];
    char     pubkey_hex[68];
    uint32_t bit_width;
    double   dp_shift;
    uint32_t dp_thresh_hi;
    uint32_t dp_thresh_lo;
    uint32_t micro_dp_hi;
    uint32_t micro_dp_lo;
    uint32_t modulus_L;
    uint32_t jump_count;
    uint32_t escape_count;
    uint32_t brent_count;
    uint64_t universal_max_mult_hi;
    uint64_t universal_max_mult_lo;
    uint64_t universal_seed;
    bool     has_universal_jump;
    double   expected_ops;
} kng_puzzle_config_t;

typedef struct {
    uint32_t L;
    uint32_t R;
    uint32_t K;
    uint32_t NbT;
    uint32_t NbW;
    uint32_t S;
    uint32_t NV;
    uint32_t tame_mode;
    double   bar_div;
    double   wild_half_span;
    bool     from_k13b;
} kng_sched_meta_t;

typedef struct {
    uint32_t         *lut_words;     /* KNG_LUT_WORDS u32s */
    size_t            lut_word_count;
    uint32_t         *sched_words;   /* KNG_SCHED_HEADER_WORDS + 2*S*NV + tot_rflat */
    size_t            sched_word_count;
    float            *tau_edges;     /* S + 1 entries */
    size_t            tau_edge_count;
    kng_sched_meta_t  meta;
    kng_affine_t      species_pts[4]; /* index 0=inf, 1=Q0, 2=3*Q0, 3=9*Q0 */
} kng_tables_t;

/* Portable __host__ __device__ annotation for header helpers used by CUDA */
#if defined(__CUDACC__)
#  define KNG_HD __host__ __device__
#else
#  define KNG_HD
#endif

/* p140-v4 Wormhole V2 META_FLAGS bit-packing (exact CUDA/CPU/WebGPU/WASM ABI):
 *   bits [0..2]   (3b): mode (0=NORM, 1=CANON_FIND, 2=CANON_SEEK, 3=DEAD, 4=CANON_ESC)
 *   bit  [3]      (1b): step_neg (0 => y^+ = -(J_y[i_cur] + lam*(x - J_x[i_cur])), 1 => +(...))
 *   bit  [4]      (1b): eps_neg (cumulative scalar/species negation relative to spawn (a0, s0))
 *   bits [5..9]   (5b): a0 + 16 (species in {-9,-3,-1,0,1,3,9})
 *   bits [10..11] (2b): esc_att (0..3 consecutive 2-cycle escape counter)
 *   bits [12..17] (6b): i_cur (0..51 jump index that produced (wx, wlam))
 *   bits [18..23] (6b): j_next (0..51 pre-selected next jump index)
 *   bit  [30]     (1b): needs_proj (1 while spawned point is unprojected Jacobian)
 */
KNG_HD static inline uint32_t kng_pack_flags_wh(
    uint32_t mode,
    uint32_t step_neg,
    uint32_t eps_neg,
    int32_t  a0,
    uint32_t esc_att,
    uint32_t i_cur,
    uint32_t j_next,
    uint32_t needs_proj
) {
    uint32_t a_enc = (uint32_t)(a0 + 16) & 0x1fu;
    return (mode & 0x7u)
         | ((step_neg & 0x1u) << 3u)
         | ((eps_neg & 0x1u) << 4u)
         | (a_enc << 5u)
         | ((esc_att & 0x3u) << 10u)
         | ((i_cur & 0x3fu) << 12u)
         | ((j_next & 0x3fu) << 18u)
         | ((needs_proj & 0x1u) << 30u);
}

KNG_HD static inline uint32_t kng_dead_flags(void) {
    return kng_pack_flags_wh(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u, 0u, 0u);
}

KNG_HD static inline uint32_t kng_flag_mode(uint32_t f)       { return f & 0x7u; }
KNG_HD static inline uint32_t kng_flag_step_neg(uint32_t f)   { return (f >> 3u) & 0x1u; }
KNG_HD static inline uint32_t kng_flag_eps_neg(uint32_t f)    { return (f >> 4u) & 0x1u; }
KNG_HD static inline int32_t  kng_flag_a0(uint32_t f)         { return (int32_t)((f >> 5u) & 0x1fu) - 16; }
KNG_HD static inline uint32_t kng_flag_esc_att(uint32_t f)    { return (f >> 10u) & 0x3u; }
KNG_HD static inline uint32_t kng_flag_i_cur(uint32_t f)      { return (f >> 12u) & 0x3fu; }
KNG_HD static inline uint32_t kng_flag_j_next(uint32_t f)     { return (f >> 18u) & 0x3fu; }
KNG_HD static inline uint32_t kng_flag_needs_proj(uint32_t f) { return (f >> 30u) & 0x1u; }

KNG_HD static inline uint32_t kng_wh_main_j(uint32_t x2, uint32_t x3) {
    return (x2 ^ (x3 * 0x9e3779b9u)) & (KNG_JUMP_COUNT - 1u);
}

KNG_HD static inline uint32_t kng_wh_esc_j(uint32_t x0, uint32_t x1, uint32_t esc_att) {
    return KNG_JUMP_COUNT + (((x0 ^ (x1 * 0x9e3779b9u)) + esc_att) & (KNG_ESCAPE_COUNT - 1u));
}

KNG_HD static inline uint32_t kng_wh_brent_j(uint32_t x0, uint32_t x1, uint32_t reentry) {
    return KNG_HOT_JUMP_TOT + (((x0 ^ (x1 * 0x2545f491u)) + reentry) & (KNG_BRENT_COUNT - 1u));
}

KNG_HD static inline uint64_t kng_wh_state64(uint32_t x0, uint32_t x1, uint32_t j_next, uint32_t esc_att) {
    return (((uint64_t)x1) << 32)
         | (uint64_t)(x0 & ~0x1ffu)
         | ((uint64_t)(esc_att & 0x3u) << 7)
         | (uint64_t)(j_next & 0x7fu);
}

/* Exact MSB quotient canonicalization predicate: y <= (p - 1)/2 = 0x7FFFFFFF...FFFFFFFF_7FFFFE17 */
KNG_HD static inline bool kng_fe_le_half_p(const kng_fe256_t *y) {
    if (y->d[7] != 0x7fffffffu) return y->d[7] < 0x7fffffffu;
    for (int i = 6; i >= 1; --i) {
        if (y->d[i] != 0xffffffffu) return true;
    }
    return y->d[0] <= 0x7ffffe17u;
}

KNG_HD static inline bool kng_is_thresh_hit(const kng_fe256_t *x, uint32_t hi, uint32_t lo) {
    return (x->d[5] < hi) || (x->d[5] == hi && x->d[4] < lo);
}

/* Host secp256k1 & utility API (src/secp256k1_host.c) */
void kng_puzzle_default_140(kng_puzzle_config_t *cfg);
void kng_fe_zero(kng_fe256_t *r);
void kng_fe_one(kng_fe256_t *r);
bool kng_fe_is_zero(const kng_fe256_t *a);
bool kng_fe_eq(const kng_fe256_t *a, const kng_fe256_t *b);
int  kng_fe_cmp(const kng_fe256_t *a, const kng_fe256_t *b);
void kng_fe_add(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b);
void kng_fe_sub(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b);
void kng_fe_neg(kng_fe256_t *r, const kng_fe256_t *a);
void kng_fe_mul(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b);
void kng_fe_sqr(kng_fe256_t *r, const kng_fe256_t *a);
void kng_fe_inv(kng_fe256_t *r, const kng_fe256_t *a);
void kng_fe_batch_inv(kng_fe256_t *out, const kng_fe256_t *in, size_t n);
bool kng_fe_from_hex(kng_fe256_t *out, const char *hex);
void kng_fe_to_hex(char out65[65], const kng_fe256_t *a);

void kng_s192_zero(kng_s192_t *r);
bool kng_s192_is_neg(const kng_s192_t *a);
bool kng_s192_is_zero(const kng_s192_t *a);
void kng_s192_neg(kng_s192_t *r, const kng_s192_t *a);
void kng_s192_add(kng_s192_t *r, const kng_s192_t *a, const kng_s192_t *b);
void kng_s192_mul_u32(kng_s192_t *r, const kng_s192_t *a, uint32_t m);
void kng_s192_reconstruct(kng_s192_t *out, const kng_s192_t *s0, uint32_t eps_neg, const kng_u128_t *dl, uint32_t L);
void kng_s192_to_signed_hex(char out64[64], const kng_s192_t *s);
bool kng_s192_from_signed_hex(kng_s192_t *out, const char *hex);

void kng_u128_add(kng_u128_t *r, const kng_u128_t *a, const kng_u128_t *b);
void kng_u128_neg(kng_u128_t *r, const kng_u128_t *a);

void kng_secp_gen_g(kng_affine_t *g);
void kng_jac_double(kng_jac_t *r, const kng_jac_t *p);
void kng_jac_madd(kng_jac_t *r, const kng_jac_t *p, const kng_affine_t *q);
void kng_affine_add(kng_affine_t *r, const kng_affine_t *a, const kng_affine_t *b);
void kng_batch_jac_to_affine(kng_affine_t *out, const kng_jac_t *in, size_t n);
void kng_scalar_mul_u256(kng_affine_t *out, const kng_fe256_t *k, const kng_affine_t *base);
void kng_scalar_mul_s192(kng_affine_t *out, const kng_s192_t *s, const kng_affine_t *base);
bool kng_decompress_pubkey(kng_affine_t *out, const char *compressed_hex);
bool kng_build_species_points(kng_affine_t out_sp[4], const char *pubkey_hex, uint32_t bit_width);
bool kng_build_species_points_from_blinded(kng_affine_t out_sp[4], const char blinded_hex[3][68]);
bool kng_verify_dp_invariant(
    const kng_affine_t species_pts[4],
    const kng_fe256_t *x,
    const kng_s192_t *s,
    int32_t a_cur
);
void kng_wh_load_jump(
    const uint32_t *lut,
    uint32_t j,
    kng_fe256_t *out_jx,
    kng_fe256_t *out_jy,
    kng_u128_t *out_jm
);
bool kng_wh_bootstrap_affine(
    const uint32_t *lut,
    const kng_fe256_t *x_in,
    const kng_fe256_t *y_in,
    kng_fe256_t *out_wx,
    kng_fe256_t *out_wlam,
    uint32_t *out_eps_neg,
    uint32_t *out_i_cur,
    uint32_t *out_j_next
);
bool kng_wh_reconstruct_y_plus(
    const uint32_t *lut,
    const kng_fe256_t *wx,
    const kng_fe256_t *wlam,
    uint32_t i_cur,
    uint32_t step_neg,
    kng_fe256_t *out_y_plus
);
bool kng_verify_wh_state_invariant(
    const uint32_t *lut,
    const kng_affine_t species_pts[4],
    const kng_fe256_t *wx,
    const kng_fe256_t *wlam,
    const kng_s192_t *s0,
    const kng_u128_t *dl,
    uint32_t flags,
    uint32_t L
);
void kng_wh_ref_step_rare(
    uint32_t *io_mode,
    uint32_t *io_j_next,
    uint32_t *r0, uint32_t *r1, uint32_t *r2, uint32_t *r3,
    uint32_t *r4, uint32_t *r5, uint32_t *r6, uint32_t *r7, uint32_t *r8,
    uint32_t cur_x0, uint32_t cur_x1, uint32_t esc_att,
    bool do_rare, uint64_t max_trail_ticks
);
void kng_wh_ref_step_one(
    kng_fe256_t *io_wx,
    kng_fe256_t *io_wlam,
    kng_u128_t *io_dl,
    uint32_t *io_flags,
    uint32_t *r0, uint32_t *r1, uint32_t *r2, uint32_t *r3,
    uint32_t *r4, uint32_t *r5, uint32_t *r6, uint32_t *r7, uint32_t *r8,
    const uint32_t *lut,
    bool do_rare,
    uint64_t max_trail_ticks,
    kng_fe256_t *out_dp_x,
    kng_u128_t *out_dp_dl,
    uint32_t *out_dp_eps_neg
);

/* Jump Table & Schedule Builder API (src/jump_table.c) */
bool kng_build_tables_with_blinded(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *k13_bytes,
    size_t k13_len,
    const char *species_policy,
    const char blinded_hex[3][68]
);
bool kng_build_tables_from_file_with_blinded(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const char *k13_path,
    const char *species_policy,
    const char blinded_hex[3][68]
);
bool kng_build_tables_with_policy(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *k13_bytes,
    size_t k13_len,
    const char *species_policy
);
bool kng_build_tables_from_file_with_policy(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const char *k13_path,
    const char *species_policy
);
bool kng_build_tables(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *k13_bytes,
    size_t k13_len
);
bool kng_build_tables_from_file(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const char *k13_path
);
void kng_free_tables(kng_tables_t *tables);
const uint8_t *kng_embedded_k13_bytes(size_t *out_len);
uint32_t kng_stage_for_tau(const kng_tables_t *tables, double tau);
void kng_calibrated_tame_hub_halfwidth(
    kng_fe256_t *out,
    uint32_t n_bits,
    uint32_t dp_shift_x2,
    uint32_t L
);

/* Bitcoin Address Validator & SHA-256 API (src/btc_addr.c) */
void kng_sha256(uint8_t out32[32], const uint8_t *data, size_t len);
bool kng_btc_address_valid(const char *address);
bool kng_btc_address_normalize(char *out, size_t out_cap, const char *address);

/* Atomic Local Checkpoint API (src/checkpoint.c) */
#define KNG_CKPT_CHUNK_WALKERS          131072u
#define KNG_MAX_PENDING_DPS             4096u

typedef enum {
    KNG_PENDING_DPS_OK             = 0,
    KNG_PENDING_DPS_EPOCH_MISMATCH = 1,
    KNG_PENDING_DPS_CORRUPT        = 2
} kng_pending_dps_status_t;

typedef struct {
    char     puzzle_id[32];
    char     epoch[64];
    uint32_t num_walkers;
    uint64_t batch_base;
    uint64_t total_steps;
    uint64_t total_dps;
    uint64_t total_micro_dps;
} kng_checkpoint_meta_t;

typedef bool (*kng_ckpt_chunk_cb_t)(
    void *user,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_buf,
    uint32_t *meta_buf
);

typedef struct {
    intptr_t handle;
    char     lock_path[528];
    bool     locked;
} kng_file_lock_t;

uint32_t kng_crc32c(uint32_t init_crc, const uint8_t *data, size_t len);
bool kng_checkpoint_format_epoch(
    char *out,
    size_t out_cap,
    const char *base_epoch,
    bool has_blinded_targets,
    uint32_t cohort_id,
    const char blinded_hex[3][68]
);
bool kng_checkpoint_peek(
    const char *path,
    const char *expected_puzzle_id,
    const char *expected_epoch,
    kng_checkpoint_meta_t *out_meta
);
bool kng_checkpoint_save(
    const char *path,
    const kng_checkpoint_meta_t *meta,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count
);
bool kng_checkpoint_load(
    const char *path,
    const char *expected_puzzle_id,
    const char *expected_epoch,
    kng_checkpoint_meta_t *out_meta,
    uint32_t **out_pts_words,
    size_t *out_pts_word_count,
    uint32_t **out_meta_words,
    size_t *out_meta_word_count
);
bool kng_checkpoint_save_streamed(
    const char *path,
    const kng_checkpoint_meta_t *meta,
    kng_ckpt_chunk_cb_t read_chunk_cb,
    void *user
);
bool kng_checkpoint_load_streamed(
    const char *path,
    const char *expected_puzzle_id,
    const char *expected_epoch,
    kng_checkpoint_meta_t *out_meta,
    kng_ckpt_chunk_cb_t write_chunk_cb,
    void *user
);
bool kng_file_lock_acquire(kng_file_lock_t *lock, const char *target_path);
void kng_file_lock_release(kng_file_lock_t *lock);
bool kng_pending_dps_save(
    const char *ckpt_path,
    const char *puzzle_id,
    const char *epoch,
    const kng_dp_record_t *dps,
    size_t dp_count
);
kng_pending_dps_status_t kng_pending_dps_load(
    const char *ckpt_path,
    const char *expected_puzzle_id,
    const char *expected_epoch,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    size_t *out_count
);

/* Pool Client API (src/pool_client.c) */
typedef struct {
    bool available;
    bool update_available;
    bool below_minimum;
    char latest_version[32];
    char min_version[32];
    char download_url[256];
    char release_notes[256];
} kng_client_version_info_t;

typedef struct {
    char     lease_id[128];
    char     lease_token[256];
    char     species_policy[32];
    bool     has_blinded_targets;
    uint32_t cohort_id;
    char     blinded_species_hex[3][68];
} kng_pool_lease_info_t;

typedef struct {
    char     pool_url[256];
    char     owner[128];
    char     engine_name[32];
    char     lease_id[128];
    char     lease_token[256];
    char     species_policy[32];
    bool     has_blinded_targets;
    uint32_t cohort_id;
    char     blinded_species_hex[3][68];
    char     receipts_path[512];
    bool     dry_run;
    bool     allow_insecure_http;
    bool     solved_on_chain;
    bool     epoch_conflict;
    bool     last_steps_accepted;
    long     last_http_status;
    uint64_t verified_steps_total;
    uint64_t last_confirmed_dp_mask;
    kng_client_version_info_t version_info;
} kng_pool_client_t;

void kng_sanitize_log_ascii(char *dst, size_t dst_cap, const char *src, size_t max_src_len);
uint64_t kng_pool_retry_backoff_ms(uint32_t consecutive_failures, uint64_t jitter_seed);
bool kng_pool_parse_client_version_json(const char *json, kng_client_version_info_t *out);
bool kng_pool_parse_lease_response_json(const char *json, kng_pool_lease_info_t *out);

int kng_semver_compare(const char *a, const char *b);
bool kng_pool_init(
    kng_pool_client_t *client,
    const char *pool_url,
    const char *owner,
    const char *engine_name,
    const char *receipts_path,
    bool dry_run
);
bool kng_pool_init_with_opts(
    kng_pool_client_t *client,
    const char *pool_url,
    const char *owner,
    const char *engine_name,
    const char *receipts_path,
    bool dry_run,
    bool allow_insecure_http
);
bool kng_pool_acquire_lease(kng_pool_client_t *client, const kng_puzzle_config_t *puzzle);
bool kng_pool_submit_checkpoint(
    kng_pool_client_t *client,
    const kng_puzzle_config_t *puzzle,
    uint64_t steps_delta,
    double ops_per_sec,
    bool closing,
    const kng_dp_record_t *dps,
    size_t dp_count,
    const kng_dp_record_t *micro_dps,
    size_t micro_dp_count,
    size_t *out_accepted_dps,
    size_t *out_accepted_micro_dps
);
bool kng_pool_check_status(kng_pool_client_t *client, bool *out_puzzle_solved);
bool kng_pool_check_client_version(kng_pool_client_t *client);

#ifdef __cplusplus
}
#endif

#endif /* KNG_PROTOCOL_H */
