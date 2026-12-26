#ifndef KNG_VK_COMMON_GLSL
#define KNG_VK_COMMON_GLSL

/* ============================================================================
 * BTCroo Puzzle #140 (p140-v4 Wormhole V2) — Pure 32-bit GLSL 450 Common Core
 *
 * ZERO uint64_t / shaderInt64, ZERO GL_KHR_shader_subgroup_* extensions.
 * Uses only core GLSL 450 built-ins (uaddCarry, usubBorrow, umulExtended,
 * findMSB, uintBitsToFloat, atomicAdd) for 100% bit-exact parity across
 * AMD RDNA 2/3/4, CDNA Wave64, Linux RADV, NVIDIA Vulkan, and MoltenVK.
 * ============================================================================ */

const uint K_SOL_LO              = 977u;

const uint KNG_JUMP_COUNT        = 16u;
const uint KNG_ESCAPE_COUNT      = 4u;
const uint KNG_BRENT_COUNT       = 32u;
const uint KNG_HOT_JUMP_TOT      = 20u;
const uint KNG_LUT_TOT           = 52u;
const uint KNG_SCHED_HDR         = 1148u;

const uint KNG_META_DL0          = 0u;
const uint KNG_META_DL1          = 1u;
const uint KNG_META_DL2          = 2u;
const uint KNG_META_DL3          = 3u;
const uint KNG_META_FLAGS        = 4u;
const uint KNG_META_RARE_0       = 5u;
const uint KNG_META_RARE_1       = 6u;
const uint KNG_META_RARE_2       = 7u;
const uint KNG_META_RARE_3       = 8u;
const uint KNG_META_RARE_4       = 9u;
const uint KNG_META_RARE_5       = 10u;
const uint KNG_META_RARE_6       = 11u;
const uint KNG_META_RARE_7       = 12u;
const uint KNG_META_RARE_8       = 13u;
const uint KNG_META_S0_0         = 14u;
const uint KNG_META_S0_1         = 15u;
const uint KNG_META_S0_2         = 16u;
const uint KNG_META_S0_3         = 17u;
const uint KNG_META_S0_4         = 18u;
const uint KNG_META_S0_5         = 19u;
const uint KNG_META_RNG_LO       = 20u;
const uint KNG_META_RNG_HI       = 21u;

const uint KNG_MODE_NORM         = 0u;
const uint KNG_MODE_CANON_FIND   = 1u;
const uint KNG_MODE_CANON_SEEK   = 2u;
const uint KNG_MODE_DEAD         = 3u;
const uint KNG_MODE_CANON_ESC    = 4u;

const uint KNG_FULL_DP_RING_CAP  = 128u;
const uint KNG_MICRO_DP_RING_CAP = 384u;

/* ==================== Struct Definitions ==================== */

struct Fe256 {
    uint d[8];
};

struct S192 {
    uint w[6];
};

struct JacPt {
    Fe256 x;
    Fe256 y;
    Fe256 z;
    uint inf;
};

struct DivSteps15Out {
    int delta;
    int u;
    int v;
    int q;
    int r;
};

/* Exact 80-byte std430 layout matching kng_dp_record_t in protocol.h */
struct DpRecord {
    uint x[8];
    uint s[6];
    int  a_cur;
    uint walker_id;
    uint steps_lo;
    uint steps_hi;
    uint is_micro;
    uint pad1;
};

/* ==================== Unified Descriptor Set 0 & Push Constants ==================== */

layout(std430, set = 0, binding = 0) buffer PtsBuf {
    uvec4 pts_u4[];
};

layout(std430, set = 0, binding = 1) buffer MetaBuf {
    uint meta[];
};

layout(std430, set = 0, binding = 2) readonly buffer LutBuf {
    uint lut[];
};

layout(std430, set = 0, binding = 3) readonly buffer SchedBuf {
    uint sched[];
};

layout(std430, set = 0, binding = 4) buffer RingBuf {
    uint dp_count;
    uint ord_steps;
    uint esc_steps;
    uint brent_steps;
    uint seed_steps;
    uint ovf_respawns;
    uint micro_count;
    uint pad1;
    DpRecord dps[512];
} dp_ring;

/* Exact 96-byte (24 uint32) layout matching kng_vk_params_t in vulkan_abi.h */
layout(push_constant) uniform VkParams {
    uint num_walkers;        /* offset  0 */
    uint steps_per_dispatch; /* offset  4 */
    uint dp_thresh_hi;       /* offset  8 */
    uint dp_thresh_lo;       /* offset 12 */
    uint micro_dp_hi;        /* offset 16 */
    uint micro_dp_lo;        /* offset 20 */
    uint enable_micro_dp;    /* offset 24 */
    uint k_br_mask;          /* offset 28 */
    uint batch_base_lo;      /* offset 32 */
    uint batch_base_hi;      /* offset 36 */
    uint max_trail_ticks_lo; /* offset 40 */
    uint max_trail_ticks_hi; /* offset 44 */
    uint sched_L;            /* offset 48 */
    uint sched_R;            /* offset 52 */
    uint sched_NbT;          /* offset 56 */
    uint sched_NbW;          /* offset 60 */
    uint sched_S;            /* offset 64 */
    uint sched_NV;           /* offset 68 */
    uint sched_tame_mode;    /* offset 72 */
    uint stage;              /* offset 76 */
    uint mark_offset;        /* offset 80 */
    uint mark_count;         /* offset 84 */
    uint spawn_offset;       /* offset 88 */
    uint spawn_count;        /* offset 92 */
} params;

/* ==================== Emulated 64-bit & 128-bit Unsigned Arithmetic ==================== */

uvec2 u64_add(uvec2 a, uvec2 b) {
    uint c;
    uint lo = uaddCarry(a.x, b.x, c);
    uint hi = a.y + b.y + c;
    return uvec2(lo, hi);
}

uvec2 u64_sub(uvec2 a, uvec2 b) {
    uint bw;
    uint lo = usubBorrow(a.x, b.x, bw);
    uint hi = a.y - b.y - bw;
    return uvec2(lo, hi);
}

bool u64_eq(uvec2 a, uvec2 b) {
    return (a.x == b.x) && (a.y == b.y);
}

bool u64_lt(uvec2 a, uvec2 b) {
    return (a.y < b.y) || ((a.y == b.y) && (a.x < b.x));
}

bool u64_is_zero(uvec2 a) {
    return (a.x | a.y) == 0u;
}

uvec2 u64_shl(uvec2 a, uint k) {
    if (k == 0u) return a;
    if (k >= 32u) return uvec2(0u, a.x << (k - 32u));
    return uvec2(a.x << k, (a.y << k) | (a.x >> (32u - k)));
}

uvec2 u64_shr(uvec2 a, uint k) {
    if (k == 0u) return a;
    if (k >= 32u) return uvec2(a.y >> (k - 32u), 0u);
    return uvec2((a.x >> k) | (a.y << (32u - k)), a.y >> k);
}

uvec2 u64_mul(uvec2 a, uvec2 b) {
    uint msb, lsb;
    umulExtended(a.x, b.x, msb, lsb);
    uint hi = msb + (a.x * b.y) + (a.y * b.x);
    return uvec2(lsb, hi);
}

uvec4 u128_add(uvec4 a, uvec4 b) {
    uint c0, c1, c2, t;
    uint r0 = uaddCarry(a.x, b.x, c0);
    uint r1 = uaddCarry(a.y, b.y, c1);
    r1 = uaddCarry(r1, c0, t);
    c1 |= t;
    uint r2 = uaddCarry(a.z, b.z, c2);
    r2 = uaddCarry(r2, c1, t);
    c2 |= t;
    uint r3 = a.w + b.w + c2;
    return uvec4(r0, r1, r2, r3);
}

uvec4 u128_neg(uvec4 a) {
    uint c0, c1, c2;
    uint r0 = uaddCarry(~a.x, 1u, c0);
    uint r1 = uaddCarry(~a.y, c0, c1);
    uint r2 = uaddCarry(~a.z, c1, c2);
    uint r3 = ~a.w + c2;
    return uvec4(r0, r1, r2, r3);
}

uint u32_mulhi(uint x, uint y) {
    uint msb, lsb;
    umulExtended(x, y, msb, lsb);
    return msb;
}

/* ==================== Flag & Index Helpers ==================== */

int shl_i32(int x, uint k) {
    return int(uint(x) << k);
}

uint kng_pack_flags_wh(
    uint mode, uint step_neg, uint eps_neg, int a0,
    uint esc_att, uint i_cur, uint j_next, uint needs_proj
) {
    uint a_enc = uint(a0 + 16) & 0x1Fu;
    return (mode & 0x7u)
         | ((step_neg & 0x1u) << 3u)
         | ((eps_neg & 0x1u) << 4u)
         | (a_enc << 5u)
         | ((esc_att & 0x3u) << 10u)
         | ((i_cur & 0x3Fu) << 12u)
         | ((j_next & 0x3Fu) << 18u)
         | ((needs_proj & 0x1u) << 30u);
}

uint kng_dead_flags() {
    return kng_pack_flags_wh(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u, 0u, 0u);
}

uint kng_flag_mode(uint f)     { return f & 0x7u; }
uint kng_flag_step_neg(uint f) { return (f >> 3u) & 0x1u; }
uint kng_flag_eps_neg(uint f)  { return (f >> 4u) & 0x1u; }
int  kng_flag_a0(uint f)       { return int((f >> 5u) & 0x1Fu) - 16; }
uint kng_flag_esc_att(uint f)  { return (f >> 10u) & 0x3u; }
uint kng_flag_i_cur(uint f)    { return (f >> 12u) & 0x3Fu; }
uint kng_flag_j_next(uint f)   { return (f >> 18u) & 0x3Fu; }

uint kng_wh_main_j(uint x2, uint x3) {
    return (x2 ^ (x3 * 0x9E3779B9u)) & (KNG_JUMP_COUNT - 1u);
}

uint kng_wh_esc_j(uint x0, uint x1, uint esc_att) {
    return KNG_JUMP_COUNT + (((x0 ^ (x1 * 0x9E3779B9u)) + esc_att) & (KNG_ESCAPE_COUNT - 1u));
}

uint kng_wh_brent_j(uint x0, uint x1, uint reentry) {
    return KNG_HOT_JUMP_TOT + (((x0 ^ (x1 * 0x2545F491u)) + reentry) & (KNG_BRENT_COUNT - 1u));
}

uvec2 kng_wh_state64(uint x0, uint x1, uint j_next, uint esc_att) {
    uint lo = (x0 & ~0x1FFu) | ((esc_att & 0x3u) << 7u) | (j_next & 0x7Fu);
    return uvec2(lo, x1);
}

/* ==================== 8x32-bit Pure-u32 Solinas Field Arithmetic ==================== */

Fe256 fe_zero() {
    Fe256 r;
    r.d[0] = 0u; r.d[1] = 0u; r.d[2] = 0u; r.d[3] = 0u;
    r.d[4] = 0u; r.d[5] = 0u; r.d[6] = 0u; r.d[7] = 0u;
    return r;
}

Fe256 fe_one() {
    Fe256 r;
    r.d[0] = 1u; r.d[1] = 0u; r.d[2] = 0u; r.d[3] = 0u;
    r.d[4] = 0u; r.d[5] = 0u; r.d[6] = 0u; r.d[7] = 0u;
    return r;
}

bool fe_is_zero(Fe256 a) {
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] | a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;
}

bool fe_eq(Fe256 a, Fe256 b) {
    return ((a.d[0] ^ b.d[0]) | (a.d[1] ^ b.d[1]) | (a.d[2] ^ b.d[2]) | (a.d[3] ^ b.d[3]) |
            (a.d[4] ^ b.d[4]) | (a.d[5] ^ b.d[5]) | (a.d[6] ^ b.d[6]) | (a.d[7] ^ b.d[7])) == 0u;
}

int fe_cmp(Fe256 a, Fe256 b) {
    if (a.d[7] != b.d[7]) return (a.d[7] < b.d[7]) ? -1 : 1;
    if (a.d[6] != b.d[6]) return (a.d[6] < b.d[6]) ? -1 : 1;
    if (a.d[5] != b.d[5]) return (a.d[5] < b.d[5]) ? -1 : 1;
    if (a.d[4] != b.d[4]) return (a.d[4] < b.d[4]) ? -1 : 1;
    if (a.d[3] != b.d[3]) return (a.d[3] < b.d[3]) ? -1 : 1;
    if (a.d[2] != b.d[2]) return (a.d[2] < b.d[2]) ? -1 : 1;
    if (a.d[1] != b.d[1]) return (a.d[1] < b.d[1]) ? -1 : 1;
    if (a.d[0] != b.d[0]) return (a.d[0] < b.d[0]) ? -1 : 1;
    return 0;
}

Fe256 fe_norm(Fe256 a) {
    if (a.d[7] != 0xFFFFFFFFu) return a;
    if ((a.d[2] & a.d[3] & a.d[4] & a.d[5] & a.d[6]) != 0xFFFFFFFFu) return a;
    uint c0, c1, c2;
    uint s0 = uaddCarry(a.d[0], K_SOL_LO, c0);
    uint s1 = uaddCarry(a.d[1], 1u, c1);
    s1 = uaddCarry(s1, c0, c2);
    if ((c1 | c2) != 0u) {
        Fe256 r;
        r.d[0] = s0; r.d[1] = s1;
        r.d[2] = 0u; r.d[3] = 0u; r.d[4] = 0u; r.d[5] = 0u; r.d[6] = 0u; r.d[7] = 0u;
        return r;
    }
    return a;
}

Fe256 fe_add(Fe256 a, Fe256 b) {
    uint c, c1, c2, t;
    uint r0 = uaddCarry(a.d[0], b.d[0], c);
    t = uaddCarry(a.d[1], b.d[1], c1); uint r1 = uaddCarry(t, c, c2); c = c1 | c2;
    t = uaddCarry(a.d[2], b.d[2], c1); uint r2 = uaddCarry(t, c, c2); c = c1 | c2;
    t = uaddCarry(a.d[3], b.d[3], c1); uint r3 = uaddCarry(t, c, c2); c = c1 | c2;
    t = uaddCarry(a.d[4], b.d[4], c1); uint r4 = uaddCarry(t, c, c2); c = c1 | c2;
    t = uaddCarry(a.d[5], b.d[5], c1); uint r5 = uaddCarry(t, c, c2); c = c1 | c2;
    t = uaddCarry(a.d[6], b.d[6], c1); uint r6 = uaddCarry(t, c, c2); c = c1 | c2;
    t = uaddCarry(a.d[7], b.d[7], c1); uint r7 = uaddCarry(t, c, c2); c = c1 | c2;
    if (c != 0u) {
        uint fc, fc1, fc2, nf;
        r0 = uaddCarry(r0, K_SOL_LO, fc);
        t  = uaddCarry(r1, 1u, fc1); r1 = uaddCarry(t, fc, fc2); fc = fc1 | fc2;
        r2 = uaddCarry(r2, fc, nf); fc = nf;
        r3 = uaddCarry(r3, fc, nf); fc = nf;
        r4 = uaddCarry(r4, fc, nf); fc = nf;
        r5 = uaddCarry(r5, fc, nf); fc = nf;
        r6 = uaddCarry(r6, fc, nf); fc = nf;
        r7 = r7 + fc;
    }
    Fe256 r;
    r.d[0] = r0; r.d[1] = r1; r.d[2] = r2; r.d[3] = r3;
    r.d[4] = r4; r.d[5] = r5; r.d[6] = r6; r.d[7] = r7;
    return fe_norm(r);
}

Fe256 fe_sub(Fe256 a, Fe256 b) {
    uint bw, b1, b2, t;
    uint r0 = usubBorrow(a.d[0], b.d[0], bw);
    t = usubBorrow(a.d[1], b.d[1], b1); uint r1 = usubBorrow(t, bw, b2); bw = b1 | b2;
    t = usubBorrow(a.d[2], b.d[2], b1); uint r2 = usubBorrow(t, bw, b2); bw = b1 | b2;
    t = usubBorrow(a.d[3], b.d[3], b1); uint r3 = usubBorrow(t, bw, b2); bw = b1 | b2;
    t = usubBorrow(a.d[4], b.d[4], b1); uint r4 = usubBorrow(t, bw, b2); bw = b1 | b2;
    t = usubBorrow(a.d[5], b.d[5], b1); uint r5 = usubBorrow(t, bw, b2); bw = b1 | b2;
    t = usubBorrow(a.d[6], b.d[6], b1); uint r6 = usubBorrow(t, bw, b2); bw = b1 | b2;
    t = usubBorrow(a.d[7], b.d[7], b1); uint r7 = usubBorrow(t, bw, b2); bw = b1 | b2;
    if (bw != 0u) {
        uint qb, qb1, qb2, nq;
        r0 = usubBorrow(r0, K_SOL_LO, qb);
        t  = usubBorrow(r1, 1u, qb1); r1 = usubBorrow(t, qb, qb2); qb = qb1 | qb2;
        r2 = usubBorrow(r2, qb, nq); qb = nq;
        r3 = usubBorrow(r3, qb, nq); qb = nq;
        r4 = usubBorrow(r4, qb, nq); qb = nq;
        r5 = usubBorrow(r5, qb, nq); qb = nq;
        r6 = usubBorrow(r6, qb, nq); qb = nq;
        r7 = r7 - qb;
    }
    Fe256 r;
    r.d[0] = r0; r.d[1] = r1; r.d[2] = r2; r.d[3] = r3;
    r.d[4] = r4; r.d[5] = r5; r.d[6] = r6; r.d[7] = r7;
    return fe_norm(r);
}

Fe256 fe_neg(Fe256 a) {
    if (fe_is_zero(a)) return a;
    return fe_sub(fe_zero(), a);
}

#define KNG_RED_STEP(r_out, a_in, b_in, d_in, c_io) \
    { \
        uint _rh, _rl, _rc1, _rc2, _rc3; \
        umulExtended((b_in), 977u, _rh, _rl); \
        uint _rs = uaddCarry((a_in), _rl, _rc1); \
        _rs = uaddCarry(_rs, (d_in), _rc2); \
        _rs = uaddCarry(_rs, (c_io), _rc3); \
        (r_out) = _rs; \
        (c_io) = _rh + _rc1 + _rc2 + _rc3; \
    }

Fe256 fe_reduce_512(
    uint t0, uint t1, uint t2,  uint t3,  uint t4,  uint t5,  uint t6,  uint t7,
    uint t8, uint t9, uint t10, uint t11, uint t12, uint t13, uint t14, uint t15
) {
    uint p_hi, p_lo, c1, c;
    umulExtended(t8, 977u, p_hi, p_lo);
    uint r0 = uaddCarry(t0, p_lo, c1);
    c = p_hi + c1;

    uint r1, r2, r3, r4, r5, r6, r7;
    KNG_RED_STEP(r1, t1, t9,  t8,  c);
    KNG_RED_STEP(r2, t2, t10, t9,  c);
    KNG_RED_STEP(r3, t3, t11, t10, c);
    KNG_RED_STEP(r4, t4, t12, t11, c);
    KNG_RED_STEP(r5, t5, t13, t12, c);
    KNG_RED_STEP(r6, t6, t14, t13, c);
    KNG_RED_STEP(r7, t7, t15, t14, c);

    /* hi = c + t15 (up to 2^32 + 978; hi_hi is 0 or 1) */
    uint hi_hi;
    uint hi_lo = uaddCarry(c, t15, hi_hi);

    /* Fold hi * (2^32 + 977) into r0..r7 */
    umulExtended(hi_lo, 977u, p_hi, p_lo);
    uint fc, f1, f2, f3, nf;
    r0 = uaddCarry(r0, p_lo, fc);
    r1 = uaddCarry(r1, p_hi + hi_hi * 977u, f1);
    r1 = uaddCarry(r1, hi_lo, f2);
    r1 = uaddCarry(r1, fc, f3);
    uint carry = f1 + f2 + f3 + hi_hi;
    r2 = uaddCarry(r2, carry, fc);
    r3 = uaddCarry(r3, fc, nf); fc = nf;
    r4 = uaddCarry(r4, fc, nf); fc = nf;
    r5 = uaddCarry(r5, fc, nf); fc = nf;
    r6 = uaddCarry(r6, fc, nf); fc = nf;
    r7 = uaddCarry(r7, fc, nf); fc = nf;

    if (fc != 0u) {
        /* fc is guaranteed 1u; fold 1 * (2^32 + 977) */
        uint g1, g2, gn, t;
        r0 = uaddCarry(r0, K_SOL_LO, gn);
        t  = uaddCarry(r1, 1u, g1); r1 = uaddCarry(t, gn, g2); gn = g1 | g2;
        r2 = uaddCarry(r2, gn, g1); gn = g1;
        r3 = uaddCarry(r3, gn, g1); gn = g1;
        r4 = uaddCarry(r4, gn, g1); gn = g1;
        r5 = uaddCarry(r5, gn, g1); gn = g1;
        r6 = uaddCarry(r6, gn, g1); gn = g1;
        r7 = r7 + gn;
    }

    Fe256 r;
    r.d[0] = r0; r.d[1] = r1; r.d[2] = r2; r.d[3] = r3;
    r.d[4] = r4; r.d[5] = r5; r.d[6] = r6; r.d[7] = r7;
    return fe_norm(r);
}
#undef KNG_RED_STEP

#define MUL_TERM(x, y) \
    { \
        uint _mh, _ml, _mc0, _mc1, _mc2; \
        umulExtended((x), (y), _mh, _ml); \
        acc0 = uaddCarry(acc0, _ml, _mc0); \
        acc1 = uaddCarry(acc1, _mh, _mc1); \
        acc1 = uaddCarry(acc1, _mc0, _mc2); \
        acc2 += _mc1 + _mc2; \
    }

#define OFF_TERM(x, y) \
    { \
        uint _oh, _ol, _oc0, _oc1, _oc2; \
        umulExtended((x), (y), _oh, _ol); \
        off0 = uaddCarry(off0, _ol, _oc0); \
        off1 = uaddCarry(off1, _oh, _oc1); \
        off1 = uaddCarry(off1, _oc0, _oc2); \
        off2 += _oc1 + _oc2; \
    }

#define ADD_DBL_OFF() \
    { \
        uint _d2 = (off2 << 1u) | (off1 >> 31u); \
        uint _d1 = (off1 << 1u) | (off0 >> 31u); \
        uint _d0 = off0 << 1u; \
        uint _dc0, _dc1, _dc2; \
        acc0 = uaddCarry(acc0, _d0, _dc0); \
        acc1 = uaddCarry(acc1, _d1, _dc1); \
        acc1 = uaddCarry(acc1, _dc0, _dc2); \
        acc2 += _d2 + _dc1 + _dc2; \
    }

Fe256 fe_mul(Fe256 a, Fe256 b) {
    uint a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];
    uint acc0 = 0u, acc1 = 0u, acc2 = 0u;
    /* k = 0 */
    MUL_TERM(a0, b0);
    uint t0 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 1 */
    MUL_TERM(a0, b1); MUL_TERM(a1, b0);
    uint t1 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 2 */
    MUL_TERM(a0, b2); MUL_TERM(a1, b1); MUL_TERM(a2, b0);
    uint t2 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 3 */
    MUL_TERM(a0, b3); MUL_TERM(a1, b2); MUL_TERM(a2, b1); MUL_TERM(a3, b0);
    uint t3 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 4 */
    MUL_TERM(a0, b4); MUL_TERM(a1, b3); MUL_TERM(a2, b2); MUL_TERM(a3, b1); MUL_TERM(a4, b0);
    uint t4 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 5 */
    MUL_TERM(a0, b5); MUL_TERM(a1, b4); MUL_TERM(a2, b3); MUL_TERM(a3, b2); MUL_TERM(a4, b1); MUL_TERM(a5, b0);
    uint t5 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 6 */
    MUL_TERM(a0, b6); MUL_TERM(a1, b5); MUL_TERM(a2, b4); MUL_TERM(a3, b3); MUL_TERM(a4, b2); MUL_TERM(a5, b1); MUL_TERM(a6, b0);
    uint t6 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 7 */
    MUL_TERM(a0, b7); MUL_TERM(a1, b6); MUL_TERM(a2, b5); MUL_TERM(a3, b4); MUL_TERM(a4, b3); MUL_TERM(a5, b2); MUL_TERM(a6, b1); MUL_TERM(a7, b0);
    uint t7 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 8 */
    MUL_TERM(a1, b7); MUL_TERM(a2, b6); MUL_TERM(a3, b5); MUL_TERM(a4, b4); MUL_TERM(a5, b3); MUL_TERM(a6, b2); MUL_TERM(a7, b1);
    uint t8 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 9 */
    MUL_TERM(a2, b7); MUL_TERM(a3, b6); MUL_TERM(a4, b5); MUL_TERM(a5, b4); MUL_TERM(a6, b3); MUL_TERM(a7, b2);
    uint t9 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 10 */
    MUL_TERM(a3, b7); MUL_TERM(a4, b6); MUL_TERM(a5, b5); MUL_TERM(a6, b4); MUL_TERM(a7, b3);
    uint t10 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 11 */
    MUL_TERM(a4, b7); MUL_TERM(a5, b6); MUL_TERM(a6, b5); MUL_TERM(a7, b4);
    uint t11 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 12 */
    MUL_TERM(a5, b7); MUL_TERM(a6, b6); MUL_TERM(a7, b5);
    uint t12 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 13 */
    MUL_TERM(a6, b7); MUL_TERM(a7, b6);
    uint t13 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 14 */
    MUL_TERM(a7, b7);
    uint t14 = acc0;
    uint t15 = acc1;
    return fe_reduce_512(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
}

Fe256 fe_sqr(Fe256 a) {
    uint a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint acc0 = 0u, acc1 = 0u, acc2 = 0u;
    uint off0, off1, off2;
    /* k = 0 */
    MUL_TERM(a0, a0);
    uint t0 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 1 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a1); ADD_DBL_OFF();
    uint t1 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 2 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a2); ADD_DBL_OFF();
    MUL_TERM(a1, a1);
    uint t2 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 3 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a3); OFF_TERM(a1, a2); ADD_DBL_OFF();
    uint t3 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 4 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a4); OFF_TERM(a1, a3); ADD_DBL_OFF();
    MUL_TERM(a2, a2);
    uint t4 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 5 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a5); OFF_TERM(a1, a4); OFF_TERM(a2, a3); ADD_DBL_OFF();
    uint t5 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 6 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a6); OFF_TERM(a1, a5); OFF_TERM(a2, a4); ADD_DBL_OFF();
    MUL_TERM(a3, a3);
    uint t6 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 7 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a0, a7); OFF_TERM(a1, a6); OFF_TERM(a2, a5); OFF_TERM(a3, a4); ADD_DBL_OFF();
    uint t7 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 8 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a1, a7); OFF_TERM(a2, a6); OFF_TERM(a3, a5); ADD_DBL_OFF();
    MUL_TERM(a4, a4);
    uint t8 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 9 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a2, a7); OFF_TERM(a3, a6); OFF_TERM(a4, a5); ADD_DBL_OFF();
    uint t9 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 10 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a3, a7); OFF_TERM(a4, a6); ADD_DBL_OFF();
    MUL_TERM(a5, a5);
    uint t10 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 11 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a4, a7); OFF_TERM(a5, a6); ADD_DBL_OFF();
    uint t11 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 12 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a5, a7); ADD_DBL_OFF();
    MUL_TERM(a6, a6);
    uint t12 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 13 */
    off0 = 0u; off1 = 0u; off2 = 0u; OFF_TERM(a6, a7); ADD_DBL_OFF();
    uint t13 = acc0; acc0 = acc1; acc1 = acc2; acc2 = 0u;
    /* k = 14 */
    MUL_TERM(a7, a7);
    uint t14 = acc0;
    uint t15 = acc1;
    return fe_reduce_512(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
}
#undef MUL_TERM
#undef OFF_TERM
#undef ADD_DBL_OFF

/* ==================== 30-bit SafeGCD Variable-Time Inversion ==================== */

DivSteps15Out safegcd_divsteps15_vt(int delta_in, uint f0_in, uint g0_in) {
    int delta = delta_in;
    uint f0 = f0_in, g0 = g0_in;
    int u = 1, v = 0, q = 0, r = 1;
    for (uint step = 0u; step < 15u; ++step) {
        bool odd = (g0 & 1u) != 0u;
        bool swp = odd && (delta > 0);
        uint neg_f = odd ? f0 : 0u;
        uint signed_f = swp ? (0u - neg_f) : neg_f;
        uint next_f0 = swp ? g0 : f0;
        uint next_g0 = (g0 + signed_f) >> 1u;
        delta = (swp ? -delta : delta) + 1;
        int u_add = odd ? u : 0;
        int v_add = odd ? v : 0;
        int next_q = swp ? (q - u) : (q + u_add);
        int next_r = swp ? (r - v) : (r + v_add);
        u = shl_i32(swp ? q : u, 1u);
        v = shl_i32(swp ? r : v, 1u);
        q = next_q; r = next_r;
        f0 = next_f0; g0 = next_g0;
    }
    return DivSteps15Out(delta, u, v, q, r);
}

Fe256 fe_inv_safegcd_vt(Fe256 a_in) {
    Fe256 a = fe_norm(a_in);
    if (fe_is_zero(a)) return fe_zero();
    int f0 = 0x7c2f, f1 = 0x7fff, f2 = 0x7ffb, f3 = 0x7fff, f4 = 0x7fff, f5 = 0x7fff;
    int f6 = 0x7fff, f7 = 0x7fff, f8 = 0x7fff, f9 = 0x7fff, f10 = 0x7fff, f11 = 0x7fff;
    int f12 = 0x7fff, f13 = 0x7fff, f14 = 0x7fff, f15 = 0x7fff, f16 = 0x7fff, f17 = 1;
    int g0  = int(a.d[0] & 0x7fffu);
    int g1  = int((a.d[0] >> 15u) & 0x7fffu);
    int g2  = int(((a.d[0] >> 30u) | (a.d[1] << 2u)) & 0x7fffu);
    int g3  = int((a.d[1] >> 13u) & 0x7fffu);
    int g4  = int(((a.d[1] >> 28u) | (a.d[2] << 4u)) & 0x7fffu);
    int g5  = int((a.d[2] >> 11u) & 0x7fffu);
    int g6  = int(((a.d[2] >> 26u) | (a.d[3] << 6u)) & 0x7fffu);
    int g7  = int((a.d[3] >> 9u) & 0x7fffu);
    int g8  = int(((a.d[3] >> 24u) | (a.d[4] << 8u)) & 0x7fffu);
    int g9  = int((a.d[4] >> 7u) & 0x7fffu);
    int g10 = int(((a.d[4] >> 22u) | (a.d[5] << 10u)) & 0x7fffu);
    int g11 = int((a.d[5] >> 5u) & 0x7fffu);
    int g12 = int(((a.d[5] >> 20u) | (a.d[6] << 12u)) & 0x7fffu);
    int g13 = int((a.d[6] >> 3u) & 0x7fffu);
    int g14 = int(((a.d[6] >> 18u) | (a.d[7] << 14u)) & 0x7fffu);
    int g15 = int((a.d[7] >> 1u) & 0x7fffu);
    int g16 = int((a.d[7] >> 16u) & 0x7fffu);
    int g17 = int(a.d[7] >> 31u);
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;
    int d6 = 0, d7 = 0, d8 = 0, d9 = 0, d10 = 0, d11 = 0;
    int d12 = 0, d13 = 0, d14 = 0, d15 = 0, d16 = 0, d17 = 0;
    int e0 = 1, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0;
    int e6 = 0, e7 = 0, e8 = 0, e9 = 0, e10 = 0, e11 = 0;
    int e12 = 0, e13 = 0, e14 = 0, e15 = 0, e16 = 0, e17 = 0;
    int delta = 1;
    for (uint batch = 0u; batch < 50u; ++batch) {
        int g_or = g0|g1|g2|g3|g4|g5|g6|g7|g8|g9|g10|g11|g12|g13|g14|g15|g16|g17;
        if (g_or == 0) break;
        DivSteps15Out ds = safegcd_divsteps15_vt(delta, uint(f0), uint(g0));
        delta = ds.delta;
        int u = ds.u, v = ds.v, q = ds.q, r = ds.r;
        int cf = ((u * f0) + (v * g0)) >> 15;
        int cg = ((q * f0) + (r * g0)) >> 15;
        cf += u * f1  + v * g1;  cg += q * f1  + r * g1;  f0  = cf & 0x7fff; g0  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f2  + v * g2;  cg += q * f2  + r * g2;  f1  = cf & 0x7fff; g1  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f3  + v * g3;  cg += q * f3  + r * g3;  f2  = cf & 0x7fff; g2  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f4  + v * g4;  cg += q * f4  + r * g4;  f3  = cf & 0x7fff; g3  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f5  + v * g5;  cg += q * f5  + r * g5;  f4  = cf & 0x7fff; g4  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f6  + v * g6;  cg += q * f6  + r * g6;  f5  = cf & 0x7fff; g5  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f7  + v * g7;  cg += q * f7  + r * g7;  f6  = cf & 0x7fff; g6  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f8  + v * g8;  cg += q * f8  + r * g8;  f7  = cf & 0x7fff; g7  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f9  + v * g9;  cg += q * f9  + r * g9;  f8  = cf & 0x7fff; g8  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f10 + v * g10; cg += q * f10 + r * g10; f9  = cf & 0x7fff; g9  = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f11 + v * g11; cg += q * f11 + r * g11; f10 = cf & 0x7fff; g10 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f12 + v * g12; cg += q * f12 + r * g12; f11 = cf & 0x7fff; g11 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f13 + v * g13; cg += q * f13 + r * g13; f12 = cf & 0x7fff; g12 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f14 + v * g14; cg += q * f14 + r * g14; f13 = cf & 0x7fff; g13 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f15 + v * g15; cg += q * f15 + r * g15; f14 = cf & 0x7fff; g14 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f16 + v * g16; cg += q * f16 + r * g16; f15 = cf & 0x7fff; g15 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        cf += u * f17 + v * g17; cg += q * f17 + r * g17; f16 = cf & 0x7fff; g16 = cg & 0x7fff; cf >>= 15; cg >>= 15;
        f17 = cf; g17 = cg;
        int sd = (d17 < 0) ? -1 : 0;
        int se = (e17 < 0) ? -1 : 0;
        int md_init = (u & sd) + (v & se);
        int me_init = (q & sd) + (r & se);
        int cd = (u * d0) + (v * e0);
        int ce = (q * d0) + (r * e0);
        int md_adj = int((uint(md_init) - (0x3531u * uint(cd))) & 0x7fffu);
        int me_adj = int((uint(me_init) - (0x3531u * uint(ce))) & 0x7fffu);
        int md = md_init - md_adj;
        int me = me_init - me_adj;
        cd = (cd - (md * 977)) >> 15;
        ce = (ce - (me * 977)) >> 15;
        cd += u * d1  + v * e1;          ce += q * d1  + r * e1;          d0  = cd & 0x7fff; e0  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d2  + v * e2 - md * 4; ce += q * d2  + r * e2 - me * 4; d1  = cd & 0x7fff; e1  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d3  + v * e3;          ce += q * d3  + r * e3;          d2  = cd & 0x7fff; e2  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d4  + v * e4;          ce += q * d4  + r * e4;          d3  = cd & 0x7fff; e3  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d5  + v * e5;          ce += q * d5  + r * e5;          d4  = cd & 0x7fff; e4  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d6  + v * e6;          ce += q * d6  + r * e6;          d5  = cd & 0x7fff; e5  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d7  + v * e7;          ce += q * d7  + r * e7;          d6  = cd & 0x7fff; e6  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d8  + v * e8;          ce += q * d8  + r * e8;          d7  = cd & 0x7fff; e7  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d9  + v * e9;          ce += q * d9  + r * e9;          d8  = cd & 0x7fff; e8  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d10 + v * e10;         ce += q * d10 + r * e10;         d9  = cd & 0x7fff; e9  = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d11 + v * e11;         ce += q * d11 + r * e11;         d10 = cd & 0x7fff; e10 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d12 + v * e12;         ce += q * d12 + r * e12;         d11 = cd & 0x7fff; e11 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d13 + v * e13;         ce += q * d13 + r * e13;         d12 = cd & 0x7fff; e12 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d14 + v * e14;         ce += q * d14 + r * e14;         d13 = cd & 0x7fff; e13 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d15 + v * e15;         ce += q * d15 + r * e15;         d14 = cd & 0x7fff; e14 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d16 + v * e16;         ce += q * d16 + r * e16;         d15 = cd & 0x7fff; e15 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        cd += u * d17 + v * e17 + md * 2; ce += q * d17 + r * e17 + me * 2; d16 = cd & 0x7fff; e16 = ce & 0x7fff; cd >>= 15; ce >>= 15;
        d17 = cd; e17 = ce;
    }
    if (d17 < 0) {
        int p = d0 + 0x7c2f; d0 = p & 0x7fff; p >>= 15;
        p += d1 + 0x7fff; d1 = p & 0x7fff; p >>= 15;
        p += d2 + 0x7ffb; d2 = p & 0x7fff; p >>= 15;
        p += d3 + 0x7fff; d3 = p & 0x7fff; p >>= 15;
        p += d4 + 0x7fff; d4 = p & 0x7fff; p >>= 15;
        p += d5 + 0x7fff; d5 = p & 0x7fff; p >>= 15;
        p += d6 + 0x7fff; d6 = p & 0x7fff; p >>= 15;
        p += d7 + 0x7fff; d7 = p & 0x7fff; p >>= 15;
        p += d8 + 0x7fff; d8 = p & 0x7fff; p >>= 15;
        p += d9 + 0x7fff; d9 = p & 0x7fff; p >>= 15;
        p += d10 + 0x7fff; d10 = p & 0x7fff; p >>= 15;
        p += d11 + 0x7fff; d11 = p & 0x7fff; p >>= 15;
        p += d12 + 0x7fff; d12 = p & 0x7fff; p >>= 15;
        p += d13 + 0x7fff; d13 = p & 0x7fff; p >>= 15;
        p += d14 + 0x7fff; d14 = p & 0x7fff; p >>= 15;
        p += d15 + 0x7fff; d15 = p & 0x7fff; p >>= 15;
        p += d16 + 0x7fff; d16 = p & 0x7fff; p >>= 15;
        d17 = p + d17 + 1;
    }
    if (f17 < 0) {
        int n = 0;
        n -= d0;  d0  = n & 0x7fff; n >>= 15; n -= d1;  d1  = n & 0x7fff; n >>= 15;
        n -= d2;  d2  = n & 0x7fff; n >>= 15; n -= d3;  d3  = n & 0x7fff; n >>= 15;
        n -= d4;  d4  = n & 0x7fff; n >>= 15; n -= d5;  d5  = n & 0x7fff; n >>= 15;
        n -= d6;  d6  = n & 0x7fff; n >>= 15; n -= d7;  d7  = n & 0x7fff; n >>= 15;
        n -= d8;  d8  = n & 0x7fff; n >>= 15; n -= d9;  d9  = n & 0x7fff; n >>= 15;
        n -= d10; d10 = n & 0x7fff; n >>= 15; n -= d11; d11 = n & 0x7fff; n >>= 15;
        n -= d12; d12 = n & 0x7fff; n >>= 15; n -= d13; d13 = n & 0x7fff; n >>= 15;
        n -= d14; d14 = n & 0x7fff; n >>= 15; n -= d15; d15 = n & 0x7fff; n >>= 15;
        n -= d16; d16 = n & 0x7fff; n >>= 15; d17 = n - d17;
    }
    if (d17 < 0) {
        int p = d0 + 0x7c2f; d0 = p & 0x7fff; p >>= 15;
        p += d1 + 0x7fff; d1 = p & 0x7fff; p >>= 15;
        p += d2 + 0x7ffb; d2 = p & 0x7fff; p >>= 15;
        p += d3 + 0x7fff; d3 = p & 0x7fff; p >>= 15;
        p += d4 + 0x7fff; d4 = p & 0x7fff; p >>= 15;
        p += d5 + 0x7fff; d5 = p & 0x7fff; p >>= 15;
        p += d6 + 0x7fff; d6 = p & 0x7fff; p >>= 15;
        p += d7 + 0x7fff; d7 = p & 0x7fff; p >>= 15;
        p += d8 + 0x7fff; d8 = p & 0x7fff; p >>= 15;
        p += d9 + 0x7fff; d9 = p & 0x7fff; p >>= 15;
        p += d10 + 0x7fff; d10 = p & 0x7fff; p >>= 15;
        p += d11 + 0x7fff; d11 = p & 0x7fff; p >>= 15;
        p += d12 + 0x7fff; d12 = p & 0x7fff; p >>= 15;
        p += d13 + 0x7fff; d13 = p & 0x7fff; p >>= 15;
        p += d14 + 0x7fff; d14 = p & 0x7fff; p >>= 15;
        p += d15 + 0x7fff; d15 = p & 0x7fff; p >>= 15;
        p += d16 + 0x7fff; d16 = p & 0x7fff; p >>= 15;
        d17 = p + d17 + 1;
    }
    Fe256 res;
    res.d[0] = uint(d0) | (uint(d1) << 15u) | (uint(d2) << 30u);
    res.d[1] = (uint(d2) >> 2u) | (uint(d3) << 13u) | (uint(d4) << 28u);
    res.d[2] = (uint(d4) >> 4u) | (uint(d5) << 11u) | (uint(d6) << 26u);
    res.d[3] = (uint(d6) >> 6u) | (uint(d7) << 9u) | (uint(d8) << 24u);
    res.d[4] = (uint(d8) >> 8u) | (uint(d9) << 7u) | (uint(d10) << 22u);
    res.d[5] = (uint(d10) >> 10u) | (uint(d11) << 5u) | (uint(d12) << 20u);
    res.d[6] = (uint(d12) >> 12u) | (uint(d13) << 3u) | (uint(d14) << 18u);
    res.d[7] = (uint(d14) >> 14u) | (uint(d15) << 1u) | (uint(d16) << 16u) | (uint(d17) << 31u);
    return fe_norm(res);
}

bool fe_le_half_p(Fe256 y) {
    if (y.d[7] != 0x7FFFFFFFu) return y.d[7] < 0x7FFFFFFFu;
    if ((y.d[1] & y.d[2] & y.d[3] & y.d[4] & y.d[5] & y.d[6]) != 0xFFFFFFFFu) return true;
    return y.d[0] <= 0x7FFFFE17u;
}

/* 20-mul u32 Limb-7 MSB Sign Oracle with exact mod-p fallback */
int fe_limb7_msb_sign(Fe256 jy, Fe256 a, Fe256 b) {
    uint a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];
    uint w7 = jy.d[7]
        + (a0 * b7) + (a1 * b6) + (a2 * b5) + (a3 * b4)
        + (a4 * b3) + (a5 * b2) + (a6 * b1) + (a7 * b0)
        + u32_mulhi(a0, b6) + u32_mulhi(a1, b5) + u32_mulhi(a2, b4)
        + u32_mulhi(a3, b3) + u32_mulhi(a4, b2) + u32_mulhi(a5, b1)
        + u32_mulhi(a6, b0) + u32_mulhi(a6, b7) + u32_mulhi(a7, b6);
    uint p77_hi, p77_lo;
    umulExtended(a7, b7, p77_hi, p77_lo);
    w7 += p77_lo + (p77_hi * 977u) + u32_mulhi(p77_lo, 977u);
    if (((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u) {
        Fe256 y = fe_neg(fe_add(jy, fe_mul(a, b)));
        if (fe_is_zero(y)) return 0;
        return fe_le_half_p(y) ? 1 : -1;
    }
    return (w7 >= 0x80000000u) ? 1 : -1;
}

/* ==================== Buffer Load/Store Helpers ==================== */

Fe256 fe_load_lut(uint word_off) {
    Fe256 r;
    r.d[0] = lut[word_off + 0u]; r.d[1] = lut[word_off + 1u];
    r.d[2] = lut[word_off + 2u]; r.d[3] = lut[word_off + 3u];
    r.d[4] = lut[word_off + 4u]; r.d[5] = lut[word_off + 5u];
    r.d[6] = lut[word_off + 6u]; r.d[7] = lut[word_off + 7u];
    return r;
}

void load_jump_lut(uint j, out Fe256 jx, out Fe256 jy, out uvec4 jm) {
    uint x_off = 0u, y_off = 4096u, m_off = 8192u, idx = j;
    if (j >= KNG_HOT_JUMP_TOT) {
        idx = (j - KNG_HOT_JUMP_TOT) & (KNG_BRENT_COUNT - 1u);
        x_off = 11520u; y_off = 11776u; m_off = 12032u;
    } else if (j >= KNG_JUMP_COUNT) {
        idx = (j - KNG_JUMP_COUNT) & (KNG_ESCAPE_COUNT - 1u);
        x_off = 10240u; y_off = 10752u; m_off = 11264u;
    } else {
        idx = j & (KNG_JUMP_COUNT - 1u);
    }
    jx = fe_load_lut(x_off + idx * 8u);
    jy = fe_load_lut(y_off + idx * 8u);
    uint mo = m_off + idx * 4u;
    jm = uvec4(lut[mo + 0u], lut[mo + 1u], lut[mo + 2u], lut[mo + 3u]);
}

Fe256 pt_load(uint plane, uint stride, uint idx) {
    uvec4 lo = pts_u4[plane * stride + idx];
    uvec4 hi = pts_u4[(plane + 1u) * stride + idx];
    Fe256 r;
    r.d[0] = lo.x; r.d[1] = lo.y; r.d[2] = lo.z; r.d[3] = lo.w;
    r.d[4] = hi.x; r.d[5] = hi.y; r.d[6] = hi.z; r.d[7] = hi.w;
    return r;
}

void pt_store(uint plane, uint stride, uint idx, Fe256 a) {
    pts_u4[plane * stride + idx] = uvec4(a.d[0], a.d[1], a.d[2], a.d[3]);
    pts_u4[(plane + 1u) * stride + idx] = uvec4(a.d[4], a.d[5], a.d[6], a.d[7]);
}

/* ==================== 192-bit Scalar Helpers ==================== */

S192 s192_zero() {
    S192 r;
    r.w[0] = 0u; r.w[1] = 0u; r.w[2] = 0u;
    r.w[3] = 0u; r.w[4] = 0u; r.w[5] = 0u;
    return r;
}

S192 s192_from_u32(uint v) {
    S192 r;
    r.w[0] = v;  r.w[1] = 0u; r.w[2] = 0u;
    r.w[3] = 0u; r.w[4] = 0u; r.w[5] = 0u;
    return r;
}

bool s192_is_neg(S192 a) {
    return (a.w[5] & 0x80000000u) != 0u;
}

bool s192_is_zero(S192 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5]) == 0u;
}

S192 s192_neg(S192 a) {
    S192 r;
    uint c = 1u;
    for (int i = 0; i < 6; ++i) {
        uint nc;
        r.w[i] = uaddCarry(~a.w[i], c, nc);
        c = nc;
    }
    return r;
}

S192 s192_add(S192 a, S192 b) {
    S192 r;
    uint c = 0u;
    for (int i = 0; i < 6; ++i) {
        uint c1, c2;
        uint t = uaddCarry(a.w[i], b.w[i], c1);
        r.w[i] = uaddCarry(t, c, c2);
        c = c1 | c2;
    }
    return r;
}

S192 s192_sub(S192 a, S192 b) {
    S192 r;
    uint bw = 0u;
    for (int i = 0; i < 6; ++i) {
        uint b1, b2;
        uint t = usubBorrow(a.w[i], b.w[i], b1);
        r.w[i] = usubBorrow(t, bw, b2);
        bw = b1 | b2;
    }
    return r;
}

S192 s192_mul_u32(S192 a, uint m) {
    S192 r;
    uint c = 0u;
    for (int i = 0; i < 6; ++i) {
        uint hi, lo, c1;
        umulExtended(a.w[i], m, hi, lo);
        r.w[i] = uaddCarry(lo, c, c1);
        c = hi + c1;
    }
    return r;
}

/* Exact 64-by-32 unsigned restoring division (invariant: hi_rem < d, d > 0) */
void u64_divmod_u32(uint hi_rem, uint lo_word, uint d, out uint q_out, out uint rem_out) {
    uint rem = hi_rem;
    uint q = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint top_bit = rem >> 31u;
        rem = (rem << 1u) | ((lo_word >> uint(bit)) & 1u);
        q <<= 1u;
        if (top_bit != 0u || rem >= d) {
            rem -= d;
            q |= 1u;
        }
    }
    q_out = q;
    rem_out = rem;
}

S192 s192_udiv_u32(S192 a, uint d) {
    S192 q = s192_zero();
    if (d == 0u) return q;
    uint rem = 0u;
    for (int i = 5; i >= 0; --i) {
        uint qi, nr;
        u64_divmod_u32(rem, a.w[i], d, qi, nr);
        q.w[i] = qi;
        rem = nr;
    }
    return q;
}

uint s192_umod_u32(S192 a, uint d) {
    if (d == 0u) return 0u;
    uint rem = 0u;
    for (int i = 5; i >= 0; --i) {
        uint qi, nr;
        u64_divmod_u32(rem, a.w[i], d, qi, nr);
        rem = nr;
    }
    return rem;
}

int s192_cmp_u(S192 a, S192 b) {
    for (int i = 5; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1;
    }
    return 0;
}

S192 s192_mask_below(S192 cand, S192 lim) {
    int top = 5;
    while (top > 0 && lim.w[top] == 0u) --top;
    S192 res = s192_zero();
    uint lw = lim.w[top];
    int msb = findMSB(lw);
    uint mask = (msb < 0) ? 0u : ((msb >= 31) ? 0xFFFFFFFFu : ((1u << uint(msb + 1)) - 1u));
    for (int i = 0; i < top; ++i) res.w[i] = cand.w[i];
    res.w[top] = cand.w[top] & mask;
    return res;
}

S192 s192_reconstruct(S192 s0, uint eps_neg, uvec4 dl, uint L) {
    S192 base = (eps_neg != 0u) ? s192_neg(s0) : s0;
    uint s_ext = ((dl.w & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0u;
    S192 dl192;
    dl192.w[0] = dl.x; dl192.w[1] = dl.y; dl192.w[2] = dl.z; dl192.w[3] = dl.w;
    dl192.w[4] = s_ext; dl192.w[5] = s_ext;
    return s192_add(base, s192_mul_u32(dl192, L));
}

/* ==================== Jacobian Mixed Addition (Spawn) ==================== */

JacPt jac_double(JacPt p) {
    if (p.inf != 0u || fe_is_zero(p.y)) return JacPt(fe_zero(), fe_zero(), fe_one(), 1u);
    Fe256 xx = fe_sqr(p.x);
    Fe256 yy = fe_sqr(p.y);
    Fe256 yyyy = fe_sqr(yy);
    Fe256 t = fe_mul(p.x, yy);
    Fe256 s = fe_add(t, t); s = fe_add(s, s);
    Fe256 m = fe_add(xx, xx); m = fe_add(m, xx);
    Fe256 rx = fe_sub(fe_sub(fe_sqr(m), s), s);
    Fe256 ry = fe_mul(m, fe_sub(s, rx));
    Fe256 y8 = fe_add(yyyy, yyyy); y8 = fe_add(y8, y8); y8 = fe_add(y8, y8);
    ry = fe_sub(ry, y8);
    Fe256 rz = fe_mul(p.y, p.z); rz = fe_add(rz, rz);
    return JacPt(rx, ry, rz, 0u);
}

JacPt jac_madd(JacPt p, Fe256 qx, Fe256 qy) {
    if (p.inf != 0u) return JacPt(qx, qy, fe_one(), 0u);
    Fe256 z1z1 = fe_sqr(p.z);
    Fe256 u2 = fe_mul(qx, z1z1);
    Fe256 s2 = fe_mul(fe_mul(qy, p.z), z1z1);
    Fe256 h = fe_sub(u2, p.x);
    Fe256 rr = fe_sub(s2, p.y);
    if (fe_is_zero(h)) {
        if (fe_is_zero(rr)) return jac_double(p);
        return JacPt(fe_zero(), fe_zero(), fe_one(), 1u);
    }
    Fe256 hh = fe_sqr(h);
    Fe256 hhh = fe_mul(h, hh);
    Fe256 v = fe_mul(p.x, hh);
    Fe256 rx = fe_sub(fe_sub(fe_sub(fe_sqr(rr), hhh), v), v);
    Fe256 ry = fe_sub(fe_mul(rr, fe_sub(v, rx)), fe_mul(p.y, hhh));
    Fe256 rz = fe_mul(p.z, h);
    return JacPt(rx, ry, rz, 0u);
}

/* ==================== SplitMix64 RNG & Rare Step ==================== */

uint rng_step(inout uint rlo, inout uint rhi) {
    uvec2 s = u64_add(uvec2(rlo, rhi), uvec2(0x7F4A7C15u, 0x9E3779B9u));
    rlo = s.x;
    rhi = s.y;
    uvec2 z = s;
    z = u64_mul(z ^ u64_shr(z, 30u), uvec2(0x1CE4E5B9u, 0xBF58476Du));
    z = u64_mul(z ^ u64_shr(z, 27u), uvec2(0x133111EBu, 0x94D049BBu));
    z = z ^ u64_shr(z, 31u);
    return z.x;
}

void wh_step_rare(
    inout uint io_mode, inout uint io_j_next,
    inout uint r0, inout uint r1, inout uint r2, inout uint r3,
    inout uint r4, inout uint r5, inout uint r6, inout uint r7, inout uint r8,
    uint cur_x0, uint cur_x1, uint esc_att, bool do_rare, uvec2 max_trail_ticks
) {
    uint mode = io_mode;
    uint next_mode = mode;
    uvec2 st64 = kng_wh_state64(cur_x0, cur_x1, io_j_next, esc_att);
    bool has_max = !u64_is_zero(max_trail_ticks);

    if (mode == KNG_MODE_CANON_ESC) {
        if (do_rare) {
            uvec2 trl = u64_add(uvec2(r5, r6), uvec2(1u, 0u));
            if (has_max && !u64_lt(trl, max_trail_ticks)) { io_mode = KNG_MODE_DEAD; return; }
            r5 = trl.x; r6 = trl.y;
        }
        uint reentry = (r4 >> 16u) & 31u;
        r0 = st64.x; r1 = st64.y;
        r2 = r0; r3 = r1;
        r4 = (reentry << 16u) | (1u << 27u);
        io_mode = KNG_MODE_NORM;
        return;
    }

    if (mode == KNG_MODE_CANON_FIND) {
        uint cy_steps = (r4 & 0xFFFFu) + 1u;
        uint reentry  = (r4 >> 16u) & 31u;
        uvec2 tort_s  = uvec2(r0, r1);
        uvec2 tort_f  = uvec2(r2, r3);
        if (u64_lt(st64, tort_f)) { tort_f = st64; r2 = st64.x; r3 = st64.y; }
        if (u64_eq(st64, tort_s)) {
            uvec2 hist = uvec2(r7, r8);
            uvec2 tf21 = u64_shr(tort_f, 21u);
            uvec2 tf42 = u64_shr(tort_f, 42u);
            uint h21 = ((tort_f.x ^ tf21.x ^ tf42.x) & 0x1FFFFFu) | 1u;
            uint h0  = hist.x & 0x1FFFFFu;
            uint h1  = u64_shr(hist, 21u).x & 0x1FFFFFu;
            uint h2  = u64_shr(hist, 42u).x & 0x1FFFFFu;
            if (h21 == h0 || h21 == h1 || h21 == h2) reentry = (reentry + 1u) & 31u;
            else reentry = 0u;
            if (h21 != h0) {
                hist = u64_shl(hist, 21u);
                hist.x |= h21;
                hist.y &= 0x7FFFFFFFu;
                r7 = hist.x; r8 = hist.y;
            }
            if (u64_eq(st64, tort_f)) next_mode = KNG_MODE_CANON_ESC;
            else { next_mode = KNG_MODE_CANON_SEEK; cy_steps = 0u; }
            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            r0 = st64.x; r1 = st64.y;
            r2 = r0; r3 = r1;
            r4 = (reentry << 16u) | (1u << 27u);
        } else {
            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        }
        if (do_rare) {
            uvec2 trl = u64_add(uvec2(r5, r6), uvec2(1u, 0u));
            r5 = trl.x; r6 = trl.y;
            if (has_max && !u64_lt(trl, max_trail_ticks)) { io_mode = KNG_MODE_DEAD; return; }
        }
        if (next_mode == KNG_MODE_CANON_ESC) io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        io_mode = next_mode;
        return;
    }

    if (mode == KNG_MODE_CANON_SEEK) {
        uint cy_steps = (r4 & 0xFFFFu) + 1u;
        uint reentry  = (r4 >> 16u) & 31u;
        uvec2 tort_f  = uvec2(r2, r3);
        if (u64_eq(st64, tort_f)) {
            next_mode = KNG_MODE_CANON_ESC;
            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            r0 = st64.x; r1 = st64.y;
            r2 = r0; r3 = r1;
            r4 = (reentry << 16u) | (1u << 27u);
        } else {
            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        }
        if (do_rare) {
            uvec2 trl = u64_add(uvec2(r5, r6), uvec2(1u, 0u));
            r5 = trl.x; r6 = trl.y;
            if (has_max && !u64_lt(trl, max_trail_ticks)) { io_mode = KNG_MODE_DEAD; return; }
        }
        if (next_mode == KNG_MODE_CANON_ESC) io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        io_mode = next_mode;
        return;
    }

    if (do_rare) {
        uvec2 trl = u64_add(uvec2(r5, r6), uvec2(1u, 0u));
        if (has_max && !u64_lt(trl, max_trail_ticks)) { io_mode = KNG_MODE_DEAD; return; }
        r5 = trl.x; r6 = trl.y;
        uvec2 tort_s  = uvec2(r0, r1);
        uvec2 tort_f  = uvec2(r2, r3);
        uint blam     = (r4 & 0xFFFFu) + 1u;
        uint reentry  = (r4 >> 16u) & 31u;
        uint bpow_exp = (r4 >> 27u) & 31u;
        if (u64_eq(st64, tort_f) || u64_eq(st64, tort_s)) {
            next_mode = KNG_MODE_CANON_FIND;
            r0 = st64.x; r1 = st64.y;
            r2 = r0; r3 = r1;
            r4 = (reentry << 16u);
        } else {
            if ((trl.x & 7u) == 0u) { r2 = st64.x; r3 = st64.y; }
            if (blam >= (1u << bpow_exp)) {
                r0 = st64.x; r1 = st64.y;
                bpow_exp = (bpow_exp >= 9u) ? 1u : (bpow_exp + 1u);
                blam = 0u;
            }
            r4 = (blam & 0xFFFFu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u);
        }
    }
    io_mode = next_mode;
}

void emit_dp_record(
    uint stride, uint idx, Fe256 rx, uint eps_step, int a0,
    uvec4 dl, uint L, uint k_br_mask, uint is_micro
) {
    uint cap = (is_micro == 0u) ? KNG_FULL_DP_RING_CAP : KNG_MICRO_DP_RING_CAP;
    uint slot = (is_micro == 0u)
        ? atomicAdd(dp_ring.dp_count, 1u)
        : atomicAdd(dp_ring.micro_count, 1u);
    if (slot >= cap) return;
    uint out_idx = (is_micro == 0u) ? slot : (KNG_FULL_DP_RING_CAP + slot);

    S192 s0;
    for (uint k = 0u; k < 6u; ++k) s0.w[k] = meta[(KNG_META_S0_0 + k) * stride + idx];
    S192 s_cur = s192_reconstruct(s0, eps_step, dl, L);

    uvec2 trl = uvec2(meta[KNG_META_RARE_5 * stride + idx],
                      meta[KNG_META_RARE_6 * stride + idx]);
    uvec2 k_br_p1 = u64_add(uvec2(k_br_mask, 0u), uvec2(1u, 0u));
    uvec2 approx_steps = u64_add(u64_mul(trl, k_br_p1), uvec2(1u, 0u));

    Fe256 x_n = fe_norm(rx);
    for (uint k = 0u; k < 8u; ++k) dp_ring.dps[out_idx].x[k] = x_n.d[k];
    for (uint k = 0u; k < 6u; ++k) dp_ring.dps[out_idx].s[k] = s_cur.w[k];
    dp_ring.dps[out_idx].a_cur     = (eps_step != 0u) ? -a0 : a0;
    dp_ring.dps[out_idx].walker_id = idx;
    dp_ring.dps[out_idx].steps_lo  = approx_steps.x;
    dp_ring.dps[out_idx].steps_hi  = approx_steps.y;
    dp_ring.dps[out_idx].is_micro  = is_micro;
    dp_ring.dps[out_idx].pad1      = 0u;
}

#endif /* KNG_VK_COMMON_GLSL */
