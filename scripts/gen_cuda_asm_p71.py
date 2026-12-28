#!/usr/bin/env python3
"""
BTCroo Pure-PTX Assembly Generator for Bitcoin Puzzle #71
(Symmetric P +- G_j Fan-Out + 2-Way SHA-256 + 4-Chain 153-Step RIPEMD-160)

Generates 100% pure hand-scheduled PTX modules (NO C++, NO nvcc/cicc) for:
  sm_61, sm_70, sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120

Output:
  kernels/cuda_asm/kng_p71_sm<XX>.ptx

Key architectural optimizations:
  - Rolled forward prefix tree, rolled B_blk streaming unwind, rolled 2-sub
    symmetric pair check -> 1 single hot 2-way SHA-256 + 4-chain RIPEMD-160
    body (~6x smaller L1I footprint vs unrolled C++).
  - Bank-conflict-free v4 (LDS.128 / STS.128) transposed shared memory layout
    (2 x 16*THR byte halves per Fe256 slot -> 4x fewer SMEM ops, 0 conflicts).
  - Register-lifetime compression:
      * Reverse-order w8..w0 funnel-shift packing retires xp/xm immediately
        before SHA-256 Round 0 (-16 live GPRs).
      * Dead SHA-256 W-ring recycling at Rounds 60..63 into RIPEMD-160 x0..x7
        with early prmt.b32 (0x0123) byte-swap + Right Step 0/1 overlap.
      * Reloading pref_b from s_pref[b-1] at rr==0 (-8 live GPRs at 0 SMEM).
      * Reloading gx0 from .align 16 L1C const cache (-8 live GPRs).
      * Reloading kernel params (d_anchors, d_center_keys, d_found, steps)
        only on cold/boundary paths (-7 live GPRs).
      * Optional px/py SMEM stashing mode for ultra-low register caps.
  - SHA-256 Rounds 0..3 algebraic constant-IV folding + lop3.b32 (0x96, 0xCA,
    0xE8, 0x59, 0xE4, 0x2D) + explicit 3-input IADD3 add trees.
  - 4-chain (L0, R0, L1, R1) 153-step T_2 early-reject RIPEMD-160 with
    module-local IPRA .func fn_ripemd160_finish_le8 cold path.
  - Double-buffered s_stop[2] indexed by (step & 1) -> 100% race-free CTA exit.
  - Pascal sm_61: inlined 16-bit XMAD 4x4 Subtractive Karatsuba fe_mul +
    30-mul Subtractive Karatsuba fe_sqr + streaming B_blk=3 p1/p2 unwind.
  - Turing+ sm_70..sm_120: Row-Pair Even/Odd IMAD.WIDE.U32.X fe_mul/fe_sqr +
    22-SASS Even/Odd IMAD.WIDE.U32.X Solinas 512->256 reduction + 5-inst c3
    cold gate (empirically verified via cuobjdump -sass to beat paired
    mad.wide + IMNMX tree by 10+ SASS & 4 GPRs per op).
  - 23-batch Period-3 public-sign a0-only marker-packed SafeGCD30 warp
    batch inversion (fn_sg30_inv_8way).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# ==================== Constants & Tables ====================

SECP256K1_P = (1 << 256) - (1 << 32) - 977
P71_ASM_MAX_M = 72
P71_LANE_POW_BITS = 24

SHA256_IV = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]

SHA256_K = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
    0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
    0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
    0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
    0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
    0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
    0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
    0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
    0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]

# Folded SHA-256 Round 0..3 constants (verified against hashlib)
SHA_R0_D_C = 0x98C7E2A2   # IV[3] + (IV[7] + S1(IV4) + Ch(IV4,5,6) + K0)
SHA_R0_H_C = 0xFC08884D   # (IV[7] + S1(IV4) + Ch(IV4,5,6) + K0) + (S0(IV0) + Maj(IV0,1,2))
SHA_R1_HK = 0x90BB1E3C    # IV[6] + K[1]
SHA_R1_FGX = 0xCA0B3AF3   # IV[4] ^ IV[5]
SHA_R1_MAJ_OR = 0xFB6FEEE7  # IV[0] | IV[1]
SHA_R1_MAJ_AND = 0x2A01A605 # IV[0] & IV[1]
SHA_R2_HK = 0x50C6645B    # IV[5] + K[2]
SHA_R3_HK = 0x3AC42E24    # IV[4] + K[3]

# RIPEMD-160 3-input boolean lop3 truth tables
RMD_LOP3 = {
    "F0": "0x96",  # x ^ y ^ z
    "F1": "0xCA",  # (x & y) | (~x & z)
    "F2": "0x59",  # (x | ~y) ^ z
    "F3": "0xE4",  # (x & z) | (y & ~z)
    "F4": "0x2D",  # x ^ (y | ~z)
}

# Steps 2..75: (L_kind, L_F, L_xi, L_k, L_s, R_kind, R_F, R_xi, R_k, R_s)
RMD_STEPS_2_75 = [
    #  2..15
    ("X",  "F0", 2, 0x00000000, 15, "XK", "F4", 7, 0x50A28BE6,  9),
    ("X",  "F0", 3, 0x00000000, 12, "XK", "F4", 0, 0x50A28BE6, 11),
    ("X",  "F0", 4, 0x00000000,  5, "K",  "F4", 0, 0x50A28BE6, 13),
    ("X",  "F0", 5, 0x00000000,  8, "XK", "F4", 2, 0x50A28BE6, 15),
    ("X",  "F0", 6, 0x00000000,  7, "K",  "F4", 0, 0x50A28BE6, 15),
    ("X",  "F0", 7, 0x00000000,  9, "XK", "F4", 4, 0x50A28BE6,  5),
    ("K",  "F0", 0, 0x00000080, 11, "K",  "F4", 0, 0x50A28BE6,  7),
    ("0",  "F0", 0, 0x00000000, 13, "XK", "F4", 6, 0x50A28BE6,  7),
    ("0",  "F0", 0, 0x00000000, 14, "K",  "F4", 0, 0x50A28BE6,  8),
    ("0",  "F0", 0, 0x00000000, 15, "K",  "F4", 0, 0x50A28C66, 11),
    ("0",  "F0", 0, 0x00000000,  6, "XK", "F4", 1, 0x50A28BE6, 14),
    ("0",  "F0", 0, 0x00000000,  7, "K",  "F4", 0, 0x50A28BE6, 14),
    ("K",  "F0", 0, 0x00000100,  9, "XK", "F4", 3, 0x50A28BE6, 12),
    ("0",  "F0", 0, 0x00000000,  8, "K",  "F4", 0, 0x50A28BE6,  6),
    # 16..31
    ("XK", "F1", 7, 0x5A827999,  7, "XK", "F3", 6, 0x5C4DD124,  9),
    ("XK", "F1", 4, 0x5A827999,  6, "K",  "F3", 0, 0x5C4DD124, 13),
    ("K",  "F1", 0, 0x5A827999,  8, "XK", "F3", 3, 0x5C4DD124, 15),
    ("XK", "F1", 1, 0x5A827999, 13, "XK", "F3", 7, 0x5C4DD124,  7),
    ("K",  "F1", 0, 0x5A827999, 11, "XK", "F3", 0, 0x5C4DD124, 12),
    ("XK", "F1", 6, 0x5A827999,  9, "K",  "F3", 0, 0x5C4DD124,  8),
    ("K",  "F1", 0, 0x5A827999,  7, "XK", "F3", 5, 0x5C4DD124,  9),
    ("XK", "F1", 3, 0x5A827999, 15, "K",  "F3", 0, 0x5C4DD124, 11),
    ("K",  "F1", 0, 0x5A827999,  7, "K",  "F3", 0, 0x5C4DD224,  7),
    ("XK", "F1", 0, 0x5A827999, 12, "K",  "F3", 0, 0x5C4DD124,  7),
    ("K",  "F1", 0, 0x5A827999, 15, "K",  "F3", 0, 0x5C4DD1A4, 12),
    ("XK", "F1", 5, 0x5A827999,  9, "K",  "F3", 0, 0x5C4DD124,  7),
    ("XK", "F1", 2, 0x5A827999, 11, "XK", "F3", 4, 0x5C4DD124,  6),
    ("K",  "F1", 0, 0x5A827A99,  7, "K",  "F3", 0, 0x5C4DD124, 15),
    ("K",  "F1", 0, 0x5A827999, 13, "XK", "F3", 1, 0x5C4DD124, 13),
    ("K",  "F1", 0, 0x5A827A19, 12, "XK", "F3", 2, 0x5C4DD124, 11),
    # 32..47
    ("XK", "F2", 3, 0x6ED9EBA1, 11, "K",  "F2", 0, 0x6D703EF3,  9),
    ("K",  "F2", 0, 0x6ED9EBA1, 13, "XK", "F2", 5, 0x6D703EF3,  7),
    ("K",  "F2", 0, 0x6ED9ECA1,  6, "XK", "F2", 1, 0x6D703EF3, 15),
    ("XK", "F2", 4, 0x6ED9EBA1,  7, "XK", "F2", 3, 0x6D703EF3, 11),
    ("K",  "F2", 0, 0x6ED9EBA1, 14, "XK", "F2", 7, 0x6D703EF3,  8),
    ("K",  "F2", 0, 0x6ED9EBA1,  9, "K",  "F2", 0, 0x6D703FF3,  6),
    ("K",  "F2", 0, 0x6ED9EC21, 13, "XK", "F2", 6, 0x6D703EF3,  6),
    ("XK", "F2", 1, 0x6ED9EBA1, 15, "K",  "F2", 0, 0x6D703EF3, 14),
    ("XK", "F2", 2, 0x6ED9EBA1, 14, "K",  "F2", 0, 0x6D703EF3, 12),
    ("XK", "F2", 7, 0x6ED9EBA1,  8, "K",  "F2", 0, 0x6D703F73, 13),
    ("XK", "F2", 0, 0x6ED9EBA1, 13, "K",  "F2", 0, 0x6D703EF3,  5),
    ("XK", "F2", 6, 0x6ED9EBA1,  6, "XK", "F2", 2, 0x6D703EF3, 14),
    ("K",  "F2", 0, 0x6ED9EBA1,  5, "K",  "F2", 0, 0x6D703EF3, 13),
    ("K",  "F2", 0, 0x6ED9EBA1, 12, "XK", "F2", 0, 0x6D703EF3, 13),
    ("XK", "F2", 5, 0x6ED9EBA1,  7, "XK", "F2", 4, 0x6D703EF3,  7),
    ("K",  "F2", 0, 0x6ED9EBA1,  5, "K",  "F2", 0, 0x6D703EF3,  5),
    # 48..63
    ("XK", "F3", 1, 0x8F1BBCDC, 11, "K",  "F1", 0, 0x7A6D7769, 15),
    ("K",  "F3", 0, 0x8F1BBCDC, 12, "XK", "F1", 6, 0x7A6D76E9,  5),
    ("K",  "F3", 0, 0x8F1BBCDC, 14, "XK", "F1", 4, 0x7A6D76E9,  8),
    ("K",  "F3", 0, 0x8F1BBCDC, 15, "XK", "F1", 1, 0x7A6D76E9, 11),
    ("XK", "F3", 0, 0x8F1BBCDC, 14, "XK", "F1", 3, 0x7A6D76E9, 14),
    ("K",  "F3", 0, 0x8F1BBD5C, 15, "K",  "F1", 0, 0x7A6D76E9, 14),
    ("K",  "F3", 0, 0x8F1BBCDC,  9, "K",  "F1", 0, 0x7A6D76E9,  6),
    ("XK", "F3", 4, 0x8F1BBCDC,  8, "XK", "F1", 0, 0x7A6D76E9, 14),
    ("K",  "F3", 0, 0x8F1BBCDC,  9, "XK", "F1", 5, 0x7A6D76E9,  6),
    ("XK", "F3", 3, 0x8F1BBCDC, 14, "K",  "F1", 0, 0x7A6D76E9,  9),
    ("XK", "F3", 7, 0x8F1BBCDC,  5, "XK", "F1", 2, 0x7A6D76E9, 12),
    ("K",  "F3", 0, 0x8F1BBCDC,  6, "K",  "F1", 0, 0x7A6D76E9,  9),
    ("K",  "F3", 0, 0x8F1BBDDC,  8, "K",  "F1", 0, 0x7A6D76E9, 12),
    ("XK", "F3", 5, 0x8F1BBCDC,  6, "XK", "F1", 7, 0x7A6D76E9,  5),
    ("XK", "F3", 6, 0x8F1BBCDC,  5, "K",  "F1", 0, 0x7A6D76E9, 15),
    ("XK", "F3", 2, 0x8F1BBCDC, 12, "K",  "F1", 0, 0x7A6D77E9,  8),
    # 64..75
    ("XK", "F4", 4, 0xA953FD4E,  9, "0",  "F0", 0, 0x00000000,  8),
    ("XK", "F4", 0, 0xA953FD4E, 15, "0",  "F0", 0, 0x00000000,  5),
    ("XK", "F4", 5, 0xA953FD4E,  5, "0",  "F0", 0, 0x00000000, 12),
    ("K",  "F4", 0, 0xA953FD4E, 11, "X",  "F0", 4, 0x00000000,  9),
    ("XK", "F4", 7, 0xA953FD4E,  6, "X",  "F0", 1, 0x00000000, 12),
    ("K",  "F4", 0, 0xA953FD4E,  8, "X",  "F0", 5, 0x00000000,  5),
    ("XK", "F4", 2, 0xA953FD4E, 13, "K",  "F0", 0, 0x00000080, 14),
    ("K",  "F4", 0, 0xA953FD4E, 12, "X",  "F0", 7, 0x00000000,  6),
    ("K",  "F4", 0, 0xA953FE4E,  5, "X",  "F0", 6, 0x00000000,  8),
    ("XK", "F4", 1, 0xA953FD4E, 12, "X",  "F0", 2, 0x00000000, 13),
    ("XK", "F4", 3, 0xA953FD4E, 13, "0",  "F0", 0, 0x00000000,  6),
    ("K",  "F4", 0, 0xA953FDCE, 14, "KN", "F0", 0, 0x00000100,  5),
]
# Step 76 (Left only): ("KN", "F4", 0, 0xA953FD4E, 11)

# RIPEMD-160 round-id -> (Left F, Right F) mapping for steps 0..79 (round_id = step >> 4)
RMD_ROUND_F = [("F0", "F4"), ("F1", "F3"), ("F2", "F2"), ("F3", "F1"), ("F4", "F0")]


def build_rmd_tbl_70() -> List[int]:
    """Builds 70 x 4 u32 words (14 x 5 steps = RIPEMD steps 2..71) for static .const c_rmd_tbl[280]."""
    words: List[int] = []
    for idx in range(70):
        step = 2 + idx
        lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs = RMD_STEPS_2_75[idx]
        rid = step >> 4
        assert (lf, rf) == RMD_ROUND_F[rid], f"step {step} round {rid}: {(lf, rf)} != {RMD_ROUND_F[rid]}"
        assert lk != "KN" and rk != "KN"
        l_enc = lxi if lk in ("X", "XK") else 8
        r_enc = rxi if rk in ("X", "XK") else 8
        w0 = lki & 0xFFFFFFFF
        w1 = rki & 0xFFFFFFFF
        w2 = ((rid & 0xFF) << 16) | ((ls & 0xFF) << 8) | (l_enc & 0xFF)
        w3 = ((rs & 0xFF) << 8) | (r_enc & 0xFF)
        words.extend((w0, w1, w2, w3))
    return words


P30_LIMBS = [
    0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF,
    0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF,
]
P71_P_INV30 = 0x12253531


# ==================== PTX Builder Helper ====================

class PtxBuilder:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.indent: int = 0
        self._uid: int = 0

    def uid(self, prefix: str = "L") -> str:
        self._uid += 1
        return f"{prefix}_{self._uid}"

    def emit(self, line: str = "") -> None:
        if not line:
            self.lines.append("")
        elif line.endswith(":") and not line.startswith("//"):
            self.lines.append(line)
        else:
            self.lines.append("    " * self.indent + line)

    def raw(self, text: str) -> None:
        for ln in text.splitlines():
            self.emit(ln.strip())

    def open_block(self) -> None:
        self.emit("{")
        self.indent += 1

    def close_block(self) -> None:
        self.indent -= 1
        self.emit("}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def fe_regs(prefix: str) -> List[str]:
    return [f"{prefix}{i}" for i in range(8)]


# ==================== 256-bit secp256k1 Field Math Emitters ====================

def emit_fe_norm(b: PtxBuilder, r: Sequence[str]) -> None:
    """In-place canonical reduction of r in [0, 2^256-1] to [0, p-1]."""
    lbl_done = b.uid("Lnorm_done")
    b.open_block()
    b.emit(".reg .u32 _nm_a, _nm_u0, _nm_u1, _nm_u2, _nm_u3, _nm_u4, _nm_u5, _nm_u6, _nm_u7, _nm_c;")
    b.emit(".reg .pred _nm_p;")
    b.emit(f"setp.ne.u32 _nm_p, {r[7]}, 0xFFFFFFFF;")
    b.emit(f"@_nm_p bra {lbl_done};")
    b.emit(f"and.b32 _nm_a, {r[2]}, {r[3]};")
    b.emit(f"and.b32 _nm_a, _nm_a, {r[4]};")
    b.emit(f"and.b32 _nm_a, _nm_a, {r[5]};")
    b.emit(f"and.b32 _nm_a, _nm_a, {r[6]};")
    b.emit("setp.ne.u32 _nm_p, _nm_a, 0xFFFFFFFF;")
    b.emit(f"@_nm_p bra {lbl_done};")
    b.emit(f"add.cc.u32  _nm_u0, {r[0]}, 0x3D1;")
    b.emit(f"addc.cc.u32 _nm_u1, {r[1]}, 1;")
    b.emit(f"addc.cc.u32 _nm_u2, {r[2]}, 0;")
    b.emit(f"addc.cc.u32 _nm_u3, {r[3]}, 0;")
    b.emit(f"addc.cc.u32 _nm_u4, {r[4]}, 0;")
    b.emit(f"addc.cc.u32 _nm_u5, {r[5]}, 0;")
    b.emit(f"addc.cc.u32 _nm_u6, {r[6]}, 0;")
    b.emit(f"addc.cc.u32 _nm_u7, {r[7]}, 0;")
    b.emit("addc.u32    _nm_c,  0, 0;")
    b.emit("setp.eq.u32 _nm_p, _nm_c, 0;")
    b.emit(f"@_nm_p bra {lbl_done};")
    for i in range(8):
        b.emit(f"mov.u32 {r[i]}, _nm_u{i};")
    b.emit(f"{lbl_done}:")
    b.close_block()


def emit_fe_is_zero(b: PtxBuilder, p_out: str, r: Sequence[str]) -> None:
    """Sets predicate p_out = (r == 0)."""
    lbl_done = b.uid("Lisz_done")
    b.open_block()
    b.emit(".reg .u32 _iz0, _iz1, _iz2, _iz3;")
    b.emit(f"setp.eq.u32 {p_out}, {r[0]}, 0;")
    b.emit(f"@!{p_out} bra {lbl_done};")
    b.emit(f"or.b32 _iz0, {r[1]}, {r[2]};")
    b.emit(f"or.b32 _iz1, {r[3]}, {r[4]};")
    b.emit(f"or.b32 _iz2, {r[5]}, {r[6]};")
    b.emit(f"or.b32 _iz3, _iz0, _iz1;")
    b.emit(f"or.b32 _iz2, _iz2, {r[7]};")
    b.emit("or.b32 _iz3, _iz3, _iz2;")
    b.emit(f"setp.eq.u32 {p_out}, _iz3, 0;")
    b.emit(f"{lbl_done}:")
    b.close_block()


def emit_fe_add(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """dst = (a + c) mod p (canonical for canonical inputs a, c in [0, p-1])."""
    b.open_block()
    b.emit(".reg .u32 _fa0, _fa1, _fa2, _fa3, _fa4, _fa5, _fa6, _fa7, _fac1, _fam, _fak0, _fak1;")
    b.emit(f"add.cc.u32  _fa0, {a[0]}, {c[0]};")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _fa{i}, {a[i]}, {c[i]};")
    b.emit("addc.u32    _fac1, 0, 0;")
    b.emit("neg.s32     _fam,  _fac1;")
    b.emit("and.b32     _fak0, _fam, 977;")
    b.emit("and.b32     _fak1, _fam, 1;")
    b.emit(f"add.cc.u32  {dst[0]}, _fa0, _fak0;")
    b.emit(f"addc.cc.u32 {dst[1]}, _fa1, _fak1;")
    for i in range(2, 7):
        b.emit(f"addc.cc.u32 {dst[i]}, _fa{i}, 0;")
    b.emit(f"addc.u32    {dst[7]}, _fa7, 0;")
    b.close_block()
    emit_fe_norm(b, dst)


def emit_fe_sub(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str], is_sm61: bool) -> None:
    """dst = (a - c) mod p; canonical if a, c in [0, p-1], in [0, 2^256-1] if a unnormalized."""
    b.open_block()
    if is_sm61:
        b.emit(".reg .u32 _fs0, _fs1, _fs2, _fs3, _fs4, _fs5, _fs6, _fs7, _fsbr, _fsk0, _fsk1;")
        b.emit(f"sub.cc.u32  _fs0, {a[0]}, {c[0]};")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 _fs{i}, {a[i]}, {c[i]};")
        b.emit("subc.u32    _fsbr, 0, 0;")
        b.emit("and.b32     _fsk0, _fsbr, 0xFFFFFC2F;")
        b.emit("and.b32     _fsk1, _fsbr, 0xFFFFFFFE;")
        b.emit(f"add.cc.u32  {dst[0]}, _fs0, _fsk0;")
        b.emit(f"addc.cc.u32 {dst[1]}, _fs1, _fsk1;")
        for i in range(2, 7):
            b.emit(f"addc.cc.u32 {dst[i]}, _fs{i}, _fsbr;")
        b.emit(f"addc.u32    {dst[7]}, _fs7, _fsbr;")
    else:
        lbl_ok = b.uid("Lsub_ok")
        b.emit(".reg .u32 _fs0, _fs1, _fs2, _fs3, _fs4, _fs5, _fs6, _fs7, _fsbr, _fsk0, _fsk1, _fsb2;")
        b.emit(".reg .pred _fspb2;")
        b.emit(f"sub.cc.u32  _fs0, {a[0]}, {c[0]};")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 _fs{i}, {a[i]}, {c[i]};")
        b.emit("subc.u32    _fsbr, 0, 0;")
        b.emit("and.b32     _fsk0, _fsbr, 977;")
        b.emit("and.b32     _fsk1, _fsbr, 1;")
        b.emit(f"sub.cc.u32  {dst[0]}, _fs0, _fsk0;")
        b.emit(f"subc.cc.u32 {dst[1]}, _fs1, _fsk1;")
        b.emit("subc.u32    _fsb2, 0, 0;")
        for i in range(2, 8):
            b.emit(f"mov.u32     {dst[i]}, _fs{i};")
        b.emit("setp.eq.u32 _fspb2, _fsb2, 0;")
        b.emit(f"@_fspb2 bra {lbl_ok};")
        b.emit(f"sub.cc.u32  {dst[2]}, {dst[2]}, 1;")
        for i in range(3, 7):
            b.emit(f"subc.cc.u32 {dst[i]}, {dst[i]}, 0;")
        b.emit(f"subc.u32    {dst[7]}, {dst[7]}, 0;")
        b.emit(f"{lbl_ok}:")
    b.close_block()


def emit_fe_sub2_norm(
    b: PtxBuilder, dst: Sequence[str], a: Sequence[str], x: Sequence[str], y: Sequence[str], is_sm61: bool
) -> None:
    """dst = (a - x - y) mod p -> canonical [0, p-1]."""
    b.open_block()
    b.emit(".reg .u32 _s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7, _cs, _br, _q, _k0;")
    b.emit(".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7;")
    b.emit(f"add.cc.u32  _s0, {x[0]}, {y[0]};")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _s{i}, {x[i]}, {y[i]};")
    b.emit("addc.u32    _cs, 0, 0;")
    b.emit(f"sub.cc.u32  _t0, {a[0]}, _s0;")
    for i in range(1, 8):
        b.emit(f"subc.cc.u32 _t{i}, {a[i]}, _s{i};")
    b.emit("subc.u32    _br, 0, _cs;")
    b.emit("neg.s32     _q,  _br;")
    b.emit("mul.lo.u32  _k0, _q, 977;")
    if is_sm61:
        b.emit(f"sub.cc.u32  {dst[0]}, _t0, _k0;")
        b.emit(f"subc.cc.u32 {dst[1]}, _t1, _q;")
        for i in range(2, 8):
            b.emit(f"subc.cc.u32 {dst[i]}, _t{i}, 0;")
        b.emit("subc.u32    _br, 0, 0;")
        b.emit("and.b32     _k0, _br, 977;")
        b.emit("and.b32     _q,  _br, 1;")
        b.emit(f"sub.cc.u32  {dst[0]}, {dst[0]}, _k0;")
        b.emit(f"subc.u32    {dst[1]}, {dst[1]}, _q;")
    else:
        lbl_done = b.uid("Lsub2_done")
        b.emit(".reg .u32 _b2, _btop;")
        b.emit(".reg .pred _p;")
        b.emit(f"sub.cc.u32  {dst[0]}, _t0, _k0;")
        b.emit(f"subc.cc.u32 {dst[1]}, _t1, _q;")
        b.emit("subc.u32    _b2, 0, 0;")
        for i in range(2, 8):
            b.emit(f"mov.u32     {dst[i]}, _t{i};")
        b.emit("setp.eq.u32 _p, _b2, 0;")
        b.emit(f"@_p bra {lbl_done};")
        b.emit(f"sub.cc.u32  {dst[2]}, {dst[2]}, 1;")
        for i in range(3, 8):
            b.emit(f"subc.cc.u32 {dst[i]}, {dst[i]}, 0;")
        b.emit("subc.u32    _btop, 0, 0;")
        b.emit("setp.eq.u32 _p, _btop, 0;")
        b.emit(f"@_p bra {lbl_done};")
        b.emit(f"sub.cc.u32  {dst[0]}, {dst[0]}, 977;")
        b.emit(f"subc.u32    {dst[1]}, {dst[1]}, 1;")
        b.emit(f"{lbl_done}:")
    b.close_block()
    emit_fe_norm(b, dst)


def emit_fe_sub_yodd(b: PtxBuilder, yodd: str, u: Sequence[str], py: Sequence[str]) -> None:
    """yodd = ((u - py) mod p) & 1 for canonical u, py in [0, p-1]."""
    b.open_block()
    b.emit(".reg .u32 _fy_t, _fy_br;")
    b.emit(f"sub.cc.u32  _fy_t, {u[0]}, {py[0]};")
    for i in range(1, 8):
        b.emit(f"subc.cc.u32 _fy_t, {u[i]}, {py[i]};")
    b.emit("subc.u32    _fy_br, 0, 0;")
    b.emit(f"lop3.b32    {yodd}, {u[0]}, {py[0]}, _fy_br, 0x96;")
    b.emit(f"and.b32     {yodd}, {yodd}, 1;")
    b.close_block()


def emit_fe_reduce_512(
    b: PtxBuilder, dst: Sequence[str], t: Sequence[str], is_sm61: bool, do_norm: bool
) -> None:
    """Solinas 512->256 reduction mod p = 2^256 - 2^32 - 977."""
    b.open_block()
    if is_sm61:
        lbl_cf_done = b.uid("Lred61_done")
        b.emit(".reg .u16 _fr_l, _fr_h;")
        b.emit(".reg .u32 _fr_a, _fr_b, _fr_lo, _fr_c, _fr_c1, _fr_c2, _fr_w0, _fr_w1, _fr_w2, _fr_m, _fr_cf;")
        b.emit(".reg .pred _fr_pcf;")
        for i in range(8):
            b.emit(f"mov.b32      {{_fr_l, _fr_h}}, {t[i + 8]};")
            if i == 0:
                b.emit("mul.wide.u16 _fr_a, _fr_l, 977;")
            else:
                b.emit("mad.wide.u16 _fr_a, _fr_l, 977, _fr_c;")
            b.emit("shr.u32      _fr_b, _fr_a, 16;")
            b.emit("mad.wide.u16 _fr_b, _fr_h, 977, _fr_b;")
            b.emit("prmt.b32     _fr_lo, _fr_a, _fr_b, 0x5410;")
            b.emit("shr.u32      _fr_c, _fr_b, 16;")
            op = "add.cc.u32 " if i == 0 else "addc.cc.u32"
            b.emit(f"{op}  {t[i]}, {t[i]}, _fr_lo;")
        b.emit("addc.u32     _fr_c, _fr_c, 0;")
        b.emit(f"add.cc.u32   {t[1]}, {t[1]}, {t[8]};")
        for i in range(2, 8):
            b.emit(f"addc.cc.u32  {t[i]}, {t[i]}, {t[i + 7]};")
        b.emit(f"addc.cc.u32  _fr_c1, _fr_c, {t[15]};")
        b.emit("addc.u32     _fr_c2, 0, 0;")
        b.emit("mov.b32      {_fr_l, _fr_h}, _fr_c1;")
        b.emit("mul.wide.u16 _fr_a, _fr_l, 977;")
        b.emit("shr.u32      _fr_b, _fr_a, 16;")
        b.emit("mad.wide.u16 _fr_b, _fr_h, 977, _fr_b;")
        b.emit("prmt.b32     _fr_w0, _fr_a, _fr_b, 0x5410;")
        b.emit("shr.u32      _fr_w1, _fr_b, 16;")
        b.emit("neg.s32      _fr_m, _fr_c2;")
        b.emit("and.b32      _fr_m, _fr_m, 977;")
        b.emit("add.u32      _fr_w1, _fr_w1, _fr_m;")
        b.emit("add.cc.u32   _fr_w1, _fr_w1, _fr_c1;")
        b.emit("addc.u32     _fr_w2, _fr_c2, 0;")
        b.emit(f"add.cc.u32   {t[0]}, {t[0]}, _fr_w0;")
        b.emit(f"addc.cc.u32  {t[1]}, {t[1]}, _fr_w1;")
        b.emit(f"addc.cc.u32  {t[2]}, {t[2]}, _fr_w2;")
        for i in range(3, 8):
            b.emit(f"addc.cc.u32  {t[i]}, {t[i]}, 0;")
        b.emit("addc.u32     _fr_cf, 0, 0;")
        b.emit("setp.eq.u32  _fr_pcf, _fr_cf, 0;")
        b.emit(f"@_fr_pcf bra {lbl_cf_done};")
        b.emit(f"add.cc.u32   {t[0]}, {t[0]}, 977;")
        b.emit(f"addc.cc.u32  {t[1]}, {t[1]}, 1;")
        for i in range(2, 7):
            b.emit(f"addc.cc.u32  {t[i]}, {t[i]}, 0;")
        b.emit(f"addc.u32     {t[7]}, {t[7]}, 0;")
        b.emit(f"{lbl_cf_done}:")
        for i in range(8):
            b.emit(f"mov.u32 {dst[i]}, {t[i]};")
    else:
        # Even/Odd IMAD.WIDE.U32.X Solinas 512->256 (22 SASS on sm_70..sm_120) + 5-inst c3 cold gate
        lbl_done = b.uid("Lred_done")
        b.emit(".reg .u64 _fre0, _fre1, _fre2, _fre3, _fro0, _fro1, _fro2, _fro3, _frp, _frf;")
        b.emit(".reg .u32 _frce, _frco, _frc1, _frc2, _frw1, _frw2, _frc3;")
        b.emit(".reg .u32 _freh0, _frel1, _freh1, _frel2, _freh2, _frel3, _freh3;")
        b.emit(".reg .u32 _frol0, _froh0, _frol1, _froh1, _frol2, _froh2, _frol3, _froh3;")
        b.emit(".reg .u32 _frc2v, _frc3v, _frc2k, _frcf;")
        b.emit(".reg .pred _frpc3, _frpcf;")
        b.emit(f"mov.b64 _fre0, {{{t[0]}, {t[1]}}};   mov.b64 _fre1, {{{t[2]}, {t[3]}}};")
        b.emit(f"mov.b64 _fre2, {{{t[4]}, {t[5]}}};   mov.b64 _fre3, {{{t[6]}, {t[7]}}};")
        b.emit(f"mov.b64 _fro0, {{{t[8]}, {t[9]}}};   mov.b64 _fro1, {{{t[10]}, {t[11]}}};")
        b.emit(f"mov.b64 _fro2, {{{t[12]}, {t[13]}}}; mov.b64 _fro3, {{{t[14]}, {t[15]}}};")
        b.emit(f"mul.wide.u32 _frp, {t[8]},  977; add.cc.u64  _fre0, _fre0, _frp;")
        b.emit(f"mul.wide.u32 _frp, {t[10]}, 977; addc.cc.u64 _fre1, _fre1, _frp;")
        b.emit(f"mul.wide.u32 _frp, {t[12]}, 977; addc.cc.u64 _fre2, _fre2, _frp;")
        b.emit(f"mul.wide.u32 _frp, {t[14]}, 977; addc.cc.u64 _fre3, _fre3, _frp;")
        b.emit("addc.u32 _frce, 0, 0;")
        b.emit(f"mul.wide.u32 _frp, {t[9]},  977; add.cc.u64  _fro0, _fro0, _frp;")
        b.emit(f"mul.wide.u32 _frp, {t[11]}, 977; addc.cc.u64 _fro1, _fro1, _frp;")
        b.emit(f"mul.wide.u32 _frp, {t[13]}, 977; addc.cc.u64 _fro2, _fro2, _frp;")
        b.emit(f"mul.wide.u32 _frp, {t[15]}, 977; addc.cc.u64 _fro3, _fro3, _frp;")
        b.emit("addc.u32 _frco, 0, 0;")
        b.emit(f"mov.b64 {{{dst[0]}, _freh0}}, _fre0; mov.b64 {{_frel1, _freh1}}, _fre1;")
        b.emit("mov.b64 {_frel2, _freh2}, _fre2;       mov.b64 {_frel3, _freh3}, _fre3;")
        b.emit("mov.b64 {_frol0, _froh0}, _fro0;       mov.b64 {_frol1, _froh1}, _fro1;")
        b.emit("mov.b64 {_frol2, _froh2}, _fro2;       mov.b64 {_frol3, _froh3}, _fro3;")
        b.emit(f"add.cc.u32  {dst[1]}, _freh0, _frol0;")
        b.emit(f"addc.cc.u32 {dst[2]}, _frel1, _froh0;")
        b.emit(f"addc.cc.u32 {dst[3]}, _freh1, _frol1;")
        b.emit(f"addc.cc.u32 {dst[4]}, _frel2, _froh1;")
        b.emit(f"addc.cc.u32 {dst[5]}, _freh2, _frol2;")
        b.emit(f"addc.cc.u32 {dst[6]}, _frel3, _froh2;")
        b.emit(f"addc.cc.u32 {dst[7]}, _freh3, _frol3;")
        b.emit("addc.cc.u32 _frc1, _frce, _froh3;")
        b.emit("addc.u32    _frc2, _frco, 0;")
        b.emit(f"mov.b64      _frf,  {{{dst[0]}, {dst[1]}}};")
        b.emit("mul.wide.u32 _frp,  _frc1, 977;")
        b.emit("add.cc.u64   _frf,  _frf,  _frp;")
        b.emit("addc.u32     _frw2, 0,   0;")
        b.emit(f"mov.b64      {{{dst[0]}, _frw1}}, _frf;")
        b.emit(f"add.cc.u32   {dst[1]}, _frw1, _frc1;")
        b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _frw2;")
        b.emit("addc.u32     _frc3, _frc2, _frc2;")
        b.emit("setp.eq.u32  _frpc3, _frc3, 0;")
        b.emit(f"@_frpc3 bra {lbl_done};")
        b.emit("shr.u32      _frc2v, _frc3, 1;")
        b.emit("and.b32      _frc3v, _frc3, 1;")
        b.emit("mul.lo.u32   _frc2k, _frc2v, 977;")
        b.emit(f"add.cc.u32   {dst[1]}, {dst[1]}, _frc2k;")
        b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _frc2v;")
        b.emit(f"addc.cc.u32  {dst[3]}, {dst[3]}, _frc3v;")
        for i in range(4, 8):
            b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, 0;")
        b.emit("addc.u32     _frcf, 0, 0;")
        b.emit("setp.eq.u32  _frpcf, _frcf, 0;")
        b.emit(f"@_frpcf bra {lbl_done};")
        b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, 977;")
        b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, 1;")
        b.emit(f"addc.u32     {dst[2]}, {dst[2]}, 0;")
        b.emit(f"{lbl_done}:")
    b.close_block()
    if do_norm:
        emit_fe_norm(b, dst)


def _emit_mul128_row_sm61(b: PtxBuilder, p: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """35-inst 4x4 row multiply for Pascal sm_61."""
    b.emit(f"mul.lo.u32     {p[0]}, {a[0]}, {c[0]};")
    b.emit(f"mul.lo.u32     {p[1]}, {a[1]}, {c[0]};")
    b.emit(f"mul.lo.u32     {p[2]}, {a[2]}, {c[0]};")
    b.emit(f"mul.lo.u32     {p[3]}, {a[3]}, {c[0]};")
    b.emit(f"mad.hi.cc.u32  {p[1]}, {a[0]}, {c[0]}, {p[1]};")
    b.emit(f"madc.hi.cc.u32 {p[2]}, {a[1]}, {c[0]}, {p[2]};")
    b.emit(f"madc.hi.cc.u32 {p[3]}, {a[2]}, {c[0]}, {p[3]};")
    b.emit(f"madc.hi.u32    {p[4]}, {a[3]}, {c[0]}, 0;")
    for row in range(1, 4):
        b.emit(f"mad.lo.cc.u32  {p[row]},     {a[0]}, {c[row]}, {p[row]};")
        b.emit(f"madc.lo.cc.u32 {p[row + 1]}, {a[1]}, {c[row]}, {p[row + 1]};")
        b.emit(f"madc.lo.cc.u32 {p[row + 2]}, {a[2]}, {c[row]}, {p[row + 2]};")
        b.emit(f"madc.lo.cc.u32 {p[row + 3]}, {a[3]}, {c[row]}, {p[row + 3]};")
        b.emit(f"addc.u32       {p[row + 4]}, 0, 0;")
        b.emit(f"mad.hi.cc.u32  {p[row + 1]}, {a[0]}, {c[row]}, {p[row + 1]};")
        b.emit(f"madc.hi.cc.u32 {p[row + 2]}, {a[1]}, {c[row]}, {p[row + 2]};")
        b.emit(f"madc.hi.cc.u32 {p[row + 3]}, {a[2]}, {c[row]}, {p[row + 3]};")
        b.emit(f"madc.hi.u32    {p[row + 4]}, {a[3]}, {c[row]}, {p[row + 4]};")


def _emit_abs_diff128_sm61(
    b: PtxBuilder, d: Sequence[str], br: str, xh: Sequence[str], xl: Sequence[str]
) -> None:
    b.open_block()
    b.emit(".reg .u32 _ad_cf;")
    b.emit(f"sub.cc.u32  {d[0]}, {xh[0]}, {xl[0]};")
    b.emit(f"subc.cc.u32 {d[1]}, {xh[1]}, {xl[1]};")
    b.emit(f"subc.cc.u32 {d[2]}, {xh[2]}, {xl[2]};")
    b.emit(f"subc.cc.u32 {d[3]}, {xh[3]}, {xl[3]};")
    b.emit(f"subc.u32    {br},   0, 0;")
    for i in range(4):
        b.emit(f"xor.b32     {d[i]}, {d[i]}, {br};")
    b.emit(f"add.cc.u32  _ad_cf, {br}, 1;")
    b.emit(f"addc.cc.u32 {d[0]}, {d[0]}, 0;")
    b.emit(f"addc.cc.u32 {d[1]}, {d[1]}, 0;")
    b.emit(f"addc.cc.u32 {d[2]}, {d[2]}, 0;")
    b.emit(f"addc.u32    {d[3]}, {d[3]}, 0;")
    b.close_block()


def emit_fe_mul(
    b: PtxBuilder,
    dst: Sequence[str],
    a: Sequence[str],
    c: Sequence[str],
    is_sm61: bool,
    do_norm: bool,
    use_func: bool = False,
) -> None:
    """256-bit modular multiplication dst = a * c mod p."""
    if use_func:
        b.open_block()
        b.emit(".param .align 4 .b8 _fm_rv[32];")
        args = ", ".join(list(a) + list(c))
        b.emit(f"call (_fm_rv), fn_fe_mul, ({args});")
        for i in range(8):
            b.emit(f"ld.param.u32 {dst[i]}, [_fm_rv + {4 * i}];")
        b.close_block()
        if do_norm:
            emit_fe_norm(b, dst)
        return
    b.open_block()
    t = [f"_mt{i}" for i in range(16)]
    b.emit(".reg .u32 " + ", ".join(t) + ";")
    if is_sm61:
        # 1-level Unsigned Subtractive Karatsuba (48 muls, in-place p[0..8] combine -> -9 regs!)
        da = [f"_da{i}" for i in range(4)]
        db = [f"_db{i}" for i in range(4)]
        p = [f"_kp{i}" for i in range(9)]
        b.emit(".reg .u32 " + ", ".join(da + db + p) + ", _bra, _brb, _inv, _cf;")
        _emit_abs_diff128_sm61(b, da, "_bra", a[4:8], a[0:4])
        _emit_abs_diff128_sm61(b, db, "_brb", c[4:8], c[0:4])
        b.emit("xor.b32 _inv, _bra, _brb;")
        b.emit("not.b32 _inv, _inv;")
        _emit_mul128_row_sm61(b, p[0:8], da, db)
        _emit_mul128_row_sm61(b, t[0:8], a[0:4], c[0:4])
        _emit_mul128_row_sm61(b, t[8:16], a[4:8], c[4:8])
        # In-place: p[0..8] = (inv ? -p : +p) + t[0..7] + t[8..15] (exact 288-bit mod 2^288)
        b.emit("add.cc.u32  _cf, _inv, 1;")
        for i in range(8):
            b.emit(f"xor.b32     {p[i]}, {p[i]}, _inv;")
            b.emit(f"addc.cc.u32 {p[i]}, {p[i]}, {t[i]};")
        b.emit(f"addc.u32    {p[8]}, _inv, 0;")
        b.emit(f"add.cc.u32  {p[0]}, {p[0]}, {t[8]};")
        for i in range(1, 8):
            b.emit(f"addc.cc.u32 {p[i]}, {p[i]}, {t[i + 8]};")
        b.emit(f"addc.u32    {p[8]}, {p[8]}, 0;")
        b.emit(f"add.cc.u32  {t[4]}, {t[4]}, {p[0]};")
        for i in range(1, 9):
            b.emit(f"addc.cc.u32 {t[4 + i]}, {t[4 + i]}, {p[i]};")
        b.emit(f"addc.cc.u32 {t[13]}, {t[13]}, 0;")
        b.emit(f"addc.cc.u32 {t[14]}, {t[14]}, 0;")
        b.emit(f"addc.u32    {t[15]}, {t[15]}, 0;")
    else:
        # Row-Pair Even/Odd IMAD.WIDE.U32.X multiply
        b.emit(".reg .u64 _e0, _e1, _e2, _e3, _e4, _e5, _e6, _e7;")
        b.emit(".reg .u64 _o0, _o1, _o2, _o3, _o4, _o5, _o6, _p;")
        b.emit(".reg .u32 _o15;")
        b.emit(".reg .u32 _el0,_eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6,_el7,_eh7;")
        b.emit(".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;")

        def m0(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 {d}, {x}, {y};")

        def macc(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; add.cc.u64 {d}, {d}, _p;")

        def maccc(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.cc.u64 {d}, {d}, _p;")

        def macend(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64 {d}, {d}, _p;")

        def mcinit(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64 {d}, _p, 0;")

        m0("_e0", a[0], c[0]); m0("_e1", a[0], c[2]); m0("_e2", a[0], c[4]); m0("_e3", a[0], c[6])
        macc("_e1", a[2], c[0]); maccc("_e2", a[2], c[2]); maccc("_e3", a[2], c[4]); mcinit("_e4", a[2], c[6])
        macc("_e1", a[1], c[1]); maccc("_e2", a[1], c[3]); maccc("_e3", a[1], c[5]); maccc("_e4", a[1], c[7])
        b.emit("addc.u64 _e5, 0, 0;")
        macc("_e2", a[4], c[0]); maccc("_e3", a[4], c[2]); maccc("_e4", a[4], c[4]); macend("_e5", a[4], c[6])
        macc("_e2", a[3], c[1]); maccc("_e3", a[3], c[3]); maccc("_e4", a[3], c[5]); maccc("_e5", a[3], c[7])
        b.emit("addc.u64 _e6, 0, 0;")
        macc("_e3", a[6], c[0]); maccc("_e4", a[6], c[2]); maccc("_e5", a[6], c[4]); macend("_e6", a[6], c[6])
        macc("_e3", a[5], c[1]); maccc("_e4", a[5], c[3]); maccc("_e5", a[5], c[5]); maccc("_e6", a[5], c[7])
        mcinit("_e7", a[7], c[7])
        macc("_e4", a[7], c[1]); maccc("_e5", a[7], c[3]); maccc("_e6", a[7], c[5])
        b.emit("addc.u64 _e7, _e7, 0;")

        m0("_o0", a[0], c[1]); m0("_o1", a[0], c[3]); m0("_o2", a[0], c[5]); m0("_o3", a[0], c[7])
        macc("_o0", a[1], c[0]); maccc("_o1", a[1], c[2]); maccc("_o2", a[1], c[4]); maccc("_o3", a[1], c[6])
        b.emit("addc.u64 _o4, 0, 0;")
        macc("_o1", a[2], c[1]); maccc("_o2", a[2], c[3]); maccc("_o3", a[2], c[5]); macend("_o4", a[2], c[7])
        macc("_o1", a[3], c[0]); maccc("_o2", a[3], c[2]); maccc("_o3", a[3], c[4]); maccc("_o4", a[3], c[6])
        b.emit("addc.u64 _o5, 0, 0;")
        macc("_o2", a[4], c[1]); maccc("_o3", a[4], c[3]); maccc("_o4", a[4], c[5]); macend("_o5", a[4], c[7])
        macc("_o2", a[5], c[0]); maccc("_o3", a[5], c[2]); maccc("_o4", a[5], c[4]); maccc("_o5", a[5], c[6])
        b.emit("addc.u64 _o6, 0, 0;")
        macc("_o3", a[6], c[1]); maccc("_o4", a[6], c[3]); maccc("_o5", a[6], c[5]); macend("_o6", a[6], c[7])
        macc("_o3", a[7], c[0]); maccc("_o4", a[7], c[2]); maccc("_o5", a[7], c[4]); maccc("_o6", a[7], c[6])
        b.emit("addc.u32 _o15, 0, 0;")

        for i in range(8):
            b.emit(f"mov.b64 {{_el{i}, _eh{i}}}, _e{i};")
        for i in range(7):
            b.emit(f"mov.b64 {{_ol{i}, _oh{i}}}, _o{i};")
        b.emit(f"mov.u32     {t[0]},  _el0;")
        b.emit(f"add.cc.u32  {t[1]},  _eh0, _ol0;")
        b.emit(f"addc.cc.u32 {t[2]},  _el1, _oh0;")
        b.emit(f"addc.cc.u32 {t[3]},  _eh1, _ol1;")
        b.emit(f"addc.cc.u32 {t[4]},  _el2, _oh1;")
        b.emit(f"addc.cc.u32 {t[5]},  _eh2, _ol2;")
        b.emit(f"addc.cc.u32 {t[6]},  _el3, _oh2;")
        b.emit(f"addc.cc.u32 {t[7]},  _eh3, _ol3;")
        b.emit(f"addc.cc.u32 {t[8]},  _el4, _oh3;")
        b.emit(f"addc.cc.u32 {t[9]},  _eh4, _ol4;")
        b.emit(f"addc.cc.u32 {t[10]}, _el5, _oh4;")
        b.emit(f"addc.cc.u32 {t[11]}, _eh5, _ol5;")
        b.emit(f"addc.cc.u32 {t[12]}, _el6, _oh5;")
        b.emit(f"addc.cc.u32 {t[13]}, _eh6, _ol6;")
        b.emit(f"addc.cc.u32 {t[14]}, _el7, _oh6;")
        b.emit(f"addc.u32    {t[15]}, _eh7, _o15;")
    emit_fe_reduce_512(b, dst, t, is_sm61=is_sm61, do_norm=do_norm)
    b.close_block()


def _emit_sqr128_sm61(b: PtxBuilder, u: Sequence[str], a: Sequence[str]) -> None:
    """10-mul 128-bit squaring -> 256-bit for Pascal sm_61."""
    b.emit(f"mul.lo.u32     {u[1]}, {a[0]}, {a[1]};")
    b.emit(f"mul.lo.u32     {u[2]}, {a[0]}, {a[2]};")
    b.emit(f"mul.lo.u32     {u[3]}, {a[0]}, {a[3]};")
    b.emit(f"mad.hi.cc.u32  {u[2]}, {a[0]}, {a[1]}, {u[2]};")
    b.emit(f"madc.hi.cc.u32 {u[3]}, {a[0]}, {a[2]}, {u[3]};")
    b.emit(f"madc.hi.u32    {u[4]}, {a[0]}, {a[3]}, 0;")
    b.emit(f"mad.lo.cc.u32  {u[3]}, {a[1]}, {a[2]}, {u[3]};")
    b.emit(f"madc.lo.cc.u32 {u[4]}, {a[1]}, {a[3]}, {u[4]};")
    b.emit(f"addc.u32       {u[5]}, 0, 0;")
    b.emit(f"mad.hi.cc.u32  {u[4]}, {a[1]}, {a[2]}, {u[4]};")
    b.emit(f"madc.hi.u32    {u[5]}, {a[1]}, {a[3]}, {u[5]};")
    b.emit(f"mad.lo.cc.u32  {u[5]}, {a[2]}, {a[3]}, {u[5]};")
    b.emit(f"madc.hi.u32    {u[6]}, {a[2]}, {a[3]}, 0;")
    b.emit(f"add.cc.u32     {u[1]}, {u[1]}, {u[1]};")
    for i in range(2, 7):
        b.emit(f"addc.cc.u32    {u[i]}, {u[i]}, {u[i]};")
    b.emit(f"addc.u32       {u[7]}, 0, 0;")
    b.emit(f"mul.lo.u32     {u[0]}, {a[0]}, {a[0]};")
    b.emit(f"mad.hi.cc.u32  {u[1]}, {a[0]}, {a[0]}, {u[1]};")
    b.emit(f"madc.lo.cc.u32 {u[2]}, {a[1]}, {a[1]}, {u[2]};")
    b.emit(f"madc.hi.cc.u32 {u[3]}, {a[1]}, {a[1]}, {u[3]};")
    b.emit(f"madc.lo.cc.u32 {u[4]}, {a[2]}, {a[2]}, {u[4]};")
    b.emit(f"madc.hi.cc.u32 {u[5]}, {a[2]}, {a[2]}, {u[5]};")
    b.emit(f"madc.lo.cc.u32 {u[6]}, {a[3]}, {a[3]}, {u[6]};")
    b.emit(f"madc.hi.u32    {u[7]}, {a[3]}, {a[3]}, {u[7]};")


def emit_fe_sqr(
    b: PtxBuilder,
    dst: Sequence[str],
    a: Sequence[str],
    is_sm61: bool,
    do_norm: bool,
    use_func: bool = False,
) -> None:
    """256-bit modular squaring dst = a^2 mod p."""
    if use_func:
        b.open_block()
        b.emit(".param .align 4 .b8 _fs_rv[32];")
        args = ", ".join(a)
        b.emit(f"call (_fs_rv), fn_fe_sqr, ({args});")
        for i in range(8):
            b.emit(f"ld.param.u32 {dst[i]}, [_fs_rv + {4 * i}];")
        b.close_block()
        if do_norm:
            emit_fe_norm(b, dst)
        return
    b.open_block()
    u = [f"_su{i}" for i in range(16)]
    b.emit(".reg .u32 " + ", ".join(u) + ";")
    if is_sm61:
        # 30-mul Subtractive Karatsuba squaring (in-place p[0..8] combine -> -8 regs!)
        d = [f"_sd{i}" for i in range(4)]
        p = [f"_sp{i}" for i in range(9)]
        b.emit(".reg .u32 " + ", ".join(d + p) + ", _br;")
        _emit_sqr128_sm61(b, u[0:8], a[0:4])
        _emit_abs_diff128_sm61(b, d, "_br", a[4:8], a[0:4])
        _emit_sqr128_sm61(b, u[8:16], a[4:8])
        _emit_sqr128_sm61(b, p[0:8], d)
        # In-place: p[0..8] = (u[0..7] - p[0..7]) + u[8..15] (exact 288-bit mod 2^288)
        b.emit(f"sub.cc.u32  {p[0]}, {u[0]}, {p[0]};")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 {p[i]}, {u[i]}, {p[i]};")
        b.emit(f"subc.u32    {p[8]}, 0, 0;")
        b.emit(f"add.cc.u32  {p[0]}, {p[0]}, {u[8]};")
        for i in range(1, 8):
            b.emit(f"addc.cc.u32 {p[i]}, {p[i]}, {u[i + 8]};")
        b.emit(f"addc.u32    {p[8]}, {p[8]}, 0;")
        b.emit(f"add.cc.u32  {u[4]}, {u[4]}, {p[0]};")
        for i in range(1, 9):
            b.emit(f"addc.cc.u32 {u[4 + i]}, {u[4 + i]}, {p[i]};")
        b.emit(f"addc.cc.u32 {u[13]}, {u[13]}, 0;")
        b.emit(f"addc.cc.u32 {u[14]}, {u[14]}, 0;")
        b.emit(f"addc.u32    {u[15]}, {u[15]}, 0;")
    else:
        b.emit(".reg .u64 _e1,_e2,_e3,_e4,_e5,_e6, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;")
        b.emit(".reg .u32 _e14, _dh0;")
        b.emit(".reg .u32 _el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6;")
        b.emit(".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;")

        def m0(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 {d}, {x}, {y};")

        def macc(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; add.cc.u64 {d}, {d}, _p;")

        def maccc(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.cc.u64 {d}, {d}, _p;")

        def macend(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64 {d}, {d}, _p;")

        def mcinit(d: str, x: str, y: str) -> None:
            b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64 {d}, _p, 0;")

        m0("_e1", a[0], a[2]); m0("_e2", a[0], a[4]); m0("_e3", a[0], a[6])
        macc("_e2", a[1], a[3]); maccc("_e3", a[1], a[5]); mcinit("_e4", a[1], a[7])
        macc("_e3", a[2], a[4]); maccc("_e4", a[2], a[6]); b.emit("addc.u64 _e5, 0, 0;")
        macc("_e4", a[3], a[5]); macend("_e5", a[3], a[7])
        macc("_e5", a[4], a[6]); mcinit("_e6", a[5], a[7])

        m0("_o0", a[0], a[1]); m0("_o1", a[0], a[3]); m0("_o2", a[0], a[5]); m0("_o3", a[0], a[7])
        macc("_o1", a[1], a[2]); maccc("_o2", a[1], a[4]); maccc("_o3", a[1], a[6]); b.emit("addc.u64 _o4, 0, 0;")
        macc("_o2", a[2], a[3]); maccc("_o3", a[2], a[5]); macend("_o4", a[2], a[7])
        macc("_o3", a[3], a[4]); maccc("_o4", a[3], a[6]); b.emit("addc.u64 _o5, 0, 0;")
        macc("_o4", a[4], a[5]); macend("_o5", a[4], a[7])
        macc("_o5", a[5], a[6]); mcinit("_o6", a[6], a[7])

        for i in range(1, 7):
            b.emit(f"mov.b64 {{_el{i}, _eh{i}}}, _e{i};")
        for i in range(7):
            b.emit(f"mov.b64 {{_ol{i}, _oh{i}}}, _o{i};")
        b.emit("add.cc.u32  _el1, _el1, _oh0;")
        b.emit("addc.cc.u32 _eh1, _eh1, _ol1;")
        for i in range(2, 7):
            b.emit(f"addc.cc.u32 _el{i}, _el{i}, _oh{i - 1};")
            b.emit(f"addc.cc.u32 _eh{i}, _eh{i}, _ol{i};")
        b.emit("addc.u32    _e14, _oh6, 0;")
        b.emit(f"add.cc.u32  {u[1]},  _ol0, _ol0;")
        for i in range(1, 7):
            b.emit(f"addc.cc.u32 {u[2 * i]},     _el{i}, _el{i};")
            b.emit(f"addc.cc.u32 {u[2 * i + 1]}, _eh{i}, _eh{i};")
        b.emit(f"addc.cc.u32 {u[14]}, _e14, _e14;")
        b.emit(f"addc.u32    {u[15]}, 0, 0;")
        for i in range(7):
            b.emit(f"mov.b64 _o{i}, {{{u[2 * i + 2]}, {u[2 * i + 3]}}};")
        b.emit(f"mul.wide.u32 _p, {a[0]}, {a[0]};")
        b.emit(f"mov.b64 {{{u[0]}, _dh0}}, _p;")
        b.emit(f"add.cc.u32 {u[1]}, {u[1]}, _dh0;")
        for i in range(6):
            maccc(f"_o{i}", a[i + 1], a[i + 1])
        macend("_o6", a[7], a[7])
        for i in range(7):
            b.emit(f"mov.b64 {{{u[2 * i + 2]}, {u[2 * i + 3]}}}, _o{i};")
    emit_fe_reduce_512(b, dst, u, is_sm61=is_sm61, do_norm=do_norm)
    b.close_block()


def emit_fn_fe_mul(b: PtxBuilder, is_sm61: bool) -> None:
    """Module-local IPRA .func for 256-bit field mul (.param .b8[32] CUDA ABI return -> GPRs, 0 B stack!)."""
    b.emit(".func (.param .align 4 .b8 _ret[32]) fn_fe_mul(")
    b.emit("    .reg .u32 _a0, .reg .u32 _a1, .reg .u32 _a2, .reg .u32 _a3,")
    b.emit("    .reg .u32 _a4, .reg .u32 _a5, .reg .u32 _a6, .reg .u32 _a7,")
    b.emit("    .reg .u32 _b0, .reg .u32 _b1, .reg .u32 _b2, .reg .u32 _b3,")
    b.emit("    .reg .u32 _b4, .reg .u32 _b5, .reg .u32 _b6, .reg .u32 _b7)")
    b.open_block()
    r = [f"_r{i}" for i in range(8)]
    b.emit(".reg .u32 " + ", ".join(r) + ";")
    emit_fe_mul(b, r, [f"_a{i}" for i in range(8)], [f"_b{i}" for i in range(8)], is_sm61=is_sm61, do_norm=False)
    for i in range(8):
        b.emit(f"st.param.u32 [_ret + {4 * i}], {r[i]};")
    b.emit("ret;")
    b.close_block()


def emit_fn_fe_sqr(b: PtxBuilder, is_sm61: bool) -> None:
    """Module-local IPRA .func for 256-bit field sqr (.param .b8[32] CUDA ABI return -> GPRs, 0 B stack!)."""
    b.emit(".func (.param .align 4 .b8 _ret[32]) fn_fe_sqr(")
    b.emit("    .reg .u32 _a0, .reg .u32 _a1, .reg .u32 _a2, .reg .u32 _a3,")
    b.emit("    .reg .u32 _a4, .reg .u32 _a5, .reg .u32 _a6, .reg .u32 _a7)")
    b.open_block()
    r = [f"_r{i}" for i in range(8)]
    b.emit(".reg .u32 " + ", ".join(r) + ";")
    emit_fe_sqr(b, r, [f"_a{i}" for i in range(8)], is_sm61=is_sm61, do_norm=False)
    for i in range(8):
        b.emit(f"st.param.u32 [_ret + {4 * i}], {r[i]};")
    b.emit("ret;")
    b.close_block()


# ==================== SHA-256 + RIPEMD-160 Pure-PTX Emitters ====================

def _emit_sha_sigma0(b: PtxBuilder, dst: str, v: str, t0: str, t1: str, t2: str) -> None:
    b.emit(f"shf.r.wrap.b32 {t0}, {v}, {v}, 7;")
    b.emit(f"shf.r.wrap.b32 {t1}, {v}, {v}, 18;")
    b.emit(f"shr.u32        {t2}, {v}, 3;")
    b.emit(f"lop3.b32       {dst}, {t0}, {t1}, {t2}, 0x96;")


def _emit_sha_sigma1(b: PtxBuilder, dst: str, v: str, t0: str, t1: str, t2: str) -> None:
    b.emit(f"shf.r.wrap.b32 {t0}, {v}, {v}, 17;")
    b.emit(f"shf.r.wrap.b32 {t1}, {v}, {v}, 19;")
    b.emit(f"shr.u32        {t2}, {v}, 10;")
    b.emit(f"lop3.b32       {dst}, {t0}, {t1}, {t2}, 0x96;")


def _emit_sha_big_s1(b: PtxBuilder, dst: str, e: str, t0: str, t1: str, t2: str) -> None:
    b.emit(f"shf.r.wrap.b32 {t0}, {e}, {e}, 6;")
    b.emit(f"shf.r.wrap.b32 {t1}, {e}, {e}, 11;")
    b.emit(f"shf.r.wrap.b32 {t2}, {e}, {e}, 25;")
    b.emit(f"lop3.b32       {dst}, {t0}, {t1}, {t2}, 0x96;")


def _emit_sha_big_s0(b: PtxBuilder, dst: str, a: str, t0: str, t1: str, t2: str) -> None:
    b.emit(f"shf.r.wrap.b32 {t0}, {a}, {a}, 2;")
    b.emit(f"shf.r.wrap.b32 {t1}, {a}, {a}, 13;")
    b.emit(f"shf.r.wrap.b32 {t2}, {a}, {a}, 22;")
    b.emit(f"lop3.b32       {dst}, {t0}, {t1}, {t2}, 0x96;")


def _emit_rmd_step(
    b: PtxBuilder,
    kind: str,
    f_name: str,
    a: str,
    bb: str,
    c: str,
    d: str,
    e: str,
    x_reg: Optional[str],
    k_imm: int,
    rot_s: int,
    t0: str,
    t1: str,
    is_sm61: bool,
) -> Tuple[str, str, str, str, str]:
    """Emits 1 RIPEMD-160 step with explicit 3-input IADD3 grouping and returns rotated (a,b,c,d,e)."""
    imm8 = RMD_LOP3[f_name]
    b.emit(f"lop3.b32 {t0}, {bb}, {c}, {d}, {imm8};")
    if kind == "0":
        b.emit(f"add.u32  {t1}, {a}, {t0};")
    elif kind in ("K", "KN"):
        b.emit(f"add.u32  {t1}, {a}, {t0};")
        b.emit(f"add.u32  {t1}, {t1}, 0x{k_imm:08X};")
    elif kind == "X":
        assert x_reg is not None
        b.emit(f"add.u32  {t1}, {a}, {x_reg};")
        b.emit(f"add.u32  {t1}, {t1}, {t0};")
    elif kind == "XK":
        assert x_reg is not None
        if is_sm61:
            b.emit(f"add.u32  {t1}, {a}, 0x{k_imm:08X};")
            b.emit(f"add.u32  {t1}, {t1}, {x_reg};")
            b.emit(f"add.u32  {t1}, {t1}, {t0};")
        else:
            b.emit(f"add.u32  {t1}, {a}, {x_reg};")
            b.emit(f"add.u32  {t1}, {t1}, {t0};")
            b.emit(f"add.u32  {t1}, {t1}, 0x{k_imm:08X};")
    else:
        raise ValueError(kind)
    b.emit(f"shf.l.wrap.b32 {t1}, {t1}, {t1}, {rot_s};")
    b.emit(f"add.u32  {a}, {t1}, {e};")
    if kind != "KN":
        b.emit(f"shf.l.wrap.b32 {c}, {c}, {c}, 10;")
    # State rotation: new (a, b, c, d, e) = (e, old_a_now_t, bb, rot10(c), d)
    return (e, a, bb, c, d)


def emit_fn_ripemd160_finish_le8(b: PtxBuilder, is_sm61: bool) -> None:
    """Module-local cold .func: completes deferred rotl10 + Left 77..79 + Right 76..79 + 4-word target compare."""
    b.emit(".func (.reg .u32 _ret) fn_ripemd160_finish_le8(")
    b.emit("    .reg .u32 _al, .reg .u32 _bl, .reg .u32 _cl, .reg .u32 _dl, .reg .u32 _el,")
    b.emit("    .reg .u32 _ar, .reg .u32 _br, .reg .u32 _cr, .reg .u32 _dr, .reg .u32 _er,")
    b.emit("    .reg .u32 _x0, .reg .u32 _x3, .reg .u32 _x6)")
    b.open_block()
    b.emit(".reg .u32 _t0, _t1, _w, _tw;")
    b.emit(".reg .pred _p;")
    b.emit("mov.u32 _ret, 0;")
    b.emit("shf.l.wrap.b32 _dl, _dl, _dl, 10;")
    b.emit("shf.l.wrap.b32 _dr, _dr, _dr, 10;")
    al, bl, cl, dl, el = "_al", "_bl", "_cl", "_dl", "_el"
    ar, br, cr, dr, er = "_ar", "_br", "_cr", "_dr", "_er"
    al, bl, cl, dl, el = _emit_rmd_step(b, "XK", "F4", al, bl, cl, dl, el, "_x6", 0xA953FD4E, 8, "_t0", "_t1", is_sm61)
    al, bl, cl, dl, el = _emit_rmd_step(b, "K",  "F4", al, bl, cl, dl, el, None,  0xA953FD4E, 5, "_t0", "_t1", is_sm61)
    al, bl, cl, dl, el = _emit_rmd_step(b, "K",  "F4", al, bl, cl, dl, el, None,  0xA953FD4E, 6, "_t0", "_t1", is_sm61)
    ar, br, cr, dr, er = _emit_rmd_step(b, "X",  "F0", ar, br, cr, dr, er, "_x0", 0, 15, "_t0", "_t1", is_sm61)
    ar, br, cr, dr, er = _emit_rmd_step(b, "X",  "F0", ar, br, cr, dr, er, "_x3", 0, 13, "_t0", "_t1", is_sm61)
    ar, br, cr, dr, er = _emit_rmd_step(b, "0",  "F0", ar, br, cr, dr, er, None,  0, 11, "_t0", "_t1", is_sm61)
    ar, br, cr, dr, er = _emit_rmd_step(b, "0",  "F0", ar, br, cr, dr, er, None,  0, 11, "_t0", "_t1", is_sm61)

    checks = [
        (0xEFCDAB89, cl, dr, 0),
        (0x98BADCFE, dl, er, 4),
        (0xC3D2E1F0, al, br, 12),
        (0x67452301, bl, cr, 16),
    ]
    for iv_c, r_l, r_r, off in checks:
        b.emit(f"add.u32 _w, {r_l}, {r_r};")
        b.emit(f"add.u32 _w, _w, 0x{iv_c:08X};")
        b.emit(f"ld.const.u32 _tw, [c_target_w + {off}];")
        b.emit("setp.ne.u32 _p, _w, _tw;")
        b.emit("@_p bra L_fin_miss;")
    b.emit("mov.u32 _ret, 1;")
    b.emit("L_fin_miss:")
    b.emit("ret;")
    b.close_block()


def emit_fn_ripemd160_153_2chain(b: PtxBuilder, is_sm61: bool) -> None:
    """Module-local IPRA .func: 2-chain (L+R) unrolled 153-step T_2 early-reject RIPEMD-160."""
    b.emit(".func (.reg .u32 _ret) fn_ripemd160_153_2chain(")
    b.emit("    .reg .u32 _x0, .reg .u32 _x1, .reg .u32 _x2, .reg .u32 _x3,")
    b.emit("    .reg .u32 _x4, .reg .u32 _x5, .reg .u32 _x6, .reg .u32 _x7)")
    b.open_block()
    b.emit(".reg .u32 _t0, _t1, _t2;")
    b.emit(".reg .u32 _al, _bl, _cl, _dl, _el, _ar, _br, _cr, _dr, _er;")
    b.emit(".reg .pred _pm;")
    x = [f"_x{i}" for i in range(8)]
    # Right Step 0 & Step 1
    b.emit(f"add.u32 _t0, {x[5]}, 0xC81A035D; shf.l.wrap.b32 _t0, _t0, _t0, 8; add.u32 _cr, _t0, 0xC3D2E1F0;")
    b.emit("xor.b32 _t0, _cr, 0xFFCDAF9D; add.u32 _t0, _t0, 0x14756ED6; shf.l.wrap.b32 _t0, _t0, _t0, 9; add.u32 _br, _t0, 0x10325476;")
    # Left Step 0 & Step 1
    b.emit(f"add.u32 _t0, {x[0]}, 0xCE8A4602; shf.l.wrap.b32 _t0, _t0, _t0, 11; add.u32 _cl, _t0, 0xC3D2E1F0;")
    b.emit(f"xor.b32 _t0, _cl, 0x04BE51EB; add.u32 _t1, {x[1]}, 0xC3D2E1F0; add.u32 _t0, _t1, _t0; shf.l.wrap.b32 _t0, _t0, _t0, 14; add.u32 _bl, _t0, 0x10325476;")
    b.emit("mov.u32 _al, 0x10325476; mov.u32 _el, 0xEB73FA62; mov.u32 _dl, 0x36AE27BF;")
    b.emit("mov.u32 _ar, 0x10325476; mov.u32 _er, 0xEB73FA62; mov.u32 _dr, 0x36AE27BF;")
    al, bl, cl, dl, el = "_al", "_bl", "_cl", "_dl", "_el"
    ar, br, cr, dr, er = "_ar", "_br", "_cr", "_dr", "_er"
    for lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs in RMD_STEPS_2_75:
        lx = x[lxi] if lk in ("X", "XK") else None
        rx = x[rxi] if rk in ("X", "XK") else None
        al, bl, cl, dl, el = _emit_rmd_step(b, lk, lf, al, bl, cl, dl, el, lx, lki, ls, "_t0", "_t1", is_sm61)
        ar, br, cr, dr, er = _emit_rmd_step(b, rk, rf, ar, br, cr, dr, er, rx, rki, rs, "_t0", "_t1", is_sm61)
    al, bl, cl, dl, el = _emit_rmd_step(b, "KN", "F4", al, bl, cl, dl, el, None, 0xA953FD4E, 11, "_t0", "_t1", is_sm61)
    b.emit("mov.u32 _ret, 0;")
    b.emit(f"shf.l.wrap.b32 _t0, {bl}, {bl}, 10; shf.l.wrap.b32 _t1, {br}, {br}, 10; add.u32 _t0, _t0, _t1;")
    b.emit("ld.const.u32 _t2, [c_target_w2_sub];")
    b.emit("setp.ne.u32 _pm, _t0, _t2;")
    b.emit("@_pm bra L_r2c_done;")
    b.emit(
        f"call (_ret), fn_ripemd160_finish_le8, "
        f"({al}, {bl}, {cl}, {dl}, {el}, {ar}, {br}, {cr}, {dr}, {er}, {x[0]}, {x[3]}, {x[6]});"
    )
    b.emit("L_r2c_done:")
    b.emit("ret;")
    b.close_block()


def _emit_rmd_select_x(b: PtxBuilder, dst: str, xi_reg: str, x: Sequence[str]) -> None:
    """Warp-uniform fast select: dst = (xi < 8) ? x[xi] : 0 (0 spills, 0 SMEM, skips on xi==8)."""
    lbl_done = b.uid("Lrx_done")
    b.emit(f"mov.u32 {dst}, 0;")
    b.emit(f"setp.ge.u32 _px, {xi_reg}, 8;")
    b.emit(f"@_px bra {lbl_done};")
    b.emit(f"and.b32 _xb, {xi_reg}, 1; setp.ne.u32 _pb0, _xb, 0;")
    b.emit(f"and.b32 _xb, {xi_reg}, 2; setp.ne.u32 _pb1, _xb, 0;")
    b.emit(f"and.b32 _xb, {xi_reg}, 4; setp.ne.u32 _pb2, _xb, 0;")
    b.emit(f"selp.u32 _xt0, {x[1]}, {x[0]}, _pb0;")
    b.emit(f"selp.u32 _xt1, {x[3]}, {x[2]}, _pb0;")
    b.emit(f"selp.u32 _xt2, {x[5]}, {x[4]}, _pb0;")
    b.emit(f"selp.u32 _xt3, {x[7]}, {x[6]}, _pb0;")
    b.emit("selp.u32 _xt0, _xt1, _xt0, _pb1;")
    b.emit("selp.u32 _xt2, _xt3, _xt2, _pb1;")
    b.emit(f"selp.u32 {dst}, _xt2, _xt0, _pb2;")
    b.emit(f"{lbl_done}:")


def emit_fn_ripemd160_153_rolled(b: PtxBuilder, is_sm61: bool) -> None:
    """
    Module-local IPRA .func: 5-step-unrolled table-driven rolled 153-step RIPEMD-160 (~6 KiB L1I!).
    Runs 14 x 5 = 70 steps (2..71) with 0 state-rotation MOVs using static .const c_rmd_tbl[280],
    then 4.5 unrolled tail steps (72..76) + T_2 early-reject!
    """
    b.emit(".func (.reg .u32 _ret) fn_ripemd160_153_rolled(")
    b.emit("    .reg .u32 _x0, .reg .u32 _x1, .reg .u32 _x2, .reg .u32 _x3,")
    b.emit("    .reg .u32 _x4, .reg .u32 _x5, .reg .u32 _x6, .reg .u32 _x7)")
    b.open_block()
    b.emit(".reg .u64 _tptr;")
    b.emit(".reg .u32 _cnt, _lk, _rk, _lm, _rm, _rid, _lxi, _rxi, _rot, _lx, _rx, _fl, _fr;")
    b.emit(".reg .u32 _xb, _xt0, _xt1, _xt2, _xt3, _t0, _t1, _t2;")
    b.emit(".reg .u32 _al, _bl, _cl, _dl, _el, _ar, _br, _cr, _dr, _er;")
    b.emit(".reg .pred _pm, _px, _pb0, _pb1, _pb2, _plp;")
    x = [f"_x{i}" for i in range(8)]
    # Right Step 0 & Step 1
    b.emit(f"add.u32 _t0, {x[5]}, 0xC81A035D; shf.l.wrap.b32 _t0, _t0, _t0, 8; add.u32 _cr, _t0, 0xC3D2E1F0;")
    b.emit("xor.b32 _t0, _cr, 0xFFCDAF9D; add.u32 _t0, _t0, 0x14756ED6; shf.l.wrap.b32 _t0, _t0, _t0, 9; add.u32 _br, _t0, 0x10325476;")
    # Left Step 0 & Step 1
    b.emit(f"add.u32 _t0, {x[0]}, 0xCE8A4602; shf.l.wrap.b32 _t0, _t0, _t0, 11; add.u32 _cl, _t0, 0xC3D2E1F0;")
    b.emit(f"xor.b32 _t0, _cl, 0x04BE51EB; add.u32 _t1, {x[1]}, 0xC3D2E1F0; add.u32 _t0, _t1, _t0; shf.l.wrap.b32 _t0, _t0, _t0, 14; add.u32 _bl, _t0, 0x10325476;")
    b.emit("mov.u32 _al, 0x10325476; mov.u32 _el, 0xEB73FA62; mov.u32 _dl, 0x36AE27BF;")
    b.emit("mov.u32 _ar, 0x10325476; mov.u32 _er, 0xEB73FA62; mov.u32 _dr, 0x36AE27BF;")

    al, bl, cl, dl, el = "_al", "_bl", "_cl", "_dl", "_el"
    ar, br, cr, dr, er = "_ar", "_br", "_cr", "_dr", "_er"

    b.emit("mov.u64 _tptr, c_rmd_tbl;")
    b.emit("mov.u32 _cnt, 14;")
    b.emit("L_rmd5_loop:")
    for u in range(5):
        b.emit(f"ld.const.v4.u32 {{_lk, _rk, _lm, _rm}}, [_tptr + {16 * u}];")
        b.emit("shr.u32 _rid, _lm, 16;")
        # Warp-uniform 5-way F_L + F_R dispatch (1 branch taken for both chains!)
        l_r1 = b.uid("Lr_f1")
        l_r2 = b.uid("Lr_f2")
        l_r3 = b.uid("Lr_f3")
        l_r4 = b.uid("Lr_f4")
        l_fd = b.uid("Lr_fd")
        b.emit("setp.ne.u32 _px, _rid, 0;")
        b.emit(f"@_px bra {l_r1};")
        b.emit(f"lop3.b32 _fl, {bl}, {cl}, {dl}, 0x96; lop3.b32 _fr, {br}, {cr}, {dr}, 0x2D; bra {l_fd};")
        b.emit(f"{l_r1}:")
        b.emit("setp.ne.u32 _px, _rid, 1;")
        b.emit(f"@_px bra {l_r2};")
        b.emit(f"lop3.b32 _fl, {bl}, {cl}, {dl}, 0xCA; lop3.b32 _fr, {br}, {cr}, {dr}, 0xE4; bra {l_fd};")
        b.emit(f"{l_r2}:")
        b.emit("setp.ne.u32 _px, _rid, 2;")
        b.emit(f"@_px bra {l_r3};")
        b.emit(f"lop3.b32 _fl, {bl}, {cl}, {dl}, 0x59; lop3.b32 _fr, {br}, {cr}, {dr}, 0x59; bra {l_fd};")
        b.emit(f"{l_r3}:")
        b.emit("setp.ne.u32 _px, _rid, 3;")
        b.emit(f"@_px bra {l_r4};")
        b.emit(f"lop3.b32 _fl, {bl}, {cl}, {dl}, 0xE4; lop3.b32 _fr, {br}, {cr}, {dr}, 0xCA; bra {l_fd};")
        b.emit(f"{l_r4}:")
        b.emit(f"lop3.b32 _fl, {bl}, {cl}, {dl}, 0x2D; lop3.b32 _fr, {br}, {cr}, {dr}, 0x96;")
        b.emit(f"{l_fd}:")
        # Select lx, rx
        b.emit("and.b32 _lxi, _lm, 0xFF;")
        _emit_rmd_select_x(b, "_lx", "_lxi", x)
        b.emit("and.b32 _rxi, _rm, 0xFF;")
        _emit_rmd_select_x(b, "_rx", "_rxi", x)
        # Left step
        b.emit(f"add.u32 _t0, {al}, _lx; add.u32 _t0, _t0, _fl; add.u32 _t0, _t0, _lk;")
        b.emit("bfe.u32 _rot, _lm, 8, 8;")
        b.emit("shf.l.wrap.b32 _t0, _t0, _t0, _rot;")
        b.emit(f"add.u32 {al}, _t0, {el};")
        b.emit(f"shf.l.wrap.b32 {cl}, {cl}, {cl}, 10;")
        al, bl, cl, dl, el = el, al, bl, cl, dl
        # Right step
        b.emit(f"add.u32 _t0, {ar}, _rx; add.u32 _t0, _t0, _fr; add.u32 _t0, _t0, _rk;")
        b.emit("shr.u32 _rot, _rm, 8;")
        b.emit("shf.l.wrap.b32 _t0, _t0, _t0, _rot;")
        b.emit(f"add.u32 {ar}, _t0, {er};")
        b.emit(f"shf.l.wrap.b32 {cr}, {cr}, {cr}, 10;")
        ar, br, cr, dr, er = er, ar, br, cr, dr
    assert (al, bl, cl, dl, el) == ("_al", "_bl", "_cl", "_dl", "_el")
    assert (ar, br, cr, dr, er) == ("_ar", "_br", "_cr", "_dr", "_er")
    b.emit("add.u64 _tptr, _tptr, 80;")
    b.emit("sub.u32 _cnt, _cnt, 1;")
    b.emit("setp.ne.u32 _plp, _cnt, 0;")
    b.emit("@_plp bra L_rmd5_loop;")

    # Unrolled tail steps 72..75 (both) + 76 (Left only, KN)
    for lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs in RMD_STEPS_2_75[70:]:
        lx = x[lxi] if lk in ("X", "XK") else None
        rx = x[rxi] if rk in ("X", "XK") else None
        al, bl, cl, dl, el = _emit_rmd_step(b, lk, lf, al, bl, cl, dl, el, lx, lki, ls, "_t0", "_t1", is_sm61)
        ar, br, cr, dr, er = _emit_rmd_step(b, rk, rf, ar, br, cr, dr, er, rx, rki, rs, "_t0", "_t1", is_sm61)
    al, bl, cl, dl, el = _emit_rmd_step(b, "KN", "F4", al, bl, cl, dl, el, None, 0xA953FD4E, 11, "_t0", "_t1", is_sm61)

    b.emit("mov.u32 _ret, 0;")
    b.emit(f"shf.l.wrap.b32 _t0, {bl}, {bl}, 10; shf.l.wrap.b32 _t1, {br}, {br}, 10; add.u32 _t0, _t0, _t1;")
    b.emit("ld.const.u32 _t2, [c_target_w2_sub];")
    b.emit("setp.ne.u32 _pm, _t0, _t2;")
    b.emit("@_pm bra L_rrol_done;")
    b.emit(
        f"call (_ret), fn_ripemd160_finish_le8, "
        f"({al}, {bl}, {cl}, {dl}, {el}, {ar}, {br}, {cr}, {dr}, {er}, {x[0]}, {x[3]}, {x[6]});"
    )
    b.emit("L_rrol_done:")
    b.emit("ret;")
    b.close_block()


def emit_hash160_1way_body(
    b: PtxBuilder,
    ret_reg: str,
    d: Sequence[str],
    y_odd: str,
    is_sm61: bool,
    rolled_sha: bool = False,
    rmd_mode: str = "inline",
) -> None:
    """Emits 1-way 33-byte SHA-256 (optional rolled 3x16) + 153-step RIPEMD-160 (inline / 2chain / rolled)."""
    lbl_done = b.uid("Lh1_done")
    b.open_block()
    w = [f"_w{i}" for i in range(16)]
    st = ["_a", "_b", "_c", "_d", "_e", "_f", "_g", "_h"]
    b.emit(".reg .u32 " + ", ".join(w + st) + ";")
    if rolled_sha:
        b.emit(".reg .u64 _kptr;")
        b.emit(".reg .u32 _kcnt;")
    b.emit(".reg .u32 _t0, _t1, _t2, _s0, _s1, _ch, _mj, _kw, _c_iv;")
    if rmd_mode == "inline":
        b.emit(".reg .u32 _al, _bl, _cl, _dl, _el, _ar, _br, _cr, _dr, _er;")
    b.emit(".reg .pred _pm;")

    # Reverse-order pack w8..w0 (retiring d0..d7 early!)
    b.emit(f"shf.r.wrap.b32 {w[8]}, 0x80000000, {d[0]}, 8;")
    for k in range(7, 0, -1):
        b.emit(f"shf.r.wrap.b32 {w[k]}, {d[7 - k]}, {d[8 - k]}, 8;")
    b.emit(f"and.b32 _t0, {y_odd}, 1;")
    b.emit("or.b32  _t0, _t0, 2;")
    b.emit(f"shf.r.wrap.b32 {w[0]}, {d[7]}, _t0, 8;")

    # Round 0 (fully folded)
    b.emit(f"add.u32 _d, {w[0]}, 0x{SHA_R0_D_C:08X};")
    b.emit(f"add.u32 _h, {w[0]}, 0x{SHA_R0_H_C:08X};")

    # Round 1
    _emit_sha_big_s1(b, "_s1", "_d", "_t0", "_t1", "_t2")
    b.emit(f"and.b32 _ch, _d, 0x{SHA_R1_FGX:08X};")
    b.emit(f"xor.b32 _ch, _ch, 0x{SHA256_IV[5]:08X};")
    b.emit(f"add.u32 _t0, {w[1]}, 0x{SHA_R1_HK:08X};")
    b.emit("add.u32 _t0, _t0, _ch;")
    b.emit("add.u32 _t1, _t0, _s1;")
    _emit_sha_big_s0(b, "_s0", "_h", "_t0", "_t2", "_kw")
    b.emit(f"and.b32 _mj, _h, 0x{SHA_R1_MAJ_OR:08X};")
    b.emit(f"or.b32  _mj, _mj, 0x{SHA_R1_MAJ_AND:08X};")
    b.emit(f"add.u32 _c, _t1, 0x{SHA256_IV[2]:08X};")
    b.emit("add.u32 _g, _t1, _s0;")
    b.emit("add.u32 _g, _g, _mj;")

    # Round 2
    _emit_sha_big_s1(b, "_s1", "_c", "_t0", "_t1", "_t2")
    b.emit(f"mov.u32 _c_iv, 0x{SHA256_IV[4]:08X};")
    b.emit("lop3.b32 _ch, _c, _d, _c_iv, 0xCA;")
    b.emit(f"add.u32 _t0, {w[2]}, 0x{SHA_R2_HK:08X};")
    b.emit("add.u32 _t0, _t0, _ch;")
    b.emit("add.u32 _t1, _t0, _s1;")
    _emit_sha_big_s0(b, "_s0", "_g", "_t0", "_t2", "_kw")
    b.emit(f"mov.u32 _c_iv, 0x{SHA256_IV[0]:08X};")
    b.emit("lop3.b32 _mj, _g, _h, _c_iv, 0xE8;")
    b.emit(f"add.u32 _b, _t1, 0x{SHA256_IV[1]:08X};")
    b.emit("add.u32 _f, _t1, _s0;")
    b.emit("add.u32 _f, _f, _mj;")

    # Round 3
    _emit_sha_big_s1(b, "_s1", "_b", "_t0", "_t1", "_t2")
    b.emit("lop3.b32 _ch, _b, _c, _d, 0xCA;")
    b.emit(f"add.u32 _t0, {w[3]}, 0x{SHA_R3_HK:08X};")
    b.emit("add.u32 _t0, _t0, _ch;")
    b.emit("add.u32 _t1, _t0, _s1;")
    _emit_sha_big_s0(b, "_s0", "_f", "_t0", "_t2", "_kw")
    b.emit("lop3.b32 _mj, _f, _g, _h, 0xE8;")
    b.emit(f"add.u32 _a, _t1, 0x{SHA256_IV[0]:08X};")
    b.emit("add.u32 _e, _t1, _s0;")
    b.emit("add.u32 _e, _e, _mj;")

    cur = ["_e", "_f", "_g", "_h", "_a", "_b", "_c", "_d"]

    def sha_round_1(r: int, k_imm: Optional[int], w_reg: Optional[str], k_reg: Optional[str] = None) -> None:
        nonlocal cur
        A, B, C, D, E, F, G, H = cur
        _emit_sha_big_s1(b, "_s1", E, "_t0", "_t1", "_t2")
        b.emit(f"lop3.b32 _ch, {E}, {F}, {G}, 0xCA;")
        if k_reg is not None:
            assert w_reg is not None
            b.emit(f"add.u32 _t0, {H}, {w_reg}; add.u32 _t0, _t0, {k_reg};")
        elif w_reg is not None:
            assert k_imm is not None
            b.emit(f"add.u32 _t0, {H}, {w_reg}; add.u32 _t0, _t0, 0x{k_imm:08X};")
        else:
            assert k_imm is not None
            b.emit(f"add.u32 _t0, {H}, 0x{k_imm:08X};")
        b.emit("add.u32 _t1, _t0, _ch; add.u32 _t1, _t1, _s1;")
        _emit_sha_big_s0(b, "_s0", A, "_t0", "_t2", "_kw")
        b.emit(f"lop3.b32 _mj, {A}, {B}, {C}, 0xE8;")
        if r == 63 and not rolled_sha:
            b.emit(f"add.u32 {D}, {D}, _t1; add.u32 {D}, {D}, 0x{SHA256_IV[4]:08X};")
            b.emit(f"add.u32 {H}, _t1, _s0; add.u32 {H}, {H}, _mj; add.u32 {H}, {H}, 0x{SHA256_IV[0]:08X};")
        else:
            b.emit(f"add.u32 {D}, {D}, _t1;")
            b.emit(f"add.u32 {H}, _t1, _s0; add.u32 {H}, {H}, _mj;")
        cur = [H, A, B, C, D, E, F, G]

    if rolled_sha:
        for r in range(4, 16):
            if r <= 8:
                sha_round_1(r, SHA256_K[r], w[r])
            elif r <= 14:
                sha_round_1(r, SHA256_K[r], None)
            else:
                sha_round_1(r, (SHA256_K[15] + 0x108) & 0xFFFFFFFF, None)
        assert cur == st
        for k in range(9, 15):
            b.emit(f"mov.u32 {w[k]}, 0;")
        b.emit(f"mov.u32 {w[15]}, 0x00000108;")
        lbl_s1l = b.uid("Lsha1_r16")
        b.emit("mov.u64 _kptr, c_sha_K; add.u64 _kptr, _kptr, 64; mov.u32 _kcnt, 3;")
        b.emit(f"{lbl_s1l}:")
        for i in range(16):
            _emit_sha_sigma0(b, "_s0", w[(i + 1) & 15], "_t0", "_t1", "_t2")
            _emit_sha_sigma1(b, "_s1", w[(i + 14) & 15], "_t0", "_t1", "_t2")
            b.emit(f"add.u32 _t0, {w[i]}, {w[(i + 9) & 15]}; add.u32 _t0, _t0, _s0; add.u32 {w[i]}, _t0, _s1;")
            b.emit(f"ld.const.u32 _c_iv, [_kptr + {4 * i}];")
            sha_round_1(16 + i, None, w[i], k_reg="_c_iv")
        assert cur == st
        b.emit("add.u64 _kptr, _kptr, 64; sub.u32 _kcnt, _kcnt, 1; setp.ne.u32 _pm, _kcnt, 0;")
        b.emit(f"@_pm bra {lbl_s1l};")
        for idx in range(8):
            b.emit(f"add.u32 _t0, {cur[idx]}, 0x{SHA256_IV[idx]:08X}; prmt.b32 {w[idx]}, _t0, 0, 0x0123;")
        x = w[:8]
    else:
        for r in range(4, 64):
            if r <= 8:
                sha_round_1(r, SHA256_K[r], w[r])
            elif r <= 14:
                sha_round_1(r, SHA256_K[r], None)
            elif r == 15:
                sha_round_1(r, (SHA256_K[15] + 0x108) & 0xFFFFFFFF, None)
            else:
                i = r & 15
                if r == 16:
                    _emit_sha_sigma0(b, "_s0", w[1], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[0]}, {w[0]}, _s0;")
                elif r == 17:
                    _emit_sha_sigma0(b, "_s0", w[2], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[1]}, {w[1]}, _s0; add.u32 {w[1]}, {w[1]}, 0x00A50000;")
                elif r <= 21:
                    _emit_sha_sigma0(b, "_s0", w[i + 1], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1", w[i - 2], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[i]}, {w[i]}, _s0; add.u32 {w[i]}, {w[i]}, _s1;")
                elif r == 22:
                    _emit_sha_sigma0(b, "_s0", w[7], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1", w[4], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[6]}, {w[6]}, _s0; add.u32 {w[6]}, {w[6]}, 0x00000108; add.u32 {w[6]}, {w[6]}, _s1;")
                elif r == 23:
                    _emit_sha_sigma0(b, "_s0", w[8], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1", w[5], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w[7]}, {w[0]}; add.u32 _t0, _t0, _s0; add.u32 {w[7]}, _t0, _s1;")
                elif r == 24:
                    _emit_sha_sigma1(b, "_s1", w[6], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[8]}, {w[8]}, {w[1]}; add.u32 {w[8]}, {w[8]}, _s1;")
                elif r <= 29:
                    _emit_sha_sigma1(b, "_s1", w[i - 2], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[i]}, {w[i - 7]}, _s1;")
                elif r == 30:
                    _emit_sha_sigma1(b, "_s1", w[12], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w[14]}, {w[7]}, _s1; add.u32 {w[14]}, {w[14]}, 0x10420023;")
                elif r == 31:
                    _emit_sha_sigma0(b, "_s0", w[0], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1", w[13], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w[8]}, _s0; add.u32 _t0, _t0, 0x00000108; add.u32 {w[15]}, _t0, _s1;")
                else:
                    _emit_sha_sigma0(b, "_s0", w[(i + 1) & 15], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1", w[(i + 14) & 15], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w[i]}, {w[(i + 9) & 15]}; add.u32 _t0, _t0, _s0; add.u32 {w[i]}, _t0, _s1;")
                sha_round_1(r, SHA256_K[r], w[i])

            if r == 60:
                b.emit(f"add.u32 _t0, {cur[0]}, 0x{SHA256_IV[3]:08X}; prmt.b32 {w[1]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t0, {cur[4]}, 0x{SHA256_IV[7]:08X}; prmt.b32 {w[2]}, _t0, 0, 0x0123;")
            elif r == 61:
                b.emit(f"add.u32 _t0, {cur[0]}, 0x{SHA256_IV[2]:08X}; prmt.b32 {w[3]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t0, {cur[4]}, 0x{SHA256_IV[6]:08X}; prmt.b32 {w[4]}, _t0, 0, 0x0123;")
            elif r == 62:
                b.emit(f"add.u32 _t0, {cur[0]}, 0x{SHA256_IV[1]:08X}; prmt.b32 {w[5]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t0, {cur[4]}, 0x{SHA256_IV[5]:08X}; prmt.b32 {w[9]}, _t0, 0, 0x0123;")
                if rmd_mode == "inline":
                    b.emit(f"add.u32 _t0, {w[9]}, 0xC81A035D; shf.l.wrap.b32 _t0, _t0, _t0, 8; add.u32 _cr, _t0, 0xC3D2E1F0;")
                    b.emit("xor.b32 _t0, _cr, 0xFFCDAF9D; add.u32 _t0, _t0, 0x14756ED6; shf.l.wrap.b32 _t0, _t0, _t0, 9; add.u32 _br, _t0, 0x10325476;")
        b.emit(f"prmt.b32 {w[7]}, {cur[0]}, 0, 0x0123;")
        b.emit(f"prmt.b32 {w[6]}, {cur[4]}, 0, 0x0123;")
        x = [w[7], w[5], w[3], w[1], w[6], w[9], w[4], w[2]]

    if rmd_mode == "func_2chain":
        b.emit(f"call ({ret_reg}), fn_ripemd160_153_2chain, ({', '.join(x)});")
    elif rmd_mode == "rolled":
        b.emit(f"call ({ret_reg}), fn_ripemd160_153_rolled, ({', '.join(x)});")
    else:
        if rolled_sha:
            b.emit(f"add.u32 _t0, {x[5]}, 0xC81A035D; shf.l.wrap.b32 _t0, _t0, _t0, 8; add.u32 _cr, _t0, 0xC3D2E1F0;")
            b.emit("xor.b32 _t0, _cr, 0xFFCDAF9D; add.u32 _t0, _t0, 0x14756ED6; shf.l.wrap.b32 _t0, _t0, _t0, 9; add.u32 _br, _t0, 0x10325476;")
        b.emit(f"add.u32 _t0, {x[0]}, 0xCE8A4602; shf.l.wrap.b32 _t0, _t0, _t0, 11; add.u32 _cl, _t0, 0xC3D2E1F0;")
        b.emit(f"xor.b32 _t0, _cl, 0x04BE51EB; add.u32 _t1, {x[1]}, 0xC3D2E1F0; add.u32 _t0, _t1, _t0; shf.l.wrap.b32 _t0, _t0, _t0, 14; add.u32 _bl, _t0, 0x10325476;")
        b.emit("mov.u32 _al, 0x10325476; mov.u32 _el, 0xEB73FA62; mov.u32 _dl, 0x36AE27BF;")
        b.emit("mov.u32 _ar, 0x10325476; mov.u32 _er, 0xEB73FA62; mov.u32 _dr, 0x36AE27BF;")
        al, bl, cl, dl, el = "_al", "_bl", "_cl", "_dl", "_el"
        ar, br, cr, dr, er = "_ar", "_br", "_cr", "_dr", "_er"
        for lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs in RMD_STEPS_2_75:
            lx = x[lxi] if lk in ("X", "XK") else None
            rx = x[rxi] if rk in ("X", "XK") else None
            al, bl, cl, dl, el = _emit_rmd_step(b, lk, lf, al, bl, cl, dl, el, lx, lki, ls, "_t0", "_t1", is_sm61)
            ar, br, cr, dr, er = _emit_rmd_step(b, rk, rf, ar, br, cr, dr, er, rx, rki, rs, "_t0", "_t1", is_sm61)
        al, bl, cl, dl, el = _emit_rmd_step(b, "KN", "F4", al, bl, cl, dl, el, None, 0xA953FD4E, 11, "_t0", "_t1", is_sm61)
        b.emit(f"mov.u32 {ret_reg}, 0;")
        b.emit(f"shf.l.wrap.b32 _t0, {bl}, {bl}, 10; shf.l.wrap.b32 _t1, {br}, {br}, 10; add.u32 _t0, _t0, _t1;")
        b.emit("ld.const.u32 _t2, [c_target_w2_sub];")
        b.emit("setp.ne.u32 _pm, _t0, _t2;")
        b.emit(f"@_pm bra {lbl_done};")
        b.emit(
            f"call ({ret_reg}), fn_ripemd160_finish_le8, "
            f"({al}, {bl}, {cl}, {dl}, {el}, {ar}, {br}, {cr}, {dr}, {er}, {x[0]}, {x[3]}, {x[6]});"
        )
        b.emit(f"{lbl_done}:")
    b.close_block()


def emit_fn_hash160_1way(b: PtxBuilder, is_sm61: bool) -> None:
    b.emit(".func (.reg .u32 _ret) fn_hash160_1way(")
    b.emit("    .reg .u32 _d0, .reg .u32 _d1, .reg .u32 _d2, .reg .u32 _d3,")
    b.emit("    .reg .u32 _d4, .reg .u32 _d5, .reg .u32 _d6, .reg .u32 _d7, .reg .u32 _yodd)")
    b.open_block()
    emit_hash160_1way_body(b, "_ret", [f"_d{i}" for i in range(8)], "_yodd", is_sm61=is_sm61, rolled_sha=False, rmd_mode="func_2chain")
    b.emit("ret;")
    b.close_block()


def emit_fn_hash160_1way_rolled(b: PtxBuilder, is_sm61: bool) -> None:
    b.emit(".func (.reg .u32 _ret) fn_hash160_1way_rolled(")
    b.emit("    .reg .u32 _d0, .reg .u32 _d1, .reg .u32 _d2, .reg .u32 _d3,")
    b.emit("    .reg .u32 _d4, .reg .u32 _d5, .reg .u32 _d6, .reg .u32 _d7, .reg .u32 _yodd)")
    b.open_block()
    emit_hash160_1way_body(b, "_ret", [f"_d{i}" for i in range(8)], "_yodd", is_sm61=is_sm61, rolled_sha=True, rmd_mode="func_2chain")
    b.emit("ret;")
    b.close_block()


def emit_fn_hash160_1way_rmd(b: PtxBuilder, is_sm61: bool) -> None:
    b.emit(".func (.reg .u32 _ret) fn_hash160_1way_rmd(")
    b.emit("    .reg .u32 _d0, .reg .u32 _d1, .reg .u32 _d2, .reg .u32 _d3,")
    b.emit("    .reg .u32 _d4, .reg .u32 _d5, .reg .u32 _d6, .reg .u32 _d7, .reg .u32 _yodd)")
    b.open_block()
    emit_hash160_1way_body(b, "_ret", [f"_d{i}" for i in range(8)], "_yodd", is_sm61=is_sm61, rolled_sha=True, rmd_mode="rolled")
    b.emit("ret;")
    b.close_block()


def emit_hash160_2way_inline(
    b: PtxBuilder,
    hit_mask: str,
    xp: Sequence[str],
    yp_odd: str,
    xm: Sequence[str],
    ym_odd: str,
    is_sm61: bool,
    rolled_sha: bool = False,
    rmd_mode: str = "unrolled",
) -> None:
    """
    Inline 2-way interleaved 33-byte SHA-256 + 153-step T_2 early-reject RIPEMD-160:
      - rolled_sha=False/True (unrolled vs 3x16 loop via static c_sha_K[64])
      - rmd_mode:
          "unrolled"    -> 4-chain (L0, R0, L1, R1) inline (~29 KiB)
          "func_2chain" -> 2x call fn_ripemd160_153_2chain (~14 KiB, 0 extra ALU!)
          "rolled"      -> 2x call fn_ripemd160_153_rolled (~6 KiB, 14x5 table loop!)
    """
    lbl_done = b.uid("Lh2_done")
    lbl_chk1 = b.uid("Lh2_chk1")
    b.open_block()
    w0 = [f"_w0_{i}" for i in range(16)]
    w1 = [f"_w1_{i}" for i in range(16)]
    st0 = ["_a0", "_b0", "_c0", "_d0", "_e0", "_f0", "_g0", "_h0"]
    st1 = ["_a1", "_b1", "_c1", "_d1", "_e1", "_f1", "_g1", "_h1"]
    b.emit(".reg .u32 " + ", ".join(w0 + w1) + ";")
    b.emit(".reg .u32 " + ", ".join(st0 + st1) + ";")
    if rolled_sha:
        b.emit(".reg .u64 _kptr;")
        b.emit(".reg .u32 _kcnt;")
    b.emit(".reg .u32 _t0, _t1, _t2, _u1, _s0_0, _s0_1, _s1_0, _s1_1, _ch0, _ch1, _mj0, _mj1, _civ;")
    if rmd_mode == "unrolled":
        b.emit(".reg .u32 _al0, _bl0, _cl0, _dl0, _el0, _ar0, _br0, _cr0, _dr0, _er0;")
        b.emit(".reg .u32 _al1, _bl1, _cl1, _dl1, _el1, _ar1, _br1, _cr1, _dr1, _er1;")
    b.emit(".reg .pred _pm0, _pm1, _pany;")

    # Reverse-order pack w0[8..0] retiring xp[0..7], yp_odd immediately!
    b.emit(f"shf.r.wrap.b32 {w0[8]}, 0x80000000, {xp[0]}, 8;")
    for k in range(7, 0, -1):
        b.emit(f"shf.r.wrap.b32 {w0[k]}, {xp[7 - k]}, {xp[8 - k]}, 8;")
    b.emit(f"and.b32 _t0, {yp_odd}, 1;")
    b.emit("or.b32  _t0, _t0, 2;")
    b.emit(f"shf.r.wrap.b32 {w0[0]}, {xp[7]}, _t0, 8;")

    # Reverse-order pack w1[8..0] retiring xm[0..7], ym_odd immediately!
    b.emit(f"shf.r.wrap.b32 {w1[8]}, 0x80000000, {xm[0]}, 8;")
    for k in range(7, 0, -1):
        b.emit(f"shf.r.wrap.b32 {w1[k]}, {xm[7 - k]}, {xm[8 - k]}, 8;")
    b.emit(f"and.b32 _t0, {ym_odd}, 1;")
    b.emit("or.b32  _t0, _t0, 2;")
    b.emit(f"shf.r.wrap.b32 {w1[0]}, {xm[7]}, _t0, 8;")

    # Round 0 (fully folded for both lanes)
    b.emit(f"add.u32 _d0, {w0[0]}, 0x{SHA_R0_D_C:08X};")
    b.emit(f"add.u32 _d1, {w1[0]}, 0x{SHA_R0_D_C:08X};")
    b.emit(f"add.u32 _h0, {w0[0]}, 0x{SHA_R0_H_C:08X};")
    b.emit(f"add.u32 _h1, {w1[0]}, 0x{SHA_R0_H_C:08X};")

    # Round 1 (folded IVs)
    _emit_sha_big_s1(b, "_s1_0", "_d0", "_t0", "_t1", "_t2")
    _emit_sha_big_s1(b, "_s1_1", "_d1", "_t0", "_t1", "_t2")
    b.emit(f"and.b32 _ch0, _d0, 0x{SHA_R1_FGX:08X}; xor.b32 _ch0, _ch0, 0x{SHA256_IV[5]:08X};")
    b.emit(f"and.b32 _ch1, _d1, 0x{SHA_R1_FGX:08X}; xor.b32 _ch1, _ch1, 0x{SHA256_IV[5]:08X};")
    b.emit(f"add.u32 _t0, {w0[1]}, 0x{SHA_R1_HK:08X}; add.u32 _t0, _t0, _ch0; add.u32 _t1, _t0, _s1_0;")
    b.emit(f"add.u32 _t0, {w1[1]}, 0x{SHA_R1_HK:08X}; add.u32 _t0, _t0, _ch1; add.u32 _u1, _t0, _s1_1;")
    _emit_sha_big_s0(b, "_s0_0", "_h0", "_t0", "_t2", "_ch0")
    _emit_sha_big_s0(b, "_s0_1", "_h1", "_t0", "_t2", "_ch1")
    b.emit(f"and.b32 _mj0, _h0, 0x{SHA_R1_MAJ_OR:08X}; or.b32 _mj0, _mj0, 0x{SHA_R1_MAJ_AND:08X};")
    b.emit(f"and.b32 _mj1, _h1, 0x{SHA_R1_MAJ_OR:08X}; or.b32 _mj1, _mj1, 0x{SHA_R1_MAJ_AND:08X};")
    b.emit(f"add.u32 _c0, _t1, 0x{SHA256_IV[2]:08X}; add.u32 _c1, _u1, 0x{SHA256_IV[2]:08X};")
    b.emit("add.u32 _g0, _t1, _s0_0; add.u32 _g0, _g0, _mj0;")
    b.emit("add.u32 _g1, _u1, _s0_1; add.u32 _g1, _g1, _mj1;")

    # Round 2 (folded IVs)
    _emit_sha_big_s1(b, "_s1_0", "_c0", "_t0", "_t1", "_t2")
    _emit_sha_big_s1(b, "_s1_1", "_c1", "_t0", "_t1", "_t2")
    b.emit(f"mov.u32 _civ, 0x{SHA256_IV[4]:08X};")
    b.emit("lop3.b32 _ch0, _c0, _d0, _civ, 0xCA;")
    b.emit("lop3.b32 _ch1, _c1, _d1, _civ, 0xCA;")
    b.emit(f"add.u32 _t0, {w0[2]}, 0x{SHA_R2_HK:08X}; add.u32 _t0, _t0, _ch0; add.u32 _t1, _t0, _s1_0;")
    b.emit(f"add.u32 _t0, {w1[2]}, 0x{SHA_R2_HK:08X}; add.u32 _t0, _t0, _ch1; add.u32 _u1, _t0, _s1_1;")
    _emit_sha_big_s0(b, "_s0_0", "_g0", "_t0", "_t2", "_ch0")
    _emit_sha_big_s0(b, "_s0_1", "_g1", "_t0", "_t2", "_ch1")
    b.emit(f"mov.u32 _civ, 0x{SHA256_IV[0]:08X};")
    b.emit("lop3.b32 _mj0, _g0, _h0, _civ, 0xE8;")
    b.emit("lop3.b32 _mj1, _g1, _h1, _civ, 0xE8;")
    b.emit(f"add.u32 _b0, _t1, 0x{SHA256_IV[1]:08X}; add.u32 _b1, _u1, 0x{SHA256_IV[1]:08X};")
    b.emit("add.u32 _f0, _t1, _s0_0; add.u32 _f0, _f0, _mj0;")
    b.emit("add.u32 _f1, _u1, _s0_1; add.u32 _f1, _f1, _mj1;")

    # Round 3 (folded IVs)
    _emit_sha_big_s1(b, "_s1_0", "_b0", "_t0", "_t1", "_t2")
    _emit_sha_big_s1(b, "_s1_1", "_b1", "_t0", "_t1", "_t2")
    b.emit("lop3.b32 _ch0, _b0, _c0, _d0, 0xCA;")
    b.emit("lop3.b32 _ch1, _b1, _c1, _d1, 0xCA;")
    b.emit(f"add.u32 _t0, {w0[3]}, 0x{SHA_R3_HK:08X}; add.u32 _t0, _t0, _ch0; add.u32 _t1, _t0, _s1_0;")
    b.emit(f"add.u32 _t0, {w1[3]}, 0x{SHA_R3_HK:08X}; add.u32 _t0, _t0, _ch1; add.u32 _u1, _t0, _s1_1;")
    _emit_sha_big_s0(b, "_s0_0", "_f0", "_t0", "_t2", "_ch0")
    _emit_sha_big_s0(b, "_s0_1", "_f1", "_t0", "_t2", "_ch1")
    b.emit("lop3.b32 _mj0, _f0, _g0, _h0, 0xE8;")
    b.emit("lop3.b32 _mj1, _f1, _g1, _h1, 0xE8;")
    b.emit(f"add.u32 _a0, _t1, 0x{SHA256_IV[0]:08X}; add.u32 _a1, _u1, 0x{SHA256_IV[0]:08X};")
    b.emit("add.u32 _e0, _t1, _s0_0; add.u32 _e0, _e0, _mj0;")
    b.emit("add.u32 _e1, _u1, _s0_1; add.u32 _e1, _e1, _mj1;")

    c0 = ["_e0", "_f0", "_g0", "_h0", "_a0", "_b0", "_c0", "_d0"]
    c1 = ["_e1", "_f1", "_g1", "_h1", "_a1", "_b1", "_c1", "_d1"]

    def sha_round_2(r: int, k_imm: Optional[int], wr0: Optional[str], wr1: Optional[str], k_reg: Optional[str] = None) -> None:
        nonlocal c0, c1
        A0, B0, C0, D0, E0, F0, G0, H0 = c0
        A1, B1, C1, D1, E1, F1, G1, H1 = c1
        _emit_sha_big_s1(b, "_s1_0", E0, "_t0", "_t1", "_t2")
        _emit_sha_big_s1(b, "_s1_1", E1, "_t0", "_t1", "_t2")
        b.emit(f"lop3.b32 _ch0, {E0}, {F0}, {G0}, 0xCA;")
        b.emit(f"lop3.b32 _ch1, {E1}, {F1}, {G1}, 0xCA;")
        if k_reg is not None:
            assert wr0 is not None and wr1 is not None
            b.emit(f"add.u32 _t0, {H0}, {wr0}; add.u32 _t0, _t0, {k_reg};")
            b.emit("add.u32 _t1, _t0, _ch0; add.u32 _t1, _t1, _s1_0;")
            b.emit(f"add.u32 _t0, {H1}, {wr1}; add.u32 _t0, _t0, {k_reg};")
            b.emit("add.u32 _u1, _t0, _ch1; add.u32 _u1, _u1, _s1_1;")
        elif wr0 is not None:
            assert k_imm is not None
            b.emit(f"add.u32 _t0, {H0}, {wr0}; add.u32 _t0, _t0, 0x{k_imm:08X};")
            b.emit("add.u32 _t1, _t0, _ch0; add.u32 _t1, _t1, _s1_0;")
            b.emit(f"add.u32 _t0, {H1}, {wr1}; add.u32 _t0, _t0, 0x{k_imm:08X};")
            b.emit("add.u32 _u1, _t0, _ch1; add.u32 _u1, _u1, _s1_1;")
        else:
            assert k_imm is not None
            b.emit(f"add.u32 _t0, {H0}, 0x{k_imm:08X}; add.u32 _t1, _t0, _ch0; add.u32 _t1, _t1, _s1_0;")
            b.emit(f"add.u32 _t0, {H1}, 0x{k_imm:08X}; add.u32 _u1, _t0, _ch1; add.u32 _u1, _u1, _s1_1;")
        _emit_sha_big_s0(b, "_s0_0", A0, "_t0", "_t2", "_ch0")
        _emit_sha_big_s0(b, "_s0_1", A1, "_t0", "_t2", "_ch1")
        b.emit(f"lop3.b32 _mj0, {A0}, {B0}, {C0}, 0xE8;")
        b.emit(f"lop3.b32 _mj1, {A1}, {B1}, {C1}, 0xE8;")
        if r == 63 and not rolled_sha:
            b.emit(f"add.u32 {D0}, {D0}, _t1; add.u32 {D0}, {D0}, 0x{SHA256_IV[4]:08X};")
            b.emit(f"add.u32 {D1}, {D1}, _u1; add.u32 {D1}, {D1}, 0x{SHA256_IV[4]:08X};")
            b.emit(f"add.u32 {H0}, _t1, _s0_0; add.u32 {H0}, {H0}, _mj0; add.u32 {H0}, {H0}, 0x{SHA256_IV[0]:08X};")
            b.emit(f"add.u32 {H1}, _u1, _s0_1; add.u32 {H1}, {H1}, _mj1; add.u32 {H1}, {H1}, 0x{SHA256_IV[0]:08X};")
        else:
            b.emit(f"add.u32 {D0}, {D0}, _t1;")
            b.emit(f"add.u32 {D1}, {D1}, _u1;")
            b.emit(f"add.u32 {H0}, _t1, _s0_0; add.u32 {H0}, {H0}, _mj0;")
            b.emit(f"add.u32 {H1}, _u1, _s0_1; add.u32 {H1}, {H1}, _mj1;")
        c0 = [H0, A0, B0, C0, D0, E0, F0, G0]
        c1 = [H1, A1, B1, C1, D1, E1, F1, G1]

    if rolled_sha:
        # Rounds 4..15 (unrolled sparse message, ends with exact identity state rotation!)
        for r in range(4, 16):
            if r <= 8:
                sha_round_2(r, SHA256_K[r], w0[r], w1[r])
            elif r <= 14:
                sha_round_2(r, SHA256_K[r], None, None)
            else:
                sha_round_2(r, (SHA256_K[15] + 0x108) & 0xFFFFFFFF, None, None)
        assert c0 == st0 and c1 == st1
        for k in range(9, 15):
            b.emit(f"mov.u32 {w0[k]}, 0; mov.u32 {w1[k]}, 0;")
        b.emit(f"mov.u32 {w0[15]}, 0x00000108; mov.u32 {w1[15]}, 0x00000108;")
        lbl_shaloop = b.uid("Lsha2_r16")
        b.emit("mov.u64 _kptr, c_sha_K;")
        b.emit("add.u64 _kptr, _kptr, 64;")
        b.emit("mov.u32 _kcnt, 3;")
        b.emit(f"{lbl_shaloop}:")
        for i in range(16):
            _emit_sha_sigma0(b, "_s0_0", w0[(i + 1) & 15], "_t0", "_t1", "_t2")
            _emit_sha_sigma0(b, "_s0_1", w1[(i + 1) & 15], "_t0", "_t1", "_t2")
            _emit_sha_sigma1(b, "_s1_0", w0[(i + 14) & 15], "_t0", "_t1", "_t2")
            _emit_sha_sigma1(b, "_s1_1", w1[(i + 14) & 15], "_t0", "_t1", "_t2")
            b.emit(f"add.u32 _t0, {w0[i]}, {w0[(i + 9) & 15]}; add.u32 _t0, _t0, _s0_0; add.u32 {w0[i]}, _t0, _s1_0;")
            b.emit(f"add.u32 _t0, {w1[i]}, {w1[(i + 9) & 15]}; add.u32 _t0, _t0, _s0_1; add.u32 {w1[i]}, _t0, _s1_1;")
            b.emit(f"ld.const.u32 _civ, [_kptr + {4 * i}];")
            sha_round_2(16 + i, None, w0[i], w1[i], k_reg="_civ")
        assert c0 == st0 and c1 == st1
        b.emit("add.u64 _kptr, _kptr, 64;")
        b.emit("sub.u32 _kcnt, _kcnt, 1;")
        b.emit("setp.ne.u32 _pany, _kcnt, 0;")
        b.emit(f"@_pany bra {lbl_shaloop};")
        for idx in range(8):
            b.emit(f"add.u32 _t0, {c0[idx]}, 0x{SHA256_IV[idx]:08X}; prmt.b32 {w0[idx]}, _t0, 0, 0x0123;")
            b.emit(f"add.u32 _t1, {c1[idx]}, 0x{SHA256_IV[idx]:08X}; prmt.b32 {w1[idx]}, _t1, 0, 0x0123;")
        x0 = w0[:8]
        x1 = w1[:8]
        if rmd_mode == "unrolled":
            # RIPEMD-160 Right Step 0 & Step 1 for both lanes
            b.emit(f"add.u32 _t0, {x0[5]}, 0xC81A035D; shf.l.wrap.b32 _t0, _t0, _t0, 8; add.u32 _cr0, _t0, 0xC3D2E1F0;")
            b.emit(f"add.u32 _t1, {x1[5]}, 0xC81A035D; shf.l.wrap.b32 _t1, _t1, _t1, 8; add.u32 _cr1, _t1, 0xC3D2E1F0;")
            b.emit("xor.b32 _t0, _cr0, 0xFFCDAF9D; add.u32 _t0, _t0, 0x14756ED6; shf.l.wrap.b32 _t0, _t0, _t0, 9; add.u32 _br0, _t0, 0x10325476;")
            b.emit("xor.b32 _t1, _cr1, 0xFFCDAF9D; add.u32 _t1, _t1, 0x14756ED6; shf.l.wrap.b32 _t1, _t1, _t1, 9; add.u32 _br1, _t1, 0x10325476;")
    else:
        for r in range(4, 64):
            if r <= 8:
                sha_round_2(r, SHA256_K[r], w0[r], w1[r])
            elif r <= 14:
                sha_round_2(r, SHA256_K[r], None, None)
            elif r == 15:
                sha_round_2(r, (SHA256_K[15] + 0x108) & 0xFFFFFFFF, None, None)
            else:
                i = r & 15
                if r == 16:
                    _emit_sha_sigma0(b, "_s0_0", w0[1], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[1], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w0[0]}, {w0[0]}, _s0_0;")
                    b.emit(f"add.u32 {w1[0]}, {w1[0]}, _s0_1;")
                elif r == 17:
                    _emit_sha_sigma0(b, "_s0_0", w0[2], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[2], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w0[1]}, {w0[1]}, _s0_0; add.u32 {w0[1]}, {w0[1]}, 0x00A50000;")
                    b.emit(f"add.u32 {w1[1]}, {w1[1]}, _s0_1; add.u32 {w1[1]}, {w1[1]}, 0x00A50000;")
                elif r <= 21:
                    _emit_sha_sigma0(b, "_s0_0", w0[i + 1], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[i + 1], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_0", w0[i - 2], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[i - 2], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w0[i]}, {w0[i]}, _s0_0; add.u32 {w0[i]}, {w0[i]}, _s1_0;")
                    b.emit(f"add.u32 {w1[i]}, {w1[i]}, _s0_1; add.u32 {w1[i]}, {w1[i]}, _s1_1;")
                elif r == 22:
                    _emit_sha_sigma0(b, "_s0_0", w0[7], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[7], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_0", w0[4], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[4], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w0[6]}, _s0_0; add.u32 _t0, _t0, 0x00000108; add.u32 {w0[6]}, _t0, _s1_0;")
                    b.emit(f"add.u32 _t0, {w1[6]}, _s0_1; add.u32 _t0, _t0, 0x00000108; add.u32 {w1[6]}, _t0, _s1_1;")
                elif r == 23:
                    _emit_sha_sigma0(b, "_s0_0", w0[8], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[8], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_0", w0[5], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[5], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w0[7]}, {w0[0]}; add.u32 _t0, _t0, _s0_0; add.u32 {w0[7]}, _t0, _s1_0;")
                    b.emit(f"add.u32 _t0, {w1[7]}, {w1[0]}; add.u32 _t0, _t0, _s0_1; add.u32 {w1[7]}, _t0, _s1_1;")
                elif r == 24:
                    _emit_sha_sigma1(b, "_s1_0", w0[6], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[6], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w0[8]}, {w0[8]}, {w0[1]}; add.u32 {w0[8]}, {w0[8]}, _s1_0;")
                    b.emit(f"add.u32 {w1[8]}, {w1[8]}, {w1[1]}; add.u32 {w1[8]}, {w1[8]}, _s1_1;")
                elif r <= 29:
                    _emit_sha_sigma1(b, "_s1_0", w0[i - 2], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[i - 2], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w0[i]}, {w0[i - 7]}, _s1_0;")
                    b.emit(f"add.u32 {w1[i]}, {w1[i - 7]}, _s1_1;")
                elif r == 30:
                    _emit_sha_sigma1(b, "_s1_0", w0[12], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[12], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 {w0[14]}, {w0[7]}, _s1_0; add.u32 {w0[14]}, {w0[14]}, 0x10420023;")
                    b.emit(f"add.u32 {w1[14]}, {w1[7]}, _s1_1; add.u32 {w1[14]}, {w1[14]}, 0x10420023;")
                elif r == 31:
                    _emit_sha_sigma0(b, "_s0_0", w0[0], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[0], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_0", w0[13], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[13], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w0[8]}, _s0_0; add.u32 _t0, _t0, 0x00000108; add.u32 {w0[15]}, _t0, _s1_0;")
                    b.emit(f"add.u32 _t0, {w1[8]}, _s0_1; add.u32 _t0, _t0, 0x00000108; add.u32 {w1[15]}, _t0, _s1_1;")
                else:
                    _emit_sha_sigma0(b, "_s0_0", w0[(i + 1) & 15], "_t0", "_t1", "_t2")
                    _emit_sha_sigma0(b, "_s0_1", w1[(i + 1) & 15], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_0", w0[(i + 14) & 15], "_t0", "_t1", "_t2")
                    _emit_sha_sigma1(b, "_s1_1", w1[(i + 14) & 15], "_t0", "_t1", "_t2")
                    b.emit(f"add.u32 _t0, {w0[i]}, {w0[(i + 9) & 15]}; add.u32 _t0, _t0, _s0_0; add.u32 {w0[i]}, _t0, _s1_0;")
                    b.emit(f"add.u32 _t0, {w1[i]}, {w1[(i + 9) & 15]}; add.u32 _t0, _t0, _s0_1; add.u32 {w1[i]}, _t0, _s1_1;")
                sha_round_2(r, SHA256_K[r], w0[i], w1[i])

            # Dead W-ring recycling + early prmt.b32 byte-swap + RIPEMD Right Step 0/1 overlap
            if r == 60:
                b.emit(f"add.u32 _t0, {c0[0]}, 0x{SHA256_IV[3]:08X}; prmt.b32 {w0[1]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t1, {c1[0]}, 0x{SHA256_IV[3]:08X}; prmt.b32 {w1[1]}, _t1, 0, 0x0123;")
                b.emit(f"add.u32 _t0, {c0[4]}, 0x{SHA256_IV[7]:08X}; prmt.b32 {w0[2]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t1, {c1[4]}, 0x{SHA256_IV[7]:08X}; prmt.b32 {w1[2]}, _t1, 0, 0x0123;")
            elif r == 61:
                b.emit(f"add.u32 _t0, {c0[0]}, 0x{SHA256_IV[2]:08X}; prmt.b32 {w0[3]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t1, {c1[0]}, 0x{SHA256_IV[2]:08X}; prmt.b32 {w1[3]}, _t1, 0, 0x0123;")
                b.emit(f"add.u32 _t0, {c0[4]}, 0x{SHA256_IV[6]:08X}; prmt.b32 {w0[4]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t1, {c1[4]}, 0x{SHA256_IV[6]:08X}; prmt.b32 {w1[4]}, _t1, 0, 0x0123;")
            elif r == 62:
                b.emit(f"add.u32 _t0, {c0[0]}, 0x{SHA256_IV[1]:08X}; prmt.b32 {w0[5]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t1, {c1[0]}, 0x{SHA256_IV[1]:08X}; prmt.b32 {w1[5]}, _t1, 0, 0x0123;")
                b.emit(f"add.u32 _t0, {c0[4]}, 0x{SHA256_IV[5]:08X}; prmt.b32 {w0[9]}, _t0, 0, 0x0123;")
                b.emit(f"add.u32 _t1, {c1[4]}, 0x{SHA256_IV[5]:08X}; prmt.b32 {w1[9]}, _t1, 0, 0x0123;")
                if rmd_mode == "unrolled":
                    # Overlap RIPEMD-160 Right Step 0 & Step 1 for both lanes before Round 63!
                    b.emit(f"add.u32 _t0, {w0[9]}, 0xC81A035D; shf.l.wrap.b32 _t0, _t0, _t0, 8; add.u32 _cr0, _t0, 0xC3D2E1F0;")
                    b.emit(f"add.u32 _t1, {w1[9]}, 0xC81A035D; shf.l.wrap.b32 _t1, _t1, _t1, 8; add.u32 _cr1, _t1, 0xC3D2E1F0;")
                    b.emit("xor.b32 _t0, _cr0, 0xFFCDAF9D; add.u32 _t0, _t0, 0x14756ED6; shf.l.wrap.b32 _t0, _t0, _t0, 9; add.u32 _br0, _t0, 0x10325476;")
                    b.emit("xor.b32 _t1, _cr1, 0xFFCDAF9D; add.u32 _t1, _t1, 0x14756ED6; shf.l.wrap.b32 _t1, _t1, _t1, 9; add.u32 _br1, _t1, 0x10325476;")

        # Finalize s0, s4 into dead w7, w6
        b.emit(f"prmt.b32 {w0[7]}, {c0[0]}, 0, 0x0123;")
        b.emit(f"prmt.b32 {w1[7]}, {c1[0]}, 0, 0x0123;")
        b.emit(f"prmt.b32 {w0[6]}, {c0[4]}, 0, 0x0123;")
        b.emit(f"prmt.b32 {w1[6]}, {c1[4]}, 0, 0x0123;")

        x0 = [w0[7], w0[5], w0[3], w0[1], w0[6], w0[9], w0[4], w0[2]]
        x1 = [w1[7], w1[5], w1[3], w1[1], w1[6], w1[9], w1[4], w1[2]]

    if rmd_mode == "func_2chain":
        b.emit(f"call (_t0), fn_ripemd160_153_2chain, ({', '.join(x0)});")
        b.emit(f"call (_t1), fn_ripemd160_153_2chain, ({', '.join(x1)});")
        b.emit("shl.b32 _t1, _t1, 1;")
        b.emit(f"or.b32 {hit_mask}, _t0, _t1;")
        b.close_block()
        return
    if rmd_mode == "rolled":
        b.emit(f"call (_t0), fn_ripemd160_153_rolled, ({', '.join(x0)});")
        b.emit(f"call (_t1), fn_ripemd160_153_rolled, ({', '.join(x1)});")
        b.emit("shl.b32 _t1, _t1, 1;")
        b.emit(f"or.b32 {hit_mask}, _t0, _t1;")
        b.close_block()
        return

    # RIPEMD-160 Left Step 0 & Step 1 for both lanes (4-chain unrolled)
    b.emit(f"add.u32 _t0, {x0[0]}, 0xCE8A4602; shf.l.wrap.b32 _t0, _t0, _t0, 11; add.u32 _cl0, _t0, 0xC3D2E1F0;")
    b.emit(f"add.u32 _t1, {x1[0]}, 0xCE8A4602; shf.l.wrap.b32 _t1, _t1, _t1, 11; add.u32 _cl1, _t1, 0xC3D2E1F0;")
    b.emit(f"xor.b32 _t0, _cl0, 0x04BE51EB; add.u32 _t2, {x0[1]}, 0xC3D2E1F0; add.u32 _t0, _t2, _t0; shf.l.wrap.b32 _t0, _t0, _t0, 14; add.u32 _bl0, _t0, 0x10325476;")
    b.emit(f"xor.b32 _t1, _cl1, 0x04BE51EB; add.u32 _u1, {x1[1]}, 0xC3D2E1F0; add.u32 _t1, _u1, _t1; shf.l.wrap.b32 _t1, _t1, _t1, 14; add.u32 _bl1, _t1, 0x10325476;")
    b.emit("mov.u32 _al0, 0x10325476; mov.u32 _el0, 0xEB73FA62; mov.u32 _dl0, 0x36AE27BF;")
    b.emit("mov.u32 _ar0, 0x10325476; mov.u32 _er0, 0xEB73FA62; mov.u32 _dr0, 0x36AE27BF;")
    b.emit("mov.u32 _al1, 0x10325476; mov.u32 _el1, 0xEB73FA62; mov.u32 _dl1, 0x36AE27BF;")
    b.emit("mov.u32 _ar1, 0x10325476; mov.u32 _er1, 0xEB73FA62; mov.u32 _dr1, 0x36AE27BF;")

    al0, bl0, cl0, dl0, el0 = "_al0", "_bl0", "_cl0", "_dl0", "_el0"
    ar0, br0, cr0, dr0, er0 = "_ar0", "_br0", "_cr0", "_dr0", "_er0"
    al1, bl1, cl1, dl1, el1 = "_al1", "_bl1", "_cl1", "_dl1", "_el1"
    ar1, br1, cr1, dr1, er1 = "_ar1", "_br1", "_cr1", "_dr1", "_er1"

    for lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs in RMD_STEPS_2_75:
        lx0 = x0[lxi] if lk in ("X", "XK") else None
        rx0 = x0[rxi] if rk in ("X", "XK") else None
        lx1 = x1[lxi] if lk in ("X", "XK") else None
        rx1 = x1[rxi] if rk in ("X", "XK") else None
        al0, bl0, cl0, dl0, el0 = _emit_rmd_step(b, lk, lf, al0, bl0, cl0, dl0, el0, lx0, lki, ls, "_t0", "_t1", is_sm61)
        ar0, br0, cr0, dr0, er0 = _emit_rmd_step(b, rk, rf, ar0, br0, cr0, dr0, er0, rx0, rki, rs, "_t2", "_u1", is_sm61)
        al1, bl1, cl1, dl1, el1 = _emit_rmd_step(b, lk, lf, al1, bl1, cl1, dl1, el1, lx1, lki, ls, "_t0", "_t1", is_sm61)
        ar1, br1, cr1, dr1, er1 = _emit_rmd_step(b, rk, rf, ar1, br1, cr1, dr1, er1, rx1, rki, rs, "_t2", "_u1", is_sm61)

    # Step 76 (Left only, both lanes)
    al0, bl0, cl0, dl0, el0 = _emit_rmd_step(b, "KN", "F4", al0, bl0, cl0, dl0, el0, None, 0xA953FD4E, 11, "_t0", "_t1", is_sm61)
    al1, bl1, cl1, dl1, el1 = _emit_rmd_step(b, "KN", "F4", al1, bl1, cl1, dl1, el1, None, 0xA953FD4E, 11, "_t2", "_u1", is_sm61)

    # 153-step T_2 early-reject for both lanes
    b.emit(f"mov.u32 {hit_mask}, 0;")
    b.emit(f"shf.l.wrap.b32 _t0, {bl0}, {bl0}, 10; shf.l.wrap.b32 _t1, {br0}, {br0}, 10; add.u32 _t0, _t0, _t1;")
    b.emit(f"shf.l.wrap.b32 _t2, {bl1}, {bl1}, 10; shf.l.wrap.b32 _u1, {br1}, {br1}, 10; add.u32 _t2, _t2, _u1;")
    b.emit("ld.const.u32 _t1, [c_target_w2_sub];")
    b.emit("setp.eq.u32 _pm0, _t0, _t1;")
    b.emit("setp.eq.u32 _pm1, _t2, _t1;")
    b.emit("or.pred _pany, _pm0, _pm1;")
    b.emit(f"@!_pany bra {lbl_done};")
    b.emit(f"@!_pm0 bra {lbl_chk1};")
    b.emit(
        f"call (_t0), fn_ripemd160_finish_le8, "
        f"({al0}, {bl0}, {cl0}, {dl0}, {el0}, {ar0}, {br0}, {cr0}, {dr0}, {er0}, {x0[0]}, {x0[3]}, {x0[6]});"
    )
    b.emit(f"or.b32 {hit_mask}, {hit_mask}, _t0;")
    b.emit(f"{lbl_chk1}:")
    b.emit(f"@!_pm1 bra {lbl_done};")
    b.emit(
        f"call (_t2), fn_ripemd160_finish_le8, "
        f"({al1}, {bl1}, {cl1}, {dl1}, {el1}, {ar1}, {br1}, {cr1}, {dr1}, {er1}, {x1[0]}, {x1[3]}, {x1[6]});"
    )
    b.emit("shl.b32 _t2, _t2, 1;")
    b.emit(f"or.b32 {hit_mask}, {hit_mask}, _t2;")
    b.emit(f"{lbl_done}:")
    b.close_block()


# ==================== Cold Hit Reporter & SafeGCD30 & Cold fe_mul .func ====================

def emit_fn_report_hit_global(b: PtxBuilder) -> None:
    b.emit(".func fn_report_hit_global(.reg .u64 _d_found, .reg .u64 _g_center, .reg .s64 _delta)")
    b.open_block()
    b.emit(".reg .u32 _prev, _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _lo, _hi, _sgn;")
    b.emit(".reg .pred _p;")
    b.emit("atom.global.cas.b32 _prev, [_d_found], 0, 1;")
    b.emit("setp.ne.u32 _p, _prev, 0;")
    b.emit("@_p bra L_hit_exit;")
    for i in range(8):
        b.emit(f"ld.global.u32 _b{i}, [_g_center + {4 * i}];")
    b.emit("mov.b64 {_lo, _hi}, _delta;")
    b.emit("shr.s32 _sgn, _hi, 31;")
    b.emit("add.cc.u32  _b0, _b0, _lo;")
    b.emit("addc.cc.u32 _b1, _b1, _hi;")
    for i in range(2, 7):
        b.emit(f"addc.cc.u32 _b{i}, _b{i}, _sgn;")
    b.emit("addc.u32    _b7, _b7, _sgn;")
    for i in range(8):
        b.emit(f"st.global.u32 [_d_found + {4 + 4 * i}], _b{i};")
    b.emit("L_hit_exit:")
    b.emit("ret;")
    b.close_block()


def _emit_p3a_t15(b: PtxBuilder, c_reg: str, a0_reg: str, b_reg: str) -> None:
    """15 steps of Period-3 public-sign a0-only 1-column marker-packed SafeGCD30."""
    b.open_block()
    b.emit(".reg .s32 _p3_cn, _p3_ck, _p3_b0, _p3_b1;")
    b.emit(".reg .u32 _p3_t;")
    b.emit(".reg .pred _p3_pcge, _p3_podd, _p3_pswap;")
    b.emit(f"setp.ge.s32 _p3_pcge, {c_reg}, 0;")
    for _ in range(5):
        # S0
        b.emit(f"and.b32 _p3_t, {b_reg}, 1;")
        b.emit(f"shr.s32 _p3_b0, {b_reg}, 1;")
        b.emit(f"neg.s32 _p3_cn, {c_reg};")
        b.emit("setp.ne.u32 _p3_podd, _p3_t, 0;")
        b.emit("setp.ne.and.u32 _p3_pswap, _p3_t, 0, _p3_pcge;")
        b.emit(f"sub.s32 _p3_b1, _p3_b0, {a0_reg};")
        b.emit(f"selp.s32 {a0_reg}, _p3_b0, {a0_reg}, _p3_pswap;")
        b.emit(f"selp.s32 {b_reg}, _p3_b1, _p3_b0, _p3_podd;")
        b.emit(f"selp.s32 {c_reg}, _p3_cn, {c_reg}, _p3_pswap;")
        b.emit(f"setp.ge.s32 _p3_pcge, {c_reg}, 0;")
        # S1
        b.emit(f"and.b32 _p3_t, {b_reg}, 1;")
        b.emit(f"shr.s32 _p3_b0, {b_reg}, 1;")
        b.emit(f"add.s32 _p3_ck, {c_reg}, 1;")
        b.emit("setp.ne.u32 _p3_podd, _p3_t, 0;")
        b.emit("setp.ne.and.u32 _p3_pswap, _p3_t, 0, _p3_pcge;")
        b.emit(f"sub.s32 _p3_b1, _p3_b0, {a0_reg};")
        b.emit(f"selp.s32 {a0_reg}, _p3_b0, {a0_reg}, _p3_pswap;")
        b.emit(f"selp.s32 {b_reg}, _p3_b1, _p3_b0, _p3_podd;")
        b.emit(f"selp.s32 {c_reg}, _p3_cn, _p3_ck, _p3_pswap;")
        b.emit(f"setp.ge.s32 _p3_pcge, {c_reg}, 0;")
        # S2
        b.emit(f"and.b32 _p3_t, {b_reg}, 1;")
        b.emit(f"shr.s32 _p3_b0, {b_reg}, 1;")
        b.emit(f"neg.s32 _p3_cn, {c_reg};")
        b.emit(f"add.s32 _p3_ck, {c_reg}, 1;")
        b.emit("setp.ne.u32 _p3_podd, _p3_t, 0;")
        b.emit("setp.ne.and.u32 _p3_pswap, _p3_t, 0, _p3_pcge;")
        b.emit(f"add.s32 _p3_b1, _p3_b0, {a0_reg};")
        b.emit("add.s32 _p3_b1, _p3_b1, 1;")
        b.emit(f"selp.s32 {a0_reg}, _p3_b0, {a0_reg}, _p3_pswap;")
        b.emit(f"selp.s32 {b_reg}, _p3_b1, _p3_b0, _p3_podd;")
        b.emit(f"selp.s32 {c_reg}, _p3_cn, _p3_ck, _p3_pswap;")
        b.emit(f"setp.ge.s32 _p3_pcge, {c_reg}, 0;")
    b.close_block()


def emit_fn_sg30_inv_8way(b: PtxBuilder) -> None:
    """
    Warp-cooperative 8-way 4-lane 23-batch Period-3 SafeGCD30 modular inversion.
    Exact parity with p71_fe_inv_sg30_4L_8way_smem in src/p71_cuda.cu.
    """
    b.emit(".func fn_sg30_inv_8way(.reg .u64 _s_roots, .reg .u32 _root_idx, .reg .u32 _num_roots, .reg .u32 _lane)")
    b.open_block()
    b.emit(".reg .u64 _sr_ptr, _p64, _acc64;")
    b.emit(".reg .u32 _base, _base1, _gl, _zflag, _isz, _batch, _f0, _g0, _flo, _glo, _f2lo, _g2lo, _w, _t, _t2;")
    b.emit(".reg .s32 _delta, _fhi, _ghi, _p3a0, _p3b, _A1, _f1, _g1, _v1, _r1, _u1, _q1;")
    b.emit(".reg .s32 _A2, _R2, _t2s, _m2, _k2, _row0, _row1, _ca, _cb, _mraw, _m, _c, _s, _f8;")
    # Reuse a single 8-reg I/O array for a -> ad -> out (-16 regs!)
    a = [f"_io{i}" for i in range(8)]
    ad = a
    out = a
    x = [f"_x{i}" for i in range(9)]
    peer = [f"_pr{i}" for i in range(9)]
    lo = [f"_lo{i}" for i in range(9)]
    hi = [f"_hi{i}" for i in range(9)]
    b.emit(".reg .u32 " + ", ".join(a) + ";")
    b.emit(".reg .s32 " + ", ".join(x + peer + lo + hi) + ";")
    b.emit(".reg .pred _p, _p2, _pgl0, _pgl1, _pgl2, _pisde, _podd, _pgz, _pall;")

    b.emit("and.b32 _base, _lane, 0xFFFFFFFC;")
    b.emit("or.b32  _base1, _base, 1;")
    b.emit("and.b32 _gl, _lane, 3;")
    b.emit("setp.eq.u32 _pgl0, _gl, 0;")
    b.emit("setp.eq.u32 _pgl1, _gl, 1;")
    b.emit("setp.eq.u32 _pgl2, _gl, 2;")
    b.emit("setp.ge.u32 _pisde, _gl, 2;")
    b.emit("and.b32 _t, _gl, 1;")
    b.emit("setp.ne.u32 _podd, _t, 0;")

    # Default a = 1, zflag = 0
    b.emit(f"mov.u32 {a[0]}, 1;")
    for i in range(1, 8):
        b.emit(f"mov.u32 {a[i]}, 0;")
    b.emit("mov.u32 _zflag, 0;")

    b.emit("mad.wide.u32 _sr_ptr, _root_idx, 32, _s_roots;")
    b.emit("setp.lt.u32 _p, _root_idx, _num_roots;")
    b.emit("and.pred _p2, _pgl0, _p;")
    b.emit("@!_p2 bra L_sg_skip_ld;")
    b.emit(f"ld.shared.v4.u32 {{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, [_sr_ptr];")
    b.emit(f"ld.shared.v4.u32 {{{a[4]}, {a[5]}, {a[6]}, {a[7]}}}, [_sr_ptr + 16];")
    emit_fe_norm(b, a)
    emit_fe_is_zero(b, "_p", a)
    b.emit("selp.u32 _zflag, 1, 0, _p;")
    b.emit(f"selp.u32 {a[0]}, 1, {a[0]}, _p;")
    b.emit("L_sg_skip_ld:")

    b.emit("shfl.sync.idx.b32 _isz, _zflag, _base, 31, 0xFFFFFFFF;")
    for i in range(8):
        b.emit(f"shfl.sync.idx.b32 {ad[i]}, {a[i]}, _base, 31, 0xFFFFFFFF;")

    # Initialize x[0..8] by gl in {0,1,2,3}
    b.emit("@!_pgl0 bra L_sg_init1;")
    for i in range(9):
        b.emit(f"mov.s32 {x[i]}, 0x{P30_LIMBS[i]:X};")
    b.emit("bra L_sg_init_done;")

    b.emit("L_sg_init1:")
    b.emit("@!_pgl1 bra L_sg_init2;")
    b.emit(f"and.b32 {x[0]}, {ad[0]}, 0x3FFFFFFF;")
    for k in range(1, 8):
        b.emit(f"shf.r.wrap.b32 _t, {ad[k - 1]}, {ad[k]}, {32 - 2 * k};")
        b.emit(f"and.b32 {x[k]}, _t, 0x3FFFFFFF;")
    b.emit(f"shr.u32 {x[8]}, {ad[7]}, 16;")
    b.emit("bra L_sg_init_done;")

    b.emit("L_sg_init2:")
    b.emit("@!_pgl2 bra L_sg_init3;")
    for i in range(9):
        b.emit(f"mov.s32 {x[i]}, 0;")
    b.emit("bra L_sg_init_done;")

    b.emit("L_sg_init3:")
    b.emit(f"mov.s32 {x[0]}, 1;")
    for i in range(1, 9):
        b.emit(f"mov.s32 {x[i]}, 0;")

    b.emit("L_sg_init_done:")
    b.emit("mov.s32 _delta, 0;")
    b.emit("mov.u32 _batch, 0;")

    b.emit("L_sg_loop:")
    # Early exit when batch >= 17 and all g == 0 across warp
    b.emit("setp.lt.u32 _p, _batch, 17;")
    b.emit("@_p bra L_sg_no_early;")
    b.emit("setp.ne.u32 _pgz, _gl, 1;")
    b.emit("@_pgz bra L_sg_vote;")
    b.emit(f"or.b32 _t, {x[0]}, {x[1]}; or.b32 _t2, {x[2]}, {x[3]}; or.b32 _t, _t, _t2;")
    b.emit(f"or.b32 _t2, {x[4]}, {x[5]}; or.b32 _t, _t, _t2;")
    b.emit(f"or.b32 _t2, {x[6]}, {x[7]}; or.b32 _t, _t, _t2; or.b32 _t, _t, {x[8]};")
    b.emit("setp.eq.u32 _pgz, _t, 0;")
    b.emit("L_sg_vote:")
    b.emit("vote.sync.all.pred _pall, _pgz, 0xFFFFFFFF;")
    b.emit("@_pall bra L_sg_done;")

    b.emit("L_sg_no_early:")
    b.emit(f"shfl.sync.idx.b32 _f0, {x[0]}, _base, 31, 0xFFFFFFFF;")
    b.emit(f"shfl.sync.idx.b32 _g0, {x[0]}, _base1, 31, 0xFFFFFFFF;")
    b.emit("and.b32 _flo, _f0, 0x7FFF;")
    b.emit("and.b32 _glo, _g0, 0x7FFF;")
    b.emit("shr.u32 _fhi, _f0, 15;")
    b.emit("shr.u32 _ghi, _g0, 15;")

    # First 15-step transition
    b.emit("shr.u32 _p3a0, _flo, 1;")
    b.emit("or.b32  _p3b,  _glo, 0x80000000;")
    _emit_p3a_t15(b, "_delta", "_p3a0", "_p3b")

    # Recover (u1, v1, q1, r1) and (f2_lo, g2_lo)
    b.emit("shl.b32 _A1, _p3a0, 1; or.b32 _A1, _A1, 1;")
    b.emit("shl.b32 _f1, _A1, 16; shr.s32 _f1, _f1, 16;")
    b.emit("shl.b32 _g1, _p3b,  16; shr.s32 _g1, _g1, 16;")
    b.emit("shr.s32 _v1, _A1, 16; neg.s32 _v1, _v1; shr.u32 _t, _A1, 15; and.b32 _t, _t, 1; sub.s32 _v1, _v1, _t;")
    b.emit("shr.s32 _r1, _p3b,  16; neg.s32 _r1, _r1; shr.u32 _t, _p3b,  15; and.b32 _t, _t, 1; sub.s32 _r1, _r1, _t;")
    # 15-bit Newton reciprocal w1 = f_lo^-1 mod 2^16
    b.emit("mul.lo.u32 _w, _flo, 3; xor.b32 _w, _w, 2;")
    b.emit("mul.lo.u32 _t, _flo, _w; sub.u32 _t, 2, _t; mul.lo.u32 _w, _w, _t;")
    b.emit("mul.lo.u32 _t, _flo, _w; sub.u32 _t, 2, _t; mul.lo.u32 _w, _w, _t;")
    # u1 = (((f1 << 15) - v1 * g_lo) * w1 << 15) >> 15
    b.emit("shl.b32 _t, _f1, 15; mul.lo.s32 _t2, _v1, _glo; sub.s32 _t, _t, _t2;")
    b.emit("mul.lo.u32 _u1, _t, _w; shl.b32 _u1, _u1, 15; shr.s32 _u1, _u1, 15;")
    b.emit("shl.b32 _t, _g1, 15; mul.lo.s32 _t2, _r1, _glo; sub.s32 _t, _t, _t2;")
    b.emit("mul.lo.u32 _q1, _t, _w; shl.b32 _q1, _q1, 15; shr.s32 _q1, _q1, 15;")
    # f2_lo = (f1 + u1*f_hi + v1*g_hi) & 0x7FFF
    b.emit("mad.lo.s32 _t, _u1, _fhi, _f1; mad.lo.s32 _t, _v1, _ghi, _t; and.b32 _f2lo, _t, 0x7FFF;")
    b.emit("mad.lo.s32 _t, _q1, _fhi, _g1; mad.lo.s32 _t, _r1, _ghi, _t; and.b32 _g2lo, _t, 0x7FFF;")

    # Second 15-step transition
    b.emit("shr.u32 _p3a0, _f2lo, 1;")
    b.emit("or.b32  _p3b,  _g2lo, 0x80000000;")
    _emit_p3a_t15(b, "_delta", "_p3a0", "_p3b")

    # Recover (ca, cb)
    b.emit("mul.lo.u32 _w, _f2lo, 3; xor.b32 _w, _w, 2;")
    b.emit("mul.lo.u32 _t, _f2lo, _w; sub.u32 _t, 2, _t; mul.lo.u32 _w, _w, _t;")
    b.emit("mul.lo.u32 _t, _f2lo, _w; sub.u32 _t, 2, _t; mul.lo.u32 _w, _w, _t;")
    b.emit("shl.b32 _A2, _p3a0, 1; or.b32 _A2, _A2, 1;")
    b.emit("selp.s32 _R2, _p3b, _A2, _podd;")
    b.emit("shl.b32 _t2s, _R2, 16; shr.s32 _t2s, _t2s, 16;")
    b.emit("shr.s32 _m2, _R2, 16; neg.s32 _m2, _m2; shr.u32 _t, _R2, 15; and.b32 _t, _t, 1; sub.s32 _m2, _m2, _t;")
    b.emit("shl.b32 _t, _t2s, 15; mul.lo.s32 _t2, _m2, _g2lo; sub.s32 _t, _t, _t2;")
    b.emit("mul.lo.u32 _k2, _t, _w; shl.b32 _k2, _k2, 15; shr.s32 _k2, _k2, 15;")
    b.emit("mul.lo.s32 _row0, _k2, _u1; mad.lo.s32 _row0, _m2, _q1, _row0;")
    b.emit("mul.lo.s32 _row1, _k2, _v1; mad.lo.s32 _row1, _m2, _r1, _row1;")
    b.emit("selp.s32 _ca, _row1, _row0, _podd;")
    b.emit("selp.s32 _cb, _row0, _row1, _podd;")

    # Exchange peer[0..8] and compute p = ca*x[i] + cb*peer[i]
    for i in range(9):
        b.emit(f"shfl.sync.bfly.b32 {peer[i]}, {x[i]}, 1, 31, 0xFFFFFFFF;")
    for i in range(9):
        b.emit(f"mul.wide.s32 _p64, _ca, {x[i]};")
        b.emit(f"mad.wide.s32 _p64, _cb, {peer[i]}, _p64;")
        b.emit(f"cvt.u32.u64  {lo[i]}, _p64; and.b32 {lo[i]}, {lo[i]}, 0x3FFFFFFF;")
        b.emit("shr.s64      _p64, _p64, 30;")
        b.emit(f"cvt.s32.s64  {hi[i]}, _p64;")

    # m_raw = (lo[0] * P71_P_INV30) & 0x3FFFFFFF
    b.emit(f"mul.lo.u32 _mraw, {lo[0]}, 0x{P71_P_INV30:08X};")
    b.emit("and.b32 _mraw, _mraw, 0x3FFFFFFF;")
    b.emit(f"setp.ge.s32 _p, {hi[8]}, 0;")
    b.emit("setp.ne.and.u32 _p2, _mraw, 0, _p;")
    b.emit("sub.s32 _t, _mraw, 0x40000000;")
    b.emit("selp.s32 _m, _t, _mraw, _p2;")
    b.emit("selp.s32 _m, _m, 0, _pisde;")

    # acc1 = (((int64)lo[0] - (int64)m * 977) >> 30) + (int64)(lo[1] + hi[0]) - (int64)m * 4
    b.emit(f"cvt.s64.s32 _acc64, {lo[0]};")
    b.emit("mul.wide.s32 _p64, _m, 977;")
    b.emit("sub.s64 _acc64, _acc64, _p64;")
    b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit(f"add.s32 _t, {lo[1]}, {hi[0]};")
    b.emit("cvt.s64.s32 _p64, _t;")
    b.emit("add.s64 _acc64, _acc64, _p64;")
    b.emit("mul.wide.s32 _p64, _m, 4;")
    b.emit("sub.s64 _acc64, _acc64, _p64;")
    b.emit(f"cvt.u32.u64 {x[0]}, _acc64; and.b32 {x[0]}, {x[0]}, 0x3FFFFFFF;")
    b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit("cvt.s32.s64 _c, _acc64;")

    # s2 = (int64)(lo[2] + hi[1]) + (int64)c
    b.emit(f"add.s32 _t, {lo[2]}, {hi[1]};")
    b.emit("cvt.s64.s32 _acc64, _t;")
    b.emit("cvt.s64.s32 _p64, _c;")
    b.emit("add.s64 _acc64, _acc64, _p64;")
    b.emit(f"cvt.u32.u64 {x[1]}, _acc64; and.b32 {x[1]}, {x[1]}, 0x3FFFFFFF;")
    b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit("cvt.s32.s64 _c, _acc64;")

    # i = 3..7
    for i in range(3, 8):
        b.emit(f"add.s32 _s, {lo[i]}, {hi[i - 1]};")
        b.emit("add.s32 _s, _s, _c;")
        b.emit(f"and.b32 {x[i - 1]}, _s, 0x3FFFFFFF;")
        b.emit("shr.s32 _c, _s, 30;")

    # acc8 = (int64)(lo[8] + hi[7]) + (int64)c + ((int64)m << 16)
    b.emit(f"add.s32 _t, {lo[8]}, {hi[7]};")
    b.emit("cvt.s64.s32 _acc64, _t;")
    b.emit("cvt.s64.s32 _p64, _c;")
    b.emit("add.s64 _acc64, _acc64, _p64;")
    b.emit("cvt.s64.s32 _p64, _m;")
    b.emit("shl.b64 _p64, _p64, 16;")
    b.emit("add.s64 _acc64, _acc64, _p64;")
    b.emit(f"cvt.u32.u64 {x[7]}, _acc64; and.b32 {x[7]}, {x[7]}, 0x3FFFFFFF;")
    b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit("cvt.s32.s64 _t, _acc64;")
    b.emit(f"add.s32 {x[8]}, _t, {hi[8]};")

    b.emit("add.u32 _batch, _batch, 1;")
    b.emit("setp.lt.u32 _p, _batch, 23;")
    b.emit("@_p bra L_sg_loop;")

    b.emit("L_sg_done:")
    b.emit(f"shfl.sync.idx.b32 _f8, {x[8]}, _base, 31, 0xFFFFFFFF;")
    for i in range(8):
        b.emit(f"mov.u32 {out[i]}, 0;")

    b.emit("setp.eq.u32 _p, _isz, 0;")
    b.emit("and.pred _p2, _pgl2, _p;")
    b.emit("@!_p2 bra L_sg_store;")

    # if (f8 < 0) negate x[0..8] in radix 2^30
    b.emit("setp.ge.s32 _p, _f8, 0;")
    b.emit("@_p bra L_sg_pos_loop;")
    b.emit("mov.s64 _acc64, 0;")
    for i in range(8):
        b.emit(f"cvt.s64.s32 _p64, {x[i]}; sub.s64 _acc64, _acc64, _p64;")
        b.emit(f"cvt.u32.u64 {x[i]}, _acc64; and.b32 {x[i]}, {x[i]}, 0x3FFFFFFF;")
        b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit(f"cvt.s64.s32 _p64, {x[8]}; sub.s64 _acc64, _acc64, _p64; cvt.s32.s64 {x[8]}, _acc64;")

    # while (x[8] < 0) add P30
    b.emit("L_sg_pos_loop:")
    b.emit(f"setp.ge.s32 _p, {x[8]}, 0;")
    b.emit("@_p bra L_sg_sub_chk;")
    b.emit("mov.s64 _acc64, 0;")
    for i in range(8):
        b.emit(f"cvt.s64.s32 _p64, {x[i]}; add.s64 _acc64, _acc64, _p64;")
        b.emit(f"add.s64 _acc64, _acc64, 0x{P30_LIMBS[i]:X};")
        b.emit(f"cvt.u32.u64 {x[i]}, _acc64; and.b32 {x[i]}, {x[i]}, 0x3FFFFFFF;")
        b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit(f"cvt.s64.s32 _p64, {x[8]}; add.s64 _acc64, _acc64, _p64;")
    b.emit(f"add.s64 _acc64, _acc64, 0x{P30_LIMBS[8]:X}; cvt.s32.s64 {x[8]}, _acc64;")
    b.emit("bra L_sg_pos_loop;")

    # if (x[8] >= 0x10000) sub P30
    b.emit("L_sg_sub_chk:")
    b.emit(f"setp.lt.s32 _p, {x[8]}, 0x10000;")
    b.emit("@_p bra L_sg_pack;")
    b.emit("mov.s64 _acc64, 0;")
    for i in range(8):
        b.emit(f"cvt.s64.s32 _p64, {x[i]}; add.s64 _acc64, _acc64, _p64;")
        b.emit(f"sub.s64 _acc64, _acc64, 0x{P30_LIMBS[i]:X};")
        b.emit(f"cvt.u32.u64 {x[i]}, _acc64; and.b32 {x[i]}, {x[i]}, 0x3FFFFFFF;")
        b.emit("shr.s64 _acc64, _acc64, 30;")
    b.emit(f"cvt.s64.s32 _p64, {x[8]}; add.s64 _acc64, _acc64, _p64;")
    b.emit(f"sub.s64 _acc64, _acc64, 0x{P30_LIMBS[8]:X}; cvt.s32.s64 {x[8]}, _acc64;")

    # Pack 9x30-bit -> 8x32-bit
    b.emit("L_sg_pack:")
    b.emit(f"shl.b32 _t, {x[1]}, 30; or.b32 {out[0]}, {x[0]}, _t;")
    for k in range(1, 8):
        b.emit(f"shr.u32 _t, {x[k]}, {2 * k}; shl.b32 _t2, {x[k + 1]}, {30 - 2 * k}; or.b32 {out[k]}, _t, _t2;")
    emit_fe_norm(b, out)

    b.emit("L_sg_store:")
    b.emit("setp.lt.u32 _p, _root_idx, _num_roots;")
    b.emit("and.pred _p2, _pgl2, _p;")
    b.emit("@!_p2 bra L_sg_ret;")
    b.emit(f"st.shared.v4.u32 [_sr_ptr],      {{{out[0]}, {out[1]}, {out[2]}, {out[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sr_ptr + 16], {{{out[4]}, {out[5]}, {out[6]}, {out[7]}}};")
    b.emit("L_sg_ret:")
    b.emit("ret;")
    b.close_block()


# ==================== Helper Macros for Kernel Body ====================

def emit_eval_q_safe(
    b: PtxBuilder,
    q: Sequence[str],
    px: Sequence[str],
    c_idx_reg: str,
    is_sm61: bool,
    use_fe_func: bool = False,
) -> None:
    """q = safe((px - c_mid_x[c])^2 - c_hdiff2[c]) in [1, p-1]."""
    lbl_nz = b.uid("Leq_nz")
    b.open_block()
    b.emit(".reg .u64 _ptr;")
    u = [f"_qu{i}" for i in range(8)]
    m = [f"_qm{i}" for i in range(8)]
    b.emit(".reg .u32 " + ", ".join(u + m) + ";")
    b.emit(".reg .pred _pz;")
    b.emit("mov.u64 _ptr, c_mid_x;")
    b.emit(f"mad.wide.u32 _ptr, {c_idx_reg}, 32, _ptr;")
    b.emit(f"ld.const.v4.u32 {{{m[0]}, {m[1]}, {m[2]}, {m[3]}}}, [_ptr];")
    b.emit(f"ld.const.v4.u32 {{{m[4]}, {m[5]}, {m[6]}, {m[7]}}}, [_ptr + 16];")
    emit_fe_sub(b, u, px, m, is_sm61=is_sm61)
    emit_fe_sqr(b, u, u, is_sm61=is_sm61, do_norm=False, use_func=use_fe_func)
    b.emit("mov.u64 _ptr, c_hdiff2;")
    b.emit(f"mad.wide.u32 _ptr, {c_idx_reg}, 32, _ptr;")
    b.emit(f"ld.const.v4.u32 {{{m[0]}, {m[1]}, {m[2]}, {m[3]}}}, [_ptr];")
    b.emit(f"ld.const.v4.u32 {{{m[4]}, {m[5]}, {m[6]}, {m[7]}}}, [_ptr + 16];")
    emit_fe_sub(b, q, u, m, is_sm61=is_sm61)
    emit_fe_norm(b, q)
    emit_fe_is_zero(b, "_pz", q)
    b.emit(f"@!_pz bra {lbl_nz};")
    b.emit(f"mov.u32 {q[0]}, 1;")
    for i in range(1, 8):
        b.emit(f"mov.u32 {q[i]}, 0;")
    b.emit(f"{lbl_nz}:")
    b.close_block()


def emit_smem_store_fe(b: PtxBuilder, slot_reg: str, threads: int, src: Sequence[str]) -> None:
    """Bank-conflict-free v4 (STS.128) transposed store: 2 halves of 16*THR bytes per slot."""
    b.open_block()
    b.emit(".reg .u64 _sm_p0;")
    b.emit(".reg .u32 _sm_lt;")
    b.emit("mov.u32 _sm_lt, %tid.x;")
    b.emit("mov.u64 _sm_p0, s_dyn_pref;")
    b.emit(f"mad.wide.u32 _sm_p0, {slot_reg}, {32 * threads}, _sm_p0;")
    b.emit("mad.wide.u32 _sm_p0, _sm_lt, 16, _sm_p0;")
    b.emit(f"st.shared.v4.u32 [_sm_p0],              {{{src[0]}, {src[1]}, {src[2]}, {src[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sm_p0 + {16 * threads}], {{{src[4]}, {src[5]}, {src[6]}, {src[7]}}};")
    b.close_block()


def emit_smem_load_fe(b: PtxBuilder, slot_reg: str, threads: int, dst: Sequence[str]) -> None:
    """Bank-conflict-free v4 (LDS.128) transposed load."""
    b.open_block()
    b.emit(".reg .u64 _sm_p0;")
    b.emit(".reg .u32 _sm_lt;")
    b.emit("mov.u32 _sm_lt, %tid.x;")
    b.emit("mov.u64 _sm_p0, s_dyn_pref;")
    b.emit(f"mad.wide.u32 _sm_p0, {slot_reg}, {32 * threads}, _sm_p0;")
    b.emit("mad.wide.u32 _sm_p0, _sm_lt, 16, _sm_p0;")
    b.emit(f"ld.shared.v4.u32 {{{dst[0]}, {dst[1]}, {dst[2]}, {dst[3]}}}, [_sm_p0];")
    b.emit(f"ld.shared.v4.u32 {{{dst[4]}, {dst[5]}, {dst[6]}, {dst[7]}}}, [_sm_p0 + {16 * threads}];")
    b.close_block()


def emit_smem_store_fe_const(b: PtxBuilder, slot_idx: int, threads: int, src: Sequence[str]) -> None:
    b.open_block()
    b.emit(".reg .u64 _sm_p0;")
    b.emit(".reg .u32 _sm_lt;")
    b.emit("mov.u32 _sm_lt, %tid.x;")
    b.emit("mov.u64 _sm_p0, s_dyn_pref;")
    b.emit("mad.wide.u32 _sm_p0, _sm_lt, 16, _sm_p0;")
    off0 = slot_idx * 32 * threads
    off1 = off0 + 16 * threads
    b.emit(f"st.shared.v4.u32 [_sm_p0 + {off0}], {{{src[0]}, {src[1]}, {src[2]}, {src[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sm_p0 + {off1}], {{{src[4]}, {src[5]}, {src[6]}, {src[7]}}};")
    b.close_block()


def emit_smem_load_fe_const(b: PtxBuilder, slot_idx: int, threads: int, dst: Sequence[str]) -> None:
    b.open_block()
    b.emit(".reg .u64 _sm_p0;")
    b.emit(".reg .u32 _sm_lt;")
    b.emit("mov.u32 _sm_lt, %tid.x;")
    b.emit("mov.u64 _sm_p0, s_dyn_pref;")
    b.emit("mad.wide.u32 _sm_p0, _sm_lt, 16, _sm_p0;")
    off0 = slot_idx * 32 * threads
    off1 = off0 + 16 * threads
    b.emit(f"ld.shared.v4.u32 {{{dst[0]}, {dst[1]}, {dst[2]}, {dst[3]}}}, [_sm_p0 + {off0}];")
    b.emit(f"ld.shared.v4.u32 {{{dst[4]}, {dst[5]}, {dst[6]}, {dst[7]}}}, [_sm_p0 + {off1}];")
    b.close_block()


def emit_block_batch_inv(
    b: PtxBuilder,
    dst: Sequence[str],
    val: Sequence[str],
    s_roots_sym: str,
    threads: int,
    is_sm61: bool,
    use_fe_func: bool = False,
) -> None:
    """5-stage warp butterfly (rolled stages 3..5) + 8-way 4-lane SafeGCD30 across CTA."""
    num_warps = threads // 32
    inv_warps = (num_warps + 7) // 8
    lbl_s1 = b.uid("Lbi_s1")
    lbl_s2 = b.uid("Lbi_s2")
    lbl_loop = b.uid("Lbi_loop")
    lbl_lskip = b.uid("Lbi_lskip")
    lbl_st = b.uid("Lbi_st")
    lbl_inv = b.uid("Lbi_inv")
    lbl_unw = b.uid("Lbi_unw")
    b.open_block()
    b.emit(".reg .u64 _sr_base, _sr_w;")
    b.emit(".reg .u32 _lt, _lane, _wid, _src, _ridx, _tmp, _stride, _mask;")
    p1 = [f"_bp1_{i}" for i in range(8)]
    pv = [f"_bpv_{i}" for i in range(8)]
    wk = [f"_bwk_{i}" for i in range(8)]
    pr = [f"_bpr_{i}" for i in range(8)]
    b.emit(".reg .u32 " + ", ".join(p1 + pv + wk + pr) + ";")
    b.emit(".reg .pred _podd, _p, _p2;")

    b.emit("mov.u32 _lt, %tid.x;")
    b.emit("and.b32 _lane, _lt, 31;")
    b.emit("shr.u32 _wid,  _lt, 5;")
    b.emit("and.b32 _tmp, _lane, 1;")
    b.emit("setp.ne.u32 _podd, _tmp, 0;")

    # Stage 1: stride 1
    for i in range(8):
        b.emit(f"shfl.sync.bfly.b32 {p1[i]}, {val[i]}, 1, 31, 0xFFFFFFFF;")
        b.emit(f"mov.u32 {pv[i]}, {p1[i]};")
    b.emit(f"@_podd bra {lbl_s1};")
    emit_fe_mul(b, pv, val, p1, is_sm61=is_sm61, do_norm=False, use_func=use_fe_func)
    b.emit(f"{lbl_s1}:")

    # Stage 2: stride 2
    b.emit("xor.b32 _src, _lane, 2; and.b32 _src, _src, 0xFFFFFFFE;")
    for i in range(8):
        b.emit(f"shfl.sync.idx.b32 {wk[i]}, {pv[i]}, _src, 31, 0xFFFFFFFF;")
    b.emit("and.b32 _src, _lane, 0xFFFFFFFE;")
    for i in range(8):
        b.emit(f"shfl.sync.idx.b32 {pv[i]}, {pv[i]}, _src, 31, 0xFFFFFFFF;")
    b.emit("and.b32 _tmp, _lane, 3;")
    b.emit("setp.ne.u32 _p, _tmp, 3;")
    b.emit(f"@_p bra {lbl_s2};")
    emit_fe_mul(b, wk, pv, wk, is_sm61=is_sm61, do_norm=False, use_func=use_fe_func)
    b.emit(f"{lbl_s2}:")

    # Stages 3, 4, 5 rolled: stride = 4, 8, 16 (saves 2 inlined fe_muls!)
    b.emit("mov.u32 _stride, 4;")
    b.emit(f"{lbl_loop}:")
    b.emit("sub.u32 _mask, _stride, 1;")
    b.emit("xor.b32 _src, _lane, _stride; or.b32 _src, _src, _mask;")
    for i in range(8):
        b.emit(f"shfl.sync.idx.b32 {pr[i]}, {wk[i]}, _src, 31, 0xFFFFFFFF;")
    b.emit("shl.b32 _mask, _stride, 1; sub.u32 _mask, _mask, 1;")
    b.emit("and.b32 _tmp, _lane, _mask;")
    b.emit("setp.ne.u32 _p, _tmp, _mask;")
    b.emit("and.pred _p2, _podd, _p;")
    b.emit(f"@_p2 bra {lbl_lskip};")
    emit_fe_mul(b, wk, wk, pr, is_sm61=is_sm61, do_norm=False, use_func=use_fe_func)
    b.emit(f"{lbl_lskip}:")
    b.emit("shl.b32 _stride, _stride, 1;")
    b.emit("setp.le.u32 _p, _stride, 16;")
    b.emit(f"@_p bra {lbl_loop};")

    b.emit(f"mov.u64 _sr_base, {s_roots_sym};")
    b.emit("mad.wide.u32 _sr_w, _wid, 32, _sr_base;")
    b.emit("setp.ne.u32 _p, _lane, 31;")
    b.emit(f"@_p bra {lbl_st};")
    b.emit(f"st.shared.v4.u32 [_sr_w],      {{{wk[0]}, {wk[1]}, {wk[2]}, {wk[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sr_w + 16], {{{wk[4]}, {wk[5]}, {wk[6]}, {wk[7]}}};")
    b.emit(f"{lbl_st}:")
    b.emit("bar.sync 0;")

    b.emit(f"setp.ge.u32 _p, _wid, {inv_warps};")
    b.emit(f"@_p bra {lbl_inv};")
    b.emit("shr.u32 _tmp, _lane, 2;")
    b.emit("mad.lo.u32 _ridx, _wid, 8, _tmp;")
    b.emit(f"mov.u32 _tmp, {num_warps};")
    b.emit("call fn_sg30_inv_8way, (_sr_base, _ridx, _tmp, _lane);")
    b.emit(f"{lbl_inv}:")
    b.emit("bar.sync 0;")

    b.emit(f"@_podd bra {lbl_unw};")
    b.emit(f"ld.shared.v4.u32 {{{pr[0]}, {pr[1]}, {pr[2]}, {pr[3]}}}, [_sr_w];")
    b.emit(f"ld.shared.v4.u32 {{{pr[4]}, {pr[5]}, {pr[6]}, {pr[7]}}}, [_sr_w + 16];")
    emit_fe_mul(b, wk, pr, wk, is_sm61=is_sm61, do_norm=False, use_func=use_fe_func)
    b.emit(f"{lbl_unw}:")
    b.emit("and.b32 _src, _lane, 0xFFFFFFFE;")
    for i in range(8):
        b.emit(f"shfl.sync.idx.b32 {pr[i]}, {wk[i]}, _src, 31, 0xFFFFFFFF;")
    emit_fe_mul(b, dst, pr, p1, is_sm61=is_sm61, do_norm=False, use_func=use_fe_func)
    b.close_block()


# ==================== Entry Configuration & Main Kernel Generator ====================

@dataclass(frozen=True)
class KernelSpec:
    kernel_id: str
    entry_name: str
    m: int
    bblk: int
    threads: int
    min_blocks: int
    maxnreg: Optional[int]
    use_2way: bool
    stash_p2_smem: bool = False  # If True (bblk==4), stash p2 in 1 extra dyn SMEM slot (-8 GPRs!)
    recompute_p2: bool = False   # If True (bblk==4), omit p2_r & recompute p2=p1*q(c0+1) at rr==2 (0 extra SMEM!)
    recompute_p1: bool = False   # If True (bblk==3), omit p1_r[0..7] & recompute p1 at rr==1 (-8 GPRs, 0 SMEM!)
    stash_pxpy: bool = False     # If True, stash px/py in 2 extra dyn SMEM slots during backward sweep
    use_fe_func: bool = False    # If True, call IPRA .func fn_fe_mul / fn_fe_sqr (tiny L1I!)
    rolled_sha: bool = False     # If True, roll 2-way SHA-256 Rounds 16..63 (3x16 loop using c_sha_K[64])
    rmd_mode: str = "unrolled"   # "unrolled" (4-chain), "func_2chain" (14 KiB .func, 0 extra ALU), "rolled" (~6 KiB 14x5 table loop!)

    @property
    def h(self) -> int:
        return self.m // 2

    @property
    def nb(self) -> int:
        return self.h // self.bblk

    @property
    def batch_keys(self) -> int:
        return 2 * self.m + 1

    @property
    def pref_slots(self) -> int:
        return max(1, self.nb - 1)

    @property
    def p2_smem_slot(self) -> int:
        return self.pref_slots

    @property
    def px_smem_slot(self) -> int:
        return self.pref_slots + (1 if self.stash_p2_smem else 0)

    @property
    def total_smem_slots(self) -> int:
        return self.pref_slots + (1 if self.stash_p2_smem else 0) + (2 if self.stash_pxpy else 0)

    @property
    def dyn_smem_bytes(self) -> int:
        return self.total_smem_slots * 32 * self.threads


def emit_p71_entry(b: PtxBuilder, sm: int, spec: KernelSpec) -> None:
    is_sm61 = (sm < 70)
    use_fe = spec.use_fe_func
    assert spec.m % 2 == 0 and 2 <= spec.m <= P71_ASM_MAX_M
    assert spec.bblk in (1, 2, 3, 4, 6) and (spec.h % spec.bblk) == 0
    assert not (spec.bblk == 6 and spec.recompute_p1), "bblk=6 uses p1_r as binary midpoint p3/p1"
    num_warps = spec.threads // 32
    s_roots_sym = f"s_wr_{spec.entry_name}"
    s_stop_sym = f"s_st_{spec.entry_name}"

    b.emit(
        f"// @btcroo-meta sm={sm} kernel_id={spec.kernel_id} entry={spec.entry_name} "
        f"m={spec.m} bblk={spec.bblk} threads={spec.threads} "
        f"min_blocks={spec.min_blocks} smem={spec.dyn_smem_bytes}"
    )
    b.emit(
        f".visible .entry {spec.entry_name}("
        ".param .u64 d_anchors, "
        ".param .u64 d_center_keys, "
        ".param .u32 active_threads, "
        ".param .u32 steps_per_call, "
        ".param .u64 d_found)"
    )
    b.emit(f".maxntid {spec.threads}, 1, 1")
    if spec.maxnreg is not None:
        b.emit(f".maxnreg {spec.maxnreg}")
    else:
        b.emit(f".minnctapersm {spec.min_blocks}")
    b.open_block()

    b.emit(f".shared .align 16 .b8 {s_roots_sym}[{num_warps * 32}];")
    b.emit(f".shared .align 4 .b32 {s_stop_sym}[2];")

    # Minimal live scalars across 2-way SHA+RMD body: ONLY 3 (%r_step, %r_b=(b<<3)|rr, %r_j)!
    b.emit(".reg .u32 %r_step, %r_b, %r_rr, %r_j, %r_tmp, %r_tmp2, %r_hit;")
    b.emit(".reg .pred %p0, %p1;")

    px = [f"%px{i}" for i in range(8)]
    py = [f"%py{i}" for i in range(8)]
    acc = [f"%acc{i}" for i in range(8)]  # doubles as inv_acc in Phase 4!
    pref = [f"%pf{i}" for i in range(8)]
    p1_r = [f"%p1_{i}" for i in range(8)] if (spec.bblk >= 2 and not spec.recompute_p1) else []
    p2_r = [f"%p2_{i}" for i in range(8)] if (spec.bblk == 4 and not spec.stash_p2_smem and not spec.recompute_p2) else []
    inv0 = [f"%iv0_{i}" for i in range(8)]
    inv1 = [f"%iv1_{i}" for i in range(8)]
    all_fe = px + py + acc + pref + p1_r + p2_r + inv0 + inv1
    b.emit(".reg .u32 " + ", ".join(all_fe) + ";")

    # ---- Entry Stop Check ----
    b.emit("mov.u32 %r_tmp, %tid.x;")
    b.emit("setp.ne.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_entry_bar;")
    b.open_block()
    b.emit(".reg .u64 _df;")
    b.emit("ld.param.u64 _df, [d_found];")
    b.emit("ld.global.u32 %r_tmp, [_df];")
    b.emit(f"st.shared.u32 [{s_stop_sym}], %r_tmp;")
    b.close_block()
    b.emit("L_entry_bar:")
    b.emit("bar.sync 0;")
    b.emit(f"ld.shared.u32 %r_tmp, [{s_stop_sym}];")
    b.emit("setp.ne.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_early_ret;")

    # ---- Compute tid, lane_active, load initial (px, py) ----
    b.open_block()
    b.emit(".reg .u64 _aptr;")
    b.emit(".reg .u32 _tid, _act;")
    b.emit("mov.u32 _tid, %ctaid.x; mov.u32 %r_tmp, %tid.x;")
    b.emit(f"mad.lo.u32 _tid, _tid, {spec.threads}, %r_tmp;")
    b.emit("ld.param.u32 _act, [active_threads];")
    b.emit("setp.ge.u32 %p0, _tid, _act;")
    b.emit("@%p0 bra L_load_p0;")
    b.emit("ld.param.u64 _aptr, [d_anchors];")
    b.emit("mad.wide.u32 _aptr, _tid, 68, _aptr;")
    # Scalar 4-byte loads (P71AffPt stride == 68 bytes -> 4-byte aligned, NOT 16-byte!)
    for i in range(8):
        b.emit(f"ld.global.u32 {px[i]}, [_aptr + {4 * i}];")
    for i in range(8):
        b.emit(f"ld.global.u32 {py[i]}, [_aptr + {32 + 4 * i}];")
    b.emit("bra L_init_norm;")
    b.close_block()

    b.emit("L_load_p0:")
    b.emit(f"ld.const.v4.u32 {{{px[0]}, {px[1]}, {px[2]}, {px[3]}}}, [c_p0_x];")
    b.emit(f"ld.const.v4.u32 {{{px[4]}, {px[5]}, {px[6]}, {px[7]}}}, [c_p0_x + 16];")
    b.emit(f"ld.const.v4.u32 {{{py[0]}, {py[1]}, {py[2]}, {py[3]}}}, [c_p0_y];")
    b.emit(f"ld.const.v4.u32 {{{py[4]}, {py[5]}, {py[6]}, {py[7]}}}, [c_p0_y + 16];")

    b.emit("L_init_norm:")
    emit_fe_norm(b, px)
    emit_fe_norm(b, py)
    b.emit("mov.u32 %r_step, 0;")

    # ==================== Outer Step Loop ====================
    b.emit("L_step_loop:")
    b.emit("ld.param.u32 %r_tmp, [steps_per_call];")
    b.emit("setp.ge.u32 %p0, %r_step, %r_tmp;")
    b.emit("@%p0 bra L_step_exit;")

    # ---- Phase 1: Check Center Point P (delta = step * (2M+1)) ----
    b.emit("mov.u32 %r_tmp, %ctaid.x; mov.u32 %r_tmp2, %tid.x;")
    b.emit(f"mad.lo.u32 %r_tmp, %r_tmp, {spec.threads}, %r_tmp2;")
    b.emit("ld.param.u32 %r_tmp2, [active_threads];")
    b.emit("setp.ge.u32 %p0, %r_tmp, %r_tmp2;")
    b.emit("@%p0 bra L_p1_done;")
    b.emit(f"and.b32 %r_tmp2, {py[0]}, 1;")
    h1_fn = (
        "fn_hash160_1way_rmd" if spec.rmd_mode == "rolled"
        else ("fn_hash160_1way_rolled" if spec.rolled_sha else "fn_hash160_1way")
    )
    b.emit(
        f"call (%r_hit), {h1_fn}, "
        f"({px[0]}, {px[1]}, {px[2]}, {px[3]}, {px[4]}, {px[5]}, {px[6]}, {px[7]}, %r_tmp2);"
    )
    b.emit("setp.eq.u32 %p0, %r_hit, 0;")
    b.emit("@%p0 bra L_p1_done;")
    b.open_block()
    b.emit(".reg .u64 _df, _dc;")
    b.emit(".reg .s64 _dl;")
    b.emit("ld.param.u64 _df, [d_found];")
    b.emit("ld.param.u64 _dc, [d_center_keys];")
    b.emit("mad.wide.u32 _dc, %r_tmp, 32, _dc;")
    b.emit(f"mul.wide.u32 _dl, %r_step, {spec.batch_keys};")
    b.emit("call fn_report_hit_global, (_df, _dc, _dl);")
    b.close_block()
    b.emit("L_p1_done:")

    # ---- Phase 2: Forward Multi-Pair Block-Product Prefix Tree ----
    b.emit(f"ld.const.v4.u32 {{{pref[0]}, {pref[1]}, {pref[2]}, {pref[3]}}}, [c_step_x];")
    b.emit(f"ld.const.v4.u32 {{{pref[4]}, {pref[5]}, {pref[6]}, {pref[7]}}}, [c_step_x + 16];")
    emit_fe_sub(b, acc, pref, px, is_sm61=is_sm61)
    emit_fe_norm(b, acc)
    emit_fe_is_zero(b, "%p0", acc)
    b.emit("@!%p0 bra L_p2_nz;")
    b.emit(f"mov.u32 {acc[0]}, 1;")
    for i in range(1, 8):
        b.emit(f"mov.u32 {acc[i]}, 0;")
    b.emit("L_p2_nz:")

    b.emit("mov.u32 %r_b, 0;")
    b.emit("mov.u32 %r_j, 0;")  # reused as forward pair index c
    b.emit("L_fwd_b:")
    b.emit("setp.eq.u32 %p0, %r_b, 0;")
    b.emit("@%p0 bra L_fwd_r_init;")
    b.emit("sub.u32 %r_tmp, %r_b, 1;")
    emit_smem_store_fe(b, "%r_tmp", spec.threads, acc)
    b.emit("L_fwd_r_init:")
    b.emit("mov.u32 %r_rr, 0;")
    b.emit("L_fwd_r:")
    emit_eval_q_safe(b, pref, px, "%r_j", is_sm61=is_sm61, use_fe_func=use_fe)
    emit_fe_mul(b, acc, acc, pref, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    b.emit("add.u32 %r_j, %r_j, 1;")
    b.emit("add.u32 %r_rr, %r_rr, 1;")
    b.emit(f"setp.lt.u32 %p0, %r_rr, {spec.bblk};")
    b.emit("@%p0 bra L_fwd_r;")
    b.emit("add.u32 %r_b, %r_b, 1;")
    b.emit(f"setp.lt.u32 %p0, %r_b, {spec.nb};")
    b.emit("@%p0 bra L_fwd_b;")

    # ---- Phase 3: Refresh Double-Buffered s_stop[step & 1] + Block Batch Inversion ----
    b.emit("mov.u32 %r_tmp, %tid.x;")
    b.emit("setp.ne.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_p3_inv;")
    b.open_block()
    b.emit(".reg .u64 _df, _sp;")
    b.emit("ld.param.u64 _df, [d_found];")
    b.emit("ld.global.u32 %r_tmp, [_df];")
    b.emit("and.b32 %r_tmp2, %r_step, 1;")
    b.emit(f"mov.u64 _sp, {s_stop_sym};")
    b.emit("mad.wide.u32 _sp, %r_tmp2, 4, _sp;")
    b.emit("st.shared.u32 [_sp], %r_tmp;")
    b.close_block()
    b.emit("L_p3_inv:")
    emit_block_batch_inv(b, acc, acc, s_roots_sym, spec.threads, is_sm61=is_sm61, use_fe_func=use_fe)

    # Optionally stash px, py into SMEM scratch slots before backward sweep
    if spec.stash_pxpy:
        emit_smem_store_fe_const(b, spec.px_smem_slot, spec.threads, px)
        emit_smem_store_fe_const(b, spec.px_smem_slot + 1, spec.threads, py)

    # ==================== Phase 4: Backward Superblock Sweep b = NB-1..0 ====================
    b.emit(f"mov.u32 %r_b, {spec.nb - 1};")
    b.emit("L_bwd_b:")
    if spec.stash_pxpy:
        emit_smem_load_fe_const(b, spec.px_smem_slot, spec.threads, px)

    # Load pref_b -> pref
    b.emit("setp.eq.u32 %p0, %r_b, 0;")
    b.emit("@%p0 bra L_bwd_pref0;")
    b.emit("sub.u32 %r_tmp, %r_b, 1;")
    emit_smem_load_fe(b, "%r_tmp", spec.threads, pref)
    b.emit("bra L_bwd_stream;")
    b.emit("L_bwd_pref0:")
    b.emit(f"ld.const.v4.u32 {{{inv0[0]}, {inv0[1]}, {inv0[2]}, {inv0[3]}}}, [c_step_x];")
    b.emit(f"ld.const.v4.u32 {{{inv0[4]}, {inv0[5]}, {inv0[6]}, {inv0[7]}}}, [c_step_x + 16];")
    emit_fe_sub(b, pref, inv0, px, is_sm61=is_sm61)
    emit_fe_norm(b, pref)
    emit_fe_is_zero(b, "%p0", pref)
    b.emit("@!%p0 bra L_bwd_stream;")
    b.emit(f"mov.u32 {pref[0]}, 1;")
    for i in range(1, 8):
        b.emit(f"mov.u32 {pref[i]}, 0;")

    # Streaming prefix products within superblock b
    b.emit("L_bwd_stream:")
    b.emit(f"mul.lo.u32 %r_tmp2, %r_b, {spec.bblk};")  # c0
    if spec.bblk == 6:
        # Binary midpoint checkpointing: p1_r = p3 = pref_b * q(c0..c0+2), pref = p5 = p3 * q(c0+3..c0+4)
        b.emit("mov.u32 %r_rr, 0;")
        b.emit("L_b6_s1:")
        b.emit("add.u32 %r_tmp, %r_tmp2, %r_rr;")
        emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
        emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        b.emit("add.u32 %r_rr, %r_rr, 1;")
        b.emit("setp.lt.u32 %p0, %r_rr, 3;")
        b.emit("@%p0 bra L_b6_s1;")
        for i in range(8):
            b.emit(f"mov.u32 {p1_r[i]}, {pref[i]};")  # p1_r = p3
        b.emit("L_b6_s2:")
        b.emit("add.u32 %r_tmp, %r_tmp2, %r_rr;")
        emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
        emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        b.emit("add.u32 %r_rr, %r_rr, 1;")
        b.emit("setp.lt.u32 %p0, %r_rr, 5;")
        b.emit("@%p0 bra L_b6_s2;")
    elif spec.bblk == 3 and spec.recompute_p1:
        emit_eval_q_safe(b, inv0, px, "%r_tmp2", is_sm61=is_sm61, use_fe_func=use_fe)
        emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)  # p1 -> pref
        b.emit("add.u32 %r_tmp, %r_tmp2, 1;")
        emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
        emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)  # p2 -> pref
    else:
        if spec.bblk >= 2:
            emit_eval_q_safe(b, inv0, px, "%r_tmp2", is_sm61=is_sm61, use_fe_func=use_fe)
            emit_fe_mul(b, p1_r, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        if spec.bblk == 2:
            for i in range(8):
                b.emit(f"mov.u32 {pref[i]}, {p1_r[i]};")
        elif spec.bblk == 3:
            b.emit("add.u32 %r_tmp, %r_tmp2, 1;")
            emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
            emit_fe_mul(b, pref, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        elif spec.bblk == 4:
            b.emit("add.u32 %r_tmp, %r_tmp2, 1;")
            emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
            if spec.stash_p2_smem:
                emit_fe_mul(b, pref, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
                emit_smem_store_fe_const(b, spec.p2_smem_slot, spec.threads, pref)
                b.emit("add.u32 %r_tmp, %r_tmp2, 2;")
                emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
                emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
            elif spec.recompute_p2:
                emit_fe_mul(b, pref, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
                b.emit("add.u32 %r_tmp, %r_tmp2, 2;")
                emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
                emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
            else:
                emit_fe_mul(b, p2_r, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
                b.emit("add.u32 %r_tmp, %r_tmp2, 2;")
                emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
                emit_fe_mul(b, pref, p2_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)

    # Inner superblock pair unwind loop: pack %r_b = (b << 3) | rr (3-bit rr supports bblk up to 8!)
    b.emit("shl.b32 %r_b, %r_b, 3;")
    if spec.bblk > 1:
        b.emit(f"or.b32  %r_b, %r_b, {spec.bblk - 1};")
    b.emit("L_bwd_rr:")
    if spec.stash_pxpy:
        emit_smem_load_fe_const(b, spec.px_smem_slot, spec.threads, px)
    if spec.bblk == 6:
        b.emit("and.b32 %r_tmp, %r_b, 7;")
        b.emit("setp.eq.u32 %p0, %r_tmp, 5;")
        b.emit("@%p0 bra L_rr_pref_ready;")
        b.emit("setp.ne.u32 %p0, %r_tmp, 4;")
        b.emit("@%p0 bra L_rr_b6_chk3;")
        # rr == 4: pref = p3 * q(c0 + 3)
        b.emit("shr.u32 %r_tmp2, %r_b, 3;")
        b.emit("mad.lo.u32 %r_tmp2, %r_tmp2, 6, 3;")
        emit_eval_q_safe(b, inv0, px, "%r_tmp2", is_sm61=is_sm61, use_fe_func=use_fe)
        emit_fe_mul(b, pref, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        b.emit("bra L_rr_pref_ready;")
        b.emit("L_rr_b6_chk3:")
        # rr == 3 (p1_r == p3) or rr == 1 (p1_r == p1 written at rr == 2)
        b.emit("setp.eq.u32 %p0, %r_tmp, 3;")
        b.emit("setp.eq.u32 %p1, %r_tmp, 1;")
        b.emit("or.pred %p0, %p0, %p1;")
        b.emit("@!%p0 bra L_rr_load0;")
        for i in range(8):
            b.emit(f"mov.u32 {pref[i]}, {p1_r[i]};")
        b.emit("bra L_rr_pref_ready;")
    elif spec.bblk == 4:
        b.emit("and.b32 %r_tmp, %r_b, 7;")
        b.emit("setp.eq.u32 %p0, %r_tmp, 3;")
        b.emit("@%p0 bra L_rr_pref_ready;")
        b.emit("setp.ne.u32 %p0, %r_tmp, 2;")
        b.emit("@%p0 bra L_rr_chk1;")
        if spec.stash_p2_smem:
            emit_smem_load_fe_const(b, spec.p2_smem_slot, spec.threads, pref)
        elif spec.recompute_p2:
            b.emit("shr.u32 %r_tmp2, %r_b, 3;")
            b.emit("mad.lo.u32 %r_tmp2, %r_tmp2, 4, 1;")
            emit_eval_q_safe(b, inv0, px, "%r_tmp2", is_sm61=is_sm61, use_fe_func=use_fe)
            emit_fe_mul(b, pref, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        else:
            for i in range(8):
                b.emit(f"mov.u32 {pref[i]}, {p2_r[i]};")
        b.emit("bra L_rr_pref_ready;")
        b.emit("L_rr_chk1:")
    elif spec.bblk == 3:
        b.emit("and.b32 %r_tmp, %r_b, 7;")
        b.emit("setp.eq.u32 %p0, %r_tmp, 2;")
        b.emit("@%p0 bra L_rr_pref_ready;")
    elif spec.bblk == 2:
        b.emit("and.b32 %r_tmp, %r_b, 7;")
        b.emit("setp.eq.u32 %p0, %r_tmp, 1;")
        b.emit("@%p0 bra L_rr_pref_ready;")

    if spec.bblk in (3, 4) and not spec.recompute_p1:
        b.emit("setp.ne.u32 %p0, %r_tmp, 1;")
        b.emit("@%p0 bra L_rr_load0;")
        for i in range(8):
            b.emit(f"mov.u32 {pref[i]}, {p1_r[i]};")
        b.emit("bra L_rr_pref_ready;")

    if spec.bblk >= 2:
        b.emit("L_rr_load0:")
        # Reload pref_b at rr == 0 (and rr == 2 for bblk == 6, or rr == 1 for recompute_p1)
        b.emit("shr.u32 %r_tmp2, %r_b, 3;")
        b.emit("setp.eq.u32 %p0, %r_tmp2, 0;")
        b.emit("@%p0 bra L_rr_recomp0;")
        b.emit("sub.u32 %r_tmp, %r_tmp2, 1;")
        emit_smem_load_fe(b, "%r_tmp", spec.threads, pref)
        b.emit("bra L_rr_after_base;")
        b.emit("L_rr_recomp0:")
        b.emit(f"ld.const.v4.u32 {{{inv0[0]}, {inv0[1]}, {inv0[2]}, {inv0[3]}}}, [c_step_x];")
        b.emit(f"ld.const.v4.u32 {{{inv0[4]}, {inv0[5]}, {inv0[6]}, {inv0[7]}}}, [c_step_x + 16];")
        emit_fe_sub(b, pref, inv0, px, is_sm61=is_sm61)
        emit_fe_norm(b, pref)
        emit_fe_is_zero(b, "%p0", pref)
        b.emit("@!%p0 bra L_rr_after_base;")
        b.emit(f"mov.u32 {pref[0]}, 1;")
        for i in range(1, 8):
            b.emit(f"mov.u32 {pref[i]}, 0;")
        b.emit("L_rr_after_base:")
        if spec.bblk == 6:
            b.emit("and.b32 %r_tmp, %r_b, 7;")
            b.emit("setp.eq.u32 %p0, %r_tmp, 0;")
            b.emit("@%p0 bra L_rr_pref_ready;")
            # rr == 2: p1_r = pref_b * q(c0) [overwrites dead p3!], pref = p1_r * q(c0 + 1) [= p2]
            b.emit("shr.u32 %r_tmp2, %r_b, 3;")
            b.emit("mul.lo.u32 %r_tmp2, %r_tmp2, 6;")
            emit_eval_q_safe(b, inv0, px, "%r_tmp2", is_sm61=is_sm61, use_fe_func=use_fe)
            emit_fe_mul(b, p1_r, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
            b.emit("add.u32 %r_tmp2, %r_tmp2, 1;")
            emit_eval_q_safe(b, inv0, px, "%r_tmp2", is_sm61=is_sm61, use_fe_func=use_fe)
            emit_fe_mul(b, pref, p1_r, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
        elif spec.recompute_p1:
            b.emit("and.b32 %r_tmp, %r_b, 7;")
            b.emit("setp.eq.u32 %p0, %r_tmp, 0;")
            b.emit("@%p0 bra L_rr_pref_ready;")
            b.emit("shr.u32 %r_tmp, %r_b, 3;")
            b.emit(f"mul.lo.u32 %r_tmp, %r_tmp, {spec.bblk};")
            emit_eval_q_safe(b, inv0, px, "%r_tmp", is_sm61=is_sm61, use_fe_func=use_fe)
            emit_fe_mul(b, pref, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)

    b.emit("L_rr_pref_ready:")
    # c_cur = b*BBLK + rr; j0 = 2 * c_cur; j1 = j0 + 1
    b.emit("shr.u32 %r_tmp, %r_b, 3;")
    b.emit("and.b32 %r_tmp2, %r_b, 7;")
    b.emit(f"mad.lo.u32 %r_tmp, %r_tmp, {spec.bblk}, %r_tmp2;")
    b.emit("shl.b32 %r_j, %r_tmp, 1;")  # j0

    # Compute dx0 = c_Gx[j0] - px, dx1 = c_Gx[j1] - px -> unwind inv0, inv1, inv_acc
    b.open_block()
    dx0 = [f"_dx0_{i}" for i in range(8)]
    dx1 = [f"_dx1_{i}" for i in range(8)]
    iqc = [f"_iqc_{i}" for i in range(8)]
    b.emit(".reg .u64 _gptr;")
    b.emit(".reg .u32 " + ", ".join(dx0 + dx1 + iqc) + ";")
    b.emit(".reg .pred _pz0, _pz1, _panyz;")
    b.emit("mov.u64 _gptr, c_Gx;")
    b.emit("mad.wide.u32 _gptr, %r_j, 32, _gptr;")
    b.emit(f"ld.const.v4.u32 {{{dx0[0]}, {dx0[1]}, {dx0[2]}, {dx0[3]}}}, [_gptr];")
    b.emit(f"ld.const.v4.u32 {{{dx0[4]}, {dx0[5]}, {dx0[6]}, {dx0[7]}}}, [_gptr + 16];")
    b.emit(f"ld.const.v4.u32 {{{dx1[0]}, {dx1[1]}, {dx1[2]}, {dx1[3]}}}, [_gptr + 32];")
    b.emit(f"ld.const.v4.u32 {{{dx1[4]}, {dx1[5]}, {dx1[6]}, {dx1[7]}}}, [_gptr + 48];")
    emit_fe_sub(b, dx0, dx0, px, is_sm61=is_sm61)
    emit_fe_sub(b, dx1, dx1, px, is_sm61=is_sm61)
    emit_fe_is_zero(b, "_pz0", dx0)
    emit_fe_is_zero(b, "_pz1", dx1)
    b.emit("or.pred _panyz, _pz0, _pz1;")
    b.emit("@_panyz bra L_rr_next;")
    emit_fe_mul(b, iqc, acc, pref, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    emit_fe_mul(b, acc, acc, dx0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    emit_fe_mul(b, inv1, iqc, dx0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    emit_fe_mul(b, acc, acc, dx1, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    emit_fe_mul(b, inv0, iqc, dx1, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    b.close_block()

    # Check lane_active on demand (saves 1 live scalar reg across hash!)
    b.emit("mov.u32 %r_tmp, %ctaid.x; mov.u32 %r_tmp2, %tid.x;")
    b.emit(f"mad.lo.u32 %r_tmp, %r_tmp, {spec.threads}, %r_tmp2;")
    b.emit("ld.param.u32 %r_tmp2, [active_threads];")
    b.emit("setp.ge.u32 %p0, %r_tmp, %r_tmp2;")
    b.emit("@%p0 bra L_rr_next;")

    b.emit("add.u32 %r_j, %r_j, 1;")  # start at j1 = j0 + 1 (odd -> sub==0; even -> sub==1)
    b.emit("L_sub_loop:")
    b.open_block()
    gxy = [f"_cgxy{i}" for i in range(8)]
    lam = [f"_clm{i}" for i in range(8)]
    xp = [f"_cxp{i}" for i in range(8)]
    b.emit(".reg .u64 _gptr;")
    if spec.use_2way:
        xm = [f"_cxm{i}" for i in range(8)]
        b.emit(".reg .u32 " + ", ".join(gxy + lam + xp + xm) + ", _ypo, _ymo;")
    else:
        b.emit(".reg .u32 " + ", ".join(gxy + lam + xp) + ", _ypo, _h0, _h1;")
    if spec.stash_pxpy:
        emit_smem_load_fe_const(b, spec.px_smem_slot, spec.threads, px)
        emit_smem_load_fe_const(b, spec.px_smem_slot + 1, spec.threads, py)

    # P + G_j (no persistent gx/gy/ss live across muls -> -16 live GPRs!)
    b.emit("mov.u64 _gptr, c_Gy;")
    b.emit("mad.wide.u32 _gptr, %r_j, 32, _gptr;")
    b.emit(f"ld.const.v4.u32 {{{gxy[0]}, {gxy[1]}, {gxy[2]}, {gxy[3]}}}, [_gptr];")
    b.emit(f"ld.const.v4.u32 {{{gxy[4]}, {gxy[5]}, {gxy[6]}, {gxy[7]}}}, [_gptr + 16];")
    emit_fe_sub(b, lam, gxy, py, is_sm61=is_sm61)
    emit_fe_mul(b, lam, lam, inv1, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    emit_fe_sqr(b, xp, lam, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    b.emit("mov.u64 _gptr, c_Gx;")
    b.emit("mad.wide.u32 _gptr, %r_j, 32, _gptr;")
    b.emit(f"ld.const.v4.u32 {{{gxy[0]}, {gxy[1]}, {gxy[2]}, {gxy[3]}}}, [_gptr];")
    b.emit(f"ld.const.v4.u32 {{{gxy[4]}, {gxy[5]}, {gxy[6]}, {gxy[7]}}}, [_gptr + 16];")
    emit_fe_sub2_norm(b, xp, xp, px, gxy, is_sm61=is_sm61)
    emit_fe_sub(b, gxy, px, xp, is_sm61=is_sm61)
    emit_fe_mul(b, gxy, lam, gxy, is_sm61=is_sm61, do_norm=True, use_func=use_fe)
    emit_fe_sub_yodd(b, "_ypo", gxy, py)

    if not spec.use_2way:
        # Hash P + G_j immediately via shared IPRA .func, killing xp[0..7] & _ypo BEFORE P - G_j (-9 live GPRs, -50% L1I!)
        b.emit(f"call (_h0), {h1_fn}, ({', '.join(xp)}, _ypo);")
    else:
        # Pack 1-bit _ypo into bit 31 of %r_j during P - G_j (-1 live GPR at mul peak!)
        b.emit("shl.b32 _ypo, _ypo, 31;")
        b.emit("or.b32  %r_j, %r_j, _ypo;")

    # P - G_j
    xm_dst = xm if spec.use_2way else xp
    ymo_dst = "_ymo" if spec.use_2way else "_ypo"
    b.emit("mov.u64 _gptr, c_Gy;")
    if spec.use_2way:
        b.emit("and.b32 %r_tmp, %r_j, 0xFF;")
        b.emit("mad.wide.u32 _gptr, %r_tmp, 32, _gptr;")
    else:
        b.emit("mad.wide.u32 _gptr, %r_j, 32, _gptr;")
    b.emit(f"ld.const.v4.u32 {{{gxy[0]}, {gxy[1]}, {gxy[2]}, {gxy[3]}}}, [_gptr];")
    b.emit(f"ld.const.v4.u32 {{{gxy[4]}, {gxy[5]}, {gxy[6]}, {gxy[7]}}}, [_gptr + 16];")
    emit_fe_add(b, lam, gxy, py)
    emit_fe_mul(b, lam, lam, inv1, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    emit_fe_sqr(b, xm_dst, lam, is_sm61=is_sm61, do_norm=False, use_func=use_fe)
    b.emit("mov.u64 _gptr, c_Gx;")
    if spec.use_2way:
        b.emit("and.b32 %r_tmp, %r_j, 0xFF;")
        b.emit("mad.wide.u32 _gptr, %r_tmp, 32, _gptr;")
    else:
        b.emit("mad.wide.u32 _gptr, %r_j, 32, _gptr;")
    b.emit(f"ld.const.v4.u32 {{{gxy[0]}, {gxy[1]}, {gxy[2]}, {gxy[3]}}}, [_gptr];")
    b.emit(f"ld.const.v4.u32 {{{gxy[4]}, {gxy[5]}, {gxy[6]}, {gxy[7]}}}, [_gptr + 16];")
    emit_fe_sub2_norm(b, xm_dst, xm_dst, px, gxy, is_sm61=is_sm61)
    emit_fe_sub(b, gxy, xm_dst, px, is_sm61=is_sm61)
    emit_fe_mul(b, gxy, lam, gxy, is_sm61=is_sm61, do_norm=True, use_func=use_fe)
    emit_fe_sub_yodd(b, ymo_dst, gxy, py)

    if spec.use_2way:
        b.emit("shr.u32 _ypo, %r_j, 31;")
        b.emit("and.b32 %r_j, %r_j, 0xFF;")
        emit_hash160_2way_inline(
            b, "%r_hit", xp, "_ypo", xm, "_ymo",
            is_sm61=is_sm61, rolled_sha=spec.rolled_sha, rmd_mode=spec.rmd_mode,
        )
    else:
        b.emit(f"call (_h1), {h1_fn}, ({', '.join(xm_dst)}, {ymo_dst});")
        b.emit("shl.b32 _h1, _h1, 1;")
        b.emit("or.b32 %r_hit, _h0, _h1;")
    b.close_block()

    # Cold hit reporting
    b.emit("setp.eq.u32 %p0, %r_hit, 0;")
    b.emit("@%p0 bra L_sub_nohit;")
    b.open_block()
    b.emit(".reg .u64 _df, _dc;")
    b.emit(".reg .s64 _dl, _off;")
    b.emit("mov.u32 %r_tmp, %ctaid.x; mov.u32 %r_tmp2, %tid.x;")
    b.emit(f"mad.lo.u32 %r_tmp, %r_tmp, {spec.threads}, %r_tmp2;")
    b.emit("ld.param.u64 _df, [d_found];")
    b.emit("ld.param.u64 _dc, [d_center_keys];")
    b.emit("mad.wide.u32 _dc, %r_tmp, 32, _dc;")
    b.emit("and.b32 %r_tmp, %r_hit, 1;")
    b.emit("setp.eq.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_sub_hitm;")
    b.emit(f"mul.wide.u32 _dl, %r_step, {spec.batch_keys};")
    b.emit("add.u32 %r_tmp, %r_j, 1;")
    b.emit("cvt.s64.u32 _off, %r_tmp;")
    b.emit("add.s64 _dl, _dl, _off;")
    b.emit("call fn_report_hit_global, (_df, _dc, _dl);")
    b.emit("L_sub_hitm:")
    b.emit("and.b32 %r_tmp, %r_hit, 2;")
    b.emit("setp.eq.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_sub_nohit;")
    b.emit(f"mul.wide.u32 _dl, %r_step, {spec.batch_keys};")
    b.emit("add.u32 %r_tmp, %r_j, 1;")
    b.emit("cvt.s64.u32 _off, %r_tmp;")
    b.emit("sub.s64 _dl, _dl, _off;")
    b.emit("call fn_report_hit_global, (_df, _dc, _dl);")
    b.close_block()

    b.emit("L_sub_nohit:")
    # If j was odd (j1), advance to j0 = j1 - 1 and copy inv0 -> inv1; if j was even (j0), exit sub loop
    b.emit("and.b32 %r_tmp, %r_j, 1;")
    b.emit("setp.eq.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_rr_next;")
    b.emit("sub.u32 %r_j, %r_j, 1;")
    for i in range(8):
        b.emit(f"mov.u32 {inv1[i]}, {inv0[i]};")
    b.emit("bra L_sub_loop;")

    b.emit("L_rr_next:")
    b.emit("and.b32 %r_tmp, %r_b, 7;")
    b.emit("setp.eq.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_bwd_b_next;")
    b.emit("sub.u32 %r_b, %r_b, 1;")
    b.emit("bra L_bwd_rr;")

    b.emit("L_bwd_b_next:")
    b.emit("shr.u32 %r_b, %r_b, 3;")
    b.emit("setp.eq.u32 %p0, %r_b, 0;")
    b.emit("@%p0 bra L_p5_adv;")
    b.emit("sub.u32 %r_b, %r_b, 1;")
    b.emit("bra L_bwd_b;")

    # ==================== Phase 5: Anchor Advance P += (2M+1)*G ====================
    b.emit("L_p5_adv:")
    if spec.stash_pxpy:
        emit_smem_load_fe_const(b, spec.px_smem_slot, spec.threads, px)
        emit_smem_load_fe_const(b, spec.px_smem_slot + 1, spec.threads, py)
    b.emit(f"ld.const.v4.u32 {{{pref[0]}, {pref[1]}, {pref[2]}, {pref[3]}}}, [c_step_y];")
    b.emit(f"ld.const.v4.u32 {{{pref[4]}, {pref[5]}, {pref[6]}, {pref[7]}}}, [c_step_y + 16];")
    emit_fe_sub(b, pref, pref, py, is_sm61=is_sm61)
    emit_fe_mul(b, inv0, pref, acc, is_sm61=is_sm61, do_norm=False, use_func=use_fe)  # lam_s -> inv0
    emit_fe_sqr(b, pref, inv0, is_sm61=is_sm61, do_norm=False, use_func=use_fe)       # lam_s^2 -> pref
    b.emit(f"ld.const.v4.u32 {{{inv1[0]}, {inv1[1]}, {inv1[2]}, {inv1[3]}}}, [c_step_x];")
    b.emit(f"ld.const.v4.u32 {{{inv1[4]}, {inv1[5]}, {inv1[6]}, {inv1[7]}}}, [c_step_x + 16];")
    emit_fe_sub2_norm(b, acc, pref, px, inv1, is_sm61=is_sm61)       # nx -> acc
    emit_fe_sub(b, pref, px, acc, is_sm61=is_sm61)                   # px - nx -> pref
    emit_fe_mul(b, pref, inv0, pref, is_sm61=is_sm61, do_norm=False, use_func=use_fe) # lam_s*(px-nx) -> pref
    emit_fe_sub(b, py, pref, py, is_sm61=is_sm61)                    # ny -> py
    emit_fe_norm(b, py)
    for i in range(8):
        b.emit(f"mov.u32 {px[i]}, {acc[i]};")

    # Check double-buffered s_stop[step & 1]
    b.open_block()
    b.emit(".reg .u64 _sp;")
    b.emit("and.b32 %r_tmp2, %r_step, 1;")
    b.emit(f"mov.u64 _sp, {s_stop_sym};")
    b.emit("mad.wide.u32 _sp, %r_tmp2, 4, _sp;")
    b.emit("ld.shared.u32 %r_tmp, [_sp];")
    b.close_block()
    b.emit("add.u32 %r_step, %r_step, 1;")
    b.emit("setp.ne.u32 %p0, %r_tmp, 0;")
    b.emit("@%p0 bra L_step_exit;")
    b.emit("bra L_step_loop;")

    # ==================== Kernel Exit: Write Anchor & Advance Center Key ====================
    b.emit("L_step_exit:")
    b.open_block()
    b.emit(".reg .u64 _aptr, _cptr, _d64;")
    b.emit(".reg .u32 _tid, _act;")
    b.emit("mov.u32 _tid, %ctaid.x; mov.u32 %r_tmp, %tid.x;")
    b.emit(f"mad.lo.u32 _tid, _tid, {spec.threads}, %r_tmp;")
    b.emit("ld.param.u32 _act, [active_threads];")
    b.emit("setp.ge.u32 %p0, _tid, _act;")
    b.emit("@%p0 bra L_early_ret;")
    b.emit("ld.param.u64 _aptr, [d_anchors];")
    b.emit("mad.wide.u32 _aptr, _tid, 68, _aptr;")
    for i in range(8):
        b.emit(f"st.global.u32 [_aptr + {4 * i}], {px[i]};")
    for i in range(8):
        b.emit(f"st.global.u32 [_aptr + {32 + 4 * i}], {py[i]};")
    b.emit("setp.eq.u32 %p0, %r_step, 0;")
    b.emit("@%p0 bra L_early_ret;")
    b.emit("ld.param.u64 _cptr, [d_center_keys];")
    b.emit("mad.wide.u32 _cptr, _tid, 32, _cptr;")
    b.emit(f"mul.wide.u32 _d64, %r_step, {spec.batch_keys};")
    b.emit("mov.b64 {%r_tmp, %r_tmp2}, _d64;")
    for i in range(8):
        b.emit(f"ld.global.u32 {acc[i]}, [_cptr + {4 * i}];")
    b.emit(f"add.cc.u32  {acc[0]}, {acc[0]}, %r_tmp;")
    b.emit(f"addc.cc.u32 {acc[1]}, {acc[1]}, %r_tmp2;")
    for i in range(2, 7):
        b.emit(f"addc.cc.u32 {acc[i]}, {acc[i]}, 0;")
    b.emit(f"addc.u32    {acc[7]}, {acc[7]}, 0;")
    for i in range(8):
        b.emit(f"st.global.u32 [_cptr + {4 * i}], {acc[i]};")
    b.close_block()

    b.emit("L_early_ret:")
    b.emit("ret;")
    b.close_block()


# ==================== Per-Architecture Module Specifications ====================

ALL_ARCHS = [61, 70, 75, 80, 86, 89, 90, 100, 120]


def get_arch_specs(sm: int, all_variants: bool = False) -> List[KernelSpec]:
    if sm == 61:
        specs = [
            # Promoted empirical winner on GTX 1070 Ti (sm_61): 656.88 Mkeys/s (+17.93% vs CUDA C++)
            KernelSpec(
                kernel_id="p71_fanout",
                entry_name="kng_p71_fanout_m36_b3_l1i_1way_t256",
                m=36, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=False, use_fe_func=True, rolled_sha=True,
            ),
            KernelSpec(
                kernel_id="p71_fanout_m36_b3_2way_t256",
                entry_name="kng_p71_fanout_m36_b3_t256",
                m=36, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True, use_fe_func=True,
            ),
            KernelSpec(
                kernel_id="p71_fanout_1way_t256",
                entry_name="kng_p71_fanout_m36_b3_1way_t256",
                m=36, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=False, use_fe_func=True,
            ),
            KernelSpec(
                kernel_id="p71_fanout_m36_b6_t256",
                entry_name="kng_p71_fanout_m36_b6_t256",
                m=36, bblk=6, threads=256, min_blocks=2, maxnreg=128, use_2way=True, use_fe_func=True,
            ),
            KernelSpec(
                kernel_id="p71_fanout_l1i_t256",
                entry_name="kng_p71_fanout_m36_b3_l1i_t256",
                m=36, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True, use_fe_func=True, rolled_sha=True,
            ),
            # Phase-3 Pascal L1I variants (default p71_fanout above already points to m36_b3_l1i_1way_t256):
            KernelSpec(
                kernel_id="p71_fanout_l1i_2c_t256",
                entry_name="kng_p71_fanout_m36_b3_l1i_2c_t256",
                m=36, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True, use_fe_func=True,
                rolled_sha=True, rmd_mode="func_2chain",
            ),
            KernelSpec(
                kernel_id="p71_fanout_l1i_rmd_t256",
                entry_name="kng_p71_fanout_m36_b3_l1i_rmd_t256",
                m=36, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True, use_fe_func=True,
                rolled_sha=True, rmd_mode="rolled",
            ),
            KernelSpec(
                kernel_id="p71_fanout_m30_l1i_t256",
                entry_name="kng_p71_fanout_m30_b3_l1i_t256",
                m=30, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True, use_fe_func=True, rolled_sha=True,
            ),
        ]
        return specs if all_variants else [specs[0]]

    # Promote empirical per-architecture winner to default kernel_id="p71_fanout"
    # (retaining the original 128t baseline under kernel_id="p71_fanout_m48_b3_t128").
    if sm in (70, 75, 80, 86):
        default_spec = KernelSpec(
            kernel_id="p71_fanout",
            entry_name="kng_p71_fanout_m32_b4_r128_t256",
            m=32, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True, recompute_p2=True,
        )
    elif sm == 90:
        default_spec = KernelSpec(
            kernel_id="p71_fanout",
            entry_name="kng_p71_fanout_m48_b4_2c_r128_t256",
            m=48, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            stash_p2_smem=True, use_fe_func=False, rolled_sha=True, rmd_mode="func_2chain",
        )
    else:  # sm_89, sm_100, sm_120
        default_spec = KernelSpec(
            kernel_id="p71_fanout",
            entry_name="kng_p71_fanout_m48_b4_r128_t256",
            m=48, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True, stash_p2_smem=True,
        )

    specs = [
        default_spec,
        # Retained original 128t x 2blk baseline (28 KiB dyn SMEM)
        KernelSpec(
            kernel_id="p71_fanout_m48_b3_t128",
            entry_name="kng_p71_fanout_m48_b3_t128",
            m=48, bblk=3, threads=128, min_blocks=2, maxnreg=None, use_2way=True,
        ),
        # Phase-3 REAL 512t/SM (24 KiB SMEM, 2 blk/SM on 64 KiB sm_75+!) — Inlined EC + Rolled SHA / 2-Chain / Rolled RMD:
        KernelSpec(
            kernel_id="p71_fanout_m32_b4_r128_t256",
            entry_name="kng_p71_fanout_m32_b4_r128_t256",
            m=32, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True, recompute_p2=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_m32_b4_sha_r128_t256",
            entry_name="kng_p71_fanout_m32_b4_sha_r128_t256",
            m=32, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            recompute_p2=True, use_fe_func=False, rolled_sha=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_m32_b4_2c_r128_t256",
            entry_name="kng_p71_fanout_m32_b4_2c_r128_t256",
            m=32, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            recompute_p2=True, use_fe_func=False, rolled_sha=True, rmd_mode="func_2chain",
        ),
        KernelSpec(
            kernel_id="p71_fanout_m32_b4_rmd_r128_t256",
            entry_name="kng_p71_fanout_m32_b4_rmd_r128_t256",
            m=32, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            recompute_p2=True, use_fe_func=False, rolled_sha=True, rmd_mode="rolled",
        ),
        # Zero-Recompute 512t/SM on 64 KiB sm_75+: M=24, B_blk=3, NB=4 -> 24,576 B SMEM!
        KernelSpec(
            kernel_id="p71_fanout_m24_b3_r128_t256",
            entry_name="kng_p71_fanout_m24_b3_r128_t256",
            m=24, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_m24_b3_sha_r128_t256",
            entry_name="kng_p71_fanout_m24_b3_sha_r128_t256",
            m=24, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            use_fe_func=False, rolled_sha=True,
        ),
        # M=48, B_blk=6, NB=4 (24,576 B -> 512t/SM on 64 KiB sm_75+): unrolled, sha_only, and full L1I
        KernelSpec(
            kernel_id="p71_fanout_m48_b6_r128_t256",
            entry_name="kng_p71_fanout_m48_b6_r128_t256",
            m=48, bblk=6, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_m48_b6_sha_r128_t256",
            entry_name="kng_p71_fanout_m48_b6_sha_r128_t256",
            m=48, bblk=6, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            use_fe_func=False, rolled_sha=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_l1i_r128_t256",
            entry_name="kng_p71_fanout_m48_b6_l1i_r128_t256",
            m=48, bblk=6, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
            use_fe_func=True, rolled_sha=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_l1i_t128",
            entry_name="kng_p71_fanout_m48_b3_l1i_t128",
            m=48, bblk=3, threads=128, min_blocks=2, maxnreg=None, use_2way=True,
            use_fe_func=True, rolled_sha=True,
        ),
        # Retained Phase-1/2 sweep variants
        KernelSpec(
            kernel_id="p71_fanout_m48_r128_t256",
            entry_name="kng_p71_fanout_m48_b3_r128_t256",
            m=48, bblk=3, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_m60_r128_t128",
            entry_name="kng_p71_fanout_m60_b3_r128_t128",
            m=60, bblk=3, threads=128, min_blocks=2, maxnreg=128, use_2way=True,
        ),
        KernelSpec(
            kernel_id="p71_fanout_m48_b4_r128_t128",
            entry_name="kng_p71_fanout_m48_b4_r128_t128",
            m=48, bblk=4, threads=128, min_blocks=2, maxnreg=128, use_2way=True, stash_p2_smem=True,
        ),
    ]
    # 100+ KiB SMEM GPUs (sm_80, sm_86, sm_89, sm_90, sm_100, sm_120): M=48 B_blk=4 zero-recompute 512t/SM (48 KiB SMEM!)
    if sm in (80, 86, 89, 90, 100, 120):
        specs.extend([
            KernelSpec(
                kernel_id="p71_fanout_m48_b4_r128_t256",
                entry_name="kng_p71_fanout_m48_b4_r128_t256",
                m=48, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True, stash_p2_smem=True,
            ),
            KernelSpec(
                kernel_id="p71_fanout_m48_b4_sha_r128_t256",
                entry_name="kng_p71_fanout_m48_b4_sha_r128_t256",
                m=48, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
                stash_p2_smem=True, use_fe_func=False, rolled_sha=True,
            ),
            KernelSpec(
                kernel_id="p71_fanout_m48_b4_2c_r128_t256",
                entry_name="kng_p71_fanout_m48_b4_2c_r128_t256",
                m=48, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
                stash_p2_smem=True, use_fe_func=False, rolled_sha=True, rmd_mode="func_2chain",
            ),
            KernelSpec(
                kernel_id="p71_fanout_m48_b4_rmd_r128_t256",
                entry_name="kng_p71_fanout_m48_b4_rmd_r128_t256",
                m=48, bblk=4, threads=256, min_blocks=2, maxnreg=128, use_2way=True,
                stash_p2_smem=True, use_fe_func=False, rolled_sha=True, rmd_mode="rolled",
            ),
        ])
    # >= 96 KiB SMEM GPUs: M=72 (145 keys/step)
    if sm in (70, 80, 86, 89, 90, 100, 120):
        specs.append(
            KernelSpec(
                kernel_id="p71_fanout_m72_t128",
                entry_name="kng_p71_fanout_m72_b3_t128",
                m=72, bblk=3, threads=128, min_blocks=2, maxnreg=None, use_2way=True,
            )
        )
    # Deduplicate by entry_name so the promoted kernel_id="p71_fanout" entry is emitted once.
    deduped: List[KernelSpec] = []
    seen_entries = set()
    for sp in specs:
        if sp.entry_name not in seen_entries:
            seen_entries.add(sp.entry_name)
            deduped.append(sp)
    return deduped if all_variants else [deduped[0]]


def generate_module(sm: int, all_variants: bool = False) -> str:
    is_sm61 = (sm < 70)
    ptx_ver = "8.7" if sm >= 100 else "8.0"
    b = PtxBuilder()
    b.emit("// Auto-generated by scripts/gen_cuda_asm_p71.py -- DO NOT EDIT BY HAND")
    b.emit(f"// BTCroo Puzzle #71 Pure-PTX Assembly Module (sm_{sm})")
    b.emit(f".version {ptx_ver}")
    b.emit(f".target sm_{sm}")
    b.emit(".address_size 64")
    b.emit("")

    # Exact 13 .visible .const symbols (Fe256 arrays .align 16 for LDC.128 safety; scalar targets .align 4)
    b.emit(".visible .const .align 4  .b8 c_target_w[20];")
    b.emit(".visible .const .align 4  .b8 c_target_w2_sub[4];")
    b.emit(".visible .const .align 16 .b8 c_Gx[2304];")
    b.emit(".visible .const .align 16 .b8 c_Gy[2304];")
    b.emit(".visible .const .align 16 .b8 c_mid_x[1152];")
    b.emit(".visible .const .align 16 .b8 c_hdiff2[1152];")
    b.emit(".visible .const .align 16 .b8 c_step_x[32];")
    b.emit(".visible .const .align 16 .b8 c_step_y[32];")
    b.emit(".visible .const .align 16 .b8 c_p0_x[32];")
    b.emit(".visible .const .align 16 .b8 c_p0_y[32];")
    b.emit(".visible .const .align 16 .b8 c_k0[32];")
    b.emit(".visible .const .align 16 .b8 c_lane_pow_x[768];")
    b.emit(".visible .const .align 16 .b8 c_lane_pow_y[768];")
    # Module-local statically initialized tables (0 host upload changes!)
    k_vals = ", ".join(f"0x{k:08X}" for k in SHA256_K)
    b.emit(f".const .align 4 .u32 c_sha_K[64] = {{ {k_vals} }};")
    rmd_vals = ", ".join(f"0x{w:08X}" for w in build_rmd_tbl_70())
    b.emit(f".const .align 16 .u32 c_rmd_tbl[280] = {{ {rmd_vals} }};")
    b.emit("")
    b.emit(".extern .shared .align 16 .b8 s_dyn_pref[];")
    b.emit("")

    # Module-local IPRA helper .funcs (non-.visible, full CUDA ABI!)
    emit_fn_fe_mul(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_fe_sqr(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_report_hit_global(b)
    b.emit("")
    emit_fn_ripemd160_finish_le8(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_ripemd160_153_2chain(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_ripemd160_153_rolled(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_hash160_1way(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_hash160_1way_rolled(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_hash160_1way_rmd(b, is_sm61=is_sm61)
    b.emit("")
    emit_fn_sg30_inv_8way(b)
    b.emit("")

    for spec in get_arch_specs(sm, all_variants=all_variants):
        emit_p71_entry(b, sm, spec)
        b.emit("")

    return b.text()


# ==================== Built-in Python Reference Self-Check ====================

def _run_self_check() -> None:
    """Exhaustively verifies RIPEMD-160 153-step early-reject table & SHA-256 folded constants."""
    m32 = 0xFFFFFFFF
    rotl = lambda v, s: (((v << s) & m32) | (v >> (32 - s))) & m32
    rotr = lambda v, s: ((v >> s) | ((v << (32 - s)) & m32)) & m32

    def rmd_f(name: str, x: int, y: int, z: int) -> int:
        if name == "F0":
            return x ^ y ^ z
        if name == "F1":
            return (x & y) | ((~x & m32) & z)
        if name == "F2":
            return (x | (~y & m32)) ^ z
        if name == "F3":
            return (x & z) | (y & (~z & m32))
        if name == "F4":
            return x ^ (y | (~z & m32))
        raise ValueError(name)

    def rmd_step_py(kind: str, fn: str, a: int, b: int, c: int, d: int, e: int, xv: int, k: int, s: int):
        f = rmd_f(fn, b, c, d)
        if kind == "0":
            t = (a + f) & m32
        elif kind in ("K", "KN"):
            t = (a + f + k) & m32
        elif kind == "X":
            t = (a + xv + f) & m32
        elif kind == "XK":
            t = (a + xv + f + k) & m32
        else:
            raise ValueError(kind)
        t = (rotl(t, s) + e) & m32
        nc = c if kind == "KN" else rotl(c, 10)
        return (e, t, b, nc, d)

    def ripemd160_32bytes_our(msg32: bytes) -> bytes:
        x = list(struct.unpack("<8I", msg32))
        cl = (rotl((0xCE8A4602 + x[0]) & m32, 11) + 0xC3D2E1F0) & m32
        bl = (rotl(((0xC3D2E1F0 + x[1]) + (cl ^ 0x04BE51EB)) & m32, 14) + 0x10325476) & m32
        al, el, dl = 0x10325476, 0xEB73FA62, 0x36AE27BF
        cr = (rotl((0xC81A035D + x[5]) & m32, 8) + 0xC3D2E1F0) & m32
        br = (rotl((0x14756ED6 + (cr ^ 0xFFCDAF9D)) & m32, 9) + 0x10325476) & m32
        ar, er, dr = 0x10325476, 0xEB73FA62, 0x36AE27BF
        for lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs in RMD_STEPS_2_75:
            al, bl, cl, dl, el = rmd_step_py(lk, lf, al, bl, cl, dl, el, x[lxi], lki, ls)
            ar, br, cr, dr, er = rmd_step_py(rk, rf, ar, br, cr, dr, er, x[rxi], rki, rs)
        al, bl, cl, dl, el = rmd_step_py("KN", "F4", al, bl, cl, dl, el, 0, 0xA953FD4E, 11)
        w2_early = (0x10325476 + rotl(bl, 10) + rotl(br, 10)) & m32
        dl = rotl(dl, 10)
        dr = rotl(dr, 10)
        al, bl, cl, dl, el = rmd_step_py("XK", "F4", al, bl, cl, dl, el, x[6], 0xA953FD4E, 8)
        al, bl, cl, dl, el = rmd_step_py("K",  "F4", al, bl, cl, dl, el, 0,    0xA953FD4E, 5)
        al, bl, cl, dl, el = rmd_step_py("K",  "F4", al, bl, cl, dl, el, 0,    0xA953FD4E, 6)
        ar, br, cr, dr, er = rmd_step_py("X",  "F0", ar, br, cr, dr, er, x[0], 0, 15)
        ar, br, cr, dr, er = rmd_step_py("X",  "F0", ar, br, cr, dr, er, x[3], 0, 13)
        ar, br, cr, dr, er = rmd_step_py("0",  "F0", ar, br, cr, dr, er, 0,    0, 11)
        ar, br, cr, dr, er = rmd_step_py("0",  "F0", ar, br, cr, dr, er, 0,    0, 11)
        w0 = (0xEFCDAB89 + cl + dr) & m32
        w1 = (0x98BADCFE + dl + er) & m32
        w2 = (0x10325476 + el + ar) & m32
        w3 = (0xC3D2E1F0 + al + br) & m32
        w4 = (0x67452301 + bl + cr) & m32
        assert w2 == w2_early, f"T_2 early mismatch: {w2:08x} != {w2_early:08x}"
        return struct.pack("<5I", w0, w1, w2, w3, w4)

    # Known Bitcoin Puzzle #1 (privkey=1 -> G compressed pubkey) Hash160 vector:
    # 0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798
    # -> Hash160 = 751e76e8199196d454941c45d1b3a323f1433bd6
    pub_g = bytes.fromhex("0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798")
    sha_g = hashlib.sha256(pub_g).digest()
    h160_g = ripemd160_32bytes_our(sha_g)
    assert h160_g.hex() == "751e76e8199196d454941c45d1b3a323f1433bd6", f"G Hash160 mismatch: {h160_g.hex()}"

    # Known Puzzle #71 target check? Test 200 random vectors against pure reference if openssl supports ripemd160
    try:
        for _ in range(200):
            m = os.urandom(32)
            ref = hashlib.new("ripemd160", m).digest()
            got = ripemd160_32bytes_our(m)
            assert got == ref
        print("[self-check] RIPEMD-160 153-step T_2 + finish: 200/200 + G vector PASS")
    except ValueError:
        print("[self-check] RIPEMD-160 153-step T_2 + finish: G vector PASS (openssl ripemd160 unavailable)")

    # Verify lop3 truth tables
    a, b_t, c = 0xF0, 0xCC, 0xAA
    assert (a ^ b_t ^ c) == 0x96
    assert ((a & b_t) | ((~a & 0xFF) & c)) == 0xCA
    assert ((a & b_t) | (a & c) | (b_t & c)) == 0xE8
    assert ((a | (~b_t & 0xFF)) ^ c) == 0x59
    assert ((a & c) | (b_t & (~c & 0xFF))) == 0xE4
    assert (a ^ (b_t | (~c & 0xFF))) == 0x2D
    # Verify SHA-256 Round 0..3 folded constants
    S0 = lambda v: rotr(v, 2) ^ rotr(v, 13) ^ rotr(v, 22)
    S1 = lambda v: rotr(v, 6) ^ rotr(v, 11) ^ rotr(v, 25)
    ch = lambda e, f, g: (e & f) ^ ((~e & m32) & g)
    mj = lambda x, y, z: (x & y) ^ (x & z) ^ (y & z)
    t1c = (SHA256_IV[7] + S1(SHA256_IV[4]) + ch(SHA256_IV[4], SHA256_IV[5], SHA256_IV[6]) + SHA256_K[0]) & m32
    t2c = (S0(SHA256_IV[0]) + mj(SHA256_IV[0], SHA256_IV[1], SHA256_IV[2])) & m32
    assert ((SHA256_IV[3] + t1c) & m32) == SHA_R0_D_C
    assert ((t1c + t2c) & m32) == SHA_R0_H_C
    assert ((SHA256_IV[6] + SHA256_K[1]) & m32) == SHA_R1_HK
    assert ((SHA256_IV[5] + SHA256_K[2]) & m32) == SHA_R2_HK
    assert ((SHA256_IV[4] + SHA256_K[3]) & m32) == SHA_R3_HK
    print("[self-check] SHA-256 Round 0..3 folded constants & 6 lop3 tables PASS")

    # Verify in-place sm_61 Karatsuba mul/sqr combine algebra (288-bit mod 2^288)
    m288 = (1 << 288) - 1
    m128 = (1 << 128) - 1
    m256 = (1 << 256) - 1
    edge_vals = [0, 1, 2, (1 << 128) - 1, 1 << 128, SECP256K1_P - 1, SECP256K1_P, m256]
    test_vals = edge_vals + [int.from_bytes(os.urandom(32), "little") for _ in range(100)]
    for a_v in test_vals[:40]:
        for c_v in test_vals[:40]:
            al, ah = a_v & m128, a_v >> 128
            c_lo, c_hi = c_v & m128, c_v >> 128
            bra = 1 if ah < al else 0
            brb = 1 if c_hi < c_lo else 0
            da = (al - ah) if bra else (ah - al)
            db = (c_lo - c_hi) if brb else (c_hi - c_lo)
            inv = 0 if (bra ^ brb) else 1
            p_v = da * db
            t_lo = al * c_lo
            t_hi = ah * c_hi
            # In-place p[0..8] = (inv ? -p : +p) + t_lo + t_hi (mod 2^288)
            p_new = (((-p_v) if inv else p_v) + t_lo) & m288
            p_new = (p_new + t_hi) & m288
            prod = t_lo + (t_hi << 256) + (p_new << 128)
            assert prod == a_v * c_v, "sm_61 in-place Karatsuba mul mismatch!"
        # In-place squaring: p_new = (u_lo - p_v) + u_hi (mod 2^288)
        al, ah = a_v & m128, a_v >> 128
        d_v = abs(ah - al)
        p_new = ((al * al - d_v * d_v) & m288)
        p_new = (p_new + ah * ah) & m288
        sq = al * al + ((ah * ah) << 256) + (p_new << 128)
        assert sq == a_v * a_v, "sm_61 in-place Karatsuba sqr mismatch!"
    print("[self-check] sm_61 in-place Karatsuba mul (1600 pairs) & sqr (40 vals) PASS")

    # Verify rolled 3x16 SHA-256 Rounds 16..63 + 33-byte pubkey packing against hashlib
    s0_fn = lambda v: rotr(v, 7) ^ rotr(v, 18) ^ (v >> 3)
    s1_fn = lambda v: rotr(v, 17) ^ rotr(v, 19) ^ (v >> 10)
    for test_pub in [pub_g] + [bytes([2 + (i & 1)]) + os.urandom(32) for i in range(50)]:
        d = list(struct.unpack(">8I", test_pub[1:]))[::-1]  # little-endian 8 limbs
        y_odd = test_pub[0] & 1
        # Reverse-order funnel-shift pack w[0..8]
        w = [0] * 16
        w[8] = ((d[0] << 24) | (0x80000000 >> 8)) & m32
        for k in range(7, 0, -1):
            w[k] = ((d[8 - k] << 24) | (d[7 - k] >> 8)) & m32
        w[0] = (((2 | y_odd) << 24) | (d[7] >> 8)) & m32
        w[15] = 0x00000108
        st = list(SHA256_IV)
        # Rounds 0..15
        for r in range(16):
            a_, b_, c_, d_, e_, f_, g_, h_ = st
            t1 = (h_ + S1(e_) + ch(e_, f_, g_) + SHA256_K[r] + w[r]) & m32
            t2 = (S0(a_) + mj(a_, b_, c_)) & m32
            st = [(t1 + t2) & m32, a_, b_, c_, (d_ + t1) & m32, e_, f_, g_]
        # Rolled 3x16 Rounds 16..63
        for blk in range(3):
            for i in range(16):
                w[i] = (w[i] + w[(i + 9) & 15] + s0_fn(w[(i + 1) & 15]) + s1_fn(w[(i + 14) & 15])) & m32
                a_, b_, c_, d_, e_, f_, g_, h_ = st
                t1 = (h_ + S1(e_) + ch(e_, f_, g_) + SHA256_K[16 * (blk + 1) + i] + w[i]) & m32
                t2 = (S0(a_) + mj(a_, b_, c_)) & m32
                st = [(t1 + t2) & m32, a_, b_, c_, (d_ + t1) & m32, e_, f_, g_]
        digest = struct.pack(">8I", *[(st[i] + SHA256_IV[i]) & m32 for i in range(8)])
        assert digest == hashlib.sha256(test_pub).digest(), "Rolled 3x16 SHA-256 mismatch!"
    print("[self-check] Rolled 3x16 SHA-256 (G + 50 pubkeys) PASS")

    # Verify bblk=6 binary checkpointing & bblk=4 recompute_p2 backward unwind exactness mod SECP256K1_P
    for m_val, bblk_val in [(48, 6), (36, 6), (32, 4)]:
        h_val = m_val // 2
        nb_val = h_val // bblk_val
        base_v = 123456789
        qs = [1000 + 7 * c for c in range(h_val)]
        # Forward
        acc_v = base_v
        s_pref_v = [0] * (nb_val - 1)
        for b_i in range(nb_val):
            if b_i > 0:
                s_pref_v[b_i - 1] = acc_v
            for r_i in range(bblk_val):
                acc_v = (acc_v * qs[b_i * bblk_val + r_i]) % SECP256K1_P
        inv_acc_v = pow(acc_v, SECP256K1_P - 2, SECP256K1_P)
        # Backward
        for b_i in range(nb_val - 1, -1, -1):
            c0 = b_i * bblk_val
            pref_v = s_pref_v[b_i - 1] if b_i > 0 else base_v
            if bblk_val == 6:
                for k in range(3):
                    pref_v = (pref_v * qs[c0 + k]) % SECP256K1_P
                p1_v = pref_v  # p3
                for k in range(3, 5):
                    pref_v = (pref_v * qs[c0 + k]) % SECP256K1_P
                for rr in range(5, -1, -1):
                    if rr == 5:
                        pass
                    elif rr == 4:
                        pref_v = (p1_v * qs[c0 + 3]) % SECP256K1_P
                    elif rr in (3, 1):
                        pref_v = p1_v
                    else:
                        pref_v = s_pref_v[b_i - 1] if b_i > 0 else base_v
                        if rr == 2:
                            p1_v = (pref_v * qs[c0]) % SECP256K1_P
                            pref_v = (p1_v * qs[c0 + 1]) % SECP256K1_P
                    inv_q = (inv_acc_v * pref_v) % SECP256K1_P
                    assert (inv_q * qs[c0 + rr]) % SECP256K1_P == 1
                    inv_acc_v = (inv_acc_v * qs[c0 + rr]) % SECP256K1_P
            else:  # bblk == 4 recompute_p2
                p1_v = (pref_v * qs[c0]) % SECP256K1_P
                pref_v = (p1_v * qs[c0 + 1]) % SECP256K1_P
                pref_v = (pref_v * qs[c0 + 2]) % SECP256K1_P
                for rr in range(3, -1, -1):
                    if rr == 3:
                        pass
                    elif rr == 2:
                        pref_v = (p1_v * qs[c0 + 1]) % SECP256K1_P
                    elif rr == 1:
                        pref_v = p1_v
                    else:
                        pref_v = s_pref_v[b_i - 1] if b_i > 0 else base_v
                    inv_q = (inv_acc_v * pref_v) % SECP256K1_P
                    assert (inv_q * qs[c0 + rr]) % SECP256K1_P == 1
                    inv_acc_v = (inv_acc_v * qs[c0 + rr]) % SECP256K1_P
        assert (inv_acc_v * base_v) % SECP256K1_P == 1
    print("[self-check] bblk=6 binary checkpointing & bblk=4 recompute_p2 unwind PASS")

    # Verify 14x5 rolled table RIPEMD-160 (c_rmd_tbl[280] + 4.5 tail steps + T_2 early-reject)
    rmd_tbl = build_rmd_tbl_70()
    assert len(rmd_tbl) == 280
    def ripemd160_32bytes_rolled(msg32: bytes) -> bytes:
        x = list(struct.unpack("<8I", msg32))
        cl = (rotl((0xCE8A4602 + x[0]) & m32, 11) + 0xC3D2E1F0) & m32
        bl = (rotl(((0xC3D2E1F0 + x[1]) + (cl ^ 0x04BE51EB)) & m32, 14) + 0x10325476) & m32
        al, el, dl = 0x10325476, 0xEB73FA62, 0x36AE27BF
        cr = (rotl((0xC81A035D + x[5]) & m32, 8) + 0xC3D2E1F0) & m32
        br = (rotl((0x14756ED6 + (cr ^ 0xFFCDAF9D)) & m32, 9) + 0x10325476) & m32
        ar, er, dr = 0x10325476, 0xEB73FA62, 0x36AE27BF
        for blk in range(14):
            for u in range(5):
                off = (blk * 5 + u) * 4
                lk, rk, lm, rm = rmd_tbl[off : off + 4]
                rid = lm >> 16
                lf_n, rf_n = RMD_ROUND_F[rid]
                lxi, ls = lm & 0xFF, (lm >> 8) & 0xFF
                rxi, rs = rm & 0xFF, (rm >> 8) & 0xFF
                lx = x[lxi] if lxi < 8 else 0
                rx = x[rxi] if rxi < 8 else 0
                fl = rmd_f(lf_n, bl, cl, dl)
                fr = rmd_f(rf_n, br, cr, dr)
                al = (rotl((al + lx + fl + lk) & m32, ls) + el) & m32
                cl = rotl(cl, 10)
                al, bl, cl, dl, el = el, al, bl, cl, dl
                ar = (rotl((ar + rx + fr + rk) & m32, rs) + er) & m32
                cr = rotl(cr, 10)
                ar, br, cr, dr, er = er, ar, br, cr, dr
        for lk, lf, lxi, lki, ls, rk, rf, rxi, rki, rs in RMD_STEPS_2_75[70:]:
            al, bl, cl, dl, el = rmd_step_py(lk, lf, al, bl, cl, dl, el, x[lxi], lki, ls)
            ar, br, cr, dr, er = rmd_step_py(rk, rf, ar, br, cr, dr, er, x[rxi], rki, rs)
        al, bl, cl, dl, el = rmd_step_py("KN", "F4", al, bl, cl, dl, el, 0, 0xA953FD4E, 11)
        w2_early = (0x10325476 + rotl(bl, 10) + rotl(br, 10)) & m32
        dl = rotl(dl, 10); dr = rotl(dr, 10)
        al, bl, cl, dl, el = rmd_step_py("XK", "F4", al, bl, cl, dl, el, x[6], 0xA953FD4E, 8)
        al, bl, cl, dl, el = rmd_step_py("K",  "F4", al, bl, cl, dl, el, 0,    0xA953FD4E, 5)
        al, bl, cl, dl, el = rmd_step_py("K",  "F4", al, bl, cl, dl, el, 0,    0xA953FD4E, 6)
        ar, br, cr, dr, er = rmd_step_py("X",  "F0", ar, br, cr, dr, er, x[0], 0, 15)
        ar, br, cr, dr, er = rmd_step_py("X",  "F0", ar, br, cr, dr, er, x[3], 0, 13)
        ar, br, cr, dr, er = rmd_step_py("0",  "F0", ar, br, cr, dr, er, 0,    0, 11)
        ar, br, cr, dr, er = rmd_step_py("0",  "F0", ar, br, cr, dr, er, 0,    0, 11)
        w0 = (0xEFCDAB89 + cl + dr) & m32
        w1 = (0x98BADCFE + dl + er) & m32
        w2 = (0x10325476 + el + ar) & m32
        w3 = (0xC3D2E1F0 + al + br) & m32
        w4 = (0x67452301 + bl + cr) & m32
        assert w2 == w2_early
        return struct.pack("<5I", w0, w1, w2, w3, w4)

    assert ripemd160_32bytes_rolled(sha_g).hex() == "751e76e8199196d454941c45d1b3a323f1433bd6"
    for _ in range(100):
        m = os.urandom(32)
        assert ripemd160_32bytes_rolled(m) == ripemd160_32bytes_our(m)
    print("[self-check] Rolled 14x5 table RIPEMD-160 (G + 100 random msgs) PASS")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Pure-PTX CUDA assembly modules for Puzzle #71")
    ap.add_argument(
        "--archs",
        default=",".join(str(a) for a in ALL_ARCHS),
        help="Comma-separated SM arch list (default: 61,70,75,80,86,89,90,100,120)",
    )
    ap.add_argument("--self-check", action="store_true", help="Run algebraic/crypto self-check before generating")
    ap.add_argument(
        "--all-variants",
        action="store_true",
        help="Emit all autoresearch sweep variants instead of only the promoted p71_fanout release entry",
    )
    args = ap.parse_args()

    if args.self_check:
        _run_self_check()

    archs = [int(x.strip()) for x in args.archs.split(",") if x.strip()]
    out_dir = Path(__file__).resolve().parent.parent / "kernels" / "cuda_asm"
    out_dir.mkdir(parents=True, exist_ok=True)

    for sm in archs:
        ptx = generate_module(sm, all_variants=args.all_variants)
        out_path = out_dir / f"kng_p71_sm{sm}.ptx"
        out_path.write_text(ptx, encoding="utf-8")
        specs = get_arch_specs(sm, all_variants=args.all_variants)
        print(f"Generated {out_path} ({len(ptx):,} bytes, {len(specs)} entries: {', '.join(s.kernel_id for s in specs)})")


if __name__ == "__main__":
    main()
