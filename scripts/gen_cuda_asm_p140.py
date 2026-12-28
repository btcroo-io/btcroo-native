#!/usr/bin/env python3
"""Pure-PTX Assembly Generator for Bitcoin Puzzle #140 (Pollard Kangaroo Wormhole V2).

Generates 100% hand-scheduled pure PTX modules (ZERO C++, ZERO nvcc/cicc) for:
  sm_61, sm_70, sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120

Key Pure-ASM Features:
  - sm_61: Inlined 1-level Subtractive Karatsuba fe_mul (3x 35-inst mul128_row_sm61)
    & 30-mul Subtractive Karatsuba fe_sqr + 16-bit XMAD Solinas reduction (ZERO CAL/RET
    in hot loop!) + Period-3 a0-only marker-packed 23-batch SafeGCD30.
  - sm_70..sm_120: Row-Pair Even/Odd IMAD.WIDE.U32.X fe_mul & fe_sqr +
    Paired {t_i, t_{i+8}} 1-pass mad.wide.u32 Solinas 512->256 reduction
    (fast-path max(t8..t15) < 0xFFFFFC2E -> 8 independent IMAD.WIDE + 8-limb add +
    5-inst fold; exact 65-bit slow path otherwise) + Period-3 23-batch SafeGCD30.
  - 100% bit-exact Wormhole V2 (p140-v4) trajectory, 20-IMAD Limb-7 MSB sign oracle,
    exact cold DP / micro-DP / bounce / canonical cycle exit (mode 0..4), and
    checkpoint parity across m=1, m=1_smem3, m=1_tiled, m=2, and m=4 kernels.
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Protocol constants (locked to include/protocol.h)
KNG_JUMP_COUNT = 16
KNG_ESCAPE_COUNT = 4
KNG_BRENT_COUNT = 32
KNG_HOT_JUMP_TOT = KNG_JUMP_COUNT + KNG_ESCAPE_COUNT  # 20
KNG_LUT_TOT = KNG_HOT_JUMP_TOT + KNG_BRENT_COUNT      # 52

KNG_PTS_WX = 0
KNG_PTS_WY = 2
KNG_PTS_PREF = 6

KNG_META_FLAGS = 4
KNG_META_RARE_7 = 12
KNG_META_RARE_8 = 13
KNG_META_S0_0 = 14

KNG_MODE_NORM = 0
KNG_MODE_CANON_FIND = 1
KNG_MODE_CANON_SEEK = 2
KNG_MODE_DEAD = 3
KNG_MODE_CANON_ESC = 4

KNG_FULL_DP_RING_CAP = 128
KNG_MICRO_DP_RING_CAP = 384

KNG_P_INV30 = 0x12253531

# Exact CudaWalkParams byte offsets (verified against src/cuda_backend.cu static_asserts)
P_OFF = {
    "num_walkers": 0,
    "b_th": 4,
    "walker_offset": 8,
    "walker_chunk": 12,
    "steps_per_dispatch": 16,
    "stage": 20,
    "n_bits": 24,
    "sched_L": 28,
    "sched_R": 32,
    "sched_K": 36,
    "sched_NbT": 40,
    "sched_NbW": 44,
    "sched_S": 48,
    "sched_NV": 52,
    "tame_mode": 56,
    "dp_thresh_hi": 60,
    "dp_thresh_lo": 64,
    "micro_dp_hi": 68,
    "micro_dp_lo": 72,
    "enable_micro_dp": 76,
    "any_dp_hi": 80,
    "k_br_mask": 84,
    "pref_valid": 88,
    "pref_parity": 92,
    "jlog_phase": 96,
    "persist_l2_bytes": 100,
    "batch_base": 104,
    "max_trail_ticks": 112,
    "wh_fb_scratch": 120,
}

# kng_output_ring_t byte offsets
RING_DP_COUNT = 0
RING_ORD_STEPS = 4
RING_ESC_STEPS = 8
RING_BRENT_STEPS = 12
RING_SEED_STEPS = 16
RING_OVF_RESPAWNS = 20
RING_MICRO_COUNT = 24
RING_PAD1 = 28
RING_DPS_BASE = 32
DP_RECORD_BYTES = 80


@dataclass(frozen=True)
class EntrySpec:
    kernel_id: str
    entry_name: str
    kind: str  # "m1", "m1_smem3", "m1_tiled", "m2", "m4"
    threads: int
    min_blocks: int
    smem_bytes: int
    maxnreg: int = 0
    use_fn_mul_sm61: bool = False
    use_fn_sqr_sm61: bool = False
    early_wy: bool = True
    use_2arr_mul: bool = True
    use_2arr_sqr: bool = True
    sm61_l2_cg: bool = False
    sm75_cache_mode: str = ""
    use_fn_mul_cold: bool = False
    use_fn_mul_hot: bool = False
    hot_fn_mul_mask: int = 0
    default_b_th: int = 0


@dataclass(frozen=True)
class ArchSpec:
    sm: int
    ptx_version: str
    entries: Tuple[EntrySpec, ...]


ARCH_SPECS: Tuple[ArchSpec, ...] = (
    ArchSpec(
        sm=61,
        ptx_version="8.0",
        entries=(
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0, use_fn_mul_sm61=True, use_fn_sqr_sm61=False),
            EntrySpec("p140_m1_inlsqr", "kng_p140_m1_inlsqr_512", "m1", 512, 1, 0, use_fn_mul_sm61=True, use_fn_sqr_sm61=False, sm61_l2_cg=True),
            EntrySpec("p140_m2", "kng_p140_m2_512", "m2", 512, 1, 0, use_fn_mul_sm61=True, use_fn_sqr_sm61=False),
            EntrySpec("p140_m1_noinl_sqr", "kng_p140_m1_noinl_sqr_512", "m1", 512, 1, 0, use_fn_mul_sm61=True, use_fn_sqr_sm61=True),
            EntrySpec("p140_m1_256", "kng_p140_m1_256", "m1", 256, 2, 0, use_fn_mul_sm61=True, use_fn_sqr_sm61=False),
        ),
    ),
    ArchSpec(
        sm=70,
        ptx_version="8.0",
        entries=(
            EntrySpec("p140_m2", "kng_p140_m2_512", "m2", 512, 1, 0),
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
        ),
    ),
    ArchSpec(
        sm=75,
        ptx_version="8.0",
        entries=(
            EntrySpec("p140_m2", "kng_p140_m2_512", "m2", 512, 1, 0, sm75_cache_mode="stream_cs", use_fn_mul_cold=True, default_b_th=1024),
            EntrySpec("p140_m4", "kng_p140_m4_512", "m4", 512, 1, 0, default_b_th=1024),
            EntrySpec("p140_m4_256", "kng_p140_m4_256", "m4", 256, 2, 0, default_b_th=1024),
            EntrySpec("p140_m2_256", "kng_p140_m2_256", "m2", 256, 2, 0, default_b_th=1024),
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0, default_b_th=1024),
        ),
    ),
    ArchSpec(
        sm=80,
        ptx_version="8.0",
        entries=(
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
        ),
    ),
    ArchSpec(
        sm=86,
        ptx_version="8.0",
        entries=(
            EntrySpec("p140_m2", "kng_p140_m2_512", "m2", 512, 1, 0),
            EntrySpec("p140_m2_256", "kng_p140_m2_256", "m2", 256, 2, 0),
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
        ),
    ),
    ArchSpec(
        sm=89,
        ptx_version="8.0",
        entries=(
            EntrySpec("p140_m1_smem3", "kng_p140_m1_smem3_512", "m1_smem3", 512, 1, 49152),
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
            EntrySpec("p140_m2", "kng_p140_m2_512", "m2", 512, 1, 0),
        ),
    ),
    ArchSpec(
        sm=90,
        ptx_version="8.4",
        entries=(
            EntrySpec("p140_m1_tiled", "kng_p140_m1_tiled_512", "m1_tiled", 512, 1, 0),
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
        ),
    ),
    ArchSpec(
        sm=100,
        ptx_version="8.7",
        entries=(
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
            EntrySpec("p140_m1_smem3", "kng_p140_m1_smem3_512", "m1_smem3", 512, 1, 49152),
        ),
    ),
    ArchSpec(
        sm=120,
        ptx_version="8.7",
        entries=(
            EntrySpec("p140_m1", "kng_p140_m1_512", "m1", 512, 1, 0),
            EntrySpec("p140_m1_smem3", "kng_p140_m1_smem3_512", "m1_smem3", 512, 1, 49152),
        ),
    ),
)


class PtxBuilder:
    """Structured PTX assembly builder with scoped registers and unique labels."""

    def __init__(self, sm: int, solinas_mode: str = "eo") -> None:
        self.sm = sm
        self.solinas_mode = solinas_mode
        self.use_fn_mul_sm61 = False
        self.use_fn_sqr_sm61 = False
        self.use_2arr_mul = True
        self.use_2arr_sqr = True
        self.use_fn_mul_cold = False
        self.use_fn_mul_hot = False
        self.hot_fn_mul_mask = 0
        self.lines: List[str] = []
        self._indent = 0
        self._lbl_id = 0

    def lbl(self, prefix: str = "L") -> str:
        self._lbl_id += 1
        return f"L_{prefix}_{self._lbl_id}"

    def emit(self, line: str = "") -> None:
        if not line:
            self.lines.append("")
        elif line.endswith(":") and not line.startswith(" ") and not line.startswith("//"):
            self.lines.append(line)
        else:
            self.lines.append(("    " * self._indent) + line)

    def emit_raw(self, text: str) -> None:
        for ln in text.splitlines():
            self.emit(ln)

    def open_scope(self) -> None:
        self.emit("{")
        self._indent += 1

    def close_scope(self) -> None:
        self._indent -= 1
        self.emit("}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def fe_regs(prefix: str) -> List[str]:
    return [f"{prefix}{i}" for i in range(8)]


def decl_fe(b: PtxBuilder, prefix: str) -> List[str]:
    rs = fe_regs(prefix)
    b.emit(f".reg .u32 {', '.join(rs)};")
    return rs


# ============================================================================
# Secp256k1 256-bit Field Arithmetic Primitives (Pure PTX)
# ============================================================================

def emit_fe_zero(b: PtxBuilder, dst: Sequence[str]) -> None:
    for r in dst:
        b.emit(f"mov.u32 {r}, 0;")


def emit_fe_one(b: PtxBuilder, dst: Sequence[str]) -> None:
    b.emit(f"mov.u32 {dst[0]}, 1;")
    for r in dst[1:]:
        b.emit(f"mov.u32 {r}, 0;")


def emit_fe_mov(b: PtxBuilder, dst: Sequence[str], src: Sequence[str]) -> None:
    for d, s in zip(dst, src):
        if d != s:
            b.emit(f"mov.u32 {d}, {s};")


def emit_fe_sel(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str], pred: str) -> None:
    for d, ra, rc in zip(dst, a, c):
        b.emit(f"selp.u32 {d}, {ra}, {rc}, {pred};")


def emit_fe_is_zero(b: PtxBuilder, p_zero: str, a: Sequence[str]) -> None:
    """Sets predicate p_zero = (a == 0) using branchless 3-input LOP3 OR-reduction (4 insts)."""
    b.open_scope()
    b.emit(".reg .u32 _z0, _z1, _z2;")
    b.emit(f"lop3.b32 _z0, {a[0]}, {a[1]}, {a[2]}, 0xfe;")
    b.emit(f"lop3.b32 _z1, {a[3]}, {a[4]}, {a[5]}, 0xfe;")
    b.emit(f"lop3.b32 _z2, {a[6]}, {a[7]}, _z0, 0xfe;")
    b.emit("or.b32   _z2, _z2, _z1;")
    b.emit(f"setp.eq.u32 {p_zero}, _z2, 0;")
    b.close_scope()


def emit_fe_norm_inplace(b: PtxBuilder, a: Sequence[str]) -> None:
    """Canonicalizes a in [0, 2^256-1] to [0, p-1]. Fast 1-inst gate skips 1 - 2^-32 of calls."""
    l_done = b.lbl("norm_done")
    b.open_scope()
    b.emit(".reg .pred _pn;")
    b.emit(f"setp.ne.u32 _pn, {a[7]}, 0xffffffff;")
    b.emit(f"@_pn bra {l_done};")
    b.emit(".reg .u32 _an0, _an1;")
    b.emit(f"lop3.b32 _an0, {a[2]}, {a[3]}, {a[4]}, 0x80;")
    b.emit(f"lop3.b32 _an1, {a[5]}, {a[6]}, _an0, 0x80;")
    b.emit("setp.ne.u32 _pn, _an1, 0xffffffff;")
    b.emit(f"@_pn bra {l_done};")
    b.emit(".reg .u32 _u0, _u1, _u2, _u3, _u4, _u5, _u6, _u7, _c;")
    b.emit(f"add.cc.u32  _u0, {a[0]}, 0x3d1;")
    b.emit(f"addc.cc.u32 _u1, {a[1]}, 1;")
    b.emit(f"addc.cc.u32 _u2, {a[2]}, 0;")
    b.emit(f"addc.cc.u32 _u3, {a[3]}, 0;")
    b.emit(f"addc.cc.u32 _u4, {a[4]}, 0;")
    b.emit(f"addc.cc.u32 _u5, {a[5]}, 0;")
    b.emit(f"addc.cc.u32 _u6, {a[6]}, 0;")
    b.emit(f"addc.cc.u32 _u7, {a[7]}, 0;")
    b.emit("addc.u32    _c,  0, 0;")
    b.emit("setp.eq.u32 _pn, _c, 0;")
    b.emit(f"@_pn bra {l_done};")
    for i in range(8):
        b.emit(f"mov.u32 {a[i]}, _u{i};")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fe_sub_walk(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """Exact modular subtraction (a - c) mod p for a in [0, 2^256-1], canonical c in [0, p-1].
    Output is strictly canonical in [0, p-1] whenever a in [0, p-1]."""
    b.open_scope()
    if b.sm >= 75:
        l_done = b.lbl("sub_done")
        b.emit(".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _br, _k0, _k1, _b2;")
        b.emit(".reg .pred _pb2;")
        b.emit(f"sub.cc.u32  _t0, {a[0]}, {c[0]};")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 _t{i}, {a[i]}, {c[i]};")
        b.emit("subc.u32    _br, 0, 0;")
        b.emit("and.b32     _k0, _br, 977;")
        b.emit("and.b32     _k1, _br, 1;")
        b.emit(f"sub.cc.u32  {dst[0]}, _t0, _k0;")
        b.emit(f"subc.cc.u32 {dst[1]}, _t1, _k1;")
        b.emit("subc.u32    _b2, 0, 0;")
        for i in range(2, 8):
            b.emit(f"mov.u32     {dst[i]}, _t{i};")
        b.emit("setp.eq.u32 _pb2, _b2, 0;")
        b.emit(f"@_pb2 bra {l_done};")
        b.emit(f"sub.cc.u32  {dst[2]}, {dst[2]}, 1;")
        for i in range(3, 7):
            b.emit(f"subc.cc.u32 {dst[i]}, {dst[i]}, 0;")
        b.emit(f"subc.u32    {dst[7]}, {dst[7]}, 0;")
        b.emit(f"{l_done}:")
    else:
        # sm_61 & sm_70: branchless + (br & p) in Pass 2 (0 LOP.PASS_B on Pascal!)
        b.emit(".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _br, _k0, _k1;")
        b.emit(f"sub.cc.u32  _t0, {a[0]}, {c[0]};")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 _t{i}, {a[i]}, {c[i]};")
        b.emit("subc.u32    _br, 0, 0;")
        b.emit("and.b32     _k0, _br, 0xfffffc2f;")
        b.emit("and.b32     _k1, _br, 0xfffffffe;")
        b.emit(f"add.cc.u32  {dst[0]}, _t0, _k0;")
        b.emit(f"addc.cc.u32 {dst[1]}, _t1, _k1;")
        for i in range(2, 7):
            b.emit(f"addc.cc.u32 {dst[i]}, _t{i}, _br;")
        b.emit(f"addc.u32    {dst[7]}, _t7, _br;")
    b.close_scope()


def emit_fe_sub2_norm(
    b: PtxBuilder, dst: Sequence[str], a: Sequence[str], x: Sequence[str], y: Sequence[str]
) -> None:
    """Fused canonical (a - x - y) mod p -> [0, p-1] for a in [0, 2^256-1], canonical x,y in [0, p-1]."""
    b.open_scope()
    if b.sm >= 75:
        l_done = b.lbl("sub2_done")
        b.emit(".reg .u32 _s0,_s1,_s2,_s3,_s4,_s5,_s6,_s7;")
        b.emit(".reg .u32 _cs,_br,_q,_k0,_b2,_btop;")
        b.emit(".reg .pred _pb;")
        b.emit(f"add.cc.u32  _s0, {x[0]}, {y[0]};")
        for i in range(1, 8):
            b.emit(f"addc.cc.u32 _s{i}, {x[i]}, {y[i]};")
        b.emit("addc.u32    _cs, 0, 0;")
        b.emit(f"sub.cc.u32  _s0, {a[0]}, _s0;")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 _s{i}, {a[i]}, _s{i};")
        b.emit("subc.u32    _br, 0, _cs;")
        b.emit("neg.s32     _q,  _br;")
        b.emit("mul.lo.u32  _k0, _q, 977;")
        b.emit(f"sub.cc.u32  {dst[0]}, _s0, _k0;")
        b.emit(f"subc.cc.u32 {dst[1]}, _s1, _q;")
        b.emit("subc.u32    _b2, 0, 0;")
        for i in range(2, 8):
            b.emit(f"mov.u32     {dst[i]}, _s{i};")
        b.emit("setp.eq.u32 _pb, _b2, 0;")
        b.emit(f"@_pb bra {l_done};")
        b.emit(f"sub.cc.u32  {dst[2]}, {dst[2]}, 1;")
        for i in range(3, 8):
            b.emit(f"subc.cc.u32 {dst[i]}, {dst[i]}, 0;")
        b.emit("subc.u32    _btop, 0, 0;")
        b.emit("setp.eq.u32 _pb, _btop, 0;")
        b.emit(f"@_pb bra {l_done};")
        b.emit(f"sub.cc.u32  {dst[0]}, {dst[0]}, 977;")
        b.emit(f"subc.u32    {dst[1]}, {dst[1]}, 1;")
        b.emit(f"{l_done}:")
    else:
        b.emit(".reg .u32 _s0,_s1,_s2,_s3,_s4,_s5,_s6,_s7;")
        b.emit(".reg .u32 _cs,_br,_q,_k0;")
        b.emit(f"add.cc.u32  _s0, {x[0]}, {y[0]};")
        for i in range(1, 8):
            b.emit(f"addc.cc.u32 _s{i}, {x[i]}, {y[i]};")
        b.emit("addc.u32    _cs, 0, 0;")
        b.emit(f"sub.cc.u32  _s0, {a[0]}, _s0;")
        for i in range(1, 8):
            b.emit(f"subc.cc.u32 _s{i}, {a[i]}, _s{i};")
        b.emit("subc.u32    _br, 0, _cs;")
        b.emit("neg.s32     _q,  _br;")
        b.emit("mul.lo.u32  _k0, _q, 977;")
        b.emit("sub.cc.u32  _s0, _s0, _k0;")
        b.emit("subc.cc.u32 _s1, _s1, _q;")
        for i in range(2, 8):
            b.emit(f"subc.cc.u32 _s{i}, _s{i}, 0;")
        b.emit("subc.u32    _br, 0, 0;")
        b.emit("and.b32     _k0, _br, 977;")
        b.emit("and.b32     _q,  _br, 1;")
        b.emit(f"sub.cc.u32  {dst[0]}, _s0, _k0;")
        b.emit(f"subc.u32    {dst[1]}, _s1, _q;")
        for i in range(2, 8):
            b.emit(f"mov.u32     {dst[i]}, _s{i};")
    b.close_scope()
    emit_fe_norm_inplace(b, dst)


def emit_fe_neg_cond_walk_nz(b: PtxBuilder, a: Sequence[str], do_neg: str) -> None:
    """Branchless conditional negation for normalized nonzero a in [1, p-1]."""
    b.open_scope()
    if b.sm >= 75:
        l_done = b.lbl("cneg_done")
        b.emit(".reg .u32 _m, _k0, _x0, _x1, _b2;")
        b.emit(".reg .pred _pb;")
        b.emit(f"neg.s32     _m,  {do_neg};")
        b.emit("and.b32     _k0, _m, 976;")
        b.emit(f"xor.b32     _x0, {a[0]}, _m;")
        b.emit(f"xor.b32     _x1, {a[1]}, _m;")
        for i in range(2, 8):
            b.emit(f"xor.b32     {a[i]}, {a[i]}, _m;")
        b.emit(f"sub.cc.u32  {a[0]}, _x0, _k0;")
        b.emit(f"subc.cc.u32 {a[1]}, _x1, {do_neg};")
        b.emit("subc.u32    _b2, 0, 0;")
        b.emit("setp.eq.u32 _pb, _b2, 0;")
        b.emit(f"@_pb bra {l_done};")
        b.emit(f"sub.cc.u32  {a[2]}, {a[2]}, 1;")
        for i in range(3, 7):
            b.emit(f"subc.cc.u32 {a[i]}, {a[i]}, 0;")
        b.emit(f"subc.u32    {a[7]}, {a[7]}, 0;")
        b.emit(f"{l_done}:")
    elif b.sm >= 70:
        b.emit(".reg .u32 _m, _k0, _x0, _x1, _x2, _x3, _x4, _x5, _x6, _x7;")
        b.emit(f"neg.s32     _m,  {do_neg};")
        b.emit("and.b32     _k0, _m, 976;")
        for i in range(8):
            b.emit(f"xor.b32     _x{i}, {a[i]}, _m;")
        b.emit(f"sub.cc.u32  {a[0]}, _x0, _k0;")
        b.emit(f"subc.cc.u32 {a[1]}, _x1, {do_neg};")
        for i in range(2, 7):
            b.emit(f"subc.cc.u32 {a[i]}, _x{i}, 0;")
        b.emit(f"subc.u32    {a[7]}, _x7, 0;")
    else:
        # sm_61 19-inst (a ^ m) + (m & (p + 1)) mod 2^256
        b.emit(".reg .u32 _m, _k0, _k1, _x0, _x1, _x2, _x3, _x4, _x5, _x6, _x7;")
        b.emit(f"neg.s32     _m,  {do_neg};")
        for i in range(8):
            b.emit(f"xor.b32     _x{i}, {a[i]}, _m;")
        b.emit("and.b32     _k0, _m, 0xfffffc30;")
        b.emit("and.b32     _k1, _m, 0xfffffffe;")
        b.emit(f"add.cc.u32  {a[0]}, _x0, _k0;")
        b.emit(f"addc.cc.u32 {a[1]}, _x1, _k1;")
        for i in range(2, 7):
            b.emit(f"addc.cc.u32 {a[i]}, _x{i}, _m;")
        b.emit(f"addc.u32    {a[7]}, _x7, _m;")
    b.close_scope()


def emit_fe_add_lazy_wh(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """Branchless unnormalized mod-p addition when >=1 operand in [0, p-1] (0 warp divergence!)."""
    b.open_scope()
    b.emit(".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _c1, _m, _k0;")
    b.emit(f"add.cc.u32  _t0, {a[0]}, {c[0]};")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _t{i}, {a[i]}, {c[i]};")
    b.emit("addc.u32    _c1, 0, 0;")
    b.emit("neg.s32     _m,  _c1;")
    b.emit("and.b32     _k0, _m, 977;")
    if b.sm >= 75:
        l_done = b.lbl("addl_done")
        b.emit(".reg .u32 _c2; .reg .pred _pc;")
        b.emit(f"add.cc.u32  {dst[0]}, _t0, _k0;")
        b.emit(f"addc.cc.u32 {dst[1]}, _t1, _c1;")
        b.emit("addc.u32    _c2, 0, 0;")
        for i in range(2, 8):
            b.emit(f"mov.u32     {dst[i]}, _t{i};")
        b.emit("setp.eq.u32 _pc, _c2, 0;")
        b.emit(f"@_pc bra {l_done};")
        b.emit(f"add.cc.u32  {dst[2]}, {dst[2]}, 1;")
        for i in range(3, 7):
            b.emit(f"addc.cc.u32 {dst[i]}, {dst[i]}, 0;")
        b.emit(f"addc.u32    {dst[7]}, {dst[7]}, 0;")
        b.emit(f"{l_done}:")
    else:
        b.emit(f"add.cc.u32  {dst[0]}, _t0, _k0;")
        b.emit(f"addc.cc.u32 {dst[1]}, _t1, _c1;")
        for i in range(2, 7):
            b.emit(f"addc.cc.u32 {dst[i]}, _t{i}, 0;")
        b.emit(f"addc.u32    {dst[7]}, _t7, 0;")
    b.close_scope()


def emit_fe_add_wh_norm(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """Normalized mod-p addition -> canonical [0, p-1] (valid when at least one operand in [0, p-1])."""
    emit_fe_add_lazy_wh(b, dst, a, c)
    emit_fe_norm_inplace(b, dst)


def emit_fe_lt_prenorm(b: PtxBuilder, p_lt: str, a: Sequence[str], c: Sequence[str]) -> None:
    """Sets p_lt = (a < c) for canonical a, c in [0, p-1]. Fast d[7] resolves 1 - 2^-32 in 2 insts."""
    l_done = b.lbl("lt_done")
    b.open_scope()
    b.emit(".reg .pred _peq;")
    b.emit(f"setp.lt.u32 {p_lt}, {a[7]}, {c[7]};")
    b.emit(f"setp.ne.u32 _peq, {a[7]}, {c[7]};")
    b.emit(f"@_peq bra {l_done};")
    for i in range(6, 0, -1):
        b.emit(f"setp.lt.u32 {p_lt}, {a[i]}, {c[i]};")
        b.emit(f"setp.ne.u32 _peq, {a[i]}, {c[i]};")
        b.emit(f"@_peq bra {l_done};")
    b.emit(f"setp.lt.u32 {p_lt}, {a[0]}, {c[0]};")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fe_reduce_512_sm61(b: PtxBuilder, dst: Sequence[str], t: Sequence[str]) -> None:
    """Pascal sm_61 16-bit carry-free XMAD Solinas 512->256 reduction (exact mod p, lazy [0, 2^256-1])."""
    l_done = b.lbl("r61_done")
    b.open_scope()
    b.emit(".reg .u16 _l, _h, _c2s;")
    b.emit(".reg .u32 _a, _b, _lo, _c, _c1, _c2, _w0, _w1, _w2, _cf;")
    b.emit(".reg .pred _pcf;")
    # Pass 1: fused carry-free 977 * t[8..15] + t[0..7]
    b.emit(f"mov.b32      {{_l, _h}}, {t[8]};")
    b.emit("mul.wide.u16 _a, _l, 977;")
    b.emit("shr.u32      _b, _a, 16;")
    b.emit("mad.wide.u16 _b, _h, 977, _b;")
    b.emit("prmt.b32     _lo, _a, _b, 0x5410;")
    b.emit("shr.u32      _c, _b, 16;")
    b.emit(f"add.cc.u32   {dst[0]}, {t[0]}, _lo;")
    for i in range(1, 8):
        b.emit(f"mov.b32      {{_l, _h}}, {t[8 + i]};")
        b.emit("mad.wide.u16 _a, _l, 977, _c;")
        b.emit("shr.u32      _b, _a, 16;")
        b.emit("mad.wide.u16 _b, _h, 977, _b;")
        b.emit("prmt.b32     _lo, _a, _b, 0x5410;")
        b.emit("shr.u32      _c, _b, 16;")
        b.emit(f"addc.cc.u32  {dst[i]}, {t[i]}, _lo;")
    b.emit("addc.u32     _c, _c, 0;")
    # Pass 2: dst[1..7] += t[8..14], _c1 = _c + t15 + cc, _c2 = cc (in {0, 1})
    b.emit(f"add.cc.u32   {dst[1]}, {dst[1]}, {t[8]};")
    for i in range(2, 8):
        b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, {t[7 + i]};")
    b.emit(f"addc.cc.u32  _c1, _c, {t[15]};")
    b.emit("addc.u32     _c2, 0, 0;")
    # Fold (_c2 * 2^32 + _c1) * (2^32 + 977)
    b.emit("mov.b32      {_l, _h}, _c1;")
    b.emit("cvt.u16.u32  _c2s, _c2;")
    b.emit("mul.wide.u16 _a, _l, 977;")
    b.emit("shr.u32      _b, _a, 16;")
    b.emit("mad.wide.u16 _b, _h, 977, _b;")
    b.emit("prmt.b32     _w0, _a, _b, 0x5410;")
    b.emit("shr.u32      _w1, _b, 16;")
    b.emit("mad.wide.u16 _w1, _c2s, 977, _w1;")
    b.emit("add.cc.u32   _w1, _w1, _c1;")
    b.emit("addc.u32     _w2, _c2, 0;")
    b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, _w0;")
    b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, _w1;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _w2;")
    for i in range(3, 8):
        b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, 0;")
    b.emit("addc.u32     _cf, 0, 0;")
    b.emit("setp.eq.u32  _pcf, _cf, 0;")
    b.emit(f"@_pcf bra {l_done};")
    b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, 977;")
    b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, 1;")
    b.emit(f"addc.u32     {dst[2]}, {dst[2]}, 0;")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fe_reduce_512_eo(b: PtxBuilder, dst: Sequence[str], t: Sequence[str]) -> None:
    """22-SASS Even/Odd IMAD.WIDE.U32.X Solinas 512->256 reduction + 5-inst c3 cold gate (sm_70..sm_120).

    Ordered so t[0..7] die before _o0.._o3 are formed -> 18 peak internal GPRs, ZERO 8-inst guard,
    22 hot-path SASS insts, exact over all 2^512 inputs (cold c3 gate fires < 2.3e-7).
    """
    l_done = b.lbl("reo_done")
    b.open_scope()
    b.emit(".reg .u64 _e0,_e1,_e2,_e3, _o0,_o1,_o2,_o3, _p, _f;")
    b.emit(".reg .u32 _ce,_co,_c1,_c2,_w1,_w2,_c3, _c2v,_c3v,_c2k,_cf;")
    b.emit(".reg .u32 _eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3;")
    b.emit(".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3;")
    b.emit(".reg .pred _pc3, _pcf;")
    # Even chain first (retires t[0..7] immediately -> -6 peak GPRs!)
    b.emit(f"mov.b64 _e0, {{{t[0]}, {t[1]}}}; mul.wide.u32 _p, {t[8]},  977; add.cc.u64  _e0, _e0, _p;")
    b.emit(f"mov.b64 _e1, {{{t[2]}, {t[3]}}}; mul.wide.u32 _p, {t[10]}, 977; addc.cc.u64 _e1, _e1, _p;")
    b.emit(f"mov.b64 _e2, {{{t[4]}, {t[5]}}}; mul.wide.u32 _p, {t[12]}, 977; addc.cc.u64 _e2, _e2, _p;")
    b.emit(f"mov.b64 _e3, {{{t[6]}, {t[7]}}}; mul.wide.u32 _p, {t[14]}, 977; addc.cc.u64 _e3, _e3, _p;")
    b.emit("addc.u32 _ce, 0, 0;")
    # Odd chain in place over t[8..15]
    b.emit(f"mov.b64 _o0, {{{t[8]},  {t[9]}}};  mul.wide.u32 _p, {t[9]},  977; add.cc.u64  _o0, _o0, _p;")
    b.emit(f"mov.b64 _o1, {{{t[10]}, {t[11]}}}; mul.wide.u32 _p, {t[11]}, 977; addc.cc.u64 _o1, _o1, _p;")
    b.emit(f"mov.b64 _o2, {{{t[12]}, {t[13]}}}; mul.wide.u32 _p, {t[13]}, 977; addc.cc.u64 _o2, _o2, _p;")
    b.emit(f"mov.b64 _o3, {{{t[14]}, {t[15]}}}; mul.wide.u32 _p, {t[15]}, 977; addc.cc.u64 _o3, _o3, _p;")
    b.emit("addc.u32 _co, 0, 0;")
    b.emit(f"mov.b64 {{{dst[0]}, _eh0}}, _e0; mov.b64 {{_el1, _eh1}}, _e1;")
    b.emit("mov.b64 {_el2, _eh2}, _e2;       mov.b64 {_el3, _eh3}, _e3;")
    b.emit("mov.b64 {_ol0, _oh0}, _o0;       mov.b64 {_ol1, _oh1}, _o1;")
    b.emit("mov.b64 {_ol2, _oh2}, _o2;       mov.b64 {_ol3, _oh3}, _o3;")
    b.emit(f"add.cc.u32  {dst[1]}, _eh0, _ol0;")
    b.emit(f"addc.cc.u32 {dst[2]}, _el1, _oh0;")
    b.emit(f"addc.cc.u32 {dst[3]}, _eh1, _ol1;")
    b.emit(f"addc.cc.u32 {dst[4]}, _el2, _oh1;")
    b.emit(f"addc.cc.u32 {dst[5]}, _eh2, _ol2;")
    b.emit(f"addc.cc.u32 {dst[6]}, _el3, _oh2;")
    b.emit(f"addc.cc.u32 {dst[7]}, _eh3, _ol3;")
    b.emit("addc.cc.u32 _c1, _ce, _oh3;")
    b.emit("addc.u32    _c2, _co, 0;")
    # 5-inst IMAD.WIDE fold of (2^32+977)*_c1 onto {dst0, dst1, dst2} + packed cold gate c3=(c2<<1)|carry2
    b.emit(f"mov.b64      _f,  {{{dst[0]}, {dst[1]}}};")
    b.emit("mul.wide.u32 _p,  _c1, 977;")
    b.emit("add.cc.u64   _f,  _f,  _p;")
    b.emit("addc.u32     _w2, 0,   0;")
    b.emit(f"mov.b64      {{{dst[0]}, _w1}}, _f;")
    b.emit(f"add.cc.u32   {dst[1]}, _w1, _c1;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _w2;")
    b.emit("addc.u32     _c3, _c2, _c2;")
    b.emit("setp.eq.u32  _pc3, _c3, 0;")
    b.emit(f"@_pc3 bra    {l_done};")
    # Cold path (prob < 2.3e-7)
    b.emit("shr.u32      _c2v, _c3, 1;")
    b.emit("and.b32      _c3v, _c3, 1;")
    b.emit("mul.lo.u32   _c2k, _c2v, 977;")
    b.emit(f"add.cc.u32   {dst[1]}, {dst[1]}, _c2k;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _c2v;")
    b.emit(f"addc.cc.u32  {dst[3]}, {dst[3]}, _c3v;")
    for i in range(4, 8):
        b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, 0;")
    b.emit("addc.u32     _cf, 0, 0;")
    b.emit("setp.eq.u32  _pcf, _cf, 0;")
    b.emit(f"@_pcf bra    {l_done};")
    b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, 977;")
    b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, 1;")
    b.emit(f"addc.u32     {dst[2]}, {dst[2]}, 0;")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fe_reduce_512_eo_odd(
    b: PtxBuilder, dst: Sequence[str], t0: str, e: Sequence[str], t15: str
) -> None:
    """Zero-Copy Odd-Aligned 22-SASS Solinas 512->256 directly on {t0, e0..e6={t1..t14}, t15}!

    Operates IN PLACE on _e0.._e2 ({t1,t2},{t3,t4},{t5,t6}) and _e4.._e6 ({t9,t10},{t11,t12},{t13,t14})
    coming out of emit_fe_mul_eo, eliminating 12 wasted IMAD.MOV.U32 register copies per fe_mul!
      Chain A (weights 2^32, 2^96, 2^160, 2^224):
        e0 += 977*t9,  e1 += 977*t11 + cc,  e2 += 977*t13 + cc,  {t7,t15} += 977*t15 + cc -> ca (2^288)
      Chain B (weights 2^0, 2^64, 2^128, 2^192):
        {t0,t8} += 977*t8,  e4 += 977*t10 + cc,  e5 += 977*t12 + cc,  e6 += 977*t14 + cc -> cb (2^256)
    """
    l_done = b.lbl("reoo_done")
    b.open_scope()
    b.emit(".reg .u64 _b0, _a3, _p, _f;")
    b.emit(".reg .u32 _t7,_t8,_t9,_t10,_t11,_t12,_t13,_t14;")
    b.emit(".reg .u32 _ca,_cb,_c1,_c2,_w1,_w2,_c3, _c2v,_c3v,_c2k,_cf;")
    b.emit(".reg .u32 _bh0,_bl1,_bh1,_bl2,_bh2,_bl3,_bh3;")
    b.emit(".reg .u32 _al0,_ah0,_al1,_ah1,_al2,_ah2,_al3,_ah3;")
    b.emit(".reg .pred _pc3, _pcf;")
    # Scalar aliases of upper halves (zero copies: coalesced with e[3..6])
    b.emit(f"mov.b64 {{_t7,  _t8}},  {e[3]};")
    b.emit(f"mov.b64 {{_t9,  _t10}}, {e[4]};")
    b.emit(f"mov.b64 {{_t11, _t12}}, {e[5]};")
    b.emit(f"mov.b64 {{_t13, _t14}}, {e[6]};")
    # Chain A FIRST (reads only _t9,_t11,_t13,t15 -> e[4..6] untouched!)
    b.emit(f"mul.wide.u32 _p, _t9,  977; add.cc.u64  {e[0]}, {e[0]}, _p;")
    b.emit(f"mul.wide.u32 _p, _t11, 977; addc.cc.u64 {e[1]}, {e[1]}, _p;")
    b.emit(f"mul.wide.u32 _p, _t13, 977; addc.cc.u64 {e[2]}, {e[2]}, _p;")
    b.emit(f"mov.b64 _a3, {{_t7, {t15}}};")
    b.emit(f"mul.wide.u32 _p, {t15}, 977; addc.cc.u64 _a3, _a3, _p;")
    b.emit("addc.u32 _ca, 0, 0;")
    # Chain B SECOND (updates _b0 and e[4..6] IN PLACE!)
    b.emit(f"mov.b64 _b0, {{{t0}, _t8}};")
    b.emit("mul.wide.u32 _p, _t8,  977; add.cc.u64  _b0, _b0, _p;")
    b.emit(f"mul.wide.u32 _p, _t10, 977; addc.cc.u64 {e[4]}, {e[4]}, _p;")
    b.emit(f"mul.wide.u32 _p, _t12, 977; addc.cc.u64 {e[5]}, {e[5]}, _p;")
    b.emit(f"mul.wide.u32 _p, _t14, 977; addc.cc.u64 {e[6]}, {e[6]}, _p;")
    b.emit("addc.u32 _cb, 0, 0;")
    # Merge Chain B (2^0, 2^64, 2^128, 2^192) + Chain A (2^32, 2^96, 2^160, 2^224)
    b.emit(f"mov.b64 {{{dst[0]}, _bh0}}, _b0; mov.b64 {{_bl1, _bh1}}, {e[4]};")
    b.emit(f"mov.b64 {{_bl2, _bh2}}, {e[5]};  mov.b64 {{_bl3, _bh3}}, {e[6]};")
    b.emit(f"mov.b64 {{_al0, _ah0}}, {e[0]};  mov.b64 {{_al1, _ah1}}, {e[1]};")
    b.emit(f"mov.b64 {{_al2, _ah2}}, {e[2]};  mov.b64 {{_al3, _ah3}}, _a3;")
    b.emit(f"add.cc.u32  {dst[1]}, _bh0, _al0;")
    b.emit(f"addc.cc.u32 {dst[2]}, _bl1, _ah0;")
    b.emit(f"addc.cc.u32 {dst[3]}, _bh1, _al1;")
    b.emit(f"addc.cc.u32 {dst[4]}, _bl2, _ah1;")
    b.emit(f"addc.cc.u32 {dst[5]}, _bh2, _al2;")
    b.emit(f"addc.cc.u32 {dst[6]}, _bl3, _ah2;")
    b.emit(f"addc.cc.u32 {dst[7]}, _bh3, _al3;")
    b.emit("addc.cc.u32 _c1, _cb, _ah3;")
    b.emit("addc.u32    _c2, _ca, 0;")
    # 5-inst IMAD.WIDE fold of (2^32+977)*_c1 onto {dst0, dst1, dst2} + packed cold gate c3=(c2<<1)|carry2
    b.emit(f"mov.b64      _f,  {{{dst[0]}, {dst[1]}}};")
    b.emit("mul.wide.u32 _p,  _c1, 977;")
    b.emit("add.cc.u64   _f,  _f,  _p;")
    b.emit("addc.u32     _w2, 0,   0;")
    b.emit(f"mov.b64      {{{dst[0]}, _w1}}, _f;")
    b.emit(f"add.cc.u32   {dst[1]}, _w1, _c1;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _w2;")
    b.emit("addc.u32     _c3, _c2, _c2;")
    b.emit("setp.eq.u32  _pc3, _c3, 0;")
    b.emit(f"@_pc3 bra    {l_done};")
    # Cold path (prob < 2.3e-7)
    b.emit("shr.u32      _c2v, _c3, 1;")
    b.emit("and.b32      _c3v, _c3, 1;")
    b.emit("mul.lo.u32   _c2k, _c2v, 977;")
    b.emit(f"add.cc.u32   {dst[1]}, {dst[1]}, _c2k;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _c2v;")
    b.emit(f"addc.cc.u32  {dst[3]}, {dst[3]}, _c3v;")
    for i in range(4, 8):
        b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, 0;")
    b.emit("addc.u32     _cf, 0, 0;")
    b.emit("setp.eq.u32  _pcf, _cf, 0;")
    b.emit(f"@_pcf bra    {l_done};")
    b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, 977;")
    b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, 1;")
    b.emit(f"addc.u32     {dst[2]}, {dst[2]}, 0;")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fe_reduce_512_sm70plus(b: PtxBuilder, dst: Sequence[str], t: Sequence[str]) -> None:
    if b.solinas_mode == "paired":
        emit_fe_reduce_512_paired(b, dst, t)
    else:
        emit_fe_reduce_512_eo(b, dst, t)


def emit_fe_reduce_512_paired(b: PtxBuilder, dst: Sequence[str], t: Sequence[str]) -> None:
    """Paired {l_i, h_i} 1-pass mad.wide.u32 Solinas 512->256 reduction (sm_70..sm_120).

    Algebraic proof:
      For each i in 0..7, D_i = {t_i, t_{i+8}} + 977 * t_{i+8} = t_i + (2^32 + 977) * t_{i+8}.
      When max(t_8..t_15) < 0xFFFFFC2E (= 2^32 - 978):
        D_i <= (2^32 - 1) + (2^32 + 977) * (2^32 - 979) = 2^64 - 2^32 - 956484 < 2^64
        => ZERO 64-bit overflow AND h_i = floor(D_i / 2^32) <= 2^32 - 2.
      Then 8 independent mad.wide.u32 compute {l_i, h_i}, a single 8-limb add chain produces
      r0..r7 and c1 = h_7 + carry_7 <= 2^32 - 1 (c2 == 0 guaranteed!), followed by 1 wide fold.
      When max(t_8..t_15) >= 0xFFFFFC2E (prob < 1.82e-6), exact 65-bit 2-chain slow path runs.
    """
    l_slow = b.lbl("red_slow")
    l_fold_cold = b.lbl("red_fcold")
    l_done = b.lbl("red_done")
    b.open_scope()
    b.emit(".reg .pred _pslow, _pcold, _pcf;")
    b.emit(".reg .u64 _d0,_d1,_d2,_d3,_d4,_d5,_d6,_d7, _f, _p;")
    b.emit(".reg .u32 _l0,_h0,_l1,_h1,_l2,_h2,_l3,_h3,_l4,_h4,_l5,_h5,_l6,_h6,_l7,_h7;")
    b.emit(".reg .u32 _c1, _c2, _w1, _w2, _ccold, _cf;")
    # Fast-path overflow guard (0 extra GPRs via predicate-OR chain, prob slow < 1.82e-6)
    b.emit(f"setp.ge.u32    _pslow, {t[8]},  0xfffffc2e;")
    for i in range(9, 16):
        b.emit(f"setp.ge.or.u32 _pslow, {t[i]}, 0xfffffc2e, _pslow;")
    b.emit(f"@_pslow bra {l_slow};")

    # Fast path: 8 independent mad.wide.u32 fused per limb (t[i], t[i+8] die immediately -> 16 peak GPRs!)
    for i in range(8):
        b.emit(f"mov.b64      _d{i}, {{{t[i]}, {t[i + 8]}}};")
        b.emit(f"mad.wide.u32 _d{i}, {t[i + 8]}, 977, _d{i};")
        b.emit(f"mov.b64      {{_l{i}, _h{i}}}, _d{i};")

    # Single 7-add + carry-out chain (c2 == 0 guaranteed since h7 <= 0xFFFFFFFE!)
    b.emit(f"mov.u32     {dst[0]}, _l0;")
    b.emit(f"add.cc.u32  {dst[1]}, _l1, _h0;")
    for i in range(2, 8):
        b.emit(f"addc.cc.u32 {dst[i]}, _l{i}, _h{i - 1};")
    b.emit("addc.u32    _c1, _h7, 0;")

    # 5-inst IMAD.WIDE fold of c1 * (2^32 + 977) onto {dst[0..2]}
    b.emit(f"mov.b64      _f, {{{dst[0]}, {dst[1]}}};")
    b.emit("mul.wide.u32 _p, _c1, 977;")
    b.emit("add.cc.u64   _f, _f, _p;")
    b.emit("addc.u32     _w2, 0, 0;")
    b.emit(f"mov.b64      {{{dst[0]}, _w1}}, _f;")
    b.emit(f"add.cc.u32   {dst[1]}, _w1, _c1;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _w2;")
    b.emit("addc.u32     _ccold, 0, 0;")
    b.emit("setp.ne.u32  _pcold, _ccold, 0;")
    b.emit(f"@_pcold bra  {l_fold_cold};")
    b.emit(f"bra          {l_done};")

    # Fast-path cold carry ripple out of dst[2] (prob < 2^-31)
    b.emit(f"{l_fold_cold}:")
    b.emit(f"add.cc.u32   {dst[3]}, {dst[3]}, 1;")
    for i in range(4, 8):
        b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, 0;")
    b.emit("addc.u32     _cf, 0, 0;")
    b.emit("setp.eq.u32  _pcf, _cf, 0;")
    b.emit(f"@_pcf bra    {l_done};")
    b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, 977;")
    b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, 1;")
    b.emit(f"addc.u32     {dst[2]}, {dst[2]}, 0;")
    b.emit(f"bra          {l_done};")

    # Exact 65-bit slow path (prob < 1.82e-6): 2-chain exact reduction over all 2^512 inputs
    # Ordered so t0..t7 die before _d4.._d7 are formed -> 18 peak GPRs (down from 26!)
    b.emit(f"{l_slow}:")
    b.emit(".reg .u32 _ce, _co, _c2_977;")
    b.emit(f"mov.b64 _d0, {{{t[0]}, {t[1]}}}; mul.wide.u32 _p, {t[8]},  977; add.cc.u64  _d0, _d0, _p;")
    b.emit(f"mov.b64 _d1, {{{t[2]}, {t[3]}}}; mul.wide.u32 _p, {t[10]}, 977; addc.cc.u64 _d1, _d1, _p;")
    b.emit(f"mov.b64 _d2, {{{t[4]}, {t[5]}}}; mul.wide.u32 _p, {t[12]}, 977; addc.cc.u64 _d2, _d2, _p;")
    b.emit(f"mov.b64 _d3, {{{t[6]}, {t[7]}}}; mul.wide.u32 _p, {t[14]}, 977; addc.cc.u64 _d3, _d3, _p;")
    b.emit("addc.u32     _ce, 0, 0;")
    b.emit(f"mov.b64 _d4, {{{t[8]},  {t[9]}}};  mul.wide.u32 _p, {t[9]},  977; add.cc.u64  _d4, _d4, _p;")
    b.emit(f"mov.b64 _d5, {{{t[10]}, {t[11]}}}; mul.wide.u32 _p, {t[11]}, 977; addc.cc.u64 _d5, _d5, _p;")
    b.emit(f"mov.b64 _d6, {{{t[12]}, {t[13]}}}; mul.wide.u32 _p, {t[13]}, 977; addc.cc.u64 _d6, _d6, _p;")
    b.emit(f"mov.b64 _d7, {{{t[14]}, {t[15]}}}; mul.wide.u32 _p, {t[15]}, 977; addc.cc.u64 _d7, _d7, _p;")
    b.emit("addc.u32     _co, 0, 0;")
    b.emit(f"mov.b64 {{{dst[0]}, _h0}}, _d0; mov.b64 {{_l1, _h1}}, _d1;")
    b.emit("mov.b64 {_l2, _h2}, _d2; mov.b64 {_l3, _h3}, _d3;")
    b.emit("mov.b64 {_l4, _h4}, _d4; mov.b64 {_l5, _h5}, _d5;")
    b.emit("mov.b64 {_l6, _h6}, _d6; mov.b64 {_l7, _h7}, _d7;")
    b.emit(f"add.cc.u32  {dst[1]}, _h0, _l4;")
    b.emit(f"addc.cc.u32 {dst[2]}, _l1, _h4;")
    b.emit(f"addc.cc.u32 {dst[3]}, _h1, _l5;")
    b.emit(f"addc.cc.u32 {dst[4]}, _l2, _h5;")
    b.emit(f"addc.cc.u32 {dst[5]}, _h2, _l6;")
    b.emit(f"addc.cc.u32 {dst[6]}, _l3, _h6;")
    b.emit(f"addc.cc.u32 {dst[7]}, _h3, _l7;")
    b.emit("addc.cc.u32 _c1, _ce, _h7;")
    b.emit("addc.u32    _c2, _co, 0;")
    # Exact fold of (_c2*2^32 + _c1) * (2^32 + 977)
    b.emit(f"mov.b64      _f, {{{dst[0]}, {dst[1]}}};")
    b.emit("mul.wide.u32 _p, _c1, 977;")
    b.emit("add.cc.u64   _f, _f, _p;")
    b.emit("addc.u32     _w2, _c2, 0;")
    b.emit(f"mov.b64      {{{dst[0]}, _w1}}, _f;")
    b.emit("mad.lo.u32   _c2_977, _c2, 977, _c1;")
    b.emit(f"add.cc.u32   {dst[1]}, _w1, _c2_977;")
    b.emit(f"addc.cc.u32  {dst[2]}, {dst[2]}, _w2;")
    for i in range(3, 8):
        b.emit(f"addc.cc.u32  {dst[i]}, {dst[i]}, 0;")
    b.emit("addc.u32     _cf, 0, 0;")
    b.emit("setp.eq.u32  _pcf, _cf, 0;")
    b.emit(f"@_pcf bra    {l_done};")
    b.emit(f"add.cc.u32   {dst[0]}, {dst[0]}, 977;")
    b.emit(f"addc.cc.u32  {dst[1]}, {dst[1]}, 1;")
    b.emit(f"addc.u32     {dst[2]}, {dst[2]}, 0;")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_mul128_row_sm61(
    b: PtxBuilder,
    p: Sequence[str],
    a: Sequence[str],
    c: Sequence[str],
) -> None:
    """Pascal sm_61 35-inst 4x4 row-wise 128x128->256 product (16 muls, native XMAD)."""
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


def emit_abs_diff128(
    b: PtxBuilder,
    d: Sequence[str],
    br: str,
    xh: Sequence[str],
    xl: Sequence[str],
) -> None:
    b.open_scope()
    b.emit(".reg .u32 _cf;")
    b.emit(f"sub.cc.u32  {d[0]}, {xh[0]}, {xl[0]};")
    b.emit(f"subc.cc.u32 {d[1]}, {xh[1]}, {xl[1]};")
    b.emit(f"subc.cc.u32 {d[2]}, {xh[2]}, {xl[2]};")
    b.emit(f"subc.cc.u32 {d[3]}, {xh[3]}, {xl[3]};")
    b.emit(f"subc.u32    {br}, 0, 0;")
    for i in range(4):
        b.emit(f"xor.b32     {d[i]}, {d[i]}, {br};")
    b.emit(f"add.cc.u32  _cf, {br}, 1;")
    b.emit(f"addc.cc.u32 {d[0]}, {d[0]}, 0;")
    b.emit(f"addc.cc.u32 {d[1]}, {d[1]}, 0;")
    b.emit(f"addc.cc.u32 {d[2]}, {d[2]}, 0;")
    b.emit(f"addc.u32    {d[3]}, {d[3]}, 0;")
    b.close_scope()


def emit_fe_mul_sm61(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """Inlined Pascal sm_61 Unsigned Subtractive Karatsuba fe_mul (3x mul128_row_sm61 + XMAD Solinas)."""
    b.open_scope()
    b.emit(".reg .u32 _inv;")
    b.emit(".reg .u32 _p0,_p1,_p2,_p3,_p4,_p5,_p6,_p7;")
    b.emit(".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_t8,_t9,_t10,_t11,_t12,_t13,_t14,_t15;")
    b.open_scope()
    b.emit(".reg .u32 _da0,_da1,_da2,_da3,_bra, _db0,_db1,_db2,_db3,_brb;")
    emit_abs_diff128(b, ["_da0", "_da1", "_da2", "_da3"], "_bra", a[4:8], a[0:4])
    emit_abs_diff128(b, ["_db0", "_db1", "_db2", "_db3"], "_brb", c[4:8], c[0:4])
    b.emit("xor.b32 _inv, _bra, _brb;")
    b.emit("not.b32 _inv, _inv;")
    emit_mul128_row_sm61(b, [f"_p{i}" for i in range(8)], ["_da0", "_da1", "_da2", "_da3"], ["_db0", "_db1", "_db2", "_db3"])
    b.close_scope()
    emit_mul128_row_sm61(b, [f"_t{i}" for i in range(8)], a[0:4], c[0:4])
    emit_mul128_row_sm61(b, [f"_t{i}" for i in range(8, 16)], a[4:8], c[4:8])
    # In-place Subtractive Karatsuba combine (overwrites _p0.._p7 -> saves 9 peak GPRs!)
    b.open_scope()
    b.emit(".reg .u32 _s8, _cf;")
    for i in range(8):
        b.emit(f"xor.b32     _p{i}, _p{i}, _inv;")
    b.emit("add.cc.u32  _cf, _inv, 1;")
    for i in range(8):
        b.emit(f"addc.cc.u32 _p{i}, _p{i}, _t{i};")
    b.emit("addc.u32    _s8, _inv, 0;")
    b.emit("add.cc.u32  _p0, _p0, _t8;")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _p{i}, _p{i}, _t{i + 8};")
    b.emit("addc.u32    _s8, _s8, 0;")
    b.emit("add.cc.u32  _t4, _t4, _p0;")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _t{4 + i}, _t{4 + i}, _p{i};")
    b.emit("addc.cc.u32 _t12, _t12, _s8;")
    b.emit("addc.cc.u32 _t13, _t13, 0;")
    b.emit("addc.cc.u32 _t14, _t14, 0;")
    b.emit("addc.u32    _t15, _t15, 0;")
    b.close_scope()
    emit_fe_reduce_512_sm61(b, dst, [f"_t{i}" for i in range(16)])
    b.close_scope()


def emit_sqr128_sm61(b: PtxBuilder, u: Sequence[str], a: Sequence[str]) -> None:
    """Pascal sm_61 10-mul 128-bit squaring -> 256-bit."""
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


def emit_fe_sqr_sm61(b: PtxBuilder, dst: Sequence[str], a: Sequence[str]) -> None:
    """Inlined Pascal sm_61 30-mul Subtractive Karatsuba squaring + XMAD Solinas (in-place combine)."""
    b.open_scope()
    b.emit(".reg .u32 _p0,_p1,_p2,_p3,_p4,_p5,_p6,_p7;")
    b.emit(".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_t8,_t9,_t10,_t11,_t12,_t13,_t14,_t15;")
    b.emit(".reg .u32 _m8;")
    b.open_scope()
    b.emit(".reg .u32 _d0,_d1,_d2,_d3,_br;")
    emit_abs_diff128(b, ["_d0", "_d1", "_d2", "_d3"], "_br", a[4:8], a[0:4])
    emit_sqr128_sm61(b, [f"_p{i}" for i in range(8)], ["_d0", "_d1", "_d2", "_d3"])
    b.close_scope()
    emit_sqr128_sm61(b, [f"_t{i}" for i in range(8)], a[0:4])
    emit_sqr128_sm61(b, [f"_t{i}" for i in range(8, 16)], a[4:8])
    b.emit("sub.cc.u32  _p0, _t0, _p0;")
    for i in range(1, 8):
        b.emit(f"subc.cc.u32 _p{i}, _t{i}, _p{i};")
    b.emit("subc.u32    _m8, 0, 0;")
    b.emit("add.cc.u32  _p0, _p0, _t8;")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _p{i}, _p{i}, _t{i + 8};")
    b.emit("addc.u32    _m8, _m8, 0;")
    b.emit("add.cc.u32  _t4, _t4, _p0;")
    for i in range(1, 8):
        b.emit(f"addc.cc.u32 _t{4 + i}, _t{4 + i}, _p{i};")
    b.emit("addc.cc.u32 _t12, _t12, _m8;")
    b.emit("addc.cc.u32 _t13, _t13, 0;")
    b.emit("addc.cc.u32 _t14, _t14, 0;")
    b.emit("addc.u32    _t15, _t15, 0;")
    emit_fe_reduce_512_sm61(b, dst, [f"_t{i}" for i in range(16)])
    b.close_scope()


def emit_fe_mul_eo(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """sm_70..sm_120 In-Place Shifted-Pair Even/Odd IMAD.WIDE.U32.X fe_mul + Paired Solinas.

    Uses ONLY 19 internal GPRs (down from 33!) and eliminates the 15-limb E+O merge:
      1. Accumulate Even-sum rows into _e0.._e7 (weights 2^(64k)) -> unpack to _t0.._t15.
      2. Re-pair _t1.._t14 shifted by 32 bits into _e0.._e6 (weights 2^(32*(2k+1))).
      3. Accumulate Odd-sum rows directly into _e0.._e6, carrying row-pair overflows (<=2)
         into _oc and folding _oc into a[2,4,6]*c[7] + _oc via single IMAD.WIDE (provably <2^64).
    """
    b.open_scope()
    b.emit(".reg .u64 _e0,_e1,_e2,_e3,_e4,_e5,_e6,_e7, _p;")
    b.emit(".reg .u32 _oc, _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_t8,_t9,_t10,_t11,_t12,_t13,_t14,_t15;")

    def m0(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 {d}, {x}, {y};")

    def macc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; add.cc.u64  {d}, {d}, _p;")

    def maccc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.cc.u64 {d}, {d}, _p;")

    def macend(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, {d}, _p;")

    def mcinit(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, _p, 0;")

    def maccc_oc(d: str, x: str, y: str) -> None:
        b.emit(f"cvt.u64.u32 _p, _oc; mad.wide.u32 _p, {x}, {y}, _p; addc.cc.u64 {d}, {d}, _p;")

    # Even-sum rows: A_even*B_even + A_odd*B_odd -> _e0.._e7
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
    macc("_e4", a[7], c[1]); maccc("_e5", a[7], c[3]); maccc("_e6", a[7], c[5]); b.emit("addc.u64 _e7, _e7, 0;")

    # Unpack _e0.._e7 -> _t0.._t15 and re-pair shifted by 32 bits into _e0.._e6 (_e7 dead!)
    for i in range(8):
        b.emit(f"mov.b64 {{_t{2 * i}, _t{2 * i + 1}}}, _e{i};")
    for i in range(7):
        b.emit(f"mov.b64 _e{i}, {{_t{2 * i + 1}, _t{2 * i + 2}}};")

    # Odd-sum rows accumulated IN PLACE into _e0.._e6 + _t15
    macc("_e0", a[0], c[1]); maccc("_e1", a[0], c[3]); maccc("_e2", a[0], c[5]); maccc("_e3", a[0], c[7]); b.emit("addc.u32 _oc, 0, 0;")
    macc("_e0", a[1], c[0]); maccc("_e1", a[1], c[2]); maccc("_e2", a[1], c[4]); maccc("_e3", a[1], c[6]); b.emit("addc.u32 _oc, _oc, 0;")
    macc("_e1", a[2], c[1]); maccc("_e2", a[2], c[3]); maccc("_e3", a[2], c[5]); maccc_oc("_e4", a[2], c[7]); b.emit("addc.u32 _oc, 0, 0;")
    macc("_e1", a[3], c[0]); maccc("_e2", a[3], c[2]); maccc("_e3", a[3], c[4]); maccc("_e4", a[3], c[6]); b.emit("addc.u32 _oc, _oc, 0;")
    macc("_e2", a[4], c[1]); maccc("_e3", a[4], c[3]); maccc("_e4", a[4], c[5]); maccc_oc("_e5", a[4], c[7]); b.emit("addc.u32 _oc, 0, 0;")
    macc("_e2", a[5], c[0]); maccc("_e3", a[5], c[2]); maccc("_e4", a[5], c[4]); maccc("_e5", a[5], c[6]); b.emit("addc.u32 _oc, _oc, 0;")
    macc("_e3", a[6], c[1]); maccc("_e4", a[6], c[3]); maccc("_e5", a[6], c[5]); maccc_oc("_e6", a[6], c[7]); b.emit("addc.u32 _t15, _t15, 0;")
    macc("_e3", a[7], c[0]); maccc("_e4", a[7], c[2]); maccc("_e5", a[7], c[4]); maccc("_e6", a[7], c[6]); b.emit("addc.u32 _t15, _t15, 0;")

    if b.solinas_mode == "eo":
        emit_fe_reduce_512_eo_odd(b, dst, "_t0", [f"_e{i}" for i in range(7)], "_t15")
    else:
        for i in range(7):
            b.emit(f"mov.b64 {{_t{2 * i + 1}, _t{2 * i + 2}}}, _e{i};")
        emit_fe_reduce_512_sm70plus(b, dst, [f"_t{i}" for i in range(16)])
    b.close_scope()


def emit_fe_sqr_eo(b: PtxBuilder, dst: Sequence[str], a: Sequence[str]) -> None:
    """sm_70..sm_120 In-Place Shifted-Pair 36-mul IMAD.WIDE.U32.X squaring + Paired Solinas (18 GPRs!)."""
    b.open_scope()
    b.emit(".reg .u64 _e0,_e1,_e2,_e3,_e4,_e5,_e6, _p;")
    b.emit(".reg .u32 _oc, _dh0, _u0,_u1,_u2,_u3,_u4,_u5,_u6,_u7,_u8,_u9,_u10,_u11,_u12,_u13,_u14,_u15;")

    def m0(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 {d}, {x}, {y};")

    def macc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; add.cc.u64  {d}, {d}, _p;")

    def maccc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.cc.u64 {d}, {d}, _p;")

    def macend(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, {d}, _p;")

    def mcinit(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, _p, 0;")

    def maccc_oc(d: str, x: str, y: str) -> None:
        b.emit(f"cvt.u64.u32 _p, _oc; mad.wide.u32 _p, {x}, {y}, _p; addc.cc.u64 {d}, {d}, _p;")

    # Even-sum upper-tri rows (12 wide muls -> _e1.._e6 covering limbs 2..13)
    m0("_e1", a[0], a[2]); m0("_e2", a[0], a[4]); m0("_e3", a[0], a[6])
    macc("_e2", a[1], a[3]); maccc("_e3", a[1], a[5]); mcinit("_e4", a[1], a[7])
    macc("_e3", a[2], a[4]); maccc("_e4", a[2], a[6]); b.emit("addc.u64 _e5, 0, 0;")
    macc("_e4", a[3], a[5]); macend("_e5", a[3], a[7])
    macc("_e5", a[4], a[6]); mcinit("_e6", a[5], a[7])

    # Unpack _e1.._e6 -> _u2.._u13 and re-pair shifted by 32 bits into _e0.._e6
    for i in range(1, 7):
        b.emit(f"mov.b64 {{_u{2 * i}, _u{2 * i + 1}}}, _e{i};")
    b.emit("mov.b64 _e0, {0, _u2};")
    for i in range(1, 6):
        b.emit(f"mov.b64 _e{i}, {{_u{2 * i + 1}, _u{2 * i + 2}}};")
    b.emit("mov.b64 _e6, {_u13, 0};")

    # Odd-sum upper-tri rows (16 wide muls) accumulated IN PLACE into _e0.._e6
    macc("_e0", a[0], a[1]); maccc("_e1", a[0], a[3]); maccc("_e2", a[0], a[5]); maccc("_e3", a[0], a[7]); b.emit("addc.u32 _oc, 0, 0;")
    macc("_e1", a[1], a[2]); maccc("_e2", a[1], a[4]); maccc("_e3", a[1], a[6]); b.emit("addc.u32 _oc, _oc, 0;")
    macc("_e2", a[2], a[3]); maccc("_e3", a[2], a[5]); maccc_oc("_e4", a[2], a[7]); b.emit("addc.u32 _oc, 0, 0;")
    macc("_e3", a[3], a[4]); maccc("_e4", a[3], a[6]); b.emit("addc.u32 _oc, _oc, 0;")
    macc("_e4", a[4], a[5]); maccc_oc("_e5", a[4], a[7]); b.emit("addc.u32 _oc, 0, 0;")
    macc("_e5", a[5], a[6]); b.emit("addc.u32 _oc, _oc, 0;")
    b.emit(f"cvt.u64.u32 _p, _oc; mad.wide.u32 _p, {a[6]}, {a[7]}, _p; add.u64 _e6, _e6, _p;")

    # Unpack _e0.._e6 -> _u1.._u14 and double in place -> _u1.._u15
    for i in range(7):
        b.emit(f"mov.b64 {{_u{2 * i + 1}, _u{2 * i + 2}}}, _e{i};")
    b.emit("add.cc.u32  _u1, _u1, _u1;")
    for i in range(2, 15):
        b.emit(f"addc.cc.u32 _u{i}, _u{i}, _u{i};")
    b.emit("addc.u32    _u15, 0, 0;")

    # Fused 8 diagonal wide squares via IMAD.WIDE.U32.X
    for i in range(7):
        b.emit(f"mov.b64 _e{i}, {{_u{2 * i + 2}, _u{2 * i + 3}}};")
    b.emit(f"mul.wide.u32 _p, {a[0]}, {a[0]};")
    b.emit("mov.b64 {_u0, _dh0}, _p;")
    b.emit("add.cc.u32 _u1, _u1, _dh0;")
    for i in range(1, 7):
        maccc(f"_e{i - 1}", a[i], a[i])
    macend("_e6", a[7], a[7])
    for i in range(7):
        b.emit(f"mov.b64 {{_u{2 * i + 2}, _u{2 * i + 3}}}, _e{i};")

    emit_fe_reduce_512_sm70plus(b, dst, [f"_u{i}" for i in range(16)])
    b.close_scope()


def emit_fe_mul_eo_2arr(b: PtxBuilder, dst: Sequence[str], a: Sequence[str], c: Sequence[str]) -> None:
    """sm_70..sm_120 Zero-Shift 2-Array Even/Odd IMAD.WIDE.U32.X fe_mul + 22-SASS Solinas (0 IMAD.MOV!)."""
    b.open_scope()
    b.emit(".reg .u64 _e0,_e1,_e2,_e3,_e4,_e5,_e6,_e7, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;")
    b.emit(".reg .u32 _o15, _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_t8,_t9,_t10,_t11,_t12,_t13,_t14,_t15;")
    b.emit(".reg .u32 _el0,_eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6,_el7,_eh7;")
    b.emit(".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;")

    def m0(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 {d}, {x}, {y};")

    def macc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; add.cc.u64  {d}, {d}, _p;")

    def maccc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.cc.u64 {d}, {d}, _p;")

    def macend(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, {d}, _p;")

    def mcinit(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, _p, 0;")

    # Even-sum rows: A_even*B_even + A_odd*B_odd -> _e0.._e7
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
    macc("_e4", a[7], c[1]); maccc("_e5", a[7], c[3]); maccc("_e6", a[7], c[5]); b.emit("addc.u64 _e7, _e7, 0;")

    # Odd-sum rows: A_even*B_odd + A_odd*B_even -> _o0.._o6, _o15 (0 pair shifts!)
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

    # Single 15-limb merge -> _t0.._t15 (already even-aligned for 22-SASS Solinas!)
    for i in range(8):
        b.emit(f"mov.b64 {{_el{i}, _eh{i}}}, _e{i};")
    for i in range(7):
        b.emit(f"mov.b64 {{_ol{i}, _oh{i}}}, _o{i};")
    b.emit("mov.u32     _t0,  _el0;")
    b.emit("add.cc.u32  _t1,  _eh0, _ol0;")
    for i in range(1, 7):
        b.emit(f"addc.cc.u32 _t{2 * i},     _el{i}, _oh{i - 1};")
        b.emit(f"addc.cc.u32 _t{2 * i + 1}, _eh{i}, _ol{i};")
    b.emit("addc.cc.u32 _t14, _el7, _oh6;")
    b.emit("addc.u32    _t15, _eh7, _o15;")

    emit_fe_reduce_512_sm70plus(b, dst, [f"_t{i}" for i in range(16)])
    b.close_scope()


def emit_fe_sqr_eo_2arr(b: PtxBuilder, dst: Sequence[str], a: Sequence[str]) -> None:
    """sm_70..sm_120 Zero-Shift 2-Array 36-mul IMAD.WIDE.U32.X squaring + 22-SASS Solinas (0 IMAD.MOV!)."""
    b.open_scope()
    b.emit(".reg .u64 _e1,_e2,_e3,_e4,_e5,_e6, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _d, _p;")
    b.emit(".reg .u32 _dh0, _u0,_u1,_u2,_u3,_u4,_u5,_u6,_u7,_u8,_u9,_u10,_u11,_u12,_u13,_u14,_u15;")
    b.emit(".reg .u32 _el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6;")
    b.emit(".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;")

    def m0(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 {d}, {x}, {y};")

    def macc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; add.cc.u64  {d}, {d}, _p;")

    def maccc(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.cc.u64 {d}, {d}, _p;")

    def macend(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, {d}, _p;")

    def mcinit(d: str, x: str, y: str) -> None:
        b.emit(f"mul.wide.u32 _p, {x}, {y}; addc.u64    {d}, _p, 0;")

    # Even upper-tri (12 wide muls -> _e1.._e6 covering limbs 2..13)
    m0("_e1", a[0], a[2]); m0("_e2", a[0], a[4]); m0("_e3", a[0], a[6])
    macc("_e2", a[1], a[3]); maccc("_e3", a[1], a[5]); mcinit("_e4", a[1], a[7])
    macc("_e3", a[2], a[4]); maccc("_e4", a[2], a[6]); b.emit("addc.u64 _e5, 0, 0;")
    macc("_e4", a[3], a[5]); macend("_e5", a[3], a[7])
    macc("_e5", a[4], a[6]); mcinit("_e6", a[5], a[7])

    # Odd upper-tri (16 wide muls -> _o0.._o6 covering limbs 1..14, zero pair shifts!)
    m0("_o0", a[0], a[1]); m0("_o1", a[0], a[3]); m0("_o2", a[0], a[5]); m0("_o3", a[0], a[7])
    macc("_o1", a[1], a[2]); maccc("_o2", a[1], a[4]); maccc("_o3", a[1], a[6]); b.emit("addc.u64 _o4, 0, 0;")
    macc("_o2", a[2], a[3]); maccc("_o3", a[2], a[5]); maccc("_o4", a[2], a[7]); b.emit("addc.u64 _o5, 0, 0;")
    macc("_o3", a[3], a[4]); maccc("_o4", a[3], a[6]); b.emit("addc.u64 _o5, _o5, 0;")
    macc("_o4", a[4], a[5]); maccc("_o5", a[4], a[7]); b.emit("addc.u64 _o6, 0, 0;")
    macc("_o5", a[5], a[6]); b.emit("addc.u64 _o6, _o6, 0;")
    b.emit(f"mul.wide.u32 _p, {a[6]}, {a[7]}; add.u64 _o6, _o6, _p;")

    # Single 13-limb merge -> _u1.._u14
    for i in range(1, 7):
        b.emit(f"mov.b64 {{_el{i}, _eh{i}}}, _e{i};")
    for i in range(7):
        b.emit(f"mov.b64 {{_ol{i}, _oh{i}}}, _o{i};")
    b.emit("mov.u32     _u1,  _ol0;")
    b.emit("add.cc.u32  _u2,  _el1, _oh0;")
    b.emit("addc.cc.u32 _u3,  _eh1, _ol1;")
    for i in range(2, 7):
        b.emit(f"addc.cc.u32 _u{2 * i},     _el{i}, _oh{i - 1};")
        b.emit(f"addc.cc.u32 _u{2 * i + 1}, _eh{i}, _ol{i};")
    b.emit("addc.u32    _u14, _oh6, 0;")

    # Double _u1.._u14 -> _u1.._u15
    b.emit("add.cc.u32  _u1, _u1, _u1;")
    for i in range(2, 15):
        b.emit(f"addc.cc.u32 _u{i}, _u{i}, _u{i};")
    b.emit("addc.u32    _u15, 0, 0;")

    # Fused 8 diagonal wide squares in even-aligned pairs {_u0,_u1}..{_u14,_u15}
    b.emit(f"mul.wide.u32 _p, {a[0]}, {a[0]};")
    b.emit("mov.b64 {_u0, _dh0}, _p;")
    b.emit("add.cc.u32 _u1, _u1, _dh0;")
    for i in range(1, 7):
        b.emit(f"mov.b64 _d, {{_u{2 * i}, _u{2 * i + 1}}}; mul.wide.u32 _p, {a[i]}, {a[i]}; addc.cc.u64 _d, _d, _p; mov.b64 {{_u{2 * i}, _u{2 * i + 1}}}, _d;")
    b.emit(f"mov.b64 _d, {{_u14, _u15}}; mul.wide.u32 _p, {a[7]}, {a[7]}; addc.u64 _d, _d, _p; mov.b64 {{_u14, _u15}}, _d;")

    emit_fe_reduce_512_sm70plus(b, dst, [f"_u{i}" for i in range(16)])
    b.close_scope()


def emit_fn_fe_mul_wrapper(
    b: PtxBuilder,
    fn_name: str,
    mul_emitter: Callable[[PtxBuilder, Sequence[str], Sequence[str], Sequence[str]], None],
) -> None:
    """Shared module-local fe_mul .func ABI wrapper."""
    b.emit(
        f".func (.param .align 16 .b8 pret[32]) {fn_name}("
        ".param .u32 pa0, .param .u32 pa1, .param .u32 pa2, .param .u32 pa3, "
        ".param .u32 pa4, .param .u32 pa5, .param .u32 pa6, .param .u32 pa7, "
        ".param .u32 pb0, .param .u32 pb1, .param .u32 pb2, .param .u32 pb3, "
        ".param .u32 pb4, .param .u32 pb5, .param .u32 pb6, .param .u32 pb7)"
    )
    b.open_scope()
    a = decl_fe(b, "fa_")
    c = decl_fe(b, "fb_")
    r = decl_fe(b, "fr_")
    for i in range(8):
        b.emit(f"ld.param.u32 {a[i]}, [pa{i}];")
    for i in range(8):
        b.emit(f"ld.param.u32 {c[i]}, [pb{i}];")
    mul_emitter(b, r, a, c)
    b.emit(f"st.param.v4.u32 [pret+0],  {{{r[0]},{r[1]},{r[2]},{r[3]}}};")
    b.emit(f"st.param.v4.u32 [pret+16], {{{r[4]},{r[5]},{r[6]},{r[7]}}};")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_call_fn_fe_mul(
    b: PtxBuilder, fn_name: str, dst: Sequence[str], a: Sequence[str], c: Sequence[str]
) -> None:
    b.open_scope()
    b.emit(".param .u32 _pa0,_pa1,_pa2,_pa3,_pa4,_pa5,_pa6,_pa7;")
    b.emit(".param .u32 _pb0,_pb1,_pb2,_pb3,_pb4,_pb5,_pb6,_pb7;")
    b.emit(".param .align 16 .b8 _pret[32];")
    for i in range(8):
        b.emit(f"st.param.u32 [_pa{i}], {a[i]}; st.param.u32 [_pb{i}], {c[i]};")
    b.emit(f"call (_pret), {fn_name}, (_pa0,_pa1,_pa2,_pa3,_pa4,_pa5,_pa6,_pa7,_pb0,_pb1,_pb2,_pb3,_pb4,_pb5,_pb6,_pb7);")
    b.emit(f"ld.param.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [_pret+0];")
    b.emit(f"ld.param.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [_pret+16];")
    b.close_scope()


def emit_fn_fe_mul_sm61(b: PtxBuilder) -> None:
    """Shared Pascal sm_61 Subtractive Karatsuba fe_mul subroutine (ABI-compliant, ~580 SASS, 0B spills!)."""
    emit_fn_fe_mul_wrapper(b, "fn_fe_mul_sm61", emit_fe_mul_sm61)


def emit_fn_fe_mul_sm75(b: PtxBuilder, use_2arr: bool = True) -> None:
    """Shared Turing sm_75 Even/Odd fe_mul subroutine (0B spills; trims L_m4_s_loop <32 KiB L1I!)."""
    if use_2arr:
        emit_fn_fe_mul_wrapper(b, "fn_fe_mul_sm75", emit_fe_mul_eo_2arr)
    else:
        emit_fn_fe_mul_wrapper(b, "fn_fe_mul_eo_sm75", emit_fe_mul_eo)


def emit_fn_fe_sqr_sm61(b: PtxBuilder) -> None:
    """Shared Pascal sm_61 30-mul Subtractive Karatsuba fe_sqr subroutine (ABI-compliant, 0B spills!)."""
    b.emit(
        ".func (.param .align 16 .b8 pret[32]) fn_fe_sqr_sm61("
        ".param .u32 pa0, .param .u32 pa1, .param .u32 pa2, .param .u32 pa3, "
        ".param .u32 pa4, .param .u32 pa5, .param .u32 pa6, .param .u32 pa7)"
    )
    b.open_scope()
    a = decl_fe(b, "fa_")
    r = decl_fe(b, "fr_")
    for i in range(8):
        b.emit(f"ld.param.u32 {a[i]}, [pa{i}];")
    emit_fe_sqr_sm61(b, r, a)
    b.emit(f"st.param.v4.u32 [pret+0],  {{{r[0]},{r[1]},{r[2]},{r[3]}}};")
    b.emit(f"st.param.v4.u32 [pret+16], {{{r[4]},{r[5]},{r[6]},{r[7]}}};")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_fe_mul(
    b: PtxBuilder,
    dst: Sequence[str],
    a: Sequence[str],
    c: Sequence[str],
    *,
    cold: bool = False,
    hot_idx: int = -1,
) -> None:
    if b.sm < 70:
        if b.use_fn_mul_sm61:
            emit_call_fn_fe_mul(b, "fn_fe_mul_sm61", dst, a, c)
        else:
            emit_fe_mul_sm61(b, dst, a, c)
        return

    if b.sm == 75:
        use_fn = (cold and b.use_fn_mul_cold) or (
            hot_idx >= 0 and (b.use_fn_mul_hot or bool((b.hot_fn_mul_mask >> hot_idx) & 1))
        )
        if use_fn:
            fn_name = "fn_fe_mul_sm75" if b.use_2arr_mul else "fn_fe_mul_eo_sm75"
            emit_call_fn_fe_mul(b, fn_name, dst, a, c)
            return

    if b.use_2arr_mul:
        emit_fe_mul_eo_2arr(b, dst, a, c)
    else:
        emit_fe_mul_eo(b, dst, a, c)


def emit_fe_sqr(b: PtxBuilder, dst: Sequence[str], a: Sequence[str]) -> None:
    if b.sm < 70:
        if b.use_fn_sqr_sm61:
            b.open_scope()
            b.emit(".param .u32 _pa0,_pa1,_pa2,_pa3,_pa4,_pa5,_pa6,_pa7;")
            b.emit(".param .align 16 .b8 _pret[32];")
            for i in range(8):
                b.emit(f"st.param.u32 [_pa{i}], {a[i]};")
            b.emit("call (_pret), fn_fe_sqr_sm61, (_pa0,_pa1,_pa2,_pa3,_pa4,_pa5,_pa6,_pa7);")
            b.emit(f"ld.param.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [_pret+0];")
            b.emit(f"ld.param.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [_pret+16];")
            b.close_scope()
        else:
            emit_fe_sqr_sm61(b, dst, a)
    elif b.use_2arr_sqr:
        emit_fe_sqr_eo_2arr(b, dst, a)
    else:
        emit_fe_sqr_eo(b, dst, a)


def emit_fe_shfl_xor(b: PtxBuilder, dst: Sequence[str], src: Sequence[str], mask: int) -> None:
    for d, s in zip(dst, src):
        b.emit(f"shfl.sync.bfly.b32 {d}, {s}, {mask}, 0x1f, 0xffffffff;")


def emit_fe_shfl_idx(b: PtxBuilder, dst: Sequence[str], src: Sequence[str], lane_reg: str) -> None:
    for d, s in zip(dst, src):
        b.emit(f"shfl.sync.idx.b32 {d}, {s}, {lane_reg}, 0x1f, 0xffffffff;")


# ============================================================================
# Shared Internal Subroutines (.func): SafeGCD30, Limb-7 Fallback, Cold DP/Rare
# ============================================================================

def emit_fn_fe_inv_sg30_4L_8way_smem(b: PtxBuilder) -> None:
    """8-way warp-parallel 4-lane Period-3 a0-only 23-batch SafeGCD30 (in-place SMEM I/O)."""
    b.emit(
        ".func fn_fe_inv_sg30_4L_8way_smem("
        ".param .u64 p_sroots, .param .u32 p_root_idx, .param .u32 p_num_roots, .param .u32 p_lane)"
    )
    b.open_scope()
    b.emit(".reg .u64 sroots_g, sroots_s, r_addr, p64, acc64, m64, t64;")
    b.emit(".reg .u32 root_idx, num_roots, lane, base, gl, z_flag, is_z, is_de;")
    b.emit(".reg .u32 a0,a1,a2,a3,a4,a5,a6,a7, ad0,ad1,ad2,ad3,ad4,ad5,ad6,ad7;")
    b.emit(".reg .s32 x0,x1,x2,x3,x4,x5,x6,x7,x8, pe0,pe1,pe2,pe3,pe4,pe5,pe6,pe7,pe8;")
    b.emit(".reg .s32 lo0,lo1,lo2,lo3,lo4,lo5,lo6,lo7,lo8, hi0,hi1,hi2,hi3,hi4,hi5,hi6,hi7,hi8;")
    b.emit(".reg .s32 delta, f8, m_raw, m_val, cy, s32;")
    b.emit(".reg .u32 batch, f0, g0, f_lo, g_lo, f_hi, g_hi, f2_lo, g2_lo, w1, w2, t0, t1, t2;")
    b.emit(".reg .s32 c_val, a0_1, b1, A1, f1, g1, v1, r1, u1, q1, a0_2, b2, A2, R2, t2s, m2, k2, row0, row1, ca, cb;")
    b.emit(".reg .pred p0, p1, p2, p_gz, p_all;")

    b.emit("ld.param.u64 sroots_g, [p_sroots];")
    b.emit("ld.param.u32 root_idx, [p_root_idx];")
    b.emit("ld.param.u32 num_roots, [p_num_roots];")
    b.emit("ld.param.u32 lane, [p_lane];")
    b.emit("cvta.to.shared.u64 sroots_s, sroots_g;")
    b.emit("and.b32 base, lane, 0xfffffffc;")
    b.emit("and.b32 gl,   lane, 3;")
    b.emit("mul.wide.u32 r_addr, root_idx, 32;")
    b.emit("add.u64 r_addr, sroots_s, r_addr;")

    # Load input on gl==0 && root_idx < num_roots
    emit_fe_one(b, [f"a{i}" for i in range(8)])
    b.emit("mov.u32 z_flag, 0;")
    b.emit("setp.eq.u32 p0, gl, 0;")
    b.emit("setp.lt.and.u32 p0, root_idx, num_roots, p0;")
    b.emit("@!p0 bra L_sg_skip_ld;")
    b.emit("ld.shared.v4.u32 {a0, a1, a2, a3}, [r_addr];")
    b.emit("ld.shared.v4.u32 {a4, a5, a6, a7}, [r_addr+16];")
    emit_fe_norm_inplace(b, [f"a{i}" for i in range(8)])
    emit_fe_is_zero(b, "p1", [f"a{i}" for i in range(8)])
    b.emit("selp.u32 z_flag, 1, 0, p1;")
    b.emit("@!p1 bra L_sg_skip_ld;")
    emit_fe_one(b, [f"a{i}" for i in range(8)])
    b.emit("L_sg_skip_ld:")
    b.emit("shfl.sync.idx.b32 is_z, z_flag, base, 0x1f, 0xffffffff;")
    for i in range(8):
        b.emit(f"shfl.sync.idx.b32 ad{i}, a{i}, base, 0x1f, 0xffffffff;")

    # Initialize 30-bit signed state x0..x8 per gl in {0,1,2,3}
    b.emit("setp.eq.u32 p0, gl, 0;")
    b.emit("@!p0 bra L_sg_init_1;")
    b.emit("mov.s32 x0, 0x3ffffc2f; mov.s32 x1, 0x3ffffffb;")
    for i in range(2, 8):
        b.emit(f"mov.s32 x{i}, 0x3fffffff;")
    b.emit("mov.s32 x8, 0xffff;")
    b.emit("bra L_sg_init_done;")

    b.emit("L_sg_init_1:")
    b.emit("setp.eq.u32 p0, gl, 1;")
    b.emit("@!p0 bra L_sg_init_2;")
    b.emit("and.b32 x0, ad0, 0x3fffffff;")
    shifts = [(0, 30, 1, 2), (1, 28, 2, 4), (2, 26, 3, 6), (3, 24, 4, 8),
              (4, 22, 5, 10), (5, 20, 6, 12), (6, 18, 7, 14)]
    for idx_out, (i0, rsh, i1, lsh) in enumerate(shifts, start=1):
        b.emit(f"shr.u32 t0, ad{i0}, {rsh}; shl.b32 t1, ad{i1}, {lsh}; or.b32 t0, t0, t1; and.b32 x{idx_out}, t0, 0x3fffffff;")
    b.emit("shr.u32 x8, ad7, 16;")
    b.emit("bra L_sg_init_done;")

    b.emit("L_sg_init_2:")
    b.emit("setp.eq.u32 p0, gl, 3;")
    b.emit("selp.s32 x0, 1, 0, p0;")
    for i in range(1, 9):
        b.emit(f"mov.s32 x{i}, 0;")

    b.emit("L_sg_init_done:")
    b.emit("mov.s32 delta, 0;")
    b.emit("setp.ge.u32 p0, gl, 2;")
    b.emit("selp.u32 is_de, 1, 0, p0;")
    b.emit("mov.u32 batch, 0;")

    def emit_p3a_15(c_reg: str, a0_in: str, g_in: str, a0_out: str, b_out: str) -> None:
        b.open_scope()
        b.emit(".reg .s32 _c, _cn, _ck, _a0, _b, _b0, _b1;")
        b.emit(".reg .u32 _t;")
        b.emit(".reg .pred _pcge, _podd, _pswap;")
        b.emit(f"mov.s32 _c, {c_reg};")
        b.emit(f"mov.s32 _a0, {a0_in};")
        b.emit(f"or.b32  _b, {g_in}, 0x80000000;")
        b.emit("setp.ge.s32 _pcge, _c, 0;")
        for _ in range(5):
            # S0
            b.emit("and.b32 _t, _b, 1; shr.s32 _b0, _b, 1; neg.s32 _cn, _c;")
            b.emit("setp.ne.u32 _podd, _t, 0; setp.ne.and.u32 _pswap, _t, 0, _pcge;")
            b.emit("sub.s32 _b1, _b0, _a0; selp.s32 _a0, _b0, _a0, _pswap;")
            b.emit("selp.s32 _b, _b1, _b0, _podd; selp.s32 _c, _cn, _c, _pswap; setp.ge.s32 _pcge, _c, 0;")
            # S1
            b.emit("and.b32 _t, _b, 1; shr.s32 _b0, _b, 1; add.s32 _ck, _c, 1;")
            b.emit("setp.ne.u32 _podd, _t, 0; setp.ne.and.u32 _pswap, _t, 0, _pcge;")
            b.emit("sub.s32 _b1, _b0, _a0; selp.s32 _a0, _b0, _a0, _pswap;")
            b.emit("selp.s32 _b, _b1, _b0, _podd; selp.s32 _c, _cn, _ck, _pswap; setp.ge.s32 _pcge, _c, 0;")
            # S2
            b.emit("and.b32 _t, _b, 1; shr.s32 _b0, _b, 1; neg.s32 _cn, _c; add.s32 _ck, _c, 1;")
            b.emit("setp.ne.u32 _podd, _t, 0; setp.ne.and.u32 _pswap, _t, 0, _pcge;")
            b.emit("add.s32 _b1, _b0, _a0; add.s32 _b1, _b1, 1; selp.s32 _a0, _b0, _a0, _pswap;")
            b.emit("selp.s32 _b, _b1, _b0, _podd; selp.s32 _c, _cn, _ck, _pswap; setp.ge.s32 _pcge, _c, 0;")
        b.emit(f"mov.s32 {c_reg}, _c; mov.s32 {a0_out}, _a0; mov.s32 {b_out}, _b;")
        b.close_scope()

    b.emit("L_sg_loop:")
    b.emit("setp.lt.u32 p0, batch, 17;")
    b.emit("@p0 bra L_sg_no_brk;")
    b.emit("lop3.b32 t0, x0, x1, x2, 0xfe; lop3.b32 t1, x3, x4, x5, 0xfe; lop3.b32 t2, x6, x7, x8, 0xfe;")
    b.emit("lop3.b32 t0, t0, t1, t2, 0xfe;")
    b.emit("setp.eq.u32 p_gz, t0, 0;")
    b.emit("setp.ne.or.u32 p_gz, gl, 1, p_gz;")
    b.emit("vote.sync.all.pred p_all, p_gz, 0xffffffff;")
    b.emit("@p_all bra L_sg_done;")

    b.emit("L_sg_no_brk:")
    b.emit("shfl.sync.idx.b32 f0, x0, base, 0x1f, 0xffffffff;")
    b.emit("or.b32 t0, base, 1;")
    b.emit("shfl.sync.idx.b32 g0, x0, t0, 0x1f, 0xffffffff;")
    b.emit("and.b32 f_lo, f0, 0x7fff; and.b32 g_lo, g0, 0x7fff;")
    b.emit("shr.u32 f_hi, f0, 15;     shr.u32 g_hi, g0, 15;")
    b.emit("mov.s32 c_val, delta;")
    b.emit("shr.u32 t0, f_lo, 1;")
    emit_p3a_15("c_val", "t0", "g_lo", "a0_1", "b1")

    # Recover (u1, v1, q1, r1) from (a0_1, b1)
    b.emit("shl.b32 t0, a0_1, 1; or.b32 A1, t0, 1;")
    b.emit("shl.b32 t0, A1, 16; shr.s32 f1, t0, 16;")
    b.emit("shl.b32 t0, b1, 16; shr.s32 g1, t0, 16;")
    b.emit("shr.s32 t0, A1, 16; shr.u32 t1, A1, 15; and.b32 t1, t1, 1; add.s32 t0, t0, t1; neg.s32 v1, t0;")
    b.emit("shr.s32 t0, b1, 16; shr.u32 t1, b1, 15; and.b32 t1, t1, 1; add.s32 t0, t0, t1; neg.s32 r1, t0;")
    # w1 = f_lo^-1 mod 2^16
    b.emit("mul.lo.u32 t0, f_lo, 3; xor.b32 w1, t0, 2;")
    b.emit("mul.lo.u32 t0, f_lo, w1; sub.u32 t0, 2, t0; mul.lo.u32 w1, w1, t0;")
    b.emit("mul.lo.u32 t0, f_lo, w1; sub.u32 t0, 2, t0; mul.lo.u32 w1, w1, t0;")
    # u1, q1
    b.emit("shl.b32 t0, f1, 15; mul.lo.u32 t1, v1, g_lo; sub.u32 t0, t0, t1; mul.lo.u32 t0, t0, w1; shl.b32 t0, t0, 15; shr.s32 u1, t0, 15;")
    b.emit("shl.b32 t0, g1, 15; mul.lo.u32 t1, r1, g_lo; sub.u32 t0, t0, t1; mul.lo.u32 t0, t0, w1; shl.b32 t0, t0, 15; shr.s32 q1, t0, 15;")
    # Advance low 15 bits for 2nd half-batch
    b.emit("mad.lo.s32 t0, u1, f_hi, f1; mad.lo.s32 t0, v1, g_hi, t0; and.b32 f2_lo, t0, 0x7fff;")
    b.emit("mad.lo.s32 t0, q1, f_hi, g1; mad.lo.s32 t0, r1, g_hi, t0; and.b32 g2_lo, t0, 0x7fff;")
    b.emit("shr.u32 t0, f2_lo, 1;")
    emit_p3a_15("c_val", "t0", "g2_lo", "a0_2", "b2")
    b.emit("mov.s32 delta, c_val;")

    # w2 = f2_lo^-1 mod 2^16
    b.emit("mul.lo.u32 t0, f2_lo, 3; xor.b32 w2, t0, 2;")
    b.emit("mul.lo.u32 t0, f2_lo, w2; sub.u32 t0, 2, t0; mul.lo.u32 w2, w2, t0;")
    b.emit("mul.lo.u32 t0, f2_lo, w2; sub.u32 t0, 2, t0; mul.lo.u32 w2, w2, t0;")
    b.emit("shl.b32 t0, a0_2, 1; or.b32 A2, t0, 1;")
    b.emit("and.b32 t0, gl, 1; setp.ne.u32 p0, t0, 0;")
    b.emit("selp.s32 R2, b2, A2, p0;")
    b.emit("shl.b32 t0, R2, 16; shr.s32 t2s, t0, 16;")
    b.emit("shr.s32 t0, R2, 16; shr.u32 t1, R2, 15; and.b32 t1, t1, 1; add.s32 t0, t0, t1; neg.s32 m2, t0;")
    b.emit("shl.b32 t0, t2s, 15; mul.lo.u32 t1, m2, g2_lo; sub.u32 t0, t0, t1; mul.lo.u32 t0, t0, w2; shl.b32 t0, t0, 15; shr.s32 k2, t0, 15;")
    b.emit("mul.lo.s32 row0, k2, u1; mad.lo.s32 row0, m2, q1, row0;")
    b.emit("mul.lo.s32 row1, k2, v1; mad.lo.s32 row1, m2, r1, row1;")
    b.emit("selp.s32 ca, row1, row0, p0;")
    b.emit("selp.s32 cb, row0, row1, p0;")

    # Exchange peer[0..8] and compute 2x2 matrix update / 2^30
    for i in range(9):
        b.emit(f"shfl.sync.bfly.b32 pe{i}, x{i}, 1, 0x1f, 0xffffffff;")
    for i in range(9):
        b.emit(f"mul.wide.s32 p64, ca, x{i}; mad.wide.s32 p64, cb, pe{i}, p64;")
        b.emit(f"cvt.u32.u64 t0, p64; and.b32 lo{i}, t0, 0x3fffffff;")
        b.emit(f"shr.s64 p64, p64, 30; cvt.s32.s64 hi{i}, p64;")

    # Zero-sub_p hi[8]-signed fused single-chain /2^30 update
    b.emit(f"mul.lo.u32 t0, lo0, {KNG_P_INV30}; and.b32 m_raw, t0, 0x3fffffff;")
    b.emit("setp.ge.s32 p0, hi8, 0;")
    b.emit("setp.ne.and.s32 p0, m_raw, 0, p0;")
    b.emit("sub.s32 t0, m_raw, 0x40000000;")
    b.emit("selp.s32 m_val, t0, m_raw, p0;")
    b.emit("setp.ne.u32 p1, is_de, 0;")
    b.emit("selp.s32 m_val, m_val, 0, p1;")

    b.emit("cvt.s64.s32 acc64, lo0;")
    b.emit("mul.wide.s32 t64, m_val, 977;")
    b.emit("sub.s64 acc64, acc64, t64;")
    b.emit("shr.s64 acc64, acc64, 30;")
    b.emit("add.s32 t0, lo1, hi0; cvt.s64.s32 t64, t0; add.s64 acc64, acc64, t64;")
    b.emit("cvt.s64.s32 m64, m_val; shl.b64 t64, m64, 2; sub.s64 acc64, acc64, t64;")
    b.emit("cvt.u32.u64 t0, acc64; and.b32 x0, t0, 0x3fffffff;")
    b.emit("shr.s64 acc64, acc64, 30; cvt.s32.s64 cy, acc64;")

    b.emit("add.s32 t0, lo2, hi1; cvt.s64.s32 acc64, t0; cvt.s64.s32 t64, cy; add.s64 acc64, acc64, t64;")
    b.emit("cvt.u32.u64 t0, acc64; and.b32 x1, t0, 0x3fffffff;")
    b.emit("shr.s64 acc64, acc64, 30; cvt.s32.s64 cy, acc64;")

    for i in range(3, 8):
        b.emit(f"add.s32 s32, lo{i}, hi{i - 1}; add.s32 s32, s32, cy;")
        b.emit(f"and.b32 x{i - 1}, s32, 0x3fffffff; shr.s32 cy, s32, 30;")

    b.emit("add.s32 t0, lo8, hi7; cvt.s64.s32 acc64, t0; cvt.s64.s32 t64, cy; add.s64 acc64, acc64, t64;")
    b.emit("shl.b64 t64, m64, 16; add.s64 acc64, acc64, t64;")
    b.emit("cvt.u32.u64 t0, acc64; and.b32 x7, t0, 0x3fffffff;")
    b.emit("shr.s64 acc64, acc64, 30; cvt.s32.s64 t0, acc64; add.s32 x8, t0, hi8;")

    b.emit("add.u32 batch, batch, 1;")
    b.emit("setp.lt.u32 p0, batch, 23;")
    b.emit("@p0 bra L_sg_loop;")

    # Post-loop finalization on gl==2
    b.emit("L_sg_done:")
    b.emit("shfl.sync.idx.b32 f8, x8, base, 0x1f, 0xffffffff;")
    b.emit("setp.eq.u32 p0, gl, 2;")
    b.emit("setp.lt.and.u32 p0, root_idx, num_roots, p0;")
    b.emit("@!p0 bra L_sg_ret;")

    emit_fe_zero(b, [f"a{i}" for i in range(8)])
    b.emit("setp.ne.u32 p1, is_z, 0;")
    b.emit("@p1 bra L_sg_store;")

    # If f8 < 0: negate x[0..8]
    b.emit("setp.ge.s32 p1, f8, 0;")
    b.emit("@p1 bra L_sg_pos_loop;")
    b.emit("mov.s64 acc64, 0;")
    for i in range(8):
        b.emit(f"cvt.s64.s32 t64, x{i}; sub.s64 acc64, acc64, t64;")
        b.emit(f"cvt.u32.u64 t0, acc64; and.b32 x{i}, t0, 0x3fffffff; shr.s64 acc64, acc64, 30;")
    b.emit("cvt.s64.s32 t64, x8; sub.s64 acc64, acc64, t64; cvt.s32.s64 x8, acc64;")

    # While x8 < 0: add P30
    b.emit("L_sg_pos_loop:")
    b.emit("setp.ge.s32 p1, x8, 0;")
    b.emit("@p1 bra L_sg_check_hi;")
    p30 = [0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF]
    b.emit("mov.s64 acc64, 0;")
    for i in range(8):
        b.emit(f"cvt.s64.s32 t64, x{i}; add.s64 acc64, acc64, t64; add.s64 acc64, acc64, {p30[i]};")
        b.emit(f"cvt.u32.u64 t0, acc64; and.b32 x{i}, t0, 0x3fffffff; shr.s64 acc64, acc64, 30;")
    b.emit(f"cvt.s64.s32 t64, x8; add.s64 acc64, acc64, t64; add.s64 acc64, acc64, {p30[8]}; cvt.s32.s64 x8, acc64;")
    b.emit("bra L_sg_pos_loop;")

    # If x8 >= 0x10000: sub P30
    b.emit("L_sg_check_hi:")
    b.emit("setp.lt.s32 p1, x8, 0x10000;")
    b.emit("@p1 bra L_sg_pack;")
    b.emit("mov.s64 acc64, 0;")
    for i in range(8):
        b.emit(f"cvt.s64.s32 t64, x{i}; add.s64 acc64, acc64, t64; sub.s64 acc64, acc64, {p30[i]};")
        b.emit(f"cvt.u32.u64 t0, acc64; and.b32 x{i}, t0, 0x3fffffff; shr.s64 acc64, acc64, 30;")
    b.emit(f"cvt.s64.s32 t64, x8; add.s64 acc64, acc64, t64; sub.s64 acc64, acc64, {p30[8]}; cvt.s32.s64 x8, acc64;")

    # Pack 9x30b -> 8x32b
    b.emit("L_sg_pack:")
    b.emit("shl.b32 t0, x1, 30; or.b32 a0, x0, t0;")
    pack_specs = [(1, 2, 2, 28), (2, 4, 3, 26), (3, 6, 4, 24), (4, 8, 5, 22),
                  (5, 10, 6, 20), (6, 12, 7, 18), (7, 14, 8, 16)]
    for out_i, (lo_x, rsh, hi_x, lsh) in enumerate(pack_specs, start=1):
        b.emit(f"shr.u32 t0, x{lo_x}, {rsh}; shl.b32 t1, x{hi_x}, {lsh}; or.b32 a{out_i}, t0, t1;")
    emit_fe_norm_inplace(b, [f"a{i}" for i in range(8)])

    b.emit("L_sg_store:")
    b.emit("st.shared.v4.u32 [r_addr],    {a0, a1, a2, a3};")
    b.emit("st.shared.v4.u32 [r_addr+16], {a4, a5, a6, a7};")
    b.emit("L_sg_ret:")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_fn_limb7_fallback(b: PtxBuilder) -> None:
    """Exact 2^-20 cold fallback for Limb-7 MSB sign oracle (exact match to cuda_backend.cu L3501)."""
    b.emit(".func (.param .s32 p_ret) fn_limb7_fallback(.param .u64 p_slot)")
    b.open_scope()
    b.emit(".reg .u64 g_slot, ai, acc, top, t64, p64, p_addr;")
    b.emit(".reg .u32 r0,r1,r2,r3,r4,r5,r6,r7, n0,n1,n2,n3,n4,n5,n6,n7, b0,b1,b2,b3,b4,b5,b6,b7, a_cur;")
    b.emit(".reg .s32 i_idx, res;")
    b.emit(".reg .pred p0, p1;")

    b.emit("ld.param.u64 g_slot, [p_slot];")
    b.emit("ld.global.v4.u32 {b0, b1, b2, b3}, [g_slot+64];")
    b.emit("ld.global.v4.u32 {b4, b5, b6, b7}, [g_slot+80];")
    emit_fe_zero(b, [f"r{i}" for i in range(8)])
    b.emit("mov.s32 i_idx, 7;")

    b.emit("L_fb_loop:")
    b.emit("mul.wide.s32 p64, i_idx, 4; add.u64 p_addr, g_slot, 32; add.u64 p_addr, p_addr, p64;")
    b.emit("ld.global.u32 a_cur, [p_addr];")
    b.emit("cvt.u64.u32 ai, a_cur;")
    b.emit("mul.wide.u32 acc, a_cur, b0; cvt.u32.u64 n0, acc;")
    for j in range(1, 8):
        b.emit(f"shr.u64 acc, acc, 32; cvt.u64.u32 t64, r{j - 1}; add.u64 acc, acc, t64;")
        b.emit(f"mad.wide.u32 acc, a_cur, b{j}, acc; cvt.u32.u64 n{j}, acc;")
    b.emit("shr.u64 acc, acc, 32; cvt.u64.u32 top, r7; add.u64 top, top, acc;")

    # Fold top * (2^32 + 977)
    b.emit("mul.lo.u64 p64, top, 977; cvt.u64.u32 t64, n0; add.u64 t64, t64, p64; cvt.u32.u64 r0, t64;")
    b.emit("shr.u64 t64, t64, 32; cvt.u64.u32 p64, n1; add.u64 t64, t64, p64; add.u64 t64, t64, top; cvt.u32.u64 r1, t64;")
    for j in range(2, 8):
        b.emit(f"shr.u64 t64, t64, 32; cvt.u64.u32 p64, n{j}; add.u64 t64, t64, p64; cvt.u32.u64 r{j}, t64;")
    b.emit("shr.u64 top, t64, 32;")
    b.emit("setp.eq.u64 p0, top, 0;")
    b.emit("@p0 bra L_fb_next;")
    b.emit("mul.lo.u64 p64, top, 977; cvt.u64.u32 t64, r0; add.u64 t64, t64, p64; cvt.u32.u64 r0, t64;")
    b.emit("shr.u64 t64, t64, 32; cvt.u64.u32 p64, r1; add.u64 t64, t64, p64; add.u64 t64, t64, top; cvt.u32.u64 r1, t64;")
    for j in range(2, 8):
        b.emit(f"shr.u64 t64, t64, 32; cvt.u64.u32 p64, r{j}; add.u64 t64, t64, p64; cvt.u32.u64 r{j}, t64;")

    b.emit("L_fb_next:")
    b.emit("sub.s32 i_idx, i_idx, 1;")
    b.emit("setp.ge.s32 p0, i_idx, 0;")
    b.emit("@p0 bra L_fb_loop;")

    # Add g_slot[0] (b_signed)
    b.emit("ld.global.v4.u32 {b0, b1, b2, b3}, [g_slot];")
    b.emit("ld.global.v4.u32 {b4, b5, b6, b7}, [g_slot+16];")
    b.emit("add.cc.u32  r0, r0, b0;")
    for j in range(1, 8):
        b.emit(f"addc.cc.u32 r{j}, r{j}, b{j};")
    b.emit("addc.u32    a_cur, 0, 0;")
    b.emit("setp.eq.u32 p0, a_cur, 0;")
    b.emit("@p0 bra L_fb_norm;")
    b.emit("add.cc.u32  r0, r0, 977;")
    b.emit("addc.cc.u32 r1, r1, 1;")
    for j in range(2, 7):
        b.emit(f"addc.cc.u32 r{j}, r{j}, 0;")
    b.emit("addc.u32    r7, r7, 0;")

    b.emit("L_fb_norm:")
    emit_fe_norm_inplace(b, [f"r{i}" for i in range(8)])
    emit_fe_is_zero(b, "p0", [f"r{i}" for i in range(8)])
    b.emit("mov.s32 res, 0;")
    b.emit("@p0 bra L_fb_ret;")

    # Exact HALF_P = 0x7FFFFFFF_FFFFFFFF_..._FFFFFFFF_7FFFFE17 check:
    # u <= HALF_P -> return -1, else +1
    b.emit("setp.ne.u32 p0, r7, 0x7fffffff;")
    b.emit("@!p0 bra L_fb_hp_mid;")
    b.emit("setp.lt.u32 p1, r7, 0x7fffffff;")
    b.emit("selp.s32 res, -1, 1, p1;")
    b.emit("bra L_fb_ret;")

    b.emit("L_fb_hp_mid:")
    b.emit("lop3.b32 n0, r1, r2, r3, 0x80;")
    b.emit("lop3.b32 n1, r4, r5, r6, 0x80;")
    b.emit("and.b32  n0, n0, n1;")
    b.emit("setp.ne.u32 p0, n0, 0xffffffff;")
    b.emit("mov.s32 res, -1;")
    b.emit("@p0 bra L_fb_ret;")
    b.emit("setp.le.u32 p1, r0, 0x7ffffe17;")
    b.emit("selp.s32 res, -1, 1, p1;")

    b.emit("L_fb_ret:")
    b.emit("st.param.s32 [p_ret], res;")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_s192_reconstruct_and_write_dp(
    b: PtxBuilder,
    w_meta: str,
    w_rare: str,
    dp_out: str,
    stride: str,
    idx: str,
    sched_L: str,
    k_br_mask: str,
    rx: Sequence[str],
    sa: Sequence[str],
    eps_neg: str,
    slot: str,
    is_micro: str,
) -> None:
    """Reconstructs s192 & a_cur and writes kng_dp_record_t to dp_out->dps[slot]."""
    b.open_scope()
    b.emit(".reg .u64 addr, stride64, idx64, off64, trl, steps, m64, c64, tmp64;")
    b.emit(".reg .u32 dl0,dl1,dl2,dl3, s0,s1,s2,s3,s4,s5, d0,d1,d2,d3,d4,d5;")
    b.emit(".reg .u32 flags, t0, t1, r1_x, r1_y, r1_z, r1_w, sext, st_lo, st_hi;")
    b.emit(".reg .s32 a0, a_cur;")
    b.emit(".reg .pred pe;")

    # delta_l = eps_neg ? -sa : sa
    b.emit(f"setp.ne.u32 pe, {eps_neg}, 0;")
    b.emit(f"mov.u32 dl0, {sa[0]}; mov.u32 dl1, {sa[1]}; mov.u32 dl2, {sa[2]}; mov.u32 dl3, {sa[3]};")
    l_dl_ok = b.lbl("dp_dl_ok")
    b.emit(f"@!pe bra {l_dl_ok};")
    b.emit("sub.cc.u32  dl0, 0, dl0;")
    b.emit("subc.cc.u32 dl1, 0, dl1;")
    b.emit("subc.cc.u32 dl2, 0, dl2;")
    b.emit("subc.u32    dl3, 0, dl3;")
    b.emit(f"{l_dl_ok}:")

    # Load a0 and s0[0..5] from w_meta
    b.emit(f"cvt.u64.u32 stride64, {stride}; cvt.u64.u32 idx64, {idx};")
    b.emit(f"mad.lo.u64 off64, stride64, {KNG_META_FLAGS}, idx64; shl.b64 off64, off64, 2; add.u64 addr, {w_meta}, off64;")
    b.emit("ld.global.u32 flags, [addr];")
    b.emit("shr.u32 t0, flags, 5; and.b32 t0, t0, 0x1f; sub.s32 a0, t0, 16;")
    b.emit("neg.s32 t0, a0; selp.s32 a_cur, t0, a0, pe;")

    for i in range(6):
        b.emit(f"mad.lo.u64 off64, stride64, {KNG_META_S0_0 + i}, idx64; shl.b64 off64, off64, 2; add.u64 addr, {w_meta}, off64;")
        b.emit(f"ld.global.u32 s{i}, [addr];")

    # base = eps_neg ? -s0 : s0
    l_s0_ok = b.lbl("dp_s0_ok")
    b.emit(f"@!pe bra {l_s0_ok};")
    b.emit("sub.cc.u32  s0, 0, s0;")
    for i in range(1, 5):
        b.emit(f"subc.cc.u32 s{i}, 0, s{i};")
    b.emit("subc.u32    s5, 0, s5;")
    b.emit(f"{l_s0_ok}:")

    # dl192 = {dl0..dl3, sext, sext}; dl192 * sched_L
    b.emit("shr.s32 sext, dl3, 31;")
    b.emit(f"mul.wide.u32 tmp64, dl0, {sched_L}; cvt.u32.u64 d0, tmp64; shr.u64 c64, tmp64, 32;")
    for idx_w, src_w in ((1, "dl1"), (2, "dl2"), (3, "dl3"), (4, "sext"), (5, "sext")):
        b.emit(f"mad.wide.u32 tmp64, {src_w}, {sched_L}, c64; cvt.u32.u64 d{idx_w}, tmp64; shr.u64 c64, tmp64, 32;")

    # s_cur = base + dl192 * sched_L
    b.emit("add.cc.u32  s0, s0, d0;")
    for i in range(1, 5):
        b.emit(f"addc.cc.u32 s{i}, s{i}, d{i};")
    b.emit("addc.u32    s5, s5, d5;")

    # Load r1 = w_rare[stride + idx], steps = trl * (k_br_mask + 1) + 1
    b.emit(f"add.u64 off64, stride64, idx64; shl.b64 off64, off64, 4; add.u64 addr, {w_rare}, off64;")
    b.emit("ld.global.v4.u32 {r1_x, r1_y, r1_z, r1_w}, [addr];")
    b.emit("mov.b64 trl, {r1_y, r1_z};")
    b.emit(f"cvt.u64.u32 m64, {k_br_mask}; add.u64 m64, m64, 1;")
    b.emit("mad.lo.u64 steps, trl, m64, 1;")
    b.emit("mov.b64 {st_lo, st_hi}, steps;")

    # Write kng_dp_record_t at dp_out + 32 + slot * 80
    b.emit(f"mul.wide.u32 off64, {slot}, {DP_RECORD_BYTES}; add.u64 addr, {dp_out}, {RING_DPS_BASE}; add.u64 addr, addr, off64;")
    b.emit(f"st.global.v4.u32 [addr+0],  {{{rx[0]}, {rx[1]}, {rx[2]}, {rx[3]}}};")
    b.emit(f"st.global.v4.u32 [addr+16], {{{rx[4]}, {rx[5]}, {rx[6]}, {rx[7]}}};")
    b.emit("st.global.u32 [addr+32], s0; st.global.u32 [addr+36], s1;")
    b.emit("st.global.u32 [addr+40], s2; st.global.u32 [addr+44], s3;")
    b.emit("st.global.u32 [addr+48], s4; st.global.u32 [addr+52], s5;")
    b.emit(f"st.global.s32 [addr+56], a_cur; st.global.u32 [addr+60], {idx};")
    b.emit(f"st.global.u32 [addr+64], st_lo; st.global.u32 [addr+68], st_hi;")
    b.emit(f"st.global.u32 [addr+72], {is_micro}; st.global.u32 [addr+76], 0;")
    b.close_scope()


def emit_reserve_bounded_slot(
    b: PtxBuilder, r_slot: str, counter_addr: str, cap: int
) -> None:
    l_loop = b.lbl("rsv_loop")
    l_done = b.lbl("rsv_done")
    b.open_scope()
    b.emit(".reg .u32 _cur, _nxt, _prev;")
    b.emit(".reg .pred _p;")
    b.emit(f"atom.global.add.u32 _cur, [{counter_addr}], 0;")
    b.emit(f"{l_loop}:")
    b.emit(f"setp.ge.u32 _p, _cur, {cap};")
    b.emit(f"mov.u32 {r_slot}, {cap};")
    b.emit(f"@_p bra {l_done};")
    b.emit("add.u32 _nxt, _cur, 1;")
    b.emit(f"atom.global.cas.b32 _prev, [{counter_addr}], _cur, _nxt;")
    b.emit("setp.eq.u32 _p, _prev, _cur;")
    b.emit(f"mov.u32 {r_slot}, _cur;")
    b.emit(f"@_p bra {l_done};")
    b.emit("mov.u32 _cur, _prev;")
    b.emit(f"bra {l_loop};")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fn_emit_dp_cold_m1(b: PtxBuilder) -> None:
    """Exact match to emit_dp_cold (cuda_backend.cu L4029..4089)."""
    b.emit(
        ".func (.param .u32 p_ret) fn_emit_dp_cold_m1("
        ".param .u32 p_sched_L, .param .u32 p_k_br_mask, "
        ".param .u64 p_w_meta, .param .u64 p_w_shi32, .param .u64 p_w_rare, .param .u64 p_dp_out, "
        ".param .u32 p_stride, .param .u32 p_idx, "
        ".param .u32 p_rx0, .param .u32 p_rx1, .param .u32 p_rx2, .param .u32 p_rx3, "
        ".param .u32 p_rx4, .param .u32 p_rx5, .param .u32 p_rx6, .param .u32 p_rx7, "
        ".param .u32 p_eps_neg, .param .u32 p_n0, .param .u32 p_n1, .param .u32 p_n2, "
        ".param .u32 p_nl3, .param .s32 p_dp_cy, .param .u32 p_is_micro)"
    )
    b.open_scope()
    b.emit(".reg .u64 w_meta, w_shi32, w_rare, dp_out, cnt_addr, shi_addr;")
    b.emit(".reg .u32 sched_L, k_br_mask, stride, idx, eps_neg, n0, n1, n2, nl3, is_micro, slot, ret_v, dummy;")
    b.emit(".reg .u32 rx0,rx1,rx2,rx3,rx4,rx5,rx6,rx7, sa3;")
    b.emit(".reg .s32 dp_cy, shi32;")
    b.emit(".reg .pred p0;")

    b.emit("ld.param.u32 sched_L, [p_sched_L]; ld.param.u32 k_br_mask, [p_k_br_mask];")
    b.emit("ld.param.u64 w_meta, [p_w_meta]; ld.param.u64 w_shi32, [p_w_shi32];")
    b.emit("ld.param.u64 w_rare, [p_w_rare]; ld.param.u64 dp_out, [p_dp_out];")
    b.emit("ld.param.u32 stride, [p_stride]; ld.param.u32 idx, [p_idx];")
    for i in range(8):
        b.emit(f"ld.param.u32 rx{i}, [p_rx{i}];")
    b.emit("ld.param.u32 eps_neg, [p_eps_neg]; ld.param.u32 n0, [p_n0]; ld.param.u32 n1, [p_n1];")
    b.emit("ld.param.u32 n2, [p_n2]; ld.param.u32 nl3, [p_nl3]; ld.param.s32 dp_cy, [p_dp_cy];")
    b.emit("ld.param.u32 is_micro, [p_is_micro];")
    b.emit("mov.u32 ret_v, 0;")

    b.emit("setp.ne.u32 p0, is_micro, 0;")
    b.emit("@p0 bra L_dpm1_micro;")
    b.emit(f"add.u64 cnt_addr, dp_out, {RING_DP_COUNT};")
    emit_reserve_bounded_slot(b, "slot", "cnt_addr", KNG_FULL_DP_RING_CAP)
    b.emit(f"setp.lt.u32 p0, slot, {KNG_FULL_DP_RING_CAP};")
    b.emit("@p0 bra L_dpm1_write;")
    b.emit(f"add.u64 cnt_addr, dp_out, {RING_PAD1}; atom.global.add.u32 dummy, [cnt_addr], 1;")
    b.emit("bra L_dpm1_ret;")

    b.emit("L_dpm1_micro:")
    b.emit(f"add.u64 cnt_addr, dp_out, {RING_MICRO_COUNT};")
    emit_reserve_bounded_slot(b, "slot", "cnt_addr", KNG_MICRO_DP_RING_CAP)
    b.emit(f"setp.ge.u32 p0, slot, {KNG_MICRO_DP_RING_CAP};")
    b.emit("@p0 bra L_dpm1_ret;")
    b.emit(f"add.u32 slot, slot, {KNG_FULL_DP_RING_CAP};")

    b.emit("L_dpm1_write:")
    b.emit("mul.wide.u32 shi_addr, idx, 4; add.u64 shi_addr, w_shi32, shi_addr;")
    b.emit("ld.global.s32 shi32, [shi_addr]; add.s32 shi32, shi32, dp_cy;")
    b.emit("shl.b32 sa3, shi32, 7; add.u32 sa3, sa3, nl3; sub.u32 sa3, sa3, 64;")
    emit_s192_reconstruct_and_write_dp(
        b, "w_meta", "w_rare", "dp_out", "stride", "idx", "sched_L", "k_br_mask",
        [f"rx{i}" for i in range(8)], ["n0", "n1", "n2", "sa3"], "eps_neg", "slot", "is_micro"
    )
    b.emit("mov.u32 ret_v, 1;")

    b.emit("L_dpm1_ret:")
    b.emit("st.param.u32 [p_ret], ret_v;")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_add_lut_jump_u128_inline(
    b: PtxBuilder, sa: Sequence[str], lut: str, j_reg: str, neg_reg: str
) -> None:
    l_done = b.lbl("alut_done")
    l_esc = b.lbl("alut_esc")
    l_br = b.lbl("alut_br")
    l_ld = b.lbl("alut_ld")
    b.open_scope()
    b.emit(".reg .pred _p;")
    b.emit(".reg .u32 _t, _m0, _m1, _m2, _m3, _sm, _cf;")
    b.emit(".reg .u64 _off, _addr;")
    b.emit(f"setp.ge.u32 _p, {j_reg}, {KNG_LUT_TOT};")
    b.emit(f"@_p bra {l_done};")
    b.emit(f"setp.ge.u32 _p, {j_reg}, {KNG_JUMP_COUNT};")
    b.emit(f"@_p bra {l_esc};")
    b.emit(f"mul.wide.u32 _off, {j_reg}, 16; add.u64 _addr, {lut}, {8192 * 4}; add.u64 _addr, _addr, _off;")
    b.emit(f"bra {l_ld};")
    b.emit(f"{l_esc}:")
    b.emit(f"setp.ge.u32 _p, {j_reg}, {KNG_HOT_JUMP_TOT};")
    b.emit(f"@_p bra {l_br};")
    b.emit(f"sub.u32 _t, {j_reg}, {KNG_JUMP_COUNT}; mul.wide.u32 _off, _t, 16; add.u64 _addr, {lut}, {11264 * 4}; add.u64 _addr, _addr, _off;")
    b.emit(f"bra {l_ld};")
    b.emit(f"{l_br}:")
    b.emit(f"sub.u32 _t, {j_reg}, {KNG_HOT_JUMP_TOT}; mul.wide.u32 _off, _t, 16; add.u64 _addr, {lut}, {12032 * 4}; add.u64 _addr, _addr, _off;")
    b.emit(f"{l_ld}:")
    b.emit("ld.global.v4.u32 {_m0, _m1, _m2, _m3}, [_addr];")
    b.emit(f"neg.s32 _sm, {neg_reg};")
    for i in range(4):
        b.emit(f"xor.b32 _m{i}, _m{i}, _sm;")
    b.emit("add.cc.u32  _cf, _sm, 1;")
    b.emit(f"addc.cc.u32 {sa[0]}, {sa[0]}, _m0;")
    b.emit(f"addc.cc.u32 {sa[1]}, {sa[1]}, _m1;")
    b.emit(f"addc.cc.u32 {sa[2]}, {sa[2]}, _m2;")
    b.emit(f"addc.u32    {sa[3]}, {sa[3]}, _m3;")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_fn_emit_dp_cold_m2(b: PtxBuilder) -> None:
    """Exact match to emit_dp_cold_sm75 (cuda_backend.cu L4351..4436) for m=2 and m=4."""
    b.emit(
        ".func (.param .u32 p_ret) fn_emit_dp_cold_m2("
        ".param .u32 p_sched_L, .param .u32 p_k_br_mask, "
        ".param .u32 p_dp_hi, .param .u32 p_dp_lo, .param .u32 p_mdp_hi, .param .u32 p_mdp_lo, .param .u32 p_en_mdp, "
        ".param .u64 p_lut, .param .u64 p_w_meta, .param .u64 p_w_hot128, .param .u64 p_w_jlog64, .param .u64 p_w_rare, .param .u64 p_dp_out, "
        ".param .u32 p_stride, .param .u32 p_idx, .param .u32 p_phase, "
        ".param .u32 p_rx0, .param .u32 p_rx1, .param .u32 p_rx2, .param .u32 p_rx3, "
        ".param .u32 p_rx4, .param .u32 p_rx5, .param .u32 p_rx6, .param .u32 p_rx7, "
        ".param .u32 p_hot_x, .param .u32 p_hot_y, .param .u32 p_cur_j, .param .u32 p_cur_eps_in, .param .u32 p_eps_out)"
    )
    b.open_scope()
    b.emit(".reg .u64 lut, w_meta, w_hot128, w_jlog64, w_rare, dp_out, addr, cnt_addr, off64;")
    b.emit(".reg .u32 sched_L, k_br_mask, dp_hi, dp_lo, mdp_hi, mdp_lo, en_mdp, stride, idx, phase;")
    b.emit(".reg .u32 rx0,rx1,rx2,rx3,rx4,rx5,rx6,rx7, hot_x, hot_y, cur_j, cur_eps_in, eps_out;")
    b.emit(".reg .u32 is_full, is_micro, slot, ret_v, dummy, sa0, sa1, sa2, sa3, jlx, jly, sub, code, cj, cn;")
    b.emit(".reg .pred p0, p1, p_full;")

    b.emit("ld.param.u32 sched_L, [p_sched_L]; ld.param.u32 k_br_mask, [p_k_br_mask];")
    b.emit("ld.param.u32 dp_hi, [p_dp_hi]; ld.param.u32 dp_lo, [p_dp_lo];")
    b.emit("ld.param.u32 mdp_hi, [p_mdp_hi]; ld.param.u32 mdp_lo, [p_mdp_lo]; ld.param.u32 en_mdp, [p_en_mdp];")
    b.emit("ld.param.u64 lut, [p_lut]; ld.param.u64 w_meta, [p_w_meta]; ld.param.u64 w_hot128, [p_w_hot128];")
    b.emit("ld.param.u64 w_jlog64, [p_w_jlog64]; ld.param.u64 w_rare, [p_w_rare]; ld.param.u64 dp_out, [p_dp_out];")
    b.emit("ld.param.u32 stride, [p_stride]; ld.param.u32 idx, [p_idx]; ld.param.u32 phase, [p_phase];")
    for i in range(8):
        b.emit(f"ld.param.u32 rx{i}, [p_rx{i}];")
    b.emit("ld.param.u32 hot_x, [p_hot_x]; ld.param.u32 hot_y, [p_hot_y];")
    b.emit("ld.param.u32 cur_j, [p_cur_j]; ld.param.u32 cur_eps_in, [p_cur_eps_in]; ld.param.u32 eps_out, [p_eps_out];")
    b.emit("mov.u32 ret_v, 0;")

    # is_full = (rx5 < dp_hi) || (rx5 == dp_hi && rx4 < dp_lo)
    b.emit("setp.lt.u32 p_full, rx5, dp_hi;")
    b.emit("setp.eq.u32 p0, rx5, dp_hi; setp.lt.and.u32 p0, rx4, dp_lo, p0;")
    b.emit("or.pred p_full, p_full, p0;")
    b.emit("selp.u32 is_full, 1, 0, p_full;")
    b.emit("@p_full bra L_dpm2_hit;")
    b.emit("setp.eq.u32 p0, en_mdp, 0; @p0 bra L_dpm2_ret;")
    b.emit("setp.lt.u32 p1, rx5, mdp_hi;")
    b.emit("setp.eq.u32 p0, rx5, mdp_hi; setp.lt.and.u32 p0, rx4, mdp_lo, p0;")
    b.emit("or.pred p1, p1, p0;")
    b.emit("@!p1 bra L_dpm2_ret;")

    b.emit("L_dpm2_hit:")
    b.emit("xor.b32 is_micro, is_full, 1;")
    b.emit("setp.ne.u32 p0, is_micro, 0; @p0 bra L_dpm2_micro;")
    b.emit(f"add.u64 cnt_addr, dp_out, {RING_DP_COUNT};")
    emit_reserve_bounded_slot(b, "slot", "cnt_addr", KNG_FULL_DP_RING_CAP)
    b.emit(f"setp.lt.u32 p0, slot, {KNG_FULL_DP_RING_CAP}; @p0 bra L_dpm2_accum;")
    b.emit(f"add.u64 cnt_addr, dp_out, {RING_PAD1}; atom.global.add.u32 dummy, [cnt_addr], 1;")
    b.emit("bra L_dpm2_ret;")

    b.emit("L_dpm2_micro:")
    b.emit(f"add.u64 cnt_addr, dp_out, {RING_MICRO_COUNT};")
    emit_reserve_bounded_slot(b, "slot", "cnt_addr", KNG_MICRO_DP_RING_CAP)
    b.emit(f"setp.ge.u32 p0, slot, {KNG_MICRO_DP_RING_CAP}; @p0 bra L_dpm2_ret;")
    b.emit(f"add.u32 slot, slot, {KNG_FULL_DP_RING_CAP};")

    b.emit("L_dpm2_accum:")
    b.emit("mul.wide.u32 off64, idx, 16; add.u64 addr, w_hot128, off64;")
    b.emit("ld.global.v4.u32 {sa0, sa1, sa2, sa3}, [addr];")

    def emit_add_jlog5() -> None:
        b.emit("and.b32 cj, jlx, 0x3f; shr.u32 cn, jlx, 9; and.b32 cn, cn, 1;")
        emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
        b.emit("shr.u32 code, jlx, 10; and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
        emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
        b.emit("shr.u32 code, jlx, 20; and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
        emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
        b.emit("shf.r.clamp.b32 code, jlx, jly, 30; and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
        emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
        b.emit("shr.u32 code, jly, 8; and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
        emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")

    b.emit("setp.lt.u32 p0, phase, 5; @p0 bra L_dpm2_p10;")
    b.emit("mul.wide.u32 off64, idx, 8; add.u64 addr, w_jlog64, off64;")
    b.emit("ld.global.v2.u32 {jlx, jly}, [addr];")
    emit_add_jlog5()

    b.emit("L_dpm2_p10:")
    b.emit("setp.lt.u32 p0, phase, 10; @p0 bra L_dpm2_sub;")
    b.emit("add.u32 code, stride, idx; mul.wide.u32 off64, code, 8; add.u64 addr, w_jlog64, off64;")
    b.emit("ld.global.v2.u32 {jlx, jly}, [addr];")
    emit_add_jlog5()

    b.emit("L_dpm2_sub:")
    b.emit("rem.u32 sub, phase, 5;")
    b.emit("setp.lt.u32 p0, sub, 1; @p0 bra L_dpm2_cur;")
    b.emit("and.b32 cj, hot_y, 0x3f; shr.u32 cn, hot_y, 9; and.b32 cn, cn, 1;")
    emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
    b.emit("setp.lt.u32 p0, sub, 2; @p0 bra L_dpm2_cur;")
    b.emit("shr.u32 code, hot_y, 10; and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
    emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
    b.emit("setp.lt.u32 p0, sub, 3; @p0 bra L_dpm2_cur;")
    b.emit("shr.u32 code, hot_y, 20; and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
    emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")
    b.emit("setp.lt.u32 p0, sub, 4; @p0 bra L_dpm2_cur;")
    b.emit("shr.u32 code, hot_y, 30; shr.u32 cj, hot_x, 24; shl.b32 cj, cj, 2; or.b32 code, code, cj;")
    b.emit("and.b32 cj, code, 0x3f; shr.u32 cn, code, 9; and.b32 cn, cn, 1;")
    emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cj", "cn")

    b.emit("L_dpm2_cur:")
    emit_add_lut_jump_u128_inline(b, ["sa0", "sa1", "sa2", "sa3"], "lut", "cur_j", "cur_eps_in")

    emit_s192_reconstruct_and_write_dp(
        b, "w_meta", "w_rare", "dp_out", "stride", "idx", "sched_L", "k_br_mask",
        [f"rx{i}" for i in range(8)], ["sa0", "sa1", "sa2", "sa3"], "eps_out", "slot", "is_micro"
    )
    b.emit("mov.u32 ret_v, is_full;")

    b.emit("L_dpm2_ret:")
    b.emit("st.param.u32 [p_ret], ret_v;")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_fn_flush_jlog15_cold(b: PtxBuilder) -> None:
    """Cold j_phase==14 flush of 15 jump codes into w_hot128[idx] (0B spills; keeps L_m4_s_loop <32 KiB L1I!).

    Reads 16-byte packed s_jm[j] via single LDS.U.128. Returns died=1 on overflow (leaving w_hot128
    untouched); otherwise stores updated sa0..sa3 into w_hot128[idx] when p_do_store != 0 and returns 0.
    """
    b.emit(
        ".func (.param .u32 p_died) fn_flush_jlog15_cold("
        ".param .u64 p_s_jm, .param .u64 p_w_hot128, .param .u64 p_w_jlog64, "
        ".param .u32 p_stride, .param .u32 p_idx, .param .u32 p_hot_x, .param .u32 p_hot_y, "
        ".param .u32 p_cur_code, .param .u32 p_do_store)"
    )
    b.open_scope()
    b.emit(".reg .u64 s_jm_g, s_jm_s, w_hot128, w_jlog64, h_addr, j_addr, off64, jm_a, pol_first;")
    b.emit(".reg .u32 stride, idx, hot_x, hot_y, cur_code, do_store, died;")
    b.emit(".reg .u32 sa0, sa1, sa2, sa3, jlx, jly, word_idx, k_idx, code, cj, cn, sm, cf, m0, m1, m2, m3, t0, t1;")
    b.emit(".reg .pred p0;")

    b.emit("ld.param.u64 s_jm_g, [p_s_jm]; cvta.to.shared.u64 s_jm_s, s_jm_g;")
    b.emit("ld.param.u64 w_hot128, [p_w_hot128]; ld.param.u64 w_jlog64, [p_w_jlog64];")
    b.emit("ld.param.u32 stride, [p_stride]; ld.param.u32 idx, [p_idx];")
    b.emit("ld.param.u32 hot_x, [p_hot_x]; ld.param.u32 hot_y, [p_hot_y];")
    b.emit("ld.param.u32 cur_code, [p_cur_code]; ld.param.u32 do_store, [p_do_store];")

    b.emit("mul.wide.u32 off64, idx, 16; add.u64 h_addr, w_hot128, off64;")
    if b.sm >= 80:
        b.emit("createpolicy.fractional.L2::evict_first.b64 pol_first, 1.0;")
        b.emit("ld.global.cs.L2::cache_hint.v4.u32 {sa0, sa1, sa2, sa3}, [h_addr], pol_first;")
    else:
        b.emit("ld.global.cs.v4.u32 {sa0, sa1, sa2, sa3}, [h_addr];")

    def emit_add_code_reg(c_reg: str) -> None:
        l_sk = b.lbl("fj_sk")
        b.emit(f"and.b32 cj, {c_reg}, 0x3f; setp.ge.u32 p0, cj, {KNG_LUT_TOT}; @p0 bra {l_sk};")
        b.emit(f"shr.u32 cn, {c_reg}, 9; and.b32 cn, cn, 1; neg.s32 sm, cn;")
        b.emit("mul.wide.u32 off64, cj, 16; add.u64 jm_a, s_jm_s, off64;")
        b.emit("ld.shared.v4.u32 {m0, m1, m2, m3}, [jm_a];")
        b.emit("xor.b32 m0, m0, sm; xor.b32 m1, m1, sm; xor.b32 m2, m2, sm; xor.b32 m3, m3, sm;")
        b.emit("add.cc.u32  cf, sm, 1;")
        b.emit("addc.cc.u32 sa0, sa0, m0; addc.cc.u32 sa1, sa1, m1; addc.cc.u32 sa2, sa2, m2; addc.u32 sa3, sa3, m3;")
        b.emit(f"{l_sk}:")

    # Rolled 2 x 5-code loop over w_jlog64[idx] and w_jlog64[stride + idx]
    b.emit("mul.wide.u32 off64, idx, 8; add.u64 j_addr, w_jlog64, off64;")
    b.emit("mov.u32 word_idx, 0;")
    b.emit("L_fj_wloop:")
    if b.sm >= 80:
        b.emit("ld.global.cs.L2::cache_hint.v2.u32 {jlx, jly}, [j_addr], pol_first;")
    else:
        b.emit("ld.global.cs.v2.u32 {jlx, jly}, [j_addr];")
    b.emit("mov.u32 k_idx, 0;")
    b.emit("L_fj_kloop:")
    b.emit("and.b32 code, jlx, 1023;")
    emit_add_code_reg("code")
    b.emit("shf.r.clamp.b32 jlx, jlx, jly, 10; shr.u32 jly, jly, 10;")
    b.emit("add.u32 k_idx, k_idx, 1; setp.lt.u32 p0, k_idx, 5; @p0 bra L_fj_kloop;")
    b.emit("mul.wide.u32 off64, stride, 8; add.u64 j_addr, j_addr, off64;")
    b.emit("add.u32 word_idx, word_idx, 1; setp.lt.u32 p0, word_idx, 2; @p0 bra L_fj_wloop;")

    # Rolled 4-code loop over (hot_y, hot_x>>24)
    b.emit("mov.u32 jlx, hot_y; shr.u32 jly, hot_x, 24; mov.u32 k_idx, 0;")
    b.emit("L_fj_hloop:")
    b.emit("and.b32 code, jlx, 1023;")
    emit_add_code_reg("code")
    b.emit("shf.r.clamp.b32 jlx, jlx, jly, 10; shr.u32 jly, jly, 10;")
    b.emit("add.u32 k_idx, k_idx, 1; setp.lt.u32 p0, k_idx, 4; @p0 bra L_fj_hloop;")

    # 15th code (cur_code: j=63 if bounced -> naturally skipped!)
    emit_add_code_reg("cur_code")

    b.emit("add.u32 t0, sa3, 0x3fffffff; setp.gt.u32 p0, t0, 0x7ffffffe; selp.u32 died, 1, 0, p0;")
    b.emit("@p0 bra L_fj_ret;")
    b.emit("setp.eq.u32 p0, do_store, 0; @p0 bra L_fj_ret;")
    if b.sm >= 80:
        b.emit("st.global.cs.L2::cache_hint.v4.u32 [h_addr], {sa0, sa1, sa2, sa3}, pol_first;")
    else:
        b.emit("st.global.wt.v4.u32 [h_addr], {sa0, sa1, sa2, sa3};")
    b.emit("L_fj_ret:")
    b.emit("st.param.u32 [p_died], died;")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


def emit_fn_step_canon_or_rare_cold(b: PtxBuilder) -> None:
    """Exact match to step_canon_or_rare_cold (cuda_backend.cu L4093..4283).
    p_pack = mode[2:0] | (j_next[5:0] << 8) | (esc_att[1:0] << 16) | (do_rare[0] << 24)
    Packing 4 small args into 1 .u32 keeps total param words <= 13 -> 0 B spill loads on sm_61/70!"""
    b.emit(
        ".func (.param .u32 p_ret) fn_step_canon_or_rare_cold("
        ".param .u64 p_max_ticks, .param .u64 p_w_meta, .param .u64 p_w_rare, .param .u64 p_dp_out, "
        ".param .u32 p_stride, .param .u32 p_idx, .param .u32 p_pack, "
        ".param .u32 p_x0, .param .u32 p_x1)"
    )
    b.open_scope()
    b.emit(".reg .u64 max_ticks, w_meta, w_rare, dp_out, r0_addr, r1_addr, m_addr, stride64, idx64, off64;")
    b.emit(".reg .u64 st64, tort_s, tort_f, trl, hist, t64, pol_first;")
    b.emit(".reg .u32 stride, idx, pack, mode, j_next, esc_att, cur_x0, cur_x1, do_rare;")
    b.emit(".reg .u32 st_lo, st_hi, next_mode, j_out, ret_v, dummy;")
    b.emit(".reg .u32 r0x, r0y, r0z, r0w, r1x, r1y, r1z, r1w;")
    b.emit(".reg .u32 cy_steps, reentry, blam, bpow, bpow_lim, write_r0, h21, h0, h1, h2, t0, t1;")
    b.emit(".reg .pred p0, p1, p2;")

    b.emit("ld.param.u64 max_ticks, [p_max_ticks]; ld.param.u64 w_meta, [p_w_meta];")
    b.emit("ld.param.u64 w_rare, [p_w_rare]; ld.param.u64 dp_out, [p_dp_out];")
    b.emit("ld.param.u32 stride, [p_stride]; ld.param.u32 idx, [p_idx]; ld.param.u32 pack, [p_pack];")
    b.emit("ld.param.u32 cur_x0, [p_x0]; ld.param.u32 cur_x1, [p_x1];")
    b.emit("and.b32 mode, pack, 7;")
    b.emit("shr.u32 j_next, pack, 8; and.b32 j_next, j_next, 0x3f;")
    b.emit("shr.u32 esc_att, pack, 16; and.b32 esc_att, esc_att, 3;")
    b.emit("shr.u32 do_rare, pack, 24; and.b32 do_rare, do_rare, 1;")

    # st64 = kng_wh_state64(cur_x0, cur_x1, j_next, esc_att)
    b.emit("and.b32 t0, cur_x0, 0xfffffe00;")
    b.emit("and.b32 t1, esc_att, 3; shl.b32 t1, t1, 7; or.b32 t0, t0, t1;")
    b.emit("and.b32 t1, j_next, 0x7f; or.b32 st_lo, t0, t1;")
    b.emit("mov.u32 st_hi, cur_x1;")
    b.emit("mov.b64 st64, {st_lo, st_hi};")
    b.emit("mov.u32 next_mode, mode; mov.u32 j_out, j_next;")

    b.emit("cvt.u64.u32 stride64, stride; cvt.u64.u32 idx64, idx;")
    b.emit("shl.b64 off64, idx64, 4; add.u64 r0_addr, w_rare, off64;")
    b.emit("add.u64 off64, stride64, idx64; shl.b64 off64, off64, 4; add.u64 r1_addr, w_rare, off64;")

    if b.sm >= 80:
        b.emit("createpolicy.fractional.L2::evict_first.b64 pol_first, 1.0;")
        ld_r0 = "ld.global.cs.L2::cache_hint.v4.u32 {r0x, r0y, r0z, r0w}, [r0_addr], pol_first;"
        ld_r1 = "ld.global.cs.L2::cache_hint.v4.u32 {r1x, r1y, r1z, r1w}, [r1_addr], pol_first;"
        def st_r0(x: str, y: str, z: str, w: str) -> str:
            return f"st.global.cs.L2::cache_hint.v4.u32 [r0_addr], {{{x}, {y}, {z}, {w}}}, pol_first;"
        def st_r1(x: str, y: str, z: str, w: str) -> str:
            return f"st.global.cs.L2::cache_hint.v4.u32 [r1_addr], {{{x}, {y}, {z}, {w}}}, pol_first;"
    else:
        ld_r0 = "ld.global.cg.v4.u32 {r0x, r0y, r0z, r0w}, [r0_addr];"
        ld_r1 = "ld.global.cg.v4.u32 {r1x, r1y, r1z, r1w}, [r1_addr];"
        def st_r0(x: str, y: str, z: str, w: str) -> str:
            return f"st.global.cg.v4.u32 [r0_addr], {{{x}, {y}, {z}, {w}}};"
        def st_r1(x: str, y: str, z: str, w: str) -> str:
            return f"st.global.cg.v4.u32 [r1_addr], {{{x}, {y}, {z}, {w}}};"

    b.emit(ld_r0)
    b.emit(ld_r1)

    # ---- Case KNG_MODE_CANON_ESC (4) ----
    b.emit(f"setp.ne.u32 p0, mode, {KNG_MODE_CANON_ESC}; @p0 bra L_cr_find;")
    b.emit("setp.eq.u32 p0, do_rare, 0; @p0 bra L_cr_esc_store;")
    b.emit("mov.b64 trl, {r1y, r1z}; add.u64 trl, trl, 1;")
    b.emit("setp.gt.u64 p0, max_ticks, 0; setp.ge.and.u64 p0, trl, max_ticks, p0;")
    b.emit("@p0 bra L_cr_ovf_dead;")
    b.emit("mov.b64 {r1y, r1z}, trl;")
    b.emit("L_cr_esc_store:")
    b.emit("shr.u32 reentry, r1x, 16; and.b32 reentry, reentry, 31;")
    b.emit("shl.b32 t0, reentry, 16; or.b32 t0, t0, 0x08000000;")
    b.emit(st_r0("st_lo", "st_hi", "st_lo", "st_hi"))
    b.emit(st_r1("t0", "r1y", "r1z", "0"))
    b.emit(f"mov.u32 next_mode, {KNG_MODE_NORM}; bra L_cr_ret;")

    # ---- Case KNG_MODE_CANON_FIND (1) ----
    b.emit("L_cr_find:")
    b.emit(f"setp.ne.u32 p0, mode, {KNG_MODE_CANON_FIND}; @p0 bra L_cr_seek;")
    b.emit("and.b32 cy_steps, r1x, 0xffff; add.u32 cy_steps, cy_steps, 1;")
    b.emit("shr.u32 reentry, r1x, 16; and.b32 reentry, reentry, 31;")
    b.emit("mov.b64 tort_s, {r0x, r0y}; mov.b64 tort_f, {r0z, r0w};")
    b.emit("setp.ge.u64 p0, st64, tort_f; @p0 bra L_cr_find_eq;")
    b.emit("mov.u64 tort_f, st64; mov.u32 r0z, st_lo; mov.u32 r0w, st_hi;")
    b.emit("L_cr_find_eq:")
    b.emit("setp.ne.u64 p0, st64, tort_s; @p0 bra L_cr_find_neq;")
    # Load 63-bit history from w_meta[RARE_7], w_meta[RARE_8]
    b.emit(f"mad.lo.u64 off64, stride64, {KNG_META_RARE_7}, idx64; shl.b64 off64, off64, 2; add.u64 m_addr, w_meta, off64;")
    b.emit("ld.global.u32 t0, [m_addr];")
    b.emit(f"mad.lo.u64 off64, stride64, {KNG_META_RARE_8}, idx64; shl.b64 off64, off64, 2; add.u64 m_addr, w_meta, off64;")
    b.emit("ld.global.u32 t1, [m_addr];")
    b.emit("mov.b64 hist, {t0, t1};")
    b.emit("shr.u64 t64, tort_f, 21; xor.b64 t64, tort_f, t64;")
    b.emit("shr.u64 off64, tort_f, 42; xor.b64 t64, t64, off64;")
    b.emit("cvt.u32.u64 h21, t64; and.b32 h21, h21, 0x1fffff; or.b32 h21, h21, 1;")
    b.emit("cvt.u32.u64 h0, hist; and.b32 h0, h0, 0x1fffff;")
    b.emit("shr.u64 t64, hist, 21; cvt.u32.u64 h1, t64; and.b32 h1, h1, 0x1fffff;")
    b.emit("shr.u64 t64, hist, 42; cvt.u32.u64 h2, t64; and.b32 h2, h2, 0x1fffff;")
    b.emit("setp.eq.u32 p0, h21, h0; setp.eq.or.u32 p0, h21, h1, p0; setp.eq.or.u32 p0, h21, h2, p0;")
    b.emit("add.u32 t0, reentry, 1; and.b32 t0, t0, 31; selp.u32 reentry, t0, 0, p0;")
    b.emit("setp.eq.u32 p0, h21, h0; @p0 bra L_cr_find_hist_done;")
    b.emit("shl.b64 hist, hist, 21; cvt.u64.u32 t64, h21; or.b64 hist, hist, t64;")
    b.emit("and.b64 hist, hist, 0x7fffffffffffffff;")
    b.emit("mov.b64 {t0, t1}, hist;")
    b.emit(f"mad.lo.u64 off64, stride64, {KNG_META_RARE_7}, idx64; shl.b64 off64, off64, 2; add.u64 m_addr, w_meta, off64;")
    b.emit("st.global.u32 [m_addr], t0;")
    b.emit(f"mad.lo.u64 off64, stride64, {KNG_META_RARE_8}, idx64; shl.b64 off64, off64, 2; add.u64 m_addr, w_meta, off64;")
    b.emit("st.global.u32 [m_addr], t1;")
    b.emit("L_cr_find_hist_done:")
    b.emit("setp.eq.u64 p0, st64, tort_f;")
    b.emit(f"selp.u32 next_mode, {KNG_MODE_CANON_ESC}, {KNG_MODE_CANON_SEEK}, p0;")
    b.emit("selp.u32 cy_steps, cy_steps, 0, p0;")
    b.emit("and.b32 t0, cy_steps, 0xffff; shl.b32 t1, reentry, 16; or.b32 r1x, t0, t1;")
    b.emit("bra L_cr_find_tail;")

    b.emit("L_cr_find_neq:")
    b.emit("setp.lt.u32 p0, cy_steps, 512; @p0 bra L_cr_find_cont;")
    b.emit(f"mov.u32 next_mode, {KNG_MODE_NORM};")
    b.emit("mov.u32 r0x, st_lo; mov.u32 r0y, st_hi; mov.u32 r0z, st_lo; mov.u32 r0w, st_hi;")
    b.emit("shl.b32 t0, reentry, 16; or.b32 r1x, t0, 0x08000000;")
    b.emit("bra L_cr_find_tail;")

    b.emit("L_cr_find_cont:")
    b.emit("and.b32 t0, cy_steps, 0xffff; shl.b32 t1, reentry, 16; or.b32 r1x, t0, t1;")

    b.emit("L_cr_find_tail:")
    b.emit("setp.eq.u32 p0, do_rare, 0; @p0 bra L_cr_find_brent;")
    b.emit("mov.b64 trl, {r1y, r1z}; add.u64 trl, trl, 1; mov.b64 {r1y, r1z}, trl;")
    b.emit("setp.gt.u64 p0, max_ticks, 0; setp.ge.and.u64 p0, trl, max_ticks, p0;")
    b.emit("@!p0 bra L_cr_find_brent;")
    b.emit(st_r0("r0x", "r0y", "r0z", "r0w"))
    b.emit(st_r1("r1x", "r1y", "r1z", "r1w"))
    b.emit("bra L_cr_ovf_dead;")

    b.emit("L_cr_find_brent:")
    b.emit(f"setp.ne.u32 p0, next_mode, {KNG_MODE_CANON_ESC}; @p0 bra L_cr_find_st;")
    b.emit(f"mul.lo.u32 t0, cur_x1, 0x2545f491; xor.b32 t0, cur_x0, t0; add.u32 t0, t0, reentry; and.b32 t0, t0, 31; add.u32 j_out, t0, {KNG_HOT_JUMP_TOT};")
    b.emit("L_cr_find_st:")
    b.emit(st_r0("r0x", "r0y", "r0z", "r0w"))
    b.emit(st_r1("r1x", "r1y", "r1z", "r1w"))
    b.emit("bra L_cr_ret;")

    # ---- Case KNG_MODE_CANON_SEEK (2) ----
    b.emit("L_cr_seek:")
    b.emit(f"setp.ne.u32 p0, mode, {KNG_MODE_CANON_SEEK}; @p0 bra L_cr_norm;")
    b.emit("and.b32 cy_steps, r1x, 0xffff; add.u32 cy_steps, cy_steps, 1;")
    b.emit("shr.u32 reentry, r1x, 16; and.b32 reentry, reentry, 31;")
    b.emit("mov.b64 tort_f, {r0z, r0w};")
    b.emit("setp.ne.u64 p0, st64, tort_f; @p0 bra L_cr_seek_neq;")
    b.emit(f"mov.u32 next_mode, {KNG_MODE_CANON_ESC};")
    b.emit("and.b32 t0, cy_steps, 0xffff; shl.b32 t1, reentry, 16; or.b32 r1x, t0, t1;")
    b.emit("bra L_cr_find_tail;")

    b.emit("L_cr_seek_neq:")
    b.emit("setp.lt.u32 p0, cy_steps, 512; @p0 bra L_cr_seek_cont;")
    b.emit(f"mov.u32 next_mode, {KNG_MODE_NORM};")
    b.emit("mov.u32 r0x, st_lo; mov.u32 r0y, st_hi; mov.u32 r0z, st_lo; mov.u32 r0w, st_hi;")
    b.emit("shl.b32 t0, reentry, 16; or.b32 r1x, t0, 0x08000000;")
    b.emit("bra L_cr_find_tail;")

    b.emit("L_cr_seek_cont:")
    b.emit("and.b32 t0, cy_steps, 0xffff; shl.b32 t1, reentry, 16; or.b32 r1x, t0, t1;")
    b.emit("bra L_cr_find_tail;")

    # ---- Case KNG_MODE_NORM (0) ----
    b.emit("L_cr_norm:")
    b.emit("setp.eq.u32 p0, do_rare, 0; @p0 bra L_cr_ret;")
    b.emit("mov.b64 trl, {r1y, r1z}; add.u64 trl, trl, 1;")
    b.emit("setp.gt.u64 p0, max_ticks, 0; setp.ge.and.u64 p0, trl, max_ticks, p0;")
    b.emit("@p0 bra L_cr_ovf_dead;")
    b.emit("and.b32 blam, r1x, 0xffff; add.u32 blam, blam, 1;")
    b.emit("shr.u32 reentry, r1x, 16; and.b32 reentry, reentry, 31;")
    b.emit("shr.u32 bpow, r1x, 27; and.b32 bpow, bpow, 31;")
    b.emit("mov.b64 tort_s, {r0x, r0y}; mov.b64 tort_f, {r0z, r0w};")
    b.emit("setp.eq.u64 p0, st64, tort_f; setp.eq.or.u64 p0, st64, tort_s, p0;")
    b.emit("@!p0 bra L_cr_norm_upd;")
    b.emit("mov.b64 {r1y, r1z}, trl; shl.b32 t0, reentry, 16;")
    b.emit(st_r0("st_lo", "st_hi", "st_lo", "st_hi"))
    b.emit(st_r1("t0", "r1y", "r1z", "0"))
    b.emit(f"mov.u32 next_mode, {KNG_MODE_CANON_FIND}; bra L_cr_ret;")

    b.emit("L_cr_norm_upd:")
    b.emit("mov.u32 write_r0, 0;")
    b.emit("and.b64 t64, trl, 7; setp.ne.u64 p0, t64, 0; @p0 bra L_cr_norm_bpow;")
    b.emit("mov.u32 r0z, st_lo; mov.u32 r0w, st_hi; mov.u32 write_r0, 1;")
    b.emit("L_cr_norm_bpow:")
    b.emit("shl.b32 bpow_lim, 1, bpow; setp.lt.u32 p0, blam, bpow_lim; @p0 bra L_cr_norm_st;")
    b.emit("mov.u32 r0x, st_lo; mov.u32 r0y, st_hi; mov.u32 write_r0, 1;")
    b.emit("setp.ge.u32 p0, bpow, 9; add.u32 t0, bpow, 1; selp.u32 bpow, 1, t0, p0;")
    b.emit("mov.u32 blam, 0;")
    b.emit("L_cr_norm_st:")
    b.emit("setp.eq.u32 p0, write_r0, 0; @p0 bra L_cr_norm_st1;")
    b.emit(st_r0("r0x", "r0y", "r0z", "r0w"))
    b.emit("L_cr_norm_st1:")
    b.emit("and.b32 t0, blam, 0xffff; shl.b32 t1, reentry, 16; or.b32 t0, t0, t1;")
    b.emit("and.b32 bpow, bpow, 31; shl.b32 bpow, bpow, 27; or.b32 t0, t0, bpow;")
    b.emit("mov.b64 {r1y, r1z}, trl;")
    b.emit(st_r1("t0", "r1y", "r1z", "0"))
    b.emit("bra L_cr_ret;")

    b.emit("L_cr_ovf_dead:")
    b.emit(f"add.u64 m_addr, dp_out, {RING_OVF_RESPAWNS}; atom.global.add.u32 dummy, [m_addr], 1;")
    b.emit(f"mov.u32 ret_v, {KNG_MODE_DEAD}; bra L_cr_exit;")

    b.emit("L_cr_ret:")
    b.emit("shl.b32 t0, j_out, 8; or.b32 ret_v, next_mode, t0;")
    b.emit("L_cr_exit:")
    b.emit("st.param.u32 [p_ret], ret_v;")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


# ============================================================================
# Shared LUT Preload, Limb-7 Sign Call, and Warp Counter Reduction Helpers
# ============================================================================

def emit_preload_lut_smem(
    b: PtxBuilder, threads: int, pack_jm_u4: bool, unified_lut: bool = False
) -> None:
    """Cooperatively loads all 52 LUT entries into s_jx_lo/hi, s_jy_lo/hi, and s_jm (or unified s_lut)."""
    l_loop = b.lbl("lut_loop")
    l_esc = b.lbl("lut_esc")
    l_br = b.lbl("lut_br")
    l_ld = b.lbl("lut_ld")
    l_done = b.lbl("lut_done")
    b.open_scope()
    b.emit(".reg .u32 _k, _e, _x0,_x1,_x2,_x3,_x4,_x5,_x6,_x7, _y0,_y1,_y2,_y3,_y4,_y5,_y6,_y7, _m0,_m1,_m2,_m3;")
    b.emit(".reg .u64 _lut, _ax, _ay, _am, _off, _so;")
    b.emit(".reg .pred _p;")
    b.emit("ld.param.u64 _lut, [p_lut];")
    b.emit("mov.u32 _k, %tid.x;")
    b.emit(f"{l_loop}:")
    b.emit(f"setp.ge.u32 _p, _k, {KNG_LUT_TOT}; @_p bra {l_done};")
    b.emit(f"setp.ge.u32 _p, _k, {KNG_JUMP_COUNT}; @_p bra {l_esc};")
    b.emit("mul.wide.u32 _off, _k, 32; add.u64 _ax, _lut, _off;")
    b.emit(f"add.u64 _ay, _ax, {4096 * 4};")
    b.emit(f"mul.wide.u32 _off, _k, 16; add.u64 _am, _lut, {8192 * 4}; add.u64 _am, _am, _off;")
    b.emit(f"bra {l_ld};")

    b.emit(f"{l_esc}:")
    b.emit(f"setp.ge.u32 _p, _k, {KNG_HOT_JUMP_TOT}; @_p bra {l_br};")
    b.emit(f"sub.u32 _e, _k, {KNG_JUMP_COUNT};")
    b.emit(f"mul.wide.u32 _off, _e, 32; add.u64 _ax, _lut, {10240 * 4}; add.u64 _ax, _ax, _off;")
    b.emit(f"add.u64 _ay, _ax, {(10752 - 10240) * 4};")
    b.emit(f"mul.wide.u32 _off, _e, 16; add.u64 _am, _lut, {11264 * 4}; add.u64 _am, _am, _off;")
    b.emit(f"bra {l_ld};")

    b.emit(f"{l_br}:")
    b.emit(f"sub.u32 _e, _k, {KNG_HOT_JUMP_TOT};")
    b.emit(f"mul.wide.u32 _off, _e, 32; add.u64 _ax, _lut, {11520 * 4}; add.u64 _ax, _ax, _off;")
    b.emit(f"add.u64 _ay, _ax, {(11776 - 11520) * 4};")
    b.emit(f"mul.wide.u32 _off, _e, 16; add.u64 _am, _lut, {12032 * 4}; add.u64 _am, _am, _off;")

    b.emit(f"{l_ld}:")
    b.emit("ld.global.v4.u32 {_x0,_x1,_x2,_x3}, [_ax];    ld.global.v4.u32 {_x4,_x5,_x6,_x7}, [_ax+16];")
    b.emit("ld.global.v4.u32 {_y0,_y1,_y2,_y3}, [_ay];    ld.global.v4.u32 {_y4,_y5,_y6,_y7}, [_ay+16];")
    b.emit("ld.global.v4.u32 {_m0,_m1,_m2,_m3}, [_am];")
    b.emit("mul.wide.u32 _so, _k, 16;")
    if unified_lut:
        b.emit("mov.u64 _ax, s_lut; add.u64 _ax, _ax, _so;")
        b.emit("st.shared.v4.u32 [_ax+0],    {_x0,_x1,_x2,_x3};")
        b.emit("st.shared.v4.u32 [_ax+832],  {_x4,_x5,_x6,_x7};")
        b.emit("st.shared.v4.u32 [_ax+1664], {_y0,_y1,_y2,_y3};")
        b.emit("st.shared.v4.u32 [_ax+2496], {_y4,_y5,_y6,_y7};")
        b.emit("st.shared.v4.u32 [_ax+3328], {_m0,_m1,_m2,_m3};")
    else:
        b.emit("mov.u64 _ax, s_jx_lo; add.u64 _ax, _ax, _so; st.shared.v4.u32 [_ax], {_x0,_x1,_x2,_x3};")
        b.emit("mov.u64 _ax, s_jx_hi; add.u64 _ax, _ax, _so; st.shared.v4.u32 [_ax], {_x4,_x5,_x6,_x7};")
        b.emit("mov.u64 _ay, s_jy_lo; add.u64 _ay, _ay, _so; st.shared.v4.u32 [_ay], {_y0,_y1,_y2,_y3};")
        b.emit("mov.u64 _ay, s_jy_hi; add.u64 _ay, _ay, _so; st.shared.v4.u32 [_ay], {_y4,_y5,_y6,_y7};")
        if pack_jm_u4:
            b.emit("mov.u64 _am, s_jm; add.u64 _am, _am, _so; st.shared.v4.u32 [_am], {_m0,_m1,_m2,_m3};")
        else:
            b.emit("mul.wide.u32 _so, _k, 4; mov.u64 _am, s_jm; add.u64 _am, _am, _so;")
            b.emit(f"st.shared.u32 [_am+{0 * KNG_LUT_TOT * 4}], _m0;")
            b.emit(f"st.shared.u32 [_am+{1 * KNG_LUT_TOT * 4}], _m1;")
            b.emit(f"st.shared.u32 [_am+{2 * KNG_LUT_TOT * 4}], _m2;")
            b.emit(f"st.shared.u32 [_am+{3 * KNG_LUT_TOT * 4}], _m3;")
    b.emit(f"add.u32 _k, _k, {threads};")
    b.emit(f"bra {l_loop};")
    b.emit(f"{l_done}:")
    b.emit("bar.sync 0;")
    b.close_scope()


def emit_ld_smem_fe(b: PtxBuilder, dst: Sequence[str], sym_lo: str, sym_hi: str, j_reg: str) -> None:
    b.open_scope()
    b.emit(".reg .u64 _o, _a;")
    b.emit(f"mul.wide.u32 _o, {j_reg}, 16;")
    b.emit(f"mov.u64 _a, {sym_lo}; add.u64 _a, _a, _o; ld.shared.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [_a];")
    b.emit(f"mov.u64 _a, {sym_hi}; add.u64 _a, _a, _o; ld.shared.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [_a];")
    b.close_scope()


def emit_ld_smem_fe_off(
    b: PtxBuilder, dst: Sequence[str], addr_reg: str, off_lo: int, off_hi: int
) -> None:
    b.emit(f"ld.shared.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{addr_reg}+{off_lo}];")
    b.emit(f"ld.shared.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{addr_reg}+{off_hi}];")


def emit_ld_smem_fe_unified(
    b: PtxBuilder, dst: Sequence[str], j_reg: str, off_lo: int, off_hi: int
) -> None:
    b.open_scope()
    b.emit(".reg .u64 _o, _a;")
    b.emit(f"mul.wide.u32 _o, {j_reg}, 16; mov.u64 _a, s_lut; add.u64 _a, _a, _o;")
    emit_ld_smem_fe_off(b, dst, "_a", off_lo, off_hi)
    b.close_scope()


def emit_ld_smem_jy7(b: PtxBuilder, dst_reg: str, j_reg: str) -> None:
    """Loads ONLY limb 7 (32-bit word) of jy[j] from s_jy_hi[j].w (1 LDS.32 instead of 2 LDS.128!)."""
    b.open_scope()
    b.emit(".reg .u64 _o, _a;")
    b.emit(f"mul.wide.u32 _o, {j_reg}, 16; mov.u64 _a, s_jy_hi; add.u64 _a, _a, _o;")
    b.emit(f"ld.shared.u32 {dst_reg}, [_a+12];")
    b.close_scope()


def emit_limb7_sign(
    b: PtxBuilder,
    r_sgn: str,
    jy7_reg: str,
    jt_reg: str,
    a: Sequence[str],
    c: Sequence[str],
    threads: int,
    addr_jt_reg: str = "",
) -> None:
    """20-IMAD carry-free Limb-7 MSB sign oracle (only jy7 on fast path!) + cold fallback."""
    l_cold = b.lbl("l7_cold")
    l_done = b.lbl("l7_done")
    b.open_scope()
    b.emit(".reg .u32 _w7, _p77l, _p77h, _chk, _ct, _ti, _ib;")
    b.emit(".reg .u64 _slot, _fbs;")
    b.emit(".reg .pred _pc;")
    b.emit(f"mov.u32    _w7, {jy7_reg};")
    for i in range(8):
        b.emit(f"mad.lo.u32 _w7, {a[i]}, {c[7 - i]}, _w7;")
    for i in range(7):
        b.emit(f"mad.hi.u32 _w7, {a[i]}, {c[6 - i]}, _w7;")
    b.emit(f"mad.hi.u32 _w7, {a[6]}, {c[7]}, _w7;")
    b.emit(f"mad.hi.u32 _w7, {a[7]}, {c[6]}, _w7;")
    b.emit(f"mul.lo.u32 _p77l, {a[7]}, {c[7]};")
    b.emit(f"mul.hi.u32 _p77h, {a[7]}, {c[7]};")
    b.emit("add.u32    _w7, _w7, _p77l;")
    b.emit("mad.lo.u32 _w7, _p77h, 977, _w7;")
    b.emit("mad.hi.u32 _w7, _p77l, 977, _w7;")

    b.emit("add.u32    _chk, _w7, 2048;")
    b.emit("and.b32    _chk, _chk, 0x7fffffff;")
    b.emit("setp.le.u32 _pc, _chk, 2048;")
    b.emit(f"@_pc bra {l_cold};")
    b.emit("setp.ge.u32 _pc, _w7, 0x80000000;")
    b.emit(f"selp.s32   {r_sgn}, 1, -1, _pc;")
    b.emit(f"bra {l_done};")

    b.emit(f"{l_cold}:")
    b.open_scope()
    b.emit(".reg .u32 _j0,_j1,_j2,_j3,_j4,_j5,_j6,_j7;")
    if addr_jt_reg:
        emit_ld_smem_fe_off(b, [f"_j{i}" for i in range(8)], addr_jt_reg, 1664, 2496)
    else:
        emit_ld_smem_fe(b, [f"_j{i}" for i in range(8)], "s_jy_lo", "s_jy_hi", jt_reg)
    b.emit(f"ld.param.u64 _fbs, [params+{P_OFF['wh_fb_scratch']}];")
    b.emit(f"mov.u32 _ct, %ctaid.x; mov.u32 _ti, %tid.x; mad.lo.u32 _ib, _ct, {threads}, _ti;")
    b.emit("mul.wide.u32 _slot, _ib, 96; add.u64 _slot, _fbs, _slot;")
    b.emit("st.global.v4.u32 [_slot+0],  {_j0,_j1,_j2,_j3};")
    b.emit("st.global.v4.u32 [_slot+16], {_j4,_j5,_j6,_j7};")
    b.close_scope()
    b.emit(f"st.global.v4.u32 [_slot+32], {{{a[0]},{a[1]},{a[2]},{a[3]}}};")
    b.emit(f"st.global.v4.u32 [_slot+48], {{{a[4]},{a[5]},{a[6]},{a[7]}}};")
    b.emit(f"st.global.v4.u32 [_slot+64], {{{c[0]},{c[1]},{c[2]},{c[3]}}};")
    b.emit(f"st.global.v4.u32 [_slot+80], {{{c[4]},{c[5]},{c[6]},{c[7]}}};")
    b.emit("{")
    b.emit("    .param .u64 _ps; .param .s32 _pr;")
    b.emit("    st.param.u64 [_ps], _slot;")
    b.emit("    call (_pr), fn_limb7_fallback, (_ps);")
    b.emit(f"    ld.param.s32 {r_sgn}, [_pr];")
    b.emit("}")
    b.emit(f"{l_done}:")
    b.close_scope()


def emit_warp_reduce_counters(b: PtxBuilder) -> None:
    """Warp-level counter reduction and lane-0 global atomicAdd into dp_out."""
    b.open_scope()
    b.emit(".reg .u32 _esc, _br, _ord, _ovf, _t, _lane, _dum;")
    b.emit(".reg .u64 _dp, _a;")
    b.emit(".reg .pred _p;")
    b.emit("and.b32 _esc, loc_eb, 0xffff;")
    b.emit("shr.u32 _br,  loc_eb, 16;")
    b.emit("sub.u32 _ord, loc_tot, _esc; sub.u32 _ord, _ord, _br;")
    b.emit("mov.u32 _ovf, loc_ovf;")
    for sh in (16, 8, 4, 2, 1):
        b.emit(f"shfl.sync.down.b32 _t, _ord, {sh}, 0x1f, 0xffffffff; add.u32 _ord, _ord, _t;")
        b.emit(f"shfl.sync.down.b32 _t, _esc, {sh}, 0x1f, 0xffffffff; add.u32 _esc, _esc, _t;")
        b.emit(f"shfl.sync.down.b32 _t, _br,  {sh}, 0x1f, 0xffffffff; add.u32 _br,  _br,  _t;")
        b.emit(f"shfl.sync.down.b32 _t, _ovf, {sh}, 0x1f, 0xffffffff; add.u32 _ovf, _ovf, _t;")
    b.emit("mov.u32 _lane, %tid.x; and.b32 _lane, _lane, 31;")
    b.emit("setp.ne.u32 _p, _lane, 0; @_p bra L_wrc_done;")
    b.emit("ld.param.u64 _dp, [p_dp_out];")
    for reg, off in (("_ord", RING_ORD_STEPS), ("_esc", RING_ESC_STEPS), ("_br", RING_BRENT_STEPS), ("_ovf", RING_OVF_RESPAWNS)):
        l_sk = b.lbl("wrc_sk")
        b.emit(f"setp.eq.u32 _p, {reg}, 0; @_p bra {l_sk};")
        b.emit(f"add.u64 _a, _dp, {off}; atom.global.add.u32 _dum, [_a], {reg};")
        b.emit(f"{l_sk}:")
    b.emit("L_wrc_done:")
    b.close_scope()


# ============================================================================
# Block Batch Inversion Helpers (m=1 full-warp 32->1, m=2/m=4 half-warp 16->1)
# ============================================================================

def emit_block_batch_inv_m1(
    b: PtxBuilder, dst: Sequence[str], val: Sequence[str], threads: int
) -> None:
    """Active-lane-gated 32->1 full-warp butterfly + 2-warp 8-way SafeGCD30."""
    num_warps = threads // 32
    inv_warps = (num_warps + 7) // 8
    l_s1 = b.lbl("bi1_s1")
    l_s2 = b.lbl("bi1_s2")
    l_s3 = b.lbl("bi1_s3")
    l_s4 = b.lbl("bi1_s4")
    l_s5 = b.lbl("bi1_s5")
    l_st = b.lbl("bi1_st")
    l_inv = b.lbl("bi1_inv")
    l_fin = b.lbl("bi1_fin")

    b.open_scope()
    b.emit(".reg .u32 _tid, _lane, _wid, _src, _ridx, _t;")
    b.emit(".reg .u64 _sr_off, _sr_g;")
    b.emit(".reg .pred _podd, _p;")
    p1 = decl_fe(b, "_p1_")
    pv = decl_fe(b, "_pv_")
    p2 = decl_fe(b, "_p2_")
    wk = decl_fe(b, "_wk_")
    pr = decl_fe(b, "_pr_")

    b.emit("mov.u32 _tid, %tid.x; and.b32 _lane, _tid, 31; shr.u32 _wid, _tid, 5;")
    b.emit("and.b32 _t, _lane, 1; setp.ne.u32 _podd, _t, 0;")

    emit_fe_shfl_xor(b, p1, val, 1)
    emit_fe_mov(b, pv, p1)
    b.emit(f"@_podd bra {l_s1};")
    emit_fe_mul(b, pv, val, p1)
    b.emit(f"{l_s1}:")

    b.emit("xor.b32 _src, _lane, 2; and.b32 _src, _src, 0xfffffffe;")
    emit_fe_shfl_idx(b, p2, pv, "_src")
    emit_fe_mov(b, wk, p2)
    b.emit("and.b32 _src, _lane, 0xfffffffe;")
    emit_fe_shfl_idx(b, pv, pv, "_src")
    b.emit("and.b32 _t, _lane, 3; setp.ne.u32 _p, _t, 3;")
    b.emit(f"@_p bra {l_s2};")
    emit_fe_mul(b, wk, pv, p2)
    b.emit(f"{l_s2}:")

    # Stage 4
    b.emit("xor.b32 _src, _lane, 4; or.b32 _src, _src, 3;")
    emit_fe_shfl_idx(b, pr, wk, "_src")
    b.emit("and.b32 _t, _lane, 1; setp.eq.u32 _p, _t, 0;")
    b.emit("and.b32 _t, _lane, 7; setp.eq.or.u32 _p, _t, 7, _p;")
    b.emit(f"@!_p bra {l_s3};")
    emit_fe_mul(b, wk, wk, pr)
    b.emit(f"{l_s3}:")

    # Stage 8
    b.emit("xor.b32 _src, _lane, 8; or.b32 _src, _src, 7;")
    emit_fe_shfl_idx(b, pr, wk, "_src")
    b.emit("and.b32 _t, _lane, 1; setp.eq.u32 _p, _t, 0;")
    b.emit("and.b32 _t, _lane, 15; setp.eq.or.u32 _p, _t, 15, _p;")
    b.emit(f"@!_p bra {l_s4};")
    emit_fe_mul(b, wk, wk, pr)
    b.emit(f"{l_s4}:")

    # Stage 16
    b.emit("xor.b32 _src, _lane, 16; or.b32 _src, _src, 15;")
    emit_fe_shfl_idx(b, pr, wk, "_src")
    b.emit("and.b32 _t, _lane, 1; setp.eq.u32 _p, _t, 0;")
    b.emit("setp.eq.or.u32 _p, _lane, 31, _p;")
    b.emit(f"@!_p bra {l_s5};")
    emit_fe_mul(b, wk, wk, pr)
    b.emit(f"{l_s5}:")

    b.emit("setp.ne.u32 _p, _lane, 31; @_p bra " + l_st + ";")
    b.emit("mul.wide.u32 _sr_off, _wid, 32; mov.u64 _sr_g, s_warp_roots; add.u64 _sr_off, _sr_g, _sr_off;")
    b.emit(f"st.shared.v4.u32 [_sr_off],    {{{wk[0]},{wk[1]},{wk[2]},{wk[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sr_off+16], {{{wk[4]},{wk[5]},{wk[6]},{wk[7]}}};")
    b.emit(f"{l_st}:")
    b.emit("bar.sync 0;")

    b.emit(f"setp.ge.u32 _p, _wid, {inv_warps}; @_p bra {l_inv};")
    b.emit("shl.b32 _ridx, _wid, 3; shr.u32 _t, _lane, 2; add.u32 _ridx, _ridx, _t;")
    b.emit("cvta.shared.u64 _sr_g, s_warp_roots;")
    b.emit("{")
    b.emit("    .param .u64 _ps; .param .u32 _pr, _pn, _pl;")
    b.emit(f"    st.param.u64 [_ps], _sr_g; st.param.u32 [_pr], _ridx; st.param.u32 [_pn], {num_warps}; st.param.u32 [_pl], _lane;")
    b.emit("    call fn_fe_inv_sg30_4L_8way_smem, (_ps, _pr, _pn, _pl);")
    b.emit("}")
    b.emit(f"{l_inv}:")
    b.emit("bar.sync 0;")

    b.emit(f"@_podd bra {l_fin};")
    b.emit("mul.wide.u32 _sr_off, _wid, 32; mov.u64 _sr_g, s_warp_roots; add.u64 _sr_off, _sr_g, _sr_off;")
    b.emit(f"ld.shared.v4.u32 {{{pr[0]},{pr[1]},{pr[2]},{pr[3]}}}, [_sr_off];")
    b.emit(f"ld.shared.v4.u32 {{{pr[4]},{pr[5]},{pr[6]},{pr[7]}}}, [_sr_off+16];")
    emit_fe_mul(b, wk, pr, wk, cold=True)
    b.emit(f"{l_fin}:")
    b.emit("and.b32 _src, _lane, 0xfffffffe;")
    emit_fe_shfl_idx(b, pr, wk, "_src")
    emit_fe_mul(b, dst, pr, p1)
    b.close_scope()


def emit_block_batch_inv_m2(
    b: PtxBuilder, dst: Sequence[str], pair_val: Sequence[str], threads: int
) -> None:
    """Active-lane-gated 16->1 half-warp butterfly + 8-way SafeGCD30 for m=2 and m=4."""
    num_warps = threads // 32
    num_hw = 2 * num_warps
    inv_warps = (num_warps + 3) // 4
    l_s2 = b.lbl("bi2_s2")
    l_s3 = b.lbl("bi2_s3")
    l_s4 = b.lbl("bi2_s4")
    l_st1 = b.lbl("bi2_st1")
    l_st_end = b.lbl("bi2_st_end")
    l_inv = b.lbl("bi2_inv")
    l_fin = b.lbl("bi2_fin")

    b.open_scope()
    b.emit(".reg .u32 _tid, _lane, _wid, _src, _ridx, _t, _hidx;")
    b.emit(".reg .u64 _sr_off, _sr_g;")
    b.emit(".reg .pred _podd, _p;")
    p2 = decl_fe(b, "_p2_")
    wk = decl_fe(b, "_wk_")
    pr = decl_fe(b, "_pr_")

    b.emit("mov.u32 _tid, %tid.x; and.b32 _lane, _tid, 31; shr.u32 _wid, _tid, 5;")
    b.emit("and.b32 _t, _lane, 1; setp.ne.u32 _podd, _t, 0;")

    emit_fe_shfl_xor(b, p2, pair_val, 2)
    emit_fe_mov(b, wk, p2)
    b.emit("and.b32 _t, _lane, 3; setp.ne.u32 _p, _t, 3;")
    b.emit(f"@_p bra {l_s2};")
    emit_fe_mul(b, wk, pair_val, p2, cold=True)
    b.emit(f"{l_s2}:")

    b.emit("xor.b32 _src, _lane, 4; or.b32 _src, _src, 3;")
    emit_fe_shfl_idx(b, pr, wk, "_src")
    b.emit("and.b32 _t, _lane, 1; setp.eq.u32 _p, _t, 0;")
    b.emit("and.b32 _t, _lane, 7; setp.eq.or.u32 _p, _t, 7, _p;")
    b.emit(f"@!_p bra {l_s3};")
    emit_fe_mul(b, wk, wk, pr, cold=True)
    b.emit(f"{l_s3}:")

    b.emit("xor.b32 _src, _lane, 8; or.b32 _src, _src, 7;")
    emit_fe_shfl_idx(b, pr, wk, "_src")
    b.emit("and.b32 _t, _lane, 1; setp.eq.u32 _p, _t, 0;")
    b.emit("and.b32 _t, _lane, 15; setp.eq.or.u32 _p, _t, 15, _p;")
    b.emit(f"@!_p bra {l_s4};")
    emit_fe_mul(b, wk, wk, pr, cold=True)
    b.emit(f"{l_s4}:")

    b.emit("setp.ne.u32 _p, _lane, 15; @_p bra " + l_st1 + ";")
    b.emit("shl.b32 _hidx, _wid, 1;")
    b.emit("mul.wide.u32 _sr_off, _hidx, 32; mov.u64 _sr_g, s_warp_roots; add.u64 _sr_off, _sr_g, _sr_off;")
    b.emit(f"st.shared.v4.u32 [_sr_off],    {{{wk[0]},{wk[1]},{wk[2]},{wk[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sr_off+16], {{{wk[4]},{wk[5]},{wk[6]},{wk[7]}}};")
    b.emit(f"bra {l_st_end};")
    b.emit(f"{l_st1}:")
    b.emit("setp.ne.u32 _p, _lane, 31; @_p bra " + l_st_end + ";")
    b.emit("shl.b32 _hidx, _wid, 1; or.b32 _hidx, _hidx, 1;")
    b.emit("mul.wide.u32 _sr_off, _hidx, 32; mov.u64 _sr_g, s_warp_roots; add.u64 _sr_off, _sr_g, _sr_off;")
    b.emit(f"st.shared.v4.u32 [_sr_off],    {{{wk[0]},{wk[1]},{wk[2]},{wk[3]}}};")
    b.emit(f"st.shared.v4.u32 [_sr_off+16], {{{wk[4]},{wk[5]},{wk[6]},{wk[7]}}};")
    b.emit(f"{l_st_end}:")
    b.emit("bar.sync 0;")

    b.emit(f"setp.ge.u32 _p, _wid, {inv_warps}; @_p bra {l_inv};")
    b.emit("shl.b32 _ridx, _wid, 3; shr.u32 _t, _lane, 2; add.u32 _ridx, _ridx, _t;")
    b.emit("cvta.shared.u64 _sr_g, s_warp_roots;")
    b.emit("{")
    b.emit("    .param .u64 _ps; .param .u32 _pr, _pn, _pl;")
    b.emit(f"    st.param.u64 [_ps], _sr_g; st.param.u32 [_pr], _ridx; st.param.u32 [_pn], {num_hw}; st.param.u32 [_pl], _lane;")
    b.emit("    call fn_fe_inv_sg30_4L_8way_smem, (_ps, _pr, _pn, _pl);")
    b.emit("}")
    b.emit(f"{l_inv}:")
    b.emit("bar.sync 0;")

    b.emit(f"@_podd bra {l_fin};")
    b.emit("shr.u32 _hidx, _tid, 4;")
    b.emit("mul.wide.u32 _sr_off, _hidx, 32; mov.u64 _sr_g, s_warp_roots; add.u64 _sr_off, _sr_g, _sr_off;")
    b.emit(f"ld.shared.v4.u32 {{{pr[0]},{pr[1]},{pr[2]},{pr[3]}}}, [_sr_off];")
    b.emit(f"ld.shared.v4.u32 {{{pr[4]},{pr[5]},{pr[6]},{pr[7]}}}, [_sr_off+16];")
    emit_fe_mul(b, wk, pr, wk, cold=True)
    b.emit(f"{l_fin}:")
    emit_fe_mov(b, dst, wk)
    b.close_scope()


# ============================================================================
# Entry Generator 1: m=1 (Linear / smem3 / Warp-Tiled)
# ============================================================================

def emit_entry_m1(b: PtxBuilder, spec: EntrySpec) -> None:
    sm = b.sm
    threads = spec.threads
    num_warps = threads // 32
    is_smem3 = (spec.kind == "m1_smem3")
    is_tiled = (spec.kind == "m1_tiled")
    use_l2_pol = (sm >= 86 and not is_tiled)  # sm_86, sm_89, sm_90(linear), sm_100, sm_120
    use_cg_sm80 = (sm == 80 and not is_tiled)

    b.emit(
        f"// @btcroo-meta sm={sm} kernel_id={spec.kernel_id} entry={spec.entry_name} "
        f"m=1 bblk=0 threads={threads} min_blocks={spec.min_blocks} smem={spec.smem_bytes}"
    )
    if spec.default_b_th > 0:
        b.emit(f"// @btcroo-tune sm={sm} b_th={spec.default_b_th}")
    b.emit(f".visible .entry {spec.entry_name}(")
    b.emit("    .param .align 8 .b8 params[128],")
    b.emit("    .param .u64 p_lut,")
    b.emit("    .param .u64 p_w_pts,")
    b.emit("    .param .u64 p_w_meta,")
    b.emit("    .param .u64 p_w_hot128,")
    b.emit("    .param .u64 p_w_shi32,")
    b.emit("    .param .u64 p_w_rare,")
    b.emit("    .param .u64 p_dp_out")
    b.emit(")")
    b.emit(f".maxntid {threads}, 1, 1")
    b.emit(f".minnctapersm {spec.min_blocks}")
    if spec.maxnreg > 0:
        b.emit(f".maxnreg {spec.maxnreg}")
    b.open_scope()

    # Static SMEM: 52-entry LUT (4160 B) + s_warp_roots[num_warps] (512 B) = 4672 B
    b.emit(f".shared .align 16 .b8 s_jx_lo[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jx_hi[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jy_lo[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jy_hi[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jm[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_warp_roots[{num_warps * 32}];")

    # Minimal live GPR set across hot s-loop:
    # lflags bits: [0]=do_rare, [1]=dir_down, [2]=hot_is_last, [3]=pref_is_last, [31:4]=batch
    b.emit(".reg .u64 ptr_wx, ptr_hot, bstep_u4, stride_bytes, tmp64, off64, addr64;")
    b.emit(".reg .u32 loc_tot, loc_eb, loc_ovf, lflags, s_idx;")
    if is_smem3:
        b.emit(".reg .u32 b_cur;")
    b.emit(".reg .u32 hot_x, hot_y, hot_z, hot_w, alive, jt, was_z, keep_next, j_next_out;")
    b.emit(".reg .u32 mode, eps_in, esc_att, l3_in, raw_neg, eps_step, jc, died;")
    b.emit(".reg .u32 n0, n1, n2, n3, nl3, step_neg_out, eps_out, esc_att_out, next_mode, mj;")
    b.emit(".reg .s32 sgn, cy, nhi, dp_cy;")
    b.emit(".reg .u32 t0, t1, t2, t3;")
    b.emit(".reg .pred p0, p1, p2, p_bounced;")
    inv_all = decl_fe(b, "inva_")
    acc_next = decl_fe(b, "accn_")
    wx = decl_fe(b, "wx_")
    wlam = decl_fe(b, "wl_")
    pv = decl_fe(b, "p_")
    inv_b = decl_fe(b, "invb_")
    rx = decl_fe(b, "rx_")
    tmpf = decl_fe(b, "tf_")
    tmpg = decl_fe(b, "tg_")

    def emit_calc_grid_ids(r_ntg: str, r_ib: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _nc, _ct, _ti;")
        b.emit("mov.u32 _nc, %nctaid.x; mov.u32 _ct, %ctaid.x; mov.u32 _ti, %tid.x;")
        b.emit(f"mul.lo.u32 {r_ntg}, _nc, {threads};")
        b.emit(f"mad.lo.u32 {r_ib},  _ct, {threads}, _ti;")
        b.close_scope()

    def emit_calc_idx_cur_hot(r_idx: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _ntg, _ib, _bc;")
        emit_calc_grid_ids("_ntg", "_ib")
        if is_smem3:
            b.emit("mov.u32 _bc, b_cur;")
        else:
            b.emit(".reg .u32 _bth, _dn, _f; .reg .pred _pd;")
            b.emit(f"ld.param.u32 _bth, [params+{P_OFF['b_th']}];")
            b.emit("sub.u32 _dn, _bth, 1; sub.u32 _dn, _dn, s_idx;")
            b.emit("and.b32 _f, lflags, 2; setp.ne.u32 _pd, _f, 0; selp.u32 _bc, _dn, s_idx, _pd;")
        b.emit(f"mad.lo.u32 {r_idx}, _bc, _ntg, _ib;")
        b.close_scope()

    # Preload 52-entry LUT into SMEM
    emit_preload_lut_smem(b, threads, pack_jm_u4=True)

    # Guard invalid launch
    b.emit("mov.u32 loc_tot, 0; mov.u32 loc_eb, 0; mov.u32 loc_ovf, 0; mov.u32 lflags, 0;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['steps_per_dispatch']}];")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit(f"ld.param.u32 t2, [params+{P_OFF['num_walkers']}];")
    b.emit(f"mov.u32 t3, %nctaid.x; mul.lo.u32 t3, t3, {threads};")
    b.emit("setp.eq.u32 p0, t0, 0; setp.eq.or.u32 p0, t3, 0, p0; setp.eq.or.u32 p0, t1, 0, p0;")
    b.emit("mul.wide.u32 tmp64, t1, t3; cvt.u64.u32 off64, t2; setp.gt.or.u64 p0, tmp64, off64, p0;")
    b.emit("@p0 bra L_m1_exit;")

    # Byte stride (only kept live for linear/smem3; tiled reloads stride at epilogue!)
    if not is_tiled:
        b.emit("mul.wide.u32 stride_bytes, t2, 16;")

    # Cache policy flag bits into lflags[2]=hot_is_last, lflags[3]=pref_is_last (0 persistent 64-bit policy regs!)
    if use_l2_pol:
        b.open_scope()
        b.emit(".reg .u64 _pl2, _wxwy, _spare, _htot, _hblk, _pblk, _b1, _need;")
        b.emit(".reg .u32 _pl2u, _bid, _mpref, _st, _bth;")
        b.emit(".reg .pred _pp;")
        b.emit(f"ld.param.u32 _pl2u, [params+{P_OFF['persist_l2_bytes']}];")
        b.emit(f"ld.param.u32 _st,   [params+{P_OFF['num_walkers']}];")
        b.emit(f"ld.param.u32 _bth,  [params+{P_OFF['b_th']}];")
        b.emit("cvt.u64.u32 _pl2, _pl2u;")
        b.emit("cvt.u64.u32 _wxwy, _st; shl.b64 _wxwy, _wxwy, 6;")
        b.emit("setp.le.u64 _pp, _pl2, _wxwy; @_pp bra L_pol_done;")
        b.emit("sub.u64 _spare, _pl2, _wxwy;")
        b.emit("cvt.u64.u32 _htot, _st; shl.b64 _htot, _htot, 4;")
        b.emit("mov.u32 _bid, %ctaid.x; cvt.u64.u32 _b1, _bid; add.u64 _b1, _b1, 1;")
        b.emit("setp.lt.u64 _pp, _spare, _htot; @_pp bra L_pol_part_hot;")
        b.emit("or.b32 lflags, lflags, 4;")
        if is_smem3:
            b.emit("setp.gt.u32 _pp, _bth, 3; sub.u32 _mpref, _bth, 3; selp.u32 _mpref, _mpref, 0, _pp;")
            b.emit(f"mul.wide.u32 _pblk, _mpref, {threads * 32};")
        else:
            b.emit(f"mul.wide.u32 _pblk, _bth, {threads * 32};")
        b.emit("mul.lo.u64 _need, _b1, _pblk; sub.u64 _spare, _spare, _htot;")
        b.emit("setp.gt.u64 _pp, _need, _spare; @_pp bra L_pol_done;")
        b.emit("or.b32 lflags, lflags, 8; bra L_pol_done;")
        b.emit("L_pol_part_hot:")
        b.emit(f"mul.wide.u32 _hblk, _bth, {threads * 16}; mul.lo.u64 _need, _b1, _hblk;")
        b.emit("setp.gt.u64 _pp, _need, _spare; @_pp bra L_pol_done;")
        b.emit("or.b32 lflags, lflags, 4;")
        b.emit("L_pol_done:")
        b.close_scope()

    # Memory access helper emitters tailored to arch + mode (local createpolicy constants -> 0 live GPRs!)
    def emit_ld_u4(r0: str, r1: str, r2: str, r3: str, addr: str, kind: str) -> None:
        if is_tiled:
            b.emit(f"ld.global.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}];")
        elif use_cg_sm80:
            b.emit(f"ld.global.cg.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}];")
        elif use_l2_pol:
            b.open_scope()
            if kind in ("wx", "wy"):
                b.emit(".reg .u64 _pol; createpolicy.fractional.L2::evict_last.b64 _pol, 1.0;")
            else:
                bit = 4 if kind == "hot" else 8
                b.emit(".reg .u64 _pl, _pn, _pol; .reg .u32 _fb; .reg .pred _pf;")
                b.emit("createpolicy.fractional.L2::evict_last.b64 _pl, 1.0; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
                b.emit(f"and.b32 _fb, lflags, {bit}; setp.ne.u32 _pf, _fb, 0; selp.u64 _pol, _pl, _pn, _pf;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}], _pol;")
            b.close_scope()
        elif spec.sm61_l2_cg:
            if kind == "pref":
                b.emit(f"ld.global.lu.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}];")
            elif kind == "hot":
                b.emit(f"ld.global.cg.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}];")
            else:
                b.emit(f"ld.global.cs.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}];")
        else:
            b.emit(f"ld.global.cs.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{addr}];")

    def emit_st_u4(addr: str, r0: str, r1: str, r2: str, r3: str, kind: str) -> None:
        if is_tiled:
            b.emit(f"st.global.wb.v4.u32 [{addr}], {{{r0},{r1},{r2},{r3}}};")
        elif use_cg_sm80:
            b.emit(f"st.global.cg.v4.u32 [{addr}], {{{r0},{r1},{r2},{r3}}};")
        elif use_l2_pol:
            b.open_scope()
            if kind in ("wx", "wy"):
                b.emit(".reg .u64 _pol; createpolicy.fractional.L2::evict_last.b64 _pol, 1.0;")
            else:
                bit = 4 if kind == "hot" else 8
                b.emit(".reg .u64 _pl, _pn, _pol; .reg .u32 _fb; .reg .pred _pf;")
                b.emit("createpolicy.fractional.L2::evict_last.b64 _pl, 1.0; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
                b.emit(f"and.b32 _fb, lflags, {bit}; setp.ne.u32 _pf, _fb, 0; selp.u64 _pol, _pl, _pn, _pf;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{addr}], {{{r0},{r1},{r2},{r3}}}, _pol;")
            b.close_scope()
        elif spec.sm61_l2_cg:
            if kind in ("hot", "pref"):
                b.emit(f"st.global.cg.v4.u32 [{addr}], {{{r0},{r1},{r2},{r3}}};")
            else:
                b.emit(f"st.global.wt.v4.u32 [{addr}], {{{r0},{r1},{r2},{r3}}};")
        else:
            b.emit(f"st.global.wt.v4.u32 [{addr}], {{{r0},{r1},{r2},{r3}}};")

    def emit_ld_fe_global(dst: Sequence[str], base_ptr: str, kind: str) -> None:
        emit_ld_u4(dst[0], dst[1], dst[2], dst[3], base_ptr, kind)
        b.open_scope()
        b.emit(".reg .u64 _hi;")
        if is_tiled:
            b.emit(f"add.u64 _hi, {base_ptr}, 512;")
        else:
            b.emit(f"add.u64 _hi, {base_ptr}, stride_bytes;")
        emit_ld_u4(dst[4], dst[5], dst[6], dst[7], "_hi", kind)
        b.close_scope()

    def emit_st_fe_global(base_ptr: str, src: Sequence[str], kind: str) -> None:
        emit_st_u4(base_ptr, src[0], src[1], src[2], src[3], kind)
        b.open_scope()
        b.emit(".reg .u64 _hi;")
        if is_tiled:
            b.emit(f"add.u64 _hi, {base_ptr}, 512;")
        else:
            b.emit(f"add.u64 _hi, {base_ptr}, stride_bytes;")
        emit_st_u4("_hi", src[4], src[5], src[6], src[7], kind)
        b.close_scope()

    def emit_pref_addr(dst_reg: str, base_wx: str) -> None:
        if is_tiled:
            b.emit(f"add.u64 {dst_reg}, {base_wx}, 2048;")
        else:
            b.emit(f"mul.lo.u64 tmp64, stride_bytes, 6; add.u64 {dst_reg}, {base_wx}, tmp64;")

    def emit_wy_addr(dst_reg: str, base_wx: str) -> None:
        if is_tiled:
            b.emit(f"add.u64 {dst_reg}, {base_wx}, 1024;")
        else:
            b.emit(f"shl.b64 tmp64, stride_bytes, 1; add.u64 {dst_reg}, {base_wx}, tmp64;")

    def emit_hot_addr(dst_reg: str) -> None:
        if is_tiled:
            b.emit(f"add.u64 {dst_reg}, ptr_wx, 3072;")
        else:
            b.emit(f"mov.u64 {dst_reg}, ptr_hot;")

    def emit_ld_smem_pref(dst: Sequence[str], b_reg: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _ti; .reg .u64 _so, _sa;")
        b.emit("mov.u32 _ti, %tid.x;")
        b.emit(f"mul.wide.u32 _so, {b_reg}, {2 * threads * 16};")
        b.emit("mul.wide.u32 _sa, _ti, 16; add.u64 _so, _so, _sa; mov.u64 _sa, s_dyn_pref; add.u64 _sa, _sa, _so;")
        b.emit(f"ld.shared.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [_sa];")
        b.emit(f"ld.shared.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [_sa+{threads * 16}];")
        b.close_scope()

    def emit_st_smem_pref(b_reg: str, src: Sequence[str]) -> None:
        b.open_scope()
        b.emit(".reg .u32 _ti; .reg .u64 _so, _sa;")
        b.emit("mov.u32 _ti, %tid.x;")
        b.emit(f"mul.wide.u32 _so, {b_reg}, {2 * threads * 16};")
        b.emit("mul.wide.u32 _sa, _ti, 16; add.u64 _so, _so, _sa; mov.u64 _sa, s_dyn_pref; add.u64 _sa, _sa, _so;")
        b.emit(f"st.shared.v4.u32 [_sa],              {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
        b.emit(f"st.shared.v4.u32 [_sa+{threads * 16}], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")
        b.close_scope()

    def emit_calc_tiled_ptr(dst_ptr: str, idx_reg: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _w, _l; .reg .u64 _o1, _o2, _wp;")
        b.emit("ld.param.u64 _wp, [p_w_pts];")
        b.emit(f"shr.u32 _w, {idx_reg}, 5; and.b32 _l, {idx_reg}, 31;")
        b.emit("mul.wide.u32 _o1, _w, 4096; mul.wide.u32 _o2, _l, 16;")
        b.emit(f"add.u64 _o1, _o1, _o2; add.u64 {dst_ptr}, _wp, _o1;")
        b.close_scope()

    # ---- Initial inv_all load OR prefix-product init ----
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['pref_valid']}];")
    b.emit("setp.eq.u32 p0, t0, 0; @p0 bra L_m1_init_pref;")
    emit_calc_grid_ids("t2", "t3")  # t2=n_thr_grid, t3=idx_base
    b.emit("ld.param.u64 addr64, [p_w_pts];")
    if is_tiled:
        b.emit(f"ld.param.u32 t0, [params+{P_OFF['num_walkers']}]; mul.wide.u32 tmp64, t0, 160; add.u64 addr64, addr64, tmp64;")
    else:
        b.emit("shl.b64 tmp64, stride_bytes, 3; add.u64 addr64, addr64, tmp64;")
    b.emit("mul.wide.u32 off64, t3, 16; add.u64 addr64, addr64, off64;")
    b.emit(f"ld.global.v4.u32 {{{inv_all[0]},{inv_all[1]},{inv_all[2]},{inv_all[3]}}}, [addr64];")
    b.emit("mul.wide.u32 tmp64, t2, 16; add.u64 addr64, addr64, tmp64;")
    b.emit(f"ld.global.v4.u32 {{{inv_all[4]},{inv_all[5]},{inv_all[6]},{inv_all[7]}}}, [addr64];")

    if is_smem3:
        b.open_scope()
        b.emit(".reg .u32 _blo, _bcap, _bhi, _bb, _i, _pp, _bth, _ntg, _ib;")
        b.emit(".reg .u64 _wp, _pb;")
        b.emit(".reg .pred _pd, _p;")
        emit_calc_grid_ids("_ntg", "_ib")
        b.emit(f"ld.param.u32 _pp,  [params+{P_OFF['pref_parity']}];")
        b.emit(f"ld.param.u32 _bth, [params+{P_OFF['b_th']}];")
        b.emit("ld.param.u64 _wp, [p_w_pts]; mul.lo.u64 _pb, stride_bytes, 6; add.u64 _wp, _wp, _pb;")
        b.emit("and.b32 _bb, _pp, 1; setp.eq.u32 _pd, _bb, 0;")
        b.emit("selp.u32 _blo, 1, 0, _pd;")
        b.emit("sub.u32 _bcap, _bth, 1; selp.u32 _bcap, _bth, _bcap, _pd;")
        b.emit("min.u32 _bhi, _bcap, 3;")
        b.emit("mov.u32 _bb, _blo;")
        b.emit("L_sm3_pre_loop:")
        b.emit("setp.ge.u32 _p, _bb, _bhi; @_p bra L_sm3_pre_done;")
        b.emit("mad.lo.u32 _i, _bb, _ntg, _ib;")
        b.emit("mul.wide.u32 off64, _i, 16; add.u64 addr64, _wp, off64;")
        b.emit(f"ld.global.cg.v4.u32 {{{tmpf[0]},{tmpf[1]},{tmpf[2]},{tmpf[3]}}}, [addr64];")
        b.emit("add.u64 addr64, addr64, stride_bytes;")
        b.emit(f"ld.global.cg.v4.u32 {{{tmpf[4]},{tmpf[5]},{tmpf[6]},{tmpf[7]}}}, [addr64];")
        emit_st_smem_pref("_bb", tmpf)
        b.emit("add.u32 _bb, _bb, 1; bra L_sm3_pre_loop;")
        b.emit("L_sm3_pre_done:")
        b.close_scope()
    b.emit("bra L_m1_batch_start;")

    # pref_valid == 0: forward prefix product (reuses s_idx as 0..b_th-1 and shares L_m1_do_inv!)
    b.emit("L_m1_init_pref:")
    emit_fe_one(b, acc_next)
    b.emit("mov.u32 s_idx, 0;")
    b.emit("L_m1_ip_loop:")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['b_th']}];")
    b.emit("setp.ge.u32 p0, s_idx, t0; @p0 bra L_m1_ip_inv;")
    emit_calc_grid_ids("t2", "t3")
    b.emit("mad.lo.u32 t1, s_idx, t2, t3;")
    if is_tiled:
        emit_calc_tiled_ptr("ptr_wx", "t1")
        b.emit("add.u64 addr64, ptr_wx, 3072; ld.global.cs.u32 hot_w, [addr64+12];")
        b.emit(f"ld.global.cg.v4.u32 {{{wx[0]},{wx[1]},{wx[2]},{wx[3]}}}, [ptr_wx];")
        b.emit(f"ld.global.cg.v4.u32 {{{wx[4]},{wx[5]},{wx[6]},{wx[7]}}}, [ptr_wx+512];")
    else:
        b.emit("mul.wide.u32 off64, t1, 16;")
        b.emit("ld.param.u64 addr64, [p_w_hot128]; add.u64 addr64, addr64, off64; ld.global.cs.u32 hot_w, [addr64+12];")
        b.emit("ld.param.u64 ptr_wx, [p_w_pts]; add.u64 ptr_wx, ptr_wx, off64;")
        b.emit(f"ld.global.cg.v4.u32 {{{wx[0]},{wx[1]},{wx[2]},{wx[3]}}}, [ptr_wx];")
        b.emit("add.u64 addr64, ptr_wx, stride_bytes;")
        b.emit(f"ld.global.cg.v4.u32 {{{wx[4]},{wx[5]},{wx[6]},{wx[7]}}}, [addr64];")
    b.emit("shr.u32 mode, hot_w, 7; and.b32 mode, mode, 7;")
    emit_fe_one(b, tmpf)
    b.emit(f"setp.eq.u32 p0, mode, {KNG_MODE_DEAD}; @p0 bra L_m1_ip_dx_ok;")
    b.emit("shr.u32 jt, hot_w, 20; and.b32 jt, jt, 0x3f;")
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    emit_fe_sub_walk(b, tmpf, wx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("@!p1 bra L_m1_ip_dx_ok;")
    emit_fe_one(b, tmpf)
    b.emit("L_m1_ip_dx_ok:")
    b.emit("setp.ne.u32 p0, s_idx, 0; @p0 bra L_m1_ip_mul;")
    emit_fe_mov(b, acc_next, tmpf)
    b.emit("bra L_m1_ip_next;")
    b.emit("L_m1_ip_mul:")
    if is_tiled:
        b.emit("add.u64 addr64, ptr_wx, 2048;")
        b.emit(f"st.global.cg.v4.u32 [addr64],     {{{acc_next[0]},{acc_next[1]},{acc_next[2]},{acc_next[3]}}};")
        b.emit(f"st.global.cg.v4.u32 [addr64+512], {{{acc_next[4]},{acc_next[5]},{acc_next[6]},{acc_next[7]}}};")
    elif is_smem3:
        b.emit("setp.ge.u32 p1, s_idx, 3; @p1 bra L_m1_ip_st_g;")
        emit_st_smem_pref("s_idx", acc_next)
        b.emit("bra L_m1_ip_do_mul;")
        b.emit("L_m1_ip_st_g:")
        emit_pref_addr("addr64", "ptr_wx")
        b.emit(f"st.global.cg.v4.u32 [addr64], {{{acc_next[0]},{acc_next[1]},{acc_next[2]},{acc_next[3]}}};")
        b.emit("add.u64 addr64, addr64, stride_bytes;")
        b.emit(f"st.global.cg.v4.u32 [addr64], {{{acc_next[4]},{acc_next[5]},{acc_next[6]},{acc_next[7]}}};")
        b.emit("L_m1_ip_do_mul:")
    else:
        emit_pref_addr("addr64", "ptr_wx")
        b.emit(f"st.global.cg.v4.u32 [addr64], {{{acc_next[0]},{acc_next[1]},{acc_next[2]},{acc_next[3]}}};")
        b.emit("add.u64 addr64, addr64, stride_bytes;")
        b.emit(f"st.global.cg.v4.u32 [addr64], {{{acc_next[4]},{acc_next[5]},{acc_next[6]},{acc_next[7]}}};")
    emit_fe_mul(b, acc_next, acc_next, tmpf)
    b.emit("L_m1_ip_next:")
    b.emit("add.u32 s_idx, s_idx, 1; bra L_m1_ip_loop;")

    b.emit("L_m1_ip_inv:")
    # Set packed batch = -1 (0xfffffff0) while preserving lflags[3:2], jump to shared L_m1_do_inv!
    b.emit("and.b32 lflags, lflags, 0xc; or.b32 lflags, lflags, 0xfffffff0; bra L_m1_do_inv;")

    # ---- Outer batch loop ----
    b.emit("L_m1_batch_start:")
    b.emit("and.b32 lflags, lflags, 0xc;")
    b.emit("L_m1_batch_loop:")
    b.emit("shr.u32 t3, lflags, 4;")  # t3 = batch
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['steps_per_dispatch']}];")
    b.emit("setp.ge.u32 p0, t3, t0; @p0 bra L_m1_batch_end;")
    # Update lflags[0]=do_rare, lflags[1]=dir_down (preserving [31:4]=batch and [3:2]=pol bits)
    b.emit("and.b32 lflags, lflags, 0xfffffffc;")
    b.emit(f"ld.param.u64 tmp64, [params+{P_OFF['batch_base']}];")
    b.emit("cvt.u64.u32 off64, t3; add.u64 tmp64, tmp64, off64;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['k_br_mask']}];")
    b.emit("cvt.u64.u32 off64, t0; and.b64 tmp64, tmp64, off64;")
    b.emit("setp.eq.u64 p0, tmp64, 0; selp.u32 t0, 1, 0, p0; or.b32 lflags, lflags, t0;")

    b.emit(f"ld.param.u32 t0, [params+{P_OFF['pref_parity']}];")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, t0, t3; and.b32 t0, t0, 1; setp.eq.u32 p0, t0, 0;")
    b.emit("selp.u32 t2, 2, 0, p0; or.b32 lflags, lflags, t2;")
    b.emit("sub.u32 t0, t1, 1; selp.u32 t0, t0, 0, p0;")  # t0 = initial b_cur
    if is_smem3:
        b.emit("mov.u32 b_cur, t0;")

    emit_calc_grid_ids("t2", "t3")  # t2=n_thr_grid, t3=idx_base
    if is_tiled:
        b.emit("shr.u32 t3, t2, 5; mul.wide.u32 tmp64, t3, 4096;")
        b.emit("neg.s64 off64, tmp64; selp.u64 bstep_u4, off64, tmp64, p0;")
        emit_calc_grid_ids("t2", "t3")
    else:
        b.emit("mul.wide.u32 tmp64, t2, 16; neg.s64 off64, tmp64; selp.u64 bstep_u4, off64, tmp64, p0;")

    b.emit("mad.lo.u32 t0, t0, t2, t3;")  # t0 = initial idx_cur
    if is_tiled:
        emit_calc_tiled_ptr("ptr_wx", "t0")
        b.emit("add.u64 addr64, ptr_wx, 3072;")
        emit_ld_u4("hot_x", "hot_y", "hot_z", "hot_w", "addr64", "hot")
        emit_ld_fe_global(wx, "ptr_wx", "wx")
        b.emit("setp.le.u32 p1, t1, 1; @p1 bra L_m1_p0_one;")
        b.emit("add.u64 addr64, ptr_wx, 2048;")
        emit_ld_fe_global(pv, "addr64", "pref")
        b.emit("bra L_m1_p0_ok;")
        b.emit("L_m1_p0_one:")
        emit_fe_one(b, pv)
        b.emit("L_m1_p0_ok:")
    else:
        b.emit("mul.wide.u32 off64, t0, 16;")
        b.emit("ld.param.u64 ptr_wx,  [p_w_pts];    add.u64 ptr_wx,  ptr_wx,  off64;")
        b.emit("ld.param.u64 ptr_hot, [p_w_hot128]; add.u64 ptr_hot, ptr_hot, off64;")
        emit_ld_u4("hot_x", "hot_y", "hot_z", "hot_w", "ptr_hot", "hot")
        emit_ld_fe_global(wx, "ptr_wx", "wx")
        b.emit("setp.le.u32 p1, t1, 1; @p1 bra L_m1_p0_one;")
        if is_smem3:
            b.emit("setp.ge.u32 p2, b_cur, 3; @p2 bra L_m1_p0_g;")
            emit_ld_smem_pref(pv, "b_cur")
            b.emit("bra L_m1_p0_ok;")
            b.emit("L_m1_p0_g:")
        emit_pref_addr("addr64", "ptr_wx")
        emit_ld_fe_global(pv, "addr64", "pref")
        b.emit("bra L_m1_p0_ok;")
        b.emit("L_m1_p0_one:")
        emit_fe_one(b, pv)
        b.emit("L_m1_p0_ok:")

    emit_fe_one(b, acc_next)
    b.emit("mov.u32 s_idx, 0;")

    # ---- Inner s-loop (HOTTEST PATH! Early wlam load hides ~250c DRAM latency behind inv_next/inv_b!) ----
    b.emit("L_m1_s_loop:")
    if spec.early_wy:
        emit_wy_addr("addr64", "ptr_wx")
        emit_ld_fe_global(wlam, "addr64", "wy")

    # Decode alive, jt; compute dx = wx - jx[jt]
    b.emit("shr.u32 t0, hot_w, 7; and.b32 t0, t0, 7;")
    b.emit(f"setp.ne.u32 p0, t0, {KNG_MODE_DEAD}; selp.u32 alive, 1, 0, p0;")
    b.emit("shr.u32 jt, hot_w, 20; and.b32 jt, jt, 0x3f;")
    b.emit("mov.u32 was_z, 0;")
    b.emit("@!p0 bra L_m1_dx_dead;")
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    emit_fe_sub_walk(b, tmpf, wx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("selp.u32 was_z, 1, 0, p1;")
    b.emit(f"or.b32 {tmpf[0]}, {tmpf[0]}, was_z;")
    b.emit("bra L_m1_dx_ok;")
    b.emit("L_m1_dx_dead:")
    emit_fe_one(b, tmpf)
    b.emit("L_m1_dx_ok:")

    # Unwind Montgomery prefix: issue inv_next = inv_all * dx FIRST (hides p latency!)
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, s_idx, 1; setp.ge.u32 p0, t0, t1; @p0 bra L_m1_inv_last;")
    emit_fe_mul(b, tmpg, inv_all, tmpf)   # tmpg = inv_next
    emit_fe_mul(b, inv_b, inv_all, pv)    # inv_b = inv_all * p (pv is now DEAD!)
    emit_fe_mov(b, inv_all, tmpg)
    b.emit("bra L_m1_inv_ok;")
    b.emit("L_m1_inv_last:")
    emit_fe_mov(b, inv_b, inv_all)
    b.emit("L_m1_inv_ok:")

    # Wormhole V2 step if alive && !was_z
    emit_fe_zero(b, rx)
    b.emit("mov.u32 j_next_out, 0; mov.u32 keep_next, 0;")
    b.emit("xor.b32 t0, was_z, 1; and.b32 t0, alive, t0; setp.eq.u32 p0, t0, 0; @p0 bra L_m1_dead_chk;")

    if not spec.early_wy:
        emit_wy_addr("addr64", "ptr_wx")
        emit_ld_fe_global(wlam, "addr64", "wy")

    # Decode it locally (mode/eps_in/esc_att/l3_in stay packed in hot_w until AFTER limb7_sign!)
    emit_ld_smem_fe(b, tmpf, "s_jx_lo", "s_jx_hi", "jt")
    b.emit("shr.u32 t0, hot_w, 14; and.b32 t0, t0, 0x3f;")
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "t0")
    emit_fe_sub_walk(b, tmpf, tmpf, tmpg)
    emit_fe_mul(b, rx, wlam, tmpf)  # rx holds num temporarily

    # Issue BOTH s_jy[jt] and s_jy[it] LDS.128 back-to-back to hide SMEM latency!
    emit_ld_smem_fe(b, tmpf, "s_jy_lo", "s_jy_hi", "jt")
    b.emit("shr.u32 t0, hot_w, 14; and.b32 t0, t0, 0x3f;")
    emit_ld_smem_fe(b, tmpg, "s_jy_lo", "s_jy_hi", "t0")
    b.emit("shr.u32 t0, hot_w, 10; and.b32 t0, t0, 1;")
    emit_fe_neg_cond_walk_nz(b, tmpf, "t0")
    emit_fe_add_wh_norm(b, tmpf, tmpg, tmpf)
    emit_fe_add_lazy_wh(b, rx, rx, tmpf)

    # q = num * inv_b; lam_cur = wlam + q; cneg if nonzero
    emit_fe_mul(b, tmpf, rx, inv_b)
    emit_fe_add_wh_norm(b, wlam, wlam, tmpf)  # wlam now holds lam_cur
    emit_fe_is_zero(b, "p1", wlam)
    b.emit("@p1 bra L_m1_lam_z;")
    b.emit("shr.u32 t0, hot_w, 10; and.b32 t0, t0, 1; xor.b32 t0, t0, 1;")
    emit_fe_neg_cond_walk_nz(b, wlam, "t0")
    b.emit("L_m1_lam_z:")

    # lam2 = sqr(lam_cur); overlap s_jx[jt] LDS.128 with store WY = lam_cur!
    emit_fe_sqr(b, tmpf, wlam)
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    emit_wy_addr("addr64", "ptr_wx")
    emit_st_fe_global("addr64", wlam, "wy")

    if is_tiled:
        # 7-slab L2 prefetch of next 4 KiB warp tile
        b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
        b.emit("add.u32 t0, s_idx, 1; setp.ge.u32 p1, t0, t1; @p1 bra L_m1_nopref;")
        b.emit("add.s64 addr64, ptr_wx, bstep_u4;")
        for slab in range(0, 3584, 512):
            b.emit(f"prefetch.global.L2 [addr64+{slab}];")
        b.emit("L_m1_nopref:")

    # rx = lam2 - wx - jx[jt]; preload 1-word jy[7] before dx_prev -> 0 stall + 1 less LDS.128!
    emit_fe_sub2_norm(b, rx, tmpf, wx, tmpg)
    emit_ld_smem_jy7(b, "t3", "jt")
    emit_fe_sub_walk(b, tmpf, rx, tmpg)  # tmpf = dx_prev
    emit_limb7_sign(b, "sgn", "t3", "jt", wlam, tmpf, threads)

    b.emit("setp.ne.s32 p1, sgn, 0; @p1 bra L_m1_sgn_nz;")
    b.emit("add.u32 loc_ovf, loc_ovf, 1;")
    emit_hot_addr("addr64")
    emit_st_u4("addr64", "0", "0", "0", "0x180", "hot")
    b.emit("bra L_m1_step_done;")

    b.emit("L_m1_sgn_nz:")
    b.emit("add.u32 loc_tot, loc_tot, 1;")
    b.emit(f"setp.lt.u32 p1, jt, {KNG_JUMP_COUNT}; @p1 bra L_m1_cnt_ok;")
    b.emit(f"setp.lt.u32 p2, jt, {KNG_HOT_JUMP_TOT}; selp.u32 t0, 1, 0x10000, p2; add.u32 loc_eb, loc_eb, t0;")
    b.emit("L_m1_cnt_ok:")

    # NOW unpack mode, eps_in, esc_att, l3_in (after all EC fe_mul/fe_sqr!)
    b.emit("shr.u32 mode,    hot_w, 7;  and.b32 mode,    mode,    7;")
    b.emit("shr.u32 eps_in,  hot_w, 11; and.b32 eps_in,  eps_in,  1;")
    b.emit("shr.u32 esc_att, hot_w, 12; and.b32 esc_att, esc_att, 3;")
    b.emit("and.b32 l3_in,   hot_w, 0x7f;")

    b.emit("setp.lt.s32 p1, sgn, 0; selp.u32 raw_neg, 1, 0, p1;")
    b.emit("xor.b32 eps_step, eps_in, raw_neg;")

    # Signed 128-bit add of +/- jm[jt] into (hot_x, hot_y, hot_z, l3_in) -> (n0, n1, n2, n3)
    b.open_scope()
    b.emit(".reg .u64 _ja, _jb;")
    b.emit(".reg .u32 _j0, _j1, _j2, _j3, _sm, _cf;")
    b.emit("mul.wide.u32 _ja, jt, 16; mov.u64 _jb, s_jm; add.u64 _ja, _jb, _ja;")
    b.emit("ld.shared.v4.u32 {_j0, _j1, _j2, _j3}, [_ja];")
    b.emit("neg.s32 _sm, eps_in;")
    b.emit("xor.b32 _j0, _j0, _sm; xor.b32 _j1, _j1, _sm; xor.b32 _j2, _j2, _sm; xor.b32 _j3, _j3, _sm;")
    b.emit("add.cc.u32  _cf, _sm, 1;")
    b.emit("addc.cc.u32 n0, hot_x, _j0;")
    b.emit("addc.cc.u32 n1, hot_y, _j1;")
    b.emit("addc.cc.u32 n2, hot_z, _j2;")
    b.emit("addc.u32    n3, l3_in, _j3;")
    b.close_scope()
    b.emit("and.b32 nl3, n3, 0x7f; shr.s32 cy, n3, 7;")

    # jc = (rx2 ^ (rx3 * 0x9e3779b9)) & 15; bounced predicate
    b.emit(f"mul.lo.u32 t0, {rx[3]}, 0x9e3779b9; xor.b32 t0, {rx[2]}, t0; and.b32 jc, t0, 15;")
    b.emit(f"setp.ne.u32 p_bounced, mode, {KNG_MODE_CANON_ESC};")
    b.emit("setp.eq.and.u32 p_bounced, raw_neg, 1, p_bounced;")
    b.emit("setp.eq.and.u32 p_bounced, jc, jt, p_bounced;")
    b.emit(f"setp.lt.and.u32 p_bounced, jt, {KNG_JUMP_COUNT}, p_bounced;")
    b.emit("@!p_bounced bra L_m1_bnc_done;")
    emit_fe_lt_prenorm(b, "p_bounced", wx, rx)
    b.emit("L_m1_bnc_done:")

    # Overflow carry into w_shi32 if !bounced && cy != 0 (cold idx_cur from s_idx!)
    b.emit("mov.u32 died, 0;")
    b.emit("@p_bounced bra L_m1_shi_ok;")
    b.emit("setp.eq.s32 p1, cy, 0; @p1 bra L_m1_shi_ok;")
    emit_calc_idx_cur_hot("t0")
    b.emit("ld.param.u64 addr64, [p_w_shi32]; mul.wide.u32 off64, t0, 4; add.u64 addr64, addr64, off64;")
    b.emit("ld.global.s32 nhi, [addr64]; add.s32 nhi, nhi, cy; st.global.s32 [addr64], nhi;")
    b.emit("setp.ge.s32 p1, nhi, 0x800000; setp.le.or.s32 p1, nhi, -0x800000, p1;")
    b.emit("@!p1 bra L_m1_shi_ok;")
    b.emit("add.u32 loc_ovf, loc_ovf, 1; mov.u32 died, 1;")
    b.emit("L_m1_shi_ok:")

    # Cold DP & Micro-DP check (reads any_dp_hi directly from cmem[0]!)
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['any_dp_hi']}];")
    b.emit(f"setp.le.u32 p1, {rx[5]}, t0; setp.eq.and.u32 p1, died, 0, p1;")
    b.emit("@!p1 bra L_m1_dp_done;")
    b.emit("selp.s32 dp_cy, cy, 0, p_bounced;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['dp_thresh_hi']}]; ld.param.u32 t1, [params+{P_OFF['dp_thresh_lo']}];")
    b.emit(f"setp.lt.u32 p1, {rx[5]}, t0;")
    b.emit(f"setp.eq.u32 p2, {rx[5]}, t0; setp.lt.and.u32 p2, {rx[4]}, t1, p2;")
    b.emit("or.pred p1, p1, p2; @!p1 bra L_m1_chk_mdp;")
    b.open_scope()
    b.emit(".reg .u32 _cL, _ckm, _cst, _cid; .reg .u64 _cwm, _cws, _cwr, _cdo;")
    emit_calc_idx_cur_hot("_cid")
    b.emit(f"ld.param.u32 _cL, [params+{P_OFF['sched_L']}]; ld.param.u32 _ckm, [params+{P_OFF['k_br_mask']}]; ld.param.u32 _cst, [params+{P_OFF['num_walkers']}];")
    b.emit("ld.param.u64 _cwm, [p_w_meta]; ld.param.u64 _cws, [p_w_shi32]; ld.param.u64 _cwr, [p_w_rare]; ld.param.u64 _cdo, [p_dp_out];")
    b.emit("{")
    b.emit("    .param .u32 _pL, _pkm, _pst, _pid, _px0,_px1,_px2,_px3,_px4,_px5,_px6,_px7, _pe, _pn0,_pn1,_pn2,_pnl3, _pmic, _pret;")
    b.emit("    .param .s32 _pdcy; .param .u64 _pwm, _pws, _pwr, _pdo;")
    b.emit("    st.param.u32 [_pL], _cL; st.param.u32 [_pkm], _ckm;")
    b.emit("    st.param.u64 [_pwm], _cwm; st.param.u64 [_pws], _cws; st.param.u64 [_pwr], _cwr; st.param.u64 [_pdo], _cdo;")
    b.emit("    st.param.u32 [_pst], _cst; st.param.u32 [_pid], _cid;")
    for i in range(8):
        b.emit(f"    st.param.u32 [_px{i}], {rx[i]};")
    b.emit("    st.param.u32 [_pe], eps_step; st.param.u32 [_pn0], n0; st.param.u32 [_pn1], n1; st.param.u32 [_pn2], n2; st.param.u32 [_pnl3], nl3;")
    b.emit("    st.param.s32 [_pdcy], dp_cy; st.param.u32 [_pmic], 0;")
    b.emit("    call (_pret), fn_emit_dp_cold_m1, (_pL,_pkm,_pwm,_pws,_pwr,_pdo,_pst,_pid,_px0,_px1,_px2,_px3,_px4,_px5,_px6,_px7,_pe,_pn0,_pn1,_pn2,_pnl3,_pdcy,_pmic);")
    b.emit("    ld.param.u32 t0, [_pret];")
    b.emit("}")
    b.close_scope()
    b.emit("setp.ne.u32 p1, t0, 0; selp.u32 died, 1, died, p1;")
    b.emit("bra L_m1_dp_done;")

    b.emit("L_m1_chk_mdp:")
    b.emit(f"ld.param.u32 t2, [params+{P_OFF['enable_micro_dp']}]; setp.eq.u32 p1, t2, 0; @p1 bra L_m1_dp_done;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['micro_dp_hi']}]; ld.param.u32 t1, [params+{P_OFF['micro_dp_lo']}];")
    b.emit(f"setp.lt.u32 p1, {rx[5]}, t0;")
    b.emit(f"setp.eq.u32 p2, {rx[5]}, t0; setp.lt.and.u32 p2, {rx[4]}, t1, p2;")
    b.emit("or.pred p1, p1, p2; @!p1 bra L_m1_dp_done;")
    b.open_scope()
    b.emit(".reg .u32 _cL, _ckm, _cst, _cid; .reg .u64 _cwm, _cws, _cwr, _cdo;")
    emit_calc_idx_cur_hot("_cid")
    b.emit(f"ld.param.u32 _cL, [params+{P_OFF['sched_L']}]; ld.param.u32 _ckm, [params+{P_OFF['k_br_mask']}]; ld.param.u32 _cst, [params+{P_OFF['num_walkers']}];")
    b.emit("ld.param.u64 _cwm, [p_w_meta]; ld.param.u64 _cws, [p_w_shi32]; ld.param.u64 _cwr, [p_w_rare]; ld.param.u64 _cdo, [p_dp_out];")
    b.emit("{")
    b.emit("    .param .u32 _pL, _pkm, _pst, _pid, _px0,_px1,_px2,_px3,_px4,_px5,_px6,_px7, _pe, _pn0,_pn1,_pn2,_pnl3, _pmic, _pret;")
    b.emit("    .param .s32 _pdcy; .param .u64 _pwm, _pws, _pwr, _pdo;")
    b.emit("    st.param.u32 [_pL], _cL; st.param.u32 [_pkm], _ckm;")
    b.emit("    st.param.u64 [_pwm], _cwm; st.param.u64 [_pws], _cws; st.param.u64 [_pwr], _cwr; st.param.u64 [_pdo], _cdo;")
    b.emit("    st.param.u32 [_pst], _cst; st.param.u32 [_pid], _cid;")
    for i in range(8):
        b.emit(f"    st.param.u32 [_px{i}], {rx[i]};")
    b.emit("    st.param.u32 [_pe], eps_step; st.param.u32 [_pn0], n0; st.param.u32 [_pn1], n1; st.param.u32 [_pn2], n2; st.param.u32 [_pnl3], nl3;")
    b.emit("    st.param.s32 [_pdcy], dp_cy; st.param.u32 [_pmic], 1;")
    b.emit("    call (_pret), fn_emit_dp_cold_m1, (_pL,_pkm,_pwm,_pws,_pwr,_pdo,_pst,_pid,_px0,_px1,_px2,_px3,_px4,_px5,_px6,_px7,_pe,_pn0,_pn1,_pn2,_pnl3,_pdcy,_pmic);")
    b.emit("    ld.param.u32 t0, [_pret];")
    b.emit("}")
    b.close_scope()
    b.emit("L_m1_dp_done:")

    # Bounce rollback + store WX
    b.emit("@!p_bounced bra L_m1_no_rb;")
    emit_fe_mov(b, rx, wx)
    b.emit("mov.u32 n0, hot_x; mov.u32 n1, hot_y; mov.u32 n2, hot_z; mov.u32 nl3, l3_in;")
    b.emit("L_m1_no_rb:")
    emit_st_fe_global("ptr_wx", rx, "wx")

    # Next jump & mode transition
    b.emit("setp.ne.u32 p1, died, 0; @p1 bra L_m1_write_dead;")
    b.emit(f"setp.ne.u32 p1, mode, {KNG_MODE_CANON_ESC};")
    b.emit("setp.eq.and.u32 p1, raw_neg, 1, p1; setp.eq.and.u32 p1, jc, jt, p1;")
    b.emit("@p1 bra L_m1_esc_jmp;")
    b.emit("mov.u32 eps_out, eps_step; mov.u32 step_neg_out, raw_neg; mov.u32 esc_att_out, 0; mov.u32 j_next_out, jc;")
    b.emit("bra L_m1_mode_chk;")

    b.emit("L_m1_esc_jmp:")
    b.emit("mov.u32 step_neg_out, 1;")
    b.emit(f"mul.lo.u32 t0, {rx[1]}, 0x9e3779b9; xor.b32 t0, {rx[0]}, t0;")
    b.emit("@!p_bounced bra L_m1_esc_nobnc;")
    b.emit("mov.u32 eps_out, eps_in; mov.u32 esc_att_out, 1;")
    b.emit(f"and.b32 t0, t0, 3; add.u32 j_next_out, t0, {KNG_JUMP_COUNT}; bra L_m1_mode_chk;")
    b.emit("L_m1_esc_nobnc:")
    b.emit("mov.u32 eps_out, eps_step;")
    b.emit(f"add.u32 t0, t0, esc_att; and.b32 t0, t0, 3; add.u32 j_next_out, t0, {KNG_JUMP_COUNT};")
    b.emit("add.u32 esc_att_out, esc_att, 1; and.b32 esc_att_out, esc_att_out, 3;")

    b.emit("L_m1_mode_chk:")
    b.emit("mov.u32 next_mode, mode;")
    b.emit("and.b32 t0, lflags, 1;")
    b.emit(f"setp.ne.u32 p1, mode, {KNG_MODE_NORM}; setp.ne.or.u32 p1, t0, 0, p1;")
    b.emit("@!p1 bra L_m1_pack_hot;")
    b.open_scope()
    b.emit(".reg .u64 _cmt, _cwm, _cwr, _cdo; .reg .u32 _pk, _cst, _cid;")
    emit_calc_idx_cur_hot("_cid")
    b.emit(f"ld.param.u64 _cmt, [params+{P_OFF['max_trail_ticks']}]; ld.param.u32 _cst, [params+{P_OFF['num_walkers']}];")
    b.emit("ld.param.u64 _cwm, [p_w_meta]; ld.param.u64 _cwr, [p_w_rare]; ld.param.u64 _cdo, [p_dp_out];")
    b.emit("shl.b32 _pk, j_next_out, 8; or.b32 _pk, _pk, mode;")
    b.emit("shl.b32 t1, esc_att_out, 16; or.b32 _pk, _pk, t1;")
    b.emit("shl.b32 t1, t0, 24; or.b32 _pk, _pk, t1;")
    b.emit("{")
    b.emit("    .param .u64 _pmt, _pwm, _pwr, _pdo; .param .u32 _pst, _pid, _ppk, _px0, _px1, _pret;")
    b.emit("    st.param.u64 [_pmt], _cmt; st.param.u64 [_pwm], _cwm; st.param.u64 [_pwr], _cwr; st.param.u64 [_pdo], _cdo;")
    b.emit(f"    st.param.u32 [_pst], _cst; st.param.u32 [_pid], _cid; st.param.u32 [_ppk], _pk; st.param.u32 [_px0], {rx[0]}; st.param.u32 [_px1], {rx[1]};")
    b.emit("    call (_pret), fn_step_canon_or_rare_cold, (_pmt,_pwm,_pwr,_pdo,_pst,_pid,_ppk,_px0,_px1);")
    b.emit("    ld.param.u32 mj, [_pret];")
    b.emit("}")
    b.close_scope()
    b.emit("and.b32 next_mode, mj, 0xff; shr.u32 j_next_out, mj, 8;")
    b.emit(f"setp.eq.u32 p1, next_mode, {KNG_MODE_DEAD}; @p1 bra L_m1_write_dead;")

    b.emit("L_m1_pack_hot:")
    b.emit("and.b32 t0, nl3, 0x7f;")
    b.emit("shl.b32 t1, next_mode, 7;    or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, step_neg_out, 10; or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, eps_out, 11;     or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, esc_att_out, 12; or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, jt, 14;          or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, j_next_out, 20;  or.b32 t0, t0, t1;")
    emit_hot_addr("addr64")
    emit_st_u4("addr64", "n0", "n1", "n2", "t0", "hot")
    b.emit("mov.u32 keep_next, 1; bra L_m1_step_done;")

    b.emit("L_m1_write_dead:")
    emit_hot_addr("addr64")
    emit_st_u4("addr64", "0", "0", "0", "0x180", "hot")
    b.emit("bra L_m1_step_done;")

    b.emit("L_m1_dead_chk:")
    b.emit("setp.eq.u32 p1, alive, 0; @p1 bra L_m1_step_done;")
    b.emit("add.u32 loc_ovf, loc_ovf, 1;")
    emit_hot_addr("addr64")
    emit_st_u4("addr64", "0", "0", "0", "0x180", "hot")

    # ---- Write PREF, advance pointers & prefetch next walker BEFORE ndx multiply ----
    b.emit("L_m1_step_done:")
    b.emit("setp.eq.u32 p0, s_idx, 0; @p0 bra L_m1_skip_st_pref;")
    if is_smem3:
        b.emit("setp.ge.u32 p1, b_cur, 3; @p1 bra L_m1_st_pref_g;")
        emit_st_smem_pref("b_cur", acc_next)
        b.emit("bra L_m1_skip_st_pref;")
        b.emit("L_m1_st_pref_g:")
    emit_pref_addr("addr64", "ptr_wx")
    emit_st_fe_global("addr64", acc_next, "pref")
    b.emit("L_m1_skip_st_pref:")

    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, s_idx, 1; setp.ge.u32 p0, t0, t1; @p0 bra L_m1_after_adv;")
    if is_smem3:
        b.emit("and.b32 t2, lflags, 2; setp.ne.u32 p1, t2, 0; selp.u32 t2, 0xffffffff, 1, p1; add.u32 b_cur, b_cur, t2;")
    if is_tiled:
        b.emit("add.s64 ptr_wx, ptr_wx, bstep_u4;")
        b.emit("add.u64 addr64, ptr_wx, 3072;")
        emit_ld_u4("hot_x", "hot_y", "hot_z", "hot_w", "addr64", "hot")
        emit_ld_fe_global(wx, "ptr_wx", "wx")
        b.emit("add.u32 t0, s_idx, 2; setp.ge.u32 p1, t0, t1; @p1 bra L_m1_after_adv;")
        b.emit("add.u64 addr64, ptr_wx, 2048;")
        emit_ld_fe_global(pv, "addr64", "pref")
    else:
        b.emit("add.s64 ptr_wx,  ptr_wx,  bstep_u4;")
        b.emit("add.s64 ptr_hot, ptr_hot, bstep_u4;")
        emit_ld_u4("hot_x", "hot_y", "hot_z", "hot_w", "ptr_hot", "hot")
        emit_ld_fe_global(wx, "ptr_wx", "wx")
        b.emit("add.u32 t0, s_idx, 2; setp.ge.u32 p1, t0, t1; @p1 bra L_m1_after_adv;")
        if is_smem3:
            b.emit("setp.ge.u32 p2, b_cur, 3; @p2 bra L_m1_ldp_g;")
            emit_ld_smem_pref(pv, "b_cur")
            b.emit("bra L_m1_after_adv;")
            b.emit("L_m1_ldp_g:")
        emit_pref_addr("addr64", "ptr_wx")
        emit_ld_fe_global(pv, "addr64", "pref")

    b.emit("L_m1_after_adv:")
    b.emit("setp.eq.u32 p0, keep_next, 0; @p0 bra L_m1_ndx_one;")
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "j_next_out")
    emit_fe_sub_walk(b, tmpf, rx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("selp.u32 t0, 1, 0, p1;")
    b.emit(f"or.b32 {tmpf[0]}, {tmpf[0]}, t0; bra L_m1_ndx_ok;")
    b.emit("L_m1_ndx_one:")
    emit_fe_one(b, tmpf)
    b.emit("L_m1_ndx_ok:")

    b.emit("setp.ne.u32 p0, s_idx, 0; @p0 bra L_m1_acc_mul;")
    emit_fe_mov(b, acc_next, tmpf)
    b.emit("bra L_m1_s_next;")
    b.emit("L_m1_acc_mul:")
    emit_fe_mul(b, acc_next, acc_next, tmpf)

    b.emit("L_m1_s_next:")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 s_idx, s_idx, 1; setp.lt.u32 p0, s_idx, t1; @p0 bra L_m1_s_loop;")

    # End of batch: shared block batch inversion of acc_next -> inv_all
    b.emit("L_m1_do_inv:")
    emit_block_batch_inv_m1(b, inv_all, acc_next, threads)
    b.emit("add.u32 lflags, lflags, 16; bra L_m1_batch_loop;")

    # ---- Epilogue: flush smem3 PREF slots, save inv_all, warp-reduce counters ----
    b.emit("L_m1_batch_end:")
    if is_smem3:
        b.open_scope()
        b.emit(".reg .u32 _blo, _bcap, _bhi, _bb, _i, _pp, _sd, _bth, _ntg, _ib;")
        b.emit(".reg .u64 _wp, _pb;")
        b.emit(".reg .pred _pd, _p;")
        emit_calc_grid_ids("_ntg", "_ib")
        b.emit(f"ld.param.u32 _pp,  [params+{P_OFF['pref_parity']}]; ld.param.u32 _sd, [params+{P_OFF['steps_per_dispatch']}]; ld.param.u32 _bth, [params+{P_OFF['b_th']}];")
        b.emit("ld.param.u64 _wp, [p_w_pts]; mul.lo.u64 _pb, stride_bytes, 6; add.u64 _wp, _wp, _pb;")
        b.emit("add.u32 _bb, _pp, _sd; sub.u32 _bb, _bb, 1; and.b32 _bb, _bb, 1; setp.eq.u32 _pd, _bb, 0;")
        b.emit("selp.u32 _blo, 0, 1, _pd;")
        b.emit("sub.u32 _bcap, _bth, 1; selp.u32 _bcap, _bcap, _bth, _pd;")
        b.emit("min.u32 _bhi, _bcap, 3;")
        b.emit("mov.u32 _bb, _blo;")
        b.emit("L_sm3_fl_loop:")
        b.emit("setp.ge.u32 _p, _bb, _bhi; @_p bra L_sm3_fl_done;")
        emit_ld_smem_pref(tmpf, "_bb")
        b.emit("mad.lo.u32 _i, _bb, _ntg, _ib;")
        b.emit("mul.wide.u32 off64, _i, 16; add.u64 addr64, _wp, off64;")
        b.emit(f"st.global.cg.v4.u32 [addr64], {{{tmpf[0]},{tmpf[1]},{tmpf[2]},{tmpf[3]}}};")
        b.emit("add.u64 addr64, addr64, stride_bytes;")
        b.emit(f"st.global.cg.v4.u32 [addr64], {{{tmpf[4]},{tmpf[5]},{tmpf[6]},{tmpf[7]}}};")
        b.emit("add.u32 _bb, _bb, 1; bra L_sm3_fl_loop;")
        b.emit("L_sm3_fl_done:")
        b.close_scope()

    emit_calc_grid_ids("t2", "t3")
    b.emit("ld.param.u64 addr64, [p_w_pts];")
    if is_tiled:
        b.emit(f"ld.param.u32 t0, [params+{P_OFF['num_walkers']}]; mul.wide.u32 tmp64, t0, 160; add.u64 addr64, addr64, tmp64;")
    else:
        b.emit("shl.b64 tmp64, stride_bytes, 3; add.u64 addr64, addr64, tmp64;")
    b.emit("mul.wide.u32 off64, t3, 16; add.u64 addr64, addr64, off64;")
    b.emit(f"st.global.v4.u32 [addr64], {{{inv_all[0]},{inv_all[1]},{inv_all[2]},{inv_all[3]}}};")
    b.emit("mul.wide.u32 tmp64, t2, 16; add.u64 addr64, addr64, tmp64;")
    b.emit(f"st.global.v4.u32 [addr64], {{{inv_all[4]},{inv_all[5]},{inv_all[6]},{inv_all[7]}}};")

    emit_warp_reduce_counters(b)
    b.emit("L_m1_exit:")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


# ============================================================================
# Shared Wormhole V2 Core for m=2 and m=4 (64-bit hot64 + 15-phase jlog64)
# ============================================================================

def emit_add_smem_code_u128(b: PtxBuilder, sa: Sequence[str], code_reg: str) -> None:
    l_done = b.lbl("asmc_done")
    b.open_scope()
    b.emit(".reg .u32 _j, _neg, _sm, _m0, _m1, _m2, _m3, _cf;")
    b.emit(".reg .u64 _a, _b;")
    b.emit(".reg .pred _p;")
    b.emit(f"and.b32 _j, {code_reg}, 0x3f;")
    b.emit(f"setp.ge.u32 _p, _j, {KNG_LUT_TOT}; @_p bra {l_done};")
    b.emit(f"shr.u32 _neg, {code_reg}, 9; and.b32 _neg, _neg, 1; neg.s32 _sm, _neg;")
    b.emit("mul.wide.u32 _a, _j, 4; mov.u64 _b, s_jm; add.u64 _a, _b, _a;")
    b.emit(f"ld.shared.u32 _m0, [_a+{0 * KNG_LUT_TOT * 4}];")
    b.emit(f"ld.shared.u32 _m1, [_a+{1 * KNG_LUT_TOT * 4}];")
    b.emit(f"ld.shared.u32 _m2, [_a+{2 * KNG_LUT_TOT * 4}];")
    b.emit(f"ld.shared.u32 _m3, [_a+{3 * KNG_LUT_TOT * 4}];")
    b.emit("xor.b32 _m0, _m0, _sm; xor.b32 _m1, _m1, _sm; xor.b32 _m2, _m2, _sm; xor.b32 _m3, _m3, _sm;")
    b.emit("add.cc.u32  _cf, _sm, 1;")
    b.emit(f"addc.cc.u32 {sa[0]}, {sa[0]}, _m0;")
    b.emit(f"addc.cc.u32 {sa[1]}, {sa[1]}, _m1;")
    b.emit(f"addc.cc.u32 {sa[2]}, {sa[2]}, _m2;")
    b.emit(f"addc.u32    {sa[3]}, {sa[3]}, _m3;")
    b.emit(f"{l_done}:")
    b.close_scope()


_SM75_CACHE_OPS: Dict[str, Tuple[str, str, str, str, str, str]] = {
    "": ("ld.global.cg", "st.global", "ld.global.lu", "st.global.cg", "ld.global.cg", "st.global"),
    "stream_cs": ("ld.global.cs", "st.global", "ld.global.cs", "st.global.cs", "ld.global.cs", "st.global"),
    "stream_cs_stcs": ("ld.global.cs", "st.global.cs", "ld.global.cs", "st.global.cs", "ld.global.cs", "st.global.cs"),
    "stream_cs_stwt": ("ld.global.cs", "st.global.wt", "ld.global.cs", "st.global.wt", "ld.global.cs", "st.global.wt"),
}


def _sm75_cache_ops(cache_mode: str, use_l2_pol: bool) -> Tuple[str, str, str, str, str, str]:
    key = "" if use_l2_pol else cache_mode
    if key not in _SM75_CACHE_OPS:
        raise ValueError(f"Unknown sm75_cache_mode: {cache_mode!r}")
    return _SM75_CACHE_OPS[key]


def emit_load_jlog_phase_m24(b: PtxBuilder) -> None:
    if b.sm == 75:
        b.emit(f"ld.param.u32 j_phase, [params+{P_OFF['jlog_phase']}];")
        b.emit("setp.ge.u32 p0, j_phase, 10; sub.u32 t0, j_phase, 10; selp.u32 sub_phase, t0, j_phase, p0;")
        b.emit("setp.ge.u32 p0, sub_phase, 5; sub.u32 t0, sub_phase, 5; selp.u32 sub_phase, t0, sub_phase, p0;")
    else:
        b.emit(f"ld.param.u32 t0, [params+{P_OFF['jlog_phase']}];")
        b.emit("rem.u32 j_phase, t0, 15; rem.u32 sub_phase, j_phase, 5;")


def emit_m24_ec_step_body(
    b: PtxBuilder,
    threads: int,
    early_wy: bool,
    wx: Sequence[str],
    wlam: Sequence[str],
    inv_b: Sequence[str],
    rx: Sequence[str],
    tmpf: Sequence[str],
    tmpg: Sequence[str],
    ld_wy_fn,
    st_wx_fn,
    st_wy_fn,
    st_hot_fn,
    ld_cold_u4_fn,
    st_cold_u4_fn,
    ld_cold_u2_fn,
    st_cold_u2_fn,
    ec_hot_base: int = 2,
    unified_lut: bool = False,
    addr_jt_reg: str = "",
) -> None:
    """Shared 100% bit-exact Wormhole V2 + 15-phase jlog64 step body for m=2 and m=4."""
    def emit_calc_idx_m24(r_idx: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _nc, _ct, _ti, _ntg, _ib, _bth, _dn, _f, _bc; .reg .pred _pd;")
        b.emit("mov.u32 _nc, %nctaid.x; mov.u32 _ct, %ctaid.x; mov.u32 _ti, %tid.x;")
        b.emit(f"mul.lo.u32 _ntg, _nc, {threads};")
        b.emit(f"mad.lo.u32 _ib,  _ct, {threads}, _ti;")
        b.emit(f"ld.param.u32 _bth, [params+{P_OFF['b_th']}];")
        b.emit("sub.u32 _dn, _bth, 1; sub.u32 _dn, _dn, s_idx;")
        b.emit("and.b32 _f, lflags, 4; setp.ne.u32 _pd, _f, 0; selp.u32 _bc, _dn, s_idx, _pd;")
        b.emit(f"mad.lo.u32 {r_idx}, _bc, _ntg, _ib;")
        b.close_scope()

    emit_fe_zero(b, rx)
    b.emit("mov.u32 j_next_out, 0; mov.u32 keep_next, 0;")
    b.emit("setp.eq.u32 p0, alive, 0; @p0 bra L_m24_step_done;")
    b.emit("mov.u32 hout_x, 0x300000; mov.u32 hout_y, 0;")
    b.emit("setp.ne.u32 p0, was_z, 0; @p0 bra L_m24_st_hot;")

    if not early_wy:
        ld_wy_fn(wlam, "ptr_xy")

    # Decode it & step_neg locally from hot_x (mode/eps_in/esc_att decoded AFTER limb7_sign!)
    if unified_lut:
        b.open_scope()
        b.emit(".reg .u64 _ao, _ait;")
        emit_ld_smem_fe_off(b, tmpf, addr_jt_reg, 0, 832)
        b.emit("and.b32 t0, hot_x, 0x3f;")
        b.emit("mul.wide.u32 _ao, t0, 16; mov.u64 _ait, s_lut; add.u64 _ait, _ait, _ao;")
        emit_ld_smem_fe_off(b, tmpg, "_ait", 0, 832)
        emit_fe_sub_walk(b, tmpf, tmpf, tmpg)
        emit_fe_mul(b, rx, wlam, tmpf, hot_idx=ec_hot_base)

        # Issue BOTH s_jy[jt] and s_jy[it] LDS.128 back-to-back to hide SMEM latency!
        emit_ld_smem_fe_off(b, tmpf, addr_jt_reg, 1664, 2496)
        emit_ld_smem_fe_off(b, tmpg, "_ait", 1664, 2496)
        b.close_scope()
    else:
        emit_ld_smem_fe(b, tmpf, "s_jx_lo", "s_jx_hi", "jt")
        b.emit("and.b32 t0, hot_x, 0x3f;")
        emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "t0")
        emit_fe_sub_walk(b, tmpf, tmpf, tmpg)
        emit_fe_mul(b, rx, wlam, tmpf, hot_idx=ec_hot_base)

        # Issue BOTH s_jy[jt] and s_jy[it] LDS.128 back-to-back to hide SMEM latency!
        emit_ld_smem_fe(b, tmpf, "s_jy_lo", "s_jy_hi", "jt")
        b.emit("and.b32 t0, hot_x, 0x3f;")
        emit_ld_smem_fe(b, tmpg, "s_jy_lo", "s_jy_hi", "t0")
    b.emit("shr.u32 t0, hot_x, 14; and.b32 t0, t0, 1;")
    emit_fe_neg_cond_walk_nz(b, tmpf, "t0")
    emit_fe_add_wh_norm(b, tmpf, tmpg, tmpf)
    emit_fe_add_lazy_wh(b, rx, rx, tmpf)

    emit_fe_mul(b, tmpf, rx, inv_b, hot_idx=ec_hot_base + 1)
    emit_fe_add_wh_norm(b, wlam, wlam, tmpf)
    emit_fe_is_zero(b, "p1", wlam)
    b.emit("@p1 bra L_m24_lam_z;")
    b.emit("shr.u32 t0, hot_x, 14; and.b32 t0, t0, 1; xor.b32 t0, t0, 1;")
    emit_fe_neg_cond_walk_nz(b, wlam, "t0")
    b.emit("L_m24_lam_z:")

    emit_fe_sqr(b, tmpf, wlam)
    if unified_lut:
        emit_ld_smem_fe_off(b, tmpg, addr_jt_reg, 0, 832)
    else:
        emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    st_wy_fn(wlam)

    emit_fe_sub2_norm(b, rx, tmpf, wx, tmpg)
    if unified_lut:
        b.emit(f"ld.shared.u32 t3, [{addr_jt_reg}+2508];")
    else:
        emit_ld_smem_jy7(b, "t3", "jt")
    emit_fe_sub_walk(b, tmpf, rx, tmpg)
    emit_limb7_sign(b, "sgn", "t3", "jt", wlam, tmpf, threads, addr_jt_reg=addr_jt_reg)

    b.emit("setp.ne.s32 p1, sgn, 0; @p1 bra L_m24_sgn_nz;")
    b.emit("add.u32 loc_ovf, loc_ovf, 1; bra L_m24_st_hot;")

    b.emit("L_m24_sgn_nz:")
    b.emit("add.u32 loc_tot, loc_tot, 1;")
    b.emit(f"setp.lt.u32 p1, jt, {KNG_JUMP_COUNT}; @p1 bra L_m24_cnt_ok;")
    b.emit(f"setp.lt.u32 p2, jt, {KNG_HOT_JUMP_TOT}; selp.u32 t0, 1, 0x10000, p2; add.u32 loc_eb, loc_eb, t0;")
    b.emit("L_m24_cnt_ok:")

    # NOW unpack mode, eps_in, esc_att (after all EC fe_mul/fe_sqr!)
    b.emit("shr.u32 mode,    hot_x, 20; and.b32 mode,    mode,    7;")
    b.emit("shr.u32 eps_in,  hot_x, 23; and.b32 eps_in,  eps_in,  1;")
    b.emit("shr.u32 esc_att, hot_x, 12; and.b32 esc_att, esc_att, 3;")

    b.emit("setp.lt.s32 p1, sgn, 0; selp.u32 raw_neg, 1, 0, p1;")
    b.emit("xor.b32 eps_step, eps_in, raw_neg;")
    b.emit(f"mul.lo.u32 t0, {rx[3]}, 0x9e3779b9; xor.b32 t0, {rx[2]}, t0; and.b32 jc, t0, 15;")
    b.emit(f"setp.ne.u32 p_bounced, mode, {KNG_MODE_CANON_ESC};")
    b.emit("setp.eq.and.u32 p_bounced, raw_neg, 1, p_bounced;")
    b.emit("setp.eq.and.u32 p_bounced, jc, jt, p_bounced;")
    b.emit(f"setp.lt.and.u32 p_bounced, jt, {KNG_JUMP_COUNT}, p_bounced;")
    b.emit("@!p_bounced bra L_m24_bnc_done;")
    emit_fe_lt_prenorm(b, "p_bounced", wx, rx)
    b.emit("L_m24_bnc_done:")

    b.emit("mov.u32 died, 0;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['any_dp_hi']}];")
    b.emit(f"setp.le.u32 p2, {rx[5]}, t0;")  # p2 = may_dp (prob < 2^-20)

    def emit_call_flush_jlog15(do_store_expr: str) -> None:
        b.open_scope()
        b.emit(".reg .u64 _csjm, _cwh, _cwj; .reg .u32 _cst, _cid, _ccode, _cds, _cdied;")
        emit_calc_idx_m24("_cid")
        if unified_lut:
            b.emit("cvta.shared.u64 _csjm, s_lut; add.u64 _csjm, _csjm, 3328;")
        else:
            b.emit("cvta.shared.u64 _csjm, s_jm;")
        b.emit("ld.param.u64 _cwh, [p_w_hot128]; ld.param.u64 _cwj, [p_w_jlog64];")
        b.emit(f"ld.param.u32 _cst, [params+{P_OFF['num_walkers']}];")
        b.emit("selp.u32 _ccode, 63, jt, p_bounced; shl.b32 _cds, eps_in, 9; or.b32 _ccode, _ccode, _cds;")
        b.emit(do_store_expr)
        b.emit("{")
        b.emit("    .param .u64 _psjm, _pwh, _pwj; .param .u32 _pst, _pid, _phx, _phy, _pcc, _pds, _pdied;")
        b.emit("    st.param.u64 [_psjm], _csjm; st.param.u64 [_pwh], _cwh; st.param.u64 [_pwj], _cwj;")
        b.emit("    st.param.u32 [_pst], _cst; st.param.u32 [_pid], _cid; st.param.u32 [_phx], hot_x; st.param.u32 [_phy], hot_y;")
        b.emit("    st.param.u32 [_pcc], _ccode; st.param.u32 [_pds], _cds;")
        b.emit("    call (_pdied), fn_flush_jlog15_cold, (_psjm,_pwh,_pwj,_pst,_pid,_phx,_phy,_pcc,_pds);")
        b.emit("    ld.param.u32 _cdied, [_pdied];")
        b.emit("}")
        b.emit("or.b32 died, died, _cdied;")
        b.close_scope()

    # Phase == 14 cold flush of 15 jump codes (stores immediately unless p2 may_dp is true!)
    b.emit("setp.ne.u32 p1, j_phase, 14; @p1 bra L_m24_after_fl15;")
    emit_call_flush_jlog15("selp.u32 _cds, 0, 1, p2;")
    b.emit("add.u32 loc_ovf, loc_ovf, died;")
    b.emit("L_m24_after_fl15:")

    # Cold DP check (p2 = rx[5] <= any_dp_hi)
    b.emit("setp.eq.u32 p1, died, 0; and.pred p1, p1, p2;")
    b.emit("@!p1 bra L_m24_dp_done;")
    b.open_scope()
    b.emit(".reg .u32 _cL,_ckm,_cdh,_cdl,_cmh,_cml,_cem,_cst,_cid;")
    b.emit(".reg .u64 _clut,_cwm,_cwh,_cwj,_cwr,_cdo;")
    emit_calc_idx_m24("_cid")
    b.emit(f"ld.param.u32 _cL,  [params+{P_OFF['sched_L']}]; ld.param.u32 _ckm, [params+{P_OFF['k_br_mask']}]; ld.param.u32 _cst, [params+{P_OFF['num_walkers']}];")
    b.emit(f"ld.param.u32 _cdh, [params+{P_OFF['dp_thresh_hi']}]; ld.param.u32 _cdl, [params+{P_OFF['dp_thresh_lo']}];")
    b.emit(f"ld.param.u32 _cmh, [params+{P_OFF['micro_dp_hi']}]; ld.param.u32 _cml, [params+{P_OFF['micro_dp_lo']}];")
    b.emit(f"ld.param.u32 _cem, [params+{P_OFF['enable_micro_dp']}];")
    b.emit("ld.param.u64 _clut, [p_lut]; ld.param.u64 _cwm, [p_w_meta]; ld.param.u64 _cwh, [p_w_hot128];")
    b.emit("ld.param.u64 _cwj, [p_w_jlog64]; ld.param.u64 _cwr, [p_w_rare]; ld.param.u64 _cdo, [p_dp_out];")
    b.emit("{")
    b.emit("    .param .u32 _pL,_pkm,_pdh,_pdl,_pmh,_pml,_pem, _pst,_pid,_pph, _px0,_px1,_px2,_px3,_px4,_px5,_px6,_px7, _phx,_phy,_pcj,_pcei,_peo, _pret;")
    b.emit("    .param .u64 _plut,_pwm,_pwh,_pwj,_pwr,_pdo;")
    b.emit("    st.param.u32 [_pL], _cL; st.param.u32 [_pkm], _ckm;")
    b.emit("    st.param.u32 [_pdh], _cdh; st.param.u32 [_pdl], _cdl; st.param.u32 [_pmh], _cmh; st.param.u32 [_pml], _cml; st.param.u32 [_pem], _cem;")
    b.emit("    st.param.u64 [_plut], _clut; st.param.u64 [_pwm], _cwm; st.param.u64 [_pwh], _cwh;")
    b.emit("    st.param.u64 [_pwj], _cwj; st.param.u64 [_pwr], _cwr; st.param.u64 [_pdo], _cdo;")
    b.emit("    st.param.u32 [_pst], _cst; st.param.u32 [_pid], _cid; st.param.u32 [_pph], j_phase;")
    for i in range(8):
        b.emit(f"    st.param.u32 [_px{i}], {rx[i]};")
    b.emit("    st.param.u32 [_phx], hot_x; st.param.u32 [_phy], hot_y; st.param.u32 [_pcj], jt; st.param.u32 [_pcei], eps_in; st.param.u32 [_peo], eps_step;")
    b.emit("    call (_pret), fn_emit_dp_cold_m2, (_pL,_pkm,_pdh,_pdl,_pmh,_pml,_pem,_plut,_pwm,_pwh,_pwj,_pwr,_pdo,_pst,_pid,_pph,_px0,_px1,_px2,_px3,_px4,_px5,_px6,_px7,_phx,_phy,_pcj,_pcei,_peo);")
    b.emit("    ld.param.u32 t0, [_pret];")
    b.emit("}")
    b.close_scope()
    b.emit("setp.ne.u32 p1, t0, 0; selp.u32 died, 1, died, p1;")
    # If j_phase==14 && !died, commit the deferred w_hot128 store now (only on 1/15 * 2^-20 micro-DP/false-pos!)
    b.emit("setp.eq.u32 p1, j_phase, 14; setp.eq.and.u32 p1, died, 0, p1; @!p1 bra L_m24_dp_done;")
    emit_call_flush_jlog15("mov.u32 _cds, 1;")
    b.emit("L_m24_dp_done:")

    # Bounce rollback + store WX
    b.emit("@!p_bounced bra L_m24_no_rb;")
    emit_fe_mov(b, rx, wx)
    b.emit("L_m24_no_rb:")
    st_wx_fn(rx)

    # Flush15 already stored in fn_flush_jlog15_cold; otherwise encode code10 / spill5
    b.emit("mov.u32 code10, 0;")
    b.emit("setp.ne.u32 p1, died, 0; @p1 bra L_m24_st_hot;")
    b.emit("setp.eq.u32 p1, j_phase, 14; @p1 bra L_m24_next_jmp;")

    b.emit("L_m24_mk_code:")
    b.emit("selp.u32 t0, 63, jt, p_bounced; shl.b32 t1, eps_in, 9; or.b32 code10, t0, t1;")
    b.emit("setp.ne.u32 p1, sub_phase, 4; @p1 bra L_m24_next_jmp;")
    b.emit("shr.u32 t0, hot_x, 24; shl.b32 t1, code10, 8; or.b32 t0, t0, t1;")
    emit_calc_idx_m24("t2")
    b.emit("ld.param.u64 addr64, [p_w_jlog64];")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['num_walkers']}];")
    b.emit("setp.eq.u32 p1, j_phase, 9; selp.u32 t1, t1, 0, p1; add.u32 t1, t1, t2;")
    b.emit("mul.wide.u32 off64, t1, 8; add.u64 addr64, addr64, off64;")
    st_cold_u2_fn("addr64", "hot_y", "t0")

    b.emit("L_m24_next_jmp:")
    b.emit(f"setp.ne.u32 p1, mode, {KNG_MODE_CANON_ESC};")
    b.emit("setp.eq.and.u32 p1, raw_neg, 1, p1; setp.eq.and.u32 p1, jc, jt, p1;")
    b.emit("@p1 bra L_m24_esc_jmp;")
    b.emit("mov.u32 eps_out, eps_step; mov.u32 step_neg_out, raw_neg; mov.u32 esc_att_out, 0; mov.u32 j_next_out, jc;")
    b.emit("bra L_m24_mode_chk;")

    b.emit("L_m24_esc_jmp:")
    b.emit("mov.u32 step_neg_out, 1;")
    b.emit(f"mul.lo.u32 t0, {rx[1]}, 0x9e3779b9; xor.b32 t0, {rx[0]}, t0;")
    b.emit("@!p_bounced bra L_m24_esc_nobnc;")
    b.emit("mov.u32 eps_out, eps_in; mov.u32 esc_att_out, 1;")
    b.emit(f"and.b32 t0, t0, 3; add.u32 j_next_out, t0, {KNG_JUMP_COUNT}; bra L_m24_mode_chk;")
    b.emit("L_m24_esc_nobnc:")
    b.emit("mov.u32 eps_out, eps_step;")
    b.emit(f"add.u32 t0, t0, esc_att; and.b32 t0, t0, 3; add.u32 j_next_out, t0, {KNG_JUMP_COUNT};")
    b.emit("add.u32 esc_att_out, esc_att, 1; and.b32 esc_att_out, esc_att_out, 3;")

    b.emit("L_m24_mode_chk:")
    b.emit("mov.u32 next_mode, mode;")
    b.emit("and.b32 t0, lflags, 1;")
    b.emit(f"setp.ne.u32 p1, mode, {KNG_MODE_NORM}; setp.ne.or.u32 p1, t0, 0, p1;")
    b.emit("@!p1 bra L_m24_pack_hot;")
    b.open_scope()
    b.emit(".reg .u64 _cmt, _cwm, _cwr, _cdo; .reg .u32 _pk, _cst, _cid;")
    emit_calc_idx_m24("_cid")
    b.emit(f"ld.param.u64 _cmt, [params+{P_OFF['max_trail_ticks']}]; ld.param.u32 _cst, [params+{P_OFF['num_walkers']}];")
    b.emit("ld.param.u64 _cwm, [p_w_meta]; ld.param.u64 _cwr, [p_w_rare]; ld.param.u64 _cdo, [p_dp_out];")
    b.emit("shl.b32 _pk, j_next_out, 8; or.b32 _pk, _pk, mode;")
    b.emit("shl.b32 t1, esc_att_out, 16; or.b32 _pk, _pk, t1;")
    b.emit("shl.b32 t1, t0, 24; or.b32 _pk, _pk, t1;")
    b.emit("{")
    b.emit("    .param .u64 _pmt, _pwm, _pwr, _pdo; .param .u32 _pst, _pid, _ppk, _px0, _px1, _pret;")
    b.emit("    st.param.u64 [_pmt], _cmt; st.param.u64 [_pwm], _cwm; st.param.u64 [_pwr], _cwr; st.param.u64 [_pdo], _cdo;")
    b.emit(f"    st.param.u32 [_pst], _cst; st.param.u32 [_pid], _cid; st.param.u32 [_ppk], _pk; st.param.u32 [_px0], {rx[0]}; st.param.u32 [_px1], {rx[1]};")
    b.emit("    call (_pret), fn_step_canon_or_rare_cold, (_pmt,_pwm,_pwr,_pdo,_pst,_pid,_ppk,_px0,_px1);")
    b.emit("    ld.param.u32 mj, [_pret];")
    b.emit("}")
    b.close_scope()
    b.emit("and.b32 next_mode, mj, 0xff; shr.u32 j_next_out, mj, 8;")
    b.emit(f"setp.eq.u32 p1, next_mode, {KNG_MODE_DEAD}; @p1 bra L_m24_st_hot;")

    b.emit("L_m24_pack_hot:")
    b.emit("and.b32 t0, jt, 0x3f;")
    b.emit("shl.b32 t1, j_next_out, 6;   or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, esc_att_out, 12; or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, step_neg_out, 14; or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, next_mode, 20;   or.b32 t0, t0, t1;")
    b.emit("shl.b32 t1, eps_out, 23;     or.b32 t0, t0, t1;")
    b.emit("mov.u32 hout_x, t0; mov.u32 hout_y, 0;")
    b.emit("setp.eq.u32 p1, sub_phase, 4; @p1 bra L_m24_keep;")
    b.emit("mul.lo.u32 t1, sub_phase, 10; shl.b32 t1, code10, t1; or.b32 hout_y, hot_y, t1;")
    b.emit("setp.ne.u32 p1, sub_phase, 3; @p1 bra L_m24_keep;")
    b.emit("shr.u32 t1, code10, 2; shl.b32 t1, t1, 24; or.b32 hout_x, hout_x, t1;")
    b.emit("L_m24_keep:")
    b.emit("mov.u32 keep_next, 1;")

    b.emit("L_m24_st_hot:")
    st_hot_fn("hout_x", "hout_y")
    b.emit("L_m24_step_done:")


# ============================================================================
# Entry Generator 2: m=2 (2-lane cooperative tiled + 15-phase jlog64)
# ============================================================================

def emit_entry_m2(b: PtxBuilder, spec: EntrySpec) -> None:
    sm = b.sm
    threads = spec.threads
    num_warps = threads // 32
    use_l2_pol = (sm >= 80)
    unified_lut = (sm == 75)
    precomp_bstep = (sm == 75)

    b.emit(
        f"// @btcroo-meta sm={sm} kernel_id={spec.kernel_id} entry={spec.entry_name} "
        f"m=2 bblk=0 threads={threads} min_blocks={spec.min_blocks} smem={spec.smem_bytes}"
    )
    if spec.default_b_th > 0:
        b.emit(f"// @btcroo-tune sm={sm} b_th={spec.default_b_th}")
    b.emit(f".visible .entry {spec.entry_name}(")
    b.emit("    .param .align 8 .b8 params[128],")
    b.emit("    .param .u64 p_lut,")
    b.emit("    .param .u64 p_w_pts,")
    b.emit("    .param .u64 p_w_meta,")
    b.emit("    .param .u64 p_w_hot128,")
    b.emit("    .param .u64 p_w_hot64,")
    b.emit("    .param .u64 p_w_jlog64,")
    b.emit("    .param .u64 p_w_rare,")
    b.emit("    .param .u64 p_dp_out")
    b.emit(")")
    b.emit(f".maxntid {threads}, 1, 1")
    b.emit(f".minnctapersm {spec.min_blocks}")
    if spec.maxnreg > 0:
        b.emit(f".maxnreg {spec.maxnreg}")
    b.open_scope()

    if unified_lut:
        b.emit(f".shared .align 16 .b8 s_lut[{5 * KNG_LUT_TOT * 16}];")
    else:
        b.emit(f".shared .align 16 .b8 s_jx_lo[{KNG_LUT_TOT * 16}];")
        b.emit(f".shared .align 16 .b8 s_jx_hi[{KNG_LUT_TOT * 16}];")
        b.emit(f".shared .align 16 .b8 s_jy_lo[{KNG_LUT_TOT * 16}];")
        b.emit(f".shared .align 16 .b8 s_jy_hi[{KNG_LUT_TOT * 16}];")
        b.emit(f".shared .align 16 .b8 s_jm[{4 * KNG_LUT_TOT * 4}];")
    b.emit(f".shared .align 16 .b8 s_warp_roots[{2 * num_warps * 32}];")

    # Minimal live GPR set: lflags[0]=do_rare, [1]=wx_is_last, [2]=dir_down, [31:4]=batch
    if precomp_bstep:
        b.emit(".reg .u64 ptr_xy, ptr_pref, ptr_hot, bstep_hot, bstep_xy, bstep_pref, tmp64, off64, addr64;")
    else:
        b.emit(".reg .u64 ptr_xy, ptr_pref, ptr_hot, bstep_hot, tmp64, off64, addr64;")
    if unified_lut:
        b.emit(".reg .u64 addr_jt;")
    b.emit(".reg .u32 loc_tot, loc_eb, loc_ovf, lflags, j_phase, sub_phase, s_idx;")
    b.emit(".reg .u32 hot_x, hot_y, hout_x, hout_y, mode, alive, jt, was_z, keep_next, j_next_out;")
    b.emit(".reg .u32 eps_in, esc_att, raw_neg, eps_step, jc, died, code10;")
    b.emit(".reg .u32 step_neg_out, eps_out, esc_att_out, next_mode, mj;")
    b.emit(".reg .s32 sgn;")
    b.emit(".reg .u32 t0, t1, t2, t3;")
    b.emit(".reg .pred p0, p1, p2, p_odd, p_even_s, p_bounced;")
    state_p = decl_fe(b, "stp_")
    aux_p = decl_fe(b, "aux_")
    wx = decl_fe(b, "wx_")
    wlam = decl_fe(b, "wl_")
    pv = decl_fe(b, "p_")
    inv_b = decl_fe(b, "invb_")
    rx = decl_fe(b, "rx_")
    tmpf = decl_fe(b, "tf_")
    tmpg = decl_fe(b, "tg_")

    def emit_grid_ids_m2(r_ntg: str, r_ib: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _nc, _ct, _ti;")
        b.emit("mov.u32 _nc, %nctaid.x; mov.u32 _ct, %ctaid.x; mov.u32 _ti, %tid.x;")
        b.emit(f"mul.lo.u32 {r_ntg}, _nc, {threads};")
        b.emit(f"mad.lo.u32 {r_ib},  _ct, {threads}, _ti;")
        b.close_scope()

    b.emit("mov.u32 t0, %tid.x; and.b32 t0, t0, 1; setp.ne.u32 p_odd, t0, 0;")

    emit_preload_lut_smem(b, threads, pack_jm_u4=True, unified_lut=unified_lut)

    b.emit("mov.u32 loc_tot, 0; mov.u32 loc_eb, 0; mov.u32 loc_ovf, 0; mov.u32 lflags, 0;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['steps_per_dispatch']}];")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit(f"ld.param.u32 t2, [params+{P_OFF['num_walkers']}];")
    b.emit(f"mov.u32 t3, %nctaid.x; mul.lo.u32 t3, t3, {threads};")
    b.emit("setp.eq.u32 p0, t0, 0; setp.eq.or.u32 p0, t3, 0, p0;")
    b.emit("setp.lt.or.u32 p0, t1, 2, p0; and.b32 t0, t1, 1; setp.ne.or.u32 p0, t0, 0, p0;")
    b.emit("mul.wide.u32 tmp64, t1, t3; cvt.u64.u32 off64, t2; setp.gt.or.u64 p0, tmp64, off64, p0;")
    b.emit("@p0 bra L_m2_exit;")

    if use_l2_pol:
        b.emit(f"ld.param.u32 t0, [params+{P_OFF['persist_l2_bytes']}]; cvt.u64.u32 tmp64, t0; mul.wide.u32 off64, t2, 56;")
        b.emit("setp.ge.u64 p0, tmp64, off64; selp.u32 t0, 2, 0, p0; or.b32 lflags, lflags, t0;")

    ld_xy_op, st_xy_op, ld_pref_op, st_pref_op, ld_hot_op, st_hot_op = _sm75_cache_ops(
        spec.sm75_cache_mode, use_l2_pol
    )

    def ld_wx(dst: Sequence[str], ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl, _pn, _pw; .reg .u32 _fb; .reg .pred _pf;")
            b.emit("createpolicy.fractional.L2::evict_last.b64 _pl, 1.0; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit("and.b32 _fb, lflags, 2; setp.ne.u32 _pf, _fb, 0; selp.u64 _pw, _pl, _pn, _pf;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}], _pw;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+512], _pw;")
            b.close_scope()
        else:
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}];")
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+512];")

    def st_wx(src: Sequence[str]) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl, _pn, _pw; .reg .u32 _fb; .reg .pred _pf;")
            b.emit("createpolicy.fractional.L2::evict_last.b64 _pl, 1.0; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit("and.b32 _fb, lflags, 2; setp.ne.u32 _pf, _fb, 0; selp.u64 _pw, _pl, _pn, _pf;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy],     {{{src[0]},{src[1]},{src[2]},{src[3]}}}, _pw;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy+512], {{{src[4]},{src[5]},{src[6]},{src[7]}}}, _pw;")
            b.close_scope()
        else:
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy],     {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy+512], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")

    def ld_wy(dst: Sequence[str], ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pn; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}+1024], _pn;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+1536], _pn;")
            b.close_scope()
        else:
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}+1024];")
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+1536];")

    def st_wy(src: Sequence[str]) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pn; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy+1024], {{{src[0]},{src[1]},{src[2]},{src[3]}}}, _pn;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy+1536], {{{src[4]},{src[5]},{src[6]},{src[7]}}}, _pn;")
            b.close_scope()
        else:
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy+1024], {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy+1536], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")

    def ld_pref(dst: Sequence[str], ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}], _pl;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+256], _pl;")
            b.close_scope()
        else:
            b.emit(f"{ld_pref_op}.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}];")
            b.emit(f"{ld_pref_op}.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+256];")

    def st_pref(ptr: str, src: Sequence[str]) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{ptr}],     {{{src[0]},{src[1]},{src[2]},{src[3]}}}, _pl;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{ptr}+256], {{{src[4]},{src[5]},{src[6]},{src[7]}}}, _pl;")
            b.close_scope()
        else:
            b.emit(f"{st_pref_op}.v4.u32 [{ptr}],     {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
            b.emit(f"{st_pref_op}.v4.u32 [{ptr}+256], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")

    def ld_hot(hx: str, hy: str, ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v2.u32 {{{hx}, {hy}}}, [{ptr}], _pl;")
            b.close_scope()
        else:
            b.emit(f"{ld_hot_op}.v2.u32 {{{hx}, {hy}}}, [{ptr}];")

    def st_hot(hx: str, hy: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v2.u32 [ptr_hot], {{{hx}, {hy}}}, _pl;")
            b.close_scope()
        else:
            b.emit(f"{st_hot_op}.v2.u32 [ptr_hot], {{{hx}, {hy}}};")

    def ld_cold_u4(r0: str, r1: str, r2: str, r3: str, ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{ptr}], _pf;")
            b.close_scope()
        else:
            b.emit(f"ld.global.cs.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{ptr}];")

    def st_cold_u4(ptr: str, r0: str, r1: str, r2: str, r3: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{ptr}], {{{r0},{r1},{r2},{r3}}}, _pf;")
            b.close_scope()
        else:
            b.emit(f"st.global.wt.v4.u32 [{ptr}], {{{r0},{r1},{r2},{r3}}};")

    def ld_cold_u2(r0: str, r1: str, ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v2.u32 {{{r0},{r1}}}, [{ptr}], _pf;")
            b.close_scope()
        else:
            b.emit(f"ld.global.cs.v2.u32 {{{r0},{r1}}}, [{ptr}];")

    def st_cold_u2(ptr: str, r0: str, r1: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v2.u32 [{ptr}], {{{r0},{r1}}}, _pf;")
            b.close_scope()
        else:
            b.emit(f"st.global.wt.v2.u32 [{ptr}], {{{r0},{r1}}};")

    def calc_xy_ptr(dst: str, idx_r: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _w, _l; .reg .u64 _o1, _o2, _wp;")
        b.emit("ld.param.u64 _wp, [p_w_pts];")
        b.emit(f"shr.u32 _w, {idx_r}, 5; and.b32 _l, {idx_r}, 31;")
        b.emit("mul.wide.u32 _o1, _w, 2048; mul.wide.u32 _o2, _l, 16;")
        b.emit(f"add.u64 _o1, _o1, _o2; add.u64 {dst}, _wp, _o1;")
        b.close_scope()

    def calc_pref2_ptr(dst: str, pidx_r: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _w, _l, _st; .reg .u64 _o1, _o2, _wp, _pp;")
        b.emit(f"ld.param.u64 _wp, [p_w_pts]; ld.param.u32 _st, [params+{P_OFF['num_walkers']}]; mul.wide.u32 _pp, _st, 96;")
        b.emit(f"shr.u32 _w, {pidx_r}, 4; and.b32 _l, {pidx_r}, 15;")
        b.emit("mul.wide.u32 _o1, _w, 512; mul.wide.u32 _o2, _l, 16;")
        b.emit(f"add.u64 _o1, _o1, _o2; add.u64 _o1, _o1, _pp; add.u64 {dst}, _wp, _o1;")
        b.close_scope()

    # ---- Initial state_p load OR prefix init ----
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['pref_valid']}];")
    b.emit("setp.eq.u32 p0, t0, 0; @p0 bra L_m2_init_pref;")
    emit_fe_one(b, state_p)
    b.emit("@p_odd bra L_m2_batch_start;")
    emit_grid_ids_m2("t2", "t3")  # t2=n_thr_grid, t3=idx_base
    b.emit(f"ld.param.u64 addr64, [p_w_pts]; ld.param.u32 t0, [params+{P_OFF['num_walkers']}]; mul.wide.u32 tmp64, t0, 128; add.u64 addr64, addr64, tmp64;")
    b.emit("shr.u32 t0, t3, 1; mul.wide.u32 off64, t0, 16; add.u64 addr64, addr64, off64;")
    b.emit(f"ld.global.v4.u32 {{{state_p[0]},{state_p[1]},{state_p[2]},{state_p[3]}}}, [addr64];")
    b.emit("shr.u32 t1, t2, 1; mul.wide.u32 tmp64, t1, 16; add.u64 addr64, addr64, tmp64;")
    b.emit(f"ld.global.v4.u32 {{{state_p[4]},{state_p[5]},{state_p[6]},{state_p[7]}}}, [addr64];")
    b.emit("bra L_m2_batch_start;")

    b.emit("L_m2_init_pref:")
    emit_fe_one(b, aux_p)
    b.emit("mov.u32 s_idx, 0;")
    b.emit("L_m2_ip_loop:")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['b_th']}];")
    b.emit("setp.ge.u32 p0, s_idx, t0; @p0 bra L_m2_ip_inv;")
    emit_grid_ids_m2("t2", "t3")
    b.emit("mad.lo.u32 t0, s_idx, t2, t3;")
    b.emit("ld.param.u64 addr64, [p_w_hot64]; mul.wide.u32 off64, t0, 8; add.u64 addr64, addr64, off64; ld.global.cs.u32 hot_x, [addr64];")
    calc_xy_ptr("ptr_xy", "t0")
    b.emit(f"{ld_xy_op}.v4.u32 {{{wx[0]},{wx[1]},{wx[2]},{wx[3]}}}, [ptr_xy];")
    b.emit(f"{ld_xy_op}.v4.u32 {{{wx[4]},{wx[5]},{wx[6]},{wx[7]}}}, [ptr_xy+512];")
    b.emit("shr.u32 mode, hot_x, 20; and.b32 mode, mode, 7;")
    emit_fe_one(b, tmpf)
    b.emit(f"setp.eq.u32 p0, mode, {KNG_MODE_DEAD}; @p0 bra L_m2_ip_dx_ok;")
    b.emit("shr.u32 jt, hot_x, 6; and.b32 jt, jt, 0x3f;")
    if unified_lut:
        emit_ld_smem_fe_unified(b, tmpg, "jt", 0, 832)
    else:
        emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    emit_fe_sub_walk(b, tmpf, wx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("@!p1 bra L_m2_ip_dx_ok;")
    emit_fe_one(b, tmpf)
    b.emit("L_m2_ip_dx_ok:")
    emit_fe_shfl_xor(b, tmpg, tmpf, 1)
    emit_fe_mul(b, rx, tmpf, tmpg, cold=True)
    b.emit("setp.ne.u32 p0, s_idx, 0; @p0 bra L_m2_ip_mul;")
    emit_fe_mov(b, aux_p, rx)
    b.emit("bra L_m2_ip_next;")
    b.emit("L_m2_ip_mul:")
    b.emit("@p_odd bra L_m2_ip_domul;")
    emit_grid_ids_m2("t2", "t3")
    b.emit("shr.u32 t1, t2, 1; shr.u32 t2, t3, 1; mad.lo.u32 t0, s_idx, t1, t2;")
    calc_pref2_ptr("ptr_pref", "t0")
    b.emit(f"{st_pref_op}.v4.u32 [ptr_pref],     {{{aux_p[0]},{aux_p[1]},{aux_p[2]},{aux_p[3]}}};")
    b.emit(f"{st_pref_op}.v4.u32 [ptr_pref+256], {{{aux_p[4]},{aux_p[5]},{aux_p[6]},{aux_p[7]}}};")
    b.emit("L_m2_ip_domul:")
    emit_fe_mul(b, aux_p, aux_p, rx, cold=True)
    b.emit("L_m2_ip_next:")
    b.emit("add.u32 s_idx, s_idx, 1; bra L_m2_ip_loop;")

    b.emit("L_m2_ip_inv:")
    # Share L_m2_do_inv: set batch = -1 in lflags[31:4], init j_phase/sub_phase, move aux_p->tmpg
    emit_load_jlog_phase_m24(b)
    b.emit("and.b32 lflags, lflags, 2; or.b32 lflags, lflags, 0xfffffff0;")
    emit_fe_mov(b, tmpg, aux_p)
    b.emit("bra L_m2_do_inv;")

    # ---- Outer batch loop ----
    b.emit("L_m2_batch_start:")
    emit_load_jlog_phase_m24(b)
    b.emit("and.b32 lflags, lflags, 2;")
    b.emit("L_m2_batch_loop:")
    b.emit("shr.u32 t3, lflags, 4;")  # t3 = batch
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['steps_per_dispatch']}];")
    b.emit("setp.ge.u32 p0, t3, t0; @p0 bra L_m2_batch_end;")
    # Update lflags[0]=do_rare, lflags[2]=dir_down (preserving [31:4]=batch and [1]=wx_is_last)
    b.emit("and.b32 lflags, lflags, 0xfffffff2;")
    b.emit(f"ld.param.u64 tmp64, [params+{P_OFF['batch_base']}]; cvt.u64.u32 off64, t3; add.u64 tmp64, tmp64, off64;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['k_br_mask']}]; cvt.u64.u32 off64, t0; and.b64 tmp64, tmp64, off64;")
    b.emit("setp.eq.u64 p0, tmp64, 0; selp.u32 t0, 1, 0, p0; or.b32 lflags, lflags, t0;")

    b.emit(f"ld.param.u32 t0, [params+{P_OFF['pref_parity']}]; ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, t0, t3; and.b32 t0, t0, 1; setp.eq.u32 p0, t0, 0;")
    b.emit("selp.u32 t2, 4, 0, p0; or.b32 lflags, lflags, t2;")
    b.emit("sub.u32 t0, t1, 1; selp.u32 t0, t0, 0, p0;")  # t0 = initial b_cur

    emit_grid_ids_m2("t2", "t3")  # t2=n_thr_grid, t3=idx_base
    b.emit("mul.wide.u32 tmp64, t2, 8; neg.s64 off64, tmp64; selp.u64 bstep_hot, off64, tmp64, p0;")
    if precomp_bstep:
        b.emit("shl.b64 bstep_xy, bstep_hot, 3; shl.b64 bstep_pref, bstep_hot, 1;")

    emit_fe_one(b, aux_p)
    b.emit("shr.u32 t1, t2, 1; shr.u32 s_idx, t3, 1; mad.lo.u32 t1, t0, t1, s_idx;")
    b.emit("mad.lo.u32 t0, t0, t2, t3;")  # t0 = initial idx_cur
    calc_xy_ptr("ptr_xy", "t0")
    calc_pref2_ptr("ptr_pref", "t1")
    b.emit("ld.param.u64 ptr_hot, [p_w_hot64]; mul.wide.u32 off64, t0, 8; add.u64 ptr_hot, ptr_hot, off64;")

    ld_hot("hot_x", "hot_y", "ptr_hot")
    ld_wx(wx, "ptr_xy")
    emit_fe_one(b, pv)
    b.emit("@p_odd bra L_m2_p0_ok;")
    ld_pref(pv, "ptr_pref")
    b.emit("L_m2_p0_ok:")
    b.emit("mov.u32 s_idx, 0;")

    # ---- Inner s-loop (Early wlam load hides ~250c DRAM latency behind Waves 1..2!) ----
    b.emit("L_m2_s_loop:")
    if spec.early_wy:
        ld_wy(wlam, "ptr_xy")
    b.emit("and.b32 t0, s_idx, 1; setp.eq.u32 p_even_s, t0, 0;")

    b.emit("shr.u32 t0, hot_x, 20; and.b32 t0, t0, 7;")
    b.emit(f"setp.ne.u32 p0, t0, {KNG_MODE_DEAD}; selp.u32 alive, 1, 0, p0;")
    b.emit("shr.u32 jt, hot_x, 6; and.b32 jt, jt, 0x3f;")
    if unified_lut:
        b.emit("mul.wide.u32 tmp64, jt, 16; mov.u64 addr_jt, s_lut; add.u64 addr_jt, addr_jt, tmp64;")
    b.emit("mov.u32 was_z, 0;")
    b.emit("@!p0 bra L_m2_dx_dead;")
    if unified_lut:
        emit_ld_smem_fe_off(b, tmpg, "addr_jt", 0, 832)
    else:
        emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    emit_fe_sub_walk(b, tmpf, wx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("selp.u32 was_z, 1, 0, p1; add.u32 loc_ovf, loc_ovf, was_z;")
    b.emit(f"or.b32 {tmpf[0]}, {tmpf[0]}, was_z; bra L_m2_dx_ok;")
    b.emit("L_m2_dx_dead:")
    emit_fe_one(b, tmpf)
    b.emit("L_m2_dx_ok:")

    # Wave 1 (m=2 cooperative pair mul)
    emit_fe_shfl_xor(b, rx, tmpf, 1)    # rx saves dx_peer
    emit_fe_sel(b, tmpf, tmpf, state_p, "p_odd")
    emit_fe_sel(b, tmpg, rx,   pv,      "p_odd")
    emit_fe_mul(b, inv_b, tmpf, tmpg, hot_idx=0)   # inv_b = r1 (pv is now DEAD!)
    emit_fe_shfl_xor(b, tmpf, inv_b, 1) # tmpf = r1_peer
    emit_fe_sel(b, tmpg, tmpf, inv_b, "p_odd")  # tmpg = inv_pair
    b.emit("@p_odd bra L_m2_no_aux;")
    emit_fe_mov(b, aux_p, tmpf)
    b.emit("L_m2_no_aux:")
    b.emit("@!p_even_s bra L_m2_no_st_pref;")
    b.emit("setp.eq.u32 p0, s_idx, 0; @p0 bra L_m2_no_st_pref;")
    b.emit("@!p_odd bra L_m2_no_st_pref;")
    st_pref("ptr_pref", state_p)
    b.emit("L_m2_no_st_pref:")
    emit_fe_mul(b, inv_b, tmpg, rx, hot_idx=1)     # inv_b = inv_pair * dx_peer

    emit_m24_ec_step_body(
        b, threads, spec.early_wy, wx, wlam, inv_b, rx, tmpf, tmpg,
        ld_wy, st_wx, st_wy, st_hot, ld_cold_u4, st_cold_u4, ld_cold_u2, st_cold_u2,
        ec_hot_base=2,
        unified_lut=unified_lut,
        addr_jt_reg="addr_jt" if unified_lut else "",
    )

    # Advance ptr_hot/ptr_xy and prefetch next walker (ptr_pref stays at cur_pref until after Wave 6!)
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, s_idx, 1; setp.ge.u32 p0, t0, t1; @p0 bra L_m2_after_adv;")
    b.emit("add.s64 ptr_hot, ptr_hot, bstep_hot;")
    if precomp_bstep:
        b.emit("add.s64 ptr_xy, ptr_xy, bstep_xy;")
    else:
        b.emit("shl.b64 tmp64, bstep_hot, 3; add.s64 ptr_xy, ptr_xy, tmp64;")
    ld_hot("hot_x", "hot_y", "ptr_hot")
    ld_wx(wx, "ptr_xy")
    b.emit("add.u32 t0, s_idx, 2; setp.ge.u32 p1, t0, t1; @p1 bra L_m2_p_one;")
    b.emit("@p_odd bra L_m2_after_adv;")
    if precomp_bstep:
        b.emit("add.s64 addr64, ptr_pref, bstep_pref;")
    else:
        b.emit("shl.b64 tmp64, bstep_hot, 1; add.s64 addr64, ptr_pref, tmp64;")
    ld_pref(pv, "addr64")
    b.emit("bra L_m2_after_adv;")
    b.emit("L_m2_p_one:")
    emit_fe_one(b, pv)

    b.emit("L_m2_after_adv:")
    b.emit("setp.eq.u32 p0, keep_next, 0; @p0 bra L_m2_ndx_one;")
    if unified_lut:
        emit_ld_smem_fe_unified(b, tmpg, "j_next_out", 0, 832)
    else:
        emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "j_next_out")
    emit_fe_sub_walk(b, tmpf, rx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("selp.u32 t0, 1, 0, p1;")
    b.emit(f"or.b32 {tmpf[0]}, {tmpf[0]}, t0; bra L_m2_ndx_ok;")
    b.emit("L_m2_ndx_one:")
    emit_fe_one(b, tmpf)
    b.emit("L_m2_ndx_ok:")

    # Wave 5 + optional Wave 6 (m=2 state update)
    emit_fe_shfl_xor(b, tmpg, tmpf, 1)
    b.emit("xor.pred p0, p_even_s, p_odd;")
    emit_fe_sel(b, tmpf, state_p, tmpf, "p0")
    emit_fe_sel(b, tmpg, aux_p,   tmpg, "p0")
    emit_fe_mul(b, rx, tmpf, tmpg, hot_idx=4)
    b.emit("@!p_even_s bra L_m2_odd_s;")
    b.emit("@p_odd bra L_m2_ev_aux;")
    emit_fe_mov(b, state_p, rx)
    b.emit("L_m2_ev_aux:")
    emit_fe_mov(b, aux_p, rx)
    b.emit("bra L_m2_s_next;")

    b.emit("L_m2_odd_s:")
    emit_fe_shfl_xor(b, tmpf, rx, 1)
    b.emit("@!p_odd bra L_m2_odd_mul;")
    emit_fe_mov(b, state_p, rx)
    emit_fe_mov(b, aux_p, tmpf)
    st_pref("ptr_pref", state_p)
    b.emit("L_m2_odd_mul:")
    emit_fe_mul(b, state_p, state_p, aux_p, hot_idx=5)

    b.emit("L_m2_s_next:")
    if precomp_bstep:
        b.emit("add.s64 ptr_pref, ptr_pref, bstep_pref;")
    else:
        b.emit("shl.b64 tmp64, bstep_hot, 1; add.s64 ptr_pref, ptr_pref, tmp64;")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 s_idx, s_idx, 1; setp.lt.u32 p0, s_idx, t1; @p0 bra L_m2_s_loop;")

    # End of batch: shared block batch inversion
    emit_fe_shfl_xor(b, tmpf, state_p, 1)
    emit_fe_sel(b, tmpg, state_p, tmpf, "p_odd")
    b.emit("L_m2_do_inv:")
    emit_block_batch_inv_m2(b, tmpf, tmpg, threads)
    emit_fe_one(b, state_p)
    b.emit("@p_odd bra L_m2_bnext;")
    emit_fe_mov(b, state_p, tmpf)

    b.emit("L_m2_bnext:")
    b.emit("add.u32 lflags, lflags, 16; shr.u32 t0, lflags, 4;")
    b.emit("setp.eq.u32 p0, t0, 0; @p0 bra L_m2_batch_loop;")
    b.emit("add.u32 j_phase, j_phase, 1; setp.eq.u32 p0, j_phase, 15; selp.u32 j_phase, 0, j_phase, p0;")
    b.emit("add.u32 sub_phase, sub_phase, 1; setp.eq.u32 p0, sub_phase, 5; selp.u32 sub_phase, 0, sub_phase, p0;")
    b.emit("bra L_m2_batch_loop;")

    b.emit("L_m2_batch_end:")
    b.emit("@p_odd bra L_m2_wrc;")
    emit_grid_ids_m2("t2", "t3")
    b.emit(f"ld.param.u64 addr64, [p_w_pts]; ld.param.u32 t0, [params+{P_OFF['num_walkers']}]; mul.wide.u32 tmp64, t0, 128; add.u64 addr64, addr64, tmp64;")
    b.emit("shr.u32 t0, t3, 1; mul.wide.u32 off64, t0, 16; add.u64 addr64, addr64, off64;")
    b.emit(f"st.global.v4.u32 [addr64], {{{state_p[0]},{state_p[1]},{state_p[2]},{state_p[3]}}};")
    b.emit("shr.u32 t1, t2, 1; mul.wide.u32 tmp64, t1, 16; add.u64 addr64, addr64, tmp64;")
    b.emit(f"st.global.v4.u32 [addr64], {{{state_p[4]},{state_p[5]},{state_p[6]},{state_p[7]}}};")

    b.emit("L_m2_wrc:")
    emit_warp_reduce_counters(b)
    b.emit("L_m2_exit:")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


# ============================================================================
# Entry Generator 3: m=4 (4-lane quad cooperative walk, 6.0M + 1S, Turing sm_75)
# ============================================================================

def emit_entry_m4(b: PtxBuilder, spec: EntrySpec) -> None:
    sm = b.sm
    threads = spec.threads
    num_warps = threads // 32
    use_l2_pol = (sm >= 80)

    b.emit(
        f"// @btcroo-meta sm={sm} kernel_id={spec.kernel_id} entry={spec.entry_name} "
        f"m=4 bblk=0 threads={threads} min_blocks={spec.min_blocks} smem={spec.smem_bytes}"
    )
    if spec.default_b_th > 0:
        b.emit(f"// @btcroo-tune sm={sm} b_th={spec.default_b_th}")
    b.emit(f".visible .entry {spec.entry_name}(")
    b.emit("    .param .align 8 .b8 params[128],")
    b.emit("    .param .u64 p_lut,")
    b.emit("    .param .u64 p_w_pts,")
    b.emit("    .param .u64 p_w_meta,")
    b.emit("    .param .u64 p_w_hot128,")
    b.emit("    .param .u64 p_w_hot64,")
    b.emit("    .param .u64 p_w_jlog64,")
    b.emit("    .param .u64 p_w_rare,")
    b.emit("    .param .u64 p_dp_out")
    b.emit(")")
    b.emit(f".maxntid {threads}, 1, 1")
    b.emit(f".minnctapersm {spec.min_blocks}")
    if spec.maxnreg > 0:
        b.emit(f".maxnreg {spec.maxnreg}")
    b.open_scope()

    b.emit(f".shared .align 16 .b8 s_jx_lo[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jx_hi[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jy_lo[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jy_hi[{KNG_LUT_TOT * 16}];")
    b.emit(f".shared .align 16 .b8 s_jm[{4 * KNG_LUT_TOT * 4}];")
    b.emit(f".shared .align 16 .b8 s_warp_roots[{2 * num_warps * 32}];")

    # Minimal live GPR set: lflags[0]=do_rare, [1]=wx_is_last, [2]=dir_down, [31:4]=batch
    b.emit(".reg .u64 ptr_xy, ptr_pref, ptr_hot, bstep_hot, tmp64, off64, addr64;")
    b.emit(".reg .u32 gl, qbase, src_w1, src_inv, loc_tot, loc_eb, loc_ovf;")
    b.emit(".reg .u32 lflags, j_phase, sub_phase, s_idx;")
    b.emit(".reg .u32 hot_x, hot_y, hout_x, hout_y, mode, alive, jt, was_z, keep_next, j_next_out;")
    b.emit(".reg .u32 eps_in, esc_att, raw_neg, eps_step, jc, died, code10;")
    b.emit(".reg .u32 step_neg_out, eps_out, esc_att_out, next_mode, mj;")
    b.emit(".reg .s32 sgn;")
    b.emit(".reg .u32 t0, t1, t2, t3;")
    b.emit(".reg .pred p0, p1, p2, p_gl1, p_gl2, p_gl3, p_bounced;")
    state_p = decl_fe(b, "stp_")
    nd_half = decl_fe(b, "ndh_")
    wx = decl_fe(b, "wx_")
    wlam = decl_fe(b, "wl_")
    pv = decl_fe(b, "p_")
    inv_b = decl_fe(b, "invb_")
    rx = decl_fe(b, "rx_")
    tmpf = decl_fe(b, "tf_")
    tmpg = decl_fe(b, "tg_")

    def emit_grid_ids_m4(r_ntg: str, r_ib: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _nc, _ct, _ti;")
        b.emit("mov.u32 _nc, %nctaid.x; mov.u32 _ct, %ctaid.x; mov.u32 _ti, %tid.x;")
        b.emit(f"mul.lo.u32 {r_ntg}, _nc, {threads};")
        b.emit(f"mad.lo.u32 {r_ib},  _ct, {threads}, _ti;")
        b.close_scope()

    b.emit("mov.u32 t0, %tid.x; and.b32 gl, t0, 3; and.b32 qbase, t0, 28;")
    b.emit("setp.eq.u32 p_gl1, gl, 1; setp.eq.u32 p_gl2, gl, 2; setp.eq.u32 p_gl3, gl, 3;")
    b.emit("shl.b32 t0, gl, 1; shr.u32 t0, 0x36, t0; and.b32 t0, t0, 3; add.u32 src_w1, qbase, t0;")
    b.emit("and.b32 t0, gl, 2; xor.b32 t0, t0, 2; add.u32 src_inv, qbase, t0;")

    emit_preload_lut_smem(b, threads, pack_jm_u4=True)

    b.emit("mov.u32 loc_tot, 0; mov.u32 loc_eb, 0; mov.u32 loc_ovf, 0; mov.u32 lflags, 0;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['steps_per_dispatch']}];")
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit(f"ld.param.u32 t2, [params+{P_OFF['num_walkers']}];")
    b.emit(f"mov.u32 t3, %nctaid.x; mul.lo.u32 t3, t3, {threads};")
    b.emit("setp.eq.u32 p0, t0, 0; setp.eq.or.u32 p0, t3, 0, p0; setp.lt.or.u32 p0, t1, 2, p0;")
    b.emit("mul.wide.u32 tmp64, t1, t3; cvt.u64.u32 off64, t2; setp.gt.or.u64 p0, tmp64, off64, p0;")
    b.emit("@p0 bra L_m4_exit;")

    if use_l2_pol:
        b.emit(f"ld.param.u32 t0, [params+{P_OFF['persist_l2_bytes']}]; cvt.u64.u32 tmp64, t0; mul.wide.u32 off64, t2, 56;")
        b.emit("setp.ge.u64 p0, tmp64, off64; selp.u32 t0, 2, 0, p0; or.b32 lflags, lflags, t0;")

    ld_xy_op, st_xy_op, ld_pref_op, st_pref_op, ld_hot_op, st_hot_op = _sm75_cache_ops(
        spec.sm75_cache_mode, use_l2_pol
    )

    def ld_wx(dst: Sequence[str], ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl, _pn, _pw; .reg .u32 _fb; .reg .pred _pf;")
            b.emit("createpolicy.fractional.L2::evict_last.b64 _pl, 1.0; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit("and.b32 _fb, lflags, 2; setp.ne.u32 _pf, _fb, 0; selp.u64 _pw, _pl, _pn, _pf;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}], _pw;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+512], _pw;")
            b.close_scope()
        else:
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}];")
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+512];")

    def st_wx(src: Sequence[str]) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl, _pn, _pw; .reg .u32 _fb; .reg .pred _pf;")
            b.emit("createpolicy.fractional.L2::evict_last.b64 _pl, 1.0; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit("and.b32 _fb, lflags, 2; setp.ne.u32 _pf, _fb, 0; selp.u64 _pw, _pl, _pn, _pf;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy],     {{{src[0]},{src[1]},{src[2]},{src[3]}}}, _pw;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy+512], {{{src[4]},{src[5]},{src[6]},{src[7]}}}, _pw;")
            b.close_scope()
        else:
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy],     {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy+512], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")

    def ld_wy(dst: Sequence[str], ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pn; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}+1024], _pn;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+1536], _pn;")
            b.close_scope()
        else:
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}+1024];")
            b.emit(f"{ld_xy_op}.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+1536];")

    def st_wy(src: Sequence[str]) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pn; createpolicy.fractional.L2::evict_normal.b64 _pn, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy+1024], {{{src[0]},{src[1]},{src[2]},{src[3]}}}, _pn;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [ptr_xy+1536], {{{src[4]},{src[5]},{src[6]},{src[7]}}}, _pn;")
            b.close_scope()
        else:
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy+1024], {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
            b.emit(f"{st_xy_op}.v4.u32 [ptr_xy+1536], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")

    def ld_pref4(dst: Sequence[str], ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}], _pl;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+128], _pl;")
            b.close_scope()
        else:
            b.emit(f"{ld_pref_op}.v4.u32 {{{dst[0]},{dst[1]},{dst[2]},{dst[3]}}}, [{ptr}];")
            b.emit(f"{ld_pref_op}.v4.u32 {{{dst[4]},{dst[5]},{dst[6]},{dst[7]}}}, [{ptr}+128];")

    def st_pref4(ptr: str, src: Sequence[str]) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{ptr}],     {{{src[0]},{src[1]},{src[2]},{src[3]}}}, _pl;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{ptr}+128], {{{src[4]},{src[5]},{src[6]},{src[7]}}}, _pl;")
            b.close_scope()
        else:
            b.emit(f"{st_pref_op}.v4.u32 [{ptr}],     {{{src[0]},{src[1]},{src[2]},{src[3]}}};")
            b.emit(f"{st_pref_op}.v4.u32 [{ptr}+128], {{{src[4]},{src[5]},{src[6]},{src[7]}}};")

    def ld_hot(hx: str, hy: str, ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v2.u32 {{{hx}, {hy}}}, [{ptr}], _pl;")
            b.close_scope()
        else:
            b.emit(f"{ld_hot_op}.v2.u32 {{{hx}, {hy}}}, [{ptr}];")

    def st_hot(hx: str, hy: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pl; createpolicy.fractional.L2::evict_last.b64 _pl, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v2.u32 [ptr_hot], {{{hx}, {hy}}}, _pl;")
            b.close_scope()
        else:
            b.emit(f"{st_hot_op}.v2.u32 [ptr_hot], {{{hx}, {hy}}};")

    def ld_cold_u4(r0: str, r1: str, r2: str, r3: str, ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{ptr}], _pf;")
            b.close_scope()
        else:
            b.emit(f"ld.global.cs.v4.u32 {{{r0},{r1},{r2},{r3}}}, [{ptr}];")

    def st_cold_u4(ptr: str, r0: str, r1: str, r2: str, r3: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v4.u32 [{ptr}], {{{r0},{r1},{r2},{r3}}}, _pf;")
            b.close_scope()
        else:
            b.emit(f"st.global.wt.v4.u32 [{ptr}], {{{r0},{r1},{r2},{r3}}};")

    def ld_cold_u2(r0: str, r1: str, ptr: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"ld.global.cs.L2::cache_hint.v2.u32 {{{r0},{r1}}}, [{ptr}], _pf;")
            b.close_scope()
        else:
            b.emit(f"ld.global.cs.v2.u32 {{{r0},{r1}}}, [{ptr}];")

    def st_cold_u2(ptr: str, r0: str, r1: str) -> None:
        if use_l2_pol:
            b.open_scope()
            b.emit(".reg .u64 _pf; createpolicy.fractional.L2::evict_first.b64 _pf, 1.0;")
            b.emit(f"st.global.cs.L2::cache_hint.v2.u32 [{ptr}], {{{r0},{r1}}}, _pf;")
            b.close_scope()
        else:
            b.emit(f"st.global.wt.v2.u32 [{ptr}], {{{r0},{r1}}};")

    def calc_xy_ptr(dst: str, idx_r: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _w, _l; .reg .u64 _o1, _o2, _wp;")
        b.emit("ld.param.u64 _wp, [p_w_pts];")
        b.emit(f"shr.u32 _w, {idx_r}, 5; and.b32 _l, {idx_r}, 31;")
        b.emit("mul.wide.u32 _o1, _w, 2048; mul.wide.u32 _o2, _l, 16;")
        b.emit(f"add.u64 _o1, _o1, _o2; add.u64 {dst}, _wp, _o1;")
        b.close_scope()

    def calc_pref4_ptr(dst: str, qidx_r: str) -> None:
        b.open_scope()
        b.emit(".reg .u32 _w, _l, _st; .reg .u64 _o1, _o2, _wp, _pp;")
        b.emit(f"ld.param.u64 _wp, [p_w_pts]; ld.param.u32 _st, [params+{P_OFF['num_walkers']}]; mul.wide.u32 _pp, _st, 96;")
        b.emit(f"shr.u32 _w, {qidx_r}, 3; and.b32 _l, {qidx_r}, 7;")
        b.emit("mul.wide.u32 _o1, _w, 256; mul.wide.u32 _o2, _l, 16;")
        b.emit(f"add.u64 _o1, _o1, _o2; add.u64 _o1, _o1, _pp; add.u64 {dst}, _wp, _o1;")
        b.close_scope()

    # Load state_p (gl == 2 loads inv_tail, others = 1; host runs k_init_pref_m4 when pref_valid==0)
    emit_fe_one(b, state_p)
    b.emit("@!p_gl2 bra L_m4_batch_start;")
    emit_grid_ids_m4("t2", "t3")
    b.emit(f"ld.param.u64 addr64, [p_w_pts]; ld.param.u32 t0, [params+{P_OFF['num_walkers']}]; mul.wide.u32 tmp64, t0, 128; add.u64 addr64, addr64, tmp64;")
    b.emit("shr.u32 t0, t3, 2; mul.wide.u32 off64, t0, 16; add.u64 addr64, addr64, off64;")
    b.emit(f"ld.global.v4.u32 {{{state_p[0]},{state_p[1]},{state_p[2]},{state_p[3]}}}, [addr64];")
    b.emit("shr.u32 t1, t2, 2; mul.wide.u32 tmp64, t1, 16; add.u64 addr64, addr64, tmp64;")
    b.emit(f"ld.global.v4.u32 {{{state_p[4]},{state_p[5]},{state_p[6]},{state_p[7]}}}, [addr64];")

    # ---- Outer batch loop ----
    b.emit("L_m4_batch_start:")
    emit_load_jlog_phase_m24(b)
    b.emit("and.b32 lflags, lflags, 2;")
    b.emit("L_m4_batch_loop:")
    b.emit("shr.u32 t3, lflags, 4;")  # t3 = batch
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['steps_per_dispatch']}];")
    b.emit("setp.ge.u32 p0, t3, t0; @p0 bra L_m4_batch_end;")
    b.emit("and.b32 lflags, lflags, 0xfffffff2;")
    b.emit(f"ld.param.u64 tmp64, [params+{P_OFF['batch_base']}]; cvt.u64.u32 off64, t3; add.u64 tmp64, tmp64, off64;")
    b.emit(f"ld.param.u32 t0, [params+{P_OFF['k_br_mask']}]; cvt.u64.u32 off64, t0; and.b64 tmp64, tmp64, off64;")
    b.emit("setp.eq.u64 p0, tmp64, 0; selp.u32 t0, 1, 0, p0; or.b32 lflags, lflags, t0;")

    b.emit(f"ld.param.u32 t0, [params+{P_OFF['pref_parity']}]; ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, t0, t3; and.b32 t0, t0, 1; setp.eq.u32 p0, t0, 0;")
    b.emit("selp.u32 t2, 4, 0, p0; or.b32 lflags, lflags, t2;")
    b.emit("sub.u32 t0, t1, 1; selp.u32 t0, t0, 0, p0;")  # t0 = initial b_cur

    emit_grid_ids_m4("t2", "t3")  # t2=n_thr_grid, t3=idx_base
    b.emit("mul.wide.u32 tmp64, t2, 8; neg.s64 off64, tmp64; selp.u64 bstep_hot, off64, tmp64, p0;")

    emit_fe_one(b, nd_half)
    b.emit("shr.u32 t1, t2, 2; shr.u32 s_idx, t3, 2; mad.lo.u32 t1, t0, t1, s_idx;")
    b.emit("mad.lo.u32 t0, t0, t2, t3;")
    calc_xy_ptr("ptr_xy", "t0")
    calc_pref4_ptr("ptr_pref", "t1")
    b.emit("ld.param.u64 ptr_hot, [p_w_hot64]; mul.wide.u32 off64, t0, 8; add.u64 ptr_hot, ptr_hot, off64;")

    ld_hot("hot_x", "hot_y", "ptr_hot")
    ld_wx(wx, "ptr_xy")
    emit_fe_one(b, pv)
    b.emit("@!p_gl2 bra L_m4_p0_ok;")
    ld_pref4(pv, "ptr_pref")
    b.emit("L_m4_p0_ok:")
    b.emit("mov.u32 s_idx, 0;")

    # ---- Inner s-loop (6.0M + 1S quad zero-copy register banks! Early wlam load hides ~380c behind Waves 1..3!) ----
    b.emit("L_m4_s_loop:")
    if spec.early_wy:
        ld_wy(wlam, "ptr_xy")

    b.emit("shr.u32 t0, hot_x, 20; and.b32 t0, t0, 7;")
    b.emit(f"setp.ne.u32 p0, t0, {KNG_MODE_DEAD}; selp.u32 alive, 1, 0, p0;")
    b.emit("shr.u32 jt, hot_x, 6; and.b32 jt, jt, 0x3f;")
    b.emit("mov.u32 was_z, 0;")
    b.emit("@!p0 bra L_m4_dx_dead;")
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "jt")
    emit_fe_sub_walk(b, tmpf, wx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("selp.u32 was_z, 1, 0, p1; add.u32 loc_ovf, loc_ovf, was_z;")
    b.emit(f"or.b32 {tmpf[0]}, {tmpf[0]}, was_z; bra L_m4_dx_ok;")
    b.emit("L_m4_dx_dead:")
    emit_fe_one(b, tmpf)
    b.emit("L_m4_dx_ok:")

    # Wave 1: gl0=d01, gl1=nQ_prev, gl2=inv_Q, gl3=d23
    emit_fe_shfl_xor(b, rx, tmpf, 1)      # rx holds dx_peer1 across Waves 1..3!
    emit_fe_shfl_xor(b, tmpg, nd_half, 2) # tmpg holds nd_peer2
    emit_fe_sel(b, tmpf, nd_half, tmpf, "p_gl1")
    emit_fe_sel(b, tmpf, state_p, tmpf, "p_gl2")
    emit_fe_sel(b, tmpg, tmpg, rx,      "p_gl1")
    emit_fe_sel(b, tmpg, pv,   tmpg,    "p_gl2")
    emit_fe_mul(b, inv_b, tmpf, tmpg, hot_idx=0)     # inv_b = w1 (pv is now DEAD!)

    # Wave 2: 1-SHFL permutation -> gl0=inv_23, gl1=acc_new, gl2=inv_01, gl3=Q_s
    emit_fe_shfl_idx(b, tmpg, inv_b, "src_w1")
    emit_fe_sel(b, tmpf, state_p, inv_b, "p_gl1")
    emit_fe_mul(b, inv_b, tmpf, tmpg, hot_idx=1)     # inv_b = w2

    b.emit("setp.gt.u32 p0, s_idx, 0;")
    b.emit("and.pred p1, p0, p_gl1;")
    b.emit("@!p1 bra L_m4_no_st_p4;")
    st_pref4("ptr_pref", inv_b)
    b.emit("L_m4_no_st_p4:")
    b.emit("or.pred p2, p_gl3, p1;")
    emit_fe_sel(b, state_p, inv_b, state_p, "p2")

    # Wave 3: exact dx^-1 across all 4 lanes
    emit_fe_shfl_idx(b, tmpf, inv_b, "src_inv")
    emit_fe_mul(b, inv_b, tmpf, rx, hot_idx=2)       # inv_b = inv_pair * dx_peer1

    emit_m24_ec_step_body(
        b, threads, spec.early_wy, wx, wlam, inv_b, rx, tmpf, tmpg,
        ld_wy, st_wx, st_wy, st_hot, ld_cold_u4, st_cold_u4, ld_cold_u2, st_cold_u2,
        ec_hot_base=3,
    )

    # Advance pointers + prefetch next walker (bstep_pref == bstep_hot, bstep_xy == bstep_hot << 3)
    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 t0, s_idx, 1; setp.ge.u32 p0, t0, t1; @p0 bra L_m4_after_adv;")
    b.emit("add.s64 ptr_hot,  ptr_hot,  bstep_hot;")
    b.emit("add.s64 ptr_pref, ptr_pref, bstep_hot;")
    b.emit("shl.b64 tmp64, bstep_hot, 3; add.s64 ptr_xy, ptr_xy, tmp64;")
    ld_hot("hot_x", "hot_y", "ptr_hot")
    ld_wx(wx, "ptr_xy")
    b.emit("add.u32 t0, s_idx, 2; setp.ge.u32 p1, t0, t1; @p1 bra L_m4_p_one;")
    b.emit("@!p_gl2 bra L_m4_after_adv;")
    ld_pref4(pv, "ptr_pref")
    b.emit("bra L_m4_after_adv;")
    b.emit("L_m4_p_one:")
    emit_fe_one(b, pv)

    b.emit("L_m4_after_adv:")
    b.emit("setp.eq.u32 p0, keep_next, 0; @p0 bra L_m4_ndx_one;")
    emit_ld_smem_fe(b, tmpg, "s_jx_lo", "s_jx_hi", "j_next_out")
    emit_fe_sub_walk(b, tmpf, rx, tmpg)
    emit_fe_is_zero(b, "p1", tmpf)
    b.emit("selp.u32 t0, 1, 0, p1;")
    b.emit(f"or.b32 {tmpf[0]}, {tmpf[0]}, t0; bra L_m4_ndx_ok;")
    b.emit("L_m4_ndx_one:")
    emit_fe_one(b, tmpf)
    b.emit("L_m4_ndx_ok:")

    # Wave 6: gl0,1 = nd01, gl2 = inv_rem * Q_s, gl3 = nd23
    emit_fe_sel(b, tmpg, state_p, tmpf, "p_gl3")
    emit_fe_shfl_xor(b, tmpg, tmpg, 1)
    emit_fe_sel(b, tmpf, state_p, tmpf, "p_gl2")
    emit_fe_mul(b, nd_half, tmpf, tmpg, hot_idx=5)
    emit_fe_sel(b, state_p, nd_half, state_p, "p_gl2")

    b.emit(f"ld.param.u32 t1, [params+{P_OFF['b_th']}];")
    b.emit("add.u32 s_idx, s_idx, 1; setp.lt.u32 p0, s_idx, t1; @p0 bra L_m4_s_loop;")

    # End of batch: quad fold + block batch inversion
    emit_fe_shfl_xor(b, tmpf, nd_half, 2)
    emit_fe_mul(b, tmpf, nd_half, tmpf, cold=True)
    emit_fe_mul(b, tmpg, state_p, tmpf, cold=True)
    b.emit("add.u32 t0, qbase, 1;")
    emit_fe_shfl_idx(b, tmpf, tmpg, "t0")
    emit_fe_one(b, tmpg)
    b.emit("setp.ge.u32 p0, gl, 2;")
    emit_fe_sel(b, tmpg, tmpf, tmpg, "p0")
    emit_block_batch_inv_m2(b, tmpf, tmpg, threads)
    emit_fe_one(b, state_p)
    emit_fe_sel(b, state_p, tmpf, state_p, "p_gl2")

    b.emit("add.u32 j_phase, j_phase, 1; setp.eq.u32 p0, j_phase, 15; selp.u32 j_phase, 0, j_phase, p0;")
    b.emit("add.u32 sub_phase, sub_phase, 1; setp.eq.u32 p0, sub_phase, 5; selp.u32 sub_phase, 0, sub_phase, p0;")
    b.emit("add.u32 lflags, lflags, 16; bra L_m4_batch_loop;")

    b.emit("L_m4_batch_end:")
    b.emit("@!p_gl2 bra L_m4_wrc;")
    emit_grid_ids_m4("t2", "t3")
    b.emit(f"ld.param.u64 addr64, [p_w_pts]; ld.param.u32 t0, [params+{P_OFF['num_walkers']}]; mul.wide.u32 tmp64, t0, 128; add.u64 addr64, addr64, tmp64;")
    b.emit("shr.u32 t0, t3, 2; mul.wide.u32 off64, t0, 16; add.u64 addr64, addr64, off64;")
    b.emit(f"st.global.v4.u32 [addr64], {{{state_p[0]},{state_p[1]},{state_p[2]},{state_p[3]}}};")
    b.emit("shr.u32 t1, t2, 2; mul.wide.u32 tmp64, t1, 16; add.u64 addr64, addr64, tmp64;")
    b.emit(f"st.global.v4.u32 [addr64], {{{state_p[4]},{state_p[5]},{state_p[6]},{state_p[7]}}};")

    b.emit("L_m4_wrc:")
    emit_warp_reduce_counters(b)
    b.emit("L_m4_exit:")
    b.emit("ret;")
    b.close_scope()
    b.emit("")


# ============================================================================
# Module Emission
# ============================================================================

def generate_ptx_module(arch: ArchSpec, solinas_mode: str = "eo") -> str:
    b = PtxBuilder(arch.sm, solinas_mode=solinas_mode)
    b.emit(f"// Auto-generated by scripts/gen_cuda_asm_p140.py -- Pure Hand-Scheduled PTX for sm_{arch.sm} (solinas={solinas_mode})")
    b.emit(f"// BTCroo Puzzle #140 Pollard Kangaroo Wormhole V2 (p140-v4) -- ZERO C++, ZERO nvcc/cicc")
    b.emit(f".version {arch.ptx_version}")
    b.emit(f".target sm_{arch.sm}")
    b.emit(".address_size 64")
    b.emit("")

    has_smem3 = any(e.kind == "m1_smem3" for e in arch.entries)
    has_m1 = any(e.kind.startswith("m1") for e in arch.entries)
    has_m24 = any(e.kind in ("m2", "m4") for e in arch.entries)
    has_fn_mul_sm61 = arch.sm < 70 and any(e.use_fn_mul_sm61 for e in arch.entries)
    has_fn_sqr_sm61 = arch.sm < 70 and any(e.use_fn_sqr_sm61 for e in arch.entries)
    has_fn_mul_sm75_2arr = arch.sm == 75 and any(
        (e.use_fn_mul_cold or e.use_fn_mul_hot or e.hot_fn_mul_mask) and e.use_2arr_mul
        for e in arch.entries
    )
    has_fn_mul_sm75_1arr = arch.sm == 75 and any(
        (e.use_fn_mul_cold or e.use_fn_mul_hot or e.hot_fn_mul_mask) and not e.use_2arr_mul
        for e in arch.entries
    )

    if has_smem3:
        b.emit(".extern .shared .align 16 .b8 s_dyn_pref[];")
        b.emit("")

    # Shared cold/helper subroutines
    if has_fn_mul_sm61:
        emit_fn_fe_mul_sm61(b)
    if has_fn_sqr_sm61:
        emit_fn_fe_sqr_sm61(b)
    if has_fn_mul_sm75_2arr:
        emit_fn_fe_mul_sm75(b, use_2arr=True)
    if has_fn_mul_sm75_1arr:
        emit_fn_fe_mul_sm75(b, use_2arr=False)
    emit_fn_fe_inv_sg30_4L_8way_smem(b)
    emit_fn_limb7_fallback(b)
    if has_m1:
        emit_fn_emit_dp_cold_m1(b)
    if has_m24:
        emit_fn_emit_dp_cold_m2(b)
        emit_fn_flush_jlog15_cold(b)
    emit_fn_step_canon_or_rare_cold(b)

    for entry in arch.entries:
        b.use_fn_mul_sm61 = entry.use_fn_mul_sm61
        b.use_fn_sqr_sm61 = entry.use_fn_sqr_sm61
        b.use_2arr_mul = entry.use_2arr_mul
        b.use_2arr_sqr = entry.use_2arr_sqr
        b.use_fn_mul_cold = entry.use_fn_mul_cold
        b.use_fn_mul_hot = entry.use_fn_mul_hot
        b.hot_fn_mul_mask = entry.hot_fn_mul_mask
        if entry.kind in ("m1", "m1_smem3", "m1_tiled"):
            emit_entry_m1(b, entry)
        elif entry.kind == "m2":
            emit_entry_m2(b, entry)
        elif entry.kind == "m4":
            emit_entry_m4(b, entry)
        else:
            raise ValueError(f"Unknown entry kind: {entry.kind}")

    return b.text()


# ============================================================================
# Mathematical Exactness Self-Test (Paired Solinas, XMAD Solinas, SafeGCD30)
# ============================================================================

SECP_P = (1 << 256) - (1 << 32) - 977
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


def _sim_reduce_512_eo(t: List[int]) -> int:
    """Bit-exact Python model of 22-SASS Even/Odd IMAD.WIDE.U32.X + 5-inst c3 cold-gate Solinas."""
    e = [0] * 4
    o = [0] * 4
    carry = 0
    for i in range(4):
        s = (t[2 * i] | (t[2 * i + 1] << 32)) + t[8 + 2 * i] * 977 + carry
        e[i] = s & MASK64
        carry = s >> 64
    ce = carry
    carry = 0
    for i in range(4):
        s = (t[8 + 2 * i] | (t[9 + 2 * i] << 32)) + t[9 + 2 * i] * 977 + carry
        o[i] = s & MASK64
        carry = s >> 64
    co = carry
    r = [0] * 8
    r[0] = e[0] & MASK32
    s = (e[0] >> 32) + (o[0] & MASK32)
    r[1] = s & MASK32; carry = s >> 32
    for i in range(1, 4):
        s = (e[i] & MASK32) + (o[i - 1] >> 32) + carry
        r[2 * i] = s & MASK32; carry = s >> 32
        s = (e[i] >> 32) + (o[i] & MASK32) + carry
        r[2 * i + 1] = s & MASK32; carry = s >> 32
    s = ce + (o[3] >> 32) + carry
    c1 = s & MASK32; carry = s >> 32
    c2 = co + carry
    assert c2 <= 1
    f = (r[0] | (r[1] << 32)) + c1 * 977
    w2 = f >> 64
    f &= MASK64
    r[0] = f & MASK32
    w1 = f >> 32
    s1 = w1 + c1
    r[1] = s1 & MASK32; carry = s1 >> 32
    s2 = r[2] + w2 + carry
    r[2] = s2 & MASK32; carry = s2 >> 32
    c3 = (c2 << 1) | carry
    if c3 != 0:
        c2v = c3 >> 1
        c3v = c3 & 1
        c2k = (c2v * 977) & MASK32
        s = r[1] + c2k; r[1] = s & MASK32; carry = s >> 32
        s = r[2] + c2v + carry; r[2] = s & MASK32; carry = s >> 32
        s = r[3] + c3v + carry; r[3] = s & MASK32; carry = s >> 32
        for i in range(4, 8):
            s = r[i] + carry; r[i] = s & MASK32; carry = s >> 32
        if carry:
            s0 = r[0] + 977; r[0] = s0 & MASK32
            s1 = r[1] + 1 + (s0 >> 32); r[1] = s1 & MASK32
            s2 = r[2] + (s1 >> 32)
            assert s2 < (1 << 32)
            r[2] = s2
    return sum(r[i] << (32 * i) for i in range(8))


def _sim_reduce_512_eo_odd(t: List[int]) -> int:
    """Bit-exact Python model of Zero-Copy Odd-Aligned 22-SASS Solinas (emit_fe_reduce_512_eo_odd)."""
    # Chain A: weights 2^32, 2^96, 2^160, 2^224
    a = [0] * 4
    carry = 0
    pairs_a = [(t[1], t[2], t[9]), (t[3], t[4], t[11]), (t[5], t[6], t[13]), (t[7], t[15], t[15])]
    for i, (lo, hi, m) in enumerate(pairs_a):
        s = (lo | (hi << 32)) + m * 977 + carry
        a[i] = s & MASK64
        carry = s >> 64
    ca = carry
    # Chain B: weights 2^0, 2^64, 2^128, 2^192
    b_arr = [0] * 4
    carry = 0
    pairs_b = [(t[0], t[8], t[8]), (t[9], t[10], t[10]), (t[11], t[12], t[12]), (t[13], t[14], t[14])]
    for i, (lo, hi, m) in enumerate(pairs_b):
        s = (lo | (hi << 32)) + m * 977 + carry
        b_arr[i] = s & MASK64
        carry = s >> 64
    cb = carry
    r = [0] * 8
    r[0] = b_arr[0] & MASK32
    s = (b_arr[0] >> 32) + (a[0] & MASK32)
    r[1] = s & MASK32; carry = s >> 32
    for i in range(1, 4):
        s = (b_arr[i] & MASK32) + (a[i - 1] >> 32) + carry
        r[2 * i] = s & MASK32; carry = s >> 32
        s = (b_arr[i] >> 32) + (a[i] & MASK32) + carry
        r[2 * i + 1] = s & MASK32; carry = s >> 32
    s = cb + (a[3] >> 32) + carry
    c1 = s & MASK32; carry = s >> 32
    c2 = ca + carry
    assert c2 <= 1
    f = (r[0] | (r[1] << 32)) + c1 * 977
    w2 = f >> 64
    f &= MASK64
    r[0] = f & MASK32
    w1 = f >> 32
    s1 = w1 + c1
    r[1] = s1 & MASK32; carry = s1 >> 32
    s2 = r[2] + w2 + carry
    r[2] = s2 & MASK32; carry = s2 >> 32
    c3 = (c2 << 1) | carry
    if c3 != 0:
        c2v = c3 >> 1
        c3v = c3 & 1
        c2k = (c2v * 977) & MASK32
        s = r[1] + c2k; r[1] = s & MASK32; carry = s >> 32
        s = r[2] + c2v + carry; r[2] = s & MASK32; carry = s >> 32
        s = r[3] + c3v + carry; r[3] = s & MASK32; carry = s >> 32
        for i in range(4, 8):
            s = r[i] + carry; r[i] = s & MASK32; carry = s >> 32
        if carry:
            s0 = r[0] + 977; r[0] = s0 & MASK32
            s1 = r[1] + 1 + (s0 >> 32); r[1] = s1 & MASK32
            s2 = r[2] + (s1 >> 32)
            assert s2 < (1 << 32)
            r[2] = s2
    return sum(r[i] << (32 * i) for i in range(8))


def _sim_reduce_512_paired(t: List[int]) -> int:
    """Bit-exact Python model of emit_fe_reduce_512_paired."""
    if max(t[8:16]) < 0xFFFFFC2E:
        l_arr = [0] * 8
        h_arr = [0] * 8
        for i in range(8):
            packed = t[i] | (t[i + 8] << 32)
            d = packed + t[i + 8] * 977
            assert d < (1 << 64), f"64-bit overflow on fast path: i={i} t={t[i]:#x} th={t[i+8]:#x}"
            l_arr[i] = d & MASK32
            h_arr[i] = d >> 32
            assert h_arr[i] <= 0xFFFFFFFE
        r = [0] * 8
        r[0] = l_arr[0]
        carry = 0
        for i in range(1, 8):
            s = l_arr[i] + h_arr[i - 1] + carry
            r[i] = s & MASK32
            carry = s >> 32
        c1 = h_arr[7] + carry
        assert c1 < (1 << 32), f"c1 overflow on fast path: {c1:#x}"
        f = (r[0] | (r[1] << 32)) + c1 * 977
        w2 = f >> 64
        f &= MASK64
        r[0] = f & MASK32
        w1 = f >> 32
        s1 = w1 + c1
        r[1] = s1 & MASK32
        s2 = r[2] + w2 + (s1 >> 32)
        r[2] = s2 & MASK32
        c_cold = s2 >> 32
        if c_cold:
            carry = 1
            for i in range(3, 8):
                s = r[i] + carry
                r[i] = s & MASK32
                carry = s >> 32
            if carry:
                s0 = r[0] + 977
                r[0] = s0 & MASK32
                s1 = r[1] + 1 + (s0 >> 32)
                r[1] = s1 & MASK32
                s2 = r[2] + (s1 >> 32)
                assert s2 < (1 << 32)
                r[2] = s2
    else:
        # Slow path: exact 2-chain 65-bit reduction
        d = [0] * 8
        carry = 0
        for i in range(4):
            s = (t[2 * i] | (t[2 * i + 1] << 32)) + t[8 + 2 * i] * 977 + carry
            d[i] = s & MASK64
            carry = s >> 64
        ce = carry
        carry = 0
        for i in range(4):
            s = (t[8 + 2 * i] | (t[9 + 2 * i] << 32)) + t[9 + 2 * i] * 977 + carry
            d[4 + i] = s & MASK64
            carry = s >> 64
        co = carry
        r = [0] * 8
        r[0] = d[0] & MASK32
        s = (d[0] >> 32) + (d[4] & MASK32)
        r[1] = s & MASK32; carry = s >> 32
        for i in range(1, 4):
            s = (d[i] & MASK32) + (d[3 + i] >> 32) + carry
            r[2 * i] = s & MASK32; carry = s >> 32
            s = (d[i] >> 32) + (d[4 + i] & MASK32) + carry
            r[2 * i + 1] = s & MASK32; carry = s >> 32
        s = ce + (d[7] >> 32) + carry
        c1 = s & MASK32; carry = s >> 32
        c2 = co + carry
        assert c2 <= 1 and (c2 == 0 or c1 <= 977)
        f = (r[0] | (r[1] << 32)) + c1 * 977
        w2 = c2 + (f >> 64)
        f &= MASK64
        r[0] = f & MASK32
        w1 = f >> 32
        c2_977 = (c2 * 977 + c1) & MASK32
        s1 = w1 + c2_977
        r[1] = s1 & MASK32; carry = s1 >> 32
        s2 = r[2] + w2 + carry
        r[2] = s2 & MASK32; carry = s2 >> 32
        for i in range(3, 8):
            s = r[i] + carry
            r[i] = s & MASK32; carry = s >> 32
        if carry:
            s0 = r[0] + 977
            r[0] = s0 & MASK32
            s1 = r[1] + 1 + (s0 >> 32)
            r[1] = s1 & MASK32
            s2 = r[2] + (s1 >> 32)
            assert s2 < (1 << 32)
            r[2] = s2
    val = sum(r[i] << (32 * i) for i in range(8))
    return val


def _sim_reduce_512_sm61(t: List[int]) -> int:
    """Bit-exact Python model of emit_fe_reduce_512_sm61."""
    r = list(t[:8])
    c = 0
    cc = 0
    for i in range(8):
        x = t[8 + i]
        lo16 = x & 0xFFFF
        hi16 = x >> 16
        a = lo16 * 977 + c
        b = hi16 * 977 + (a >> 16)
        lo = (a & 0xFFFF) | ((b & 0xFFFF) << 16)
        c = b >> 16
        s = r[i] + lo + cc
        r[i] = s & MASK32
        cc = s >> 32
    c += cc
    cc = 0
    for i in range(1, 8):
        s = r[i] + t[7 + i] + cc
        r[i] = s & MASK32
        cc = s >> 32
    s = c + t[15] + cc
    c1 = s & MASK32
    c2 = s >> 32
    a = (c1 & 0xFFFF) * 977
    b = (c1 >> 16) * 977 + (a >> 16)
    w0 = (a & 0xFFFF) | ((b & 0xFFFF) << 16)
    w1_a = (b >> 16) + c2 * 977
    s = w1_a + c1
    w1 = s & MASK32
    w2 = c2 + (s >> 32)
    cc = 0
    for i, addv in ((0, w0), (1, w1), (2, w2), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)):
        s = r[i] + addv + cc
        r[i] = s & MASK32
        cc = s >> 32
    if cc:
        s0 = r[0] + 977
        r[0] = s0 & MASK32
        s1 = r[1] + 1 + (s0 >> 32)
        r[1] = s1 & MASK32
        s2 = r[2] + (s1 >> 32)
        assert s2 < (1 << 32)
        r[2] = s2
    return sum(r[i] << (32 * i) for i in range(8))


def _sim_mul_eo_shifted(a: List[int], c: List[int]) -> List[int]:
    """Bit-exact Python model of In-Place Shifted-Pair emit_fe_mul_eo -> 16x32b."""
    e = [0] * 8
    def add_cc(idx: int, prod: int, cin: int) -> int:
        s = e[idx] + prod + cin
        e[idx] = s & MASK64
        return s >> 64
    e[0] = a[0] * c[0]; e[1] = a[0] * c[2]; e[2] = a[0] * c[4]; e[3] = a[0] * c[6]
    cc = add_cc(1, a[2] * c[0], 0); cc = add_cc(2, a[2] * c[2], cc); cc = add_cc(3, a[2] * c[4], cc); e[4] = a[2] * c[6] + cc
    cc = add_cc(1, a[1] * c[1], 0); cc = add_cc(2, a[1] * c[3], cc); cc = add_cc(3, a[1] * c[5], cc); cc = add_cc(4, a[1] * c[7], cc); e[5] = cc
    cc = add_cc(2, a[4] * c[0], 0); cc = add_cc(3, a[4] * c[2], cc); cc = add_cc(4, a[4] * c[4], cc); assert add_cc(5, a[4] * c[6], cc) == 0
    cc = add_cc(2, a[3] * c[1], 0); cc = add_cc(3, a[3] * c[3], cc); cc = add_cc(4, a[3] * c[5], cc); cc = add_cc(5, a[3] * c[7], cc); e[6] = cc
    cc = add_cc(3, a[6] * c[0], 0); cc = add_cc(4, a[6] * c[2], cc); cc = add_cc(5, a[6] * c[4], cc); assert add_cc(6, a[6] * c[6], cc) == 0
    cc = add_cc(3, a[5] * c[1], 0); cc = add_cc(4, a[5] * c[3], cc); cc = add_cc(5, a[5] * c[5], cc); cc = add_cc(6, a[5] * c[7], cc); e[7] = a[7] * c[7] + cc
    cc = add_cc(4, a[7] * c[1], 0); cc = add_cc(5, a[7] * c[3], cc); cc = add_cc(6, a[7] * c[5], cc); assert add_cc(7, 0, cc) == 0
    t = [0] * 16
    for i in range(8):
        t[2 * i] = e[i] & MASK32
        t[2 * i + 1] = e[i] >> 32
    for i in range(7):
        e[i] = t[2 * i + 1] | (t[2 * i + 2] << 32)
    cc = add_cc(0, a[0] * c[1], 0); cc = add_cc(1, a[0] * c[3], cc); cc = add_cc(2, a[0] * c[5], cc); oc = add_cc(3, a[0] * c[7], cc)
    cc = add_cc(0, a[1] * c[0], 0); cc = add_cc(1, a[1] * c[2], cc); cc = add_cc(2, a[1] * c[4], cc); oc += add_cc(3, a[1] * c[6], cc)
    p = a[2] * c[7] + oc; assert p < (1 << 64)
    cc = add_cc(1, a[2] * c[1], 0); cc = add_cc(2, a[2] * c[3], cc); cc = add_cc(3, a[2] * c[5], cc); oc = add_cc(4, p, cc)
    cc = add_cc(1, a[3] * c[0], 0); cc = add_cc(2, a[3] * c[2], cc); cc = add_cc(3, a[3] * c[4], cc); oc += add_cc(4, a[3] * c[6], cc)
    p = a[4] * c[7] + oc; assert p < (1 << 64)
    cc = add_cc(2, a[4] * c[1], 0); cc = add_cc(3, a[4] * c[3], cc); cc = add_cc(4, a[4] * c[5], cc); oc = add_cc(5, p, cc)
    cc = add_cc(2, a[5] * c[0], 0); cc = add_cc(3, a[5] * c[2], cc); cc = add_cc(4, a[5] * c[4], cc); oc += add_cc(5, a[5] * c[6], cc)
    p = a[6] * c[7] + oc; assert p < (1 << 64)
    cc = add_cc(3, a[6] * c[1], 0); cc = add_cc(4, a[6] * c[3], cc); cc = add_cc(5, a[6] * c[5], cc); t[15] += add_cc(6, p, cc)
    cc = add_cc(3, a[7] * c[0], 0); cc = add_cc(4, a[7] * c[2], cc); cc = add_cc(5, a[7] * c[4], cc); t[15] += add_cc(6, a[7] * c[6], cc)
    assert t[15] < (1 << 32)
    for i in range(7):
        t[2 * i + 1] = e[i] & MASK32
        t[2 * i + 2] = e[i] >> 32
    return t


def _sim_sqr_eo_shifted(a: List[int]) -> List[int]:
    """Bit-exact Python model of In-Place Shifted-Pair emit_fe_sqr_eo -> 16x32b."""
    e = [0] * 7
    def add_cc(idx: int, prod: int, cin: int) -> int:
        s = e[idx] + prod + cin
        e[idx] = s & MASK64
        return s >> 64
    e[1] = a[0] * a[2]; e[2] = a[0] * a[4]; e[3] = a[0] * a[6]
    cc = add_cc(2, a[1] * a[3], 0); cc = add_cc(3, a[1] * a[5], cc); e[4] = a[1] * a[7] + cc
    cc = add_cc(3, a[2] * a[4], 0); cc = add_cc(4, a[2] * a[6], cc); e[5] = cc
    cc = add_cc(4, a[3] * a[5], 0); assert add_cc(5, a[3] * a[7], cc) == 0
    cc = add_cc(5, a[4] * a[6], 0); e[6] = a[5] * a[7] + cc; assert e[6] < (1 << 64)
    u = [0] * 16
    for i in range(1, 7):
        u[2 * i] = e[i] & MASK32
        u[2 * i + 1] = e[i] >> 32
    e[0] = u[2] << 32
    for i in range(1, 6):
        e[i] = u[2 * i + 1] | (u[2 * i + 2] << 32)
    e[6] = u[13]
    cc = add_cc(0, a[0] * a[1], 0); cc = add_cc(1, a[0] * a[3], cc); cc = add_cc(2, a[0] * a[5], cc); oc = add_cc(3, a[0] * a[7], cc)
    cc = add_cc(1, a[1] * a[2], 0); cc = add_cc(2, a[1] * a[4], cc); oc += add_cc(3, a[1] * a[6], cc)
    p = a[2] * a[7] + oc; assert p < (1 << 64)
    cc = add_cc(2, a[2] * a[3], 0); cc = add_cc(3, a[2] * a[5], cc); oc = add_cc(4, p, cc)
    cc = add_cc(3, a[3] * a[4], 0); oc += add_cc(4, a[3] * a[6], cc)
    p = a[4] * a[7] + oc; assert p < (1 << 64)
    cc = add_cc(4, a[4] * a[5], 0); oc = add_cc(5, p, cc)
    oc += add_cc(5, a[5] * a[6], 0)
    p = a[6] * a[7] + oc; assert p < (1 << 64)
    assert add_cc(6, p, 0) == 0
    for i in range(7):
        u[2 * i + 1] = e[i] & MASK32
        u[2 * i + 2] = e[i] >> 32
    cc = 0
    for i in range(1, 15):
        s = u[i] + u[i] + cc
        u[i] = s & MASK32
        cc = s >> 32
    u[15] = cc
    for i in range(7):
        e[i] = u[2 * i + 2] | (u[2 * i + 3] << 32)
    d0 = a[0] * a[0]
    u[0] = d0 & MASK32
    s1 = u[1] + (d0 >> 32)
    u[1] = s1 & MASK32
    cc = s1 >> 32
    for i in range(1, 7):
        cc = add_cc(i - 1, a[i] * a[i], cc)
    assert add_cc(6, a[7] * a[7], cc) == 0
    for i in range(7):
        u[2 * i + 2] = e[i] & MASK32
        u[2 * i + 3] = e[i] >> 32
    return u


def _sim_mul_eo_2arr(a: List[int], c: List[int]) -> List[int]:
    """Bit-exact Python model of Zero-Shift 2-Array emit_fe_mul_eo_2arr -> 16x32b."""
    e = [0] * 8
    o = [0] * 7
    def add_cc(arr: List[int], idx: int, prod: int, cin: int) -> int:
        s = arr[idx] + prod + cin
        arr[idx] = s & MASK64
        return s >> 64
    e[0] = a[0] * c[0]; e[1] = a[0] * c[2]; e[2] = a[0] * c[4]; e[3] = a[0] * c[6]
    cc = add_cc(e, 1, a[2] * c[0], 0); cc = add_cc(e, 2, a[2] * c[2], cc); cc = add_cc(e, 3, a[2] * c[4], cc); e[4] = a[2] * c[6] + cc
    cc = add_cc(e, 1, a[1] * c[1], 0); cc = add_cc(e, 2, a[1] * c[3], cc); cc = add_cc(e, 3, a[1] * c[5], cc); cc = add_cc(e, 4, a[1] * c[7], cc); e[5] = cc
    cc = add_cc(e, 2, a[4] * c[0], 0); cc = add_cc(e, 3, a[4] * c[2], cc); cc = add_cc(e, 4, a[4] * c[4], cc); assert add_cc(e, 5, a[4] * c[6], cc) == 0
    cc = add_cc(e, 2, a[3] * c[1], 0); cc = add_cc(e, 3, a[3] * c[3], cc); cc = add_cc(e, 4, a[3] * c[5], cc); cc = add_cc(e, 5, a[3] * c[7], cc); e[6] = cc
    cc = add_cc(e, 3, a[6] * c[0], 0); cc = add_cc(e, 4, a[6] * c[2], cc); cc = add_cc(e, 5, a[6] * c[4], cc); assert add_cc(e, 6, a[6] * c[6], cc) == 0
    cc = add_cc(e, 3, a[5] * c[1], 0); cc = add_cc(e, 4, a[5] * c[3], cc); cc = add_cc(e, 5, a[5] * c[5], cc); cc = add_cc(e, 6, a[5] * c[7], cc); e[7] = a[7] * c[7] + cc
    cc = add_cc(e, 4, a[7] * c[1], 0); cc = add_cc(e, 5, a[7] * c[3], cc); cc = add_cc(e, 6, a[7] * c[5], cc); assert add_cc(e, 7, 0, cc) == 0
    o[0] = a[0] * c[1]; o[1] = a[0] * c[3]; o[2] = a[0] * c[5]; o[3] = a[0] * c[7]
    cc = add_cc(o, 0, a[1] * c[0], 0); cc = add_cc(o, 1, a[1] * c[2], cc); cc = add_cc(o, 2, a[1] * c[4], cc); cc = add_cc(o, 3, a[1] * c[6], cc); o[4] = cc
    cc = add_cc(o, 1, a[2] * c[1], 0); cc = add_cc(o, 2, a[2] * c[3], cc); cc = add_cc(o, 3, a[2] * c[5], cc); assert add_cc(o, 4, a[2] * c[7], cc) == 0
    cc = add_cc(o, 1, a[3] * c[0], 0); cc = add_cc(o, 2, a[3] * c[2], cc); cc = add_cc(o, 3, a[3] * c[4], cc); cc = add_cc(o, 4, a[3] * c[6], cc); o[5] = cc
    cc = add_cc(o, 2, a[4] * c[1], 0); cc = add_cc(o, 3, a[4] * c[3], cc); cc = add_cc(o, 4, a[4] * c[5], cc); assert add_cc(o, 5, a[4] * c[7], cc) == 0
    cc = add_cc(o, 2, a[5] * c[0], 0); cc = add_cc(o, 3, a[5] * c[2], cc); cc = add_cc(o, 4, a[5] * c[4], cc); cc = add_cc(o, 5, a[5] * c[6], cc); o[6] = cc
    cc = add_cc(o, 3, a[6] * c[1], 0); cc = add_cc(o, 4, a[6] * c[3], cc); cc = add_cc(o, 5, a[6] * c[5], cc); assert add_cc(o, 6, a[6] * c[7], cc) == 0
    cc = add_cc(o, 3, a[7] * c[0], 0); cc = add_cc(o, 4, a[7] * c[2], cc); cc = add_cc(o, 5, a[7] * c[4], cc); o15 = add_cc(o, 6, a[7] * c[6], cc)
    t = [0] * 16
    t[0] = e[0] & MASK32
    s = (e[0] >> 32) + (o[0] & MASK32); t[1] = s & MASK32; cc = s >> 32
    for i in range(1, 7):
        s = (e[i] & MASK32) + (o[i - 1] >> 32) + cc; t[2 * i] = s & MASK32; cc = s >> 32
        s = (e[i] >> 32) + (o[i] & MASK32) + cc; t[2 * i + 1] = s & MASK32; cc = s >> 32
    s = (e[7] & MASK32) + (o[6] >> 32) + cc; t[14] = s & MASK32; cc = s >> 32
    s = (e[7] >> 32) + o15 + cc; assert s < (1 << 32); t[15] = s
    return t


def _sim_sqr_eo_2arr(a: List[int]) -> List[int]:
    """Bit-exact Python model of Zero-Shift 2-Array emit_fe_sqr_eo_2arr -> 16x32b."""
    e = [0] * 7
    o = [0] * 7
    def add_cc(arr: List[int], idx: int, prod: int, cin: int) -> int:
        s = arr[idx] + prod + cin
        arr[idx] = s & MASK64
        return s >> 64
    e[1] = a[0] * a[2]; e[2] = a[0] * a[4]; e[3] = a[0] * a[6]
    cc = add_cc(e, 2, a[1] * a[3], 0); cc = add_cc(e, 3, a[1] * a[5], cc); e[4] = a[1] * a[7] + cc
    cc = add_cc(e, 3, a[2] * a[4], 0); cc = add_cc(e, 4, a[2] * a[6], cc); e[5] = cc
    cc = add_cc(e, 4, a[3] * a[5], 0); assert add_cc(e, 5, a[3] * a[7], cc) == 0
    cc = add_cc(e, 5, a[4] * a[6], 0); e[6] = a[5] * a[7] + cc; assert e[6] < (1 << 64)
    o[0] = a[0] * a[1]; o[1] = a[0] * a[3]; o[2] = a[0] * a[5]; o[3] = a[0] * a[7]
    cc = add_cc(o, 1, a[1] * a[2], 0); cc = add_cc(o, 2, a[1] * a[4], cc); cc = add_cc(o, 3, a[1] * a[6], cc); o[4] = cc
    cc = add_cc(o, 2, a[2] * a[3], 0); cc = add_cc(o, 3, a[2] * a[5], cc); cc = add_cc(o, 4, a[2] * a[7], cc); o[5] = cc
    cc = add_cc(o, 3, a[3] * a[4], 0); cc = add_cc(o, 4, a[3] * a[6], cc); assert add_cc(o, 5, 0, cc) == 0
    cc = add_cc(o, 4, a[4] * a[5], 0); cc = add_cc(o, 5, a[4] * a[7], cc); o[6] = cc
    cc = add_cc(o, 5, a[5] * a[6], 0); assert add_cc(o, 6, 0, cc) == 0
    assert add_cc(o, 6, a[6] * a[7], 0) == 0
    u = [0] * 16
    u[1] = o[0] & MASK32
    s = (e[1] & MASK32) + (o[0] >> 32); u[2] = s & MASK32; cc = s >> 32
    s = (e[1] >> 32) + (o[1] & MASK32) + cc; u[3] = s & MASK32; cc = s >> 32
    for i in range(2, 7):
        s = (e[i] & MASK32) + (o[i - 1] >> 32) + cc; u[2 * i] = s & MASK32; cc = s >> 32
        s = (e[i] >> 32) + (o[i] & MASK32) + cc; u[2 * i + 1] = s & MASK32; cc = s >> 32
    s = (o[6] >> 32) + cc; assert s < (1 << 32); u[14] = s
    cc = 0
    for i in range(1, 15):
        s = u[i] + u[i] + cc; u[i] = s & MASK32; cc = s >> 32
    u[15] = cc
    d0 = a[0] * a[0]; u[0] = d0 & MASK32
    s1 = u[1] + (d0 >> 32); u[1] = s1 & MASK32; cc = s1 >> 32
    for i in range(1, 8):
        pair = u[2 * i] | (u[2 * i + 1] << 32)
        s = pair + a[i] * a[i] + cc
        u[2 * i] = s & MASK32; u[2 * i + 1] = (s >> 32) & MASK32
        cc = s >> 64
    assert cc == 0
    return u


def _sim_mul_sm61_karatsuba(a: List[int], c: List[int]) -> List[int]:
    """Bit-exact Python model of in-place Subtractive Karatsuba emit_fe_mul_sm61 -> 16x32b."""
    alo = sum(a[i] << (32 * i) for i in range(4))
    ahi = sum(a[4 + i] << (32 * i) for i in range(4))
    clo = sum(c[i] << (32 * i) for i in range(4))
    chi = sum(c[4 + i] << (32 * i) for i in range(4))
    bra = MASK32 if ahi < alo else 0
    brb = MASK32 if chi < clo else 0
    inv = (bra ^ brb) ^ MASK32
    da = abs(ahi - alo)
    db = abs(chi - clo)
    pv = da * db
    p = [(pv >> (32 * i)) & MASK32 for i in range(8)]
    tlo = alo * clo
    thi = ahi * chi
    t = [(tlo >> (32 * i)) & MASK32 for i in range(8)] + [(thi >> (32 * i)) & MASK32 for i in range(8)]
    for i in range(8):
        p[i] ^= inv
    cf = inv + 1
    cc = cf >> 32
    for i in range(8):
        s = p[i] + t[i] + cc
        p[i] = s & MASK32
        cc = s >> 32
    s8 = (inv + cc) & MASK32
    cc = 0
    for i in range(8):
        s = p[i] + t[8 + i] + cc
        p[i] = s & MASK32
        cc = s >> 32
    s8 = (s8 + cc) & MASK32
    assert s8 <= 2
    cc = 0
    for i in range(8):
        s = t[4 + i] + p[i] + cc
        t[4 + i] = s & MASK32
        cc = s >> 32
    s = t[12] + s8 + cc
    t[12] = s & MASK32
    cc = s >> 32
    for i in (13, 14, 15):
        s = t[i] + cc
        t[i] = s & MASK32
        cc = s >> 32
    assert cc == 0
    return t


def _sim_sqr_sm61_karatsuba(a: List[int]) -> List[int]:
    """Bit-exact Python model of in-place Subtractive Karatsuba emit_fe_sqr_sm61 -> 16x32b."""
    alo = sum(a[i] << (32 * i) for i in range(4))
    ahi = sum(a[4 + i] << (32 * i) for i in range(4))
    pv = (ahi - alo) * (ahi - alo)
    p = [(pv >> (32 * i)) & MASK32 for i in range(8)]
    tlo = alo * alo
    thi = ahi * ahi
    t = [(tlo >> (32 * i)) & MASK32 for i in range(8)] + [(thi >> (32 * i)) & MASK32 for i in range(8)]
    br = 0
    for i in range(8):
        d = t[i] - p[i] - br
        p[i] = d & MASK32
        br = 1 if d < 0 else 0
    m8 = (-br) & MASK32
    cc = 0
    for i in range(8):
        s = p[i] + t[8 + i] + cc
        p[i] = s & MASK32
        cc = s >> 32
    m8 = (m8 + cc) & MASK32
    assert m8 <= 2
    cc = 0
    for i in range(8):
        s = t[4 + i] + p[i] + cc
        t[4 + i] = s & MASK32
        cc = s >> 32
    s = t[12] + m8 + cc
    t[12] = s & MASK32
    cc = s >> 32
    for i in (13, 14, 15):
        s = t[i] + cc
        t[i] = s & MASK32
        cc = s >> 32
    assert cc == 0
    return t


def run_math_selftest() -> None:
    rng = random.Random(0x140BEEF)
    edge_vals = [0, 1, 976, 977, 0xFFFFFC2D, 0xFFFFFC2E, 0xFFFFFC2F, 0xFFFFFFFE, 0xFFFFFFFF]
    # 1. Verify In-Place Shifted-Pair fe_mul_eo/fe_sqr_eo AND Pascal Karatsuba fe_mul_sm61/fe_sqr_sm61
    fe_edges = [
        [0] * 8,
        [1] + [0] * 7,
        [0xFFFFFFFF] * 8,
        [0xFFFFFFFE] * 8,
        [0xFFFFFC2E, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
        [0xFFFFFFFF, 0, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0],
        [0, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0, 0xFFFFFFFF],
        [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0, 0, 0, 0],
        [0, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
    ]
    mul_cnt = 0
    for ea in fe_edges:
        aval = sum(ea[i] << (32 * i) for i in range(8))
        for ec in fe_edges:
            exp = aval * sum(ec[i] << (32 * i) for i in range(8))
            t_eo = _sim_mul_eo_shifted(ea, ec)
            assert sum(t_eo[i] << (32 * i) for i in range(16)) == exp
            t_eo2 = _sim_mul_eo_2arr(ea, ec)
            assert sum(t_eo2[i] << (32 * i) for i in range(16)) == exp
            t_61 = _sim_mul_sm61_karatsuba(ea, ec)
            assert sum(t_61[i] << (32 * i) for i in range(16)) == exp
            mul_cnt += 1
        u_eo = _sim_sqr_eo_shifted(ea)
        assert sum(u_eo[i] << (32 * i) for i in range(16)) == aval * aval
        u_eo2 = _sim_sqr_eo_2arr(ea)
        assert sum(u_eo2[i] << (32 * i) for i in range(16)) == aval * aval
        u_61 = _sim_sqr_sm61_karatsuba(ea)
        assert sum(u_61[i] << (32 * i) for i in range(16)) == aval * aval
    for _ in range(10000):
        ra = [rng.getrandbits(32) for _ in range(8)]
        rc = [rng.getrandbits(32) for _ in range(8)]
        aval = sum(ra[i] << (32 * i) for i in range(8))
        exp = aval * sum(rc[i] << (32 * i) for i in range(8))
        assert sum(_sim_mul_eo_shifted(ra, rc)[i] << (32 * i) for i in range(16)) == exp
        assert sum(_sim_mul_eo_2arr(ra, rc)[i] << (32 * i) for i in range(16)) == exp
        assert sum(_sim_mul_sm61_karatsuba(ra, rc)[i] << (32 * i) for i in range(16)) == exp
        assert sum(_sim_sqr_eo_shifted(ra)[i] << (32 * i) for i in range(16)) == aval * aval
        assert sum(_sim_sqr_eo_2arr(ra)[i] << (32 * i) for i in range(16)) == aval * aval
        assert sum(_sim_sqr_sm61_karatsuba(ra)[i] << (32 * i) for i in range(16)) == aval * aval
        mul_cnt += 1

    # 2. Verify 512->256 Solinas reductions (Paired + Pascal XMAD)
    tests: List[List[int]] = []
    for v in edge_vals:
        tests.append([v] * 16)
    tests.append([0xFFFFFFFF] * 8 + [0xFFFFFC2D] * 8)
    tests.append([0xFFFFFFFF] * 8 + [0xFFFFFC2E] * 8)
    tests.append([0xFFFFFFFF] * 8 + [0xFFFFFC2F] * 8)
    tests.append([0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF,
                  0xFFFFFC2D, 0, 0, 0, 0, 0, 0, 0xFFFFFC2D])
    tests.append([0, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF,
                  0, 0, 0, 0, 0, 0, 0, 0xFFFFFC2D])
    tests.append([(SECP_P - 1) >> (32 * i) & MASK32 for i in range(8)] * 2)
    for a_int in (SECP_P - 1, (1 << 256) - 1, SECP_P):
        sq = a_int * a_int
        tests.append([(sq >> (32 * i)) & MASK32 for i in range(16)])
    for _ in range(50000):
        tests.append([rng.getrandbits(32) for _ in range(16)])
    for _ in range(20000):
        hi = [rng.choice(edge_vals) for _ in range(8)]
        lo = [rng.choice([0, 0xFFFFFFFF, rng.getrandbits(32)]) for _ in range(8)]
        tests.append(lo + hi)

    fast_cnt = 0
    slow_cnt = 0
    for t in tests:
        expected = sum(t[i] << (32 * i) for i in range(16)) % SECP_P
        if max(t[8:16]) < 0xFFFFFC2E:
            fast_cnt += 1
        else:
            slow_cnt += 1
        r_eo = _sim_reduce_512_eo(t)
        assert 0 <= r_eo < (1 << 256) and (r_eo % SECP_P) == expected, f"eo mismatch: {t}"
        r_eo_odd = _sim_reduce_512_eo_odd(t)
        assert 0 <= r_eo_odd < (1 << 256) and (r_eo_odd % SECP_P) == expected, f"eo_odd mismatch: {t}"
        r_paired = _sim_reduce_512_paired(t)
        assert 0 <= r_paired < (1 << 256) and (r_paired % SECP_P) == expected, f"paired mismatch: {t}"
        r_sm61 = _sim_reduce_512_sm61(t)
        assert 0 <= r_sm61 < (1 << 256) and (r_sm61 % SECP_P) == expected, f"sm61 mismatch: {t}"
    print(f"[selftest] PASS: {mul_cnt} shifted-pair/sm61 mul/sqr + {len(tests)} 512->256 vectors (eo+eo_odd+paired+sm61; fast={fast_cnt}, slow={slow_cnt}) exact!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate pure-PTX CUDA assembly modules for Puzzle #140.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "kernels" / "cuda_asm",
        help="Output directory for kng_p140_sm*.ptx",
    )
    ap.add_argument(
        "--archs",
        default="",
        help="Comma-separated SM architectures (default: all 9)",
    )
    ap.add_argument(
        "--solinas-mode",
        choices=("eo", "paired"),
        default="eo",
        help="512->256 Solinas mode for sm_70..sm_120 (default: eo = 22-SASS Even/Odd IMAD.WIDE.U32.X)",
    )
    ap.add_argument("--selftest", action="store_true", help="Run mathematical exactness self-test")
    ap.add_argument(
        "--all-variants",
        action="store_true",
        help="Emit all autoresearch sweep variants instead of only release-reachable production entries",
    )
    args = ap.parse_args()

    if args.selftest:
        run_math_selftest()

    wanted: Optional[set[int]] = None
    if args.archs.strip():
        wanted = {int(x.strip().lower().replace("sm_", "")) for x in args.archs.split(",") if x.strip()}

    release_allowlist: dict[int, tuple[str, ...]] = {
        61: ("p140_m1",),
        70: ("p140_m2", "p140_m1"),
        75: ("p140_m2", "p140_m4"),
        80: ("p140_m1",),
        86: ("p140_m2", "p140_m1"),
        89: ("p140_m1_smem3", "p140_m1", "p140_m2"),
        90: ("p140_m1_tiled", "p140_m1"),
        100: ("p140_m1", "p140_m1_smem3"),
        120: ("p140_m1", "p140_m1_smem3"),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arch in ARCH_SPECS:
        if wanted is not None and arch.sm not in wanted:
            continue
        if not args.all_variants:
            allowed = release_allowlist.get(arch.sm)
            if allowed is not None:
                filtered = tuple(e for e in arch.entries if e.kernel_id in allowed)
                arch = ArchSpec(sm=arch.sm, ptx_version=arch.ptx_version, entries=filtered)
        ptx = generate_ptx_module(arch, solinas_mode=args.solinas_mode)
        out_path = args.out_dir / f"kng_p140_sm{arch.sm}.ptx"
        out_path.write_text(ptx, encoding="utf-8")
        entries_str = ", ".join(f"{e.kernel_id}:{e.entry_name}" for e in arch.entries)
        print(f"[gen_p140] wrote {out_path} ({len(ptx):,} bytes, sm_{arch.sm}, PTX {arch.ptx_version}, solinas={args.solinas_mode}): {entries_str}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
