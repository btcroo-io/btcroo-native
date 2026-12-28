#!/usr/bin/env python3
"""Build pure-PTX CUDA assembly modules into include/cuda_asm_embedded.h.

Scans kernels/cuda_asm/*.ptx, parses `@btcroo-meta` annotations, assembles each
module with `ptxas -O3 --gpu-name=sm_XX -v`, enforces 0 B register spills
(unless --allow-spills), optionally audits SASS via `cuobjdump -sass`, and
emits a deduplicated C/C++ header (`include/cuda_asm_embedded.h`).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_ARCHS = (61, 70, 75, 80, 86, 89, 90, 100, 120)
REQUIRED_META_KEYS = (
    "sm",
    "kernel_id",
    "entry",
    "m",
    "bblk",
    "threads",
    "min_blocks",
    "smem",
)
L1I_WARN_BYTES = 32768

META_RE = re.compile(r"^\s*//\s*@btcroo-meta\s+(.+)$")
KV_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)=([^\s]+)")
PTXAS_ENTRY_RE = re.compile(r"Compiling entry function\s+'([^']+)'")
PTXAS_FUNC_PROPS_RE = re.compile(r"Function properties for\s+(\S+)")
PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes smem")
SASS_FUNC_RE = re.compile(r"Function\s*:\s*(\S+)")
SASS_INSN_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:@[!A-Z0-9_]+\s+)?([A-Z][A-Z0-9_.]*)")


@dataclass
class KernelMeta:
    ptx_path: Path
    sm_ver: int
    kernel_id: str
    entry_name: str
    m_param: int
    bblk_param: int
    threads: int
    min_blocks: int
    smem_bytes: int


@dataclass
class EntryStats:
    regs: int = 0
    spill_stores: int = -1
    spill_loads: int = -1
    static_smem: int = 0


@dataclass
class SassStats:
    insn_count: int = 0
    code_bytes: int = 0
    mov: int = 0
    iadd3: int = 0
    imad: int = 0
    lop3: int = 0
    shf: int = 0
    stl: int = 0
    ldl: int = 0


def parse_archs(raw: Optional[str]) -> List[int]:
    if not raw or not raw.strip():
        return list(DEFAULT_ARCHS)
    tokens = re.split(r"[\s,]+", raw.strip())
    out: List[int] = []
    for tok in tokens:
        if not tok:
            continue
        t = tok.lower()
        if t.startswith("sm_"):
            t = t[3:]
        val = int(t)
        if val not in out:
            out.append(val)
    return out


def parse_ptx_metadata(ptx_path: Path) -> List[KernelMeta]:
    metas: List[KernelMeta] = []
    text = ptx_path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        m = META_RE.match(line)
        if not m:
            continue
        kv = dict(KV_RE.findall(m.group(1)))
        missing = [k for k in REQUIRED_META_KEYS if k not in kv]
        if missing:
            raise ValueError(
                f"{ptx_path}:{line_no}: @btcroo-meta missing required keys: {', '.join(missing)}"
            )
        sm_raw = kv["sm"].lower()
        if sm_raw.startswith("sm_"):
            sm_raw = sm_raw[3:]
        metas.append(
            KernelMeta(
                ptx_path=ptx_path,
                sm_ver=int(sm_raw),
                kernel_id=kv["kernel_id"],
                entry_name=kv["entry"],
                m_param=int(kv["m"]),
                bblk_param=int(kv["bblk"]),
                threads=int(kv["threads"]),
                min_blocks=int(kv["min_blocks"]),
                smem_bytes=int(kv["smem"]),
            )
        )
    return metas


def find_tool(env_name: str, exe_name: str) -> Optional[str]:
    override = os.environ.get(env_name)
    if override:
        if os.path.isfile(override) and os.access(override, os.X_OK):
            return override
        found = shutil.which(override)
        if found:
            return found
        raise FileNotFoundError(f"{env_name}={override!r} not found or not executable")
    return shutil.which(exe_name)


def parse_ptxas_output(output: str) -> Dict[str, EntryStats]:
    stats: Dict[str, EntryStats] = {}
    last_entry: Optional[str] = None
    cur_props_fn: Optional[str] = None
    for line in output.splitlines():
        m_ent = PTXAS_ENTRY_RE.search(line)
        if m_ent:
            last_entry = m_ent.group(1)
            stats.setdefault(last_entry, EntryStats())
            cur_props_fn = None
            continue
        m_prop = PTXAS_FUNC_PROPS_RE.search(line)
        if m_prop:
            cur_props_fn = m_prop.group(1)
            stats.setdefault(cur_props_fn, EntryStats())
            continue
        m_sp = PTXAS_SPILL_RE.search(line)
        if m_sp:
            target = cur_props_fn or last_entry
            if target is not None:
                st = stats.setdefault(target, EntryStats())
                st.spill_stores = max(0, st.spill_stores) + int(m_sp.group(1)) if st.spill_stores >= 0 else int(m_sp.group(1))
                st.spill_loads = max(0, st.spill_loads) + int(m_sp.group(2)) if st.spill_loads >= 0 else int(m_sp.group(2))
            cur_props_fn = None
            continue
        if last_entry is not None:
            st = stats[last_entry]
            m_rg = PTXAS_REGS_RE.search(line)
            if m_rg:
                st.regs = int(m_rg.group(1))
            m_sm = PTXAS_SMEM_RE.search(line)
            if m_sm:
                st.static_smem = int(m_sm.group(1))
    return stats


def parse_cuobjdump_sass(output: str) -> Dict[str, SassStats]:
    result: Dict[str, SassStats] = {}
    cur_fn: Optional[str] = None
    min_off: Optional[int] = None
    max_off: Optional[int] = None

    def flush_offsets() -> None:
        nonlocal min_off, max_off
        if cur_fn is not None and min_off is not None and max_off is not None:
            result[cur_fn].code_bytes = (max_off - min_off) + 16
        min_off = None
        max_off = None

    for line in output.splitlines():
        m_fn = SASS_FUNC_RE.search(line)
        if m_fn:
            flush_offsets()
            cur_fn = m_fn.group(1)
            result.setdefault(cur_fn, SassStats())
            continue
        if cur_fn is None:
            continue
        m_in = SASS_INSN_RE.search(line)
        if not m_in:
            continue
        off = int(m_in.group(1), 16)
        op = m_in.group(2)
        base_op = op.split(".", 1)[0]
        ss = result[cur_fn]
        ss.insn_count += 1
        if min_off is None or off < min_off:
            min_off = off
        if max_off is None or off > max_off:
            max_off = off
        if base_op == "MOV":
            ss.mov += 1
        elif base_op == "IADD3":
            ss.iadd3 += 1
        elif base_op == "IMAD":
            ss.imad += 1
        elif base_op == "LOP3":
            ss.lop3 += 1
        elif base_op == "SHF":
            ss.shf += 1
        elif base_op == "STL":
            ss.stl += 1
        elif base_op == "LDL":
            ss.ldl += 1
    flush_offsets()
    return result


def format_byte_array(data: bytes, indent: str = "    ") -> str:
    if not data:
        return indent + "0x00"
    lines: List[str] = []
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        lines.append(indent + ", ".join(f"0x{b:02x}" for b in chunk))
    return ",\n".join(lines)


def c_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def write_header(
    out_path: Path,
    cubins: List[Tuple[str, bytes]],
    entries: List[Tuple[KernelMeta, int, int, EntryStats]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_entries = 1 if entries else 0
    parts: List[str] = [
        "/* Auto-generated by scripts/build_cuda_asm.py. Do not edit manually. */",
        "#ifndef KNG_CUDA_ASM_EMBEDDED_H",
        "#define KNG_CUDA_ASM_EMBEDDED_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        "#ifndef KNG_CUDA_ASM_EMBEDDED",
        "#define KNG_CUDA_ASM_EMBEDDED 1",
        "#endif",
        f"#define KNG_CUDA_ASM_HAS_ENTRIES {has_entries}",
        "",
        "typedef struct {",
        "    int            sm_ver;",
        "    const char    *kernel_id;",
        "    const char    *entry_name;",
        "    const uint8_t *cubin;",
        "    size_t         cubin_len;",
        "    uint32_t       regs;",
        "    uint32_t       smem_bytes;",
        "    uint32_t       m_param;",
        "    uint32_t       bblk_param;",
        "    uint32_t       threads;",
        "    uint32_t       min_blocks;",
        "} kng_cuda_asm_entry_t;",
        "",
    ]

    for idx, (label, data) in enumerate(cubins):
        parts.append(f"/* {label} ({len(data)} bytes) */")
        parts.append(f"static const uint8_t kng_cuda_asm_cubin_{idx}[] = {{")
        parts.append(format_byte_array(data))
        parts.append("};")
        parts.append("")

    if not entries:
        parts.extend(
            [
                "static const kng_cuda_asm_entry_t KNG_CUDA_ASM_ENTRIES[1] = {",
                "    { 0, NULL, NULL, NULL, 0u, 0u, 0u, 0u, 0u, 0u, 0u }",
                "};",
                "static const size_t KNG_CUDA_ASM_ENTRY_COUNT = 0u;",
            ]
        )
    else:
        parts.append("static const kng_cuda_asm_entry_t KNG_CUDA_ASM_ENTRIES[] = {")
        for meta, cubin_idx, cubin_len, st in entries:
            parts.append(
                "    { "
                f'{meta.sm_ver}, "{c_escape(meta.kernel_id)}", "{c_escape(meta.entry_name)}", '
                f"kng_cuda_asm_cubin_{cubin_idx}, {cubin_len}u, "
                f"{max(0, st.regs)}u, {meta.smem_bytes}u, {meta.m_param}u, "
                f"{meta.bblk_param}u, {meta.threads}u, {meta.min_blocks}u"
                " },"
            )
        parts.append("};")
        parts.append(
            "static const size_t KNG_CUDA_ASM_ENTRY_COUNT = "
            "sizeof(KNG_CUDA_ASM_ENTRIES) / sizeof(KNG_CUDA_ASM_ENTRIES[0]);"
        )

    parts.extend(
        [
            "",
            "#ifdef __cplusplus",
            "}",
            "#endif",
            "",
            "#endif /* KNG_CUDA_ASM_EMBEDDED_H */",
            "",
        ]
    )
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Assemble pure-PTX CUDA kernels into embedded header.")
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=repo_root / "kernels" / "cuda_asm",
        help="Directory containing *.ptx modules",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root / "include" / "cuda_asm_embedded.h",
        help="Output header path",
    )
    parser.add_argument(
        "--archs",
        type=str,
        default="",
        help="Comma/space-separated SM versions (default: 61,70,75,80,86,89,90,100,120)",
    )
    parser.add_argument(
        "--allow-spills",
        action="store_true",
        help="Allow non-zero register spills (debug only)",
    )
    parser.add_argument(
        "--empty-stub",
        action="store_true",
        help="Emit an empty stub header without invoking ptxas",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional directory for intermediate .cubin files",
    )
    args = parser.parse_args()

    if args.empty_stub:
        write_header(args.out, [], [])
        print(f"[cuda-asm] Wrote empty stub header: {args.out}")
        return 0

    target_archs = set(parse_archs(args.archs))
    if not args.src_dir.is_dir():
        write_header(args.out, [], [])
        print(f"[cuda-asm] {args.src_dir} not found; wrote empty stub header: {args.out}")
        return 0

    ptx_files = sorted(args.src_dir.glob("*.ptx"))
    if not ptx_files:
        write_header(args.out, [], [])
        print(f"[cuda-asm] No .ptx files in {args.src_dir}; wrote empty stub header: {args.out}")
        return 0

    all_metas: List[KernelMeta] = []
    for ptx_path in ptx_files:
        try:
            file_metas = parse_ptx_metadata(ptx_path)
        except ValueError as exc:
            print(f"[cuda-asm] ERROR: {exc}", file=sys.stderr)
            return 1
        for meta in file_metas:
            if meta.sm_ver in target_archs:
                all_metas.append(meta)

    if not all_metas:
        write_header(args.out, [], [])
        print(
            f"[cuda-asm] No @btcroo-meta entries matched archs={sorted(target_archs)}; "
            f"wrote empty stub header: {args.out}"
        )
        return 0

    # Check duplicate (sm_ver, kernel_id)
    seen_ids: Dict[Tuple[int, str], Path] = {}
    for meta in all_metas:
        key = (meta.sm_ver, meta.kernel_id)
        if key in seen_ids:
            print(
                f"[cuda-asm] ERROR: duplicate kernel_id '{meta.kernel_id}' for sm_{meta.sm_ver} "
                f"in {seen_ids[key]} and {meta.ptx_path}",
                file=sys.stderr,
            )
            return 1
        seen_ids[key] = meta.ptx_path

    ptxas = find_tool("PTXAS", "ptxas")
    if not ptxas:
        print("[cuda-asm] ERROR: ptxas not found in PATH or $PTXAS", file=sys.stderr)
        return 1
    cuobjdump = find_tool("CUOBJDUMP", "cuobjdump")

    # Group metas by (ptx_path, sm_ver) so each cubin is compiled and embedded once.
    grouped: Dict[Tuple[Path, int], List[KernelMeta]] = {}
    for meta in all_metas:
        grouped.setdefault((meta.ptx_path, meta.sm_ver), []).append(meta)

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="btcroo_cuda_asm_")
        if args.build_dir is None
        else None
    )
    work_dir = args.build_dir if args.build_dir is not None else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    cubins: List[Tuple[str, bytes]] = []
    entries: List[Tuple[KernelMeta, int, int, EntryStats]] = []
    failed = False

    try:
        for (ptx_path, sm_ver), metas in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0].name)):
            cubin_path = work_dir / f"{ptx_path.stem}_sm{sm_ver}.cubin"
            cmd = [
                ptxas,
                "-O3",
                f"--gpu-name=sm_{sm_ver}",
                "-v",
                str(ptx_path),
                "-o",
                str(cubin_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode != 0:
                print(
                    f"[cuda-asm] ERROR: ptxas failed for {ptx_path.name} (sm_{sm_ver}):\n{combined.strip()}",
                    file=sys.stderr,
                )
                return 1

            ptxas_stats = parse_ptxas_output(combined)
            sass_stats: Dict[str, SassStats] = {}
            if cuobjdump:
                sproc = subprocess.run([cuobjdump, "-sass", str(cubin_path)], capture_output=True, text=True)
                if sproc.returncode == 0:
                    sass_stats = parse_cuobjdump_sass(sproc.stdout or "")
                else:
                    print(
                        f"[cuda-asm] WARN: cuobjdump -sass failed for {cubin_path.name}: {(sproc.stderr or '').strip()}",
                        file=sys.stderr,
                    )

            cubin_bytes = cubin_path.read_bytes()
            cubin_idx = len(cubins)
            cubins.append((f"{ptx_path.name} (sm_{sm_ver})", cubin_bytes))

            for meta in metas:
                st = ptxas_stats.get(meta.entry_name)
                if st is None:
                    print(
                        f"[cuda-asm] ERROR: entry '{meta.entry_name}' declared in {ptx_path.name} "
                        f"not found in ptxas output for sm_{sm_ver}",
                        file=sys.stderr,
                    )
                    failed = True
                    continue
                if st.spill_stores < 0 or st.spill_loads < 0:
                    print(
                        f"[cuda-asm] ERROR: could not parse spill counts for '{meta.entry_name}' (sm_{sm_ver})",
                        file=sys.stderr,
                    )
                    failed = True
                    continue
                ss = sass_stats.get(meta.entry_name)
                spill_ok = (st.spill_stores == 0 and st.spill_loads == 0)
                if not spill_ok and not args.allow_spills:
                    print(
                        f"[cuda-asm] FAIL: sm_{sm_ver} {meta.kernel_id} ({meta.entry_name}) "
                        f"spills={st.spill_stores} B / {st.spill_loads} B (regs={st.regs})",
                        file=sys.stderr,
                    )
                    failed = True
                sass_msg = ""
                if ss is not None:
                    sass_msg = (
                        f" | sass={ss.insn_count} ({ss.code_bytes} B) "
                        f"MOV={ss.mov} IADD3={ss.iadd3} IMAD={ss.imad} "
                        f"LOP3={ss.lop3} SHF={ss.shf} STL={ss.stl} LDL={ss.ldl}"
                    )
                    if ss.code_bytes >= L1I_WARN_BYTES:
                        sass_msg += f" [WARN: >={L1I_WARN_BYTES // 1024} KiB L1I!]"
                print(
                    f"[cuda-asm] sm_{sm_ver:<3d} {meta.kernel_id:<24s} entry={meta.entry_name:<26s} "
                    f"regs={st.regs:3d} smem={meta.smem_bytes:5d}B(static={st.static_smem}B) "
                    f"spills={st.spill_stores}B/{st.spill_loads}B{sass_msg}"
                )
                entries.append((meta, cubin_idx, len(cubin_bytes), st))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    if failed:
        print("[cuda-asm] FAIL: one or more pure-ASM entries failed validation.", file=sys.stderr)
        return 1

    write_header(args.out, cubins, entries)
    print(f"[cuda-asm] PASS: embedded {len(entries)} entries ({len(cubins)} cubins) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
