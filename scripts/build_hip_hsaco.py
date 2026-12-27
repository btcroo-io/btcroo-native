#!/usr/bin/env python3
"""Compile BTCroo AMDGCN (gfx1201) C/ASM kernels to Code Object V5 HSACO ELF,
merging all C TUs via llvm-link so the ELF carries a single NT_AMDGPU_METADATA
note (required by AMD ROCm CLR / hipModuleLoadData), inspect AMDHSA metadata
(VGPRs, SGPRs, LDS, scratch spills) and per-kernel ISA stats, save disassembly
to /tmp/kng_hip_gfx1201.asm, and generate include/hip_hsaco_embedded.h.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CLANG_DEFAULT    = "/opt/homebrew/opt/llvm/bin/clang"
LLVMLINK_DEFAULT = "/opt/homebrew/opt/llvm/bin/llvm-link"
LLVMMC_DEFAULT   = "/opt/homebrew/opt/llvm/bin/llvm-mc"
LDLLD_DEFAULT    = "/opt/homebrew/opt/lld/bin/ld.lld"
OBJDUMP_DEFAULT  = "/opt/homebrew/opt/llvm/bin/llvm-objdump"
READOBJ_DEFAULT  = "/opt/homebrew/opt/llvm/bin/llvm-readobj"

TARGET_TRIPLE = "amdgcn-amd-amdhsa"
MCPU          = "gfx1201"
COV           = "5"
ASM_DUMP_PATH = Path("/tmp/kng_hip_gfx1201.asm")


def find_tool(candidates: list[str]) -> str:
    for cand in candidates:
        if os.path.isabs(cand):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    raise FileNotFoundError(f"None of {candidates} found")


def run_cmd(cmd: list[str], label: str) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"[ERROR] {label} failed (exit {res.returncode}):\n")
        if res.stdout:
            sys.stderr.write(res.stdout)
        if res.stderr:
            sys.stderr.write(res.stderr)
        sys.exit(res.returncode)
    return res


def parse_amdhsa_notes(notes_text: str) -> tuple[int, list[dict[str, str]]]:
    note_count = notes_text.count("NT_AMDGPU_METADATA")
    kernels: list[dict[str, str]] = []
    cur: dict[str, str] | None = None
    in_kernels = False
    for raw_ln in notes_text.splitlines():
        ln = raw_ln.rstrip()
        if ln.strip() == "amdhsa.kernels:":
            in_kernels = True
            continue
        if in_kernels and ln.startswith("amdhsa.") and not ln.startswith("amdhsa.kernels"):
            if cur is not None:
                kernels.append(cur)
                cur = None
            in_kernels = False
            continue
        if not in_kernels:
            continue
        if ln.lstrip().startswith("- .args:"):
            if cur is not None:
                kernels.append(cur)
            cur = {}
            continue
        if cur is None:
            continue
        m = re.match(r"^\s+\.([a-zA-Z0-9_]+):\s*(.+?)\s*$", ln)
        if m:
            cur[m.group(1)] = m.group(2)
    if cur is not None:
        kernels.append(cur)
    return note_count, kernels


def analyze_disassembly(dis_text: str) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    cur_fn: str | None = None
    cur_start_addr: int | None = None
    cur_end_addr: int | None = None

    def flush_cur() -> None:
        if cur_fn is not None and cur_start_addr is not None and cur_end_addr is not None:
            stats[cur_fn]["bytes"] = cur_end_addr - cur_start_addr

    for raw_ln in dis_text.splitlines():
        m_hdr = re.match(r"^([0-9a-fA-F]+)\s+<([^>]+)>:", raw_ln)
        if m_hdr:
            flush_cur()
            cur_fn = m_hdr.group(2)
            cur_start_addr = int(m_hdr.group(1), 16)
            cur_end_addr = cur_start_addr
            stats[cur_fn] = {
                "bytes": 0,
                "insns": 0,
                "wait_alu": 0,
                "s_or": 0,
                "swappc": 0,
                "th_ht": 0,
                "th_lu": 0,
                "th_nt": 0,
            }
            continue
        if cur_fn is None:
            continue
        m_ins = re.match(r"^\s+([a-zA-Z0-9_]+)(.*?)//\s+([0-9a-fA-F]+):\s+([0-9a-fA-F ]+)$", raw_ln)
        if not m_ins:
            continue
        mnemonic = m_ins.group(1)
        rest = m_ins.group(2)
        addr = int(m_ins.group(3), 16)
        hex_words = m_ins.group(4).strip().split()
        if mnemonic == "s_code_end":
            continue
        cur_end_addr = addr + len(hex_words) * 4
        st = stats[cur_fn]
        st["insns"] += 1
        if mnemonic == "s_wait_alu":
            st["wait_alu"] += 1
        elif mnemonic in ("s_or_b32", "s_or_b64"):
            st["s_or"] += 1
        elif mnemonic == "s_swappc_b64":
            st["swappc"] += 1
        if "TH_LOAD_HT" in rest or "TH_STORE_HT" in rest:
            st["th_ht"] += 1
        if "TH_LOAD_LU" in rest:
            st["th_lu"] += 1
        if "TH_LOAD_NT" in rest or "TH_STORE_NT" in rest:
            st["th_nt"] += 1

    flush_cur()
    return stats


def format_c_byte_array(symbol: str, data: bytes) -> str:
    lines = [
        f"#define {symbol}_BYTES {len(data)}u",
        f"KNG_HIP_HSACO_MAYBE_UNUSED static const uint8_t {symbol}[{len(data)}] = {{",
    ]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}u" for b in data[i : i + 16])
        comma = "," if (i + 16) < len(data) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_dir = script_dir.parent
    kernels_dir = repo_dir / "kernels"
    include_dir = repo_dir / "include"
    out_header = include_dir / "hip_hsaco_embedded.h"

    clang     = find_tool([CLANG_DEFAULT, "clang"])
    llvm_link = find_tool([LLVMLINK_DEFAULT, "llvm-link"])
    llvm_mc   = find_tool([LLVMMC_DEFAULT, "llvm-mc"])
    ld_lld    = find_tool([LDLLD_DEFAULT, "ld.lld"])
    objdump   = find_tool([OBJDUMP_DEFAULT, "llvm-objdump"])
    readobj   = find_tool([READOBJ_DEFAULT, "llvm-readobj"])

    c_srcs = sorted(kernels_dir.glob("*.c"))
    if not c_srcs:
        sys.stderr.write(f"[ERROR] No C kernel sources found in {kernels_dir}\n")
        return 1

    asm_srcs = sorted(kernels_dir.glob("*.s"))
    objs: list[Path] = []

    wave64_c_names = {"kng_rdna4_walk.c"}
    wave64_s_names = {"kng_rdna4_field.s"}
    has_inline_w64_h = (kernels_dir / "kng_rdna4_field_inline_w64.h").is_file()

    with tempfile.TemporaryDirectory(prefix="kng_hip_hsaco_") as tmpdir:
        tmp = Path(tmpdir)

        if len(c_srcs) == 1:
            c_src = c_srcs[0]
            c_obj = tmp / f"{c_src.stem}.o"
            c_cmd = [
                clang,
                "-target", TARGET_TRIPLE,
                f"-mcpu={MCPU}",
                f"-mcode-object-version={COV}",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{include_dir}",
                f"-I{kernels_dir}",
            ]
            if c_src.name in wave64_c_names:
                c_cmd.append("-mwavefrontsize64")
                if has_inline_w64_h:
                    c_cmd.append("-DKNG_HAVE_INLINE_W64_H")
            c_cmd.extend(["-c", str(c_src), "-o", str(c_obj)])
            c_res = run_cmd(c_cmd, f"clang amdgcn compile {c_src.name}")
            if c_res.stderr.strip():
                sys.stderr.write(c_res.stderr)
            objs.append(c_obj)
            print(f"[ok] Compiled {c_src.name} -> {c_obj.name}")
        else:
            bcs: list[Path] = []
            for c_src in c_srcs:
                bc_path = tmp / f"{c_src.stem}.bc"
                c_cmd = [
                    clang,
                    "-target", TARGET_TRIPLE,
                    f"-mcpu={MCPU}",
                    f"-mcode-object-version={COV}",
                    "-O3",
                    "-emit-llvm",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{include_dir}",
                    f"-I{kernels_dir}",
                ]
                is_w64 = c_src.name in wave64_c_names
                if is_w64:
                    c_cmd.append("-mwavefrontsize64")
                    if has_inline_w64_h:
                        c_cmd.append("-DKNG_HAVE_INLINE_W64_H")
                c_cmd.extend(["-c", str(c_src), "-o", str(bc_path)])
                c_res = run_cmd(c_cmd, f"clang amdgcn bitcode {c_src.name}")
                if c_res.stderr.strip():
                    sys.stderr.write(c_res.stderr)
                bcs.append(bc_path)
                wtag = "Wave64" if is_w64 else "Wave32"
                print(f"[ok] Compiled {c_src.name} ({wtag}) -> {bc_path.name}")

            merged_bc = tmp / "kng_hip_all.bc"
            run_cmd([llvm_link, *[str(b) for b in bcs], "-o", str(merged_bc)], "llvm-link bitcode merge")
            merged_obj = tmp / "kng_hip_all.o"
            run_cmd(
                [
                    clang,
                    "-target", TARGET_TRIPLE,
                    f"-mcpu={MCPU}",
                    f"-mcode-object-version={COV}",
                    "-O3",
                    "-nogpulib",
                    "-c", str(merged_bc),
                    "-o", str(merged_obj),
                ],
                "clang amdgcn codegen merged bitcode",
            )
            objs.append(merged_obj)
            print(f"[ok] Merged & compiled {len(bcs)} C TUs -> {merged_obj.name} (single NT_AMDGPU_METADATA note)")

        for s_path in asm_srcs:
            s_obj = tmp / f"{s_path.stem}.o"
            is_w64_s = s_path.name in wave64_s_names
            s_cmd = [
                llvm_mc,
                f"-triple={TARGET_TRIPLE}",
                f"-mcpu={MCPU}",
                f"--amdhsa-code-object-version={COV}",
            ]
            if is_w64_s:
                s_cmd.append("-mattr=+wavefrontsize64")
            s_cmd.extend(["-filetype=obj", str(s_path), "-o", str(s_obj)])
            run_cmd(s_cmd, f"llvm-mc {s_path.name}")
            objs.append(s_obj)
            wtag = "Wave64" if is_w64_s else "Wave32"
            print(f"[ok] Assembled {s_path.name} ({wtag}) -> {s_obj.name}")

        hsaco_path = tmp / "kng_hip_gfx1201.hsaco"
        link_cmd = [ld_lld, "-shared", *[str(o) for o in objs], "-o", str(hsaco_path)]
        run_cmd(link_cmd, "ld.lld HSACO link")

        hsaco_bytes = hsaco_path.read_bytes()
        if len(hsaco_bytes) < 64 or hsaco_bytes[:4] != b"\x7fELF":
            sys.stderr.write("[ERROR] Linked HSACO does not have valid ELF header.\n")
            return 1
        print(f"[ok] Linked {MCPU} COV{COV} HSACO ({len(hsaco_bytes)} bytes)")

        dis_res = run_cmd([objdump, "-d", f"--mcpu={MCPU}", str(hsaco_path)], "llvm-objdump")
        ASM_DUMP_PATH.write_text(dis_res.stdout, encoding="utf-8")
        print(f"[ok] Saved disassembly to {ASM_DUMP_PATH}")

        isa_stats = analyze_disassembly(dis_res.stdout)
        notes_res = run_cmd([readobj, "--notes", str(hsaco_path)], "llvm-readobj --notes")
        note_count, kernels = parse_amdhsa_notes(notes_res.stdout)
        if note_count != 1:
            sys.stderr.write(
                f"[ERROR] Expected exactly 1 NT_AMDGPU_METADATA note for ROCm CLR compatibility, found {note_count}.\n"
            )
            return 1

        print("\n=== AMDHSA Kernel Resource & ISA Report (gfx1201, COV5) ===")
        for k in kernels:
            name = k.get("name", "<unknown>")
            vgpr = k.get("vgpr_count", "?")
            vgpr_spill = k.get("vgpr_spill_count", "?")
            sgpr = k.get("sgpr_count", "?")
            sgpr_spill = k.get("sgpr_spill_count", "?")
            lds = k.get("group_segment_fixed_size", "?")
            priv = k.get("private_segment_fixed_size", "?")
            max_wg = k.get("max_flat_workgroup_size", "?")
            wave = k.get("wavefront_size", "?")
            st = isa_stats.get(name, {})
            print(
                f"  {name:26s} | vgpr={vgpr:>3s} (sp={vgpr_spill}) | sgpr={sgpr:>3s} (sp={sgpr_spill}) | "
                f"lds={lds:>5s} B | scratch={priv:>3s} B | wg={max_wg:>3s} w={wave} | "
                f"code={st.get('bytes', 0):>5d} B ({st.get('insns', 0):>4d} insns) | "
                f"wait_alu={st.get('wait_alu', 0):>4d} s_or={st.get('s_or', 0):>3d} "
                f"swappc={st.get('swappc', 0):>2d} HT={st.get('th_ht', 0):>2d} "
                f"LU={st.get('th_lu', 0):>2d} NT={st.get('th_nt', 0):>2d}"
            )

        helper_names = [
            "kng_rdna4_fe_mul_k1",
            "kng_rdna4_fe_sqr_k1",
            "kng_rdna4_fe_mul_comba",
            "kng_rdna4_fe_sqr_comba",
            "fe_inv_safegcd30_w64",
            "fe_inv_safegcd30_asm",
            "emit_dp_record_cold",
            "wh_step_rare_cold",
        ]
        present_helpers = [n for n in helper_names if n in isa_stats]
        if present_helpers:
            print("\n=== Device Subroutines & Cold Helpers ===")
            for name in present_helpers:
                st = isa_stats[name]
                print(
                    f"  {name:26s} | code={st['bytes']:>5d} B ({st['insns']:>4d} insns) | "
                    f"wait_alu={st['wait_alu']:>4d} s_or={st['s_or']:>3d} "
                    f"HT={st['th_ht']:>2d} LU={st['th_lu']:>2d} NT={st['th_nt']:>2d}"
                )
        print("")

    header_lines = [
        "/* AUTO-GENERATED by scripts/build_hip_hsaco.py — DO NOT EDIT BY HAND. */",
        "#ifndef KNG_HIP_HSACO_EMBEDDED_H",
        "#define KNG_HIP_HSACO_EMBEDDED_H",
        "",
        "#include <stdint.h>",
        "",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#  define KNG_HIP_HSACO_MAYBE_UNUSED __attribute__((unused))",
        "#else",
        "#  define KNG_HIP_HSACO_MAYBE_UNUSED",
        "#endif",
        "",
        f"/* Target: {TARGET_TRIPLE}, mcpu={MCPU}, COV={COV} ({len(hsaco_bytes)} bytes) */",
        format_c_byte_array("KNG_HIP_HSACO_GFX1201", hsaco_bytes),
        "",
        "#endif /* KNG_HIP_HSACO_EMBEDDED_H */",
        "",
    ]
    out_header.write_text("\n".join(header_lines), encoding="utf-8")
    print(f"[ok] Wrote {out_header}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
