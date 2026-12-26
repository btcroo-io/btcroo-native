#!/usr/bin/env python3
"""Compile BTCroo Vulkan GLSL 450 compute shaders to SPIR-V 1.3 (Vulkan 1.1),
validate with spirv-val, and generate include/vulkan_spv_embedded.h.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SHADERS = [
    ("kng_vk_mark_dead.comp",  "KNG_VK_SPV_MARK_DEAD"),
    ("kng_vk_spawn.comp",      "KNG_VK_SPV_SPAWN"),
    ("kng_vk_walk.comp",       "KNG_VK_SPV_WALK"),
    ("kng_vk_walk_i64.comp",   "KNG_VK_SPV_WALK_I64"),
    ("kng_vk_prefix_i64.comp", "KNG_VK_SPV_PREFIX_I64"),
    ("kng_vk_inv_i64.comp",    "KNG_VK_SPV_INV_I64"),
    ("kng_vk_step_i64.comp",   "KNG_VK_SPV_STEP_I64"),
]


def find_tool(candidates: list[str]) -> str | None:
    for cand in candidates:
        if os.path.isabs(cand):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


def compile_shader(
    compiler_kind: str,
    compiler_path: str,
    src_path: Path,
    shaders_dir: Path,
    spv_path: Path,
) -> None:
    if compiler_kind == "glslangValidator":
        cmd = [
            compiler_path,
            "-V",
            "--target-env", "vulkan1.1",
            f"-I{shaders_dir}",
            "-o", str(spv_path),
            str(src_path),
        ]
    else:
        cmd = [
            compiler_path,
            "--target-env=vulkan1.1",
            "-O",
            f"-I{shaders_dir}",
            "-o", str(spv_path),
            str(src_path),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"[ERROR] Failed to compile {src_path.name}:\n")
        if res.stdout:
            sys.stderr.write(res.stdout)
        if res.stderr:
            sys.stderr.write(res.stderr)
        sys.exit(res.returncode)

    # Check for any warnings in stdout/stderr (glslangValidator prints just filename on success)
    out_lines = [ln.strip() for ln in (res.stdout + "\n" + res.stderr).splitlines() if ln.strip()]
    for ln in out_lines:
        if ln == str(src_path):
            continue
        if "warning" in ln.lower() or "error" in ln.lower():
            sys.stderr.write(f"[WARN/ERR] {src_path.name}: {ln}\n")
            sys.exit(1)


def optimize_spv(spirv_opt: str, spv_path: Path, opt_path: Path, shader_name: str) -> None:
    cmd = [
        spirv_opt,
        "--target-env=vulkan1.1",
        "--strip-debug",
        "--eliminate-dead-functions",
        "--scalar-replacement=100",
        "--eliminate-local-single-store",
        "--eliminate-local-single-block",
        "--ssa-rewrite",
        "--ccp",
        "--simplify-instructions",
        "--redundancy-elimination",
        "--eliminate-dead-code-aggressive",
        "--eliminate-dead-const",
        "--eliminate-dead-variables",
        str(spv_path),
        "-o", str(opt_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"[ERROR] spirv-opt failed for {shader_name}:\n")
        if res.stdout:
            sys.stderr.write(res.stdout)
        if res.stderr:
            sys.stderr.write(res.stderr)
        sys.exit(res.returncode)


def validate_spv(spirv_val: str, spv_path: Path, shader_name: str) -> None:
    cmd = [spirv_val, "--target-env", "vulkan1.1", str(spv_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"[ERROR] spirv-val failed for {shader_name}:\n")
        if res.stdout:
            sys.stderr.write(res.stdout)
        if res.stderr:
            sys.stderr.write(res.stderr)
        sys.exit(res.returncode)


def read_spv_words(spv_path: Path) -> list[int]:
    data = spv_path.read_bytes()
    if len(data) == 0 or (len(data) % 4) != 0:
        raise ValueError(f"Invalid SPIR-V size {len(data)} for {spv_path}")
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    if words[0] != 0x07230203:
        raise ValueError(f"Invalid SPIR-V magic 0x{words[0]:08x} for {spv_path}")
    return words


def format_c_array(symbol: str, words: list[int]) -> str:
    lines = [
        f"#define {symbol}_WORDS {len(words)}u",
        f"KNG_VK_SPV_MAYBE_UNUSED static const uint32_t {symbol}[{len(words)}] = {{",
    ]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
        comma = "," if (i + 8) < len(words) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_dir = script_dir.parent
    shaders_dir = repo_dir / "shaders"
    out_header = repo_dir / "include" / "vulkan_spv_embedded.h"

    glslang = find_tool(["/opt/homebrew/bin/glslangValidator", "glslangValidator"])
    glslc = find_tool(["/opt/homebrew/bin/glslc", "glslc"])
    if glslang:
        compiler_kind, compiler_path = "glslangValidator", glslang
    elif glslc:
        compiler_kind, compiler_path = "glslc", glslc
    else:
        sys.stderr.write("[ERROR] Neither glslangValidator nor glslc found in PATH.\n")
        return 1

    spirv_val = find_tool(["/opt/homebrew/bin/spirv-val", "spirv-val"])
    if not spirv_val:
        sys.stderr.write("[ERROR] spirv-val not found in PATH.\n")
        return 1

    spirv_opt = find_tool(["/opt/homebrew/bin/spirv-opt", "spirv-opt"])

    compiled: list[tuple[str, str, list[int]]] = []
    with tempfile.TemporaryDirectory(prefix="kng_vk_spv_") as tmpdir:
        tmp_path = Path(tmpdir)
        for filename, symbol in SHADERS:
            src_path = shaders_dir / filename
            if not src_path.is_file():
                sys.stderr.write(f"[ERROR] Missing shader source: {src_path}\n")
                return 1
            raw_spv = tmp_path / f"{src_path.stem}.raw.spv"
            final_spv = tmp_path / f"{src_path.stem}.spv"
            compile_shader(compiler_kind, compiler_path, src_path, shaders_dir, raw_spv)
            validate_spv(spirv_val, raw_spv, f"{filename} (raw)")
            if spirv_opt:
                optimize_spv(spirv_opt, raw_spv, final_spv, filename)
                validate_spv(spirv_val, final_spv, f"{filename} (opt)")
            else:
                final_spv = raw_spv
            words = read_spv_words(final_spv)
            compiled.append((filename, symbol, words))
            print(f"[ok] {filename} -> {len(words)} words ({len(words) * 4} bytes), spirv-val PASS")

    sections = [
        "/* AUTO-GENERATED by scripts/compile_vulkan_shaders.py — DO NOT EDIT BY HAND. */",
        "#ifndef KNG_VULKAN_SPV_EMBEDDED_H",
        "#define KNG_VULKAN_SPV_EMBEDDED_H",
        "",
        "#include <stdint.h>",
        "",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#  define KNG_VK_SPV_MAYBE_UNUSED __attribute__((unused))",
        "#else",
        "#  define KNG_VK_SPV_MAYBE_UNUSED",
        "#endif",
        "",
    ]
    for filename, symbol, words in compiled:
        sections.append(f"/* {filename} ({len(words)} SPIR-V words, {len(words) * 4} bytes) */")
        sections.append(format_c_array(symbol, words))
        sections.append("")
    sections.append("#endif /* KNG_VULKAN_SPV_EMBEDDED_H */")
    sections.append("")

    out_header.write_text("\n".join(sections), encoding="utf-8")
    print(f"[ok] Wrote {out_header}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
