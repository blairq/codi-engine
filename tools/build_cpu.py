#!/usr/bin/env python3
"""Compila build-cpu/libcodi_cpu.so con g++ -std=c++20 -O3 (soporta targets native/avx512/avx2/scalar)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = ROOT / "build-cpu"

TARGET_FLAGS: dict[str, list[str]] = {
    "native": ["-march=native", "-mtune=native"],
    "avx512": ["-march=znver4", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq", "-mfma", "-mf16c"],
    "avx2": ["-march=x86-64-v3", "-mavx2", "-mfma", "-mf16c"],
    "scalar": ["-mno-avx", "-mno-avx2", "-mno-avx512f"],
}


def compile_library(out_dir: Path, target: str = "native", verbose: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_name = "libcodi_cpu.so" if target == "native" else f"libcodi_cpu_{target}.so"
    out_lib = out_dir / lib_name
    arch_flags = TARGET_FLAGS[target]

    cmd = [
        "g++",
        "-std=c++20",
        "-O3",
        *arch_flags,
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-missing-field-initializers",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
        str(ROOT / "src" / "bacodi_mmap.cpp"),
        str(ROOT / "src" / "engine_cpu.cpp"),
        "-lpthread",
        "-o",
        str(out_lib),
    ]
    if verbose:
        print(" ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout:
        sys.stdout.write(res.stdout)
    if res.stderr:
        sys.stderr.write(res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"g++ failed for target={target} (rc={res.returncode})")
    print(
        f"@@TP hecho=1 total=1 unidad=libs detalle=\"Built {out_lib.name} target={target} ({out_lib.stat().st_size} B)\"",
        flush=True,
    )
    return out_lib


def main() -> int:
    ap = argparse.ArgumentParser(description="Build CPU backend libcodi_cpu.so")
    ap.add_argument(
        "--target",
        choices=list(TARGET_FLAGS.keys()),
        default="native",
        help="ISA target: native (AVX-512 on Zen 4), avx512, avx2 (portable Zen 2 / x86-64-v3), or scalar",
    )
    ap.add_argument("--all-targets", action="store_true", help="Also build portable avx2 and scalar libraries")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.all_targets:
        targets = ["native", "avx2", "scalar"]
        print("@@TP pasos=build", flush=True)
        print("@@TP fase=build tope=120 detalle=\"Compilando libcodi_cpu (native, avx2, scalar)\"", flush=True)
        for i, tgt in enumerate(targets, 1):
            lib = compile_library(args.out_dir, target=tgt, verbose=args.verbose)
            print(f"@@TP hecho={i} total={len(targets)} unidad=libs detalle=\"{lib.name} OK\"", flush=True)
        print(f"@@TP resultado=\"ok {args.out_dir}\"", flush=True)
        return 0

    print("@@TP pasos=cpp", flush=True)
    print(f"@@TP fase=cpp tope=120 detalle=\"Compilando build-cpu/libcodi_cpu.so target={args.target}\"", flush=True)
    out_lib = compile_library(args.out_dir, target=args.target, verbose=args.verbose)
    print(f"@@TP resultado=\"ok {out_lib}\"", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
