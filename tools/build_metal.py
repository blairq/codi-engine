#!/usr/bin/env python3
"""Compila los shaders Metal (.metal -> .air -> .metallib) y build-metal/libcodi_metal.dylib en macOS."""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METAL_SRC = ROOT / "kernels" / "metal" / "codi_kernels.metal"
DEFAULT_BUILD_DIR = ROOT / "build-metal"


def _run(cmd: list[str], verbose: bool = False) -> None:
    if verbose:
        print(" ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout:
        sys.stdout.write(res.stdout)
    if res.stderr:
        sys.stderr.write(res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")


def compile_metallib(out_dir: Path, verbose: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    air_path = out_dir / "codi_kernels.air"
    lib_path = out_dir / "codi_kernels.metallib"

    if not METAL_SRC.exists():
        raise FileNotFoundError(f"Missing Metal kernel source: {METAL_SRC}")

    _run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-std=metal3.0",
            "-c",
            str(METAL_SRC),
            "-o",
            str(air_path),
        ],
        verbose=verbose,
    )
    print(
        f'@@TP hecho=1 total=2 unidad=pasos detalle="Compilado {air_path.name} ({air_path.stat().st_size} B)"',
        flush=True,
    )

    _run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metallib",
            str(air_path),
            "-o",
            str(lib_path),
        ],
        verbose=verbose,
    )
    print(
        f'@@TP hecho=2 total=2 unidad=pasos detalle="Empaquetado {lib_path.name} ({lib_path.stat().st_size} B)"',
        flush=True,
    )
    return lib_path


def compile_dylib(out_dir: Path, verbose: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_lib = out_dir / "libcodi_metal.dylib"
    mmap_obj = out_dir / "bacodi_mmap.o"
    metal_obj = out_dir / "engine_metal.o"

    common_flags = [
        "-O3",
        "-std=c++20",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-missing-field-initializers",
        "-Wno-deprecated-declarations",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
    ]

    _run(
        [
            "clang++",
            *common_flags,
            "-c",
            str(ROOT / "src" / "bacodi_mmap.cpp"),
            "-o",
            str(mmap_obj),
        ],
        verbose=verbose,
    )
    print('@@TP hecho=1 total=3 unidad=objetos detalle="bacodi_mmap.o listo"', flush=True)

    _run(
        [
            "clang++",
            *common_flags,
            "-fobjc-arc",
            "-c",
            str(ROOT / "src" / "engine_metal.mm"),
            "-o",
            str(metal_obj),
        ],
        verbose=verbose,
    )
    print('@@TP hecho=2 total=3 unidad=objetos detalle="engine_metal.o listo"', flush=True)

    _run(
        [
            "clang++",
            "-shared",
            "-fobjc-arc",
            str(mmap_obj),
            str(metal_obj),
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-Wl,-install_name,@rpath/libcodi_metal.dylib",
            "-o",
            str(out_lib),
        ],
        verbose=verbose,
    )
    print(
        f'@@TP hecho=3 total=3 unidad=objetos detalle="Enlazado {out_lib.name} ({out_lib.stat().st_size} B)"',
        flush=True,
    )
    return out_lib


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Apple Silicon Metal shaders and libcodi_metal.dylib")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--shaders-only", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_BUILD_DIR)
    args = ap.parse_args()

    if platform.system() != "Darwin":
        print(
            f"ERROR: tools/build_metal.py requiere macOS (Darwin) con Xcode Command Line Tools; "
            f"host actual = {platform.system()}",
            file=sys.stderr,
        )
        return 2

    if args.shaders_only:
        compile_metallib(args.out_dir, verbose=args.verbose)
        return 0

    print("@@TP pasos=shaders,dylib", flush=True)
    print('@@TP fase=shaders tope=120 detalle="Compilando codi_kernels.metal -> codi_kernels.metallib"', flush=True)
    try:
        compile_metallib(args.out_dir, verbose=args.verbose)
    except RuntimeError as e:
        print(
            f"[AVISO] No se pudo compilar .metallib AOT ({e}). "
            f"Continuando con libcodi_metal.dylib (usará compilación JIT runtime desde {METAL_SRC.name}).",
            file=sys.stderr,
            flush=True,
        )
        print('@@TP hecho=2 total=2 unidad=pasos detalle="Fallback JIT (sin .metallib AOT)"', flush=True)

    print('@@TP fase=dylib tope=120 detalle="Compilando build-metal/libcodi_metal.dylib (-O3 -fobjc-arc)"', flush=True)
    out_lib = compile_dylib(args.out_dir, verbose=args.verbose)
    print(f'@@TP resultado="ok {out_lib}"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
