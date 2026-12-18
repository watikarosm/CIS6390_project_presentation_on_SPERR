#!/usr/bin/env python3
"""Clone and build upstream NCAR/SPERR (sperr3d) into <repo_root>/build/sperr."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SPERR_REPO_URL = "https://github.com/NCAR/SPERR.git"


def _run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, text=True)


def _find_built_binary(build_dir: Path) -> Path | None:
    candidates = [
        build_dir / "bin" / "sperr3d",
        build_dir / "bin" / "sperr3d.exe",
        build_dir / "bin" / "Release" / "sperr3d.exe",
        build_dir / "utilities" / "sperr3d",
        build_dir / "utilities" / "Release" / "sperr3d.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def build_sperr(repo_root: Path, openmp: bool = True) -> Path:
    repo_root = Path(repo_root).resolve()
    build_root = repo_root / "build"
    src_dir = build_root / "sperr_src"
    build_dir = build_root / "sperr"
    build_root.mkdir(parents=True, exist_ok=True)

    existing = _find_built_binary(build_dir)
    if existing is not None:
        print(f"Found existing sperr3d at {existing}", flush=True)
        return existing

    if not (src_dir / "CMakeLists.txt").is_file():
        _run(["git", "clone", "--depth", "1", SPERR_REPO_URL, str(src_dir)])

    build_dir.mkdir(parents=True, exist_ok=True)

    def _configure(use_omp: bool) -> subprocess.CompletedProcess[str]:
        return _run(
            [
                "cmake",
                "-S",
                str(src_dir),
                "-B",
                str(build_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                f"-DUSE_OMP={'ON' if use_omp else 'OFF'}",
            ],
            check=False,
        )

    res = _configure(openmp)
    if res.returncode != 0 and openmp:
        print("OpenMP CMake configuration failed; retrying with -DUSE_OMP=OFF", flush=True)
        res = _configure(False)
    if res.returncode != 0:
        raise RuntimeError(f"CMake configure failed with exit code {res.returncode}")

    jobs = str(max(1, min(os.cpu_count() or 4, 16)))
    _run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "sperr3d",
            "-j",
            jobs,
        ]
    )

    binary = _find_built_binary(build_dir)
    if binary is None:
        raise FileNotFoundError(f"sperr3d binary not found under {build_dir}")

    # Quick smoke check: running sperr3d --help should execute without OS/loader error.
    probe = subprocess.run([str(binary), "--help"], capture_output=True, text=True)
    if probe.returncode not in (0, 1):
        raise RuntimeError(f"sperr3d smoke check failed (rc={probe.returncode}): {probe.stderr}")

    print(f"Built sperr3d successfully: {binary}", flush=True)
    return binary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NCAR/SPERR sperr3d locally.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    parser.add_argument("--no-openmp", action="store_true", help="Disable OpenMP.")
    args = parser.parse_args()
    build_sperr(args.repo_root, openmp=not args.no_openmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())