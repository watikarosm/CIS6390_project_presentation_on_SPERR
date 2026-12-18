from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    elapsed_sec: float


def probe_sperr3d_version(sperr3d: Path) -> str:
    try:
        res = subprocess.run(
            [str(sperr3d), "--help"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (res.stdout or res.stderr or "").strip()
        for line in out.splitlines():
            clean = line.strip()
            if clean and not clean.lower().startswith("the following argument"):
                return clean[:120]
        return "sperr3d"
    except Exception:
        return "sperr3d"


def _run_subprocess(cmd: list[str], env: dict[str, str] | None = None, input_bytes: bytes | None = None) -> CommandResult:
    t0 = time.perf_counter()
    if input_bytes is not None:
        proc = subprocess.run(cmd, input=input_bytes, capture_output=True, env=env)
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    elapsed = time.perf_counter() - t0
    return CommandResult(
        command=cmd,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        elapsed_sec=elapsed,
    )


def compress_volume(
    sperr3d: Path,
    raw_path: Path,
    stream_path: Path,
    shape_nhw: tuple[int, int, int],
    mode: str,
    value: float,
    omp_threads: int = 1,
) -> CommandResult:
    n_frames, height, width = (int(shape_nhw[0]), int(shape_nhw[1]), int(shape_nhw[2]))
    mode_flag_map = {
        "pwe": "--pwe",
        "psnr": "--psnr",
        "bpp": "--bpp",
    }
    mode_key = mode.lower()
    if mode_key not in mode_flag_map:
        raise ValueError(f"Unsupported SPERR mode: {mode!r}")

    stream_path.parent.mkdir(parents=True, exist_ok=True)
    # In C-order (N, H, W), W is fastest (X), H is middle (Y), N is slowest (Z).
    cmd = [
        str(sperr3d),
        "-c",
        "--ftype",
        "32",
        "--dims",
        str(width),
        str(height),
        str(n_frames),
        mode_flag_map[mode_key],
        str(value),
        "--bitstream",
        str(stream_path),
        str(raw_path),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, int(omp_threads)))
    return _run_subprocess(cmd, env=env)


def decompress_volume(
    sperr3d: Path,
    stream_path: Path,
    out_raw_path: Path,
    omp_threads: int = 1,
) -> CommandResult:
    out_raw_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(sperr3d),
        "-d",
        "--decomp_f",
        str(out_raw_path),
        str(stream_path),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, int(omp_threads)))
    return _run_subprocess(cmd, env=env)


def anchor_normalize_to_uint8(vol: np.ndarray, ref_min: float, ref_max: float) -> np.ndarray:
    arr = vol.astype(np.float32, copy=False)
    span = float(ref_max) - float(ref_min)
    if not np.isfinite(span) or span <= 1e-12:
        # Constant / flat-field volume: map to mid-gray if non-zero, else 0
        val = 128 if float(ref_min) != 0.0 else 0
        return np.full(arr.shape, val, dtype=np.uint8)
    scaled = (arr - np.float32(ref_min)) / np.float32(span) * np.float32(255.0)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def encode_mp4_from_frames(
    ffmpeg: Path,
    frames_uint8: np.ndarray,
    fps: float,
    out_mp4: Path,
    is_rgb: bool = False,
) -> CommandResult:
    arr = np.ascontiguousarray(frames_uint8, dtype=np.uint8)
    if is_rgb:
        if arr.ndim != 4 or arr.shape[3] != 3:
            raise ValueError(f"Expected RGB frames shape (N, H, W, 3), got {arr.shape}")
        _, height, width, _ = arr.shape
        pix_fmt = "rgb24"
    else:
        if arr.ndim != 3:
            raise ValueError(f"Expected grayscale frames shape (N, H, W), got {arr.shape}")
        _, height, width = arr.shape
        pix_fmt = "gray"

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = float(fps) if (fps and fps > 0) else 30.0
    vf_args: list[str] = []
    if (width % 2 != 0) or (height % 2 != 0):
        vf_args = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]

    cmd = [
        str(ffmpeg),
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        pix_fmt,
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{safe_fps:.4f}",
        "-i",
        "pipe:0",
        *vf_args,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = _run_subprocess(cmd, input_bytes=arr.tobytes())
    if res.returncode != 0:
        # Fallback to mpeg4 if libx264 is unavailable on host ffmpeg
        fallback_cmd = [
            str(ffmpeg),
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            pix_fmt,
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{safe_fps:.4f}",
            "-i",
            "pipe:0",
            *vf_args,
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        res = _run_subprocess(fallback_cmd, input_bytes=arr.tobytes())
    return res