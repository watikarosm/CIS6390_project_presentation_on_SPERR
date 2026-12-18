from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sperr_ui.models import ChunkRecord, RunManifest


class RawFilesPurgedError(Exception):
    """Raised when pixel-exact .raw chunk files have been purged or are missing."""


_COLORMAP_MAP = {
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "turbo": cv2.COLORMAP_TURBO,
}


def _find_chunk_for_frame(manifest: RunManifest, frame_index: int) -> tuple[ChunkRecord, int]:
    """Locate the decompressed chunk containing global 0-based `frame_index` (relative to run start)."""
    if frame_index < 0:
        raise IndexError(f"frame_index must be >= 0, got {frame_index}")

    cursor = 0
    for rec in manifest.chunks:
        if cursor <= frame_index < cursor + rec.frame_count:
            return rec, frame_index - cursor
        cursor += rec.frame_count

    raise IndexError(f"frame_index {frame_index} out of range (total frames: {cursor})")


def _read_single_channel_frame(raw_path: Path, local_idx: int, height: int, width: int) -> np.ndarray:
    if not raw_path.is_file():
        raise RawFilesPurgedError(f"RAW chunk file missing or purged: {raw_path}")
    frame_bytes = height * width * 4
    offset = local_idx * frame_bytes
    with raw_path.open("rb") as f:
        f.seek(offset)
        buf = f.read(frame_bytes)
    if len(buf) < frame_bytes:
        raise RawFilesPurgedError(f"Truncated RAW chunk file: {raw_path}")
    return np.frombuffer(buf, dtype=np.float32).reshape(height, width).copy()


def load_frame_pair(
    run_dir: Path,
    manifest: RunManifest,
    frame_index: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Load `(orig, decomp, ref_min, ref_max)` float32 arrays for `frame_index`.

    Grayscale returns `(H, W)` arrays; RGB returns `(H, W, 3)` arrays in R, G, B order.
    """
    run_dir = Path(run_dir)
    if manifest.raw_purged:
        raise RawFilesPurgedError("Temporary .raw files have been purged for this run.")

    rec, local_idx = _find_chunk_for_frame(manifest, frame_index)
    if not rec.decompressed:
        raise RawFilesPurgedError(
            f"Chunk {rec.chunk_index} was not decompressed (decompress_scope='first'). Rehydrate to inspect."
        )

    is_rgb = manifest.config.color_mode == "rgb" and set(rec.channels) >= {"R", "G", "B"}
    if is_rgb:
        orig_chs = []
        decomp_chs = []
        for ch in ("R", "G", "B"):
            orig_rel = rec.orig_raw_files.get(ch)
            decomp_rel = rec.decomp_raw_files.get(ch)
            if not orig_rel or not decomp_rel:
                raise RawFilesPurgedError(f"Missing RAW files for channel {ch} in chunk {rec.chunk_index}")
            orig_chs.append(_read_single_channel_frame(run_dir / orig_rel, local_idx, rec.height, rec.width))
            decomp_chs.append(_read_single_channel_frame(run_dir / decomp_rel, local_idx, rec.height, rec.width))
        orig = np.stack(orig_chs, axis=-1)
        decomp = np.stack(decomp_chs, axis=-1)
        ref_min = min(rec.ref_min.get(ch, float(orig.min())) for ch in ("R", "G", "B"))
        ref_max = max(rec.ref_max.get(ch, float(orig.max())) for ch in ("R", "G", "B"))
        return orig, decomp, float(ref_min), float(ref_max)

    ch = rec.channels[0]
    orig_rel = rec.orig_raw_files.get(ch)
    decomp_rel = rec.decomp_raw_files.get(ch)
    if not orig_rel or not decomp_rel:
        raise RawFilesPurgedError(f"Missing RAW files for chunk {rec.chunk_index}")
    orig = _read_single_channel_frame(run_dir / orig_rel, local_idx, rec.height, rec.width)
    decomp = _read_single_channel_frame(run_dir / decomp_rel, local_idx, rec.height, rec.width)
    ref_min = rec.ref_min.get(ch, float(orig.min()))
    ref_max = rec.ref_max.get(ch, float(orig.max()))
    return orig, decomp, float(ref_min), float(ref_max)


def _scale_to_uint8(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = float(hi) - float(lo)
    if not np.isfinite(span) or span <= 1e-12:
        val = 128 if float(lo) != 0.0 else 0
        return np.full(arr.shape, val, dtype=np.uint8)
    scaled = (arr.astype(np.float32, copy=False) - np.float32(lo)) / np.float32(span) * np.float32(255.0)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _resolve_display_window(
    orig: np.ndarray,
    ref_min: float,
    ref_max: float,
    stretch: str,
    vmin: float | None,
    vmax: float | None,
) -> tuple[float, float]:
    st = (stretch or "minmax").lower()
    if st == "manual" and vmin is not None and vmax is not None:
        return float(vmin), float(vmax)
    if st == "p2_98":
        lo = float(np.percentile(orig, 2.0))
        hi = float(np.percentile(orig, 98.0))
        if hi - lo > 1e-12:
            return lo, hi
    return float(ref_min), float(ref_max)


def render_frame_png(
    run_dir: Path,
    manifest: RunManifest,
    frame_index: int,
    view: str = "orig",
    stretch: str = "minmax",
    colormap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
) -> bytes:
    orig, decomp, ref_min, ref_max = load_frame_pair(run_dir, manifest, frame_index)
    v = (view or "orig").lower()
    cmap_key = (colormap or "gray").lower()

    if v == "heatmap":
        abs_err = np.abs(orig - decomp)
        if abs_err.ndim == 3:
            abs_err = np.max(abs_err, axis=-1)
        max_err = float(abs_err.max()) if abs_err.size > 0 else 0.0
        if max_err <= 1e-12:
            u8 = np.zeros(abs_err.shape, dtype=np.uint8)
        else:
            u8 = np.clip((abs_err / np.float32(max_err)) * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
        cv_cmap = _COLORMAP_MAP.get(cmap_key, cv2.COLORMAP_INFERNO)
        img_out = cv2.applyColorMap(u8, cv_cmap)
    else:
        target = orig if v == "orig" else decomp
        lo, hi = _resolve_display_window(orig, ref_min, ref_max, stretch, vmin, vmax)
        u8 = _scale_to_uint8(target, lo, hi)
        if u8.ndim == 3:
            # Convert RGB -> BGR for OpenCV PNG encoder
            img_out = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
        elif cmap_key in _COLORMAP_MAP:
            img_out = cv2.applyColorMap(u8, _COLORMAP_MAP[cmap_key])
        else:
            img_out = u8

    ok, encoded = cv2.imencode(".png", img_out)
    if not ok:
        raise RuntimeError("Failed to encode PNG frame.")
    return bytes(encoded.tobytes())


def read_pixel_values(
    run_dir: Path,
    manifest: RunManifest,
    frame_index: int,
    x: int,
    y: int,
) -> dict[str, Any]:
    orig, decomp, _, _ = load_frame_pair(run_dir, manifest, frame_index)
    height, width = orig.shape[:2]
    px = max(0, min(int(x), width - 1))
    py = max(0, min(int(y), height - 1))

    channels_out: dict[str, dict[str, float]] = {}
    if orig.ndim == 3:
        for idx, ch in enumerate(("R", "G", "B")):
            ov = float(orig[py, px, idx])
            dv = float(decomp[py, px, idx])
            channels_out[ch] = {
                "orig": ov,
                "recon": dv,
                "abs_err": abs(ov - dv),
            }
    else:
        ov = float(orig[py, px])
        dv = float(decomp[py, px])
        channels_out["gray"] = {
            "orig": ov,
            "recon": dv,
            "abs_err": abs(ov - dv),
        }

    return {
        "frame_index": frame_index,
        "x": px,
        "y": py,
        "width": width,
        "height": height,
        "channels": channels_out,
    }