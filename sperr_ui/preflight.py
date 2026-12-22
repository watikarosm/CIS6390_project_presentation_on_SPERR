from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from sperr_ui.models import PreflightReport

if TYPE_CHECKING:
    from sperr_ui.sources import FrameSource


def _infer_effective_bit_depth(
    is_integer: bool,
    signal_min: float,
    signal_max: float,
    header_bit_depth: int,
) -> int:
    if not is_integer or signal_min < 0.0:
        return int(header_bit_depth or 32)
    peak = int(round(signal_max))
    if peak <= 255:
        return 8
    if peak <= 1023:
        return 10
    if peak <= 4095:
        return 12
    if peak <= 16383:
        return 14
    if peak <= 65535:
        return 16
    return 32


def _estimate_frame_noise_std(frame_2d: np.ndarray) -> float:
    """Fast robust 2D noise floor estimator via 3x3 Laplacian MAD."""
    h, w = frame_2d.shape
    if h < 3 or w < 3:
        return 0.0
    f = frame_2d.astype(np.float32, copy=False)
    lap = (
        4.0 * f[1:-1, 1:-1]
        - f[:-2, 1:-1]
        - f[2:, 1:-1]
        - f[1:-1, :-2]
        - f[1:-1, 2:]
    )
    mad = float(np.median(np.abs(lap)))
    # For Gaussian noise sigma, Laplacian(4-neighbor) has std = sqrt(20) * sigma, MAD ~= 0.6745 * std
    return mad / (0.6745 * math.sqrt(20.0))


def run_preflight(src: FrameSource, sample_frames: int = 5) -> PreflightReport:
    meta = src.metadata
    if meta.needs_geometry or meta.frame_count <= 0:
        return PreflightReport(
            frames_sampled=0,
            effective_bit_depth=meta.bit_depth,
            warnings=["Source geometry is required before pre-flight profiling."],
        )

    n_sample = max(1, min(int(sample_frames), meta.frame_count))
    if n_sample == 1:
        indices = [0]
    else:
        indices = sorted({int(round(i * (meta.frame_count - 1) / (n_sample - 1))) for i in range(n_sample)})

    nan_inf_count = 0
    flat_frame_count = 0
    all_integer = True
    mins: list[float] = []
    maxs: list[float] = []
    noise_vals: list[float] = []
    gray_samples: list[np.ndarray] = []

    for idx in indices:
        frame = src.read_preview_frame(idx)
        arr_f = frame.astype(np.float32, copy=False)
        finite_mask = np.isfinite(arr_f)
        bad = int(arr_f.size - int(np.count_nonzero(finite_mask)))
        nan_inf_count += bad

        clean = arr_f[finite_mask] if bad > 0 else arr_f.ravel()
        if clean.size == 0:
            flat_frame_count += 1
            continue

        fmin = float(clean.min())
        fmax = float(clean.max())
        mins.append(fmin)
        maxs.append(fmax)
        if fmax - fmin <= 1e-9:
            flat_frame_count += 1

        if all_integer and not np.issubdtype(frame.dtype, np.integer):
            if not np.all(np.abs(clean - np.rint(clean)) <= 1e-5):
                all_integer = False

        safe_2d = np.where(finite_mask, arr_f, 0.0)
        if safe_2d.ndim == 3:
            if safe_2d.shape[2] >= 3:
                safe_2d = cv2.cvtColor(safe_2d[:, :, :3].astype(np.float32), cv2.COLOR_BGR2GRAY)
            else:
                safe_2d = safe_2d[:, :, 0]
        gray_samples.append(safe_2d)
        noise_vals.append(_estimate_frame_noise_std(safe_2d))

    signal_min = min(mins) if mins else 0.0
    signal_max = max(maxs) if maxs else 0.0
    signal_range = signal_max - signal_min
    est_noise = float(np.median(noise_vals)) if noise_vals else 0.0

    temp_diffs: list[float] = []
    for i in range(1, len(gray_samples)):
        if gray_samples[i].shape == gray_samples[i - 1].shape:
            temp_diffs.append(float(np.mean(np.abs(gray_samples[i] - gray_samples[i - 1]))))
    temporal_diff_mean = float(np.mean(temp_diffs)) if temp_diffs else 0.0

    eff_bits = _infer_effective_bit_depth(all_integer, signal_min, signal_max, meta.bit_depth)

    suggested_exact: float | None = 0.4 if all_integer else None
    if all_integer:
        # Balanced PWE: ~0.5x estimated sensor noise or 0.05% of range, at least 0.4 for integer sensors
        cand = max(est_noise * 0.5, signal_range * 0.0005, 0.4)
        suggested_balanced = round(cand, 4)
    else:
        suggested_balanced = round(max(signal_range * 1e-4, 1e-5), 6) if signal_range > 0 else 1e-4

    warnings: list[str] = []
    if nan_inf_count > 0:
        warnings.append(
            f"Detected {nan_inf_count} NaN/Inf voxel(s) in sampled frames; SPERR compression may fail or distort."
        )
    if flat_frame_count > 0:
        warnings.append(
            f"Detected {flat_frame_count}/{len(indices)} flat/constant frame(s) (min == max) in sample."
        )
    if all_integer and eff_bits < meta.bit_depth:
        warnings.append(
            f"Header reports {meta.bit_depth}-bit, but sampled values fit in {eff_bits}-bit (max={signal_max:.0f})."
        )

    return PreflightReport(
        frames_sampled=len(indices),
        has_nan_or_inf=nan_inf_count > 0,
        nan_inf_count=nan_inf_count,
        flat_frame_count=flat_frame_count,
        is_integer_valued=all_integer,
        effective_bit_depth=eff_bits,
        signal_min=signal_min,
        signal_max=signal_max,
        signal_range=signal_range,
        estimated_noise_std=round(est_noise, 4),
        temporal_diff_mean=round(temporal_diff_mean, 4),
        suggested_pwe_exact_int=suggested_exact,
        suggested_pwe_balanced=suggested_balanced,
        warnings=warnings,
    )