from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import cv2
import numpy as np

from sperr_ui.models import ChunkMetrics, RawMetricsSummary, VideoMetricsSummary


def _compute_psnr(data_range: float, rmse: float) -> tuple[float | None, str]:
    if rmse == 0.0:
        return None, "inf"
    if data_range <= 0.0:
        return None, "n/a"
    psnr = 20.0 * math.log10(data_range / rmse)
    if not math.isfinite(psnr):
        return None, "inf"
    return float(psnr), f"{psnr:.4f} dB"


def compute_chunk_metrics(
    orig: np.ndarray,
    decomp: np.ndarray,
    raw_size: int,
    stream_size: int,
    pwe_bound: float | None = None,
    chunk_index: int = 0,
    channel: str = "gray",
) -> ChunkMetrics:
    orig_f = orig.astype(np.float64, copy=False)
    decomp_f = decomp.astype(np.float64, copy=False)
    err = orig_f - decomp_f
    abs_err = np.abs(err)

    mae = float(abs_err.mean()) if abs_err.size > 0 else 0.0
    mse = float(np.mean(err * err)) if err.size > 0 else 0.0
    rmse = math.sqrt(mse)
    maxae = float(abs_err.max()) if abs_err.size > 0 else 0.0

    data_min = float(orig_f.min()) if orig_f.size > 0 else 0.0
    data_max = float(orig_f.max()) if orig_f.size > 0 else 0.0
    data_range = data_max - data_min

    psnr_db, psnr_display = _compute_psnr(data_range, rmse)

    safe_stream = max(1, int(stream_size))
    safe_raw = max(1, int(raw_size))
    compression_ratio = float(raw_size) / float(safe_stream)
    size_reduction_pct = (1.0 - (float(stream_size) / float(safe_raw))) * 100.0

    pwe_passed: bool | None = None
    if pwe_bound is not None:
        scale_mag = max(abs(data_min), abs(data_max), 1.0)
        f32_ulp = float(np.spacing(np.float32(scale_mag)))
        pwe_passed = bool(maxae <= pwe_bound * 1.0001 + f32_ulp)

    frame_count = int(orig.shape[0]) if orig.ndim >= 3 else 1

    return ChunkMetrics(
        chunk_index=chunk_index,
        channel=channel,
        frame_count=frame_count,
        raw_size=int(raw_size),
        stream_size=int(stream_size),
        compression_ratio=compression_ratio,
        size_reduction_pct=size_reduction_pct,
        mae=mae,
        mse=mse,
        rmse=rmse,
        maxae=maxae,
        data_min=data_min,
        data_max=data_max,
        data_range=data_range,
        psnr_db=psnr_db,
        psnr_display=psnr_display,
        pwe_bound=pwe_bound,
        pwe_passed=pwe_passed,
    )


def aggregate_raw_metrics(
    chunks: list[ChunkMetrics],
    source_file_size: int,
    pwe_bound: float | None = None,
) -> RawMetricsSummary:
    if not chunks:
        return RawMetricsSummary(
            source_file_size=int(source_file_size),
            total_raw_size=0,
            total_stream_size=0,
            compression_ratio=1.0,
            size_reduction_pct=0.0,
            vs_source_ratio=None,
            vs_source_reduction_pct=None,
            mae=0.0,
            mse=0.0,
            rmse=0.0,
            maxae=0.0,
            data_min=0.0,
            data_max=0.0,
            data_range=0.0,
            psnr_db=None,
            psnr_display="n/a",
            pwe_bound=pwe_bound,
            pwe_passed=None,
        )

    total_raw = sum(c.raw_size for c in chunks)
    total_stream = sum(c.stream_size for c in chunks)
    safe_stream = max(1, total_stream)
    safe_raw = max(1, total_raw)

    compression_ratio = float(total_raw) / float(safe_stream)
    size_reduction_pct = (1.0 - (float(total_stream) / float(safe_raw))) * 100.0

    vs_source_ratio: float | None = None
    vs_source_reduction_pct: float | None = None
    if source_file_size > 0 and total_stream > 0:
        vs_source_ratio = float(source_file_size) / float(total_stream)
        vs_source_reduction_pct = (1.0 - (float(total_stream) / float(source_file_size))) * 100.0

    # Weight MAE/MSE by raw_size (proportional to voxel count)
    weights = [max(1, c.raw_size) for c in chunks]
    total_weight = float(sum(weights))
    mae = sum(c.mae * w for c, w in zip(chunks, weights)) / total_weight
    mse = sum(c.mse * w for c, w in zip(chunks, weights)) / total_weight
    rmse = math.sqrt(mse)
    maxae = max(c.maxae for c in chunks)

    data_min = min(c.data_min for c in chunks)
    data_max = max(c.data_max for c in chunks)
    data_range = data_max - data_min
    psnr_db, psnr_display = _compute_psnr(data_range, rmse)

    pwe_passed: bool | None = None
    if pwe_bound is not None:
        scale_mag = max(abs(data_min), abs(data_max), 1.0)
        f32_ulp = float(np.spacing(np.float32(scale_mag)))
        pwe_passed = bool(maxae <= pwe_bound * 1.0001 + f32_ulp)

    return RawMetricsSummary(
        source_file_size=int(source_file_size),
        total_raw_size=int(total_raw),
        total_stream_size=int(total_stream),
        compression_ratio=compression_ratio,
        size_reduction_pct=size_reduction_pct,
        vs_source_ratio=vs_source_ratio,
        vs_source_reduction_pct=vs_source_reduction_pct,
        mae=mae,
        mse=mse,
        rmse=rmse,
        maxae=maxae,
        data_min=data_min,
        data_max=data_max,
        data_range=data_range,
        psnr_db=psnr_db,
        psnr_display=psnr_display,
        pwe_bound=pwe_bound,
        pwe_passed=pwe_passed,
    )


def compare_videos(orig_mp4: Path, recon_mp4: Path) -> VideoMetricsSummary:
    orig_path = Path(orig_mp4)
    recon_path = Path(recon_mp4)
    orig_size = orig_path.stat().st_size if orig_path.is_file() else 0
    recon_size = recon_path.stat().st_size if recon_path.is_file() else 0

    cap1 = cv2.VideoCapture(str(orig_path))
    cap2 = cv2.VideoCapture(str(recon_path))
    mae_list: list[float] = []
    mse_list: list[float] = []
    maxae_list: list[float] = []

    try:
        while True:
            r1, f1 = cap1.read()
            r2, f2 = cap2.read()
            if not r1 or not r2 or f1 is None or f2 is None:
                break

            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY).astype(np.float64) if f1.ndim == 3 else f1.astype(np.float64)
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY).astype(np.float64) if f2.ndim == 3 else f2.astype(np.float64)
            if g1.shape != g2.shape:
                g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)

            err = g1 - g2
            abs_err = np.abs(err)
            mae_list.append(float(abs_err.mean()))
            mse_list.append(float(np.mean(err * err)))
            maxae_list.append(float(abs_err.max()))
    finally:
        cap1.release()
        cap2.release()

    if not mae_list:
        return VideoMetricsSummary(
            frames_compared=0,
            mae=0.0,
            mse=0.0,
            rmse=0.0,
            maxae=0.0,
            psnr_db=None,
            psnr_display="n/a",
            orig_mp4_size=orig_size,
            recon_mp4_size=recon_size,
        )

    mae = float(np.mean(mae_list))
    mse = float(np.mean(mse_list))
    rmse = math.sqrt(mse)
    maxae = float(np.max(maxae_list))
    psnr_db, psnr_display = _compute_psnr(255.0, rmse)

    return VideoMetricsSummary(
        frames_compared=len(mae_list),
        mae=mae,
        mse=mse,
        rmse=rmse,
        maxae=maxae,
        psnr_db=psnr_db,
        psnr_display=psnr_display,
        orig_mp4_size=orig_size,
        recon_mp4_size=recon_size,
    )


def export_metrics_csv(
    raw_summary: RawMetricsSummary,
    chunks: list[ChunkMetrics],
    video_summary: VideoMetricsSummary | None,
) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "section",
            "chunk_index",
            "channel",
            "frames",
            "raw_bytes",
            "stream_bytes",
            "compression_ratio",
            "size_reduction_pct",
            "mae",
            "mse",
            "rmse",
            "maxae",
            "data_range",
            "psnr_db",
            "pwe_bound",
            "pwe_passed",
        ]
    )
    writer.writerow(
        [
            "SPERR_RAW_SUMMARY",
            "all",
            "all",
            sum(c.frame_count for c in chunks),
            raw_summary.total_raw_size,
            raw_summary.total_stream_size,
            f"{raw_summary.compression_ratio:.4f}",
            f"{raw_summary.size_reduction_pct:.2f}",
            f"{raw_summary.mae:.8f}",
            f"{raw_summary.mse:.8f}",
            f"{raw_summary.rmse:.8f}",
            f"{raw_summary.maxae:.8f}",
            f"{raw_summary.data_range:.6f}",
            raw_summary.psnr_display,
            raw_summary.pwe_bound if raw_summary.pwe_bound is not None else "",
            raw_summary.pwe_passed if raw_summary.pwe_passed is not None else "",
        ]
    )
    for c in chunks:
        writer.writerow(
            [
                f"CHUNK_{c.chunk_index}_{c.channel}",
                c.chunk_index,
                c.channel,
                c.frame_count,
                c.raw_size,
                c.stream_size,
                f"{c.compression_ratio:.4f}",
                f"{c.size_reduction_pct:.2f}",
                f"{c.mae:.8f}",
                f"{c.mse:.8f}",
                f"{c.rmse:.8f}",
                f"{c.maxae:.8f}",
                f"{c.data_range:.6f}",
                c.psnr_display,
                c.pwe_bound if c.pwe_bound is not None else "",
                c.pwe_passed if c.pwe_passed is not None else "",
            ]
        )
    if video_summary is not None:
        writer.writerow(
            [
                "END_TO_END_MP4",
                "all",
                "video",
                video_summary.frames_compared,
                video_summary.orig_mp4_size,
                video_summary.recon_mp4_size,
                "",
                "",
                f"{video_summary.mae:.6f}",
                f"{video_summary.mse:.6f}",
                f"{video_summary.rmse:.6f}",
                f"{video_summary.maxae:.6f}",
                "255.000000",
                video_summary.psnr_display,
                "",
                "",
            ]
        )
    return buf.getvalue()