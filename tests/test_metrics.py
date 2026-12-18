from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from sperr_ui.metrics import (
    aggregate_raw_metrics,
    compare_videos,
    compute_chunk_metrics,
    export_metrics_csv,
)


def test_compute_chunk_metrics_exact_and_pwe_pass_fail():
    orig = np.linspace(0.0, 1000.0, 1000, dtype=np.float32).reshape(10, 10, 10)
    decomp = orig + np.float32(0.05)
    m = compute_chunk_metrics(orig, decomp, raw_size=4000, stream_size=500, pwe_bound=0.1)
    assert math.isclose(m.compression_ratio, 8.0, rel_tol=1e-4)
    assert math.isclose(m.size_reduction_pct, 87.5, rel_tol=1e-4)
    assert math.isclose(m.maxae, 0.05, rel_tol=1e-3)
    assert math.isclose(m.mae, 0.05, rel_tol=1e-3)
    assert math.isclose(m.rmse, 0.05, rel_tol=1e-3)
    assert m.psnr_db is not None and m.psnr_db > 80.0
    assert m.pwe_passed is True

    m_fail = compute_chunk_metrics(orig, decomp, raw_size=4000, stream_size=500, pwe_bound=0.01)
    assert m_fail.pwe_passed is False


def test_flat_field_constant_volume_no_div_by_zero():
    orig = np.full((4, 8, 8), 512.0, dtype=np.float32)
    m = compute_chunk_metrics(orig, orig.copy(), raw_size=1024, stream_size=128, pwe_bound=1e-4)
    assert m.rmse == 0.0
    assert m.data_range == 0.0
    assert m.psnr_db is None
    assert m.psnr_display == "inf"
    assert m.pwe_passed is True


def test_aggregate_and_csv_and_video_compare(tmp_path: Path):
    c0 = compute_chunk_metrics(
        np.linspace(0.0, 100.0, 100, dtype=np.float32).reshape(4, 5, 5),
        np.linspace(0.0, 100.0, 100, dtype=np.float32).reshape(4, 5, 5) + np.float32(0.1),
        raw_size=400,
        stream_size=100,
        pwe_bound=0.2,
        chunk_index=0,
        channel="gray",
    )
    c1 = compute_chunk_metrics(
        np.linspace(0.0, 100.0, 100, dtype=np.float32).reshape(4, 5, 5),
        np.linspace(0.0, 100.0, 100, dtype=np.float32).reshape(4, 5, 5) + np.float32(0.15),
        raw_size=400,
        stream_size=100,
        pwe_bound=0.2,
        chunk_index=1,
        channel="gray",
    )
    summary = aggregate_raw_metrics([c0, c1], source_file_size=300, pwe_bound=0.2)
    assert math.isclose(summary.compression_ratio, 4.0, rel_tol=1e-4)
    assert math.isclose(summary.size_reduction_pct, 75.0, rel_tol=1e-4)
    assert math.isclose(summary.maxae, 0.15, rel_tol=1e-3)
    assert summary.pwe_passed is True

    # Write two tiny MP4s and compare
    v1 = tmp_path / "orig.mp4"
    v2 = tmp_path / "recon.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for vp, offset in ((v1, 0), (v2, 2)):
        w = cv2.VideoWriter(str(vp), fourcc, 10.0, (32, 24))
        for i in range(4):
            frame = np.full((24, 32, 3), 80 + i * 10 + offset, dtype=np.uint8)
            w.write(frame)
        w.release()

    vsum = compare_videos(v1, v2)
    assert vsum.frames_compared == 4
    assert vsum.orig_mp4_size > 0 and vsum.recon_mp4_size > 0
    assert vsum.mae >= 0.0

    csv_text = export_metrics_csv(summary, [c0, c1], vsum)
    assert "SPERR_RAW_SUMMARY" in csv_text
    assert "END_TO_END_MP4" in csv_text
    assert "CHUNK_0_gray" in csv_text