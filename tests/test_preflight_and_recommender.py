from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from sperr_ui.config import AppSettings, discover_ffmpeg, discover_sperr3d
from sperr_ui.models import PipelineConfig, RawSeqGeometry, SweepConfig
from sperr_ui.pipeline import run_accuracy_sweep, run_single_pipeline
from sperr_ui.preflight import run_preflight
from sperr_ui.recommender import (
    load_observations,
    recommend_config,
)
from sperr_ui.sources import inspect_source, open_source


def _make_norpix_14bit_seq(path: Path, frames: int = 10, width: int = 32, height: int = 24) -> None:
    header_size = 1024
    img_bytes = width * height * 2
    true_img_size = img_bytes + 8
    header = bytearray(header_size)
    struct.pack_into("<I", header, 0, 0xFEED)
    struct.pack_into("<I", header, 540, 3)
    struct.pack_into("<I", header, 544, header_size)
    struct.pack_into("<I", header, 548, width)
    struct.pack_into("<I", header, 552, height)
    struct.pack_into("<I", header, 556, 16)
    struct.pack_into("<I", header, 560, 16)  # Header claims 16-bit, actual data is 14-bit (< 16384)
    struct.pack_into("<I", header, 564, img_bytes)
    struct.pack_into("<I", header, 568, 100)
    struct.pack_into("<I", header, 572, frames)
    struct.pack_into("<I", header, 580, true_img_size)
    struct.pack_into("<d", header, 584, 30.0)

    rng = np.random.default_rng(7)
    yy, xx = np.meshgrid(np.linspace(0, 3.14, height), np.linspace(0, 6.28, width), indexing="ij")
    with path.open("wb") as f:
        f.write(header)
        for i in range(frames):
            base = 4000.0 + 1200.0 * np.sin(xx + 0.2 * i) * np.cos(yy)
            noise = rng.normal(0.0, 4.0, size=(height, width))
            frame = np.clip(np.rint(base + noise), 0, 15000).astype(np.uint16)
            f.write(frame.tobytes())
            f.write(b"\x00" * 8)


def test_preflight_detects_active_bit_depth_noise_and_nan(tmp_path: Path):
    seq_path = tmp_path / "mwir_14bit_in_16bit.seq"
    _make_norpix_14bit_seq(seq_path, frames=10, width=32, height=24)

    meta = inspect_source(seq_path)
    assert meta.preflight is not None
    pf = meta.preflight
    assert pf.frames_sampled == 5
    assert pf.has_nan_or_inf is False
    assert pf.is_integer_valued is True
    assert pf.effective_bit_depth == 14
    assert pf.estimated_noise_std > 0.0
    assert pf.temporal_diff_mean > 0.0
    assert pf.suggested_pwe_exact_int == 0.4
    assert pf.suggested_pwe_balanced is not None and pf.suggested_pwe_balanced > 0.0

    # Raw float32 .seq with NaN + flat frame
    raw_f32 = tmp_path / "corrupt_f32.seq"
    vol = np.full((3, 16, 16), 100.0, dtype="<f4")
    vol[1, 4, 4] = np.nan
    raw_f32.write_bytes(vol.tobytes())
    geom = RawSeqGeometry(width=16, height=16, dtype="float32", endianness="little")
    src = open_source(raw_f32, raw_override=geom)
    try:
        pf_bad = run_preflight(src, sample_frames=3)
        assert pf_bad.has_nan_or_inf is True
        assert pf_bad.nan_inf_count >= 1
        assert pf_bad.flat_frame_count >= 2
        assert any("NaN" in w or "Inf" in w for w in pf_bad.warnings)
    finally:
        src.close()


def test_recommender_learns_from_sweep_and_single_runs(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    sperr3d = discover_sperr3d(repo_root)
    ffmpeg = discover_ffmpeg()
    assert sperr3d is not None and ffmpeg is not None

    settings = AppSettings(
        sperr3d_path=str(sperr3d),
        ffmpeg_path=str(ffmpeg),
        runs_dir=tmp_path / "runs",
        uploads_dir=tmp_path / "uploads",
    )

    seq_path = tmp_path / "swir_learn.seq"
    _make_norpix_14bit_seq(seq_path, frames=12, width=32, height=24)
    meta = inspect_source(seq_path)

    # Before any runs: heuristic fallback
    rec0 = recommend_config(settings.runs_dir, meta, band_tag="SWIR", color_mode="grayscale", priority="balanced")
    assert rec0.source == "heuristic"
    assert rec0.sample_count == 0
    assert rec0.sperr_mode == "pwe"

    # Run an Accuracy Sweep -> should automatically log observations to config_profiles.json
    sweep_cfg = SweepConfig(
        source_path=str(seq_path),
        band_tag="SWIR",
        color_mode="grayscale",
        chunk_size=12,
        sperr_mode="pwe",
        targets=[20.0, 2.0, 0.4],
    )
    run_accuracy_sweep(sweep_cfg, settings)

    obs = load_observations(settings.runs_dir)
    assert len(obs) == 3

    # After sweep: empirical recommendations differ sensibly by priority
    rec_acc = recommend_config(settings.runs_dir, meta, band_tag="SWIR", color_mode="grayscale", priority="max_accuracy")
    rec_sto = recommend_config(settings.runs_dir, meta, band_tag="SWIR", color_mode="grayscale", priority="max_storage")
    assert rec_acc.source == "empirical"
    assert rec_acc.match_level == "exact"
    assert rec_acc.sample_count == 3
    assert rec_acc.sperr_value == 0.4
    assert rec_sto.sperr_value == 20.0
    assert (rec_sto.expected_ratio or 0.0) >= (rec_acc.expected_ratio or 0.0)

    # Single pipeline run also logs an observation
    run_single_pipeline(
        PipelineConfig(
            source_path=str(seq_path),
            band_tag="SWIR",
            color_mode="grayscale",
            chunk_size=12,
            sperr_mode="pwe",
            sperr_value=1.0,
            build_mp4=False,
        ),
        settings,
    )
    assert len(load_observations(settings.runs_dir)) == 4