from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from sperr_ui.config import AppSettings, discover_ffmpeg, discover_sperr3d
from sperr_ui.models import BatchConfig, PipelineConfig, RestoreConfig, SweepConfig
from sperr_ui.pipeline import (
    purge_run_raw_files,
    rehydrate_run_from_streams,
    restore_archive,
    run_accuracy_sweep,
    run_batch_pipeline,
    run_single_pipeline,
)


def _make_norpix_seq(path: Path, frames: int = 25, width: int = 32, height: int = 24, seed: int = 0) -> np.ndarray:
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
    struct.pack_into("<I", header, 560, 14)
    struct.pack_into("<I", header, 564, img_bytes)
    struct.pack_into("<I", header, 568, 100)
    struct.pack_into("<I", header, 572, frames)
    struct.pack_into("<I", header, 580, true_img_size)
    struct.pack_into("<d", header, 584, 25.0)

    yy, xx = np.meshgrid(np.linspace(0, 3.14, height), np.linspace(0, 6.28, width), indexing="ij")
    data = np.zeros((frames, height, width), dtype=np.uint16)
    with path.open("wb") as f:
        f.write(header)
        for i in range(frames):
            wave = 4000.0 + 1500.0 * np.sin(xx + 0.2 * i + seed) * np.cos(yy + 0.1 * i)
            frame = np.clip(wave, 0, 16383).astype(np.uint16)
            data[i] = frame
            f.write(frame.tobytes())
            f.write(b"\x00" * 8)
    return data


def _test_settings(tmp_path: Path) -> AppSettings:
    repo_root = Path(__file__).resolve().parents[1]
    sperr3d = discover_sperr3d(repo_root)
    ffmpeg = discover_ffmpeg()
    assert sperr3d is not None and sperr3d.exists()
    assert ffmpeg is not None and ffmpeg.exists()
    return AppSettings(
        sperr3d_path=str(sperr3d),
        ffmpeg_path=str(ffmpeg),
        runs_dir=tmp_path / "runs",
        uploads_dir=tmp_path / "uploads",
    )


def test_single_pipeline_non_multiple_chunks_and_purge_restore(tmp_path: Path):
    settings = _test_settings(tmp_path)
    seq_path = tmp_path / "mwir_25f.seq"
    expected = _make_norpix_seq(seq_path, frames=25, width=32, height=24)

    cfg = PipelineConfig(
        source_path=str(seq_path),
        band_tag="MWIR",
        color_mode="grayscale",
        start_frame=0,
        end_frame=None,
        chunk_size=10,
        sperr_mode="pwe",
        sperr_value=1e-2,
        decompress_scope="all",
        normalize_01=False,
        auto_purge_raw=False,
        build_mp4=True,
    )
    manifest = run_single_pipeline(cfg, settings)
    run_dir = settings.runs_dir / manifest.run_id
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert [c.frame_count for c in manifest.chunks] == [10, 10, 5]
    assert manifest.raw_metrics is not None
    assert manifest.raw_metrics.pwe_passed is True
    assert manifest.raw_metrics.compression_ratio > 1.0
    assert manifest.orig_mp4 is not None and (run_dir / manifest.orig_mp4).is_file()
    assert manifest.recon_mp4 is not None and (run_dir / manifest.recon_mp4).is_file()
    assert manifest.video_metrics is not None and manifest.video_metrics.frames_compared == 25

    # Purge temporary .raw files
    reclaimed = purge_run_raw_files(run_dir)
    assert reclaimed > 0
    assert list((run_dir / "chunks").glob("*.raw")) == []

    # Restore archive solely from manifest.json + .stream files
    res_raw = restore_archive(
        RestoreConfig(manifest_path=str(run_dir / "manifest.json"), output_format="raw"),
        settings,
    )
    restored_raw_path = Path(res_raw["output_path"])
    assert restored_raw_path.is_file()
    restored_vol = np.fromfile(restored_raw_path, dtype=np.float32).reshape(expected.shape)
    assert float(np.max(np.abs(restored_vol - expected.astype(np.float32)))) <= 1.05e-2

    res_mp4 = restore_archive(
        RestoreConfig(manifest_path=str(run_dir / "manifest.json"), output_format="mp4"),
        settings,
    )
    assert Path(res_mp4["output_path"]).is_file()

    # Rehydrate run for viewer inspection
    rehydrated = rehydrate_run_from_streams(run_dir, settings)
    assert rehydrated.raw_purged is False
    assert len(list((run_dir / "chunks").glob("*.decomp.raw"))) == 3


def test_accuracy_sweep_monotonic_quality(tmp_path: Path):
    settings = _test_settings(tmp_path)
    seq_path = tmp_path / "swir_sweep.seq"
    _make_norpix_seq(seq_path, frames=16, width=32, height=24)

    sweep_cfg = SweepConfig(
        source_path=str(seq_path),
        band_tag="SWIR",
        color_mode="grayscale",
        start_frame=0,
        chunk_size=16,
        sperr_mode="pwe",
        targets=[10.0, 1.0, 0.01],
    )
    result = run_accuracy_sweep(sweep_cfg, settings)
    points = result["results"]
    assert len(points) == 3
    maxaes = [p["maxae"] for p in points]
    assert maxaes[0] >= maxaes[2]
    assert all(p["pwe_passed"] is True for p in points)


def test_roofline_batch_multiprocessing_pipeline(tmp_path: Path):
    settings = _test_settings(tmp_path)
    items = []
    for idx in range(3):
        p = tmp_path / f"sensor_{idx}.seq"
        _make_norpix_seq(p, frames=12, width=32, height=24, seed=idx)
        items.append(
            PipelineConfig(
                source_path=str(p),
                band_tag="LWIR",
                color_mode="grayscale",
                chunk_size=6,
                sperr_mode="pwe",
                sperr_value=5e-2,
                decompress_scope="all",
                build_mp4=False,
            )
        )

    batch_res = run_batch_pipeline(BatchConfig(items=items), settings)
    assert batch_res["completed"] == 3
    assert batch_res["failed"] == 0
    assert batch_res["roofline_plan"]["workers"] >= 1
    assert batch_res["aggregate"]["compression_ratio"] > 1.0
    assert batch_res["aggregate"]["pwe_passed"] is True