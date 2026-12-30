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


def test_archive_sha256_zip_restore_separate_streams_and_mismatch_guard(tmp_path: Path):
    import shutil
    import zipfile
    import pytest
    from sperr_ui.pipeline import match_streams_to_manifest

    settings = _test_settings(tmp_path)
    seq_a = tmp_path / "scene_a.seq"
    seq_b = tmp_path / "scene_b.seq"
    expected_a = _make_norpix_seq(seq_a, frames=16, width=32, height=24, seed=1)
    _make_norpix_seq(seq_b, frames=16, width=32, height=24, seed=99)

    cfg_a = PipelineConfig(
        source_path=str(seq_a),
        band_tag="MWIR",
        color_mode="grayscale",
        chunk_size=8,
        sperr_mode="pwe",
        sperr_value=1e-2,
        decompress_scope="all",
        build_mp4=False,
    )
    cfg_b = cfg_a.model_copy(update={"source_path": str(seq_b)})

    manifest_a = run_single_pipeline(cfg_a, settings)
    manifest_b = run_single_pipeline(cfg_b, settings)
    run_dir_a = settings.runs_dir / manifest_a.run_id
    run_dir_b = settings.runs_dir / manifest_b.run_id

    # 1. Every chunk records SHA-256 and exact byte size
    assert len(manifest_a.chunks) == 2
    ch = manifest_a.chunks[0].channels[0]
    for rec in manifest_a.chunks:
        assert ch in rec.stream_sha256 and len(rec.stream_sha256[ch]) == 64
        assert rec.stream_sizes[ch] == (run_dir_a / rec.stream_files[ch]).stat().st_size

    # 2. Direct restore from bundled .zip archive
    zip_path = tmp_path / "portable_archive.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(run_dir_a / "manifest.json", arcname="manifest.json")
        for rec in manifest_a.chunks:
            for rel in rec.stream_files.values():
                zf.write(run_dir_a / rel, arcname=rel)

    res_zip = restore_archive(
        RestoreConfig(manifest_path=str(zip_path), output_format="raw"),
        settings,
    )
    vol_zip = np.fromfile(res_zip["output_path"], dtype=np.float32).reshape(expected_a.shape)
    assert float(np.max(np.abs(vol_zip - expected_a.astype(np.float32)))) <= 1.05e-2

    # 3. Classification separation: manifest.json in one folder, renamed .stream files in another
    meta_only_dir = tmp_path / "meta_only"
    streams_only_dir = tmp_path / "streams_only"
    meta_only_dir.mkdir()
    streams_only_dir.mkdir()
    sep_manifest = meta_only_dir / "manifest.json"
    shutil.copy2(run_dir_a / "manifest.json", sep_manifest)
    for idx, rec in enumerate(manifest_a.chunks):
        src_stream = run_dir_a / rec.stream_files[ch]
        shutil.copy2(src_stream, streams_only_dir / f"opaque_blob_{idx}.stream")

    report = match_streams_to_manifest(sep_manifest, search_dir=streams_only_dir)
    assert report["ok"] is True
    assert len(report["matched"]) == 2
    assert all(m["verified_by"] == "sha256" for m in report["matched"])

    res_sep = restore_archive(
        RestoreConfig(
            manifest_path=str(sep_manifest),
            stream_dir=str(streams_only_dir),
            output_format="raw",
        ),
        settings,
    )
    vol_sep = np.fromfile(res_sep["output_path"], dtype=np.float32).reshape(expected_a.shape)
    assert float(np.max(np.abs(vol_sep - expected_a.astype(np.float32)))) <= 1.05e-2

    # 4. Mismatch guard: swapping scene B's stream into scene A's folder must fail verification
    bad_dir = tmp_path / "mismatched_streams"
    bad_dir.mkdir()
    shutil.copy2(run_dir_b / manifest_b.chunks[0].stream_files[ch], bad_dir / Path(manifest_a.chunks[0].stream_files[ch]).name)
    shutil.copy2(run_dir_a / manifest_a.chunks[1].stream_files[ch], bad_dir / Path(manifest_a.chunks[1].stream_files[ch]).name)

    bad_report = match_streams_to_manifest(sep_manifest, search_dir=bad_dir)
    assert bad_report["ok"] is False
    assert len(bad_report["mismatched"]) >= 1

    with pytest.raises(ValueError, match="mismatch|integrity"):
        restore_archive(
            RestoreConfig(
                manifest_path=str(sep_manifest),
                stream_dir=str(bad_dir),
                output_format="raw",
            ),
            settings,
        )


def test_batch_restore_zip_and_separated_pool_with_output_dir_and_chunks(tmp_path: Path):
    import shutil
    import zipfile
    from sperr_ui.models import BatchRestoreConfig
    from sperr_ui.pipeline import discover_archives, run_batch_restore

    settings = _test_settings(tmp_path)
    seq_a = tmp_path / "batch_a.seq"
    seq_b = tmp_path / "batch_b.seq"
    expected_a = _make_norpix_seq(seq_a, frames=16, width=32, height=24, seed=11)
    expected_b = _make_norpix_seq(seq_b, frames=16, width=32, height=24, seed=22)

    cfg_a = PipelineConfig(
        source_path=str(seq_a),
        band_tag="MWIR",
        color_mode="grayscale",
        chunk_size=8,
        sperr_mode="pwe",
        sperr_value=1e-2,
        decompress_scope="all",
        build_mp4=False,
    )
    cfg_b = cfg_a.model_copy(update={"source_path": str(seq_b)})
    m_a = run_single_pipeline(cfg_a, settings)
    m_b = run_single_pipeline(cfg_b, settings)
    rd_a = settings.runs_dir / m_a.run_id
    rd_b = settings.runs_dir / m_b.run_id

    # Case 1: Separated manifests folder + shared .stream pool (opaque renamed files)
    manifests_dir = tmp_path / "class_manifests"
    pool_dir = tmp_path / "class_streams_pool"
    out_sep_dir = tmp_path / "restored_sep"
    manifests_dir.mkdir()
    pool_dir.mkdir()

    shutil.copy2(rd_a / "manifest.json", manifests_dir / "scene_a_manifest.json")
    shutil.copy2(rd_b / "manifest.json", manifests_dir / "scene_b_manifest.json")

    blob_idx = 0
    for rd, m in ((rd_a, m_a), (rd_b, m_b)):
        for rec in m.chunks:
            for rel in rec.stream_files.values():
                shutil.copy2(rd / rel, pool_dir / f"blob_{blob_idx:03d}.stream")
                blob_idx += 1

    found = discover_archives(manifests_dir)
    assert len(found) == 2

    res_sep = run_batch_restore(
        BatchRestoreConfig(
            manifest_paths=[str(p) for p in found],
            stream_dir=str(pool_dir),
            output_format="raw",
            output_dir=str(out_sep_dir),
            manual_workers=2,
            manual_omp_threads=1,
        ),
        settings,
    )
    assert res_sep["completed"] == 2
    assert res_sep["failed"] == 0
    by_run = {it["run_id"]: it for it in res_sep["items"]}
    vol_a = np.fromfile(by_run[m_a.run_id]["output_path"], dtype=np.float32).reshape(expected_a.shape)
    vol_b = np.fromfile(by_run[m_b.run_id]["output_path"], dtype=np.float32).reshape(expected_b.shape)
    assert float(np.max(np.abs(vol_a - expected_a.astype(np.float32)))) <= 1.05e-2
    assert float(np.max(np.abs(vol_b - expected_b.astype(np.float32)))) <= 1.05e-2
    assert str(out_sep_dir) in by_run[m_a.run_id]["output_path"]

    # Case 2: Folder of .zip archives + chunk subset [0]
    zips_dir = tmp_path / "zip_archives"
    out_zip_dir = tmp_path / "restored_zips"
    zips_dir.mkdir()
    for name, rd, m in (("a.zip", rd_a, m_a), ("b.zip", rd_b, m_b)):
        with zipfile.ZipFile(zips_dir / name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(rd / "manifest.json", arcname="manifest.json")
            for rec in m.chunks:
                for rel in rec.stream_files.values():
                    zf.write(rd / rel, arcname=rel)

    zip_found = discover_archives(zips_dir)
    assert len(zip_found) == 2

    res_zips = run_batch_restore(
        BatchRestoreConfig(
            manifest_paths=[str(p) for p in zip_found],
            output_format="raw",
            output_dir=str(out_zip_dir),
            chunk_indices=[0],
            manual_workers=1,
            manual_omp_threads=1,
        ),
        settings,
    )
    assert res_zips["completed"] == 2
    assert all(it["frames"] == 8 for it in res_zips["items"])