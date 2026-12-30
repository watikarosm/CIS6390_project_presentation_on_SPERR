from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sperr_ui.config import AppSettings
from sperr_ui.metrics import aggregate_raw_metrics, compare_videos, compute_chunk_metrics
from sperr_ui.models import (
    BatchConfig,
    BatchRestoreConfig,
    ChunkMetrics,
    ChunkRecord,
    CommandLogEntry,
    PipelineConfig,
    RestoreConfig,
    RunManifest,
    SweepConfig,
)
from sperr_ui.recommender import record_run_manifest, record_sweep_results
from sperr_ui.roofline import (
    classify_stage_throughput,
    plan_roofline_concurrency,
    probe_hardware,
)
from sperr_ui.sources import inspect_source, open_source
from sperr_ui.sperr_runner import (
    anchor_normalize_to_uint8,
    compress_volume,
    decompress_volume,
    encode_mp4_from_frames,
    probe_sperr3d_version,
)


def _emit(cb: Callable[[dict[str, Any]], None] | None, payload: dict[str, Any]) -> None:
    if cb is not None:
        try:
            cb(payload)
        except Exception:
            pass


def _make_run_id(prefix: str = "run") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{short}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _extract_archive_zip(zip_path: Path, dest_dir: Path) -> Path:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (dest_root / info.filename).resolve()
            if dest_root != target and dest_root not in target.parents:
                raise ValueError(f"Unsafe path in archive zip: {info.filename!r}")
        zf.extractall(dest_root)

    direct = dest_root / "manifest.json"
    if direct.is_file():
        return direct
    matches = sorted(dest_root.rglob("manifest.json"))
    if not matches:
        raise FileNotFoundError(f"No manifest.json found inside archive zip: {zip_path}")
    return matches[0]


def _require_sperr3d(settings: AppSettings) -> Path:
    if not settings.sperr3d_path:
        raise FileNotFoundError("sperr3d binary is not configured. Run scripts/build_sperr.py or set path in Settings.")
    p = Path(settings.sperr3d_path)
    if not p.is_file():
        raise FileNotFoundError(f"sperr3d binary not found at: {p}")
    return p


def _optional_ffmpeg(settings: AppSettings) -> Path | None:
    if not settings.ffmpeg_path:
        return None
    p = Path(settings.ffmpeg_path)
    return p if p.is_file() else None


def run_single_pipeline(
    config: PipelineConfig,
    settings: AppSettings,
    run_id: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> RunManifest:
    sperr3d = _require_sperr3d(settings)
    ffmpeg = _optional_ffmpeg(settings)
    sperr_ver = probe_sperr3d_version(sperr3d)

    _emit(progress_cb, {"stage": "inspect", "progress": 0.05, "message": "Inspecting source..."})
    src = open_source(config.source_path, raw_override=config.raw_override)
    try:
        meta = src.metadata
        if meta.needs_geometry:
            raise ValueError("Source .seq file has no recognized header; provide raw_override geometry.")
        if meta.frame_count <= 0:
            raise ValueError(f"Source contains 0 frames: {config.source_path}")

        eff_color = config.color_mode
        if meta.channels == 1:
            eff_color = "grayscale"
        eff_channels = 3 if eff_color == "rgb" else 1

        start_f = max(0, config.start_frame)
        end_f = min(meta.frame_count, config.end_frame) if config.end_frame is not None else meta.frame_count
        if start_f >= end_f:
            raise ValueError(f"Invalid frame range: start_frame={start_f} >= end_frame={end_f}")

        total_frames = end_f - start_f
        hw = probe_hardware()
        roofline_plan = plan_roofline_concurrency(
            hw=hw,
            num_tasks=1,
            chunk_frames=min(config.chunk_size, total_frames),
            height=meta.height,
            width=meta.width,
            channels=eff_channels,
            manual_workers=config.manual_workers,
            manual_omp_threads=config.manual_omp_threads,
        )

        rid = run_id or _make_run_id("run")
        run_dir = Path(settings.runs_dir) / rid
        chunks_dir = run_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        pwe_bound = config.sperr_value if config.sperr_mode == "pwe" else None

        chunks_records: list[ChunkRecord] = []
        chunk_metrics_list: list[ChunkMetrics] = []
        commands_log: list[CommandLogEntry] = []

        orig_mp4_chunks: list[np.ndarray] = []
        recon_mp4_chunks: list[np.ndarray] = []

        decode_bytes = 0
        decode_frames = 0
        decode_time = 0.0
        comp_bytes = 0
        comp_frames = 0
        comp_time = 0.0
        decomp_bytes = 0
        decomp_frames = 0
        decomp_time = 0.0

        est_chunks = max(1, (total_frames + config.chunk_size - 1) // config.chunk_size)
        cur_frame_offset = start_f

        t_iter_start = time.perf_counter()
        for chunk_idx, channel_dict in src.iter_chunks(
            start_f, end_f, config.chunk_size, color_mode=eff_color, normalize_01=config.normalize_01
        ):
            decode_time += time.perf_counter() - t_iter_start
            ch_names = list(channel_dict.keys())
            sample_vol = channel_dict[ch_names[0]]
            n_frames, height, width = (int(sample_vol.shape[0]), int(sample_vol.shape[1]), int(sample_vol.shape[2]))
            decode_frames += n_frames
            decode_bytes += sum(v.nbytes for v in channel_dict.values())

            should_decomp = (config.decompress_scope == "all") or (chunk_idx == 0)
            rec = ChunkRecord(
                chunk_index=chunk_idx,
                start_frame=cur_frame_offset,
                frame_count=n_frames,
                height=height,
                width=width,
                channels=ch_names,
                decompressed=should_decomp,
            )

            orig_u8_by_ch: dict[str, np.ndarray] = {}
            recon_u8_by_ch: dict[str, np.ndarray] = {}

            for ch in ch_names:
                vol = np.ascontiguousarray(channel_dict[ch], dtype=np.float32)
                raw_name = f"chunk_{chunk_idx:04d}_{ch}.raw"
                stream_name = f"chunk_{chunk_idx:04d}_{ch}.stream"
                decomp_name = f"chunk_{chunk_idx:04d}_{ch}.decomp.raw"

                raw_path = chunks_dir / raw_name
                stream_path = chunks_dir / stream_name
                decomp_path = chunks_dir / decomp_name

                vol.tofile(raw_path)
                ref_min = float(vol.min()) if vol.size > 0 else 0.0
                ref_max = float(vol.max()) if vol.size > 0 else 0.0
                rec.orig_raw_files[ch] = f"chunks/{raw_name}"
                rec.stream_files[ch] = f"chunks/{stream_name}"
                rec.ref_min[ch] = ref_min
                rec.ref_max[ch] = ref_max

                frac = 0.10 + 0.70 * ((chunk_idx + 0.3) / est_chunks)
                _emit(
                    progress_cb,
                    {
                        "stage": "sperr_compress",
                        "progress": min(0.82, frac),
                        "message": f"Compressing chunk {chunk_idx + 1}/{est_chunks} ({ch})...",
                    },
                )

                c_res = compress_volume(
                    sperr3d=sperr3d,
                    raw_path=raw_path,
                    stream_path=stream_path,
                    shape_nhw=(n_frames, height, width),
                    mode=config.sperr_mode,
                    value=config.sperr_value,
                    omp_threads=roofline_plan.omp_threads,
                )
                commands_log.append(
                    CommandLogEntry(
                        stage="sperr_compress",
                        command=c_res.command,
                        returncode=c_res.returncode,
                        elapsed_sec=round(c_res.elapsed_sec, 4),
                        stdout=c_res.stdout[:2000],
                        stderr=c_res.stderr[:2000],
                    )
                )
                if c_res.returncode != 0:
                    raise RuntimeError(f"sperr3d compression failed (rc={c_res.returncode}): {c_res.stderr}")

                rec.stream_sizes[ch] = stream_path.stat().st_size
                rec.stream_sha256[ch] = _sha256_file(stream_path)

                comp_bytes += vol.nbytes
                comp_frames += n_frames
                comp_time += c_res.elapsed_sec

                if should_decomp:
                    d_res = decompress_volume(
                        sperr3d=sperr3d,
                        stream_path=stream_path,
                        out_raw_path=decomp_path,
                        omp_threads=roofline_plan.omp_threads,
                    )
                    commands_log.append(
                        CommandLogEntry(
                            stage="sperr_decompress",
                            command=d_res.command,
                            returncode=d_res.returncode,
                            elapsed_sec=round(d_res.elapsed_sec, 4),
                            stdout=d_res.stdout[:2000],
                            stderr=d_res.stderr[:2000],
                        )
                    )
                    if d_res.returncode != 0:
                        raise RuntimeError(f"sperr3d decompression failed (rc={d_res.returncode}): {d_res.stderr}")

                    decomp_bytes += vol.nbytes
                    decomp_frames += n_frames
                    decomp_time += d_res.elapsed_sec
                    rec.decomp_raw_files[ch] = f"chunks/{decomp_name}"

                    decomp_vol = np.fromfile(decomp_path, dtype=np.float32).reshape((n_frames, height, width))
                    cm = compute_chunk_metrics(
                        orig=vol,
                        decomp=decomp_vol,
                        raw_size=raw_path.stat().st_size,
                        stream_size=stream_path.stat().st_size,
                        pwe_bound=pwe_bound,
                        chunk_index=chunk_idx,
                        channel=ch,
                    )
                    chunk_metrics_list.append(cm)

                    if config.build_mp4 and ffmpeg is not None:
                        orig_u8_by_ch[ch] = anchor_normalize_to_uint8(vol, ref_min, ref_max)
                        recon_u8_by_ch[ch] = anchor_normalize_to_uint8(decomp_vol, ref_min, ref_max)

            if should_decomp and config.build_mp4 and ffmpeg is not None and orig_u8_by_ch:
                if eff_color == "rgb" and set(orig_u8_by_ch.keys()) >= {"R", "G", "B"}:
                    orig_mp4_chunks.append(
                        np.stack([orig_u8_by_ch["R"], orig_u8_by_ch["G"], orig_u8_by_ch["B"]], axis=-1)
                    )
                    recon_mp4_chunks.append(
                        np.stack([recon_u8_by_ch["R"], recon_u8_by_ch["G"], recon_u8_by_ch["B"]], axis=-1)
                    )
                else:
                    first_ch = ch_names[0]
                    orig_mp4_chunks.append(orig_u8_by_ch[first_ch])
                    recon_mp4_chunks.append(recon_u8_by_ch[first_ch])

            chunks_records.append(rec)
            cur_frame_offset += n_frames
            t_iter_start = time.perf_counter()

        raw_metrics = aggregate_raw_metrics(
            chunks=chunk_metrics_list,
            source_file_size=meta.source_file_size,
            pwe_bound=pwe_bound,
        )

        orig_mp4_rel: str | None = None
        recon_mp4_rel: str | None = None
        video_metrics = None
        mp4_time = 0.0
        mp4_bytes = 0
        mp4_frames = 0

        if config.build_mp4 and ffmpeg is not None and orig_mp4_chunks:
            _emit(progress_cb, {"stage": "reconstruct_mp4", "progress": 0.88, "message": "Encoding comparison MP4s..."})
            orig_stack = np.concatenate(orig_mp4_chunks, axis=0)
            recon_stack = np.concatenate(recon_mp4_chunks, axis=0)
            is_rgb = orig_stack.ndim == 4
            orig_mp4_path = run_dir / "orig.mp4"
            recon_mp4_path = run_dir / "recon.mp4"

            res_o = encode_mp4_from_frames(ffmpeg, orig_stack, meta.fps, orig_mp4_path, is_rgb=is_rgb)
            res_r = encode_mp4_from_frames(ffmpeg, recon_stack, meta.fps, recon_mp4_path, is_rgb=is_rgb)
            mp4_time = res_o.elapsed_sec + res_r.elapsed_sec
            mp4_bytes = orig_stack.nbytes + recon_stack.nbytes
            mp4_frames = int(orig_stack.shape[0])

            commands_log.append(
                CommandLogEntry(
                    stage="ffmpeg_orig_mp4",
                    command=res_o.command,
                    returncode=res_o.returncode,
                    elapsed_sec=round(res_o.elapsed_sec, 4),
                    stdout=res_o.stdout[:1000],
                    stderr=res_o.stderr[:1000],
                )
            )
            commands_log.append(
                CommandLogEntry(
                    stage="ffmpeg_recon_mp4",
                    command=res_r.command,
                    returncode=res_r.returncode,
                    elapsed_sec=round(res_r.elapsed_sec, 4),
                    stdout=res_r.stdout[:1000],
                    stderr=res_r.stderr[:1000],
                )
            )
            if res_o.returncode == 0 and res_r.returncode == 0:
                orig_mp4_rel = "orig.mp4"
                recon_mp4_rel = "recon.mp4"
                video_metrics = compare_videos(orig_mp4_path, recon_mp4_path)

        stage_throughputs = [
            classify_stage_throughput("decode_slice", decode_bytes, decode_frames, decode_time, hw),
            classify_stage_throughput("sperr_compress", comp_bytes, comp_frames, comp_time, hw),
        ]
        if decomp_frames > 0:
            stage_throughputs.append(
                classify_stage_throughput("sperr_decompress", decomp_bytes, decomp_frames, decomp_time, hw)
            )
        if mp4_frames > 0:
            stage_throughputs.append(
                classify_stage_throughput("ffmpeg_mp4", mp4_bytes, mp4_frames, mp4_time, hw)
            )

        manifest = RunManifest(
            run_id=rid,
            created_at=datetime.now(timezone.utc).isoformat(),
            band_tag=config.band_tag,
            source=meta,
            config=config.model_copy(update={"color_mode": eff_color}),
            sperr3d_path=str(sperr3d),
            sperr3d_version=sperr_ver,
            hardware=hw,
            roofline_plan=roofline_plan,
            stage_throughputs=stage_throughputs,
            chunks=chunks_records,
            chunk_metrics=chunk_metrics_list,
            raw_metrics=raw_metrics,
            video_metrics=video_metrics,
            orig_mp4=orig_mp4_rel,
            recon_mp4=recon_mp4_rel,
            raw_purged=False,
            commands=commands_log,
        )

        (run_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        metrics_payload = {
            "run_id": rid,
            "band_tag": config.band_tag,
            "raw_metrics": raw_metrics.model_dump(),
            "video_metrics": video_metrics.model_dump() if video_metrics else None,
            "chunks": [c.model_dump() for c in chunk_metrics_list],
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        try:
            record_run_manifest(settings.runs_dir, manifest)
        except Exception:
            pass

        if config.auto_purge_raw:
            purge_run_raw_files(run_dir)
            manifest.raw_purged = True

        _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": "Pipeline complete."})
        return manifest
    finally:
        src.close()


def purge_run_raw_files(run_dir: Path) -> int:
    run_dir = Path(run_dir)
    chunks_dir = run_dir / "chunks"
    reclaimed = 0
    if chunks_dir.is_dir():
        for fp in chunks_dir.glob("*.raw"):
            try:
                reclaimed += fp.stat().st_size
                fp.unlink()
            except OSError:
                pass

    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        manifest.raw_purged = True
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return reclaimed


def rehydrate_run_from_streams(
    run_dir: Path,
    settings: AppSettings,
    chunk_indices: list[int] | None = None,
) -> RunManifest:
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    sperr3d = _require_sperr3d(settings)
    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    target_set = set(chunk_indices) if chunk_indices is not None else None
    omp_threads = max(1, manifest.roofline_plan.omp_threads)

    # 1. Decompress .stream -> .decomp.raw
    for rec in manifest.chunks:
        if target_set is not None and rec.chunk_index not in target_set:
            continue
        for ch, stream_rel in rec.stream_files.items():
            stream_path = run_dir / stream_rel
            if not stream_path.is_file():
                raise FileNotFoundError(f"Missing compressed stream: {stream_path}")
            decomp_rel = rec.decomp_raw_files.get(ch) or f"chunks/chunk_{rec.chunk_index:04d}_{ch}.decomp.raw"
            decomp_path = run_dir / decomp_rel
            res = decompress_volume(sperr3d, stream_path, decomp_path, omp_threads=omp_threads)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to rehydrate {stream_path}: {res.stderr}")
            rec.decomp_raw_files[ch] = decomp_rel
        rec.decompressed = True

    # 2. If original source still exists, regenerate orig .raw chunks for pixel-exact comparison & heatmaps
    src_path = Path(manifest.source.path)
    if src_path.exists():
        try:
            src = open_source(src_path, raw_override=manifest.config.raw_override)
            try:
                end_f = (
                    min(src.metadata.frame_count, manifest.config.end_frame)
                    if manifest.config.end_frame is not None
                    else src.metadata.frame_count
                )
                for chunk_idx, ch_dict in src.iter_chunks(
                    manifest.config.start_frame,
                    end_f,
                    manifest.config.chunk_size,
                    color_mode=manifest.config.color_mode,
                    normalize_01=manifest.config.normalize_01,
                ):
                    if target_set is not None and chunk_idx not in target_set:
                        continue
                    if chunk_idx < len(manifest.chunks):
                        rec = manifest.chunks[chunk_idx]
                        for ch, vol in ch_dict.items():
                            orig_rel = rec.orig_raw_files.get(ch) or f"chunks/chunk_{chunk_idx:04d}_{ch}.raw"
                            out_p = run_dir / orig_rel
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            np.ascontiguousarray(vol, dtype=np.float32).tofile(out_p)
                            rec.orig_raw_files[ch] = orig_rel
            finally:
                src.close()
        except Exception:
            pass

    manifest.raw_purged = False
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def run_accuracy_sweep(
    config: SweepConfig,
    settings: AppSettings,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    sperr3d = _require_sperr3d(settings)
    if not config.targets:
        raise ValueError("At least one sweep target value is required.")

    src = open_source(config.source_path, raw_override=config.raw_override)
    try:
        meta = src.metadata
        if meta.needs_geometry:
            raise ValueError("Source .seq file requires manual raw_override geometry.")
        eff_color = "grayscale" if meta.channels == 1 else config.color_mode
        start_f = max(0, config.start_frame)
        end_f = min(meta.frame_count, start_f + config.chunk_size)
        if start_f >= end_f:
            raise ValueError("Sweep frame range is empty.")

        chunks_iter = src.iter_chunks(
            start_f, end_f, config.chunk_size, color_mode=eff_color, normalize_01=config.normalize_01
        )
        _, ch_dict = next(chunks_iter)
    finally:
        src.close()

    hw = probe_hardware()
    omp_threads = max(1, min(hw.physical_cores, 8))
    sweep_id = _make_run_id("sweep")
    sweep_dir = Path(settings.runs_dir) / "sweeps" / sweep_id
    sweep_dir.mkdir(parents=True, exist_ok=True)

    orig_paths: dict[str, tuple[Path, tuple[int, int, int], np.ndarray]] = {}
    for ch, vol in ch_dict.items():
        arr = np.ascontiguousarray(vol, dtype=np.float32)
        p = sweep_dir / f"orig_{ch}.raw"
        arr.tofile(p)
        orig_paths[ch] = (p, (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])), arr)

    results: list[dict[str, Any]] = []
    try:
        for idx, target in enumerate(config.targets):
            _emit(
                progress_cb,
                {
                    "stage": "sweep",
                    "progress": idx / max(1, len(config.targets)),
                    "message": f"Testing {config.sperr_mode.upper()}={target} ({idx + 1}/{len(config.targets)})...",
                },
            )
            per_ch_metrics: list[ChunkMetrics] = []
            t0 = time.perf_counter()
            pwe_bound = target if config.sperr_mode == "pwe" else None
            for ch, (orig_p, shape_nhw, orig_arr) in orig_paths.items():
                stream_p = sweep_dir / f"t{idx}_{ch}.stream"
                decomp_p = sweep_dir / f"t{idx}_{ch}.decomp.raw"
                c_res = compress_volume(
                    sperr3d, orig_p, stream_p, shape_nhw, mode=config.sperr_mode, value=target, omp_threads=omp_threads
                )
                if c_res.returncode != 0:
                    raise RuntimeError(f"Sweep compression failed for {target}: {c_res.stderr}")
                d_res = decompress_volume(sperr3d, stream_p, decomp_p, omp_threads=omp_threads)
                if d_res.returncode != 0:
                    raise RuntimeError(f"Sweep decompression failed for {target}: {d_res.stderr}")

                decomp_arr = np.fromfile(decomp_p, dtype=np.float32).reshape(shape_nhw)
                per_ch_metrics.append(
                    compute_chunk_metrics(
                        orig=orig_arr,
                        decomp=decomp_arr,
                        raw_size=orig_p.stat().st_size,
                        stream_size=stream_p.stat().st_size,
                        pwe_bound=pwe_bound,
                        chunk_index=0,
                        channel=ch,
                    )
                )
            elapsed = time.perf_counter() - t0
            agg = aggregate_raw_metrics(per_ch_metrics, source_file_size=meta.source_file_size, pwe_bound=pwe_bound)
            results.append(
                {
                    "target": target,
                    "sperr_mode": config.sperr_mode,
                    "raw_size": agg.total_raw_size,
                    "stream_size": agg.total_stream_size,
                    "compression_ratio": round(agg.compression_ratio, 4),
                    "size_reduction_pct": round(agg.size_reduction_pct, 2),
                    "mae": agg.mae,
                    "mse": agg.mse,
                    "rmse": agg.rmse,
                    "maxae": agg.maxae,
                    "psnr_db": agg.psnr_db,
                    "psnr_display": agg.psnr_display,
                    "pwe_passed": agg.pwe_passed,
                    "elapsed_sec": round(elapsed, 4),
                }
            )
    finally:
        shutil.rmtree(sweep_dir, ignore_errors=True)

    sweep_payload = {
        "sweep_id": sweep_id,
        "band_tag": config.band_tag,
        "sperr_mode": config.sperr_mode,
        "source": meta.model_dump(),
        "results": results,
    }
    try:
        record_sweep_results(
            settings.runs_dir,
            sweep_payload,
            color_mode=eff_color,
            chunk_size=config.chunk_size,
            normalize_01=config.normalize_01,
        )
    except Exception:
        pass

    _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": "Accuracy sweep complete."})
    return sweep_payload


def _resolve_manifest_input(
    manifest_input: str | Path,
) -> tuple[Path, Path, tempfile.TemporaryDirectory[str] | None]:
    """Resolve a manifest.json path, run directory, or bundled .zip archive.

    Returns `(manifest_path, base_dir, temp_dir_or_None)`. Caller must clean up
    `temp_dir_or_None` when not None.
    """
    src = Path(manifest_input).expanduser().resolve()
    if src.is_file() and src.suffix.lower() == ".zip":
        tmp_dir = tempfile.TemporaryDirectory(prefix="sperr_zip_")
        try:
            mp = _extract_archive_zip(src, Path(tmp_dir.name))
        except Exception:
            tmp_dir.cleanup()
            raise
        return mp, mp.parent, tmp_dir
    if src.is_dir():
        src = src / "manifest.json"
    if not src.is_file():
        raise FileNotFoundError(f"Manifest not found: {src}")
    return src, src.parent, None


def _match_streams_loaded(
    manifest: RunManifest,
    run_dir: Path,
    selected: list[ChunkRecord],
    search_dir: Path | None = None,
    stream_files: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Match and verify `.stream` files for `selected` chunks against `manifest`."""
    metric_sizes: dict[tuple[int, str], int] = {
        (cm.chunk_index, cm.channel): int(cm.stream_size) for cm in manifest.chunk_metrics
    }

    candidates: list[Path] = []
    seen_paths: set[Path] = set()

    def _add_candidate(p: Path) -> None:
        rp = p.resolve()
        if rp.is_file() and rp not in seen_paths:
            seen_paths.add(rp)
            candidates.append(rp)

    if stream_files:
        for sf in stream_files:
            _add_candidate(Path(sf).expanduser())
    if search_dir is not None:
        sdir = search_dir.expanduser().resolve()
        if not sdir.is_dir():
            raise FileNotFoundError(f"Stream folder not found: {sdir}")
        for p in sorted(sdir.rglob("*.stream")):
            _add_candidate(p)
    if not stream_files and search_dir is None:
        for rec in selected:
            for rel in rec.stream_files.values():
                _add_candidate(run_dir / rel)
        for p in sorted(run_dir.rglob("*.stream")):
            _add_candidate(p)

    size_cache: dict[Path, int] = {p: p.stat().st_size for p in candidates}
    sha_cache: dict[Path, str] = {}

    def _get_sha(p: Path) -> str:
        val = sha_cache.get(p)
        if val is None:
            val = _sha256_file(p)
            sha_cache[p] = val
        return val

    used: set[Path] = set()
    matched: list[dict[str, Any]] = []
    mismatched: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    resolved_map: dict[tuple[int, str], Path] = {}

    def _direct_candidates(expected_rel: str) -> list[Path]:
        out: list[Path] = []
        bases = [search_dir.expanduser().resolve()] if search_dir is not None else [run_dir]
        for base in bases:
            p1 = (base / expected_rel).resolve()
            if p1 in seen_paths:
                out.append(p1)
            p2 = (base / Path(expected_rel).name).resolve()
            if p2 in seen_paths and p2 not in out:
                out.append(p2)
        return out

    for rec in selected:
        for ch, expected_rel in rec.stream_files.items():
            expected_sha = rec.stream_sha256.get(ch)
            expected_size = rec.stream_sizes.get(ch)
            if expected_size is None:
                expected_size = metric_sizes.get((rec.chunk_index, ch))

            direct_paths = _direct_candidates(expected_rel)
            found_path: Path | None = None
            verified_by: str = "filename"
            direct_mismatch_reason: str | None = None

            if expected_sha:
                for dp in direct_paths:
                    if dp in used:
                        continue
                    if expected_size is not None and size_cache[dp] != expected_size:
                        direct_mismatch_reason = (
                            f"{dp.name} size {size_cache[dp]} != expected {expected_size} bytes"
                        )
                        continue
                    actual_sha = _get_sha(dp)
                    if actual_sha == expected_sha:
                        found_path = dp
                        verified_by = "sha256"
                        break
                    direct_mismatch_reason = (
                        f"{dp.name} SHA-256 {actual_sha[:12]}… != expected {expected_sha[:12]}…"
                    )

                if found_path is None:
                    for cand in candidates:
                        if cand in used:
                            continue
                        if expected_size is not None and size_cache[cand] != expected_size:
                            continue
                        if _get_sha(cand) == expected_sha:
                            found_path = cand
                            verified_by = "sha256"
                            break

            elif expected_size is not None:
                for dp in direct_paths:
                    if dp in used:
                        continue
                    if size_cache[dp] == expected_size:
                        found_path = dp
                        verified_by = "size"
                        break
                    direct_mismatch_reason = (
                        f"{dp.name} size {size_cache[dp]} != expected {expected_size} bytes"
                    )

                if found_path is None:
                    for cand in candidates:
                        if cand in used:
                            continue
                        if size_cache[cand] == expected_size:
                            found_path = cand
                            verified_by = "size"
                            break
            else:
                for dp in direct_paths:
                    if dp not in used:
                        found_path = dp
                        verified_by = "filename"
                        break
                if found_path is None:
                    expected_name = Path(expected_rel).name
                    for cand in candidates:
                        if cand not in used and cand.name == expected_name:
                            found_path = cand
                            verified_by = "filename"
                            break

            if found_path is not None:
                used.add(found_path)
                resolved_map[(rec.chunk_index, ch)] = found_path
                matched.append(
                    {
                        "chunk_index": rec.chunk_index,
                        "channel": ch,
                        "expected_rel": expected_rel,
                        "matched_path": str(found_path),
                        "verified_by": verified_by,
                        "size": size_cache[found_path],
                    }
                )
            elif direct_mismatch_reason is not None:
                mismatched.append(
                    {
                        "chunk_index": rec.chunk_index,
                        "channel": ch,
                        "expected_rel": expected_rel,
                        "reason": direct_mismatch_reason,
                    }
                )
            else:
                missing.append(
                    {
                        "chunk_index": rec.chunk_index,
                        "channel": ch,
                        "expected_rel": expected_rel,
                    }
                )

    return {
        "ok": len(mismatched) == 0 and len(missing) == 0,
        "run_id": manifest.run_id,
        "matched": matched,
        "mismatched": mismatched,
        "missing": missing,
        "resolved_map": resolved_map,
    }


def match_streams_to_manifest(
    manifest_path: str | Path,
    search_dir: str | Path | None = None,
    stream_files: list[str | Path] | None = None,
    chunk_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Verify and auto-match `.stream` files against a `manifest.json`, run folder, or `.zip`."""
    mp, run_dir, tmp_dir = _resolve_manifest_input(manifest_path)
    try:
        manifest = RunManifest.model_validate_json(mp.read_text(encoding="utf-8"))
        target_set = set(chunk_indices) if chunk_indices is not None else None
        selected = [c for c in manifest.chunks if target_set is None or c.chunk_index in target_set]
        sdir = Path(search_dir) if search_dir else None
        report = _match_streams_loaded(
            manifest=manifest,
            run_dir=run_dir,
            selected=selected,
            search_dir=sdir,
            stream_files=stream_files,
        )
        return {
            "ok": report["ok"],
            "run_id": report["run_id"],
            "matched": report["matched"],
            "mismatched": report["mismatched"],
            "missing": report["missing"],
        }
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def restore_archive(
    config: RestoreConfig,
    settings: AppSettings,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    mp, run_dir, tmp_dir = _resolve_manifest_input(config.manifest_path)
    try:
        sperr3d = _require_sperr3d(settings)
        ffmpeg = _optional_ffmpeg(settings)
        manifest = RunManifest.model_validate_json(mp.read_text(encoding="utf-8"))

        target_set = set(config.chunk_indices) if config.chunk_indices is not None else None
        selected = [c for c in manifest.chunks if target_set is None or c.chunk_index in target_set]
        if not selected:
            raise ValueError("No matching chunks found in archive manifest.")

        sdir = Path(config.stream_dir) if config.stream_dir else None
        resolved_map: dict[tuple[int, str], Path] = {}
        if config.verify_integrity or sdir is not None or config.stream_files:
            match_report = _match_streams_loaded(
                manifest=manifest,
                run_dir=run_dir,
                selected=selected,
                search_dir=sdir,
                stream_files=config.stream_files,
            )
            if config.verify_integrity and match_report["mismatched"]:
                details = "; ".join(
                    f"chunk {m['chunk_index']} ({m['channel']}): {m['reason']}"
                    for m in match_report["mismatched"]
                )
                raise ValueError(f"Stream integrity mismatch detected: {details}")
            if match_report["missing"]:
                details = ", ".join(m["expected_rel"] for m in match_report["missing"])
                raise FileNotFoundError(f"Missing archive stream file(s): {details}")
            resolved_map = match_report["resolved_map"]

        restore_id = _make_run_id("restore")
        if config.output_dir:
            out_dir = Path(config.output_dir).expanduser().resolve() / manifest.run_id
        elif tmp_dir is not None:
            out_dir = settings.runs_dir / manifest.run_id / "restored" / restore_id
        else:
            out_dir = run_dir / "restored" / restore_id
        out_dir.mkdir(parents=True, exist_ok=True)
        omp_threads = max(1, manifest.roofline_plan.omp_threads)

        decompressed_chunks: list[tuple[ChunkRecord, dict[str, np.ndarray]]] = []
        for idx, rec in enumerate(selected):
            _emit(
                progress_cb,
                {
                    "stage": "restore_decompress",
                    "progress": 0.1 + 0.6 * (idx / max(1, len(selected))),
                    "message": f"Decompressing chunk {rec.chunk_index}...",
                },
            )
            ch_vols: dict[str, np.ndarray] = {}
            for ch, stream_rel in rec.stream_files.items():
                stream_p = resolved_map.get((rec.chunk_index, ch), run_dir / stream_rel)
                if not stream_p.is_file():
                    raise FileNotFoundError(f"Missing archive stream file: {stream_p}")
                tmp_raw = out_dir / f"tmp_c{rec.chunk_index:04d}_{ch}.raw"
                res = decompress_volume(sperr3d, stream_p, tmp_raw, omp_threads=omp_threads)
                if res.returncode != 0:
                    raise RuntimeError(f"Archive decompression failed: {res.stderr}")
                ch_vols[ch] = np.fromfile(tmp_raw, dtype=np.float32).reshape((rec.frame_count, rec.height, rec.width))
                tmp_raw.unlink(missing_ok=True)
            decompressed_chunks.append((rec, ch_vols))
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    is_rgb = manifest.config.color_mode == "rgb" and all(set(v.keys()) >= {"R", "G", "B"} for _, v in decompressed_chunks)
    total_frames = sum(rec.frame_count for rec, _ in decompressed_chunks)
    fps = config.fps or manifest.source.fps or 30.0

    if config.output_format == "raw":
        out_path = out_dir / "restored.raw"
        if is_rgb:
            stacked = [
                np.stack([vols["R"], vols["G"], vols["B"]], axis=-1) for _, vols in decompressed_chunks
            ]
            full = np.concatenate(stacked, axis=0).astype(np.float32)
        else:
            stacked = [vols[rec.channels[0]] for rec, vols in decompressed_chunks]
            full = np.concatenate(stacked, axis=0).astype(np.float32)
        full.tofile(out_path)
        _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": "Restored float32 RAW."})
        return {
            "restore_id": restore_id,
            "run_id": manifest.run_id,
            "format": "raw",
            "frames": total_frames,
            "fps": float(fps),
            "shape": list(full.shape),
            "output_path": str(out_path),
        }

    # Build anchored uint8 frames (for MP4/PNG) or 16-bit/8-bit frames (for TIFF)
    if config.output_format == "mp4":
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to restore as MP4.")
        u8_parts: list[np.ndarray] = []
        for rec, vols in decompressed_chunks:
            if is_rgb:
                r = anchor_normalize_to_uint8(vols["R"], rec.ref_min.get("R", 0.0), rec.ref_max.get("R", 255.0))
                g = anchor_normalize_to_uint8(vols["G"], rec.ref_min.get("G", 0.0), rec.ref_max.get("G", 255.0))
                b = anchor_normalize_to_uint8(vols["B"], rec.ref_min.get("B", 0.0), rec.ref_max.get("B", 255.0))
                u8_parts.append(np.stack([r, g, b], axis=-1))
            else:
                ch = rec.channels[0]
                u8_parts.append(
                    anchor_normalize_to_uint8(vols[ch], rec.ref_min.get(ch, 0.0), rec.ref_max.get(ch, 255.0))
                )
        frames_u8 = np.concatenate(u8_parts, axis=0)
        out_path = out_dir / "restored.mp4"
        res = encode_mp4_from_frames(ffmpeg, frames_u8, fps, out_path, is_rgb=is_rgb)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg MP4 restore failed: {res.stderr}")
        _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": "Restored MP4."})
        return {
            "restore_id": restore_id,
            "run_id": manifest.run_id,
            "format": "mp4",
            "frames": total_frames,
            "fps": float(fps),
            "output_path": str(out_path),
        }

    # Image sequence (tiff or png) -> write frames and bundle zip
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ext = "tif" if config.output_format == "tiff" else "png"
    preserve_16 = config.output_format == "tiff" and manifest.source.bit_depth > 8 and not manifest.config.normalize_01
    frame_counter = 0
    for rec, vols in decompressed_chunks:
        for i in range(rec.frame_count):
            fname = frames_dir / f"frame_{frame_counter:06d}.{ext}"
            if is_rgb:
                r = anchor_normalize_to_uint8(vols["R"][i], rec.ref_min.get("R", 0.0), rec.ref_max.get("R", 255.0))
                g = anchor_normalize_to_uint8(vols["G"][i], rec.ref_min.get("G", 0.0), rec.ref_max.get("G", 255.0))
                b = anchor_normalize_to_uint8(vols["B"][i], rec.ref_min.get("B", 0.0), rec.ref_max.get("B", 255.0))
                bgr = np.stack([b, g, r], axis=-1)
                cv2.imwrite(str(fname), bgr)
            else:
                ch = rec.channels[0]
                if preserve_16:
                    img16 = np.clip(np.rint(vols[ch][i]), 0, 65535).astype(np.uint16)
                    cv2.imwrite(str(fname), img16)
                else:
                    img8 = anchor_normalize_to_uint8(vols[ch][i], rec.ref_min.get(ch, 0.0), rec.ref_max.get(ch, 255.0))
                    cv2.imwrite(str(fname), img8)
            frame_counter += 1

    zip_path = out_dir / f"restored_frames_{ext}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(frames_dir.glob(f"*.{ext}")):
            zf.write(fp, arcname=fp.name)

    _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": f"Restored {frame_counter} {ext.upper()} frames."})
    return {
        "restore_id": restore_id,
        "run_id": manifest.run_id,
        "format": config.output_format,
        "frames": frame_counter,
        "fps": float(fps),
        "frames_dir": str(frames_dir),
        "output_path": str(zip_path),
    }


def _batch_worker(item_json: str, settings_dict: dict[str, Any], omp_threads: int) -> dict[str, Any]:
    cfg = PipelineConfig.model_validate_json(item_json)
    cfg = cfg.model_copy(update={"manual_workers": 1, "manual_omp_threads": omp_threads})
    settings = AppSettings(
        sperr3d_path=settings_dict["sperr3d_path"],
        ffmpeg_path=settings_dict["ffmpeg_path"],
        runs_dir=Path(settings_dict["runs_dir"]),
        uploads_dir=Path(settings_dict["uploads_dir"]),
    )
    manifest = run_single_pipeline(cfg, settings)
    return {
        "run_id": manifest.run_id,
        "source_path": cfg.source_path,
        "band_tag": cfg.band_tag,
        "status": "completed",
        "raw_metrics": manifest.raw_metrics.model_dump() if manifest.raw_metrics else None,
        "video_metrics": manifest.video_metrics.model_dump() if manifest.video_metrics else None,
        "stage_throughputs": [s.model_dump() for s in manifest.stage_throughputs],
    }


def run_batch_pipeline(
    config: BatchConfig,
    settings: AppSettings,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if not config.items:
        raise ValueError("Batch queue is empty.")
    _require_sperr3d(settings)

    hw = probe_hardware()
    # Inspect items to determine worst-case chunk working set for Roofline planning
    max_h, max_w, max_ch, max_chunk = 480, 640, 1, 100
    for item in config.items:
        try:
            meta = inspect_source(item.source_path, raw_override=item.raw_override)
            max_h = max(max_h, meta.height or 480)
            max_w = max(max_w, meta.width or 640)
            ch = 3 if (item.color_mode == "rgb" and meta.channels >= 3) else 1
            max_ch = max(max_ch, ch)
            max_chunk = max(max_chunk, item.chunk_size)
        except Exception:
            pass

    plan = plan_roofline_concurrency(
        hw=hw,
        num_tasks=len(config.items),
        chunk_frames=max_chunk,
        height=max_h,
        width=max_w,
        channels=max_ch,
        ram_budget_fraction=config.ram_budget_fraction,
        max_io_workers=config.max_io_workers,
        manual_workers=config.manual_workers,
        manual_omp_threads=config.manual_omp_threads,
    )

    settings_dict = {
        "sperr3d_path": settings.sperr3d_path,
        "ffmpeg_path": settings.ffmpeg_path,
        "runs_dir": str(settings.runs_dir),
        "uploads_dir": str(settings.uploads_dir),
    }

    _emit(
        progress_cb,
        {
            "stage": "batch_dispatch",
            "progress": 0.05,
            "message": f"Dispatching {len(config.items)} items across {plan.workers} workers × {plan.omp_threads} OMP threads ({plan.bottleneck})...",
            "roofline_plan": plan.model_dump(),
        },
    )

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    completed_count = 0
    failed_count = 0

    import multiprocessing

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=plan.workers, mp_context=mp_ctx) as pool:
        future_to_item = {
            pool.submit(_batch_worker, item.model_dump_json(), settings_dict, plan.omp_threads): item
            for item in config.items
        }
        for fut in as_completed(future_to_item):
            item = future_to_item[fut]
            try:
                res = fut.result()
                results.append(res)
                completed_count += 1
            except Exception as exc:
                failed_count += 1
                results.append(
                    {
                        "run_id": None,
                        "source_path": item.source_path,
                        "band_tag": item.band_tag,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
            done = completed_count + failed_count
            _emit(
                progress_cb,
                {
                    "stage": "batch_running",
                    "progress": 0.05 + 0.90 * (done / len(config.items)),
                    "message": f"Batch progress: {done}/{len(config.items)} finished ({failed_count} failed).",
                    "completed": completed_count,
                    "failed": failed_count,
                },
            )

    elapsed = time.perf_counter() - t0
    ok_metrics = [r["raw_metrics"] for r in results if r.get("status") == "completed" and r.get("raw_metrics")]
    total_raw = sum(m["total_raw_size"] for m in ok_metrics)
    total_stream = sum(m["total_stream_size"] for m in ok_metrics)
    total_source = sum(m["source_file_size"] for m in ok_metrics)
    agg_ratio = float(total_raw) / float(max(1, total_stream)) if ok_metrics else 1.0
    agg_reduction = (1.0 - float(total_stream) / float(max(1, total_raw))) * 100.0 if ok_metrics else 0.0
    agg_maxae = max((m["maxae"] for m in ok_metrics), default=0.0)
    pwe_flags = [m["pwe_passed"] for m in ok_metrics if m.get("pwe_passed") is not None]
    agg_pwe_passed = all(pwe_flags) if pwe_flags else None

    aggregate = {
        "total_source_bytes": total_source,
        "total_raw_bytes": total_raw,
        "total_stream_bytes": total_stream,
        "compression_ratio": round(agg_ratio, 4),
        "size_reduction_pct": round(agg_reduction, 2),
        "maxae": agg_maxae,
        "pwe_passed": agg_pwe_passed,
        "elapsed_sec": round(elapsed, 4),
    }

    _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": "Batch pipeline complete."})
    return {
        "batch_id": _make_run_id("batch"),
        "completed": completed_count,
        "failed": failed_count,
        "hardware": hw.model_dump(),
        "roofline_plan": plan.model_dump(),
        "aggregate": aggregate,
        "items": results,
    }


def _is_manifest_json(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".json":
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, dict) and "run_id" in data and "chunks" in data and "source" in data


def _is_archive_zip(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".zip":
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return any(Path(name).name == "manifest.json" for name in zf.namelist())
    except Exception:
        return False


def discover_archives(folder: str | Path) -> list[Path]:
    """Recursively discover SPERR archive `.zip` files and manifest `.json` files in `folder`."""
    root = Path(folder).expanduser().resolve()
    if root.is_file():
        return [root] if (_is_archive_zip(root) or _is_manifest_json(root)) else []
    if not root.is_dir():
        raise FileNotFoundError(f"Archive folder not found: {root}")

    found: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        low = p.suffix.lower()
        if low == ".zip" and _is_archive_zip(p):
            found.append(p)
        elif low == ".json" and _is_manifest_json(p):
            found.append(p)
    return found


def _batch_restore_worker(cfg_json: str, settings_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = RestoreConfig.model_validate_json(cfg_json)
    settings = AppSettings(
        sperr3d_path=settings_dict["sperr3d_path"],
        ffmpeg_path=settings_dict["ffmpeg_path"],
        runs_dir=Path(settings_dict["runs_dir"]),
        uploads_dir=Path(settings_dict["uploads_dir"]),
    )
    res = restore_archive(cfg, settings)
    return {
        "manifest_path": cfg.manifest_path,
        "status": "completed",
        **res,
    }


def run_batch_restore(
    config: BatchRestoreConfig,
    settings: AppSettings,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Restore a batch of SPERR archives (`.zip` or separated `manifest.json` + `.stream` pool)."""
    if not config.manifest_paths:
        raise ValueError("Batch restore queue is empty.")
    _require_sperr3d(settings)

    hw = probe_hardware()
    plan = plan_roofline_concurrency(
        hw=hw,
        num_tasks=len(config.manifest_paths),
        chunk_frames=100,
        height=480,
        width=640,
        channels=1,
        ram_budget_fraction=config.ram_budget_fraction,
        max_io_workers=config.max_io_workers,
        manual_workers=config.manual_workers,
        manual_omp_threads=config.manual_omp_threads,
    )

    settings_dict = {
        "sperr3d_path": settings.sperr3d_path,
        "ffmpeg_path": settings.ffmpeg_path,
        "runs_dir": str(settings.runs_dir),
        "uploads_dir": str(settings.uploads_dir),
    }

    item_cfgs = [
        RestoreConfig(
            manifest_path=mp,
            output_format=config.output_format,
            output_dir=config.output_dir,
            chunk_indices=config.chunk_indices,
            fps=config.fps,
            stream_dir=config.stream_dir,
            verify_integrity=config.verify_integrity,
        )
        for mp in config.manifest_paths
    ]

    _emit(
        progress_cb,
        {
            "stage": "batch_restore_dispatch",
            "progress": 0.05,
            "message": f"Restoring {len(item_cfgs)} archives across {plan.workers} workers ({plan.bottleneck})...",
            "roofline_plan": plan.model_dump(),
        },
    )

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    completed_count = 0
    failed_count = 0

    if plan.workers <= 1 or len(item_cfgs) == 1:
        for idx, icfg in enumerate(item_cfgs):
            try:
                res = _batch_restore_worker(icfg.model_dump_json(), settings_dict)
                results.append(res)
                completed_count += 1
            except Exception as exc:
                failed_count += 1
                results.append(
                    {
                        "manifest_path": icfg.manifest_path,
                        "run_id": None,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
            done = idx + 1
            _emit(
                progress_cb,
                {
                    "stage": "batch_restore_running",
                    "progress": 0.05 + 0.90 * (done / len(item_cfgs)),
                    "message": f"Batch restore: {done}/{len(item_cfgs)} finished ({failed_count} failed).",
                    "completed": completed_count,
                    "failed": failed_count,
                },
            )
    else:
        import multiprocessing

        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=plan.workers, mp_context=mp_ctx) as pool:
            future_to_cfg = {
                pool.submit(_batch_restore_worker, icfg.model_dump_json(), settings_dict): icfg
                for icfg in item_cfgs
            }
            for fut in as_completed(future_to_cfg):
                icfg = future_to_cfg[fut]
                try:
                    res = fut.result()
                    results.append(res)
                    completed_count += 1
                except Exception as exc:
                    failed_count += 1
                    results.append(
                        {
                            "manifest_path": icfg.manifest_path,
                            "run_id": None,
                            "status": "failed",
                            "error": str(exc),
                        }
                    )
                done = completed_count + failed_count
                _emit(
                    progress_cb,
                    {
                        "stage": "batch_restore_running",
                        "progress": 0.05 + 0.90 * (done / len(item_cfgs)),
                        "message": f"Batch restore: {done}/{len(item_cfgs)} finished ({failed_count} failed).",
                        "completed": completed_count,
                        "failed": failed_count,
                    },
                )

    elapsed = time.perf_counter() - t0
    _emit(progress_cb, {"stage": "completed", "progress": 1.0, "message": "Batch restore complete."})
    return {
        "batch_restore_id": _make_run_id("brestore"),
        "completed": completed_count,
        "failed": failed_count,
        "elapsed_sec": round(elapsed, 4),
        "roofline_plan": plan.model_dump(),
        "items": results,
    }