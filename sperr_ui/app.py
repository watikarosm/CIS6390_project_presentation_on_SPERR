from __future__ import annotations

import io
import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sperr_ui.config import AppSettings, discover_ffmpeg, discover_sperr3d, load_settings, save_settings
from sperr_ui.jobs import JobManager
from sperr_ui.metrics import export_metrics_csv
from sperr_ui.models import (
    BatchConfig,
    PipelineConfig,
    RawSeqGeometry,
    RestoreConfig,
    RunManifest,
    SweepConfig,
)
from sperr_ui.pipeline import (
    purge_run_raw_files,
    rehydrate_run_from_streams,
    restore_archive,
    run_accuracy_sweep,
    run_batch_pipeline,
    run_single_pipeline,
)
from sperr_ui.recommender import load_observations, recommend_config
from sperr_ui.roofline import plan_roofline_concurrency, probe_hardware
from sperr_ui.sources import IMAGE_EXTS, VIDEO_EXTS, inspect_source
from sperr_ui.sperr_runner import anchor_normalize_to_uint8, probe_sperr3d_version
from sperr_ui.viewer import RawFilesPurgedError, read_pixel_values, render_frame_png


class SettingsUpdate(BaseModel):
    sperr3d_path: str | None = None
    ffmpeg_path: str | None = None


class InspectRequest(BaseModel):
    path: str
    raw_override: RawSeqGeometry | None = None


class RecommendRequest(BaseModel):
    path: str
    band_tag: str = "Visible"
    color_mode: str = "grayscale"
    priority: str = "balanced"
    raw_override: RawSeqGeometry | None = None


class RooflinePlanRequest(BaseModel):
    num_tasks: int = Field(1, ge=1)
    chunk_frames: int = Field(100, ge=1)
    height: int = Field(480, ge=1)
    width: int = Field(640, ge=1)
    channels: int = Field(1, ge=1)
    ram_budget_fraction: float = Field(0.60, gt=0.05, le=0.95)
    max_io_workers: int = Field(4, ge=1)
    manual_workers: int | None = None
    manual_omp_threads: int | None = None


def _load_manifest(runs_dir: Path, run_id: str) -> tuple[Path, RunManifest]:
    safe_id = Path(run_id).name
    run_dir = runs_dir / safe_id
    mp = run_dir / "manifest.json"
    if not mp.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run_dir, RunManifest.model_validate_json(mp.read_text(encoding="utf-8"))


def create_app(repo_root: Path | None = None) -> FastAPI:
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[1]
    app = FastAPI(title="SPERR Media & IR Sequence Compression UI", version="0.1.0")
    jobs = JobManager()

    def _get_settings() -> AppSettings:
        return load_settings(root)

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        s = _get_settings()
        sperr_p = Path(s.sperr3d_path) if s.sperr3d_path else discover_sperr3d(root)
        ff_p = Path(s.ffmpeg_path) if s.ffmpeg_path else discover_ffmpeg()
        sperr_ok = bool(sperr_p and sperr_p.is_file())
        ff_ok = bool(ff_p and ff_p.is_file())
        return {
            "status": "ok",
            "sperr3d_ok": sperr_ok,
            "sperr3d_path": str(sperr_p) if sperr_p else None,
            "sperr3d_version": probe_sperr3d_version(sperr_p) if sperr_ok and sperr_p else None,
            "ffmpeg_ok": ff_ok,
            "ffmpeg_path": str(ff_p) if ff_p else None,
            "repo_root": str(root),
        }

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        s = _get_settings()
        return {
            "sperr3d_path": s.sperr3d_path,
            "ffmpeg_path": s.ffmpeg_path,
            "runs_dir": str(s.runs_dir),
            "uploads_dir": str(s.uploads_dir),
        }

    @app.post("/api/settings")
    def api_update_settings(body: SettingsUpdate) -> dict[str, Any]:
        cur = _get_settings()
        updated = AppSettings(
            sperr3d_path=body.sperr3d_path if body.sperr3d_path is not None else cur.sperr3d_path,
            ffmpeg_path=body.ffmpeg_path if body.ffmpeg_path is not None else cur.ffmpeg_path,
            runs_dir=cur.runs_dir,
            uploads_dir=cur.uploads_dir,
        )
        save_settings(root, updated)
        return {
            "sperr3d_path": updated.sperr3d_path,
            "ffmpeg_path": updated.ffmpeg_path,
            "runs_dir": str(updated.runs_dir),
            "uploads_dir": str(updated.uploads_dir),
        }

    @app.get("/api/hardware")
    def api_hardware() -> dict[str, Any]:
        return probe_hardware().model_dump()

    @app.post("/api/roofline/plan")
    def api_roofline_plan(body: RooflinePlanRequest) -> dict[str, Any]:
        hw = probe_hardware()
        plan = plan_roofline_concurrency(
            hw=hw,
            num_tasks=body.num_tasks,
            chunk_frames=body.chunk_frames,
            height=body.height,
            width=body.width,
            channels=body.channels,
            ram_budget_fraction=body.ram_budget_fraction,
            max_io_workers=body.max_io_workers,
            manual_workers=body.manual_workers,
            manual_omp_threads=body.manual_omp_threads,
        )
        return {"hardware": hw.model_dump(), "plan": plan.model_dump()}

    @app.get("/api/fs/browse")
    def api_fs_browse(path: str | None = Query(default=None)) -> dict[str, Any]:
        target = Path(path).expanduser().resolve() if path else root
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail=f"Directory not found: {target}")

        supported_exts = IMAGE_EXTS | VIDEO_EXTS | {".seq", ".json"}
        entries: list[dict[str, Any]] = []
        try:
            for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if item.name.startswith("."):
                    continue
                is_dir = item.is_dir()
                ext = item.suffix.lower()
                if not is_dir and ext not in supported_exts:
                    continue
                try:
                    size = 0 if is_dir else item.stat().st_size
                except OSError:
                    size = 0
                entries.append(
                    {
                        "name": item.name,
                        "path": str(item),
                        "is_dir": is_dir,
                        "size": size,
                        "ext": ext,
                    }
                )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        parent = str(target.parent) if target.parent != target else None
        return {"current": str(target), "parent": parent, "entries": entries}

    @app.post("/api/upload")
    async def api_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")
        s = _get_settings()
        batch_dir = s.uploads_dir / f"up_{uuid.uuid4().hex[:8]}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []
        for uf in files:
            safe_name = Path(uf.filename or "upload.bin").name
            dest = batch_dir / safe_name
            with dest.open("wb") as out_f:
                shutil.copyfileobj(uf.file, out_f)
            saved_paths.append(dest)

        if len(saved_paths) == 1:
            return {"path": str(saved_paths[0]), "files": [str(saved_paths[0])]}
        return {"path": str(batch_dir), "files": [str(p) for p in saved_paths]}

    @app.post("/api/inspect")
    def api_inspect(body: InspectRequest) -> dict[str, Any]:
        try:
            meta = inspect_source(body.path, raw_override=body.raw_override)
            return meta.model_dump()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/recommend")
    def api_recommend(body: RecommendRequest) -> dict[str, Any]:
        s = _get_settings()
        priority = body.priority if body.priority in ("max_accuracy", "balanced", "max_storage") else "balanced"
        try:
            meta = inspect_source(body.path, raw_override=body.raw_override)
            rec = recommend_config(
                s.runs_dir,
                meta,
                band_tag=body.band_tag,
                color_mode=body.color_mode,
                priority=priority,  # type: ignore[arg-type]
            )
            return rec.model_dump()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/profiles")
    def api_list_profiles() -> list[dict[str, Any]]:
        s = _get_settings()
        return [o.model_dump() for o in load_observations(s.runs_dir)]

    @app.get("/api/runs")
    def api_list_runs() -> list[dict[str, Any]]:
        s = _get_settings()
        if not s.runs_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for child in sorted(s.runs_dir.iterdir(), reverse=True):
            mp = child / "manifest.json"
            if not mp.is_file():
                continue
            try:
                m = RunManifest.model_validate_json(mp.read_text(encoding="utf-8"))
                items.append(
                    {
                        "run_id": m.run_id,
                        "created_at": m.created_at,
                        "band_tag": m.band_tag,
                        "source_path": m.source.path,
                        "source_type": m.source.source_type,
                        "width": m.source.width,
                        "height": m.source.height,
                        "frame_count": m.source.frame_count,
                        "sperr_mode": m.config.sperr_mode,
                        "sperr_value": m.config.sperr_value,
                        "raw_purged": m.raw_purged,
                        "raw_metrics": m.raw_metrics.model_dump() if m.raw_metrics else None,
                    }
                )
            except Exception:
                continue
        return items

    @app.post("/api/runs")
    def api_start_run(body: PipelineConfig) -> dict[str, Any]:
        s = _get_settings()

        def _task(progress_cb: Any) -> dict[str, Any]:
            manifest = run_single_pipeline(body, s, progress_cb=progress_cb)
            return manifest.model_dump()

        job = jobs.submit("run", _task)
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.get("/api/runs/{run_id}")
    def api_get_run(run_id: str) -> dict[str, Any]:
        s = _get_settings()
        _, manifest = _load_manifest(s.runs_dir, run_id)
        return manifest.model_dump()

    @app.post("/api/runs/{run_id}/purge-raw")
    def api_purge_raw(run_id: str) -> dict[str, Any]:
        s = _get_settings()
        run_dir, _ = _load_manifest(s.runs_dir, run_id)
        reclaimed = purge_run_raw_files(run_dir)
        return {"run_id": run_id, "bytes_reclaimed": reclaimed, "raw_purged": True}

    @app.post("/api/runs/{run_id}/rehydrate")
    def api_rehydrate(run_id: str) -> dict[str, Any]:
        s = _get_settings()
        run_dir, _ = _load_manifest(s.runs_dir, run_id)
        try:
            manifest = rehydrate_run_from_streams(run_dir, s)
            return {"run_id": run_id, "raw_purged": manifest.raw_purged, "chunks": len(manifest.chunks)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/frame")
    def api_run_frame(
        run_id: str,
        index: int = Query(0, ge=0),
        view: str = Query("orig"),
        stretch: str = Query("minmax"),
        colormap: str = Query("gray"),
        vmin: float | None = Query(default=None),
        vmax: float | None = Query(default=None),
    ) -> Response:
        s = _get_settings()
        run_dir, manifest = _load_manifest(s.runs_dir, run_id)
        try:
            png = render_frame_png(
                run_dir=run_dir,
                manifest=manifest,
                frame_index=index,
                view=view,
                stretch=stretch,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
            )
            return Response(content=png, media_type="image/png")
        except RawFilesPurgedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "raw_files_purged", "can_rehydrate": True},
            )
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/pixel")
    def api_run_pixel(
        run_id: str,
        index: int = Query(0, ge=0),
        x: int = Query(0, ge=0),
        y: int = Query(0, ge=0),
    ) -> Response:
        s = _get_settings()
        run_dir, manifest = _load_manifest(s.runs_dir, run_id)
        try:
            return JSONResponse(content=read_pixel_values(run_dir, manifest, index, x, y))
        except RawFilesPurgedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "raw_files_purged", "can_rehydrate": True},
            )
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/video/{kind}")
    def api_run_video(run_id: str, kind: str) -> FileResponse:
        s = _get_settings()
        run_dir, manifest = _load_manifest(s.runs_dir, run_id)
        rel = manifest.orig_mp4 if kind == "orig" else (manifest.recon_mp4 if kind == "recon" else None)
        if not rel:
            raise HTTPException(status_code=404, detail=f"Video '{kind}' not available for run {run_id}")
        vp = run_dir / rel
        if not vp.is_file():
            raise HTTPException(status_code=404, detail=f"Video file missing: {vp}")
        return FileResponse(path=str(vp), media_type="video/mp4", filename=f"{run_id}_{kind}.mp4")

    @app.get("/api/runs/{run_id}/export/{kind}")
    def api_run_export(run_id: str, kind: str) -> Response:
        s = _get_settings()
        run_dir, manifest = _load_manifest(s.runs_dir, run_id)

        if kind == "json":
            mp = run_dir / "metrics.json"
            content = mp.read_text(encoding="utf-8") if mp.is_file() else manifest.model_dump_json(indent=2)
            return Response(
                content=content,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{run_id}_metrics.json"'},
            )

        if kind == "csv":
            if manifest.raw_metrics is None:
                raise HTTPException(status_code=404, detail="No RAW metrics available for this run.")
            csv_text = export_metrics_csv(manifest.raw_metrics, manifest.chunk_metrics, manifest.video_metrics)
            return PlainTextResponse(
                content=csv_text,
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{run_id}_metrics.csv"'},
            )

        if kind == "archive":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name in ("manifest.json", "metrics.json"):
                    fp = run_dir / name
                    if fp.is_file():
                        zf.write(fp, arcname=name)
                chunks_dir = run_dir / "chunks"
                if chunks_dir.is_dir():
                    for sp in sorted(chunks_dir.glob("*.stream")):
                        zf.write(sp, arcname=f"chunks/{sp.name}")
            return Response(
                content=buf.getvalue(),
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{run_id}_sperr_archive.zip"'},
            )

        if kind == "mp4":
            if not manifest.recon_mp4 or not (run_dir / manifest.recon_mp4).is_file():
                raise HTTPException(status_code=404, detail="Reconstructed MP4 not available.")
            return FileResponse(
                path=str(run_dir / manifest.recon_mp4),
                media_type="video/mp4",
                filename=f"{run_id}_recon.mp4",
            )

        if kind in ("tiff", "png"):
            res = restore_archive(
                RestoreConfig(manifest_path=str(run_dir / "manifest.json"), output_format=kind),
                s,
            )
            out_p = Path(res["output_path"])
            return FileResponse(
                path=str(out_p),
                media_type="application/zip",
                filename=f"{run_id}_frames_{kind}.zip",
            )

        raise HTTPException(status_code=400, detail=f"Unsupported export kind: {kind}")

    @app.post("/api/batch")
    def api_start_batch(body: BatchConfig) -> dict[str, Any]:
        s = _get_settings()

        def _task(progress_cb: Any) -> dict[str, Any]:
            return run_batch_pipeline(body, s, progress_cb=progress_cb)

        job = jobs.submit("batch", _task)
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.post("/api/sweep")
    def api_start_sweep(body: SweepConfig) -> dict[str, Any]:
        s = _get_settings()

        def _task(progress_cb: Any) -> dict[str, Any]:
            return run_accuracy_sweep(body, s, progress_cb=progress_cb)

        job = jobs.submit("sweep", _task)
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.post("/api/restore")
    def api_start_restore(body: RestoreConfig) -> dict[str, Any]:
        s = _get_settings()

        def _task(progress_cb: Any) -> dict[str, Any]:
            return restore_archive(body, s, progress_cb=progress_cb)

        job = jobs.submit("restore", _task)
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.get("/api/restore/download")
    def api_restore_download(path: str = Query(...)) -> FileResponse:
        s = _get_settings()
        target = Path(path).expanduser().resolve()
        runs_root = s.runs_dir.resolve()
        if not target.is_file() or runs_root not in target.parents:
            raise HTTPException(status_code=404, detail="Restored file not found.")
        return FileResponse(path=str(target), filename=target.name)

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        rec = jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return rec

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(static_dir / "index.html"))

    return app