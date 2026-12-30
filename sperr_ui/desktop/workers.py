"""Background QThread workers and spawn-safe batch execution for the wesperr desktop GUI."""

from __future__ import annotations

import multiprocessing
import queue as queue_mod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal

from sperr_ui.config import AppSettings
from sperr_ui.models import BatchConfig, BatchRestoreConfig

_ACTIVE_WORKERS: set[tuple[QThread, QObject]] = set()


class TaskWorker(QObject):
    """Generic QObject worker that executes `fn(progress_cb)` on a background QThread."""

    progress = Signal(dict)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[Callable[[dict[str, Any]], None]], Any]) -> None:
        super().__init__()
        self._fn = fn

    def _emit_progress(self, payload: dict[str, Any]) -> None:
        if isinstance(payload, dict):
            self.progress.emit(dict(payload))

    def run(self) -> None:
        try:
            result = self._fn(self._emit_progress)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.finished.emit(result)


def start_worker(
    parent: QObject | None,
    fn: Callable[[Callable[[dict[str, Any]], None]], Any],
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_finished: Callable[[Any], None] | None = None,
    on_failed: Callable[[str], None] | None = None,
) -> tuple[QThread, TaskWorker]:
    """Launch `fn(progress_cb)` on a dedicated QThread with safe lifecycle cleanup."""
    thread = QThread(parent)
    worker = TaskWorker(fn)
    worker.moveToThread(thread)

    pair = (thread, worker)
    _ACTIVE_WORKERS.add(pair)

    if on_progress is not None:
        worker.progress.connect(on_progress)
    if on_finished is not None:
        worker.finished.connect(on_finished)
    if on_failed is not None:
        worker.failed.connect(on_failed)

    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    worker.failed.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.started.connect(worker.run)

    def _cleanup() -> None:
        _ACTIVE_WORKERS.discard(pair)
        worker.deleteLater()

    thread.finished.connect(_cleanup)
    thread.start()
    return thread, worker


def _spawned_batch_entry(
    config_json: str,
    settings_dict: dict[str, Any],
    out_queue: Any,
) -> None:
    """Top-level picklable entrypoint executed in a fresh `spawn` child process."""
    try:
        from sperr_ui.pipeline import run_batch_pipeline

        cfg = BatchConfig.model_validate_json(config_json)
        settings = AppSettings(
            sperr3d_path=settings_dict["sperr3d_path"],
            ffmpeg_path=settings_dict["ffmpeg_path"],
            runs_dir=Path(settings_dict["runs_dir"]),
            uploads_dir=Path(settings_dict["uploads_dir"]),
        )

        def _cb(payload: dict[str, Any]) -> None:
            try:
                out_queue.put(("progress", dict(payload)))
            except Exception:
                pass

        res = run_batch_pipeline(cfg, settings, progress_cb=_cb)
        out_queue.put(("result", res))
    except Exception as exc:
        try:
            out_queue.put(("error", str(exc)))
        except Exception:
            pass


def run_batch_in_spawned_process(
    config: BatchConfig,
    settings: AppSettings,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run `run_batch_pipeline` via `spawn` multiprocessing so `fork()` never runs inside Qt."""
    ctx = multiprocessing.get_context("spawn")
    out_queue = ctx.Queue()
    settings_dict = {
        "sperr3d_path": settings.sperr3d_path,
        "ffmpeg_path": settings.ffmpeg_path,
        "runs_dir": str(settings.runs_dir),
        "uploads_dir": str(settings.uploads_dir),
    }

    proc = ctx.Process(
        target=_spawned_batch_entry,
        args=(config.model_dump_json(), settings_dict, out_queue),
        daemon=False,
    )
    proc.start()

    final_result: dict[str, Any] | None = None
    final_error: str | None = None

    try:
        while True:
            try:
                kind, payload = out_queue.get(timeout=0.1)
            except queue_mod.Empty:
                if not proc.is_alive():
                    break
                continue

            if kind == "progress":
                if progress_cb is not None and isinstance(payload, dict):
                    progress_cb(payload)
            elif kind == "result":
                final_result = payload
                break
            elif kind == "error":
                final_error = str(payload)
                break
    finally:
        proc.join(timeout=10.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        out_queue.close()
        out_queue.join_thread()

    if final_error is not None:
        raise RuntimeError(final_error)
    if final_result is None:
        raise RuntimeError(f"Spawned batch worker exited unexpectedly (exitcode={proc.exitcode})")
    return final_result


def _spawned_batch_restore_entry(
    config_json: str,
    settings_dict: dict[str, Any],
    out_queue: Any,
) -> None:
    """Top-level picklable entrypoint for batch restore in a fresh `spawn` child process."""
    try:
        from sperr_ui.pipeline import run_batch_restore

        cfg = BatchRestoreConfig.model_validate_json(config_json)
        settings = AppSettings(
            sperr3d_path=settings_dict["sperr3d_path"],
            ffmpeg_path=settings_dict["ffmpeg_path"],
            runs_dir=Path(settings_dict["runs_dir"]),
            uploads_dir=Path(settings_dict["uploads_dir"]),
        )

        def _cb(payload: dict[str, Any]) -> None:
            try:
                out_queue.put(("progress", dict(payload)))
            except Exception:
                pass

        res = run_batch_restore(cfg, settings, progress_cb=_cb)
        out_queue.put(("result", res))
    except Exception as exc:
        try:
            out_queue.put(("error", str(exc)))
        except Exception:
            pass


def run_batch_restore_in_spawned_process(
    config: BatchRestoreConfig,
    settings: AppSettings,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run `run_batch_restore` via `spawn` multiprocessing so `fork()` never runs inside Qt."""
    ctx = multiprocessing.get_context("spawn")
    out_queue = ctx.Queue()
    settings_dict = {
        "sperr3d_path": settings.sperr3d_path,
        "ffmpeg_path": settings.ffmpeg_path,
        "runs_dir": str(settings.runs_dir),
        "uploads_dir": str(settings.uploads_dir),
    }

    proc = ctx.Process(
        target=_spawned_batch_restore_entry,
        args=(config.model_dump_json(), settings_dict, out_queue),
        daemon=False,
    )
    proc.start()

    final_result: dict[str, Any] | None = None
    final_error: str | None = None

    try:
        while True:
            try:
                kind, payload = out_queue.get(timeout=0.1)
            except queue_mod.Empty:
                if not proc.is_alive():
                    break
                continue

            if kind == "progress":
                if progress_cb is not None and isinstance(payload, dict):
                    progress_cb(payload)
            elif kind == "result":
                final_result = payload
                break
            elif kind == "error":
                final_error = str(payload)
                break
    finally:
        proc.join(timeout=10.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        out_queue.close()
        out_queue.join_thread()

    if final_error is not None:
        raise RuntimeError(final_error)
    if final_result is None:
        raise RuntimeError(f"Spawned batch restore worker exited unexpectedly (exitcode={proc.exitcode})")
    return final_result