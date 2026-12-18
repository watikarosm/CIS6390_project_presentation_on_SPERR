from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any


class JobManager:
    """Thread-safe background job tracker for pipeline, batch, sweep, and restore tasks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def submit(
        self,
        kind: str,
        fn: Callable[[Callable[[dict[str, Any]], None]], Any],
    ) -> dict[str, Any]:
        job_id = f"{kind}_{uuid.uuid4().hex[:10]}"
        record: dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "message": "Queued...",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "result": None,
            "error": None,
            "extra": {},
        }
        with self._lock:
            self._jobs[job_id] = record

        def _progress(update: dict[str, Any]) -> None:
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is None:
                    return
                rec["updated_at"] = datetime.now(timezone.utc).isoformat()
                if "stage" in update:
                    rec["stage"] = update["stage"]
                if "progress" in update:
                    rec["progress"] = float(update["progress"])
                if "message" in update:
                    rec["message"] = str(update["message"])
                for k, v in update.items():
                    if k not in ("stage", "progress", "message"):
                        rec["extra"][k] = v

        def _runner() -> None:
            with self._lock:
                rec = self._jobs[job_id]
                rec["status"] = "running"
                rec["stage"] = "running"
                rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            try:
                result = fn(_progress)
                with self._lock:
                    rec = self._jobs[job_id]
                    rec["status"] = "completed"
                    rec["stage"] = "completed"
                    rec["progress"] = 1.0
                    rec["message"] = rec.get("message") or "Completed."
                    rec["result"] = result
                    rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    rec = self._jobs[job_id]
                    rec["status"] = "failed"
                    rec["stage"] = "failed"
                    rec["error"] = str(exc)
                    rec["message"] = f"Failed: {exc}"
                    rec["updated_at"] = datetime.now(timezone.utc).isoformat()

        t = threading.Thread(target=_runner, name=f"job-{job_id}", daemon=True)
        t.start()
        return self.get(job_id) or record

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            return dict(rec)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._jobs.values()]