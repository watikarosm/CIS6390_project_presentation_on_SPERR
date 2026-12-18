from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppSettings:
    sperr3d_path: str | None
    ffmpeg_path: str | None
    runs_dir: Path
    uploads_dir: Path


def _settings_file(repo_root: Path) -> Path:
    return repo_root / "runs" / "settings.json"


def _existing_file(raw: str | Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.is_file():
        return p
    return None


def discover_sperr3d(repo_root: Path) -> Path | None:
    env_path = _existing_file(os.environ.get("SPERR3D_PATH"))
    if env_path is not None:
        return env_path

    sf = _settings_file(repo_root)
    if sf.is_file():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            saved = _existing_file(data.get("sperr3d_path"))
            if saved is not None:
                return saved
        except (OSError, json.JSONDecodeError):
            pass

    candidates = [
        repo_root / "build" / "sperr" / "bin" / "sperr3d",
        repo_root / "build" / "sperr" / "bin" / "sperr3d.exe",
        repo_root / "build" / "sperr" / "bin" / "Release" / "sperr3d.exe",
        repo_root / "build_vs2022" / "bin" / "Release" / "sperr3d.exe",
        repo_root / "build_vs2022_tests" / "bin" / "Release" / "sperr3d.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    which = shutil.which("sperr3d")
    return Path(which) if which else None


def discover_ffmpeg() -> Path | None:
    env_path = _existing_file(os.environ.get("FFMPEG_PATH"))
    if env_path is not None:
        return env_path
    which = shutil.which("ffmpeg")
    return Path(which) if which else None


def load_settings(repo_root: Path) -> AppSettings:
    repo_root = Path(repo_root).resolve()
    runs_dir = repo_root / "runs"
    uploads_dir = repo_root / "uploads"

    sperr3d_path: str | None = None
    ffmpeg_path: str | None = None

    sf = _settings_file(repo_root)
    if sf.is_file():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            sperr3d_path = data.get("sperr3d_path") or None
            ffmpeg_path = data.get("ffmpeg_path") or None
            if data.get("runs_dir"):
                runs_dir = Path(data["runs_dir"])
            if data.get("uploads_dir"):
                uploads_dir = Path(data["uploads_dir"])
        except (OSError, json.JSONDecodeError):
            pass

    if not sperr3d_path:
        found = discover_sperr3d(repo_root)
        sperr3d_path = str(found) if found else None
    if not ffmpeg_path:
        found_ff = discover_ffmpeg()
        ffmpeg_path = str(found_ff) if found_ff else None

    return AppSettings(
        sperr3d_path=sperr3d_path,
        ffmpeg_path=ffmpeg_path,
        runs_dir=runs_dir,
        uploads_dir=uploads_dir,
    )


def save_settings(repo_root: Path, settings: AppSettings) -> AppSettings:
    repo_root = Path(repo_root).resolve()
    sf = _settings_file(repo_root)
    sf.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sperr3d_path": settings.sperr3d_path,
        "ffmpeg_path": settings.ffmpeg_path,
        "runs_dir": str(settings.runs_dir),
        "uploads_dir": str(settings.uploads_dir),
    }
    sf.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return settings