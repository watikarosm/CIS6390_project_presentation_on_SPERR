from pathlib import Path
from sperr_ui.config import AppSettings, discover_sperr3d, load_settings, save_settings


def test_discover_sperr3d_prefers_env_and_local_build(tmp_path: Path, monkeypatch):
    fake_bin = tmp_path / "build" / "sperr" / "bin" / "sperr3d"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)
    monkeypatch.delenv("SPERR3D_PATH", raising=False)
    assert discover_sperr3d(tmp_path) == fake_bin

    env_bin = tmp_path / "custom_sperr3d"
    env_bin.write_text("#!/bin/sh\n")
    env_bin.chmod(0o755)
    monkeypatch.setenv("SPERR3D_PATH", str(env_bin))
    assert discover_sperr3d(tmp_path) == env_bin


def test_settings_roundtrip(tmp_path: Path):
    s = AppSettings(
        sperr3d_path="/opt/sperr3d",
        ffmpeg_path="/usr/bin/ffmpeg",
        runs_dir=tmp_path / "runs",
        uploads_dir=tmp_path / "uploads",
    )
    save_settings(tmp_path, s)
    loaded = load_settings(tmp_path)
    assert loaded.sperr3d_path == "/opt/sperr3d"
    assert loaded.ffmpeg_path == "/usr/bin/ffmpeg"