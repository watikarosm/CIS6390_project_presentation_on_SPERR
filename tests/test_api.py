from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from sperr_ui.app import create_app
from sperr_ui.config import AppSettings, discover_ffmpeg, discover_sperr3d, save_settings


def _make_norpix_seq(path: Path, frames: int = 12, width: int = 32, height: int = 24) -> None:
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
    with path.open("wb") as f:
        f.write(header)
        for i in range(frames):
            wave = 3000.0 + 1200.0 * np.sin(xx + 0.25 * i) * np.cos(yy + 0.1 * i)
            frame = np.clip(wave, 0, 16383).astype(np.uint16)
            f.write(frame.tobytes())
            f.write(b"\x00" * 8)


def _poll_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_health_hardware_inspect_run_purge_rehydrate(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    sperr3d = discover_sperr3d(repo_root)
    ffmpeg = discover_ffmpeg()
    assert sperr3d is not None and sperr3d.exists()
    assert ffmpeg is not None and ffmpeg.exists()

    work_root = tmp_path / "app_root"
    work_root.mkdir()
    save_settings(
        work_root,
        AppSettings(
            sperr3d_path=str(sperr3d),
            ffmpeg_path=str(ffmpeg),
            runs_dir=work_root / "runs",
            uploads_dir=work_root / "uploads",
        ),
    )

    app = create_app(repo_root=work_root)
    client = TestClient(app)

    # 1. Health & Hardware
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["sperr3d_ok"] is True

    hw = client.get("/api/hardware")
    assert hw.status_code == 200
    assert hw.json()["physical_cores"] >= 1
    assert hw.json()["available_ram_bytes"] > 0

    # 2. Inspect synthetic NorPix .seq
    seq_path = tmp_path / "swir_api.seq"
    _make_norpix_seq(seq_path, frames=12, width=32, height=24)

    ins = client.post("/api/inspect", json={"path": str(seq_path)})
    assert ins.status_code == 200
    meta = ins.json()
    assert meta["source_type"] == "norpix_seq"
    assert meta["bit_depth"] == 14
    assert meta["frame_count"] == 12

    # 3. Start run job and poll to completion
    run_req = {
        "source_path": str(seq_path),
        "band_tag": "SWIR",
        "color_mode": "grayscale",
        "chunk_size": 6,
        "sperr_mode": "pwe",
        "sperr_value": 1e-2,
        "decompress_scope": "all",
        "build_mp4": True,
    }
    start = client.post("/api/runs", json=run_req)
    assert start.status_code == 200
    job = _poll_job(client, start.json()["job_id"])
    assert job["status"] == "completed", job.get("error")
    run_id = job["result"]["run_id"]

    # Frame heatmap, pixel readout, CSV export
    fr = client.get(f"/api/runs/{run_id}/frame?index=0&view=heatmap&colormap=inferno")
    assert fr.status_code == 200
    assert fr.headers["content-type"].startswith("image/png")
    assert fr.content[:4] == b"\x89PNG"

    px = client.get(f"/api/runs/{run_id}/pixel?index=0&x=2&y=2")
    assert px.status_code == 200
    assert px.json()["channels"]["gray"]["abs_err"] <= 0.02

    csv_resp = client.get(f"/api/runs/{run_id}/export/csv")
    assert csv_resp.status_code == 200
    assert "SPERR_RAW_SUMMARY" in csv_resp.text

    # 4. Purge temporary .raw -> 409 on frame inspect -> Rehydrate -> 200 again
    purge = client.post(f"/api/runs/{run_id}/purge-raw")
    assert purge.status_code == 200
    assert purge.json()["bytes_reclaimed"] > 0

    fr_purged = client.get(f"/api/runs/{run_id}/frame?index=0&view=orig")
    assert fr_purged.status_code == 409
    assert fr_purged.json()["detail"] == "raw_files_purged"
    assert fr_purged.json()["can_rehydrate"] is True

    rehyd = client.post(f"/api/runs/{run_id}/rehydrate")
    assert rehyd.status_code == 200
    fr_restored = client.get(f"/api/runs/{run_id}/frame?index=0&view=orig")
    assert fr_restored.status_code == 200
    assert fr_restored.content[:4] == b"\x89PNG"


def test_frontend_escapes_dynamic_html_fields():
    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "sperr_ui" / "static" / "app.js").read_text(encoding="utf-8")
    assert "function escapeHtml(" in js
    assert "escapeHtml(item.source_path)" in js
    assert "escapeHtml(e.name)" in js
    assert "escapeHtml(res.output_path)" in js


def test_frontend_has_mouseover_tooltips():
    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "sperr_ui" / "static" / "index.html").read_text(encoding="utf-8")
    js = (repo_root / "sperr_ui" / "static" / "app.js").read_text(encoding="utf-8")
    css = (repo_root / "sperr_ui" / "static" / "styles.css").read_text(encoding="utf-8")
    assert html.count("data-tip=") >= 45
    assert "function initTooltips(" in js
    assert ".ui-tooltip" in css