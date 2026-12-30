from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from sperr_ui.desktop.theme import DARK_STYLESHEET, fmt_bytes, fmt_clock
from sperr_ui.desktop.transport import (
    DISPLAY_FPS_PRESETS,
    SPEED_PRESETS,
    PlaybackClock,
    TransportBar,
)


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test_desktop_ui"])
    return app


def test_theme_formatters():
    assert isinstance(DARK_STYLESHEET, str) and "QMainWindow" in DARK_STYLESHEET
    assert fmt_bytes(0) == "0 B"
    assert fmt_bytes(1024) == "1.00 KB"
    assert fmt_bytes(1024 * 1024) == "1.00 MB"
    assert fmt_bytes(None) == "—"
    assert fmt_clock(0.0) == "00:00.0"
    assert fmt_clock(65.4) == "01:05.4"


def test_playback_clock_1000fps_realtime_and_all_frames():
    assert 30.0 in DISPLAY_FPS_PRESETS and 0.0 in DISPLAY_FPS_PRESETS
    assert 1.0 in SPEED_PRESETS

    clock = PlaybackClock()
    clock.configure(frame_count=2000, source_fps=1000.0)
    clock.display_fps = 30.0
    clock.speed = 1.0
    clock.mode = "realtime"
    clock.is_playing = True

    # Sub-cadence tick (< 33.3ms) does not emit a frame yet
    assert clock.advance(0.016) is None
    # Completing 33.3ms tick jumps ~33 frames at 1000 fps
    idx = clock.advance(0.018)
    assert idx is not None and 30 <= idx <= 36

    # All-Frames slow-mo steps exactly +1 per capped display tick
    clock.mode = "all_frames"
    clock.seek(10)
    assert clock.advance(0.016) is None
    assert clock.advance(0.020) == 11
    assert clock.step(-1) == 10
    assert clock.seek(9999) == 1999


def test_transport_bar_widget_controls(qapp):
    bar = TransportBar()
    bar.configure(frame_count=100, source_fps=1000.0)
    seen: list[int] = []
    bar.frame_changed.connect(seen.append)
    bar.step_frames(5)
    assert bar.clock.frame_index == 5
    assert seen[-1] == 5
    assert bar.toggle_mode() == "all_frames"
    bar.pause()
    bar.close()


def test_flir_seq_source_reads_real_fps_and_slow_speed_works(qapp):
    from pathlib import Path
    from sperr_ui.sources import inspect_source

    sample = Path(__file__).resolve().parents[1] / "samples" / "SampleSEQ.seq"
    if sample.is_file():
        meta = inspect_source(sample, with_preflight=False)
        assert 0.5 <= meta.fps <= 2.0, f"Expected ~1.0 fps from FLIR timestamps, got {meta.fps}"

    # Verify speed changes scale realtime playback and allow sub-1-fps all_frames slow-mo
    clock = PlaybackClock()
    clock.configure(frame_count=100, source_fps=1.0)
    clock.mode = "realtime"
    clock.is_playing = True
    clock.speed = 0.5
    # At 1.0 fps * 0.5x = 0.5 fps -> 1.0s is not enough for frame 1; 2.1s reaches frame 1
    assert clock.advance(1.0) is None
    assert clock.advance(1.1) == 1

    # At 4.0x -> 1.0s advances 4 frames
    clock.seek(0)
    clock.is_playing = True
    clock.speed = 4.0
    assert clock.advance(1.0) == 4

    # All-Frames at 1 fps * 0.5x = 0.5 fps (2s per frame, must not clamp to 1.0 fps)
    clock.mode = "all_frames"
    clock.display_fps = 1.0
    clock.speed = 0.5
    clock.seek(0)
    clock.is_playing = True
    assert clock.advance(1.0) is None
    assert clock.advance(1.1) == 1

    # TransportBar reflects effective playback rate in rate_label
    bar = TransportBar()
    bar.configure(frame_count=28, source_fps=1.0)
    assert "1.0" in bar.rate_label.text()
    bar.speed_combo.setCurrentIndex(bar.speed_combo.findData(0.25))
    assert "0.25" in bar.rate_label.text()
    bar.close()


def test_comparison_viewport_modes_zoom_and_hover_readout(qapp):
    import numpy as np
    from sperr_ui.desktop.viewport import (
        COLORMAP_MODES,
        STRETCH_MODES,
        VIEW_MODES,
        ComparisonViewport,
    )

    assert set(VIEW_MODES) == {"split", "side", "heatmap"}
    assert set(STRETCH_MODES) == {"minmax", "p2_98", "manual"}
    assert set(COLORMAP_MODES) == {"gray", "inferno", "viridis", "turbo"}

    vp = ComparisonViewport()
    vp.resize(640, 480)

    # Grayscale comparison (64x80)
    orig = np.linspace(100.0, 500.0, 64 * 80, dtype=np.float32).reshape(64, 80)
    recon = orig + 2.5
    vp.set_comparison_frames(orig, recon, 100.0, 500.0, view_mode="split", split_ratio=0.5)
    assert vp.current_image is not None
    assert vp.current_image.width() == 80 and vp.current_image.height() == 64

    # Hover readout in split mode and out-of-bounds clamping
    ro_split = vp.format_pixel_readout(10.2, 5.8)
    assert "(10, 5)" in ro_split and "2.5" in ro_split
    ro_oob = vp.format_pixel_readout(9999.0, -50.0)
    assert "(79, 0)" in ro_oob

    # Side-by-side doubles width and maps right-half x back into [0, W-1]
    vp.set_view_options(view_mode="side", colormap="inferno", stretch="p2_98")
    assert vp.current_image is not None
    assert vp.current_image.width() == 160 and vp.current_image.height() == 64
    ro_right = vp.format_pixel_readout(90.0, 5.0)
    assert "(10, 5)" in ro_right

    # Heatmap mode
    vp.set_view_options(view_mode="heatmap")
    assert vp.current_image is not None
    assert vp.current_image.width() == 80 and vp.current_image.height() == 64
    ro_hm = vp.format_pixel_readout(0.0, 0.0)
    assert "(0, 0)" in ro_hm and "2.5" in ro_hm

    # RGB comparison (64x80x3)
    rgb_orig = np.stack([orig, orig * 0.5, orig * 0.25], axis=-1)
    rgb_recon = rgb_orig + 1.0
    vp.set_comparison_frames(rgb_orig, rgb_recon, 25.0, 500.0, view_mode="split")
    ro_rgb = vp.format_pixel_readout(4.0, 4.0)
    assert "R:" in ro_rgb and "G:" in ro_rgb and "B:" in ro_rgb

    # Preview-only mode
    vp.set_preview_frame(orig, stretch="minmax", colormap="turbo")
    assert vp.current_image is not None and vp.current_image.width() == 80
    ro_prev = vp.format_pixel_readout(10.0, 5.0)
    assert "(10, 5)" in ro_prev

    # Zoom clamping [1.0, 32.0] and reset
    vp.set_zoom(50.0)
    assert vp.zoom_factor == pytest.approx(32.0)
    vp.set_zoom(0.2)
    assert vp.zoom_factor == pytest.approx(1.0)
    vp.set_zoom(4.0)
    assert vp.zoom_factor == pytest.approx(4.0)
    vp.reset_zoom()
    assert vp.zoom_factor == pytest.approx(1.0)
    vp.close()


def test_task_worker_progress_finished_and_error(qapp):
    from PySide6.QtCore import QObject
    from sperr_ui.desktop.workers import start_worker

    owner = QObject()
    progress_events: list[dict] = []
    results: list[object] = []
    errors: list[str] = []

    def _ok_job(cb):
        cb({"stage": "step1", "progress": 0.5, "message": "Halfway"})
        return {"ok": True, "value": 42}

    thread, _worker = start_worker(
        owner,
        _ok_job,
        on_progress=progress_events.append,
        on_finished=results.append,
        on_failed=errors.append,
    )
    assert thread.wait(5000)
    qapp.processEvents()
    assert len(progress_events) == 1
    assert progress_events[0]["stage"] == "step1"
    assert results == [{"ok": True, "value": 42}]
    assert errors == []

    def _fail_job(_cb):
        raise RuntimeError("boom")

    err_results: list[object] = []
    err_msgs: list[str] = []
    thread2, _worker2 = start_worker(
        owner,
        _fail_job,
        on_finished=err_results.append,
        on_failed=err_msgs.append,
    )
    assert thread2.wait(5000)
    qapp.processEvents()
    assert err_results == []
    assert any("boom" in m for m in err_msgs)


def test_worker_spawn_batch_pipeline(tmp_path):
    from pathlib import Path
    import numpy as np
    from sperr_ui.config import load_settings
    from sperr_ui.desktop.workers import run_batch_in_spawned_process
    from sperr_ui.models import BatchConfig, PipelineConfig, RawSeqGeometry

    repo_root = Path(__file__).resolve().parents[1]
    settings = load_settings(repo_root)
    if not settings.sperr3d_path or not Path(settings.sperr3d_path).is_file():
        pytest.skip("sperr3d binary not available")

    # Create a tiny synthetic raw .seq file (4 frames of 32x32 uint16)
    seq_path = tmp_path / "tiny.seq"
    vol = np.linspace(100, 500, 4 * 32 * 32, dtype=np.uint16).reshape(4, 32, 32)
    vol.tofile(seq_path)

    test_settings = type(settings)(
        sperr3d_path=settings.sperr3d_path,
        ffmpeg_path=settings.ffmpeg_path,
        runs_dir=tmp_path / "runs",
        uploads_dir=tmp_path / "uploads",
    )
    geom = RawSeqGeometry(width=32, height=32, dtype="uint16", fps=30.0)
    item = PipelineConfig(
        source_path=str(seq_path),
        band_tag="LWIR",
        color_mode="grayscale",
        chunk_size=4,
        sperr_mode="pwe",
        sperr_value=1.0,
        build_mp4=False,
        raw_override=geom,
    )
    batch_cfg = BatchConfig(items=[item], manual_workers=1, manual_omp_threads=1)
    seen: list[dict] = []
    res = run_batch_in_spawned_process(batch_cfg, test_settings, progress_cb=seen.append)
    assert res["completed"] == 1
    assert res["failed"] == 0
    assert len(res["items"]) == 1
    assert len(seen) >= 1


def test_secondary_tabs_batch_sweep_restore_history(qapp, tmp_path):
    from pathlib import Path
    import numpy as np
    from sperr_ui.config import AppSettings, load_settings
    from sperr_ui.desktop.tabs import BatchTab, HistoryTab, RestoreTab, SweepTab
    from sperr_ui.models import PipelineConfig, RawSeqGeometry
    from sperr_ui.pipeline import run_single_pipeline

    repo_root = Path(__file__).resolve().parents[1]
    base_settings = load_settings(repo_root)
    settings = AppSettings(
        sperr3d_path=base_settings.sperr3d_path,
        ffmpeg_path=base_settings.ffmpeg_path,
        runs_dir=tmp_path / "runs",
        uploads_dir=tmp_path / "uploads",
    )
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    get_settings = lambda: settings

    # 1. BatchTab: add_source updates queue table & Roofline banner
    batch_tab = BatchTab(get_settings)
    batch_tab.add_source(str(repo_root / "samples" / "SampleSEQ.seq"), band_tag="LWIR", color_mode="grayscale")
    assert batch_tab.queue_table.rowCount() == 1
    assert "workers" in batch_tab.roofline_label.text().lower() or "omp" in batch_tab.roofline_label.text().lower()
    batch_tab.shutdown()
    batch_tab.close()

    # 2. SweepTab: parses targets and emits apply_target_requested
    sweep_tab = SweepTab(get_settings)
    sweep_tab.set_default_source(str(repo_root / "samples" / "SampleSEQ.seq"), "LWIR", "grayscale", None)
    assert sweep_tab.parse_targets("1.0, 0.5, 0.1") == [1.0, 0.5, 0.1]
    applied: list[tuple[str, float]] = []
    sweep_tab.apply_target_requested.connect(lambda m, v: applied.append((m, v)))
    sweep_tab._emit_apply("pwe", 0.25)
    assert applied == [("pwe", 0.25)]
    sweep_tab.shutdown()
    sweep_tab.close()

    # 3. RestoreTab: accepts manifest/.zip path, separate stream dir, custom output dir, chunk range & batch queue
    restore_tab = RestoreTab(get_settings)
    restore_tab.set_manifest_path(str(tmp_path / "runs" / "r1" / "manifest.json"))
    assert "manifest.json" in restore_tab.manifest_edit.text()
    assert restore_tab.format_combo.count() == 4
    assert hasattr(restore_tab, "stream_dir_edit")
    assert hasattr(restore_tab, "output_dir_edit")
    assert hasattr(restore_tab, "chunk_range_edit")
    assert hasattr(restore_tab, "queue_table")
    assert hasattr(restore_tab, "verify_btn")
    assert restore_tab.verify_integrity_check.isChecked() is True
    assert restore_tab.parse_chunk_indices("0, 2-4") == [0, 2, 3, 4]
    assert restore_tab.parse_chunk_indices("") is None
    restore_tab.add_archive_paths([str(tmp_path / "a.zip"), str(tmp_path / "b.zip")])
    assert restore_tab.queue_table.rowCount() == 2
    assert restore_tab.queue_table.columnCount() == 5
    assert hasattr(restore_tab, "preview_btn")
    assert hasattr(restore_tab, "open_folder_btn")
    preview_events: list[dict] = []
    restore_tab.preview_restored_requested.connect(preview_events.append)
    fake_res = {
        "format": "raw",
        "frames": 4,
        "shape": [4, 32, 32],
        "fps": 10.0,
        "output_path": str(tmp_path / "restored.raw"),
    }
    restore_tab._on_finished(fake_res)
    restore_tab.preview_btn.click()
    assert len(preview_events) == 1 and preview_events[0]["output_path"] == fake_res["output_path"]
    restore_tab._on_batch_finished(
        {
            "completed": 1,
            "failed": 0,
            "elapsed_sec": 0.2,
            "items": [
                {
                    "manifest_path": str(tmp_path / "a.zip"),
                    "status": "completed",
                    "frames": 4,
                    "format": "raw",
                    "shape": [4, 32, 32],
                    "fps": 10.0,
                    "output_path": str(tmp_path / "restored.raw"),
                }
            ],
        }
    )
    assert restore_tab.queue_table.cellWidget(0, 4) is not None
    restore_tab.shutdown()
    restore_tab.close()

    # 4. HistoryTab: lists saved manifest.json runs, filters by band, emits open_run_requested
    history_tab = HistoryTab(get_settings)
    if settings.sperr3d_path and Path(settings.sperr3d_path).is_file():
        seq_path = tmp_path / "hist.seq"
        np.linspace(50, 250, 4 * 32 * 32, dtype=np.uint16).reshape(4, 32, 32).tofile(seq_path)
        manifest = run_single_pipeline(
            PipelineConfig(
                source_path=str(seq_path),
                band_tag="MWIR",
                color_mode="grayscale",
                chunk_size=4,
                sperr_mode="pwe",
                sperr_value=1.0,
                build_mp4=False,
                raw_override=RawSeqGeometry(width=32, height=32, dtype="uint16", fps=30.0),
            ),
            settings,
        )
        history_tab.refresh_history()
        assert history_tab.table.rowCount() == 1
        # Filter to SWIR -> 0 rows; MWIR -> 1 row
        history_tab.band_filter.setCurrentIndex(history_tab.band_filter.findData("SWIR"))
        assert history_tab.table.rowCount() == 0
        history_tab.band_filter.setCurrentIndex(history_tab.band_filter.findData("MWIR"))
        assert history_tab.table.rowCount() == 1

        opened: list[str] = []
        history_tab.open_run_requested.connect(opened.append)
        history_tab._open_run(manifest.run_id)
        assert opened == [manifest.run_id]
    history_tab.close()


def test_main_window_startup_headerless_guard_and_end_to_end_run(qapp, tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    import numpy as np
    from sperr_ui.desktop.main_window import MainWindow

    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"

    win = MainWindow(repo_root=repo_root, runs_dir_override=runs_dir)
    assert win.tabs.count() == 5
    assert "Hardware:" in win.hw_badge.text()
    assert "sperr3d:" in win.sperr_badge.text()
    assert "ffmpeg:" in win.ffmpeg_badge.text()

    # 1. Headerless .seq without manual geometry -> needs_geometry guard keeps run_btn disabled
    raw_seq = tmp_path / "headerless.seq"
    np.linspace(100, 900, 6 * 32 * 32, dtype=np.uint16).reshape(6, 32, 32).tofile(raw_seq)
    win.inspect_source_path(raw_seq)
    assert win.current_meta is not None and win.current_meta.needs_geometry is True
    assert not win.run_btn.isEnabled()

    # 2. Enable manual geometry override -> inspect succeeds and renders preview frame 0
    win.raw_width_spin.setValue(32)
    win.raw_height_spin.setValue(32)
    win.raw_dtype_combo.setCurrentIndex(win.raw_dtype_combo.findData("uint16"))
    win.raw_fps_spin.setValue(1000.0)
    win.use_raw_override_check.setChecked(True)
    win.inspect_source_path(raw_seq)
    assert win.current_meta is not None and win.current_meta.needs_geometry is False
    assert win.current_meta.frame_count == 6
    assert win.viewport.current_image is not None
    assert win.run_btn.isEnabled()

    # 2b. Preview restored float32 RAW from RestoreTab auto-configures geometry & switches to tab 0
    restored_raw = tmp_path / "restored_preview.raw"
    np.linspace(10.0, 200.0, 4 * 24 * 32, dtype=np.float32).reshape(4, 24, 32).tofile(restored_raw)
    win.tabs.setCurrentIndex(3)
    win.restore_tab.preview_restored_requested.emit(
        {
            "format": "raw",
            "frames": 4,
            "shape": [4, 24, 32],
            "fps": 12.5,
            "output_path": str(restored_raw),
        }
    )
    assert win.tabs.currentIndex() == 0
    assert win.current_meta is not None
    assert win.current_meta.width == 32 and win.current_meta.height == 24
    assert win.current_meta.native_dtype == "float32"
    assert win.viewport.current_image is not None

    # Restore original uint16 override for step 3
    win.raw_width_spin.setValue(32)
    win.raw_height_spin.setValue(32)
    win.raw_dtype_combo.setCurrentIndex(win.raw_dtype_combo.findData("uint16"))
    win.raw_fps_spin.setValue(1000.0)
    win.use_raw_override_check.setChecked(True)
    win.inspect_source_path(raw_seq)

    # 3. Run real SPERR compression, verify KPIs, purge -> banner (no crash) -> rehydrate
    if win._get_settings().sperr3d_path and Path(win._get_settings().sperr3d_path).is_file():
        win.sperr_mode_combo.setCurrentIndex(win.sperr_mode_combo.findData("pwe"))
        win.sperr_value_spin.setValue(1.0)
        win.chunk_size_spin.setValue(6)
        win.build_mp4_check.setChecked(False)
        win.start_compression_run()
        assert win._active_run_thread is not None
        assert win._active_run_thread.wait(15000)
        qapp.processEvents()

        assert win.current_manifest is not None
        assert win.metrics_table.rowCount() >= 1
        assert win.viewport.current_image is not None
        assert ":1" in win.kpi_ratio.text()

        # Switch view modes
        win._set_view_mode("side")
        assert win.viewport.current_image.width() == 64
        win._set_view_mode("heatmap")
        assert win.viewport.current_image.width() == 32
        win._set_view_mode("split")

        # Purge temp .raw -> seeking must NOT crash and must show purged banner
        win.purge_current_raw(confirm=False)
        assert win.current_manifest.raw_purged is True
        win.transport.set_frame(2)
        qapp.processEvents()
        assert not win.purged_banner.isHidden()

        # Rehydrate from .stream -> restores pixel-exact inspection
        win.rehydrate_current_run()
        assert win._active_rehydrate_thread is not None
        assert win._active_rehydrate_thread.wait(15000)
        qapp.processEvents()
        assert win.current_manifest.raw_purged is False
        assert win.purged_banner.isHidden()
        assert win.viewport.current_image is not None

    win.close()

    # 4. CLI entrypoint --help works cleanly
    proc = subprocess.run(
        [sys.executable, str(repo_root / "run_desktop_ui.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "SPERR" in proc.stdout or "desktop" in proc.stdout.lower()