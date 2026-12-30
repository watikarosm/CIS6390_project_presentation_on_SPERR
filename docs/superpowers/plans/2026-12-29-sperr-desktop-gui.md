# Native PySide6 Desktop GUI for `wesperr` — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained, native PySide6 desktop GUI (`run_desktop_ui.py` + `sperr_ui/desktop/`) for `wesperr` covering all 5 workflows with smooth high-FPS (1000 fps) playback and pixel-exact `float32` inspection, without modifying or breaking the existing FastAPI Web UI (`run_ui.py`).

**Architecture:** `sperr_ui/desktop/` directly invokes `sperr_ui` Python modules (`config`, `sources`, `preflight`, `recommender`, `roofline`, `pipeline`, `metrics`, `viewer`) on background `QThread` workers, never calling FastAPI HTTP endpoints and never importing `PySide6` from existing backend modules. A native `QGraphicsView` renders `orig` / `recon` / `heatmap` `float32` frames directly to `QImage` with up to 32× cursor-anchored zoom, driven by a `QTimer` `PlaybackClock` that supports display-FPS capping (`15 / 24 / 30 / 60 fps` or `Native`), `RealTime` frame-skipping, and `All-Frames` slow-motion.

**Tech Stack:** Python 3.12 (`seq-player` Conda env), `PySide6>=6.6`, `numpy`, `opencv-python-headless`, `pydantic`, `pytest` (`QT_QPA_PLATFORM=offscreen`).

**Spec:** `docs/superpowers/specs/2026-12-29-sperr-desktop-gui-design.md`

## Global Constraints

- Shared Python 3.12 environment (`seq-player`) with `PySide6>=6.6`, `opencv-python-headless`, `numpy`, `fastapi`, `uvicorn`, `Pillow`.
- Zero modifications to the FastAPI Web UI (`run_ui.py`, `sperr_ui/app.py`, `sperr_ui/static/`) and zero regressions across all 26 existing `wesperr` tests.
- `PySide6` is imported only inside `run_desktop_ui.py` and `sperr_ui/desktop/` so headless servers never require Qt.
- Public GitHub repository: strictly self-contained inside `wesperr` (no internal paths, credentials, or external player dependencies).
- Never call `fork()` inside a running Qt process (batch multiprocessing must run via `multiprocessing.get_context("spawn")`).
- All desktop UI tests must pass under `QT_QPA_PLATFORM=offscreen`.

## Review Focus

1. **1000 fps RealTime vs. All-Frames cadence:** `PlaybackClock` must advance `~33` frames per `33.3 ms` tick in `realtime` mode (30 fps cap) and exactly `+1` frame per capped tick in `all_frames` mode without stalling or overflowing `frame_count`.
2. **Purged `.raw` chunks / partial `decompress_scope="first"`:** Selecting a frame whose `.raw` files were purged or not decompressed must show a non-crashing purged banner with a working **Rehydrate from `.stream`** action instead of raising an unhandled exception.
3. **Headerless `.seq` requiring manual geometry (`needs_geometry=True`):** Inspecting a headerless `.seq` without override must prompt the user to fill in **Manual Raw `.seq` Geometry Override** and keep **Run** disabled/guarded until valid geometry is supplied.
4. **Zoom/pan & hover coordinate mapping in all 3 viewport modes:** Mouse hover in `split`, `side`, and `heatmap` modes (including while zoomed up to 32×) must clamp coordinates to `[0, W-1] × [0, H-1]` and display accurate `orig / recon / |err|` values without `IndexError`.
5. **Clean shutdown with active `QThread` workers:** Closing `MainWindow` must stop playback timers and cleanly wait/quit background threads without Qt "Destroyed while thread is still running" crashes.

---

### Task 1: Theme, Formatting Helpers & High-FPS `PlaybackClock` + `TransportBar`

**Files:**
- Create: `sperr_ui/desktop/__init__.py`
- Create: `sperr_ui/desktop/theme.py`
- Create: `sperr_ui/desktop/transport.py`
- Test: `tests/test_desktop_ui.py`

**Interfaces:**
- Consumes: `PySide6.QtCore`, `PySide6.QtWidgets`
- Produces:
  - `sperr_ui/desktop/theme.py`: `DARK_STYLESHEET: str`, `fmt_bytes(num: int | float | None) -> str`, `fmt_clock(seconds: float) -> str`
  - `sperr_ui/desktop/transport.py`:
    - `DISPLAY_FPS_PRESETS: tuple[float, ...] = (15.0, 24.0, 30.0, 60.0, 0.0)`
    - `SPEED_PRESETS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)`
    - `class PlaybackClock`: `configure(frame_count: int, source_fps: float) -> None`, `seek(frame_index: int) -> int`, `step(delta: int) -> int`, `advance(dt_wall_sec: float) -> int | None`, properties `frame_index`, `frame_count`, `source_fps`, `is_playing`, `display_fps`, `speed`, `mode` (`"realtime"` | `"all_frames"`), `loop`
    - `class TransportBar(QWidget)`: signals `frame_changed(int)`, `playing_changed(bool)`, `mode_changed(str)`; methods `configure(frame_count: int, source_fps: float) -> None`, `set_frame(frame_index: int) -> None`, `toggle_play() -> bool`, `pause() -> None`, `step_frames(delta: int) -> None`, `step_seconds(delta_sec: float) -> None`, `toggle_mode() -> str`

- [ ] **Step 1: Write failing tests in `tests/test_desktop_ui.py`**

```python
from sperr_ui.desktop.theme import fmt_bytes, fmt_clock
from sperr_ui.desktop.transport import PlaybackClock, TransportBar

def test_playback_clock_1000fps_realtime_and_all_frames():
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
    seen = []
    bar.frame_changed.connect(seen.append)
    bar.step_frames(5)
    assert bar.clock.frame_index == 5
    assert seen[-1] == 5
    assert bar.toggle_mode() == "all_frames"
    bar.pause()
    bar.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'sperr_ui.desktop'`)

- [ ] **Step 3: Implement `sperr_ui/desktop/__init__.py`, `theme.py`, and `transport.py`**

Implement `DARK_STYLESHEET`, `fmt_bytes`, `fmt_clock` in `theme.py`, and `PlaybackClock` + `TransportBar` (16 ms `QTimer` calling `clock.advance`, Play/Pause, ±1 step, seek slider, elapsed/duration clock, speed combo, display FPS combo defaulting to `30 fps`, `RealTime / All-Frames` combo, Loop button) in `transport.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -v`
Expected: PASS

---

### Task 2: Native Zoomable `ComparisonViewport` (`QGraphicsView`)

**Files:**
- Create: `sperr_ui/desktop/viewport.py`
- Modify: `tests/test_desktop_ui.py`

**Interfaces:**
- Consumes: `sperr_ui.viewer` (`_resolve_display_window`, `_scale_to_uint8`, `_COLORMAP_MAP`), `numpy`, `cv2`, `PySide6`
- Produces:
  - `VIEW_MODES = ("split", "side", "heatmap")`
  - `STRETCH_MODES = ("minmax", "p2_98", "manual")`
  - `COLORMAP_MODES = ("gray", "inferno", "viridis", "turbo")`
  - `class ComparisonViewport(QGraphicsView)`:
    - Signals: `pixel_hovered(str)`, `zoom_changed(float)`, `paths_dropped(list)`
    - Methods:
      - `set_preview_frame(frame: np.ndarray, *, stretch: str = "minmax", colormap: str = "gray", vmin: float | None = None, vmax: float | None = None) -> None`
      - `set_comparison_frames(orig: np.ndarray, recon: np.ndarray, ref_min: float, ref_max: float, *, view_mode: str = "split", split_ratio: float = 0.5, stretch: str = "minmax", colormap: str = "gray", vmin: float | None = None, vmax: float | None = None) -> None`
      - `set_view_options(*, view_mode: str | None = None, split_ratio: float | None = None, stretch: str | None = None, colormap: str | None = None, vmin: float | None = None, vmax: float | None = None) -> None`
      - `set_zoom(factor: float, anchor_vp_pos: QPoint | None = None) -> None`
      - `reset_zoom() -> None`
      - `show_message(text: str) -> None`
      - `format_pixel_readout(scene_x: float, scene_y: float) -> str`
      - Properties: `zoom_factor`, `view_mode`, `current_image`

- [ ] **Step 1: Write failing viewport tests in `tests/test_desktop_ui.py`**

Test `split`, `side`, and `heatmap` modes on both grayscale `(64, 80)` and RGB `(64, 80, 3)` `float32` frames, verify `side` produces width `2 * W`, verify `zoom_factor` clamps to `[1.0, 32.0]` and `reset_zoom()` returns `1.0`, and verify `format_pixel_readout()` handles all 3 modes (including right half of `side` mode and out-of-bounds coordinates clamped safely without `IndexError`).

- [ ] **Step 2: Run test to verify it fails**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -k viewport -v`
Expected: FAIL

- [ ] **Step 3: Implement `sperr_ui/desktop/viewport.py`**

Render `split` (left=orig, right=recon with a visible divider line at `split_ratio`), `side` (horizontal concat of `orig` and `recon`), and `heatmap` (`|orig - recon|` normalized with colormap) directly to contiguous RGB888 `QImage` / `QPixmap`. Support cursor-anchored wheel zoom (`1.0x`–`32.0x`), `ScrollHandDrag` pan when zoomed, double-click zoom reset, drag-and-drop file paths, and mouse-move `pixel_hovered` emissions with exact `float32` `orig / recon / |err|`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -k viewport -v`
Expected: PASS

---

### Task 3: Background `QThread` Workers (Including Spawn-Safe Batch Worker)

**Files:**
- Create: `sperr_ui/desktop/workers.py`
- Modify: `tests/test_desktop_ui.py`

**Interfaces:**
- Consumes: `sperr_ui.config.AppSettings`, `sperr_ui.models` (`BatchConfig`, `PipelineConfig`, `RawSeqGeometry`, `RestoreConfig`, `SweepConfig`), `sperr_ui.pipeline` (`rehydrate_run_from_streams`, `restore_archive`, `run_accuracy_sweep`, `run_batch_pipeline`, `run_single_pipeline`), `sperr_ui.sources.inspect_source`, `sperr_ui.recommender.recommend_config`
- Produces:
  - `class TaskWorker(QObject)`: signals `progress(dict)`, `finished(object)`, `failed(str)`; runs any `fn(progress_cb)` safely on a `QThread`
  - `start_worker(parent: QObject, fn: Callable, *, on_progress=None, on_finished=None, on_failed=None) -> tuple[QThread, TaskWorker]`
  - `run_batch_in_spawned_process(config: BatchConfig, settings: AppSettings, progress_cb: Callable[[dict], None] | None = None) -> dict[str, Any]` (uses `multiprocessing.get_context("spawn")` so `fork()` is never invoked inside Qt)

- [ ] **Step 1: Write failing worker tests in `tests/test_desktop_ui.py`**

Test `start_worker` emits `progress` and `finished` cleanly on a `QThread`, handles exceptions via `failed`, and verify `run_batch_in_spawned_process` executes cleanly using the `spawn` context on a tiny synthetic source.

- [ ] **Step 2: Run test to verify it fails**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -k worker -v`
Expected: FAIL

- [ ] **Step 3: Implement `sperr_ui/desktop/workers.py`**

Implement `TaskWorker`, `start_worker` (with proper `QThread` lifecycle cleanup), and `run_batch_in_spawned_process` (spawning a child process via `multiprocessing.get_context("spawn")` with a queue forwarding progress dicts and returning the final batch result dict or re-raising errors).

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -k worker -v`
Expected: PASS

---

### Task 4: Secondary Workflow Tabs (`BatchTab`, `SweepTab`, `RestoreTab`, `HistoryTab`)

**Files:**
- Create: `sperr_ui/desktop/tabs.py`
- Modify: `tests/test_desktop_ui.py`

**Interfaces:**
- Consumes: `sperr_ui.config.AppSettings`, `sperr_ui.models`, `sperr_ui.pipeline`, `sperr_ui.roofline`, `sperr_ui.desktop.theme`, `sperr_ui.desktop.workers`
- Produces:
  - `class BatchTab(QWidget)`: signal `inspect_run_requested(str)`; methods `add_source(path: str, band_tag: str = "Visible", color_mode: str = "grayscale") -> None`, `refresh_roofline_plan() -> None`, `shutdown() -> None`
  - `class SweepTab(QWidget)`: signal `apply_target_requested(str, float)`; methods `set_default_source(path: str, band_tag: str, color_mode: str, raw_override: RawSeqGeometry | None) -> None`, `shutdown() -> None`
  - `class RestoreTab(QWidget)`: methods `set_manifest_path(path: str) -> None`, `shutdown() -> None`
  - `class HistoryTab(QWidget)`: signal `open_run_requested(str)`; methods `refresh_history() -> None`

- [ ] **Step 1: Write failing tab widget tests in `tests/test_desktop_ui.py`**

Test `BatchTab.add_source()` updates the queue table and Roofline banner, `SweepTab` parses comma-separated targets and emits `apply_target_requested`, `RestoreTab` accepts a manifest path and format selection, and `HistoryTab.refresh_history()` lists saved `manifest.json` runs filtered by spectral band and emits `open_run_requested(run_id)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -k tabs -v`
Expected: FAIL

- [ ] **Step 3: Implement `sperr_ui/desktop/tabs.py`**

Implement `BatchTab`, `SweepTab`, `RestoreTab`, and `HistoryTab` using `start_worker` / `run_batch_in_spawned_process` so none of them block the Qt event loop, with clean `shutdown()` methods that wait on any active threads.

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -k tabs -v`
Expected: PASS

---

### Task 5: `MainWindow` (`Compress & Compare` + Settings + Shortcuts) & `run_desktop_ui.py`

**Files:**
- Create: `sperr_ui/desktop/main_window.py`
- Create: `run_desktop_ui.py`
- Modify: `tests/test_desktop_ui.py`

**Interfaces:**
- Consumes: `sperr_ui.config`, `sperr_ui.sources`, `sperr_ui.recommender`, `sperr_ui.roofline`, `sperr_ui.pipeline`, `sperr_ui.metrics`, `sperr_ui.viewer`, and all `sperr_ui.desktop.*` modules
- Produces:
  - `class SettingsDialog(QDialog)`
  - `class MainWindow(QMainWindow)`:
    - `__init__(self, repo_root: Path | None = None, initial_source: Path | None = None)`
    - Methods: `inspect_source_path(path: Path) -> None`, `load_run_by_id(run_id: str) -> None`, `open_settings_dialog() -> None`, `purge_current_raw() -> None`, `rehydrate_current_run() -> None`, `export_archive_zip() -> None`, `export_metrics_csv_file() -> None`
  - `run_desktop_ui.py`: `main(argv: list[str] | None = None) -> int` supporting `[source_path]`, `--runs-dir`

- [ ] **Step 1: Write failing end-to-end desktop tests in `tests/test_desktop_ui.py`**

Test:
1. `MainWindow` opens cleanly in offscreen mode with all 5 tabs and status badges (`Hardware`, `sperr3d`, `ffmpeg`).
2. Inspecting a headerless `.seq` (`needs_geometry=True`) shows the geometry warning and keeps `run_btn` disabled until manual geometry is enabled.
3. Inspecting `samples/SampleSEQ.seq` (or synthetic raw `.seq`) populates source metadata, preflight report, recommendation card, Roofline plan, and renders frame 0 in `ComparisonViewport`.
4. Running a real compression job (using `tmp_path` runs dir) completes, populates KPI cards and RAW metrics table, renders `Split / Side-by-Side / Heatmap`, handles `Purge Temp .raw` → purged banner (no crash on frame seek) → `Rehydrate from .stream`, and closes cleanly without active thread errors.
5. `run_desktop_ui.py` CLI `--help` parses cleanly and existing Web UI tests (`tests/test_api.py`, etc.) still pass 100%.

- [ ] **Step 2: Run test to verify it fails**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_desktop_ui.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `sperr_ui/desktop/main_window.py` and `run_desktop_ui.py`**

Wire up the top status bar (Hardware / `sperr3d` / `ffmpeg` badges + Settings button), 5-tab `QTabWidget`, left scrollable `Compress & Compare` sidebar (Source Input + Browse + Drag-and-Drop + Manual Raw `.seq` Geometry + Pre-Flight + Recommender + SPERR & Slicing + Roofline Plan + Run button), right pane (view mode buttons, split slider, Stretch/Colormap controls, Purged banner + Rehydrate button, `ComparisonViewport`, pixel hover readout + Purge Temp `.raw`, `TransportBar`, KPI cards, RAW vs MP4 metrics table + Export Archive `.zip` / CSV / JSON buttons), keyboard shortcuts (`Space`, `←/→`, `Shift+←/→`, `Home/End`, `A`, `0`, `Esc`, `Ctrl+O`), and safe `closeEvent` thread teardown.

- [ ] **Step 4: Run full `wesperr` test suite (existing 26 + new desktop tests)**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest -v`
Expected: All existing 26 tests + all new `test_desktop_ui.py` tests PASS.

---

### Task 6: Update `wesperr/users_guide.md` with Native Desktop GUI Launch Instructions

**Files:**
- Modify: `wesperr/users_guide.md`

- [ ] **Step 1: Add `run_desktop_ui.py` launch commands and high-FPS desktop capabilities to `wesperr/users_guide.md`**

- [ ] **Step 2: Final verification of full test suite**

Run: `QT_QPA_PLATFORM=offscreen python3 -m pytest -v`
Expected: All tests PASS with 0 failures.