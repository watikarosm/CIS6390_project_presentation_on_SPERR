# Native PySide6 Desktop GUI for `wesperr` — Design Spec

**Date:** 2026-12-29  
**Status:** Approved  
**Repository:** `wesperr` (public GitHub repo)

---

## 1. Intent & Why

Add a standalone, native **PySide6 desktop GUI** (`run_desktop_ui.py`) to `wesperr` so users can compress, verify, sweep, batch-process, restore, and smoothly play back raw IR/video sequences—including high-speed **1000 fps** sensor streams—directly on the desktop without browser frame-rate or MP4-encoding bottlenecks, while keeping the existing FastAPI Web UI (`run_ui.py`) 100% intact.

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Provide a native dark-themed PySide6 desktop window (`run_desktop_ui.py` + `sperr_ui/desktop/`) covering all 5 `wesperr` workflows: **Compress & Compare**, **Batch Pipeline (Roofline)**, **Accuracy Sweep**, **Restore Archive**, and **Run History**.
- Deliver smooth **high-FPS playback** (including 1000 fps `.seq` and SPERR archives) via a `QTimer`-driven transport bar with **Display FPS Cap** (`15 / 24 / 30 / 60 fps` or `Native`), **RealTime** (frame-skipping) vs. **All-Frames** (slow-motion), and keyboard shortcuts (`Space`, `←/→`, `Shift+←/→`, `Home/End`, `A`, `0`).
- Provide a zoomable/pannable **native `QGraphicsView` inspector** (up to 32× cursor-anchored zoom) supporting **Split Slider**, **Side-by-Side**, and **Error Heatmap** directly from `float32` frames via `sperr_ui/viewer.py`, with live `(x, y) orig / recon / |err|` hover readout, `Min-Max / 2–98% / Manual` stretch, and `Grayscale / Inferno / Viridis / Turbo` colormaps.
- Run all long operations (single run, Roofline batch, sweep, restore, rehydrate) on background `QThread` workers so the UI stays responsive.
- Keep `wesperr` completely self-contained with zero external player dependencies.

### Non-Goals
- Replacing or modifying the FastAPI Web UI (`run_ui.py`, `sperr_ui/app.py`, `sperr_ui/static/`).
- Adding 3D FPN/NUC, bad-pixel masking, or Bayer demosaicing to `wesperr`.
- Requiring `PySide6` for headless Web UI servers (lazy import only in `run_desktop_ui.py` and `sperr_ui/desktop/`).

### Anti-Goals
- Breaking any of the 26 existing `wesperr` tests or `run_ui.py` startup.
- Coupling `sperr_ui/desktop/` to FastAPI HTTP calls instead of calling `sperr_ui` Python modules directly.
- Using `fork()` inside a Qt process for `ProcessPoolExecutor` batch runs.

## 3. Constraints
- Shared Python 3.12 environment (`seq-player`) with `PySide6>=6.6`, `opencv-python-headless`, `numpy`, `fastapi`, `uvicorn`, `Pillow`.
- Public GitHub repository: no internal paths, credentials, or proprietary code.
- Headless CI/testing compatibility: all desktop UI tests must run under `QT_QPA_PLATFORM=offscreen`.

## 4. Approaches Considered

| Approach | Trade-offs | Decision |
|---|---|---|
| **A. External Player Bridge** | Fastest (~1 hr), but relies on an external player binary and doesn't give `wesperr` its own native desktop UI. | Deferred (can still be added later). |
| **B. Dual-UI Self-Contained PySide6 (`run_desktop_ui.py` + `sperr_ui/desktop/`)** | Clean separation, zero impact on Web UI, directly calls `sperr_ui` backend, solves 1000 fps playback natively, keeps `wesperr` standalone and public-safe. | **Selected** |
| **C. High-FPS Upgrade Inside Browser Web UI** | Avoids Qt, but HTTP PNG frame fetching cannot match native 60 fps `QImage` / 32× cursor-anchored zoom UX. | Rejected |

## 5. Architecture & Module Layout

```text
wesperr/
├── run_desktop_ui.py                  # CLI entrypoint (--source, --runs-dir, launches QApplication)
├── sperr_ui/
│   └── desktop/
│       ├── __init__.py
│       ├── theme.py                   # Dark stylesheet & formatting helpers
│       ├── workers.py                 # QObject/QThread workers for inspect, run, batch, sweep, restore, rehydrate
│       ├── viewport.py                # Zoomable/pannable QGraphicsView (Split Slider, Side-by-Side, Error Heatmap, float32 hover)
│       ├── transport.py               # High-FPS playback clock & transport bar (Display FPS cap, RealTime/All-Frames, speed, loop)
│       ├── tabs.py                    # Batch Pipeline, Accuracy Sweep, Restore Archive, and Run History tab widgets
│       └── main_window.py             # MainWindow (top status bar, Settings dialog, 5-tab layout, Compress & Compare, shortcuts)
└── tests/
    └── test_desktop_ui.py             # Offscreen PySide6 tests (startup, viewport modes, 1000fps transport, inspect/run/history)
```

### High-FPS Playback Design (1000 fps Support)
- `TransportBar` + `PlaybackClock` drives frame advancement on a `16 ms` `QTimer`.
- **RealTime mode:** Caps UI renders at `display_fps` (`15 / 24 / 30 / 60 fps`, default `30 fps`, or `Native`), advancing `frame_pos += dt * speed * source_fps` (e.g., `+33.3` frames per 33 ms tick on 1000 fps data).
- **All-Frames mode (`A`):** Steps `+1` frame per capped display tick (e.g., 30 fps display = `33.3×` slow-motion with zero skipped frames).
- **Source Preview vs. Run Comparison:** Before compression, the viewport can preview the raw inspected source frames directly via `open_source()`; after compression (or when loading a saved run from Run History), it renders pixel-exact `float32` `orig / recon / |err|` via `load_frame_pair()`.