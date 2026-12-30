# wesperr (SPERR Media & IR Sequence Lab) — User's Guide

**`wesperr`** is a local, cross-platform **error-bounded scientific compression workbench** built around NCAR's **SPERR** (`sperr3d`: 3D CDF 9/7 DWT + 3D SPECK + Outlier Coding). It ships with **two independent interfaces** over the same backend:

- **Native Desktop GUI (`run_desktop_ui.py`, PySide6):** Best for workstation use, 32× cursor-anchored zoom/pan, and smooth high-FPS (**1000+ fps**) playback with display-rate capping and All-Frames slow-motion.
- **Web UI (`run_ui.py`, FastAPI + Zero-Build HTML/JS):** Best for browser-based inspection, SVG sweep charts, and headless/LAN access (requires no Qt).

It compresses, verifies, and restores standard videos, high-bit-depth image sequences, and **SWIR / MWIR / LWIR / Broadband `.seq`** sensor files at full `float32` precision—with **Roofline-guided multiprocessing** to maximize throughput without exhausting CPU, RAM, or disk I/O.

---

## Quick Startup Guide

### 1. Setup (From Scratch)

```bash
# 1. Install Python dependencies (Python >=3.10; PySide6 optional for Desktop GUI)
pip install -r requirements.txt
pip install PySide6

# 2. Build upstream NCAR/SPERR sperr3d with OpenMP into build/sperr/bin/sperr3d
python3 scripts/build_sperr.py

# 3. (Optional) Verify installation with pytest
QT_QPA_PLATFORM=offscreen python3 -m pytest -v
```

### 2. Launch Commands

| Interface | Command |
|---|---|
| **Native Desktop GUI (with bundled sample)** | `python3 run_desktop_ui.py samples/SampleSEQ.seq` |
| **Native Desktop GUI (blank)** | `python3 run_desktop_ui.py` |
| **Web UI (FastAPI on port 8000)** | `python3 run_ui.py --port 8000` → open `http://127.0.0.1:8000` |

### 3. Useful CLI Flags & First Test Run

| Flag | Example | Purpose |
|---|---|---|
| `--port` | `python3 run_ui.py --port 8001` | Change listening port if `8000` is in use |
| `--host` | `python3 run_ui.py --host 0.0.0.0 --port 8000` | Bind to all interfaces for trusted LAN access |
| `--reload` | `python3 run_ui.py --reload` | Auto-reload server during Python development |

**Quick First Test:** Open `http://127.0.0.1:8000`, verify **`sperr3d: ok`** and **`ffmpeg: ok`** are green in the top bar, load the bundled FLIR LWIR sample **`samples/SampleSEQ.seq`** (`640×480`, 28 frames, 16-bit), click **Inspect Source**, click **Apply Recommended Config**, and click **Run SPERR Compression & Verification**.

---

## What It Can Do

### Universal Media & IR Sequence Ingestion

| Capability | Details |
|---|---|
| **Standard Videos** | Reads `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.mpg`, `.mpeg`, `.wmv`, `.ts` via OpenCV/FFmpeg. |
| **Image Sequences** | Reads folders (or sibling files) of `.png`, `.jpg`/`.jpeg`, **8-bit / 16-bit / 32-bit `.tif`/`.tiff`**, and `.bmp` with natural sorting. |
| **Auto-Detected `.seq` Files** | Auto-parses **NorPix StreamPix `.seq`** (`0xFEED` magic, 8/16/32-bit mono & 3-ch) and **FLIR FFF `.seq`** (`FFF\0`, little- and big-endian 16-bit). |
| **Headerless / Raw `.seq` Fallback** | **Manual Raw `.seq` Geometry Override** lets you specify `Width`, `Height`, `Dtype` (`uint8`/`uint16`/`float32`), `Endianness`, `Active Bits`, `Header Offset`, `Frame Stride`, and `FPS`. |
| **Full-Precision `float32` Streaming** | Streams frames in configurable chunks (`N×H×W`) directly to `float32` (grayscale or per-channel 3D RGB) without truncating 12/14/16-bit IR counts to 8-bit. Optional `[0, 1]` normalization. |

### Pre-Flight Profiling, Recommendations & Accuracy Sweeps

| Capability | Details |
|---|---|
| **5-Frame Pre-Flight Check** | Samples 5 frames to report effective bit depth, signal min/max/range, NaN/Inf detection, flat-frame warnings, 3×3 Laplacian MAD sensor noise floor, and temporal frame-to-frame motion. |
| **Smart Config Recommender** | Suggests `(SPERR Mode, Target Value, Chunk Size)` for `Balanced`, `Max Accuracy`, or `Max Storage`—starting from pre-flight heuristics and learning empirically from your past runs and sweeps. |
| **Accuracy vs. Storage Sweep** | Benchmarks multiple comma-separated `PWE`, `PSNR`, or `BPP` targets on a fast sample chunk, plots the storage-vs-accuracy curve, and lets you apply the winning target in one click. |

### Compression, Roofline Multiprocessing & Verification

| Capability | Details |
|---|---|
| **3 SPERR Quality Modes** | **PWE** (strict max point-wise error bound), **PSNR** (target dB), or **BPP** (fixed bits-per-pixel budget). |
| **Roofline Concurrency Planner** | Probes physical CPU cores and available RAM to size `workers × OMP_NUM_THREADS ≤ physical_cores` within a 60% RAM budget and I/O worker cap. Labels each stage as `compute-bound`, `memory-capacity-bound`, or `io-bandwidth-bound`. Manual overrides supported. |
| **Parallel Batch Pipeline** | Queue multiple videos, image folders, or multi-band `.seq` files and compress them concurrently via `ProcessPoolExecutor`, with aggregate storage and accuracy tables. |
| **Two-Layer Accuracy Verification** | Separates **SPERR-only RAW metrics** (`Ratio`, `Size Reduction %`, `MAE`, `MSE`, `RMSE`, `MaxAE`, `PSNR`, and `PWE Pass/Fail` check) from **End-to-End MP4 metrics** so H.264 preview loss never muddies scientific accuracy. |
| **Pixel-Exact `float32` Inspector** | Compare frames via **Split Slider**, **Side-by-Side**, **Spatial Error Heatmap (`|orig − recon|`)**, or **Anchored MP4 Playback** with `Min-Max`, `2%–98%`, or `Manual` stretch, 4 colormaps (`Grayscale`, `Inferno`, `Viridis`, `Turbo`), and exact hover readout (`orig / recon / |err|`). |

### Archiving, Disk Reclamation & Standalone Restore

| Capability | Details |
|---|---|
| **Temp `.raw` Purge & Rehydration** | Enable **Auto-purge temporary `.raw` files** (or click **Purge Temp `.raw`**) to reclaim large intermediate `float32` working files while keeping the compact `.stream` archive + `manifest.json`. One-click **Rehydrate from `.stream`** restores pixel inspection on demand. |
| **Single & Batch Archive Restore + SHA-256 Verification** | Decompress any saved `manifest.json` + `.stream` archive, bundled `.zip` archive, or separated `manifest.json` + `.stream` folder (single or Roofline-parallel batch, with optional chunk range and custom output folder) **without needing the original source file** into **Anchored MP4**, **Full-Precision `float32 .raw`**, **16-bit/8-bit TIFF Sequence (`.zip`)**, or **PNG Sequence (`.zip`)**, with automatic SHA-256 / byte-size mismatch blocking and one-click **Preview in Viewer**. |
| **Exports & Run History** | Download portable `.stream` Archive (`.zip`), MP4, TIFF sequence, CSV metrics, or full JSON manifest (including exact CLI command logs). Filter and reopen past runs by spectral band (`Visible`, `SWIR`, `MWIR`, `LWIR`, `Broadband`). |

---

## What It Cannot Do (Limitations & Scope)

| Limitation | What to Know |
|---|---|
| **Lossy Compression Only** | SPERR is an error-bounded **lossy** compressor operating on `float32` volumes—not a bit-exact lossless codec (though setting `PWE < 0.5` in native integer counts preserves exact integer values after rounding). |
| **No Audio Support** | Video files are decoded visually via OpenCV; audio tracks are dropped and are not preserved in archives or restored MP4s. |
| **No `.seq` Export on Restore** | The **Restore Archive** tab exports to `MP4`, `float32 .raw`, `TIFF (.zip)`, or `PNG (.zip)`—it cannot repackage decompressed frames back into NorPix or FLIR `.seq` files. |
| **No Sensor NUC / 3D FPN / Bayer Demosaic** | Does not perform fixed-pattern-noise removal, bad-pixel replacement, target enhancement, or Bayer demosaicing. |
| **No Compressed NorPix `.seq`** | `NorPixSeqSource` assumes uncompressed fixed-stride NorPix frames; compressed `.seq` streams are not supported. |
| **CPU-Only (No GPU Acceleration)** | `sperr3d` accelerates 3D compression via CPU OpenMP multithreading (and AVX2 where available); there is no CUDA/GPU backend. |
| **No Mid-Run Job Cancel / Pause** | Background jobs (`JobManager`) cannot be paused or cancelled from the UI once started; aborting requires stopping the server (`Ctrl+C`). Active job status is in-memory only (completed runs persist in `runs/`). |
| **No Authentication / Multi-User Security** | The web server has no login or user isolation and exposes a local filesystem browser (`/api/fs/browse`). Run on `127.0.0.1` or a trusted private network only. |
| **Temporary Disk Overhead** | Unless **Auto-purge temporary `.raw`** is checked, each run stores uncompressed `float32` `.raw` and `.decomp.raw` files in `runs/<run_id>/chunks/` (4× larger than 8-bit, 2× larger than 16-bit) to power instant pixel-exact inspection. |
| **Does Not Modify Source Files** | Original input files are never overwritten or edited in place; all outputs live under `runs/` (and browser uploads under `uploads/`). |

---

## Interface Layout (5 Tabs)

| Tab / Area | Controls & Purpose |
|---|---|
| **Top Status Bar** | Live badges for **Hardware** (cores/RAM), **`sperr3d`** status/version, **`ffmpeg`** status, and the **Settings** modal for custom binary paths. |
| **1. Compress & Compare** | Source input (browse, drag-and-drop, upload, manual raw `.seq` geometry), Pre-Flight + Recommender cards, SPERR/Slicing controls, Roofline plan, KPI cards, 4-mode Before/After Inspector, and Metrics/Exports table. |
| **2. Batch Pipeline (Roofline)** | Multi-file queue with shared SPERR settings, live Roofline concurrency banner, parallel progress bar, and aggregate + per-file results table with one-click inspect links. |
| **3. Accuracy Sweep** | Multi-target benchmark on a preview chunk with SVG storage-vs-accuracy chart, full metrics table, and one-click apply to the main form. |
| **4. Restore Archive** | Standalone decompressor for any `runs/<run_id>/manifest.json` into MP4, `float32 .raw`, TIFF `.zip`, or PNG `.zip` with optional FPS override. |
| **5. Run History** | Filter saved runs by spectral band (`Visible`, `SWIR`, `MWIR`, `LWIR`, `Broadband`) and reopen any previous run in the inspector. |

---

## Common Pitfalls & Troubleshooting

| Issue | Cause & Fix |
|---|---|
| **`Address already in use` on port 8000** | Another process is bound to `8000`. Launch with `python3 run_ui.py --port 8001`. |
| **`sperr3d` or `ffmpeg` badge is red/missing** | Click **Settings** (top-right), enter the full path to `sperr3d` (e.g. `wesperr/build/sperr/bin/sperr3d`) or `ffmpeg`, and click **Save Settings** (saved to `runs/settings.json`). You can also set `SPERR3D_PATH` / `FFMPEG_PATH`. |
| **Headerless `.seq` fails inspection** | Expand **Manual Raw `.seq` Geometry Override**, fill in `Width`, `Height`, `Dtype` (`uint16` for 12/14/16-bit IR), check **Apply manual raw `.seq` geometry**, and click **Inspect Source**. |
| **Viewer says `.raw` files are purged (409)** | Temporary `.raw` files were purged to save disk space (or `Decompress Scope` was `First Chunk Only`). Switch to **MP4 Playback** or click **Rehydrate from `.stream`**. |
| **Disk fills up during large batch runs** | Enable **Auto-purge temp `.raw`** and uncheck **Build Preview MP4s** in the Batch Pipeline tab so only compact `.stream` archives + `manifest.json` are kept. |
| **PWE value seems too strict or too loose** | Remember: **PWE is in native sensor units** (e.g., `0–65535` counts for 16-bit IR) unless **Normalize native sensor values to `[0, 1]`** is checked. |
| **UI updates or tooltips don't appear** | Hard-refresh the browser with **`Ctrl+Shift+R`** (`Cmd+Shift+R` on macOS). |

---

## Workspace & Output Locations

| Path | Contents |
|---|---|
| `wesperr/runs/<run_id>/manifest.json` | Self-contained archive manifest (source metadata, config, Roofline plan, metrics, command logs) |
| `wesperr/runs/<run_id>/chunks/*.stream` | Compact SPERR-compressed 3D bitstreams |
| `wesperr/runs/<run_id>/chunks/*.raw` | Temporary `float32` original & decompressed chunks (safe to purge) |
| `wesperr/runs/settings.json` | Persisted `sperr3d` and `ffmpeg` binary paths |
| `wesperr/uploads/` | Files uploaded via browser drag-and-drop or the Upload button |