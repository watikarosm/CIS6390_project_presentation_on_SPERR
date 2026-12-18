# SPERR Media & IR Sequence Compression UI — Design Document

**Date:** 2026-12-18  
**Project:** `wesperr` (`CIS6390_project_presentation_on_SPERR`)  
**Status:** Approved

---

## 1. Intent & The Why

This project demonstrates and operationalizes **SPERR** (**SP**eck with **ERR**or bounding) as a scientific lossy compressor applied to visual video, image sequences, and infrared/broadband sensor sequences (`*.seq` from SWIR, MWIR, LWIR, and broadband cameras).

The core objective is to **maximize storage size reduction while minimizing reconstruction loss and preserving original signal accuracy** — giving users a clear, verifiable way to compress large media and sensor datasets into compact SPERR bitstreams, decompress them accurately within strict error bounds, and prove both the storage savings and numeric fidelity.

Today, running the pipeline requires manual PowerShell/Python snippets (`AI_README.md`, `Instruction.txt`, `loss_measurement.txt`) with hardcoded dimensions, filenames, and grayscale-only assumptions. This UI turns that workflow into an interactive, repeatable local application that handles arbitrary videos, image sequences, and multi-band `.seq` files safely on a laptop or workstation, including hardware-aware parallel batch processing.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Universal Media & Sensor Ingestion**
   - **Standard Video:** Any FFmpeg/OpenCV-readable video (`MP4`, `MOV`, `MKV`, `AVI`, `WebM`, etc.).
   - **Image Sequences:** Multi-file or folder selection of `PNG`, `JPG/JPEG`, `TIFF/TIF` (including 16-bit scientific TIFF), and `BMP`, naturally sorted by filename.
   - **IR & Broadband `.seq` Files:** Support SWIR, MWIR, LWIR, and broadband `*.seq` files via automatic header detection for **NorPix StreamPix `.seq`** and **FLIR FFF `.seq`**, plus a **manual raw-geometry fallback** (width, height, dtype: `uint8`, `uint16` with 12/14/16-bit active depth, `float32`; endianness; optional header byte offset and inter-frame gap).
   - **Local Path & Upload Access:** Allow picking local file/folder paths directly (avoiding multi-GB copies) as well as drag-and-drop upload for smaller files.
2. **Precision-Preserving, Memory-Safe SPERR Pipeline**
   - Convert high-bit-depth `.seq` and 16-bit TIFF frames directly to `float32` volumes `(frames, H, W)` without 8-bit truncation.
   - Support **Grayscale** and **RGB** (independent per-channel 3D SPERR volumes) for standard videos and color image sequences.
   - Slice inputs into configurable frame chunks (default: 100 frames/chunk) so large files compress and decompress cleanly within laptop RAM.
   - Expose all three SPERR quality-control modes: **Point-Wise Error (`--pwe`)**, **PSNR (`--psnr`)**, and **Bits-Per-Pixel (`--bpp`)**, plus chunk selection (decompress first chunk for fast preview or all chunks for full reconstruction).
3. **Hardware-Aware Multiprocessing & Multi-Video Batch Pipeline (Roofline Model)**
   - Support queueing and executing **multiple videos / `.seq` files / image sequences** in a batch pipeline using multiprocessing (`ProcessPoolExecutor` / bounded subprocess workers) plus optional chunk-level parallelism within a single large file.
   - **Roofline-Guided Concurrency Controller:** Automatically detect host hardware (physical/logical CPU cores, available RAM, and OpenMP thread count) and size worker concurrency based on the **Roofline model** so the pipeline stays near peak throughput without thrashing:
     - **Compute-bound stage (`sperr3d` wavelet/SPECK coding):** Bound `workers × omp_threads <= physical_cores` (avoiding oversubscription where OpenMP inside `sperr3d` competes with parallel worker processes).
     - **Memory-bandwidth & RAM-bound stage (decode / `float32` chunk buffers / metrics):** Estimate per-worker working-set bytes (`chunk_frames × H × W × 4 × channels × safety_factor`) and cap active workers so total working set stays safely within available RAM (and below L3/DRAM saturation thresholds where extra workers only increase memory-bandwidth contention).
     - **I/O-bound stage (large `.seq` / `.raw` reads & FFmpeg writes):** Separate or throttle heavy disk I/O concurrency so parallel workers do not thrash storage bandwidth.
   - Display a **Hardware & Roofline Telemetry Panel** in the UI showing detected CPU cores, available RAM, estimated per-worker memory footprint, recommended vs. user-overridden worker count & `OMP_NUM_THREADS`, and observed stage throughput (`MB/s`, `frames/s`, operational regime: compute-bound vs. memory/I/O-bound).
4. **Storage Reduction & Accuracy Verification**
   - Compute and display **SPERR-only RAW metrics** (original `float32` RAW vs. decompressed `float32` RAW):
     - Original RAW size, compressed `.stream` total size, **Compression Ratio**, **Size Reduction %** (and comparison against source file size).
     - **MAE**, **MSE**, **RMSE**, **Max Absolute Error (MaxAE)**, **PSNR (dB)**, data range, and explicit **PWE Bound Pass/Fail** check (`MaxAE <= PWE`).
   - Compute and display **End-to-End Video Metrics** (original frames vs. FFmpeg-reconstructed MP4) separately so FFmpeg encoding loss is never conflated with SPERR loss.
   - Support an **Accuracy vs. Storage Sweep** mode on a sample chunk (running multiple error targets, e.g., PWE `1e-1`, `1e-2`, `1e-3`, `1e-4`) so users can compare compression ratio against PSNR/MaxAE and pick the best operating point before compressing a full file or batch.
5. **Interactive Before / After Inspection**
   - Synchronized **side-by-side** and **split-slider** frame viewer with frame-by-frame scrubbing and playback.
   - Non-destructive display controls for high-bit-depth IR/broadband frames: **Min-Max**, **2%–98% Percentile**, or manual window/level stretch, plus optional **Grayscale** or **Thermal False-Color** colormaps (applied strictly to display/preview, never to SPERR input data).
   - **Spatial Error Heatmap** (`|original - decompressed|` per pixel) with scale indicator so users can visually inspect where reconstruction error occurs.
6. **Reusable Compressed Archives & Reports**
   - Save each run as a self-contained SPERR archive (`manifest.json` + `.stream` chunk files) that can be loaded back into the UI later to **decompress and restore** full-precision `.raw`, 16-bit/8-bit image sequences, or MP4 video.
   - Provide an explicit action (and optional batch auto-purge) to purge temporary `.raw` working files after compression so users actually realize the storage savings on disk.
   - Support **Band Tagging** (`SWIR`, `MWIR`, `LWIR`, `Broadband`, `Visible`) and exportable **JSON / CSV** metrics reports (both per-run and batch aggregate).

### Non-Goals
- General-purpose nonlinear video editing (timeline cutting, audio mixing, filters, transitions).
- Multi-user web hosting, authentication, or cloud object storage.
- Replacing consumer video codecs (H.264/HEVC) for streaming playback.

### Anti-Goals (Failure Modes to Prevent)
- **Silent precision loss:** Never quantize 12/14/16-bit `.seq` or 16-bit TIFF frames to 8-bit before SPERR compression.
- **Mismatched normalization:** Never normalize original and decompressed volumes independently using separate min/max ranges when generating comparison previews or MP4s; always anchor both to the original volume's min/max (per `loss_measurement.txt`).
- **RAM exhaustion / Roofline thrashing:** Never load an entire multi-GB `.seq` or video into memory at once, and never spawn unbounded workers or oversubscribe `workers × OMP_NUM_THREADS` beyond available CPU/RAM/bandwidth budgets.
- **Conflated metrics:** Never present end-to-end MP4 metrics as SPERR accuracy without showing SPERR-only RAW metrics alongside them.

---

## 3. Constraints

- **Missing SPERR C++ Sources in Repo:** The cloned repo contains `CMakeLists.txt` and documentation, but not the upstream `NCAR/SPERR` C++ source directories (`src/`, `include/`, `utilities/`). The setup must include a reproducible build helper that clones and builds `sperr3d` from upstream `NCAR/SPERR` into a gitignored `build/` directory (with OpenMP enabled when available), while allowing the user to configure any custom `sperr3d` executable path (e.g., an existing Windows VS2022 `sperr3d.exe`) in the UI or via environment variable.
- **Cross-Platform Local Execution:** Must run cleanly on Linux (current environment with `python3`, `cmake`, `g++`, `ffmpeg`) and Windows (matching the user's VS2022 workflow).
- **Zero-Build Frontend:** Serve plain HTML/CSS/JS static assets from FastAPI so no Node.js/npm toolchain is required to run the app.
- **Laptop Memory & Bandwidth Budget:** Default chunk size of 100 frames (configurable down to 10 or up to available RAM) with explicit Roofline-guided concurrency planning and RAM warning before launching single or multi-video batch runs.
- **Data Safety:** Never overwrite or modify user source files; all artifacts live under a dedicated gitignored workspace directory (e.g., `runs/<run_id>/`).

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. FastAPI + Local Web UI** | Python FastAPI backend + zero-build HTML/CSS/JS browser UI using HTML5 Canvas for pixel-exact frame comparison, split-slider, contrast stretch, colormaps, and error heatmaps, with live job progress and batch queue. | **Pros:** Smooth frame-by-frame inspection without page reruns; supports local file paths (no copying huge `.seq` files) + uploads; cross-platform and SSH-friendly; no Node build step. **Cons:** Requires writing lightweight frontend JS alongside Python. | **Selected** |
| **2. Streamlit (Pure Python)** | Single-process Python UI using Streamlit widgets and `matplotlib`/video embeds. | **Pros:** Minimal code, 100% Python. **Cons:** Rerun execution model makes synchronized side-by-side playback, frame scrubbing, and interactive split-sliders sluggish. | Rejected |
| **3. Native Desktop GUI (PySide6 / Qt)** | Standalone Qt desktop window with native file pickers and custom image widgets. | **Pros:** Native OS look and direct disk access. **Cons:** Heavy Qt dependency, awkward on headless/remote Linux, and slower UI iteration. | Rejected |

**Why Approach 1:** Evaluating SPERR's storage-vs-accuracy trade-off on IR `.seq` and video frames depends on fast frame scrubbing, split-screen inspection, non-destructive contrast stretching, and error heatmaps. A FastAPI backend keeps all scientific processing and multiprocessing orchestration in Python while a lightweight browser UI delivers responsive visual inspection.

---

## 5. System Architecture & User Experience

### 5.1 User-Decided Design Choices
- **Stack:** FastAPI backend + local browser frontend (Approach 1).
- **Input Types:** Any video file, image sequences, and `*.seq` files (SWIR, MWIR, LWIR, broadband) with auto-detection for NorPix StreamPix & FLIR FFF plus manual raw-geometry fallback.
- **Color & Precision:** Full-precision `float32` for `.seq` / high-bit-depth inputs; Grayscale + per-channel RGB for standard video and image sequences.
- **Display & Tagging:** Non-destructive display contrast stretching, optional false-color thermal view, and band tagging (`SWIR`, `MWIR`, `LWIR`, `Broadband`, `Visible`).
- **Core Objective Emphasis:** Prominent storage-reduction vs. accuracy metrics, PWE bound verification, and visual error inspection.
- **Hardware-Aware Multiprocessing:** Multi-video batch pipeline with Roofline-model resource planning (CPU cores, `OMP_NUM_THREADS`, RAM working set, memory/disk bandwidth).

### 5.2 Approved Architect Calls
1. **Pixel-Exact Frame Inspection Endpoint:** Frame-by-frame scrubbing, contrast stretching, false-color colormaps, and error heatmaps read directly from the `float32` original and decompressed chunk files on the backend and render PNG frames to the browser canvas. Exported MP4s are still generated via FFmpeg for playback/download, but inspection is never degraded by H.264 artifacts.
2. **Decompress-Only / Archive Restore Workflow:** Users can switch the workspace into **Restore Archive** mode to open any previously generated SPERR archive (`manifest.json` + `.stream` chunks) and decompress it back to `.raw`, image sequence, or MP4 without needing the original source file.
3. **Accuracy vs. Storage Sweep Tool:** A dedicated "Quick Sweep" action runs 3–5 user-editable tolerance targets on a single preview chunk (e.g., 30–100 frames) and displays a comparison table/chart (Compression Ratio & Size Reduction % vs. PSNR & MaxAE) so the user can choose the tightest storage setting that still meets their accuracy requirement.
4. **Value Scaling & PWE Helper:** Preserve native sensor/pixel values when casting to `float32` (e.g., `0–255` for 8-bit video, `0–16383` or `0–65535` for 14/16-bit `.seq`, matching `AI_README.md` and `loss_measurement.txt`), with an optional `[0, 1]` normalization toggle. The UI displays the detected data range next to the PWE input (e.g., equivalent `%` of range) so users choose meaningful error bounds.
5. **Disk Space Reclamation:** Keep `.raw` chunk files during active inspection so the pixel-exact `float32` viewer and error heatmap work immediately, and provide an explicit **"Purge Temporary `.raw` Files"** action (plus an optional auto-purge-after-MP4 mode for batch storage runs). If `.raw` files have been purged, the viewer gracefully falls back to MP4 playback and offers one-click re-decompression from the `.stream` archive.
6. **Local Path Browser API:** In addition to file upload, the UI includes a local filesystem path input + directory browser modal scoped to readable paths on the host machine so multi-GB `.seq` files open in place with zero copy overhead.

### 5.3 Primary UI Layout
1. **Header Bar:** App title, `sperr3d` binary status indicator (with settings modal to set/verify `sperr3d` and `ffmpeg` paths), hardware telemetry badge (CPU cores / available RAM), and mode tabs (**Compress & Compare**, **Batch Pipeline**, **Accuracy Sweep**, **Restore Archive**, **Run History**).
2. **Left Panel — Source & Pipeline Configuration:**
   - **Source Picker:** Local file/folder path picker or drag-and-drop upload; auto-detected source type (`Video`, `Image Sequence`, `NorPix .seq`, `FLIR .seq`, or `Raw .seq`); collapsible manual raw-geometry panel when `.seq` header is unrecognized or user overrides it.
   - **Source Metadata Card:** Resolution (`W × H`), frame count, FPS, native dtype/bit depth, source file size, estimated uncompressed `float32` size, and **Band Tag** selector (`SWIR`, `MWIR`, `LWIR`, `Broadband`, `Visible`).
   - **Pipeline & Hardware Settings:** Color mode (`Grayscale` / `RGB`, auto-locked to single-channel for monochrome IR `.seq`), frame range (`start`–`end`), chunk size (default `100` frames) with per-chunk RAM estimate, SPERR mode (`PWE` / `PSNR` / `BPP`) + target value, decompress scope (`First Chunk` / `All Chunks`), Roofline concurrency planner (Auto vs. manual `workers` and `OMP_NUM_THREADS` with bottleneck indicator), and cleanup toggle.
3. **Main Panel — Live Progress, Visual Comparison, & Metrics:**
   - **Job Progress Bar & Command Log:** Real-time step status (`Inspect → Slice & Normalize → SPERR Compress → SPERR Decompress → Metrics → Reconstruct MP4`) with stage throughput (`MB/s`, `fps`) and a collapsible drawer showing exact `sperr3d` and `ffmpeg` commands and stderr/stdout.
   - **Batch Pipeline View:** Queue multiple videos / `.seq` files / image folders, display the Roofline concurrency plan (`max_workers`, `omp_threads`, estimated RAM working set, predicted bottleneck: compute vs. memory/I/O), monitor per-file progress in parallel, and view aggregate storage savings + accuracy summary with one-click drill-down into any completed run's visual inspector.
   - **Interactive Viewer:** Mode toggle (`Side-by-Side`, `Split Slider`, `Error Heatmap`, `MP4 Playback`), frame scrubber + play/pause, display stretch (`Min-Max`, `2–98%`, `Manual`), colormap (`Grayscale`, `Inferno`, `Viridis`, `Turbo`), and pixel readout on hover (`orig`, `recon`, `|err|`).
   - **Storage & Accuracy Dashboard:**
     - Headline KPI cards: **Compression Ratio**, **Size Reduction %**, **PSNR (dB)**, **MaxAE** (with green/red **PWE Pass/Fail** badge).
     - Full metrics table comparing **SPERR-only RAW** (per-chunk & aggregate) vs. **End-to-End MP4** (`MAE`, `MSE`, `RMSE`, `MaxAE`, `PSNR`, byte sizes).
     - Export buttons: Download `.stream` archive (`.zip`), reconstructed MP4, reconstructed frames (TIFF/PNG), and `metrics.csv` / `metrics.json`.

### 5.4 Processing Pipeline, Roofline Scheduler, & File Formats
1. **Ingestion (`FrameSource` abstraction):**
   - `VideoSource`: OpenCV/FFmpeg sequential reader supporting arbitrary frame ranges.
   - `ImageSequenceSource`: Natural-sorted image reader preserving 16-bit depth for TIFF/PNG (`cv2.IMREAD_UNCHANGED`).
   - `NorPixSeqSource`: Parses NorPix StreamPix `.seq` binary header (magic `0xFEED`, width, height, bit depth, image format, allocated frames, true image size, frame rate, header size 1024/8192 bytes) and seeks frames directly without loading the full file.
   - `FlirSeqSource`: Scans FFF frame headers (`FFF\0` magic + header/pixel index records) to extract 16-bit raw thermal frames sequentially.
   - `RawSeqSource`: Reads headerless or custom-offset `.seq` volumes using user-provided `(width, height, dtype, endianness, header_bytes, frame_stride)`.
2. **Roofline-Aware Resource Planner & Multiprocessing:**
   - Probes host hardware (`os.cpu_count()`, physical cores when available, available RAM via `/proc/meminfo` or `psutil`, and optional quick memory-bandwidth heuristic / configurable ceiling).
   - Computes per-worker working-set size `W_ram = chunk_frames × H × W × 4 × channels × 3.0` (original chunk + decompressed chunk + error/scratch buffers).
   - Solves for `(workers, omp_threads)`:
     - `ram_limited_workers = max(1, floor(ram_budget_bytes / W_ram))` (using at most 60% of available RAM by default).
     - `io_limited_workers` capped (e.g., `<= 4` concurrent heavy disk writers/decoders by default, configurable) to prevent storage I/O thrashing on large `.seq`/video files.
     - `workers = min(num_tasks, physical_cores, ram_limited_workers, io_limited_workers)`.
     - `omp_threads = max(1, physical_cores // workers)`, passed via `OMP_NUM_THREADS` to each `sperr3d` subprocess so total active threads never oversubscribe physical cores.
   - Reports the binding constraint (`compute-bound`, `memory-capacity-bound`, or `io-bandwidth-bound`) and measured stage throughput (`MB/s`, `frames/s`) in the run manifest and UI.
3. **Chunking & SPERR Execution:**
   - Streams `chunk_size` frames into a `float32` array of shape `(N, H, W)` (per channel for RGB).
   - Writes chunk `.raw`, invokes `sperr3d -c --ftype 32 --dims W H N <mode_flag> <val> --bitstream <stream> <raw>` (confirming `sperr3d` dimension ordering `(x, y, z)` against the built binary during integration).
   - Invokes `sperr3d -d --decomp_f <decomp_raw> <stream>` for selected chunks.
   - Computes SPERR-only RAW metrics immediately using exact `float32` arrays, anchored to the original chunk's `[min, max]` for any 8-bit preview/MP4 rendering.
4. **Archive Manifest (`manifest.json`):**
   - Stores source metadata, band tag, color mode, original `[min, max]` per chunk/channel, chunk frame counts, SPERR parameters, `sperr3d` version, Roofline execution profile (workers, `OMP_NUM_THREADS`, stage timings & throughput), and exact chunk `.stream` filenames so any archive can be deterministically decompressed later.

---

## 6. What Is Left to the Builder

- Exact Python package/module layout inside `wesperr/` (e.g., `sperr_ui/`), FastAPI router structure, and Pydantic schemas.
- Choice of live progress transport (Server-Sent Events vs. lightweight polling).
- Frontend HTML/CSS styling, canvas zoom/pan niceties, and chart rendering (lightweight inline SVG or Canvas chart for the Accuracy Sweep and Roofline telemetry).
- Exact CMake/git helper script for building `NCAR/SPERR` (`sperr3d`) locally into `build/`.
- Unit and integration test organization (including synthetic NorPix `.seq`, FLIR `.seq`, raw `.seq`, image sequence, MP4 fixtures, and multi-video batch multiprocessing tests verified end-to-end against the real `sperr3d` binary).