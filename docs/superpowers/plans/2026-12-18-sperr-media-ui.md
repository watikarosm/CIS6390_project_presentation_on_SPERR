# SPERR Media & IR Sequence Compression UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a cross-platform FastAPI + zero-build browser UI in `wesperr` that ingests standard videos, image sequences, and SWIR/MWIR/LWIR/broadband `*.seq` files, compresses/decompresses them in memory-safe chunks with `sperr3d`, runs Roofline-guided multiprocessing batch pipelines, and provides pixel-exact before/after visual and numeric accuracy verification.

**Architecture:** A modular Python package (`sperr_ui/`) separates media/sensor ingestion (`sources.py`), Roofline hardware planning (`roofline.py`), exact `float32` metrics (`metrics.py`), `sperr3d`/`ffmpeg` execution (`sperr_runner.py`), chunked single/batch/sweep/restore orchestration (`pipeline.py`), pixel-exact canvas frame rendering (`viewer.py`), and FastAPI routes (`app.py`) serving a plain HTML/CSS/JS frontend (`sperr_ui/static/`). A standalone helper (`scripts/build_sperr.py`) clones and builds upstream `NCAR/SPERR` (`sperr3d`) with OpenMP into the gitignored `build/` directory.

**Tech Stack:** Python 3.10+, FastAPI, Uvicorn, NumPy, OpenCV (`opencv-python`), Pillow, Pytest, HTTPX, CMake/C++ (`NCAR/SPERR` `sperr3d`), FFmpeg, HTML5 Canvas / Vanilla JS / CSS.

**Spec:** `docs/superpowers/specs/2026-12-18-sperr-media-ui-design.md`

## Global Constraints

- Cross-platform local execution on Linux (`python3`, `cmake`, `g++`, `ffmpeg`) and Windows (VS2022 `sperr3d.exe` compatible).
- Zero-build frontend: plain HTML/CSS/JS served by FastAPI; no Node.js or npm toolchain.
- Never quantize 12/14/16-bit `.seq` or 16-bit TIFF frames to 8-bit before SPERR compression; preserve native sensor/pixel values when casting to `float32` (optional `[0, 1]` normalization toggle).
- Always anchor both original and decompressed comparison previews/MP4s to the original chunk's `[min, max]`.
- Never load an entire multi-GB `.seq` or video into memory at once; stream frames chunk-by-chunk (default `100` frames).
- Never oversubscribe `workers * OMP_NUM_THREADS > physical_cores` or exceed 60% of available RAM working set in Auto Roofline mode.
- Never modify user source files; store all run artifacts under gitignored `runs/<run_id>/` and uploads under `uploads/`.
- Always report SPERR-only RAW metrics separately from End-to-End MP4 metrics.

## Review Focus

- **Unrecognized or headerless `.seq` files:** Opening a `.seq` file without NorPix `0xFEED` or FLIR `FFF\0` magic must return `source_type="raw_seq"` with `needs_geometry=True` instead of crashing, and succeed once manual `(width, height, dtype, endianness)` is supplied. (Pinned in Task 3)
- **Non-multiple final chunk & short clips:** A source whose frame count is not a multiple of `chunk_size` (e.g., 25 frames with `chunk_size=10`) or shorter than `chunk_size` must compress/decompress the partial trailing chunk with its exact frame count and pass PWE checks. (Pinned in Task 6)
- **Constant / flat-field IR frames (`data_min == data_max`):** A constant-valued frame or chunk must not divide by zero during normalization, contrast stretching, PSNR (`inf`), or heatmap rendering. (Pinned in Task 4 & Task 7)
- **Roofline oversubscription & low-RAM clamping:** When `num_tasks > physical_cores` or per-worker working set is large relative to available RAM, the planner must clamp `workers >= 1`, guarantee `workers * omp_threads <= physical_cores`, and emit the binding bottleneck (`compute-bound`, `memory-capacity-bound`, or `io-bandwidth-bound`). (Pinned in Task 2)
- **Purged `.raw` graceful fallback & archive restore:** Calling frame inspection after purging temporary `.raw` files must return a clean `409` / fallback state (not `500`), and rehydrating or restoring from `manifest.json` + `.stream` chunks must reproduce the decompressed volume without the original source file. (Pinned in Task 6 & Task 8)

---

### Task 1: Build Helper for `sperr3d`, Dependencies, & Configuration

**Files:**
- Create: `scripts/build_sperr.py`
- Create: `sperr_ui/__init__.py`
- Create: `sperr_ui/config.py`
- Modify: `requirements.txt`
- Modify: `.gitignore`
- Test: `tests/test_config_and_build.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `scripts/build_sperr.py`: CLI `build_sperr(repo_root: Path, openmp: bool = True) -> Path` returning the built `sperr3d` binary path.
  - `sperr_ui/config.py`:
    - `AppSettings` dataclass (`sperr3d_path: str | None`, `ffmpeg_path: str | None`, `runs_dir: Path`, `uploads_dir: Path`)
    - `discover_sperr3d(repo_root: Path) -> Path | None`
    - `discover_ffmpeg() -> Path | None`
    - `load_settings(repo_root: Path) -> AppSettings`
    - `save_settings(repo_root: Path, settings: AppSettings) -> AppSettings`

- [ ] **Step 1: Update `requirements.txt` and `.gitignore`**

Add `fastapi`, `uvicorn[standard]`, `python-multipart`, `Pillow`, `pytest`, `httpx` to `requirements.txt` (keeping `numpy` and `opencv-python`), and add `runs/`, `uploads/`, `.venv/` to `.gitignore`.

- [ ] **Step 2: Write the failing test in `tests/test_config_and_build.py`**

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_config_and_build.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sperr_ui'`

- [ ] **Step 4: Implement `sperr_ui/__init__.py`, `sperr_ui/config.py`, and `scripts/build_sperr.py`**

In `sperr_ui/config.py`, check `SPERR3D_PATH`, saved `runs/settings.json`, `build/sperr/bin/sperr3d` (and `.exe`), `build_vs2022/bin/Release/sperr3d.exe`, and `shutil.which("sperr3d")`. In `scripts/build_sperr.py`, clone `https://github.com/NCAR/SPERR.git` shallowly into `build/sperr_src` if missing, configure CMake into `build/sperr` with `-DUSE_OMP=ON` (falling back to `OFF` if OpenMP is unavailable) and `-DBUILD_TESTING=OFF`, build `sperr3d`, and verify execution.

- [ ] **Step 5: Install Python dependencies, build `sperr3d` locally, and run tests**

Run: `pip install -r requirements.txt && python3 scripts/build_sperr.py && pytest tests/test_config_and_build.py -v`
Expected: `sperr3d` binary built at `build/sperr/bin/sperr3d` and tests PASS.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .gitignore scripts/build_sperr.py sperr_ui/__init__.py sperr_ui/config.py tests/test_config_and_build.py
git commit -m "feat: add SPERR build helper, dependencies, and app config"
```

---

### Task 2: Roofline Hardware Profiler & Concurrency Planner

**Files:**
- Create: `sperr_ui/models.py`
- Create: `sperr_ui/roofline.py`
- Test: `tests/test_roofline.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `sperr_ui/models.py`: Pydantic v2 models (`HardwareProfile`, `RooflinePlan`, `StageThroughput`, `RawSeqGeometry`, `SourceMetadata`, `PipelineConfig`, `ChunkMetrics`, `RawMetricsSummary`, `VideoMetricsSummary`, `RunManifest`, `SweepConfig`, `BatchConfig`, `RestoreConfig`).
  - `sperr_ui/roofline.py`:
    - `probe_hardware() -> HardwareProfile`
    - `estimate_worker_ram_bytes(chunk_frames: int, height: int, width: int, channels: int, safety_factor: float = 3.0) -> int`
    - `plan_roofline_concurrency(hw: HardwareProfile, num_tasks: int, chunk_frames: int, height: int, width: int, channels: int, ram_budget_fraction: float = 0.60, max_io_workers: int = 4, manual_workers: int | None = None, manual_omp_threads: int | None = None) -> RooflinePlan`
    - `classify_stage_throughput(stage: str, bytes_processed: int, frames_processed: int, elapsed_sec: float, hw: HardwareProfile) -> StageThroughput`

- [ ] **Step 1: Write the failing test in `tests/test_roofline.py`**

```python
from sperr_ui.models import HardwareProfile
from sperr_ui.roofline import estimate_worker_ram_bytes, plan_roofline_concurrency

def test_roofline_prevents_oversubscription_and_respects_io_cap():
    hw = HardwareProfile(
        logical_cores=32,
        physical_cores=24,
        total_ram_bytes=128 * 1024**3,
        available_ram_bytes=100 * 1024**3,
        cpu_model="Test CPU",
    )
    plan = plan_roofline_concurrency(hw, num_tasks=8, chunk_frames=100, height=480, width=640, channels=1)
    assert plan.workers == 4
    assert plan.omp_threads == 6
    assert plan.workers * plan.omp_threads <= hw.physical_cores
    assert plan.bottleneck == "io-bandwidth-bound"

def test_roofline_clamps_on_low_ram():
    hw = HardwareProfile(
        logical_cores=16,
        physical_cores=8,
        total_ram_bytes=4 * 1024**3,
        available_ram_bytes=1 * 1024**3,
        cpu_model="Low RAM Laptop",
    )
    # 100 * 1080 * 1920 * 4 * 3 * 3.0 ~= 7.46 GB > 0.6 GB budget -> clamps to 1 worker with warning
    plan = plan_roofline_concurrency(hw, num_tasks=4, chunk_frames=100, height=1080, width=1920, channels=3)
    assert plan.workers == 1
    assert plan.omp_threads == 8
    assert plan.bottleneck == "memory-capacity-bound"
    assert plan.ram_warning is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_roofline.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/models.py` and `sperr_ui/roofline.py`**

Implement all Pydantic models in `sperr_ui/models.py`. In `sperr_ui/roofline.py`, probe Linux `/proc/meminfo` & `/proc/cpuinfo` (with portable fallbacks for Windows/macOS) and implement the exact Roofline formula from Spec Section 5.4:
- `W_ram = chunk_frames * height * width * 4 * channels * safety_factor`
- `ram_budget_bytes = int(hw.available_ram_bytes * ram_budget_fraction)`
- `ram_limited_workers = max(1, ram_budget_bytes // max(1, W_ram))`
- `workers = max(1, min(max(1, num_tasks), hw.physical_cores, ram_limited_workers, max_io_workers))`
- `omp_threads = max(1, hw.physical_cores // workers)`
- Emit `ram_warning` whenever `workers * W_ram > ram_budget_bytes`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_roofline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/models.py sperr_ui/roofline.py tests/test_roofline.py
git commit -m "feat: add Pydantic models and Roofline concurrency planner"
```

---

### Task 3: Universal Media & IR `.seq` Ingestion (`sources.py`)

**Files:**
- Create: `sperr_ui/sources.py`
- Test: `tests/test_sources.py`

**Interfaces:**
- Consumes: `RawSeqGeometry`, `SourceMetadata` from `sperr_ui/models.py`
- Produces:
  - `FrameSource` ABC with `metadata: SourceMetadata`, `iter_chunks(start_frame: int, end_frame: int, chunk_size: int, color_mode: str, normalize_01: bool) -> Iterator[tuple[int, dict[str, np.ndarray]]]` (keys `"gray"` or `"R","G","B"`, values `float32` shape `(N, H, W)`), `read_preview_frame(frame_idx: int) -> np.ndarray`, `close() -> None`.
  - Concrete sources: `VideoSource`, `ImageSequenceSource`, `NorPixSeqSource`, `FlirSeqSource`, `RawSeqSource`.
  - `inspect_source(path: str | Path, raw_override: RawSeqGeometry | None = None) -> SourceMetadata`
  - `open_source(path: str | Path, raw_override: RawSeqGeometry | None = None) -> FrameSource`

- [ ] **Step 1: Write the failing test in `tests/test_sources.py`**

Create synthetic test fixtures in `tmp_path`:
1. A 12-frame `32x24` 14-bit (`uint16`, values up to `16383`) **NorPix StreamPix `.seq`** file (magic `0xFEED`, 1024-byte header).
2. A 6-frame `32x24` 16-bit **FLIR FFF `.seq`** file (repeated `FFF\0` packets with header index record + pixel data record).
3. An unrecognized headerless `.seq` file — assert `inspect_source` returns `source_type == "raw_seq"` and `needs_geometry is True`, and with `RawSeqGeometry(width=32, height=24, dtype="uint16", endianness="little")` reads exact `float32` values without 8-bit truncation.
4. A folder of 5 naturally sorted 16-bit TIFF images (`frame_1.tif` ... `frame_10.tif`) — assert natural sort order and 16-bit preservation (`max > 255`).
5. A synthetic 10-frame MP4 video — assert both `color_mode="grayscale"` and `color_mode="rgb"` yield `(N, H, W)` `float32` chunks.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sources.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/sources.py`**

Implement `VideoSource`, `ImageSequenceSource`, `NorPixSeqSource` (magic `0xFEED`, little-endian fields: header size at offset 544 / 1024 vs 8192, width 548, height 552, bit_depth 556, bit_depth_real 560, image_size_bytes 564, image_format 568, allocated_frames 572, true_image_size 580, frame_rate float64 at 584), `FlirSeqSource` (scan `b"FFF\x00"` headers, parse index table for `type == 1` raw pixel record `width`/`height` + `uint16` payload), and `RawSeqSource` (seek by `header_bytes + idx * frame_stride`). Never load the full file into RAM; stream per chunk.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sources.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/sources.py tests/test_sources.py
git commit -m "feat: add video, image sequence, and NorPix/FLIR/raw .seq readers"
```

---

### Task 4: Exact `float32` Metrics & End-to-End Video Metrics (`metrics.py`)

**Files:**
- Create: `sperr_ui/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `ChunkMetrics`, `RawMetricsSummary`, `VideoMetricsSummary` from `sperr_ui/models.py`
- Produces:
  - `compute_chunk_metrics(orig: np.ndarray, decomp: np.ndarray, raw_size: int, stream_size: int, pwe_bound: float | None = None, chunk_index: int = 0, channel: str = "gray") -> ChunkMetrics`
  - `aggregate_raw_metrics(chunks: list[ChunkMetrics], source_file_size: int, pwe_bound: float | None = None) -> RawMetricsSummary`
  - `compare_videos(orig_mp4: Path, recon_mp4: Path) -> VideoMetricsSummary`
  - `export_metrics_csv(raw_summary: RawMetricsSummary, chunks: list[ChunkMetrics], video_summary: VideoMetricsSummary | None) -> str`

- [ ] **Step 1: Write the failing test in `tests/test_metrics.py`**

```python
import math
import numpy as np
from sperr_ui.metrics import aggregate_raw_metrics, compute_chunk_metrics

def test_compute_chunk_metrics_exact_and_pwe_pass_fail():
    orig = np.linspace(0.0, 1000.0, 1000, dtype=np.float32).reshape(10, 10, 10)
    decomp = orig + np.float32(0.05)
    m = compute_chunk_metrics(orig, decomp, raw_size=4000, stream_size=500, pwe_bound=0.1)
    assert math.isclose(m.compression_ratio, 8.0, rel_tol=1e-4)
    assert math.isclose(m.size_reduction_pct, 87.5, rel_tol=1e-4)
    assert math.isclose(m.maxae, 0.05, rel_tol=1e-3)
    assert m.pwe_passed is True

    m_fail = compute_chunk_metrics(orig, decomp, raw_size=4000, stream_size=500, pwe_bound=0.01)
    assert m_fail.pwe_passed is False

def test_flat_field_constant_volume_no_div_by_zero():
    orig = np.full((4, 8, 8), 512.0, dtype=np.float32)
    m = compute_chunk_metrics(orig, orig.copy(), raw_size=1024, stream_size=128, pwe_bound=1e-4)
    assert m.rmse == 0.0
    assert m.psnr_db is None or math.isinf(m.psnr_db) or m.psnr_db == 999.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/metrics.py`**

Compute `MAE`, `MSE`, `RMSE`, `MaxAE`, `data_min`, `data_max`, `data_range`, `PSNR = 20 * log10(data_range / RMSE)` (returning `None` for JSON-safe infinite PSNR when `RMSE == 0` or `data_range == 0`, with a `psnr_display` helper), `compression_ratio = raw_size / stream_size`, `size_reduction_pct = (1 - stream_size / raw_size) * 100`, and `pwe_passed = (maxae <= pwe_bound * 1.0001)` when `pwe_bound` is set. Implement `compare_videos` and `export_metrics_csv` matching `loss_measurement.txt`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/metrics.py tests/test_metrics.py
git commit -m "feat: add SPERR RAW and end-to-end video metrics module"
```

---

### Task 5: `sperr3d` & `ffmpeg` Subprocess Runner (`sperr_runner.py`)

**Files:**
- Create: `sperr_ui/sperr_runner.py`
- Test: `tests/test_sperr_runner.py`

**Interfaces:**
- Consumes: `discover_sperr3d`, `discover_ffmpeg` from `sperr_ui/config.py`
- Produces:
  - `CommandResult` dataclass (`command: list[str]`, `returncode: int`, `stdout: str`, `stderr: str`, `elapsed_sec: float`)
  - `compress_volume(sperr3d: Path, raw_path: Path, stream_path: Path, shape_nhw: tuple[int, int, int], mode: str, value: float, omp_threads: int = 1) -> CommandResult`
  - `decompress_volume(sperr3d: Path, stream_path: Path, out_raw_path: Path, omp_threads: int = 1) -> CommandResult`
  - `anchor_normalize_to_uint8(vol: np.ndarray, ref_min: float, ref_max: float) -> np.ndarray`
  - `encode_mp4_from_frames(ffmpeg: Path, frames_uint8: np.ndarray, fps: float, out_mp4: Path, is_rgb: bool = False) -> CommandResult`

- [ ] **Step 1: Write the failing test in `tests/test_sperr_runner.py`**

```python
from pathlib import Path
import numpy as np
from sperr_ui.config import discover_sperr3d, discover_ffmpeg
from sperr_ui.sperr_runner import anchor_normalize_to_uint8, compress_volume, decompress_volume, encode_mp4_from_frames

def test_sperr3d_compress_decompress_real_binary(tmp_path: Path):
    sperr3d = discover_sperr3d(Path(__file__).resolve().parents[1])
    assert sperr3d is not None and sperr3d.exists()
    rng = np.random.default_rng(42)
    vol = (np.sin(np.linspace(0, 10, 16 * 32 * 48, dtype=np.float32)) * 1000.0 + 2000.0).reshape(16, 32, 48)
    raw_in = tmp_path / "in.raw"
    stream = tmp_path / "out.stream"
    raw_out = tmp_path / "out.decomp.raw"
    vol.tofile(raw_in)

    c_res = compress_volume(sperr3d, raw_in, stream, vol.shape, mode="pwe", value=1e-2, omp_threads=2)
    assert c_res.returncode == 0
    assert stream.stat().st_size < raw_in.stat().st_size

    d_res = decompress_volume(sperr3d, stream, raw_out, omp_threads=2)
    assert d_res.returncode == 0
    decomp = np.fromfile(raw_out, dtype=np.float32).reshape(vol.shape)
    assert float(np.max(np.abs(vol - decomp))) <= 1.05e-2

def test_anchor_normalize_and_mp4_encode(tmp_path: Path):
    ffmpeg = discover_ffmpeg()
    assert ffmpeg is not None
    vol = np.full((6, 32, 48), 100.0, dtype=np.float32)
    u8 = anchor_normalize_to_uint8(vol, 100.0, 100.0)
    assert u8.dtype == np.uint8 and u8.shape == (6, 32, 48)
    out_mp4 = tmp_path / "out.mp4"
    res = encode_mp4_from_frames(ffmpeg, u8, fps=15.0, out_mp4=out_mp4, is_rgb=False)
    assert res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sperr_runner.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/sperr_runner.py`**

Invoke `sperr3d` with `--dims W H N` (since C-order `(N, H, W)` has `W` fastest, `H` middle, `N` slowest, matching `sperr3d`'s `x y z` convention — verified directly by the round-trip test above), pass `OMP_NUM_THREADS=str(omp_threads)` in the subprocess environment, map `mode` (`"pwe"` → `--pwe`, `"psnr"` → `--psnr`, `"bpp"` → `--bpp`), and encode browser-playable H.264 MP4 (`-pix_fmt yuv420p -movflags +faststart`, padding odd dimensions with `-vf pad=ceil(iw/2)*2:ceil(ih/2)*2` when needed).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sperr_runner.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/sperr_runner.py tests/test_sperr_runner.py
git commit -m "feat: add sperr3d and ffmpeg subprocess runner with OMP control"
```

---

### Task 6: End-to-End Pipeline, Sweep, Archive Restore, & Roofline Batch Multiprocessing (`pipeline.py`)

**Files:**
- Create: `sperr_ui/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `sources.py`, `roofline.py`, `metrics.py`, `sperr_runner.py`, `models.py`, `config.py`
- Produces:
  - `run_single_pipeline(config: PipelineConfig, settings: AppSettings, run_id: str | None = None, progress_cb: Callable[[dict], None] | None = None) -> RunManifest`
  - `purge_run_raw_files(run_dir: Path) -> int` (returns bytes reclaimed)
  - `rehydrate_run_from_streams(run_dir: Path, settings: AppSettings, chunk_indices: list[int] | None = None) -> RunManifest`
  - `run_accuracy_sweep(config: SweepConfig, settings: AppSettings, progress_cb: Callable[[dict], None] | None = None) -> dict`
  - `restore_archive(config: RestoreConfig, settings: AppSettings, progress_cb: Callable[[dict], None] | None = None) -> dict`
  - `run_batch_pipeline(config: BatchConfig, settings: AppSettings, progress_cb: Callable[[dict], None] | None = None) -> dict` (uses `ProcessPoolExecutor(max_workers=plan.workers)` with Roofline-assigned `omp_threads` per worker)

- [ ] **Step 1: Write the failing test in `tests/test_pipeline.py`**

Test against the real `sperr3d` binary:
1. **Non-multiple trailing chunk:** Synthetic 25-frame NorPix `.seq` compressed with `chunk_size=10`, `decompress_scope="all"`, `mode="pwe"`, `value=1e-2` — verify 3 chunks (`10, 10, 5` frames), `manifest.json` written, `raw_metrics.pwe_passed is True`, `compression_ratio > 1.0`, and preview MP4s created.
2. **Purge & Restore:** Purge `.raw` files via `purge_run_raw_files(run_dir)` (assert `bytes_reclaimed > 0` and `.raw` files removed), then run `restore_archive` to export a fresh MP4 and `.raw` solely from `manifest.json` + `.stream` files (assert restored `.raw` matches original within PWE bound).
3. **Accuracy Sweep:** Run `run_accuracy_sweep` with targets `[1.0, 0.1, 0.01]` — assert 3 results with monotonically improving PSNR / tighter MaxAE.
4. **Roofline Batch Multiprocessing:** Queue 3 synthetic `.seq` / video files into `run_batch_pipeline` — assert all 3 succeed via multiprocessing, Roofline plan is recorded, and aggregate storage reduction + accuracy metrics are returned.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/pipeline.py`**

Stream chunks from `open_source`, write `chunks/chunk_XXXX_<ch>.raw`, run `compress_volume` & `decompress_volume` with Roofline `omp_threads`, compute exact RAW metrics per chunk, build anchored original/reconstructed MP4s, compute End-to-End MP4 metrics, record stage throughputs (`MB/s`, `frames/s`, operational regime) and command logs in `manifest.json` and `metrics.json`, and honor `auto_purge_raw`. For `run_batch_pipeline`, compute `plan_roofline_concurrency` across the queued items and dispatch independent per-file worker calls through `ProcessPoolExecutor` with top-level picklable worker function.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/pipeline.py tests/test_pipeline.py
git commit -m "feat: add chunked pipeline, sweep, archive restore, and Roofline batch runner"
```

---

### Task 7: Pixel-Exact `float32` Frame Viewer & Error Heatmap (`viewer.py`)

**Files:**
- Create: `sperr_ui/viewer.py`
- Test: `tests/test_viewer.py`

**Interfaces:**
- Consumes: `RunManifest` from `sperr_ui/models.py`
- Produces:
  - `RawFilesPurgedError(Exception)`
  - `load_frame_pair(run_dir: Path, manifest: RunManifest, frame_index: int) -> tuple[np.ndarray, np.ndarray, float, float]` (returns `orig`, `decomp`, `ref_min`, `ref_max` in `float32`)
  - `render_frame_png(run_dir: Path, manifest: RunManifest, frame_index: int, view: str = "orig", stretch: str = "minmax", colormap: str = "gray", vmin: float | None = None, vmax: float | None = None) -> bytes` (`view` in `{"orig", "recon", "heatmap"}`)
  - `read_pixel_values(run_dir: Path, manifest: RunManifest, frame_index: int, x: int, y: int) -> dict` (returns `orig`, `recon`, `abs_err` per channel)

- [ ] **Step 1: Write the failing test in `tests/test_viewer.py`**

```python
from pathlib import Path
import numpy as np
import pytest
from sperr_ui.viewer import RawFilesPurgedError, render_frame_png, read_pixel_values

def test_render_orig_recon_heatmap_and_pixel_readout(tmp_path: Path):
    # Create a minimal run_dir with a 4x16x16 float32 orig & decomp chunk + manifest
    # Assert PNG magic bytes b"\x89PNG" for view="orig", "recon", "heatmap" with stretch="p2_98" and colormap="inferno"
    # Assert constant-valued chunk renders cleanly without NaN/ZeroDivisionError
    # Assert read_pixel_values returns exact float values and abs_err
    # Delete .raw files and assert RawFilesPurgedError is raised
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_viewer.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/viewer.py`**

Locate the chunk containing `frame_index` via `manifest.chunks`, memory-map or slice the exact frame from `orig` and `decomp` `.raw` files (raising `RawFilesPurgedError` if missing), apply anchored display stretch (`minmax`, `p2_98`, or `manual`) strictly for display, map `gray`/`inferno`/`viridis`/`turbo` via OpenCV `applyColorMap`, render `|orig - decomp|` scaled to `[0, max_err]` for `view="heatmap"`, and encode PNG bytes.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_viewer.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/viewer.py tests/test_viewer.py
git commit -m "feat: add pixel-exact float32 frame renderer and error heatmap"
```

---

### Task 8: FastAPI Backend, Job Manager, & API Tests (`jobs.py`, `app.py`, `run_ui.py`)

**Files:**
- Create: `sperr_ui/jobs.py`
- Create: `sperr_ui/app.py`
- Create: `run_ui.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `config.py`, `models.py`, `roofline.py`, `sources.py`, `pipeline.py`, `viewer.py`, `metrics.py`
- Produces:
  - `sperr_ui/app.py`: `create_app(repo_root: Path | None = None) -> FastAPI` with endpoints:
    - `GET /api/health`, `GET/POST /api/settings`, `GET /api/hardware`, `GET /api/fs/browse`, `POST /api/upload`
    - `POST /api/inspect`, `POST /api/roofline/plan`
    - `GET /api/runs`, `POST /api/runs`, `GET /api/runs/{run_id}`, `POST /api/runs/{run_id}/purge-raw`, `POST /api/runs/{run_id}/rehydrate`
    - `GET /api/runs/{run_id}/frame`, `GET /api/runs/{run_id}/pixel`, `GET /api/runs/{run_id}/video/{kind}`, `GET /api/runs/{run_id}/export/{kind}`
    - `POST /api/batch`, `POST /api/sweep`, `POST /api/restore`, `GET /api/jobs/{job_id}`

- [ ] **Step 1: Write the failing test in `tests/test_api.py`**

Use FastAPI `TestClient`:
1. `GET /api/health` & `GET /api/hardware` return `200` with `sperr3d_ok: true` and CPU/RAM telemetry.
2. `POST /api/inspect` on a synthetic NorPix `.seq` returns `source_type == "norpix_seq"` and bit depth `14`.
3. `POST /api/runs` starts a job, poll `GET /api/jobs/{job_id}` until `status == "completed"`, verify `GET /api/runs/{run_id}/frame?index=0&view=heatmap` returns `image/png`, `GET /api/runs/{run_id}/pixel?index=0&x=2&y=2` returns numeric `abs_err`, and `GET /api/runs/{run_id}/export/csv` returns CSV text.
4. `POST /api/runs/{run_id}/purge-raw` reclaims bytes, subsequent `GET /api/runs/{run_id}/frame` returns `409` JSON (not `500`), and `POST /api/runs/{run_id}/rehydrate` restores frame inspection to `200`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sperr_ui/jobs.py`, `sperr_ui/app.py`, and `run_ui.py`**

Implement thread-safe `JobManager` in `sperr_ui/jobs.py` running background tasks in worker threads (which themselves spawn `ProcessPoolExecutor` for batches). Implement all FastAPI endpoints in `sperr_ui/app.py`, mapping `RawFilesPurgedError` to HTTP `409` with `{"detail": "raw_files_purged", "can_rehydrate": true}`. Add `run_ui.py` launching `uvicorn`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sperr_ui/jobs.py sperr_ui/app.py run_ui.py tests/test_api.py
git commit -m "feat: add FastAPI backend, job manager, and API test suite"
```

---

### Task 9: Zero-Build Interactive Web Frontend (`sperr_ui/static/`) & Full Verification

**Files:**
- Create: `sperr_ui/static/index.html`
- Create: `sperr_ui/static/styles.css`
- Create: `sperr_ui/static/app.js`
- Modify: `README.md` (add concise UI launch section at top/bottom without overwriting existing presentation narrative)

**Interfaces:**
- Consumes: All `/api/*` endpoints from Task 8.
- Produces: Complete local browser UI at `http://127.0.0.1:8000/`.

- [ ] **Step 1: Build `sperr_ui/static/index.html` and `sperr_ui/static/styles.css`**

Create a clean, dark-lab scientific UI with:
- Header bar: app title, `sperr3d` / `ffmpeg` status badge + Settings modal, Hardware Telemetry badge (CPU cores / available RAM), and 5 mode tabs (**Compress & Compare**, **Batch Pipeline**, **Accuracy Sweep**, **Restore Archive**, **Run History**).
- Left configuration sidebar: Local path input + Directory Browser modal + drag-and-drop upload zone, Source Metadata card with Band Tag selector (`SWIR`, `MWIR`, `LWIR`, `Broadband`, `Visible`), collapsible Raw `.seq` Geometry override panel, SPERR settings (`PWE` / `PSNR` / `BPP` with live range-percentage helper, Color Mode, Chunk Size + RAM estimate, Decompress Scope, `[0,1]` normalization toggle, Auto-purge toggle), and Roofline Concurrency Planner (Auto / Manual `workers` & `OMP_NUM_THREADS`, predicted bottleneck pill).
- Main workspace:
  - Live progress bar + stage throughput pills (`MB/s`, `fps`, operational regime) + collapsible `sperr3d`/`ffmpeg` command log.
  - Interactive Viewer: `Side-by-Side`, `Split Slider` (draggable divider on HTML5 Canvas), `Error Heatmap`, and `MP4 Playback`; frame scrubber + play/pause; contrast stretch (`Min-Max`, `2–98%`, `Manual`); colormap (`Grayscale`, `Inferno`, `Viridis`, `Turbo`); hover pixel readout (`orig`, `recon`, `|err|`); Purge `.raw` / Rehydrate buttons.
  - Storage & Accuracy Dashboard: 4 KPI cards (**Compression Ratio**, **Size Reduction %**, **PSNR (dB)**, **MaxAE + PWE Pass/Fail badge**), SPERR-only RAW vs. End-to-End MP4 table, and export buttons (`.zip` archive, MP4, frames `.zip`, CSV, JSON).
  - Batch Pipeline tab (multi-file queue, live Roofline concurrency summary, per-file status cards, aggregate savings table, click to inspect).
  - Accuracy Sweep tab (comma-separated targets, inline SVG Compression Ratio vs. PSNR chart + comparison table + "Apply Target" button).
  - Restore Archive tab (pick run or `manifest.json` path, export MP4 / TIFF sequence / `.raw`).
  - Run History tab (browse previous runs, band filter, open in inspector).

- [ ] **Step 2: Build `sperr_ui/static/app.js`**

Wire all 5 tabs, directory browser modal, file upload, live Roofline plan updates on input/chunk changes, job polling, canvas rendering for Side-by-Side / Split-Slider / Error Heatmap with pointer-hover pixel queries, SVG sweep chart, and export links.

- [ ] **Step 3: Run full test suite and live server smoke test**

Run: `pytest -v` and start `python3 run_ui.py --port 8765` briefly to verify `GET /`, `GET /api/health`, and `GET /api/hardware` return HTTP `200`.
Expected: All tests PASS and live server serves the UI cleanly.

- [ ] **Step 4: Commit**

```bash
git add sperr_ui/static/index.html sperr_ui/static/styles.css sperr_ui/static/app.js README.md
git commit -m "feat: add zero-build interactive SPERR web UI and documentation"
```