# `wesperr` Architecture & Software Flowchart

## Purpose

**`wesperr`** is a local, cross-platform **error-bounded scientific compression and verification workbench** built around **SPERR** (**SP**eck with **ERR**or bounding). Its purpose is to **maximize storage size reduction while strictly bounding and verifying reconstruction accuracy** across standard videos, high-bit-depth image sequences, and **SWIR / MWIR / LWIR / Broadband `*.seq`** sensor files—without truncating 12/14/16-bit sensor data to 8-bit, exhausting laptop RAM, or oversubscribing CPU/RAM/I/O during parallel batch runs.

---

## End-to-End Software Flowchart

```mermaid
flowchart TD
    U[User in Browser<br/>sperr_ui/static: index.html + app.js] --> API[FastAPI Server & JobManager<br/>run_ui.py -> app.py + jobs.py]

    API --> M1[1. Compress & Compare]
    API --> M2[2. Batch Pipeline<br/>Multi-Video / Multi-Sensor]
    API --> M3[3. Accuracy Sweep]
    API --> M4[4. Restore Archive]

    %% Ingestion
    M1 --> ING
    M2 --> ING
    M3 --> ING

    subgraph ING[Universal Streaming Ingestion — sources.py]
        direction LR
        S1[VideoSource<br/>MP4/MOV/MKV/AVI/WebM]
        S2[ImageSequenceSource<br/>PNG/JPG/8 & 16-bit TIFF]
        S3[NorPixSeqSource<br/>Magic 0xFEED]
        S4[FlirSeqSource<br/>FFF\0 LE & BE]
        S5[RawSeqSource<br/>Manual Geometry Fallback]
    end

    %% Roofline Planner
    ING --> RF[Roofline Concurrency Planner — roofline.py<br/>Probes Physical Cores & Available RAM<br/>Bounds: workers × OMP_NUM_THREADS ≤ physical_cores<br/>Working Set ≤ 60% Avail RAM • I/O Cap]

    RF --> |Single Run / Sweep| PIPE
    RF --> |Batch Queue| POOL[ProcessPoolExecutor<br/>N parallel workers × M OMP threads]
    POOL --> PIPE

    %% Core Chunked Pipeline
    subgraph PIPE[Memory-Safe Chunked SPERR Pipeline — pipeline.py & sperr_runner.py]
        direction TB
        C1[Stream Chunk N×H×W<br/>Full-Precision float32<br/>Grayscale or Per-Channel RGB] --> C2[Write Temp .raw &<br/>Record Original ref_min / ref_max]
        C2 --> C3[sperr3d -c with OMP_NUM_THREADS<br/>PWE / PSNR / BPP -> Compact .stream]
        C3 --> C4[sperr3d -d -> .decomp.raw<br/>First Chunk or All Chunks]
        C4 --> C5[SPERR-Only RAW Metrics — metrics.py<br/>Ratio, Size Reduction %, MAE, MSE,<br/>RMSE, MaxAE, PSNR, PWE Pass/Fail]
        C5 --> C6[Anchor-Normalize to Original ref_min/max<br/>FFmpeg -> orig.mp4 & recon.mp4<br/>Compute Separate End-to-End MP4 Metrics]
    end

    %% Artifacts & Outputs
    PIPE --> ART[Saved Run Workspace — runs/&lt;run_id&gt;/<br/>manifest.json + metrics.json + .stream + MP4s]
    ART --> |Optional Disk Reclamation| PURGE[Purge Temp .raw Files<br/>Keep Compact .stream Archive]

    %% Restore & Rehydrate
    M4 --> REST[Restore / Rehydrate — pipeline.py<br/>Decompress .stream via manifest.json<br/>without Original Source]
    PURGE -.-> |409 Fallback -> One-Click Rehydrate| REST
    REST --> EXP[Exports: float32 .raw • 16-bit TIFF/PNG .zip<br/>Anchored MP4 • .stream Archive .zip • CSV/JSON]

    %% Visual Inspection
    ART --> VIEW[Pixel-Exact float32 Inspector — viewer.py<br/>Split Slider • Side-by-Side • Error Heatmap<br/>Min-Max / 2-98% / Manual Stretch • Thermal Colormaps<br/>Exact Hover Readout: orig / recon / |err|]
    VIEW --> U
    EXP --> U
```

---

## Module-by-Module Breakdown

| Layer | Module(s) | Responsibility |
|---|---|---|
| **Entry & Setup** | `run_ui.py`, `sperr_ui/config.py`, `scripts/build_sperr.py` | Starts Uvicorn/FastAPI, discovers or builds upstream `NCAR/SPERR` (`sperr3d` with OpenMP) and `ffmpeg`, and persists tool paths. |
| **API & Jobs** | `sperr_ui/app.py`, `sperr_ui/jobs.py`, `sperr_ui/models.py` | Exposes REST endpoints (`/api/inspect`, `/api/runs`, `/api/batch`, `/api/sweep`, `/api/restore`, `/api/roofline/plan`, `/api/fs/browse`) and runs long jobs asynchronously with live progress polling. |
| **Ingestion** | `sperr_ui/sources.py` | Auto-detects video, naturally sorted image sequences, **NorPix `.seq`**, **FLIR FFF `.seq`** (little- and big-endian), or **raw `.seq`**, streaming chunks directly to `float32` without 8-bit truncation. |
| **Roofline Scheduler** | `sperr_ui/roofline.py` | Probes CPU cores and available RAM, estimates per-worker working set (`3×` buffer factor), sizes `(workers, OMP_NUM_THREADS)`, prevents oversubscription/OOM, and classifies stage throughput (`MB/s`, `fps`, compute vs. memory vs. I/O regime). |
| **Execution Core** | `sperr_ui/sperr_runner.py`, `sperr_ui/pipeline.py` | Runs `sperr3d` and `ffmpeg` subprocesses with `OMP_NUM_THREADS`, orchestrates single/batch/sweep/restore workflows, manages `.raw` purging/rehydration, and writes self-contained `manifest.json` archives. |
| **Verification & Viewer** | `sperr_ui/metrics.py`, `sperr_ui/viewer.py` | Separates **SPERR-only RAW metrics** from **End-to-End MP4 metrics**, verifies `MaxAE <= PWE` (with 1 `float32` ULP tolerance), and renders pixel-exact `float32` previews, thermal colormaps, and spatial error heatmaps. |
| **Zero-Build UI** | `sperr_ui/static/` (`index.html`, `styles.css`, `app.js`) | Provides the 5-tab browser workspace (**Compress & Compare**, **Batch Pipeline**, **Accuracy Sweep**, **Restore Archive**, **Run History**) with zero Node.js build step. |

---

## Testing Checklist for Large Multi-Band Datasets

| Test Focus | What to Observe in `wesperr` |
|---|---|
| **Parallel Scaling** | In **Batch Pipeline**, compare **Auto Roofline** (`workers × OMP_NUM_THREADS`) against manual overrides and watch the stage throughput pills (`MB/s`, `fps`) and bottleneck tag (`compute-bound`, `memory-capacity-bound`, or `io-bandwidth-bound`). |
| **Storage vs. Accuracy** | Run **Accuracy Sweep** on a 50–100 frame sample chunk first to pick the loosest `PWE` that still preserves your target SNR/PSNR before launching a full batch. |
| **Real Disk Savings** | Enable **Auto-purge temp `.raw`** in batch runs so only the compact `.stream` chunks + `manifest.json` remain on disk, then test **Restore Archive** to verify recovery within the error bound. |