# SPERR Compression, Decompression & Algorithm Guide

This guide explains **step-by-step** how **`wesperr`** and the underlying **SPERR** (**SP**eck with **ERR**or bounding, `NCAR/SPERR v0.8.5`) algorithm compress and decompress standard videos, high-bit-depth image sequences, and **SWIR / MWIR / LWIR / Broadband `*.seq`** sensor files—including exactly where **lossy** and **lossless** operations are applied.

---

## 1. Core Objective

`wesperr` is built to **maximize storage size reduction while strictly bounding and verifying reconstruction accuracy**:

1. **Preserve full sensor precision** during ingestion (never truncating 12/14/16-bit IR `.seq` or 16-bit TIFF frames to 8-bit).
2. **Stream in memory-safe chunks** (default `100` frames) and schedule parallel batch runs using the **Roofline model** so CPU, RAM, and I/O are never oversubscribed.
3. **Separate SPERR-only RAW accuracy** (`float32` original vs. `float32` decompressed) from **End-to-End MP4 accuracy** (which includes H.264 display encoding loss).

---

## 2. Step-by-Step: Compression Process (`wesperr` + `sperr3d -c`)

| Step | Layer | What Happens |
|---|---|---|
| **1. Stream & Slice** | `wesperr` (`sperr_ui/sources.py`) | Auto-detects the input format (FFmpeg/OpenCV video, naturally sorted 8/16-bit image sequence, **NorPix StreamPix `.seq`**, **FLIR FFF `.seq`** little-/big-endian, or **manual raw `.seq`**) and streams `N` frames per chunk (default `100`) instead of loading multi-GB files into RAM. |
| **2. Preserve Precision** | `wesperr` (`sources.py`, `pipeline.py`) | Casts each chunk directly to a C-order `float32` volume of shape `(N, H, W)` (per channel `R`, `G`, `B` for color RGB mode). Native integer sensor values up to 24-bit are represented **exactly** in `float32`. An optional `[0, 1]` normalization toggle is available. Records original `[ref_min, ref_max]` per chunk/channel in `manifest.json`. |
| **3. Roofline Scheduling** | `wesperr` (`sperr_ui/roofline.py`) | Probes physical CPU cores and available RAM, estimates per-worker working set (`chunk_frames × H × W × 4 × channels × 3.0`), and computes `(workers, OMP_NUM_THREADS)` such that `workers × OMP_NUM_THREADS <= physical_cores`, total working set `<= 60%` of available RAM, and heavy disk I/O concurrency is capped. |
| **4. Conditioning** | **SPERR** (`SPECK_FLT.cpp`) | Preconditions the 3D `float32` volume (mean subtraction and constant-field handling) so the wavelet transform operates on zero-centered data. |
| **5. 3D CDF 9/7 Wavelet Transform** | **SPERR** (`CDF97.cpp`) | Applies a separable **3D Cohen–Daubechies–Feauveau 9/7 (CDF 9/7)** biorthogonal discrete wavelet transform across width (`X`), height (`Y`), and frame/time (`Z`). Because adjacent video and IR `.seq` frames are strongly correlated in space and time, signal energy concentrates into a small set of low-frequency wavelet coefficients. |
| **6. Mid-Tread Quantization** | **SPERR** (`SPECK_FLT.cpp`) | Estimates quantization step size `q` for the chosen target (`--pwe`, `--psnr`, or `--bpp`) and divides floating-point wavelet coefficients by `q`, rounding them into unsigned integers (`uint8`–`uint64`) plus a sign array. |
| **7. Outlier Coding (`--pwe` only)** | **SPERR** (`Outlier_Coder.cpp`) | In Point-Wise Error (`--pwe`) mode, SPERR internally inverse-quantizes and inverse-transforms the chunk, compares every voxel against the original (`diff = orig - recon`), collects all voxels with `\|diff\| > PWE`, quantizes those residuals by the tolerance, and encodes them with **1D integer SPECK** so the final bitstream strictly guarantees `MaxAE <= PWE`. |
| **8. 3D Integer SPECK Coding** | **SPERR** (`SPECK3D_INT_ENC.cpp`) | Encodes the quantized 3D integer wavelet coefficients progressively from most-significant to least-significant bitplane using **3D SPECK** (Set Partitioning Embedded bloCK), producing a compact `.stream` file. |
| **9. Archive Packaging** | `wesperr` (`sperr_ui/pipeline.py`) | Saves `.stream` chunk files alongside `manifest.json` (source metadata, band tag, `[ref_min, ref_max]`, SPERR parameters, Roofline telemetry) and `metrics.json`. Optionally purges temporary `.raw` working files to realize full disk savings. |

---

## 3. Step-by-Step: Decompression & Verification (`wesperr` + `sperr3d -d`)

| Step | Layer | What Happens |
|---|---|---|
| **1. Load Archive Manifest** | `wesperr` (`pipeline.py`) | Reads `manifest.json` to obtain chunk dimensions `(W, H, N)`, channel layout, FPS, and original `[ref_min, ref_max]`. In **Restore Archive** mode, no original source file is required. |
| **2. 3D SPECK Bitplane Decoding** | **SPERR** (`SPECK3D_INT_DEC.cpp`) | Decodes the embedded bitplanes from `.stream` back into quantized 3D integer wavelet coefficients (parallelized with `OMP_NUM_THREADS`). |
| **3. Inverse Quantization & Inverse 3D CDF 9/7 DWT** | **SPERR** (`SPECK_FLT.cpp`, `CDF97.cpp`) | Multiplies quantized integers by `q` and applies the inverse 3D CDF 9/7 wavelet transform across `(X, Y, Z)` to reconstruct the spatial-temporal volume. |
| **4. Outlier Correction & Unconditioning** | **SPERR** (`Outlier_Coder.cpp`) | Decodes any 1D SPECK outlier stream (in `--pwe` mode), adds the outlier corrections to the affected voxels to enforce `MaxAE <= PWE`, reverses the conditioner offset, and writes `.decomp.raw`. |
| **5. SPERR-Only RAW Verification** | `wesperr` (`sperr_ui/metrics.py`) | Compares exact `float32` original `.raw` against `.decomp.raw` to compute **Compression Ratio**, **Size Reduction %**, **MAE**, **MSE**, **RMSE**, **MaxAE**, **PSNR (dB)**, and **PWE Pass/Fail** (allowing 1 `float32` ULP at signal scale via `np.spacing`). |
| **6. Anchored Visual Inspection & Export** | `wesperr` (`viewer.py`, `sperr_runner.py`) | Renders pixel-exact `float32` previews (Split Slider, Side-by-Side, Spatial Error Heatmap, non-destructive contrast stretch & thermal colormaps) directly from `.raw`. For MP4 export, normalizes both original and reconstructed frames using the **original** `[ref_min, ref_max]` and reports **End-to-End MP4 metrics** separately. |

---

## 4. Where Lossy vs. Lossless Operations Are Applied

SPERR is a **lossy scientific compressor** built as a **hybrid pipeline**: controlled information loss is concentrated in the quantization step (and bit-budget truncation in `--bpp` mode), while bitplane coding, ingestion, and archive packaging are lossless.

| Stage | Module / Source | Lossy or Lossless? | Technical Details |
|---|---|---|---|
| **1. Media & `.seq` Ingestion** | `wesperr` (`sources.py`) | **Lossless** | Reads 8/12/14/16-bit sensor frames directly into `float32` without 8-bit quantization. |
| **2. Conditioning & 3D CDF 9/7 DWT** | SPERR (`SPECK_FLT.cpp`, `CDF97.cpp`) | **Reversible** *(floating-point rounding only)* | Biorthogonal wavelet transform compacts spatial-temporal energy without discarding coefficients. |
| **3. Mid-Tread Quantization** | SPERR (`m_midtread_quantize`) | **LOSSY** *(Primary loss step)* | Maps continuous wavelet coefficients to discrete integers via step size `q`. |
| **4. 3D Integer SPECK Coding** | SPERR (`SPECK3D_INT_ENC.cpp`) | **Lossless** (`--pwe`, `--psnr`) / **LOSSY** (`--bpp`) | Encodes **all** bitplanes losslessly in `PWE` and `PSNR` modes; truncates lower bitplanes to meet the exact bit budget in `BPP` mode. |
| **5. Outlier Coding (`--pwe` only)** | SPERR (`Outlier_Coder.cpp`) | **Bounded Lossy + Lossless 1D SPECK** | Quantizes residuals exceeding `PWE` to `m_tol` and codes the resulting outlier integers **losslessly** with 1D SPECK so `MaxAE <= PWE`. |
| **6. Archive Export & Restore** | `wesperr` (`pipeline.py`, `app.py`) | **Lossless** | `.zip` archives use lossless DEFLATE; restoring to `.raw` or 16-bit TIFF introduces **no** additional lossy codec. |
| **7. Preview MP4 Encoding** | `wesperr` (`sperr_runner.py`) | **LOSSY** *(Display only)* | FFmpeg `libx264` (`yuv420p`) adds H.264 compression loss for browser video playback; kept completely separate from SPERR-only RAW metrics. |

---

## 5. Practical Guidance: Exact Integer Recovery vs. Maximum Storage Reduction

SPERR (`v0.8.5`) does not include a native bit-exact floating-point lossless mode. However, because **SWIR / MWIR / LWIR / Broadband `.seq`** sensors record discrete **integers** (12/14/16-bit `uint16`):

| Goal | Recommended Setting in `wesperr` | Why It Works |
|---|---|---|
| **Exact Integer Recovery (Mathematically Lossless after Rounding)** | `--pwe 0.4` (any value `< 0.5`) in native sensor units (`Normalize [0, 1]` **OFF**) | Every reconstructed `float32` voxel is bounded within `±0.4` of the original integer. Rounding back to `uint16` (`np.rint`, used automatically by `wesperr`'s 16-bit TIFF restore) recovers every pixel identically while still compressing storage. |
| **High-Fidelity Scientific Compression** | `--pwe 1.0` to `5.0` (native counts) or `--psnr 60`–`80` dB | Keeps error below typical thermal/sensor noise floors while achieving significantly higher compression ratios. |
| **Finding the Best Operating Point** | Run **Accuracy Sweep** on a 50–100 frame sample chunk | Plots **Compression Ratio vs. PSNR** and lists `MaxAE` & `PWE Pass/Fail` across multiple targets before committing to a full file or multi-file batch run. |