# Quick Start Guide: SPERR Media & IR Sequence Compression Lab

This guide walks you from a clean machine to cloning, building **`sperr3d`**, running the test suite, and launching the interactive **SPERR Media & IR Sequence Web UI**.

---

## 1. Prerequisites

Install the following tools before starting:

| Tool | Minimum Version | Why It Is Needed |
|---|---|---|
| **Git** | 2.x | Cloning this repository and upstream `NCAR/SPERR` during the build |
| **Python** | 3.10+ | Running the FastAPI backend, Roofline planner, and media readers |
| **CMake** | 3.16+ | Configuring the `sperr3d` C++ build |
| **C++ Compiler** | C++17 (`g++`, `clang++`, or MSVC) | Compiling `sperr3d` with OpenMP multithreading |
| **FFmpeg** | 4.x+ | Decoding standard videos and encoding anchored MP4 comparison previews |

> **Check your tools quickly (Linux / macOS / Git Bash):**
> ```bash
> git --version && python3 --version && cmake --version && ffmpeg -version | head -n 1
> ```

---

## 2. Clone the Repository

```bash
git clone https://github.com/watikarosm/CIS6390_project_presentation_on_SPERR.git wesperr
cd wesperr
```

*(If you are testing the active development branch before it is merged into `main`, check it out with: `git checkout 2026-12-18-sperr-media-ui`.)*

---

## 3. Create a Python Environment & Install Dependencies

Choose **either** Python `venv` **or** Conda so dependencies stay isolated.

### Option A: Standard Python `venv`

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Option B: Conda

```bash
conda create -n sperr-ui python=3.12 -y
conda activate sperr-ui
pip install -r requirements.txt
```

---

## 4. Build the `sperr3d` Compression Engine

Run the cross-platform build helper. It clones upstream `NCAR/SPERR` (into the gitignored `build/sperr_src/` folder) and compiles `sperr3d` with OpenMP enabled into `build/sperr/bin/sperr3d` (or `sperr3d.exe` on Windows):

```bash
python3 scripts/build_sperr.py
```

*Note: If you already have a compiled `sperr3d` binary elsewhere on your machine, you can skip this step and set its path in the UI's **Settings** modal or via the `SPERR3D_PATH` environment variable.*

---

## 5. Verify the Installation (Optional, Recommended)

Run the automated test suite to confirm `sperr3d`, `ffmpeg`, `.seq` readers, Roofline scheduling, pre-flight profiling, and the API all pass on your system:

```bash
python3 -m pytest -v
```

---

## 6. Start the Web UI

```bash
python3 run_ui.py --port 8000
```

Then open your browser to:

- **`http://127.0.0.1:8000`**

### Useful Launch Flags

| Flag | Example | Purpose |
|---|---|---|
| `--port` | `python3 run_ui.py --port 8001` | Use a different port if `8000` is already busy |
| `--host` | `python3 run_ui.py --host 0.0.0.0 --port 8000` | Allow access from another machine on your local network |
| `--reload` | `python3 run_ui.py --reload` | Auto-restart the server when editing Python files |

Press **`Ctrl+C`** in the terminal to stop the server.

---

## 7. Your First Compression & Restore Workflow

1. **Check the top status bar:** Confirm **`sperr3d: ok`** and **`ffmpeg: ok`** are green (hover over any badge, tab, or control in the UI for a plain-English explanation).
2. **Select & Inspect a Source:** In **Compress & Compare**, click **Browse** (or drag-and-drop) a video (`.mp4`/`.mov`/`.mkv`), an image folder, or an IR `.seq` file (NorPix / FLIR / raw)—or try the bundled public FLIR LWIR sample at **`samples/SampleSEQ.seq`** (`640×480`, 28 frames, 16-bit)—then click **Inspect Source**.
3. **Review Pre-Flight & Recommendation:** Confirm the spectral **Band Tag** (`Visible`, `SWIR`, `MWIR`, `LWIR`, `Broadband`), review the 5-frame **Pre-Flight** health check, and click **Apply Recommended Config** (or run an **Accuracy Sweep** to compare multiple targets).
4. **Compress & Inspect:** Click **Run SPERR Compression & Verification**. Compare frames with the **Split Slider**, **Side-by-Side**, **Error Heatmap**, or **MP4 Playback**, and hover over the canvas for exact `float32` pixel values.
5. **Save Storage & Restore Later:**
   - Enable **Auto-purge temporary `.raw` files** (or click **Purge Temp `.raw`**) to keep only the compact `.stream` archive on disk, or click **Download `.stream` Archive (`.zip`)**.
   - Use the **Restore Archive** tab at any time to decompress any saved `manifest.json` + `.stream` archive back to **MP4**, **full-precision `float32 .raw`**, **16-bit TIFF**, or **PNG**—without needing the original source file.

---

## 8. Troubleshooting

| Issue | Quick Fix |
|---|---|
| **`Address already in use` on port 8000** | Start on another port: `python3 run_ui.py --port 8001`. |
| **`sperr3d` or `ffmpeg` badge shows missing** | Click **Settings** in the top-right corner of the UI and enter the full path to the executable, then click **Save Settings**. |
| **Headerless `.seq` file needs dimensions** | Open **Manual Raw `.seq` Geometry Override**, enter `Width`, `Height`, `Dtype` (`uint16` for 12/14/16-bit IR), check **Apply manual raw `.seq` geometry**, and click **Inspect Source** again. |
| **Updated UI features/tooltips don't appear** | Hard-refresh your browser tab with **`Ctrl+Shift+R`** (`Cmd+Shift+R` on macOS). |

---

## Next Steps & Further Reading

- **[Architecture & Software Flowchart](ARCHITECTURE.md)** — system architecture, Roofline multiprocessing design, and module breakdown.
- **[Compression, Decompression & Algorithm Guide](COMPRESSION_AND_ALGORITHM.md)** — step-by-step SPERR pipeline and where lossy vs. lossless operations occur.