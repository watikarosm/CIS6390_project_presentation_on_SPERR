from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sperr_ui.models import (
    ChunkRecord,
    HardwareProfile,
    PipelineConfig,
    RooflinePlan,
    RunManifest,
    SourceMetadata,
)
from sperr_ui.viewer import (
    RawFilesPurgedError,
    load_frame_pair,
    read_pixel_values,
    render_frame_png,
)


def _make_manifest(run_dir: Path, orig: np.ndarray, decomp: np.ndarray) -> RunManifest:
    chunks_dir = run_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    orig_p = chunks_dir / "chunk_0000_gray.raw"
    decomp_p = chunks_dir / "chunk_0000_gray.decomp.raw"
    orig.astype(np.float32).tofile(orig_p)
    decomp.astype(np.float32).tofile(decomp_p)

    n, h, w = orig.shape
    rec = ChunkRecord(
        chunk_index=0,
        start_frame=0,
        frame_count=n,
        height=h,
        width=w,
        channels=["gray"],
        orig_raw_files={"gray": "chunks/chunk_0000_gray.raw"},
        stream_files={"gray": "chunks/chunk_0000_gray.stream"},
        decomp_raw_files={"gray": "chunks/chunk_0000_gray.decomp.raw"},
        ref_min={"gray": float(orig.min())},
        ref_max={"gray": float(orig.max())},
        decompressed=True,
    )
    return RunManifest(
        run_id="test_run",
        created_at="2026-12-18T00:00:00+00:00",
        band_tag="MWIR",
        source=SourceMetadata(
            path="/tmp/fake.seq",
            source_type="norpix_seq",
            width=w,
            height=h,
            frame_count=n,
            fps=30.0,
            channels=1,
            native_dtype="uint16",
            bit_depth=14,
            source_file_size=orig.nbytes,
            estimated_raw_float32_bytes=orig.nbytes,
        ),
        config=PipelineConfig(source_path="/tmp/fake.seq", band_tag="MWIR"),
        sperr3d_path="/usr/bin/sperr3d",
        hardware=HardwareProfile(
            logical_cores=8,
            physical_cores=4,
            total_ram_bytes=16 * 1024**3,
            available_ram_bytes=12 * 1024**3,
        ),
        roofline_plan=RooflinePlan(
            workers=1,
            omp_threads=4,
            per_worker_ram_bytes=1024,
            total_working_set_bytes=1024,
            ram_budget_bytes=8 * 1024**3,
            bottleneck="compute-bound",
        ),
        chunks=[rec],
    )


def test_render_orig_recon_heatmap_and_pixel_readout(tmp_path: Path):
    run_dir = tmp_path / "run_grad"
    orig = np.linspace(1000.0, 5000.0, 4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16)
    decomp = orig + np.float32(0.25)
    manifest = _make_manifest(run_dir, orig, decomp)

    o_f, d_f, rmin, rmax = load_frame_pair(run_dir, manifest, 1)
    assert o_f.shape == (16, 16) and d_f.shape == (16, 16)
    assert math.isclose(rmin, 1000.0, rel_tol=1e-4)
    assert math.isclose(rmax, 5000.0, rel_tol=1e-4)

    for view in ("orig", "recon", "heatmap"):
        png = render_frame_png(
            run_dir, manifest, frame_index=1, view=view, stretch="p2_98", colormap="inferno"
        )
        assert png[:4] == b"\x89PNG"
        assert len(png) > 50

    pix = read_pixel_values(run_dir, manifest, frame_index=1, x=3, y=4)
    assert math.isclose(pix["channels"]["gray"]["orig"], float(orig[1, 4, 3]), rel_tol=1e-5)
    assert math.isclose(pix["channels"]["gray"]["recon"], float(decomp[1, 4, 3]), rel_tol=1e-5)
    assert math.isclose(pix["channels"]["gray"]["abs_err"], 0.25, rel_tol=1e-3)

    # Delete .raw files and assert RawFilesPurgedError
    for fp in (run_dir / "chunks").glob("*.raw"):
        fp.unlink()
    with pytest.raises(RawFilesPurgedError):
        render_frame_png(run_dir, manifest, frame_index=0, view="orig")


def test_flat_field_constant_frame_renders_cleanly(tmp_path: Path):
    run_dir = tmp_path / "run_flat"
    orig = np.full((2, 16, 16), 2048.0, dtype=np.float32)
    decomp = np.full((2, 16, 16), 2048.0, dtype=np.float32)
    manifest = _make_manifest(run_dir, orig, decomp)

    for view in ("orig", "recon", "heatmap"):
        for stretch in ("minmax", "p2_98", "manual"):
            png = render_frame_png(
                run_dir,
                manifest,
                frame_index=0,
                view=view,
                stretch=stretch,
                colormap="turbo",
                vmin=2048.0,
                vmax=2048.0,
            )
            assert png[:4] == b"\x89PNG"