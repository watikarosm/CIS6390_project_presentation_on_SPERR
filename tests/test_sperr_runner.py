from __future__ import annotations

from pathlib import Path

import numpy as np

from sperr_ui.config import discover_ffmpeg, discover_sperr3d
from sperr_ui.sperr_runner import (
    anchor_normalize_to_uint8,
    compress_volume,
    decompress_volume,
    encode_mp4_from_frames,
)


def test_sperr3d_compress_decompress_real_binary(tmp_path: Path):
    sperr3d = discover_sperr3d(Path(__file__).resolve().parents[1])
    assert sperr3d is not None and sperr3d.exists()
    vol = (
        np.sin(np.linspace(0, 10, 16 * 32 * 48, dtype=np.float32)) * 1000.0 + 2000.0
    ).reshape(16, 32, 48)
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