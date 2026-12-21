from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

from sperr_ui.models import RawSeqGeometry
from sperr_ui.sources import inspect_source, open_source


def _make_norpix_seq(path: Path, frames: int = 12, width: int = 32, height: int = 24) -> np.ndarray:
    header_size = 1024
    img_bytes = width * height * 2
    true_img_size = img_bytes + 8  # 8-byte timestamp trailer per frame

    header = bytearray(header_size)
    struct.pack_into("<I", header, 0, 0xFEED)
    struct.pack_into("<I", header, 540, 3)  # version
    struct.pack_into("<I", header, 544, header_size)
    struct.pack_into("<I", header, 548, width)
    struct.pack_into("<I", header, 552, height)
    struct.pack_into("<I", header, 556, 16)  # bit_depth
    struct.pack_into("<I", header, 560, 14)  # bit_depth_real
    struct.pack_into("<I", header, 564, img_bytes)
    struct.pack_into("<I", header, 568, 100)  # monochrome
    struct.pack_into("<I", header, 572, frames)
    struct.pack_into("<I", header, 580, true_img_size)
    struct.pack_into("<d", header, 584, 25.0)  # fps

    data = np.zeros((frames, height, width), dtype=np.uint16)
    with path.open("wb") as f:
        f.write(header)
        for i in range(frames):
            frame = np.full((height, width), 1000 + i * 1200, dtype=np.uint16)
            frame[0, 0] = 16383  # 14-bit peak
            data[i] = frame
            f.write(frame.tobytes())
            f.write(b"\x00" * 8)
    return data


def _make_flir_seq(
    path: Path, frames: int = 6, width: int = 32, height: int = 24, endian: str = ">"
) -> np.ndarray:
    data = np.zeros((frames, height, width), dtype=np.uint16)
    with path.open("wb") as f:
        for i in range(frames):
            frame = np.full((height, width), 5000 + i * 500, dtype=np.uint16)
            frame[1, 2] = 42000
            data[i] = frame

            # 64-byte FFF header
            fff_hdr = bytearray(64)
            fff_hdr[0:4] = b"FFF\x00"
            struct.pack_into(f"{endian}I", fff_hdr, 20, 100)  # version
            struct.pack_into(f"{endian}I", fff_hdr, 24, 64)   # index offset
            struct.pack_into(f"{endian}I", fff_hdr, 28, 1)    # index count

            # 32-byte index entry (type=1 raw pixels)
            pixel_hdr_size = 32
            pixel_payload = frame.astype("<u2").tobytes()
            data_offset = 64 + 32
            data_size = pixel_hdr_size + len(pixel_payload)
            idx_entry = bytearray(32)
            struct.pack_into(f"{endian}H", idx_entry, 0, 1)  # main_type = raw pixels
            struct.pack_into(f"{endian}H", idx_entry, 2, 1)  # sub_type
            struct.pack_into(f"{endian}I", idx_entry, 4, 100)
            struct.pack_into(f"{endian}I", idx_entry, 8, 1)
            struct.pack_into(f"{endian}I", idx_entry, 12, data_offset)
            struct.pack_into(f"{endian}I", idx_entry, 16, data_size)

            # 32-byte raw pixel record header
            pix_hdr = bytearray(pixel_hdr_size)
            struct.pack_into("<H", pix_hdr, 0, 2)
            struct.pack_into("<H", pix_hdr, 2, width)
            struct.pack_into("<H", pix_hdr, 4, height)

            f.write(fff_hdr)
            f.write(idx_entry)
            f.write(pix_hdr)
            f.write(pixel_payload)
    return data


def test_norpix_seq_auto_detect_and_full_precision(tmp_path: Path):
    seq_path = tmp_path / "swir_test.seq"
    expected = _make_norpix_seq(seq_path, frames=12, width=32, height=24)

    meta = inspect_source(seq_path)
    assert meta.source_type == "norpix_seq"
    assert meta.width == 32
    assert meta.height == 24
    assert meta.frame_count == 12
    assert meta.bit_depth == 14
    assert meta.fps == 25.0
    assert meta.needs_geometry is False

    src = open_source(seq_path)
    try:
        chunks = list(src.iter_chunks(0, 12, chunk_size=5, color_mode="grayscale", normalize_01=False))
        assert [c[1]["gray"].shape for c in chunks] == [(5, 24, 32), (5, 24, 32), (2, 24, 32)]
        rebuilt = np.concatenate([c[1]["gray"] for c in chunks], axis=0)
        assert rebuilt.dtype == np.float32
        assert np.array_equal(rebuilt, expected.astype(np.float32))
        assert float(rebuilt.max()) == 16383.0
    finally:
        src.close()


def test_flir_seq_auto_detect_and_streaming(tmp_path: Path):
    seq_path = tmp_path / "lwir_flir.seq"
    expected = _make_flir_seq(seq_path, frames=6, width=32, height=24)

    meta = inspect_source(seq_path)
    assert meta.source_type == "flir_seq"
    assert meta.width == 32
    assert meta.height == 24
    assert meta.frame_count == 6
    assert meta.bit_depth == 16
    assert meta.needs_geometry is False

    src = open_source(seq_path)
    try:
        chunks = list(src.iter_chunks(0, 6, chunk_size=4, color_mode="grayscale", normalize_01=False))
        rebuilt = np.concatenate([c[1]["gray"] for c in chunks], axis=0)
        assert rebuilt.dtype == np.float32
        assert np.array_equal(rebuilt, expected.astype(np.float32))
        assert float(rebuilt.max()) == 42000.0
    finally:
        src.close()


def test_flir_seq_little_endian_header_auto_detect(tmp_path: Path):
    seq_path = tmp_path / "lwir_flir_le.seq"
    expected = _make_flir_seq(seq_path, frames=4, width=32, height=24, endian="<")

    meta = inspect_source(seq_path)
    assert meta.source_type == "flir_seq"
    assert meta.width == 32
    assert meta.height == 24
    assert meta.frame_count == 4
    assert meta.bit_depth == 16
    assert meta.needs_geometry is False

    src = open_source(seq_path)
    try:
        chunks = list(src.iter_chunks(0, 4, chunk_size=4, color_mode="grayscale", normalize_01=False))
        rebuilt = np.concatenate([c[1]["gray"] for c in chunks], axis=0)
        assert rebuilt.dtype == np.float32
        assert np.array_equal(rebuilt, expected.astype(np.float32))
    finally:
        src.close()


def test_raw_headerless_seq_fallback_and_manual_geometry(tmp_path: Path):
    seq_path = tmp_path / "broadband_raw.seq"
    expected = np.arange(5 * 24 * 32, dtype="<u2").reshape(5, 24, 32)
    seq_path.write_bytes(expected.tobytes())

    meta = inspect_source(seq_path)
    assert meta.source_type == "raw_seq"
    assert meta.needs_geometry is True

    geom = RawSeqGeometry(width=32, height=24, dtype="uint16", endianness="little", bit_depth=16, fps=60.0)
    meta2 = inspect_source(seq_path, raw_override=geom)
    assert meta2.needs_geometry is False
    assert meta2.frame_count == 5
    assert meta2.width == 32 and meta2.height == 24

    src = open_source(seq_path, raw_override=geom)
    try:
        chunks = list(src.iter_chunks(0, 5, chunk_size=10, color_mode="grayscale", normalize_01=False))
        assert len(chunks) == 1
        vol = chunks[0][1]["gray"]
        assert vol.dtype == np.float32
        assert np.array_equal(vol, expected.astype(np.float32))
    finally:
        src.close()


def test_image_sequence_natural_sort_and_16bit_tiff(tmp_path: Path):
    seq_dir = tmp_path / "tiff_seq"
    seq_dir.mkdir()
    names = ["frame_1.tif", "frame_2.tif", "frame_3.tif", "frame_9.tif", "frame_10.tif"]
    for idx, name in enumerate(names):
        img = np.full((20, 28), (idx + 1) * 1000, dtype=np.uint16)
        assert cv2.imwrite(str(seq_dir / name), img)

    meta = inspect_source(seq_dir)
    assert meta.source_type == "image_sequence"
    assert meta.frame_count == 5
    assert meta.bit_depth == 16
    assert meta.width == 28 and meta.height == 20

    src = open_source(seq_dir)
    try:
        chunks = list(src.iter_chunks(0, 5, chunk_size=10, color_mode="grayscale", normalize_01=False))
        vol = chunks[0][1]["gray"]
        assert vol.shape == (5, 20, 28)
        # Verify natural order: frame_10.tif (value 5000) is last, not second
        means = [float(vol[i].mean()) for i in range(5)]
        assert means == [1000.0, 2000.0, 3000.0, 4000.0, 5000.0]
    finally:
        src.close()


def test_mp4_video_grayscale_and_rgb(tmp_path: Path):
    mp4_path = tmp_path / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, 15.0, (48, 32))
    assert writer.isOpened()
    for i in range(10):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        frame[:, :, 0] = 20 + i * 10  # B
        frame[:, :, 1] = 100          # G
        frame[:, :, 2] = 200 - i * 5  # R
        writer.write(frame)
    writer.release()

    meta = inspect_source(mp4_path)
    assert meta.source_type == "video"
    assert meta.width == 48 and meta.height == 32
    assert meta.frame_count == 10
    assert meta.channels == 3

    src = open_source(mp4_path)
    try:
        gray_chunks = list(src.iter_chunks(0, 10, chunk_size=6, color_mode="grayscale", normalize_01=False))
        assert [c[1]["gray"].shape for c in gray_chunks] == [(6, 32, 48), (4, 32, 48)]
        assert gray_chunks[0][1]["gray"].dtype == np.float32

        rgb_chunks = list(src.iter_chunks(0, 10, chunk_size=10, color_mode="rgb", normalize_01=False))
        assert set(rgb_chunks[0][1].keys()) == {"R", "G", "B"}
        assert rgb_chunks[0][1]["R"].shape == (10, 32, 48)
        assert rgb_chunks[0][1]["R"].dtype == np.float32
    finally:
        src.close()