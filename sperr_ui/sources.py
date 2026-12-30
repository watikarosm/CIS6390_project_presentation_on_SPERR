from __future__ import annotations

import os
import re
import struct
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from sperr_ui.models import RawSeqGeometry, SourceMetadata

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".ts"}


def _natural_sort_key(p: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", p.name)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in parts]


def _normalize_array(arr: np.ndarray, normalize_01: bool, bit_depth: int) -> np.ndarray:
    out = arr.astype(np.float32, copy=False)
    if not normalize_01:
        return out
    scale = float((1 << max(1, bit_depth)) - 1) if bit_depth <= 16 else float(np.max(np.abs(out)) or 1.0)
    if scale <= 0.0:
        return out
    return out / np.float32(scale)


def _frames_to_channel_dict(
    frames: list[np.ndarray],
    color_mode: str,
    normalize_01: bool,
    bit_depth: int,
) -> dict[str, np.ndarray]:
    if not frames:
        return {}
    sample = frames[0]
    if sample.ndim == 2:
        vol = np.stack(frames, axis=0)
        return {"gray": _normalize_array(vol, normalize_01, bit_depth)}

    # 3-channel (or 4-channel) BGR from OpenCV
    if color_mode == "rgb":
        r_list, g_list, b_list = [], [], []
        for f in frames:
            if f.ndim == 2:
                r_list.append(f)
                g_list.append(f)
                b_list.append(f)
            else:
                b_list.append(f[:, :, 0])
                g_list.append(f[:, :, 1])
                r_list.append(f[:, :, 2])
        return {
            "R": _normalize_array(np.stack(r_list, axis=0), normalize_01, bit_depth),
            "G": _normalize_array(np.stack(g_list, axis=0), normalize_01, bit_depth),
            "B": _normalize_array(np.stack(b_list, axis=0), normalize_01, bit_depth),
        }

    gray_frames = []
    for f in frames:
        if f.ndim == 2:
            gray_frames.append(f)
        elif f.shape[2] == 4:
            gray_frames.append(cv2.cvtColor(f, cv2.COLOR_BGRA2GRAY))
        else:
            gray_frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return {"gray": _normalize_array(np.stack(gray_frames, axis=0), normalize_01, bit_depth)}


class FrameSource(ABC):
    metadata: SourceMetadata

    @abstractmethod
    def iter_chunks(
        self,
        start_frame: int,
        end_frame: int,
        chunk_size: int,
        color_mode: str = "grayscale",
        normalize_01: bool = False,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        ...

    @abstractmethod
    def read_preview_frame(self, frame_idx: int = 0) -> np.ndarray:
        ...

    def close(self) -> None:
        return None


class VideoSource(FrameSource):
    def __init__(self, path: Path) -> None:
        self.path = path
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0

        # If container does not report frame count, count sequentially
        ret, first = cap.read()
        channels = 3 if (ret and first is not None and first.ndim == 3) else 1
        dmin = float(first.min()) if ret and first is not None else 0.0
        dmax = float(first.max()) if ret and first is not None else 255.0
        if frame_count <= 0:
            cnt = 1 if ret else 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                cnt += 1
            frame_count = cnt
        cap.release()

        size = path.stat().st_size
        self.metadata = SourceMetadata(
            path=str(path),
            source_type="video",
            width=width,
            height=height,
            frame_count=frame_count,
            fps=fps,
            channels=channels,
            native_dtype="uint8",
            bit_depth=8,
            source_file_size=size,
            estimated_raw_float32_bytes=frame_count * height * width * 4,
            needs_geometry=False,
            detected_min=dmin,
            detected_max=dmax,
        )

    def iter_chunks(
        self,
        start_frame: int,
        end_frame: int,
        chunk_size: int,
        color_mode: str = "grayscale",
        normalize_01: bool = False,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        start = max(0, start_frame)
        end = min(self.metadata.frame_count, end_frame)
        if start >= end:
            return

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {self.path}")
        try:
            if start > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            idx = start
            chunk_idx = 0
            buf: list[np.ndarray] = []
            while idx < end:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                buf.append(frame)
                idx += 1
                if len(buf) >= chunk_size:
                    yield chunk_idx, _frames_to_channel_dict(buf, color_mode, normalize_01, 8)
                    chunk_idx += 1
                    buf = []
            if buf:
                yield chunk_idx, _frames_to_channel_dict(buf, color_mode, normalize_01, 8)
        finally:
            cap.release()

    def read_preview_frame(self, frame_idx: int = 0) -> np.ndarray:
        cap = cv2.VideoCapture(str(self.path))
        try:
            idx = max(0, min(frame_idx, max(0, self.metadata.frame_count - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"Failed to read frame {idx} from {self.path}")
            return frame
        finally:
            cap.release()


class ImageSequenceSource(FrameSource):
    def __init__(self, path: Path) -> None:
        self.path = path
        if path.is_dir():
            files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            self.files = sorted(files, key=_natural_sort_key)
        else:
            # Single image path: collect sibling images with same suffix if multiple, else single
            siblings = [
                p for p in path.parent.iterdir() if p.is_file() and p.suffix.lower() == path.suffix.lower()
            ]
            self.files = sorted(siblings, key=_natural_sort_key) if len(siblings) > 1 else [path]

        if not self.files:
            raise ValueError(f"No supported image files found in {path}")

        first = cv2.imread(str(self.files[0]), cv2.IMREAD_UNCHANGED)
        if first is None:
            raise ValueError(f"Could not read image: {self.files[0]}")

        height, width = first.shape[:2]
        channels = 1 if first.ndim == 2 else int(first.shape[2])
        dtype_name = str(first.dtype)
        if first.dtype == np.uint16:
            bit_depth = 16
        elif first.dtype == np.float32:
            bit_depth = 32
        else:
            bit_depth = 8

        total_size = sum(p.stat().st_size for p in self.files)
        self.metadata = SourceMetadata(
            path=str(path),
            source_type="image_sequence",
            width=width,
            height=height,
            frame_count=len(self.files),
            fps=30.0,
            channels=channels,
            native_dtype=dtype_name,
            bit_depth=bit_depth,
            source_file_size=total_size,
            estimated_raw_float32_bytes=len(self.files) * height * width * 4,
            needs_geometry=False,
            detected_min=float(first.min()),
            detected_max=float(first.max()),
            extra={"file_count": len(self.files), "first_file": self.files[0].name},
        )

    def iter_chunks(
        self,
        start_frame: int,
        end_frame: int,
        chunk_size: int,
        color_mode: str = "grayscale",
        normalize_01: bool = False,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        start = max(0, start_frame)
        end = min(len(self.files), end_frame)
        chunk_idx = 0
        for offset in range(start, end, chunk_size):
            batch_files = self.files[offset : min(offset + chunk_size, end)]
            frames: list[np.ndarray] = []
            for fp in batch_files:
                img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
                if img is None:
                    raise ValueError(f"Failed to read image: {fp}")
                frames.append(img)
            yield chunk_idx, _frames_to_channel_dict(
                frames, color_mode, normalize_01, self.metadata.bit_depth
            )
            chunk_idx += 1

    def read_preview_frame(self, frame_idx: int = 0) -> np.ndarray:
        idx = max(0, min(frame_idx, len(self.files) - 1))
        img = cv2.imread(str(self.files[idx]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read image: {self.files[idx]}")
        return img


class NorPixSeqSource(FrameSource):
    MAGIC = 0xFEED

    @classmethod
    def matches(cls, path: Path) -> bool:
        if not path.is_file() or path.stat().st_size < 1024:
            return False
        with path.open("rb") as f:
            head = f.read(4)
        if len(head) < 4:
            return False
        return struct.unpack("<I", head)[0] == cls.MAGIC

    def __init__(self, path: Path) -> None:
        self.path = path
        file_size = path.stat().st_size
        with path.open("rb") as f:
            hdr = f.read(1024)
        if len(hdr) < 600 or struct.unpack_from("<I", hdr, 0)[0] != self.MAGIC:
            raise ValueError(f"Not a valid NorPix .seq file: {path}")

        version = struct.unpack_from("<I", hdr, 540)[0]
        header_size = struct.unpack_from("<I", hdr, 544)[0]
        if header_size not in (1024, 8192):
            header_size = 8192 if version >= 5 else 1024
        width = struct.unpack_from("<I", hdr, 548)[0]
        height = struct.unpack_from("<I", hdr, 552)[0]
        bit_depth = struct.unpack_from("<I", hdr, 556)[0]
        bit_depth_real = struct.unpack_from("<I", hdr, 560)[0]
        image_size_bytes = struct.unpack_from("<I", hdr, 564)[0]
        image_format = struct.unpack_from("<I", hdr, 568)[0]
        allocated_frames = struct.unpack_from("<I", hdr, 572)[0]
        true_image_size = struct.unpack_from("<I", hdr, 580)[0]
        fps = struct.unpack_from("<d", hdr, 584)[0]
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        bytes_per_pixel = 1 if bit_depth <= 8 else (2 if bit_depth <= 16 else 4)
        channels = 3 if image_format in (200, 201) else 1
        expected_img_bytes = width * height * bytes_per_pixel * channels
        if image_size_bytes == 0:
            image_size_bytes = expected_img_bytes
        if true_image_size < image_size_bytes:
            true_image_size = image_size_bytes

        available_frames = max(0, (file_size - header_size) // max(1, true_image_size))
        frame_count = min(allocated_frames, available_frames) if allocated_frames > 0 else available_frames

        self._header_size = header_size
        self._image_size_bytes = image_size_bytes
        self._true_image_size = true_image_size
        self._width = width
        self._height = height
        self._dtype = np.dtype("<u1" if bytes_per_pixel == 1 else ("<u2" if bytes_per_pixel == 2 else "<f4"))
        self._channels = channels
        self._fp = path.open("rb")

        real_depth = bit_depth_real if 0 < bit_depth_real <= 32 else bit_depth
        first = self._read_frame(0) if frame_count > 0 else None
        self.metadata = SourceMetadata(
            path=str(path),
            source_type="norpix_seq",
            width=width,
            height=height,
            frame_count=frame_count,
            fps=fps,
            channels=channels,
            native_dtype=str(self._dtype),
            bit_depth=int(real_depth or 16),
            source_file_size=file_size,
            estimated_raw_float32_bytes=frame_count * height * width * 4 * channels,
            needs_geometry=False,
            detected_min=float(first.min()) if first is not None else None,
            detected_max=float(first.max()) if first is not None else None,
            extra={
                "version": version,
                "header_size": header_size,
                "true_image_size": true_image_size,
                "image_format": image_format,
            },
        )

    def _read_frame(self, idx: int) -> np.ndarray:
        offset = self._header_size + idx * self._true_image_size
        self._fp.seek(offset)
        raw = self._fp.read(self._image_size_bytes)
        arr = np.frombuffer(raw, dtype=self._dtype)
        h, w = self._height, self._width
        if self._channels == 1:
            return arr[: h * w].reshape(h, w).copy()
        return arr[: h * w * self._channels].reshape(h, w, self._channels).copy()

    def iter_chunks(
        self,
        start_frame: int,
        end_frame: int,
        chunk_size: int,
        color_mode: str = "grayscale",
        normalize_01: bool = False,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        start = max(0, start_frame)
        end = min(self.metadata.frame_count, end_frame)
        chunk_idx = 0
        for offset in range(start, end, chunk_size):
            batch = [self._read_frame(i) for i in range(offset, min(offset + chunk_size, end))]
            yield chunk_idx, _frames_to_channel_dict(
                batch, color_mode, normalize_01, self.metadata.bit_depth
            )
            chunk_idx += 1

    def read_preview_frame(self, frame_idx: int = 0) -> np.ndarray:
        idx = max(0, min(frame_idx, max(0, self.metadata.frame_count - 1)))
        return self._read_frame(idx)

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


class FlirSeqSource(FrameSource):
    MAGIC = b"FFF\x00"

    @classmethod
    def matches(cls, path: Path) -> bool:
        if not path.is_file() or path.stat().st_size < 128:
            return False
        with path.open("rb") as f:
            head = f.read(4)
        return head == cls.MAGIC

    def __init__(self, path: Path) -> None:
        self.path = path
        file_size = path.stat().st_size
        self._frame_offsets: list[tuple[int, int, int]] = []  # (pixel_offset, width, height)
        frame_timestamps: list[tuple[int, float]] = []
        self._fp = path.open("rb")

        pos = 0
        while pos + 64 <= file_size:
            self._fp.seek(pos)
            hdr = self._fp.read(64)
            if len(hdr) < 64 or hdr[0:4] != self.MAGIC:
                # Scan forward in 64KB blocks for next FFF\0 magic
                next_pos = self._find_next_magic(pos + 1, file_size)
                if next_pos is None:
                    break
                pos = next_pos
                continue

            # FLIR FFF headers can be little-endian (most PC/CAMCTRL .seq files) or big-endian
            endian = None
            idx_offset = 0
            idx_count = 0
            for cand in ("<", ">"):
                cand_off = struct.unpack_from(f"{cand}I", hdr, 24)[0]
                cand_cnt = struct.unpack_from(f"{cand}I", hdr, 28)[0]
                if 64 <= cand_off < file_size and 1 <= cand_cnt <= 128 and pos + cand_off + cand_cnt * 32 <= file_size:
                    endian = cand
                    idx_offset = cand_off
                    idx_count = cand_cnt
                    break

            if endian is None:
                next_pos = self._find_next_magic(pos + 4, file_size)
                if next_pos is None:
                    break
                pos = next_pos
                continue

            self._fp.seek(pos + idx_offset)
            idx_bytes = self._fp.read(idx_count * 32)
            max_end = pos + idx_offset + idx_count * 32
            found_pix = False
            frame_ts: float | None = None
            for k in range(idx_count):
                rec_off = k * 32
                main_type = struct.unpack_from(f"{endian}H", idx_bytes, rec_off)[0]
                data_offset = struct.unpack_from(f"{endian}I", idx_bytes, rec_off + 12)[0]
                data_size = struct.unpack_from(f"{endian}I", idx_bytes, rec_off + 16)[0]
                if main_type == 0 or data_size == 0:
                    continue
                rec_end = pos + data_offset + data_size
                if rec_end <= file_size and rec_end > max_end:
                    max_end = rec_end
                if main_type == 0x20 and data_size >= 908 and pos + data_offset + 908 <= file_size:
                    self._fp.seek(pos + data_offset + 900)
                    ts_bytes = self._fp.read(8)
                    if len(ts_bytes) == 8:
                        sec, msec = struct.unpack_from(f"{endian}II", ts_bytes, 0)
                        msec = msec & 0xFFFF
                        if msec >= 1000:
                            msec = msec % 1000
                        if sec > 0:
                            frame_ts = float(sec) + float(msec) / 1000.0
                if main_type == 1 and data_size > 32 and pos + data_offset + 32 <= file_size:
                    self._fp.seek(pos + data_offset)
                    pix_hdr = self._fp.read(32)
                    width = struct.unpack_from("<H", pix_hdr, 2)[0]
                    height = struct.unpack_from("<H", pix_hdr, 4)[0]
                    if width == 0 or height == 0 or width > 16384 or height > 16384:
                        width = struct.unpack_from(">H", pix_hdr, 2)[0]
                        height = struct.unpack_from(">H", pix_hdr, 4)[0]
                    pix_off = pos + data_offset + 32
                    if width > 0 and height > 0 and pix_off + width * height * 2 <= file_size:
                        self._frame_offsets.append((pix_off, width, height))
                        found_pix = True

            if found_pix and frame_ts is not None:
                frame_timestamps.append((len(self._frame_offsets) - 1, frame_ts))

            pos = max_end if (found_pix and max_end > pos) else (pos + 4)

        if not self._frame_offsets:
            self._fp.close()
            raise ValueError(f"No valid FLIR FFF frames found in {path}")

        detected_fps = 30.0
        if len(frame_timestamps) >= 2:
            i0, t0 = frame_timestamps[0]
            i1, t1 = frame_timestamps[-1]
            dt = t1 - t0
            df = i1 - i0
            if df > 0 and dt > 0.0:
                cand_fps = df / dt
                if 0.05 <= cand_fps <= 100000.0:
                    detected_fps = cand_fps

        _, width, height = self._frame_offsets[0]
        frame_count = len(self._frame_offsets)
        first = self._read_frame(0)
        self.metadata = SourceMetadata(
            path=str(path),
            source_type="flir_seq",
            width=width,
            height=height,
            frame_count=frame_count,
            fps=detected_fps,
            channels=1,
            native_dtype="uint16",
            bit_depth=16,
            source_file_size=file_size,
            estimated_raw_float32_bytes=frame_count * height * width * 4,
            needs_geometry=False,
            detected_min=float(first.min()),
            detected_max=float(first.max()),
        )

    def _find_next_magic(self, start: int, file_size: int) -> int | None:
        block = 65536
        pos = start
        while pos < file_size:
            self._fp.seek(pos)
            buf = self._fp.read(block + 3)
            if not buf:
                return None
            idx = buf.find(self.MAGIC)
            if idx != -1:
                return pos + idx
            pos += block
        return None

    def _read_frame(self, idx: int) -> np.ndarray:
        pix_off, width, height = self._frame_offsets[idx]
        self._fp.seek(pix_off)
        raw = self._fp.read(width * height * 2)
        return np.frombuffer(raw, dtype="<u2").reshape(height, width).copy()

    def iter_chunks(
        self,
        start_frame: int,
        end_frame: int,
        chunk_size: int,
        color_mode: str = "grayscale",
        normalize_01: bool = False,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        start = max(0, start_frame)
        end = min(self.metadata.frame_count, end_frame)
        chunk_idx = 0
        for offset in range(start, end, chunk_size):
            batch = [self._read_frame(i) for i in range(offset, min(offset + chunk_size, end))]
            yield chunk_idx, _frames_to_channel_dict(batch, "grayscale", normalize_01, 16)
            chunk_idx += 1

    def read_preview_frame(self, frame_idx: int = 0) -> np.ndarray:
        idx = max(0, min(frame_idx, max(0, self.metadata.frame_count - 1)))
        return self._read_frame(idx)

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


class RawSeqSource(FrameSource):
    def __init__(self, path: Path, geometry: RawSeqGeometry | None = None) -> None:
        self.path = path
        file_size = path.stat().st_size
        self.geometry = geometry
        self._fp = None

        if geometry is None:
            self.metadata = SourceMetadata(
                path=str(path),
                source_type="raw_seq",
                width=0,
                height=0,
                frame_count=0,
                fps=30.0,
                channels=1,
                native_dtype="uint16",
                bit_depth=16,
                source_file_size=file_size,
                estimated_raw_float32_bytes=0,
                needs_geometry=True,
            )
            return

        prefix = "<" if geometry.endianness == "little" else ">"
        code_map = {"uint8": "u1", "uint16": "u2", "float32": "f4"}
        self._dtype = np.dtype(prefix + code_map[geometry.dtype])
        self._frame_bytes = geometry.width * geometry.height * self._dtype.itemsize
        self._stride = geometry.frame_stride if geometry.frame_stride and geometry.frame_stride >= self._frame_bytes else self._frame_bytes
        self._header_bytes = geometry.header_bytes
        frame_count = max(0, (file_size - self._header_bytes) // max(1, self._stride))
        self._fp = path.open("rb")

        bit_depth = geometry.bit_depth or (8 if geometry.dtype == "uint8" else (16 if geometry.dtype == "uint16" else 32))
        first = self._read_frame(0) if frame_count > 0 else None
        self.metadata = SourceMetadata(
            path=str(path),
            source_type="raw_seq",
            width=geometry.width,
            height=geometry.height,
            frame_count=frame_count,
            fps=geometry.fps,
            channels=1,
            native_dtype=geometry.dtype,
            bit_depth=bit_depth,
            source_file_size=file_size,
            estimated_raw_float32_bytes=frame_count * geometry.height * geometry.width * 4,
            needs_geometry=False,
            detected_min=float(first.min()) if first is not None else None,
            detected_max=float(first.max()) if first is not None else None,
        )

    def _read_frame(self, idx: int) -> np.ndarray:
        if self._fp is None or self.geometry is None:
            raise ValueError("Raw .seq geometry is required before reading frames.")
        offset = self._header_bytes + idx * self._stride
        self._fp.seek(offset)
        raw = self._fp.read(self._frame_bytes)
        return np.frombuffer(raw, dtype=self._dtype).reshape(self.geometry.height, self.geometry.width).copy()

    def iter_chunks(
        self,
        start_frame: int,
        end_frame: int,
        chunk_size: int,
        color_mode: str = "grayscale",
        normalize_01: bool = False,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        if self.metadata.needs_geometry:
            raise ValueError("Manual raw_override geometry is required to read this .seq file.")
        start = max(0, start_frame)
        end = min(self.metadata.frame_count, end_frame)
        chunk_idx = 0
        for offset in range(start, end, chunk_size):
            batch = [self._read_frame(i) for i in range(offset, min(offset + chunk_size, end))]
            yield chunk_idx, _frames_to_channel_dict(
                batch, "grayscale", normalize_01, self.metadata.bit_depth
            )
            chunk_idx += 1

    def read_preview_frame(self, frame_idx: int = 0) -> np.ndarray:
        idx = max(0, min(frame_idx, max(0, self.metadata.frame_count - 1)))
        return self._read_frame(idx)

    def close(self) -> None:
        if self._fp is not None and not self._fp.closed:
            self._fp.close()


def open_source(path: str | Path, raw_override: RawSeqGeometry | None = None) -> FrameSource:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Source path does not exist: {p}")

    if p.is_dir():
        return ImageSequenceSource(p)

    suffix = p.suffix.lower()
    if suffix in IMAGE_EXTS:
        return ImageSequenceSource(p)

    if suffix == ".seq":
        if raw_override is not None:
            return RawSeqSource(p, geometry=raw_override)
        if NorPixSeqSource.matches(p):
            return NorPixSeqSource(p)
        if FlirSeqSource.matches(p):
            return FlirSeqSource(p)
        return RawSeqSource(p, geometry=None)

    if suffix in VIDEO_EXTS:
        return VideoSource(p)

    # Fallback: try OpenCV video, else raw .seq
    try:
        return VideoSource(p)
    except ValueError:
        return RawSeqSource(p, geometry=raw_override)


def inspect_source(
    path: str | Path,
    raw_override: RawSeqGeometry | None = None,
    with_preflight: bool = True,
) -> SourceMetadata:
    from sperr_ui.preflight import run_preflight

    src = open_source(path, raw_override=raw_override)
    try:
        meta = src.metadata
        if with_preflight and not meta.needs_geometry and meta.frame_count > 0:
            meta = meta.model_copy(update={"preflight": run_preflight(src)})
        return meta
    finally:
        src.close()