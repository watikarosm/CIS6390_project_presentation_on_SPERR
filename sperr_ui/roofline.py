from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from sperr_ui.models import HardwareProfile, RooflinePlan, StageThroughput


def _probe_linux_cpu() -> tuple[int, int, str]:
    logical = os.cpu_count() or 1
    physical = logical
    model = platform.processor() or "Unknown CPU"

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            pairs: set[tuple[str, str]] = set()
            phys_id = "0"
            core_id: str | None = None
            for line in text.splitlines():
                if line.startswith("model name") and ":" in line:
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("physical id") and ":" in line:
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id") and ":" in line:
                    core_id = line.split(":", 1)[1].strip()
                    pairs.add((phys_id, core_id))
            if pairs:
                physical = len(pairs)
        except OSError:
            pass

    if physical == logical:
        try:
            out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
            cores_per_socket = None
            sockets = 1
            for line in out.splitlines():
                if line.startswith("Core(s) per socket:") and ":" in line:
                    cores_per_socket = int(line.split(":", 1)[1].strip())
                elif line.startswith("Socket(s):") and ":" in line:
                    sockets = int(line.split(":", 1)[1].strip())
                elif line.startswith("Model name:") and ":" in line:
                    model = line.split(":", 1)[1].strip()
            if cores_per_socket and cores_per_socket > 0:
                physical = max(1, cores_per_socket * sockets)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return logical, min(logical, max(1, physical)), model


def _probe_memory_bytes() -> tuple[int, int]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            total = 0
            available = 0
            free = 0
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                elif line.startswith("MemFree:"):
                    free = int(line.split()[1]) * 1024
            if total > 0:
                return total, available if available > 0 else max(free, total // 2)
        except (OSError, ValueError):
            pass

    # Portable fallback (Windows / macOS)
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if hasattr(ctypes, "windll") and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
    except Exception:
        pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        total = int(page_size * phys_pages)
        return total, int(total * 0.6)
    except (AttributeError, ValueError, OSError):
        fallback = 8 * 1024**3
        return fallback, 4 * 1024**3


def probe_hardware() -> HardwareProfile:
    logical, physical, model = _probe_linux_cpu()
    total_ram, avail_ram = _probe_memory_bytes()
    return HardwareProfile(
        logical_cores=logical,
        physical_cores=physical,
        total_ram_bytes=total_ram,
        available_ram_bytes=avail_ram,
        cpu_model=model,
    )


def estimate_worker_ram_bytes(
    chunk_frames: int,
    height: int,
    width: int,
    channels: int,
    safety_factor: float = 3.0,
) -> int:
    return int(max(1, chunk_frames) * max(1, height) * max(1, width) * 4 * max(1, channels) * safety_factor)


def plan_roofline_concurrency(
    hw: HardwareProfile,
    num_tasks: int,
    chunk_frames: int,
    height: int,
    width: int,
    channels: int,
    ram_budget_fraction: float = 0.60,
    max_io_workers: int = 4,
    manual_workers: int | None = None,
    manual_omp_threads: int | None = None,
) -> RooflinePlan:
    tasks = max(1, int(num_tasks))
    phys = max(1, int(hw.physical_cores))
    w_ram = estimate_worker_ram_bytes(chunk_frames, height, width, channels, safety_factor=3.0)
    ram_budget = max(1, int(hw.available_ram_bytes * ram_budget_fraction))
    ram_limited_workers = max(1, ram_budget // max(1, w_ram))
    io_cap = max(1, int(max_io_workers))

    manual_override = manual_workers is not None or manual_omp_threads is not None
    if manual_workers is not None:
        workers = max(1, min(int(manual_workers), phys))
    else:
        workers = max(1, min(tasks, phys, ram_limited_workers, io_cap))

    if manual_omp_threads is not None:
        omp_threads = max(1, min(int(manual_omp_threads), max(1, phys // workers)))
    else:
        omp_threads = max(1, phys // workers)

    total_ws = workers * w_ram
    ram_warning: str | None = None
    if total_ws > ram_budget:
        ram_warning = (
            f"Estimated working set ({total_ws / (1024**3):.2f} GiB) exceeds "
            f"{int(ram_budget_fraction * 100)}% available RAM budget "
            f"({ram_budget / (1024**3):.2f} GiB). Consider lowering chunk_size."
        )

    if total_ws > ram_budget or (ram_limited_workers < min(tasks, phys, io_cap)):
        bottleneck = "memory-capacity-bound"
    elif io_cap < min(tasks, phys, ram_limited_workers):
        bottleneck = "io-bandwidth-bound"
    else:
        bottleneck = "compute-bound"

    return RooflinePlan(
        workers=workers,
        omp_threads=omp_threads,
        per_worker_ram_bytes=w_ram,
        total_working_set_bytes=total_ws,
        ram_budget_bytes=ram_budget,
        bottleneck=bottleneck,
        ram_warning=ram_warning,
        num_tasks=tasks,
        manual_override=manual_override,
    )


def classify_stage_throughput(
    stage: str,
    bytes_processed: int,
    frames_processed: int,
    elapsed_sec: float,
    hw: HardwareProfile,
) -> StageThroughput:
    dt = max(elapsed_sec, 1e-6)
    mb_per_sec = (bytes_processed / (1024 * 1024)) / dt
    fps = frames_processed / dt

    stage_lower = stage.lower()
    if "sperr" in stage_lower or "compress" in stage_lower or "decompress" in stage_lower:
        regime = "compute-bound"
    elif "decode" in stage_lower or "encode" in stage_lower or "mp4" in stage_lower or "io" in stage_lower:
        regime = "io-bandwidth-bound"
    else:
        regime = "memory-bandwidth-bound"

    return StageThroughput(
        stage=stage,
        bytes_processed=int(bytes_processed),
        frames_processed=int(frames_processed),
        elapsed_sec=round(dt, 4),
        mb_per_sec=round(mb_per_sec, 2),
        frames_per_sec=round(fps, 2),
        regime=regime,
    )