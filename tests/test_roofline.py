from sperr_ui.models import HardwareProfile
from sperr_ui.roofline import (
    classify_stage_throughput,
    estimate_worker_ram_bytes,
    plan_roofline_concurrency,
    probe_hardware,
)


def test_roofline_prevents_oversubscription_and_respects_io_cap():
    hw = HardwareProfile(
        logical_cores=32,
        physical_cores=24,
        total_ram_bytes=128 * 1024**3,
        available_ram_bytes=100 * 1024**3,
        cpu_model="Test CPU",
    )
    plan = plan_roofline_concurrency(
        hw, num_tasks=8, chunk_frames=100, height=480, width=640, channels=1
    )
    assert plan.workers == 4
    assert plan.omp_threads == 6
    assert plan.workers * plan.omp_threads <= hw.physical_cores
    assert plan.bottleneck == "io-bandwidth-bound"
    assert plan.ram_warning is None


def test_roofline_clamps_on_low_ram():
    hw = HardwareProfile(
        logical_cores=16,
        physical_cores=8,
        total_ram_bytes=4 * 1024**3,
        available_ram_bytes=1 * 1024**3,
        cpu_model="Low RAM Laptop",
    )
    # 100 * 1080 * 1920 * 4 * 3 * 3.0 ~= 7.46 GB > 0.6 GB budget -> clamps to 1 worker with warning
    plan = plan_roofline_concurrency(
        hw, num_tasks=4, chunk_frames=100, height=1080, width=1920, channels=3
    )
    assert plan.workers == 1
    assert plan.omp_threads == 8
    assert plan.bottleneck == "memory-capacity-bound"
    assert plan.ram_warning is not None


def test_roofline_compute_bound_and_probe_hardware():
    hw = HardwareProfile(
        logical_cores=4,
        physical_cores=2,
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=24 * 1024**3,
        cpu_model="Dual Core",
    )
    plan = plan_roofline_concurrency(
        hw, num_tasks=6, chunk_frames=50, height=240, width=320, channels=1
    )
    assert plan.workers == 2
    assert plan.omp_threads == 1
    assert plan.workers * plan.omp_threads <= hw.physical_cores
    assert plan.bottleneck == "compute-bound"

    real_hw = probe_hardware()
    assert real_hw.logical_cores >= 1
    assert real_hw.physical_cores >= 1
    assert real_hw.available_ram_bytes > 0

    w_ram = estimate_worker_ram_bytes(100, 480, 640, 1)
    assert w_ram == int(100 * 480 * 640 * 4 * 1 * 3.0)

    tp = classify_stage_throughput("sperr_compress", 10 * 1024 * 1024, 100, 0.5, real_hw)
    assert tp.mb_per_sec > 0
    assert tp.frames_per_sec > 0
    assert tp.regime in ("compute-bound", "memory-bandwidth-bound", "io-bandwidth-bound")