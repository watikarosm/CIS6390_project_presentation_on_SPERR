from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HardwareProfile(BaseModel):
    logical_cores: int
    physical_cores: int
    total_ram_bytes: int
    available_ram_bytes: int
    cpu_model: str = "Unknown CPU"


class RooflinePlan(BaseModel):
    workers: int
    omp_threads: int
    per_worker_ram_bytes: int
    total_working_set_bytes: int
    ram_budget_bytes: int
    bottleneck: Literal["compute-bound", "memory-capacity-bound", "io-bandwidth-bound"]
    ram_warning: str | None = None
    num_tasks: int = 1
    manual_override: bool = False


class StageThroughput(BaseModel):
    stage: str
    bytes_processed: int
    frames_processed: int
    elapsed_sec: float
    mb_per_sec: float
    frames_per_sec: float
    regime: Literal["compute-bound", "memory-bandwidth-bound", "io-bandwidth-bound"]


class RawSeqGeometry(BaseModel):
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    dtype: Literal["uint8", "uint16", "float32"] = "uint16"
    endianness: Literal["little", "big"] = "little"
    bit_depth: int | None = None
    header_bytes: int = Field(0, ge=0)
    frame_stride: int | None = None
    fps: float = Field(30.0, gt=0)


class PreflightReport(BaseModel):
    frames_sampled: int = 0
    has_nan_or_inf: bool = False
    nan_inf_count: int = 0
    flat_frame_count: int = 0
    is_integer_valued: bool = True
    effective_bit_depth: int = 8
    signal_min: float = 0.0
    signal_max: float = 0.0
    signal_range: float = 0.0
    estimated_noise_std: float = 0.0
    temporal_diff_mean: float = 0.0
    suggested_pwe_exact_int: float | None = None
    suggested_pwe_balanced: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ConfigObservation(BaseModel):
    recorded_at: str
    origin: Literal["run", "sweep"]
    run_id: str | None = None
    source_type: str
    band_tag: str
    native_dtype: str
    bit_depth: int
    color_mode: str
    resolution_tier: str
    sperr_mode: Literal["pwe", "psnr", "bpp"]
    sperr_value: float
    relative_pwe: float | None = None
    chunk_size: int
    normalize_01: bool = False
    compression_ratio: float
    size_reduction_pct: float
    psnr_db: float | None = None
    maxae: float
    pwe_passed: bool | None = None
    throughput_mb_s: float | None = None
    bottleneck: str | None = None


class ConfigRecommendation(BaseModel):
    source: Literal["empirical", "heuristic"]
    match_level: Literal["exact", "relaxed", "heuristic"]
    priority: Literal["max_accuracy", "balanced", "max_storage"]
    sample_count: int = 0
    sperr_mode: Literal["pwe", "psnr", "bpp"] = "pwe"
    sperr_value: float = 0.01
    chunk_size: int = 100
    normalize_01: bool = False
    expected_ratio: float | None = None
    expected_reduction_pct: float | None = None
    expected_psnr_db: float | None = None
    expected_maxae: float | None = None
    rationale: str = ""


class SourceMetadata(BaseModel):
    path: str
    source_type: Literal["video", "image_sequence", "norpix_seq", "flir_seq", "raw_seq"]
    width: int = 0
    height: int = 0
    frame_count: int = 0
    fps: float = 30.0
    channels: int = 1
    native_dtype: str = "uint8"
    bit_depth: int = 8
    source_file_size: int = 0
    estimated_raw_float32_bytes: int = 0
    needs_geometry: bool = False
    detected_min: float | None = None
    detected_max: float | None = None
    preflight: PreflightReport | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    source_path: str
    band_tag: Literal["SWIR", "MWIR", "LWIR", "Broadband", "Visible"] = "Visible"
    color_mode: Literal["grayscale", "rgb"] = "grayscale"
    start_frame: int = Field(0, ge=0)
    end_frame: int | None = None
    chunk_size: int = Field(100, ge=1)
    sperr_mode: Literal["pwe", "psnr", "bpp"] = "pwe"
    sperr_value: float = Field(1e-2, gt=0)
    decompress_scope: Literal["first", "all"] = "all"
    normalize_01: bool = False
    auto_purge_raw: bool = False
    raw_override: RawSeqGeometry | None = None
    manual_workers: int | None = None
    manual_omp_threads: int | None = None
    build_mp4: bool = True


class ChunkMetrics(BaseModel):
    chunk_index: int
    channel: str
    frame_count: int
    raw_size: int
    stream_size: int
    compression_ratio: float
    size_reduction_pct: float
    mae: float
    mse: float
    rmse: float
    maxae: float
    data_min: float
    data_max: float
    data_range: float
    psnr_db: float | None = None
    psnr_display: str = "inf"
    pwe_bound: float | None = None
    pwe_passed: bool | None = None


class RawMetricsSummary(BaseModel):
    source_file_size: int
    total_raw_size: int
    total_stream_size: int
    compression_ratio: float
    size_reduction_pct: float
    vs_source_ratio: float | None = None
    vs_source_reduction_pct: float | None = None
    mae: float
    mse: float
    rmse: float
    maxae: float
    data_min: float
    data_max: float
    data_range: float
    psnr_db: float | None = None
    psnr_display: str = "inf"
    pwe_bound: float | None = None
    pwe_passed: bool | None = None


class VideoMetricsSummary(BaseModel):
    frames_compared: int
    mae: float
    mse: float
    rmse: float
    maxae: float
    psnr_db: float | None = None
    psnr_display: str = "inf"
    orig_mp4_size: int = 0
    recon_mp4_size: int = 0


class ChunkRecord(BaseModel):
    chunk_index: int
    start_frame: int
    frame_count: int
    height: int
    width: int
    channels: list[str]
    orig_raw_files: dict[str, str] = Field(default_factory=dict)
    stream_files: dict[str, str] = Field(default_factory=dict)
    stream_sha256: dict[str, str] = Field(default_factory=dict)
    stream_sizes: dict[str, int] = Field(default_factory=dict)
    decomp_raw_files: dict[str, str] = Field(default_factory=dict)
    ref_min: dict[str, float] = Field(default_factory=dict)
    ref_max: dict[str, float] = Field(default_factory=dict)
    decompressed: bool = False


class CommandLogEntry(BaseModel):
    stage: str
    command: list[str]
    returncode: int
    elapsed_sec: float
    stdout: str = ""
    stderr: str = ""


class RunManifest(BaseModel):
    run_id: str
    created_at: str
    band_tag: str
    source: SourceMetadata
    config: PipelineConfig
    sperr3d_path: str
    sperr3d_version: str = ""
    hardware: HardwareProfile
    roofline_plan: RooflinePlan
    stage_throughputs: list[StageThroughput] = Field(default_factory=list)
    chunks: list[ChunkRecord] = Field(default_factory=list)
    chunk_metrics: list[ChunkMetrics] = Field(default_factory=list)
    raw_metrics: RawMetricsSummary | None = None
    video_metrics: VideoMetricsSummary | None = None
    orig_mp4: str | None = None
    recon_mp4: str | None = None
    raw_purged: bool = False
    commands: list[CommandLogEntry] = Field(default_factory=list)


class SweepConfig(BaseModel):
    source_path: str
    band_tag: Literal["SWIR", "MWIR", "LWIR", "Broadband", "Visible"] = "Visible"
    color_mode: Literal["grayscale", "rgb"] = "grayscale"
    start_frame: int = Field(0, ge=0)
    chunk_size: int = Field(50, ge=1)
    sperr_mode: Literal["pwe", "psnr", "bpp"] = "pwe"
    targets: list[float] = Field(default_factory=lambda: [1.0, 0.1, 0.01, 0.001])
    normalize_01: bool = False
    raw_override: RawSeqGeometry | None = None


class BatchConfig(BaseModel):
    items: list[PipelineConfig]
    manual_workers: int | None = None
    manual_omp_threads: int | None = None
    max_io_workers: int = Field(4, ge=1)
    ram_budget_fraction: float = Field(0.60, gt=0.05, le=0.95)


class RestoreConfig(BaseModel):
    manifest_path: str
    output_format: Literal["mp4", "raw", "tiff", "png"] = "mp4"
    output_dir: str | None = None
    chunk_indices: list[int] | None = None
    fps: float | None = None
    stream_dir: str | None = None
    stream_files: list[str] | None = None
    verify_integrity: bool = True


class BatchRestoreConfig(BaseModel):
    manifest_paths: list[str]
    output_format: Literal["mp4", "raw", "tiff", "png"] = "mp4"
    output_dir: str | None = None
    stream_dir: str | None = None
    chunk_indices: list[int] | None = None
    fps: float | None = None
    verify_integrity: bool = True
    manual_workers: int | None = None
    manual_omp_threads: int | None = None
    max_io_workers: int = Field(4, ge=1)
    ram_budget_fraction: float = Field(0.60, gt=0.05, le=0.95)