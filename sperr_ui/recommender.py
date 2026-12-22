from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from sperr_ui.models import (
    ConfigObservation,
    ConfigRecommendation,
    RunManifest,
    SourceMetadata,
)

_LEDGER_LOCK = threading.Lock()
_LEDGER_FILENAME = "config_profiles.json"


def resolution_tier(width: int, height: int) -> str:
    px = max(0, int(width)) * max(0, int(height))
    if px <= 320 * 240:
        return "small"
    if px <= 640 * 480:
        return "sd"
    if px <= 1280 * 720:
        return "hd"
    if px <= 1920 * 1080:
        return "fhd"
    return "uhd"


def _ledger_path(runs_dir: Path) -> Path:
    return Path(runs_dir) / _LEDGER_FILENAME


def load_observations(runs_dir: Path) -> list[ConfigObservation]:
    lp = _ledger_path(runs_dir)
    if not lp.is_file():
        return []
    with _LEDGER_LOCK:
        try:
            raw = json.loads(lp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
    if not isinstance(raw, list):
        return []
    out: list[ConfigObservation] = []
    for item in raw:
        try:
            out.append(ConfigObservation.model_validate(item))
        except Exception:
            continue
    return out


def _save_observations(runs_dir: Path, items: list[ConfigObservation]) -> None:
    lp = _ledger_path(runs_dir)
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = lp.with_suffix(".json.tmp")
    payload = [obs.model_dump() for obs in items]
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(lp)


def record_observation(runs_dir: Path, obs: ConfigObservation) -> None:
    with _LEDGER_LOCK:
        lp = _ledger_path(runs_dir)
        items: list[ConfigObservation] = []
        if lp.is_file():
            try:
                raw = json.loads(lp.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for row in raw:
                        try:
                            items.append(ConfigObservation.model_validate(row))
                        except Exception:
                            pass
            except (OSError, json.JSONDecodeError):
                items = []
        items.append(obs)
        # Keep ledger bounded to most recent 5000 entries
        if len(items) > 5000:
            items = items[-5000:]
        _save_observations(runs_dir, items)


def record_run_manifest(runs_dir: Path, manifest: RunManifest) -> None:
    rm = manifest.raw_metrics
    if rm is None:
        return
    comp_tp = next((s.mb_per_sec for s in manifest.stage_throughputs if s.stage == "sperr_compress"), None)
    rel_pwe = (
        manifest.config.sperr_value / rm.data_range
        if manifest.config.sperr_mode == "pwe" and rm.data_range > 0
        else None
    )
    obs = ConfigObservation(
        recorded_at=manifest.created_at,
        origin="run",
        run_id=manifest.run_id,
        source_type=manifest.source.source_type,
        band_tag=manifest.band_tag,
        native_dtype=manifest.source.native_dtype,
        bit_depth=manifest.source.bit_depth,
        color_mode=manifest.config.color_mode,
        resolution_tier=resolution_tier(manifest.source.width, manifest.source.height),
        sperr_mode=manifest.config.sperr_mode,
        sperr_value=manifest.config.sperr_value,
        relative_pwe=rel_pwe,
        chunk_size=manifest.config.chunk_size,
        normalize_01=manifest.config.normalize_01,
        compression_ratio=rm.compression_ratio,
        size_reduction_pct=rm.size_reduction_pct,
        psnr_db=rm.psnr_db,
        maxae=rm.maxae,
        pwe_passed=rm.pwe_passed,
        throughput_mb_s=comp_tp,
        bottleneck=manifest.roofline_plan.bottleneck,
    )
    record_observation(runs_dir, obs)


def record_sweep_results(
    runs_dir: Path,
    sweep_result: dict[str, Any],
    color_mode: str,
    chunk_size: int,
    normalize_01: bool,
) -> None:
    src = sweep_result.get("source") or {}
    now = datetime.now(timezone.utc).isoformat()
    tier = resolution_tier(int(src.get("width") or 0), int(src.get("height") or 0))
    dmin = src.get("detected_min")
    dmax = src.get("detected_max")
    span = (float(dmax) - float(dmin)) if (dmin is not None and dmax is not None and float(dmax) > float(dmin)) else 0.0

    for pt in sweep_result.get("results") or []:
        mode = pt.get("sperr_mode") or sweep_result.get("sperr_mode") or "pwe"
        val = float(pt["target"])
        rel_pwe = (val / span) if (mode == "pwe" and span > 0) else None
        obs = ConfigObservation(
            recorded_at=now,
            origin="sweep",
            run_id=sweep_result.get("sweep_id"),
            source_type=str(src.get("source_type") or "unknown"),
            band_tag=str(sweep_result.get("band_tag") or "Visible"),
            native_dtype=str(src.get("native_dtype") or "uint8"),
            bit_depth=int(src.get("bit_depth") or 8),
            color_mode=color_mode,
            resolution_tier=tier,
            sperr_mode=mode,
            sperr_value=val,
            relative_pwe=rel_pwe,
            chunk_size=chunk_size,
            normalize_01=normalize_01,
            compression_ratio=float(pt["compression_ratio"]),
            size_reduction_pct=float(pt["size_reduction_pct"]),
            psnr_db=pt.get("psnr_db"),
            maxae=float(pt["maxae"]),
            pwe_passed=pt.get("pwe_passed"),
        )
        record_observation(runs_dir, obs)


def _heuristic_recommendation(
    meta: SourceMetadata,
    priority: Literal["max_accuracy", "balanced", "max_storage"],
) -> ConfigRecommendation:
    pf = meta.preflight
    is_int = pf.is_integer_valued if pf is not None else (meta.native_dtype != "float32")
    balanced = pf.suggested_pwe_balanced if (pf and pf.suggested_pwe_balanced) else (1.0 if meta.bit_depth > 8 else 0.5)

    if priority == "max_accuracy":
        val = 0.4 if is_int else round(balanced * 0.25, 6)
        rationale = (
            "Heuristic (no prior runs): PWE=0.4 guarantees exact integer recovery after rounding for discrete sensors."
            if is_int
            else "Heuristic (no prior runs): tight PWE bound (~0.25x balanced) for maximum float32 fidelity."
        )
    elif priority == "max_storage":
        val = round(balanced * 4.0, 4)
        rationale = "Heuristic (no prior runs): relaxed PWE (~4x balanced) for higher compression ratio; run Accuracy Sweep to refine."
    else:
        val = balanced
        rationale = "Heuristic (no prior runs): balanced PWE derived from pre-flight signal range and noise floor."

    return ConfigRecommendation(
        source="heuristic",
        match_level="heuristic",
        priority=priority,
        sample_count=0,
        sperr_mode="pwe",
        sperr_value=float(val),
        chunk_size=100,
        normalize_01=False,
        rationale=rationale,
    )


def recommend_config(
    runs_dir: Path,
    meta: SourceMetadata,
    band_tag: str,
    color_mode: str = "grayscale",
    priority: Literal["max_accuracy", "balanced", "max_storage"] = "balanced",
) -> ConfigRecommendation:
    observations = load_observations(runs_dir)
    if not observations:
        return _heuristic_recommendation(meta, priority)

    tier = resolution_tier(meta.width, meta.height)
    exact = [
        o
        for o in observations
        if o.source_type == meta.source_type
        and o.band_tag == band_tag
        and o.native_dtype == meta.native_dtype
        and o.bit_depth == meta.bit_depth
        and o.color_mode == color_mode
        and o.resolution_tier == tier
    ]
    match_level: Literal["exact", "relaxed", "heuristic"] = "exact"
    candidates = exact

    if not candidates:
        relaxed = [
            o
            for o in observations
            if o.source_type == meta.source_type
            and o.native_dtype == meta.native_dtype
            and o.color_mode == color_mode
        ]
        if relaxed:
            candidates = relaxed
            match_level = "relaxed"
        else:
            return _heuristic_recommendation(meta, priority)

    passing = [o for o in candidates if o.pwe_passed is not False]
    pool = passing if passing else candidates

    def _psnr_val(o: ConfigObservation) -> float:
        return float(o.psnr_db) if o.psnr_db is not None else 999.0

    if priority == "max_accuracy":
        best = max(pool, key=lambda o: (_psnr_val(o), -o.maxae, o.compression_ratio))
    elif priority == "max_storage":
        best = max(pool, key=lambda o: (o.compression_ratio, _psnr_val(o)))
    else:
        high_fid = [o for o in pool if _psnr_val(o) >= 55.0]
        if high_fid:
            best = max(high_fid, key=lambda o: (o.compression_ratio, _psnr_val(o)))
        else:
            best = max(pool, key=lambda o: (o.compression_ratio * min(_psnr_val(o), 120.0)))

    return ConfigRecommendation(
        source="empirical",
        match_level=match_level,
        priority=priority,
        sample_count=len(candidates),
        sperr_mode=best.sperr_mode,
        sperr_value=best.sperr_value,
        chunk_size=best.chunk_size,
        normalize_01=best.normalize_01,
        expected_ratio=round(best.compression_ratio, 3),
        expected_reduction_pct=round(best.size_reduction_pct, 2),
        expected_psnr_db=round(best.psnr_db, 2) if best.psnr_db is not None else None,
        expected_maxae=best.maxae,
        rationale=(
            f"Learned from {len(candidates)} {match_level}-match observation(s): "
            f"achieved {best.compression_ratio:.2f}:1 ({best.size_reduction_pct:.1f}% saved), "
            f"MaxAE={best.maxae:.4g}"
            + (f", PSNR={best.psnr_db:.1f} dB" if best.psnr_db is not None else ", PSNR=inf")
        ),
    )