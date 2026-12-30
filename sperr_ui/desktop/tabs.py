"""Secondary workflow tabs for wesperr desktop GUI: Batch, Sweep, Restore, and Run History."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sperr_ui.config import AppSettings
from sperr_ui.desktop.theme import fmt_bytes
from sperr_ui.desktop.workers import (
    run_batch_in_spawned_process,
    run_batch_restore_in_spawned_process,
    start_worker,
)
from sperr_ui.models import (
    BatchConfig,
    BatchRestoreConfig,
    PipelineConfig,
    RawSeqGeometry,
    RestoreConfig,
    RunManifest,
    SweepConfig,
)
from sperr_ui.pipeline import (
    discover_archives,
    match_streams_to_manifest,
    restore_archive,
    run_accuracy_sweep,
)
from sperr_ui.roofline import plan_roofline_concurrency, probe_hardware

BAND_TAGS: tuple[str, ...] = ("Visible", "SWIR", "MWIR", "LWIR", "Broadband")


def _parse_optional_int(text: str) -> int | None:
    s = text.strip()
    if not s:
        return None
    val = int(s)
    return val if val >= 1 else None


def _parse_optional_float(text: str) -> float | None:
    s = text.strip()
    if not s:
        return None
    val = float(s)
    return val if val > 0.0 else None


class BatchTab(QWidget):
    """Multi-Video & Multi-Sensor Roofline Batch Pipeline tab."""

    inspect_run_requested = Signal(str)
    batch_completed = Signal(dict)

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._get_settings = settings_provider
        self._queue: list[dict[str, str]] = []
        self._active_thread: QThread | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header_row = QHBoxLayout()
        title = QLabel("Multi-Video & Multi-Sensor Batch Pipeline (Roofline Multiprocessing)", self)
        title.setStyleSheet("font-size: 14px; font-weight: 700; color: #93c5fd;")
        header_row.addWidget(title, 1)

        self.browse_add_btn = QPushButton("+ Browse & Add File", self)
        self.browse_add_btn.clicked.connect(self._on_browse_add_file)
        header_row.addWidget(self.browse_add_btn)

        self.browse_dir_btn = QPushButton("+ Add Image Folder", self)
        self.browse_dir_btn.clicked.connect(self._on_browse_add_dir)
        header_row.addWidget(self.browse_dir_btn)

        self.clear_btn = QPushButton("Clear Queue", self)
        self.clear_btn.clicked.connect(self._on_clear_queue)
        header_row.addWidget(self.clear_btn)
        root.addLayout(header_row)

        # Shared batch settings
        cfg_box = QGroupBox("Batch SPERR & Concurrency Settings", self)
        grid = QGridLayout(cfg_box)
        grid.setSpacing(6)

        self.sperr_mode_combo = QComboBox(cfg_box)
        for label, key in (("PWE", "pwe"), ("PSNR", "psnr"), ("BPP", "bpp")):
            self.sperr_mode_combo.addItem(label, key)
        grid.addWidget(QLabel("SPERR Mode", cfg_box), 0, 0)
        grid.addWidget(self.sperr_mode_combo, 0, 1)

        self.sperr_value_spin = QDoubleSpinBox(cfg_box)
        self.sperr_value_spin.setDecimals(6)
        self.sperr_value_spin.setRange(1e-6, 1e6)
        self.sperr_value_spin.setValue(0.01)
        grid.addWidget(QLabel("Target Value", cfg_box), 0, 2)
        grid.addWidget(self.sperr_value_spin, 0, 3)

        self.chunk_size_spin = QSpinBox(cfg_box)
        self.chunk_size_spin.setRange(1, 100000)
        self.chunk_size_spin.setValue(100)
        self.chunk_size_spin.valueChanged.connect(lambda _v: self.refresh_roofline_plan())
        grid.addWidget(QLabel("Chunk Size", cfg_box), 0, 4)
        grid.addWidget(self.chunk_size_spin, 0, 5)

        self.max_io_spin = QSpinBox(cfg_box)
        self.max_io_spin.setRange(1, 64)
        self.max_io_spin.setValue(4)
        self.max_io_spin.valueChanged.connect(lambda _v: self.refresh_roofline_plan())
        grid.addWidget(QLabel("Max I/O Workers", cfg_box), 1, 0)
        grid.addWidget(self.max_io_spin, 1, 1)

        self.manual_workers_edit = QLineEdit(cfg_box)
        self.manual_workers_edit.setPlaceholderText("auto")
        self.manual_workers_edit.textChanged.connect(lambda _t: self.refresh_roofline_plan())
        grid.addWidget(QLabel("Manual Workers", cfg_box), 1, 2)
        grid.addWidget(self.manual_workers_edit, 1, 3)

        self.manual_omp_edit = QLineEdit(cfg_box)
        self.manual_omp_edit.setPlaceholderText("auto")
        self.manual_omp_edit.textChanged.connect(lambda _t: self.refresh_roofline_plan())
        grid.addWidget(QLabel("Manual OMP", cfg_box), 1, 4)
        grid.addWidget(self.manual_omp_edit, 1, 5)

        self.build_mp4_check = QCheckBox("Build Preview MP4s", cfg_box)
        self.build_mp4_check.setChecked(False)
        grid.addWidget(self.build_mp4_check, 2, 0, 1, 2)

        self.auto_purge_check = QCheckBox("Auto-purge temp .raw", cfg_box)
        self.auto_purge_check.setChecked(False)
        grid.addWidget(self.auto_purge_check, 2, 2, 1, 2)

        self.normalize_01_check = QCheckBox("Normalize [0, 1]", cfg_box)
        self.normalize_01_check.setChecked(False)
        grid.addWidget(self.normalize_01_check, 2, 4, 1, 2)

        root.addWidget(cfg_box)

        # Roofline banner
        rf_row = QHBoxLayout()
        self.roofline_label = QLabel("Add files to compute Roofline multiprocessing plan.", self)
        self.roofline_label.setStyleSheet(
            "background-color: #1a1e28; border: 1px solid #2c3342; border-radius: 4px; padding: 6px 8px;"
        )
        rf_row.addWidget(self.roofline_label, 1)
        self.bottleneck_label = QLabel("—", self)
        self.bottleneck_label.setStyleSheet(
            "background-color: #262c3a; color: #93c5fd; border-radius: 4px; padding: 6px 10px; font-weight: 600;"
        )
        rf_row.addWidget(self.bottleneck_label)
        root.addLayout(rf_row)

        # Queue table
        self.queue_table = QTableWidget(0, 4, self)
        self.queue_table.setHorizontalHeaderLabels(["Source Path", "Band", "Color", "Remove"])
        self.queue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.queue_table.setAlternatingRowColors(True)
        root.addWidget(self.queue_table, 1)

        # Run + Progress
        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Run Roofline Batch Pipeline", self)
        self.run_btn.setProperty("primary", True)
        self.run_btn.clicked.connect(self._on_run_batch)
        run_row.addWidget(self.run_btn)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        run_row.addWidget(self.progress_bar, 1)

        self.progress_label = QLabel("Idle", self)
        run_row.addWidget(self.progress_label)
        root.addLayout(run_row)

        # Results
        self.agg_label = QLabel("", self)
        self.agg_label.setStyleSheet("color: #93c5fd; font-weight: 600;")
        root.addWidget(self.agg_label)

        self.results_table = QTableWidget(0, 7, self)
        self.results_table.setHorizontalHeaderLabels(
            ["Source", "Band", "Status", "Ratio", "Reduction", "MaxAE", "Inspect"]
        )
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.results_table.setAlternatingRowColors(True)
        root.addWidget(self.results_table, 1)

    def add_source(
        self,
        path: str,
        band_tag: str = "Visible",
        color_mode: str = "grayscale",
    ) -> None:
        clean = path.strip()
        if not clean:
            return
        self._queue.append({"path": clean, "band_tag": band_tag, "color_mode": color_mode})
        self._rebuild_queue_table()
        self.refresh_roofline_plan()

    def _rebuild_queue_table(self) -> None:
        self.queue_table.setRowCount(len(self._queue))
        for row, entry in enumerate(self._queue):
            self.queue_table.setItem(row, 0, QTableWidgetItem(entry["path"]))

            band_combo = QComboBox(self.queue_table)
            for b in BAND_TAGS:
                band_combo.addItem(b, b)
            idx = band_combo.findData(entry["band_tag"])
            if idx >= 0:
                band_combo.setCurrentIndex(idx)
            band_combo.currentIndexChanged.connect(
                lambda _i, r=row, cb=band_combo: self._update_queue_field(r, "band_tag", str(cb.currentData()))
            )
            self.queue_table.setCellWidget(row, 1, band_combo)

            col_combo = QComboBox(self.queue_table)
            col_combo.addItem("Grayscale", "grayscale")
            col_combo.addItem("RGB", "rgb")
            c_idx = col_combo.findData(entry["color_mode"])
            if c_idx >= 0:
                col_combo.setCurrentIndex(c_idx)
            col_combo.currentIndexChanged.connect(
                lambda _i, r=row, cb=col_combo: self._update_queue_field(r, "color_mode", str(cb.currentData()))
            )
            self.queue_table.setCellWidget(row, 2, col_combo)

            rm_btn = QPushButton("Remove", self.queue_table)
            rm_btn.clicked.connect(lambda _chk=False, r=row: self._remove_queue_row(r))
            self.queue_table.setCellWidget(row, 3, rm_btn)

    def _update_queue_field(self, row: int, key: str, value: str) -> None:
        if 0 <= row < len(self._queue):
            self._queue[row][key] = value

    def _remove_queue_row(self, row: int) -> None:
        if 0 <= row < len(self._queue):
            self._queue.pop(row)
            self._rebuild_queue_table()
            self.refresh_roofline_plan()

    def _on_clear_queue(self) -> None:
        self._queue.clear()
        self._rebuild_queue_table()
        self.refresh_roofline_plan()

    def _on_browse_add_file(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Add Video or .seq File to Batch Queue",
            str(Path.home()),
            "Media & SEQ (*.seq *.mp4 *.mov *.mkv *.avi *.webm);;All Files (*)",
        )
        if chosen:
            self.add_source(chosen)

    def _on_browse_add_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Add Image Sequence Folder", str(Path.home()))
        if chosen:
            self.add_source(chosen)

    def refresh_roofline_plan(self) -> None:
        if not self._queue:
            self.roofline_label.setText("Add files to compute Roofline multiprocessing plan.")
            self.bottleneck_label.setText("—")
            return
        try:
            manual_w = _parse_optional_int(self.manual_workers_edit.text())
            manual_omp = _parse_optional_int(self.manual_omp_edit.text())
        except ValueError:
            self.roofline_label.setText("Invalid manual worker or OMP thread value.")
            return

        hw = probe_hardware()
        plan = plan_roofline_concurrency(
            hw=hw,
            num_tasks=len(self._queue),
            chunk_frames=int(self.chunk_size_spin.value()),
            height=480,
            width=640,
            channels=1,
            max_io_workers=int(self.max_io_spin.value()),
            manual_workers=manual_w,
            manual_omp_threads=manual_omp,
        )
        mode_str = "Manual" if plan.manual_override else "Auto Roofline"
        self.roofline_label.setText(
            f"{mode_str}: {plan.workers} workers × {plan.omp_threads} OMP threads | "
            f"Working set {fmt_bytes(plan.total_working_set_bytes)} / Budget {fmt_bytes(plan.ram_budget_bytes)}"
        )
        self.bottleneck_label.setText(plan.bottleneck)

    def _on_run_batch(self) -> None:
        if self._active_thread is not None and self._active_thread.isRunning():
            return
        if not self._queue:
            QMessageBox.information(self, "Empty Queue", "Add at least one file or folder to the batch queue.")
            return
        try:
            manual_w = _parse_optional_int(self.manual_workers_edit.text())
            manual_omp = _parse_optional_int(self.manual_omp_edit.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Manual Workers and OMP Threads must be positive integers.")
            return

        mode = str(self.sperr_mode_combo.currentData() or "pwe")
        val = float(self.sperr_value_spin.value())
        chunk_sz = int(self.chunk_size_spin.value())
        build_mp4 = self.build_mp4_check.isChecked()
        auto_purge = self.auto_purge_check.isChecked()
        norm_01 = self.normalize_01_check.isChecked()

        items = [
            PipelineConfig(
                source_path=entry["path"],
                band_tag=entry["band_tag"],  # type: ignore[arg-type]
                color_mode=entry["color_mode"],  # type: ignore[arg-type]
                chunk_size=chunk_sz,
                sperr_mode=mode,  # type: ignore[arg-type]
                sperr_value=val,
                normalize_01=norm_01,
                auto_purge_raw=auto_purge,
                build_mp4=build_mp4,
            )
            for entry in self._queue
        ]
        batch_cfg = BatchConfig(
            items=items,
            manual_workers=manual_w,
            manual_omp_threads=manual_omp,
            max_io_workers=int(self.max_io_spin.value()),
        )
        settings = self._get_settings()

        self.run_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText("Starting batch…")

        self._active_thread, _ = start_worker(
            self,
            lambda cb: run_batch_in_spawned_process(batch_cfg, settings, progress_cb=cb),
            on_progress=self._on_progress,
            on_finished=self._on_finished,
            on_failed=self._on_failed,
        )

    def _on_progress(self, payload: dict[str, Any]) -> None:
        pct = int(round(max(0.0, min(1.0, float(payload.get("progress", 0.0)))) * 100.0))
        self.progress_bar.setValue(pct)
        self.progress_label.setText(str(payload.get("message", "Running…")))

    def _on_finished(self, result: dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.progress_label.setText("Batch complete")

        agg = result.get("aggregate") or {}
        self.agg_label.setText(
            f"Completed: {result.get('completed', 0)} | Failed: {result.get('failed', 0)} | "
            f"Ratio: {agg.get('compression_ratio', 0):.2f}:1 | "
            f"Reduction: {agg.get('size_reduction_pct', 0):.1f}% | "
            f"MaxAE: {agg.get('maxae', 0):.4g} | Elapsed: {agg.get('elapsed_sec', 0):.2f}s"
        )

        items = result.get("items") or []
        self.results_table.setRowCount(len(items))
        for row, item in enumerate(items):
            src_name = Path(str(item.get("source_path", ""))).name
            rm = item.get("raw_metrics") or {}
            self.results_table.setItem(row, 0, QTableWidgetItem(src_name))
            self.results_table.setItem(row, 1, QTableWidgetItem(str(item.get("band_tag", ""))))
            self.results_table.setItem(row, 2, QTableWidgetItem(str(item.get("status", ""))))
            self.results_table.setItem(
                row, 3, QTableWidgetItem(f"{rm['compression_ratio']:.2f}:1" if "compression_ratio" in rm else "—")
            )
            self.results_table.setItem(
                row, 4, QTableWidgetItem(f"{rm['size_reduction_pct']:.1f}%" if "size_reduction_pct" in rm else "—")
            )
            self.results_table.setItem(
                row, 5, QTableWidgetItem(f"{rm['maxae']:.4g}" if "maxae" in rm else str(item.get("error", "—")))
            )
            run_id = item.get("run_id")
            if run_id:
                btn = QPushButton("Inspect", self.results_table)
                btn.clicked.connect(lambda _chk=False, rid=str(run_id): self.inspect_run_requested.emit(rid))
                self.results_table.setCellWidget(row, 6, btn)
            else:
                self.results_table.setItem(row, 6, QTableWidgetItem("—"))

        self.batch_completed.emit(result)

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_label.setText(f"Failed: {err}")
        QMessageBox.critical(self, "Batch Failed", err)

    def shutdown(self) -> None:
        if self._active_thread is not None and self._active_thread.isRunning():
            self._active_thread.quit()
            self._active_thread.wait(5000)


class SweepTab(QWidget):
    """Accuracy vs. Storage Sweep tab."""

    apply_target_requested = Signal(str, float)

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._get_settings = settings_provider
        self._default_source: str = ""
        self._default_band: str = "Visible"
        self._default_color: str = "grayscale"
        self._default_raw_override: RawSeqGeometry | None = None
        self._active_thread: QThread | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        title = QLabel("Accuracy vs. Storage Sweep", self)
        title.setStyleSheet("font-size: 14px; font-weight: 700; color: #93c5fd;")
        root.addWidget(title)

        form = QGridLayout()
        self.source_edit = QLineEdit(self)
        self.source_edit.setPlaceholderText("Uses current source from Compress & Compare if blank")
        form.addWidget(QLabel("Source Path", self), 0, 0)
        form.addWidget(self.source_edit, 0, 1, 1, 3)

        self.mode_combo = QComboBox(self)
        for label, key in (("PWE", "pwe"), ("PSNR", "psnr"), ("BPP", "bpp")):
            self.mode_combo.addItem(label, key)
        form.addWidget(QLabel("SPERR Mode", self), 1, 0)
        form.addWidget(self.mode_combo, 1, 1)

        self.targets_edit = QLineEdit("1.0, 0.1, 0.01, 0.001", self)
        form.addWidget(QLabel("Targets (comma-sep)", self), 1, 2)
        form.addWidget(self.targets_edit, 1, 3)

        self.sample_frames_spin = QSpinBox(self)
        self.sample_frames_spin.setRange(1, 5000)
        self.sample_frames_spin.setValue(50)
        form.addWidget(QLabel("Sample Frames", self), 2, 0)
        form.addWidget(self.sample_frames_spin, 2, 1)

        self.normalize_01_check = QCheckBox("Normalize [0, 1]", self)
        form.addWidget(self.normalize_01_check, 2, 2, 1, 2)
        root.addLayout(form)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Run Accuracy Sweep", self)
        self.run_btn.setProperty("primary", True)
        self.run_btn.clicked.connect(self._on_run_sweep)
        run_row.addWidget(self.run_btn)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        run_row.addWidget(self.progress_bar, 1)

        self.status_label = QLabel("Idle", self)
        run_row.addWidget(self.status_label)
        root.addLayout(run_row)

        self.results_table = QTableWidget(0, 9, self)
        self.results_table.setHorizontalHeaderLabels(
            ["Target", "RAW Size", "Stream Size", "Ratio", "Reduction", "MAE", "MaxAE", "PSNR", "Action"]
        )
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.results_table.setAlternatingRowColors(True)
        root.addWidget(self.results_table, 1)

    def set_default_source(
        self,
        path: str,
        band_tag: str,
        color_mode: str,
        raw_override: RawSeqGeometry | None,
    ) -> None:
        self._default_source = path
        self._default_band = band_tag
        self._default_color = color_mode
        self._default_raw_override = raw_override

    def parse_targets(self, raw_text: str) -> list[float]:
        out: list[float] = []
        for tok in raw_text.split(","):
            s = tok.strip()
            if not s:
                continue
            val = float(s)
            if val <= 0.0:
                raise ValueError(f"Sweep target must be > 0, got {val}")
            out.append(val)
        if not out:
            raise ValueError("Enter at least one positive target value.")
        return out

    def _emit_apply(self, mode: str, target: float) -> None:
        self.apply_target_requested.emit(mode, float(target))

    def _on_run_sweep(self) -> None:
        if self._active_thread is not None and self._active_thread.isRunning():
            return
        src_path = self.source_edit.text().strip() or self._default_source.strip()
        if not src_path:
            QMessageBox.information(self, "No Source", "Select a source in Compress & Compare or enter a path.")
            return
        try:
            targets = self.parse_targets(self.targets_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Targets", str(exc))
            return

        mode = str(self.mode_combo.currentData() or "pwe")
        cfg = SweepConfig(
            source_path=src_path,
            band_tag=self._default_band,  # type: ignore[arg-type]
            color_mode=self._default_color,  # type: ignore[arg-type]
            chunk_size=int(self.sample_frames_spin.value()),
            sperr_mode=mode,  # type: ignore[arg-type]
            targets=targets,
            normalize_01=self.normalize_01_check.isChecked(),
            raw_override=self._default_raw_override,
        )
        settings = self._get_settings()

        self.run_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Running sweep…")

        self._active_thread, _ = start_worker(
            self,
            lambda cb: run_accuracy_sweep(cfg, settings, progress_cb=cb),
            on_progress=self._on_progress,
            on_finished=self._on_finished,
            on_failed=self._on_failed,
        )

    def _on_progress(self, payload: dict[str, Any]) -> None:
        pct = int(round(max(0.0, min(1.0, float(payload.get("progress", 0.0)))) * 100.0))
        self.progress_bar.setValue(pct)
        self.status_label.setText(str(payload.get("message", "Running…")))

    def _on_finished(self, payload: dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText("Sweep complete")

        rows = payload.get("results") or []
        self.results_table.setRowCount(len(rows))
        for row_idx, rec in enumerate(rows):
            mode = str(rec.get("sperr_mode", "pwe"))
            target = float(rec.get("target", 0.0))
            self.results_table.setItem(row_idx, 0, QTableWidgetItem(f"{mode.upper()}={target:g}"))
            self.results_table.setItem(row_idx, 1, QTableWidgetItem(fmt_bytes(rec.get("raw_size"))))
            self.results_table.setItem(row_idx, 2, QTableWidgetItem(fmt_bytes(rec.get("stream_size"))))
            self.results_table.setItem(row_idx, 3, QTableWidgetItem(f"{rec.get('compression_ratio', 0):.2f}:1"))
            self.results_table.setItem(row_idx, 4, QTableWidgetItem(f"{rec.get('size_reduction_pct', 0):.1f}%"))
            self.results_table.setItem(row_idx, 5, QTableWidgetItem(f"{rec.get('mae', 0):.4g}"))
            self.results_table.setItem(row_idx, 6, QTableWidgetItem(f"{rec.get('maxae', 0):.4g}"))
            self.results_table.setItem(row_idx, 7, QTableWidgetItem(str(rec.get("psnr_display", "—"))))

            apply_btn = QPushButton("Apply", self.results_table)
            apply_btn.clicked.connect(lambda _chk=False, m=mode, t=target: self._emit_apply(m, t))
            self.results_table.setCellWidget(row_idx, 8, apply_btn)

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.status_label.setText(f"Failed: {err}")
        QMessageBox.critical(self, "Sweep Failed", err)

    def shutdown(self) -> None:
        if self._active_thread is not None and self._active_thread.isRunning():
            self._active_thread.quit()
            self._active_thread.wait(5000)


class RestoreTab(QWidget):
    """Single & Batch SPERR Archive Restore / Decompress tab."""

    preview_restored_requested = Signal(dict)

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._get_settings = settings_provider
        self._active_thread: QThread | None = None
        self._queued_paths: list[str] = []
        self._last_result: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        title = QLabel("Restore / Decompress SPERR Archive (Single & Batch)", self)
        title.setStyleSheet("font-size: 14px; font-weight: 700; color: #93c5fd;")
        root.addWidget(title)

        desc = QLabel(
            "Decompress a single archive or a batch of bundled .zip / separated manifest.json + .stream archives "
            "back to MP4, full-precision float32 RAW, 16-bit/8-bit TIFF (.zip), or PNG (.zip) with SHA-256 verification.",
            self,
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #9ca3af;")
        root.addWidget(desc)

        form = QFormLayout()
        path_row = QHBoxLayout()
        self.manifest_edit = QLineEdit(self)
        self.manifest_edit.setPlaceholderText("Single archive: /path/to/manifest.json, run folder, or *_archive.zip")
        path_row.addWidget(self.manifest_edit, 1)
        browse_btn = QPushButton("Browse File…", self)
        browse_btn.clicked.connect(self._on_browse_manifest)
        path_row.addWidget(browse_btn)
        form.addRow("Single Archive", path_row)

        stream_row = QHBoxLayout()
        self.stream_dir_edit = QLineEdit(self)
        self.stream_dir_edit.setPlaceholderText(
            "Optional: separate .stream folder / shared pool (auto-matched by SHA-256 / size)"
        )
        stream_row.addWidget(self.stream_dir_edit, 1)
        stream_btn = QPushButton("Browse Folder…", self)
        stream_btn.clicked.connect(self._on_browse_stream_dir)
        stream_row.addWidget(stream_btn)
        form.addRow("Separate .stream Folder", stream_row)

        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(self)
        self.output_dir_edit.setPlaceholderText("Optional: custom output folder (defaults to <run_dir>/restored/)")
        out_row.addWidget(self.output_dir_edit, 1)
        out_btn = QPushButton("Browse Folder…", self)
        out_btn.clicked.connect(self._on_browse_output_dir)
        out_row.addWidget(out_btn)
        form.addRow("Output Folder", out_row)

        opts_row = QHBoxLayout()
        self.format_combo = QComboBox(self)
        self.format_combo.addItem("MP4 Video (Anchored)", "mp4")
        self.format_combo.addItem("Full-Precision float32 RAW (.raw)", "raw")
        self.format_combo.addItem("16-bit / 8-bit TIFF Sequence (.zip)", "tiff")
        self.format_combo.addItem("PNG Image Sequence (.zip)", "png")
        opts_row.addWidget(self.format_combo, 2)

        self.fps_edit = QLineEdit(self)
        self.fps_edit.setPlaceholderText("FPS override (optional)")
        opts_row.addWidget(self.fps_edit, 1)

        self.chunk_range_edit = QLineEdit(self)
        self.chunk_range_edit.setPlaceholderText("Chunks (e.g. 0, 2-4; blank=all)")
        opts_row.addWidget(self.chunk_range_edit, 1)
        form.addRow("Format / FPS / Chunks", opts_row)

        self.verify_integrity_check = QCheckBox(
            "Verify .stream SHA-256 & byte size before decompressing (blocks mismatched files)", self
        )
        self.verify_integrity_check.setChecked(True)
        form.addRow("Integrity Check", self.verify_integrity_check)
        root.addLayout(form)

        # Batch Queue Controls
        batch_bar = QHBoxLayout()
        batch_lbl = QLabel("Batch Queue (leave empty to restore Single Archive above):", self)
        batch_lbl.setStyleSheet("color: #9ca3af; font-weight: 600;")
        batch_bar.addWidget(batch_lbl)
        batch_bar.addStretch(1)

        add_files_btn = QPushButton("Add Archives (.zip / .json)…", self)
        add_files_btn.clicked.connect(self._on_add_batch_files)
        batch_bar.addWidget(add_files_btn)

        add_folder_btn = QPushButton("Add Folder…", self)
        add_folder_btn.clicked.connect(self._on_add_batch_folder)
        batch_bar.addWidget(add_folder_btn)

        clear_btn = QPushButton("Clear Queue", self)
        clear_btn.clicked.connect(self._on_clear_queue)
        batch_bar.addWidget(clear_btn)
        root.addLayout(batch_bar)

        self.queue_table = QTableWidget(0, 5, self)
        self.queue_table.setHorizontalHeaderLabels(["Archive / Manifest", "Status", "Frames", "Output", "Actions"])
        self.queue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.queue_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.queue_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.queue_table.setMinimumHeight(140)
        root.addWidget(self.queue_table, 1)

        run_row = QHBoxLayout()
        self.verify_btn = QPushButton("Verify / Match Streams", self)
        self.verify_btn.clicked.connect(self._on_verify_streams)
        run_row.addWidget(self.verify_btn)

        self.run_btn = QPushButton("Decompress & Restore", self)
        self.run_btn.setProperty("primary", True)
        self.run_btn.clicked.connect(self._on_run_restore)
        run_row.addWidget(self.run_btn)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        run_row.addWidget(self.progress_bar, 1)

        self.status_label = QLabel("Idle", self)
        run_row.addWidget(self.status_label)
        root.addLayout(run_row)

        result_row = QHBoxLayout()
        self.result_label = QLabel("", self)
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result_label.setStyleSheet(
            "background-color: #1a1e28; border: 1px solid #2c3342; border-radius: 4px; padding: 8px;"
        )
        self.result_label.hide()
        result_row.addWidget(self.result_label, 1)

        self.preview_btn = QPushButton("Preview in Viewer", self)
        self.preview_btn.setProperty("primary", True)
        self.preview_btn.clicked.connect(self._on_preview_last)
        self.preview_btn.hide()
        result_row.addWidget(self.preview_btn)

        self.open_folder_btn = QPushButton("Open Output Folder", self)
        self.open_folder_btn.clicked.connect(self._on_open_last_folder)
        self.open_folder_btn.hide()
        result_row.addWidget(self.open_folder_btn)
        root.addLayout(result_row)

    @staticmethod
    def parse_chunk_indices(text: str) -> list[int] | None:
        raw = text.strip()
        if not raw:
            return None
        indices: set[int] = set()
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if lo < 0 or hi < lo:
                    raise ValueError(f"Invalid chunk range: {tok!r}")
                indices.update(range(lo, hi + 1))
            else:
                idx = int(tok)
                if idx < 0:
                    raise ValueError(f"Chunk index must be >= 0: {tok!r}")
                indices.add(idx)
        return sorted(indices) if indices else None

    def set_manifest_path(self, path: str) -> None:
        self.manifest_edit.setText(path)

    def add_archive_paths(self, paths: list[str]) -> None:
        existing = set(self._queued_paths)
        for p in paths:
            s = str(p).strip()
            if s and s not in existing:
                existing.add(s)
                self._queued_paths.append(s)
                row = self.queue_table.rowCount()
                self.queue_table.insertRow(row)
                self.queue_table.setItem(row, 0, QTableWidgetItem(s))
                self.queue_table.setItem(row, 1, QTableWidgetItem("Queued"))
                self.queue_table.setItem(row, 2, QTableWidgetItem("—"))
                self.queue_table.setItem(row, 3, QTableWidgetItem("—"))
                self.queue_table.setItem(row, 4, QTableWidgetItem("—"))

    def _on_browse_manifest(self) -> None:
        start = str(self._get_settings().runs_dir)
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select SPERR Archive (manifest.json or .zip)",
            start,
            "SPERR Archive (manifest.json *.zip);;Manifest (*.json);;ZIP Archive (*.zip);;All Files (*)",
        )
        if chosen:
            self.manifest_edit.setText(chosen)

    def _on_browse_stream_dir(self) -> None:
        start = self.stream_dir_edit.text().strip() or str(self._get_settings().runs_dir)
        chosen = QFileDialog.getExistingDirectory(self, "Select Folder Containing .stream Files", start)
        if chosen:
            self.stream_dir_edit.setText(chosen)

    def _on_browse_output_dir(self) -> None:
        start = self.output_dir_edit.text().strip() or str(self._get_settings().runs_dir)
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Folder for Restored Files", start)
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _on_add_batch_files(self) -> None:
        start = str(self._get_settings().runs_dir)
        chosen, _ = QFileDialog.getOpenFileNames(
            self,
            "Select SPERR Archives (.zip or manifest .json)",
            start,
            "SPERR Archives (*.zip *.json);;ZIP Archives (*.zip);;Manifests (*.json);;All Files (*)",
        )
        if chosen:
            self.add_archive_paths(chosen)

    def _on_add_batch_folder(self) -> None:
        start = str(self._get_settings().runs_dir)
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of SPERR Archives (.zip / .json)", start)
        if not folder:
            return
        try:
            found = discover_archives(folder)
        except Exception as exc:
            QMessageBox.critical(self, "Scan Error", str(exc))
            return
        if not found:
            QMessageBox.information(self, "No Archives Found", f"No SPERR .zip or manifest .json files found in:\n{folder}")
            return
        self.add_archive_paths([str(p) for p in found])

    def _on_clear_queue(self) -> None:
        self._queued_paths.clear()
        self.queue_table.setRowCount(0)

    def _on_verify_streams(self) -> None:
        sdir = self.stream_dir_edit.text().strip() or None
        try:
            chunk_indices = self.parse_chunk_indices(self.chunk_range_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Chunk Subset", str(exc))
            return

        if self._queued_paths:
            ok_cnt = 0
            fail_cnt = 0
            for row, mp in enumerate(self._queued_paths):
                try:
                    rep = match_streams_to_manifest(mp, search_dir=sdir, chunk_indices=chunk_indices)
                    if rep.get("ok"):
                        ok_cnt += 1
                        methods = sorted({m["verified_by"] for m in rep.get("matched", [])})
                        status_txt = f"PASS ({','.join(methods) or 'ok'})"
                    else:
                        fail_cnt += 1
                        status_txt = (
                            f"FAIL ({len(rep.get('mismatched', []))} mismatch, {len(rep.get('missing', []))} missing)"
                        )
                except Exception as exc:
                    fail_cnt += 1
                    status_txt = f"ERROR: {exc}"
                self.queue_table.setItem(row, 1, QTableWidgetItem(status_txt))
            self.preview_btn.hide()
            self.open_folder_btn.hide()
            self.result_label.setText(
                f"Batch Integrity Check: {ok_cnt} passed, {fail_cnt} failed out of {len(self._queued_paths)} archives."
            )
            self.result_label.show()
            return

        mpath = self.manifest_edit.text().strip()
        if not mpath:
            QMessageBox.information(self, "No Archive", "Choose a Single Archive or add items to the Batch Queue first.")
            return
        try:
            report = match_streams_to_manifest(mpath, search_dir=sdir, chunk_indices=chunk_indices)
        except Exception as exc:
            QMessageBox.critical(self, "Verification Error", str(exc))
            return

        matched = report.get("matched") or []
        mismatched = report.get("mismatched") or []
        missing = report.get("missing") or []
        status = "PASS — all streams verified" if report.get("ok") else "FAIL — mismatch or missing streams"
        lines = [
            f"Integrity Check: {status} (Run: {report.get('run_id', '')})",
            f"Matched: {len(matched)} | Mismatched: {len(mismatched)} | Missing: {len(missing)}",
        ]
        for m in matched[:6]:
            lines.append(
                f"  ✓ Chunk {m['chunk_index']} ({m['channel']}): {Path(m['matched_path']).name} [{m['verified_by']}]"
            )
        if len(matched) > 6:
            lines.append(f"  … and {len(matched) - 6} more matched")
        for bad in mismatched[:4]:
            lines.append(f"  ✗ MISMATCH Chunk {bad['chunk_index']} ({bad['channel']}): {bad['reason']}")
        for miss in missing[:4]:
            lines.append(f"  ✗ MISSING Chunk {miss['chunk_index']} ({miss['channel']}): {miss['expected_rel']}")
        self.preview_btn.hide()
        self.open_folder_btn.hide()
        self.result_label.setText("\n".join(lines))
        self.result_label.show()

    def _on_run_restore(self) -> None:
        if self._active_thread is not None and self._active_thread.isRunning():
            return
        try:
            fps = _parse_optional_float(self.fps_edit.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid FPS", "FPS Override must be a positive number.")
            return
        try:
            chunk_indices = self.parse_chunk_indices(self.chunk_range_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Chunk Subset", str(exc))
            return

        sdir = self.stream_dir_edit.text().strip() or None
        odir = self.output_dir_edit.text().strip() or None
        fmt = str(self.format_combo.currentData() or "mp4")
        verify = self.verify_integrity_check.isChecked()
        settings = self._get_settings()

        if self._queued_paths:
            bcfg = BatchRestoreConfig(
                manifest_paths=list(self._queued_paths),
                output_format=fmt,  # type: ignore[arg-type]
                output_dir=odir,
                stream_dir=sdir,
                chunk_indices=chunk_indices,
                fps=fps,
                verify_integrity=verify,
            )
            self.run_btn.setEnabled(False)
            self.progress_bar.setValue(0)
            self.status_label.setText("Restoring batch…")
            self.result_label.hide()
            self.preview_btn.hide()
            self.open_folder_btn.hide()
            self._active_thread, _ = start_worker(
                self,
                lambda cb: run_batch_restore_in_spawned_process(bcfg, settings, progress_cb=cb),
                on_progress=self._on_progress,
                on_finished=self._on_batch_finished,
                on_failed=self._on_failed,
            )
            return

        mpath = self.manifest_edit.text().strip()
        if not mpath:
            QMessageBox.information(self, "No Archive", "Choose a Single Archive or add items to the Batch Queue first.")
            return

        cfg = RestoreConfig(
            manifest_path=mpath,
            output_format=fmt,  # type: ignore[arg-type]
            output_dir=odir,
            chunk_indices=chunk_indices,
            fps=fps,
            stream_dir=sdir,
            verify_integrity=verify,
        )
        self.run_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Restoring…")
        self.result_label.hide()
        self.preview_btn.hide()
        self.open_folder_btn.hide()

        self._active_thread, _ = start_worker(
            self,
            lambda cb: restore_archive(cfg, settings, progress_cb=cb),
            on_progress=self._on_progress,
            on_finished=self._on_finished,
            on_failed=self._on_failed,
        )

    def _on_progress(self, payload: dict[str, Any]) -> None:
        pct = int(round(max(0.0, min(1.0, float(payload.get("progress", 0.0)))) * 100.0))
        self.progress_bar.setValue(pct)
        if payload.get("message"):
            self.status_label.setText(str(payload["message"]))

    @staticmethod
    def _open_folder_for_path(path_str: str) -> None:
        if not path_str:
            return
        p = Path(path_str)
        folder = p if p.is_dir() else p.parent
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_preview_last(self) -> None:
        if self._last_result:
            self.preview_restored_requested.emit(dict(self._last_result))

    def _on_open_last_folder(self) -> None:
        if self._last_result:
            self._open_folder_for_path(str(self._last_result.get("output_path", "")))

    def _make_row_actions(self, item: dict[str, Any]) -> QWidget:
        box = QWidget(self.queue_table)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(4)
        preview_b = QPushButton("Preview", box)
        preview_b.clicked.connect(lambda _chk=False, it=dict(item): self.preview_restored_requested.emit(it))
        folder_b = QPushButton("Folder", box)
        folder_b.clicked.connect(
            lambda _chk=False, p=str(item.get("output_path", "")): self._open_folder_for_path(p)
        )
        lay.addWidget(preview_b)
        lay.addWidget(folder_b)
        return box

    def _on_finished(self, result: dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText("Restore complete")
        self._last_result = dict(result)
        self.result_label.setText(
            f"Restored {result.get('frames', 0)} frames ({str(result.get('format', '')).upper()})\n"
            f"Output: {result.get('output_path', '')}"
        )
        self.result_label.show()
        self.preview_btn.show()
        self.open_folder_btn.show()

    def _on_batch_finished(self, result: dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText(
            f"Batch done: {result.get('completed', 0)} ok, {result.get('failed', 0)} failed"
        )
        by_path = {str(it.get("manifest_path", "")): it for it in (result.get("items") or [])}
        first_ok: dict[str, Any] | None = None
        for row, mp in enumerate(self._queued_paths):
            it = by_path.get(mp)
            if not it:
                continue
            status = str(it.get("status", ""))
            if status == "completed":
                if first_ok is None:
                    first_ok = dict(it)
                self.queue_table.setItem(row, 1, QTableWidgetItem("Restored"))
                self.queue_table.setItem(row, 2, QTableWidgetItem(str(it.get("frames", "—"))))
                self.queue_table.setItem(row, 3, QTableWidgetItem(str(it.get("output_path", "—"))))
                self.queue_table.setCellWidget(row, 4, self._make_row_actions(it))
            else:
                self.queue_table.setItem(row, 1, QTableWidgetItem("FAILED"))
                self.queue_table.setItem(row, 2, QTableWidgetItem("—"))
                self.queue_table.setItem(row, 3, QTableWidgetItem(str(it.get("error", "Unknown error"))))
                self.queue_table.setCellWidget(row, 4, None)
                self.queue_table.setItem(row, 4, QTableWidgetItem("—"))

        self._last_result = first_ok
        self.result_label.setText(
            f"Batch Restore Finished: {result.get('completed', 0)} completed, "
            f"{result.get('failed', 0)} failed in {result.get('elapsed_sec', 0):.2f}s"
        )
        self.result_label.show()
        self.preview_btn.setVisible(first_ok is not None)
        self.open_folder_btn.setVisible(first_ok is not None)

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.status_label.setText("Failed")
        QMessageBox.critical(self, "Restore Failed", err)

    def shutdown(self) -> None:
        if self._active_thread is not None and self._active_thread.isRunning():
            self._active_thread.quit()
            self._active_thread.wait(5000)


class HistoryTab(QWidget):
    """Saved Run History browser with spectral band filter."""

    open_run_requested = Signal(str)

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._get_settings = settings_provider

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        title = QLabel("Run History", self)
        title.setStyleSheet("font-size: 14px; font-weight: 700; color: #93c5fd;")
        top.addWidget(title, 1)

        self.band_filter = QComboBox(self)
        self.band_filter.addItem("All Bands", "")
        for b in BAND_TAGS:
            self.band_filter.addItem(b, b)
        self.band_filter.currentIndexChanged.connect(lambda _i: self.refresh_history())
        top.addWidget(self.band_filter)

        refresh_btn = QPushButton("Refresh", self)
        refresh_btn.clicked.connect(self.refresh_history)
        top.addWidget(refresh_btn)
        root.addLayout(top)

        self.table = QTableWidget(0, 9, self)
        self.table.setHorizontalHeaderLabels(
            ["Run ID", "Band", "Source", "Dims", "SPERR", "Ratio", "PSNR", "MaxAE", "Action"]
        )
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 1)

    def _open_run(self, run_id: str) -> None:
        self.open_run_requested.emit(run_id)

    def refresh_history(self) -> None:
        runs_dir = self._get_settings().runs_dir
        selected_band = str(self.band_filter.currentData() or "")
        manifests: list[RunManifest] = []

        if runs_dir.is_dir():
            for child in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
                mp = child / "manifest.json"
                if not mp.is_file():
                    continue
                try:
                    m = RunManifest.model_validate_json(mp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if selected_band and m.band_tag != selected_band:
                    continue
                manifests.append(m)

        self.table.setRowCount(len(manifests))
        for row, m in enumerate(manifests):
            rm = m.raw_metrics
            self.table.setItem(row, 0, QTableWidgetItem(m.run_id))
            self.table.setItem(row, 1, QTableWidgetItem(m.band_tag))
            self.table.setItem(row, 2, QTableWidgetItem(Path(m.source.path).name))
            self.table.setItem(
                row, 3, QTableWidgetItem(f"{m.source.width}×{m.source.height} ({m.source.frame_count}f)")
            )
            self.table.setItem(
                row, 4, QTableWidgetItem(f"{m.config.sperr_mode.upper()}={m.config.sperr_value:g}")
            )
            self.table.setItem(row, 5, QTableWidgetItem(f"{rm.compression_ratio:.2f}:1" if rm else "—"))
            self.table.setItem(row, 6, QTableWidgetItem(rm.psnr_display if rm else "—"))
            self.table.setItem(row, 7, QTableWidgetItem(f"{rm.maxae:.4g}" if rm else "—"))

            open_btn = QPushButton("Open", self.table)
            open_btn.clicked.connect(lambda _chk=False, rid=m.run_id: self._open_run(rid))
            self.table.setCellWidget(row, 8, open_btn)