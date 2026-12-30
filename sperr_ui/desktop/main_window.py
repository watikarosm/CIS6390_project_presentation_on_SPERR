"""Main PySide6 desktop window for wesperr (SPERR Media & IR Sequence Lab)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, QThread
from PySide6.QtGui import QCloseEvent, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from sperr_ui.config import AppSettings, load_settings, save_settings
from sperr_ui.desktop.tabs import BAND_TAGS, BatchTab, HistoryTab, RestoreTab, SweepTab
from sperr_ui.desktop.theme import DARK_STYLESHEET, fmt_bytes
from sperr_ui.desktop.transport import TransportBar
from sperr_ui.desktop.viewport import (
    COLORMAP_MODES,
    STRETCH_MODES,
    VIEW_MODES,
    ComparisonViewport,
)
from sperr_ui.desktop.workers import start_worker
from sperr_ui.metrics import export_metrics_csv
from sperr_ui.models import (
    ConfigRecommendation,
    PipelineConfig,
    RawSeqGeometry,
    RunManifest,
    SourceMetadata,
)
from sperr_ui.pipeline import (
    purge_run_raw_files,
    rehydrate_run_from_streams,
    run_single_pipeline,
)
from sperr_ui.recommender import recommend_config
from sperr_ui.roofline import plan_roofline_concurrency, probe_hardware
from sperr_ui.sources import FrameSource, inspect_source, open_source
from sperr_ui.sperr_runner import probe_sperr3d_version
from sperr_ui.viewer import RawFilesPurgedError, load_frame_pair


def _parse_opt_int(text: str) -> int | None:
    s = text.strip()
    if not s:
        return None
    val = int(s)
    return val if val >= 1 else None


def _parse_opt_float(text: str) -> float | None:
    s = text.strip()
    if not s:
        return None
    return float(s)


class SettingsDialog(QDialog):
    """Modal dialog for configuring sperr3d and ffmpeg executable paths."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Binary & Tool Settings")
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.sperr_edit = QLineEdit(settings.sperr3d_path or "", self)
        self.sperr_edit.setPlaceholderText("/path/to/sperr3d")
        sperr_row = QHBoxLayout()
        sperr_row.addWidget(self.sperr_edit, 1)
        sperr_btn = QPushButton("Browse…", self)
        sperr_btn.clicked.connect(lambda: self._browse_binary(self.sperr_edit, "Select sperr3d Binary"))
        sperr_row.addWidget(sperr_btn)
        form.addRow("sperr3d Path", sperr_row)

        self.ffmpeg_edit = QLineEdit(settings.ffmpeg_path or "", self)
        self.ffmpeg_edit.setPlaceholderText("/usr/bin/ffmpeg")
        ff_row = QHBoxLayout()
        ff_row.addWidget(self.ffmpeg_edit, 1)
        ff_btn = QPushButton("Browse…", self)
        ff_btn.clicked.connect(lambda: self._browse_binary(self.ffmpeg_edit, "Select ffmpeg Binary"))
        ff_row.addWidget(ff_btn)
        form.addRow("ffmpeg Path", ff_row)

        layout.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save Settings", self)
        save_btn.setProperty("primary", True)
        save_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(save_btn)
        layout.addLayout(btns)

    def _browse_binary(self, target: QLineEdit, title: str) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, title, target.text() or str(Path.home()))
        if chosen:
            target.setText(chosen)

    def values(self) -> tuple[str | None, str | None]:
        sperr = self.sperr_edit.text().strip() or None
        ff = self.ffmpeg_edit.text().strip() or None
        return sperr, ff


class _ShortcutFilter(QObject):
    """Prevents single-key playback shortcuts from firing while typing in inputs."""

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self._window = window

    @staticmethod
    def _is_editable(widget: QWidget | None) -> bool:
        if widget is None:
            return False
        if isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return True
        parent = widget.parentWidget()
        if parent is not None and isinstance(parent, QAbstractSpinBox):
            return True
        if isinstance(widget, QComboBox) and widget.isEditable():
            return True
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not isinstance(watched, QWidget):
            return False
        try:
            if watched is not self._window and not self._window.isAncestorOf(watched):
                return False
        except RuntimeError:
            return False
        focus = QApplication.focusWidget()
        is_edit = self._is_editable(focus)
        if event.type() == QEvent.Type.ShortcutOverride:
            assert isinstance(event, QKeyEvent)
            if is_edit and event.modifiers() in (
                Qt.KeyboardModifier.NoModifier,
                Qt.KeyboardModifier.ShiftModifier,
            ):
                event.accept()
                return True
        elif event.type() == QEvent.Type.KeyPress:
            assert isinstance(event, QKeyEvent)
            if event.key() == Qt.Key.Key_Escape and is_edit:
                self._window.viewport.setFocus(Qt.FocusReason.ShortcutFocusReason)
                return True
        return False


class MainWindow(QMainWindow):
    """Primary native PySide6 window for wesperr covering all 5 compression workflows."""

    def __init__(
        self,
        repo_root: Path | None = None,
        initial_source: Path | None = None,
        runs_dir_override: Path | None = None,
    ) -> None:
        super().__init__()
        self.repo_root = (
            Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
        )
        self._runs_dir_override = Path(runs_dir_override).resolve() if runs_dir_override else None

        self.current_meta: SourceMetadata | None = None
        self.current_rec: ConfigRecommendation | None = None
        self.current_manifest: RunManifest | None = None
        self.current_run_dir: Path | None = None
        self._preview_source: FrameSource | None = None
        self._view_mode: str = "split"
        self._shortcuts: list[QShortcut] = []

        self._active_run_thread: QThread | None = None
        self._active_rehydrate_thread: QThread | None = None

        self.setWindowTitle("wesperr — SPERR Media & IR Sequence Lab (Desktop)")
        self.resize(1420, 900)
        self.setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._bind_shortcuts()
        self._refresh_health_badges()
        self.history_tab.refresh_history()

        self._shortcut_filter = _ShortcutFilter(self)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self._shortcut_filter)

        if initial_source is not None:
            self.inspect_source_path(Path(initial_source))

    def _get_settings(self) -> AppSettings:
        settings = load_settings(self.repo_root)
        if self._runs_dir_override is not None:
            return AppSettings(
                sperr3d_path=settings.sperr3d_path,
                ffmpeg_path=settings.ffmpeg_path,
                runs_dir=self._runs_dir_override,
                uploads_dir=settings.uploads_dir,
            )
        return settings

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Top status bar
        topbar = QWidget(central)
        topbar.setStyleSheet("background-color: #181c26; border-bottom: 1px solid #2b3140;")
        tb_lay = QHBoxLayout(topbar)
        tb_lay.setContentsMargins(10, 6, 10, 6)
        tb_lay.setSpacing(8)

        brand = QLabel("SPERR Media & IR Sequence Lab", topbar)
        brand.setStyleSheet("font-size: 14px; font-weight: 700; color: #93c5fd;")
        tb_lay.addWidget(brand)

        self.open_source_btn = QPushButton("Open Source…", topbar)
        self.open_source_btn.setToolTip("Open a video or .seq file (Ctrl+O)")
        self.open_source_btn.clicked.connect(self._on_browse_source_file)
        tb_lay.addWidget(self.open_source_btn)

        tb_lay.addStretch(1)

        self.hw_badge = QLabel("Hardware: …", topbar)
        self.sperr_badge = QLabel("sperr3d: …", topbar)
        self.ffmpeg_badge = QLabel("ffmpeg: …", topbar)
        for badge in (self.hw_badge, self.sperr_badge, self.ffmpeg_badge):
            badge.setStyleSheet(
                "background-color: #262c3a; color: #d1d5db; border-radius: 4px; padding: 3px 8px; font-family: monospace;"
            )
            tb_lay.addWidget(badge)

        self.settings_btn = QPushButton("Settings", topbar)
        self.settings_btn.clicked.connect(self.open_settings_dialog)
        tb_lay.addWidget(self.settings_btn)

        outer.addWidget(topbar)

        # 5-tab workspace
        self.tabs = QTabWidget(central)
        self.compress_tab = self._build_compress_tab()
        self.batch_tab = BatchTab(self._get_settings, self.tabs)
        self.sweep_tab = SweepTab(self._get_settings, self.tabs)
        self.restore_tab = RestoreTab(self._get_settings, self.tabs)
        self.history_tab = HistoryTab(self._get_settings, self.tabs)

        self.tabs.addTab(self.compress_tab, "Compress & Compare")
        self.tabs.addTab(self.batch_tab, "Batch Pipeline (Roofline)")
        self.tabs.addTab(self.sweep_tab, "Accuracy Sweep")
        self.tabs.addTab(self.restore_tab, "Restore Archive")
        self.tabs.addTab(self.history_tab, "Run History")

        self.batch_tab.inspect_run_requested.connect(self._open_run_and_focus)
        self.batch_tab.batch_completed.connect(lambda _r: self.history_tab.refresh_history())
        self.sweep_tab.apply_target_requested.connect(self._on_apply_sweep_target)
        self.restore_tab.preview_restored_requested.connect(self._on_preview_restored)
        self.history_tab.open_run_requested.connect(self._open_run_and_focus)

        outer.addWidget(self.tabs, 1)
        self.statusBar().showMessage("Ready")

    def _build_compress_tab(self) -> QWidget:
        tab = QWidget(self)
        root = QHBoxLayout(tab)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal, tab)

        # Left scrollable sidebar
        sidebar_scroll = QScrollArea(splitter)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setMinimumWidth(330)
        sidebar_scroll.setMaximumWidth(460)
        sidebar = QWidget(sidebar_scroll)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(4, 4, 8, 4)
        sb.setSpacing(8)

        # 1. Source Input
        src_box = QGroupBox("1. Source Input", sidebar)
        src_lay = QVBoxLayout(src_box)
        src_lay.setSpacing(6)

        path_row = QHBoxLayout()
        self.source_path_edit = QLineEdit(src_box)
        self.source_path_edit.setPlaceholderText("/path/to/video.mp4 or sensor.seq or frames_dir/")
        path_row.addWidget(self.source_path_edit, 1)
        browse_file_btn = QPushButton("File…", src_box)
        browse_file_btn.clicked.connect(self._on_browse_source_file)
        path_row.addWidget(browse_file_btn)
        browse_dir_btn = QPushButton("Folder…", src_box)
        browse_dir_btn.clicked.connect(self._on_browse_source_dir)
        path_row.addWidget(browse_dir_btn)
        src_lay.addLayout(path_row)

        act_row = QHBoxLayout()
        self.inspect_btn = QPushButton("Inspect Source", src_box)
        self.inspect_btn.setProperty("primary", True)
        self.inspect_btn.clicked.connect(self._on_inspect_clicked)
        act_row.addWidget(self.inspect_btn)

        self.add_to_batch_btn = QPushButton("+ Add to Batch", src_box)
        self.add_to_batch_btn.clicked.connect(self._on_add_current_to_batch)
        act_row.addWidget(self.add_to_batch_btn)
        src_lay.addLayout(act_row)

        # Manual Raw .seq Geometry Override
        geom_box = QGroupBox("Manual Raw .seq Geometry Override", src_box)
        geom_grid = QGridLayout(geom_box)
        geom_grid.setSpacing(4)

        self.raw_width_spin = QSpinBox(geom_box)
        self.raw_width_spin.setRange(1, 32768)
        self.raw_width_spin.setValue(640)
        geom_grid.addWidget(QLabel("Width", geom_box), 0, 0)
        geom_grid.addWidget(self.raw_width_spin, 0, 1)

        self.raw_height_spin = QSpinBox(geom_box)
        self.raw_height_spin.setRange(1, 32768)
        self.raw_height_spin.setValue(512)
        geom_grid.addWidget(QLabel("Height", geom_box), 0, 2)
        geom_grid.addWidget(self.raw_height_spin, 0, 3)

        self.raw_dtype_combo = QComboBox(geom_box)
        self.raw_dtype_combo.addItem("uint16", "uint16")
        self.raw_dtype_combo.addItem("uint8", "uint8")
        self.raw_dtype_combo.addItem("float32", "float32")
        geom_grid.addWidget(QLabel("Dtype", geom_box), 1, 0)
        geom_grid.addWidget(self.raw_dtype_combo, 1, 1)

        self.raw_endian_combo = QComboBox(geom_box)
        self.raw_endian_combo.addItem("Little", "little")
        self.raw_endian_combo.addItem("Big", "big")
        geom_grid.addWidget(QLabel("Endian", geom_box), 1, 2)
        geom_grid.addWidget(self.raw_endian_combo, 1, 3)

        self.raw_bits_spin = QSpinBox(geom_box)
        self.raw_bits_spin.setRange(0, 32)
        self.raw_bits_spin.setSpecialValueText("auto")
        self.raw_bits_spin.setValue(0)
        geom_grid.addWidget(QLabel("Bits", geom_box), 2, 0)
        geom_grid.addWidget(self.raw_bits_spin, 2, 1)

        self.raw_header_spin = QSpinBox(geom_box)
        self.raw_header_spin.setRange(0, 10_000_000)
        self.raw_header_spin.setValue(0)
        geom_grid.addWidget(QLabel("Hdr (B)", geom_box), 2, 2)
        geom_grid.addWidget(self.raw_header_spin, 2, 3)

        self.raw_stride_spin = QSpinBox(geom_box)
        self.raw_stride_spin.setRange(0, 100_000_000)
        self.raw_stride_spin.setSpecialValueText("auto")
        self.raw_stride_spin.setValue(0)
        geom_grid.addWidget(QLabel("Stride", geom_box), 3, 0)
        geom_grid.addWidget(self.raw_stride_spin, 3, 1)

        self.raw_fps_spin = QDoubleSpinBox(geom_box)
        self.raw_fps_spin.setRange(0.1, 100000.0)
        self.raw_fps_spin.setDecimals(1)
        self.raw_fps_spin.setValue(30.0)
        geom_grid.addWidget(QLabel("FPS", geom_box), 3, 2)
        geom_grid.addWidget(self.raw_fps_spin, 3, 3)

        self.use_raw_override_check = QCheckBox("Apply manual raw .seq geometry", geom_box)
        geom_grid.addWidget(self.use_raw_override_check, 4, 0, 1, 4)
        src_lay.addWidget(geom_box)

        # Source metadata + Band + Pre-Flight
        band_row = QHBoxLayout()
        band_row.addWidget(QLabel("Band Tag:", src_box))
        self.band_tag_combo = QComboBox(src_box)
        for b in BAND_TAGS:
            self.band_tag_combo.addItem(b, b)
        self.band_tag_combo.currentIndexChanged.connect(lambda _i: self._refresh_recommendation())
        band_row.addWidget(self.band_tag_combo, 1)
        src_lay.addLayout(band_row)

        self.meta_label = QLabel("No source inspected yet.", src_box)
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet(
            "background-color: #10131a; border: 1px solid #2c3342; border-radius: 4px; padding: 6px; font-family: monospace; font-size: 11px;"
        )
        src_lay.addWidget(self.meta_label)

        # Recommender
        rec_row = QHBoxLayout()
        rec_row.addWidget(QLabel("Priority:", src_box))
        self.rec_priority_combo = QComboBox(src_box)
        self.rec_priority_combo.addItem("Balanced", "balanced")
        self.rec_priority_combo.addItem("Max Accuracy", "max_accuracy")
        self.rec_priority_combo.addItem("Max Storage", "max_storage")
        self.rec_priority_combo.currentIndexChanged.connect(lambda _i: self._refresh_recommendation())
        rec_row.addWidget(self.rec_priority_combo, 1)
        self.apply_rec_btn = QPushButton("Apply Rec", src_box)
        self.apply_rec_btn.setEnabled(False)
        self.apply_rec_btn.clicked.connect(self._on_apply_recommendation)
        rec_row.addWidget(self.apply_rec_btn)
        src_lay.addLayout(rec_row)

        self.rec_label = QLabel("", src_box)
        self.rec_label.setWordWrap(True)
        self.rec_label.setStyleSheet("color: #9ca3af; font-size: 11px;")
        src_lay.addWidget(self.rec_label)
        sb.addWidget(src_box)

        # 2. SPERR & Slicing
        sperr_box = QGroupBox("2. SPERR & Slicing", sidebar)
        sp_grid = QGridLayout(sperr_box)
        sp_grid.setSpacing(5)

        self.sperr_mode_combo = QComboBox(sperr_box)
        self.sperr_mode_combo.addItem("PWE (Max Error)", "pwe")
        self.sperr_mode_combo.addItem("PSNR (Target dB)", "psnr")
        self.sperr_mode_combo.addItem("BPP (Bits/Pixel)", "bpp")
        sp_grid.addWidget(QLabel("SPERR Mode", sperr_box), 0, 0)
        sp_grid.addWidget(self.sperr_mode_combo, 0, 1)

        self.sperr_value_spin = QDoubleSpinBox(sperr_box)
        self.sperr_value_spin.setDecimals(6)
        self.sperr_value_spin.setRange(1e-6, 1e6)
        self.sperr_value_spin.setValue(0.01)
        sp_grid.addWidget(QLabel("Target Value", sperr_box), 1, 0)
        sp_grid.addWidget(self.sperr_value_spin, 1, 1)

        self.color_mode_combo = QComboBox(sperr_box)
        self.color_mode_combo.addItem("Grayscale / Single-Band", "grayscale")
        self.color_mode_combo.addItem("RGB (Per-Channel 3D)", "rgb")
        self.color_mode_combo.currentIndexChanged.connect(lambda _i: self._refresh_roofline_and_rec())
        sp_grid.addWidget(QLabel("Color Mode", sperr_box), 2, 0)
        sp_grid.addWidget(self.color_mode_combo, 2, 1)

        self.chunk_size_spin = QSpinBox(sperr_box)
        self.chunk_size_spin.setRange(1, 100000)
        self.chunk_size_spin.setValue(100)
        self.chunk_size_spin.valueChanged.connect(lambda _v: self._refresh_roofline_plan())
        sp_grid.addWidget(QLabel("Chunk Size", sperr_box), 3, 0)
        sp_grid.addWidget(self.chunk_size_spin, 3, 1)

        self.start_frame_spin = QSpinBox(sperr_box)
        self.start_frame_spin.setRange(0, 10_000_000)
        self.start_frame_spin.setValue(0)
        sp_grid.addWidget(QLabel("Start Frame", sperr_box), 4, 0)
        sp_grid.addWidget(self.start_frame_spin, 4, 1)

        self.end_frame_edit = QLineEdit(sperr_box)
        self.end_frame_edit.setPlaceholderText("all")
        sp_grid.addWidget(QLabel("End Frame", sperr_box), 5, 0)
        sp_grid.addWidget(self.end_frame_edit, 5, 1)

        self.decomp_scope_combo = QComboBox(sperr_box)
        self.decomp_scope_combo.addItem("All Chunks", "all")
        self.decomp_scope_combo.addItem("First Chunk Only (Fast)", "first")
        sp_grid.addWidget(QLabel("Decompress", sperr_box), 6, 0)
        sp_grid.addWidget(self.decomp_scope_combo, 6, 1)

        self.build_mp4_check = QCheckBox("Encode Preview MP4 (FFmpeg)", sperr_box)
        self.build_mp4_check.setChecked(False)
        self.build_mp4_check.setToolTip("Off by default on desktop; keep off for >60 fps clips")
        sp_grid.addWidget(self.build_mp4_check, 7, 0, 1, 2)

        self.normalize_01_check = QCheckBox("Normalize native values to [0, 1]", sperr_box)
        sp_grid.addWidget(self.normalize_01_check, 8, 0, 1, 2)

        self.auto_purge_check = QCheckBox("Auto-purge temp .raw after metrics", sperr_box)
        sp_grid.addWidget(self.auto_purge_check, 9, 0, 1, 2)
        sb.addWidget(sperr_box)

        # 3. Roofline Concurrency Plan
        rf_box = QGroupBox("3. Roofline Concurrency Plan", sidebar)
        rf_lay = QVBoxLayout(rf_box)
        rf_lay.setSpacing(5)

        self.roofline_summary_label = QLabel("Auto: inspect a source to compute plan.", rf_box)
        self.roofline_summary_label.setWordWrap(True)
        self.roofline_summary_label.setStyleSheet("font-size: 11px; color: #d1d5db;")
        rf_lay.addWidget(self.roofline_summary_label)

        ov_row = QHBoxLayout()
        self.manual_omp_edit = QLineEdit(rf_box)
        self.manual_omp_edit.setPlaceholderText("OMP: auto")
        self.manual_omp_edit.textChanged.connect(lambda _t: self._refresh_roofline_plan())
        ov_row.addWidget(self.manual_omp_edit)

        self.manual_workers_edit = QLineEdit(rf_box)
        self.manual_workers_edit.setPlaceholderText("Workers: auto")
        self.manual_workers_edit.textChanged.connect(lambda _t: self._refresh_roofline_plan())
        ov_row.addWidget(self.manual_workers_edit)
        rf_lay.addLayout(ov_row)

        self.run_btn = QPushButton("Run SPERR Compression & Verification", rf_box)
        self.run_btn.setProperty("primary", True)
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.start_compression_run)
        rf_lay.addWidget(self.run_btn)
        sb.addWidget(rf_box)

        sb.addStretch(1)
        sidebar_scroll.setWidget(sidebar)
        splitter.addWidget(sidebar_scroll)

        # Right inspection pane
        right = QWidget(splitter)
        r_lay = QVBoxLayout(right)
        r_lay.setContentsMargins(4, 4, 4, 4)
        r_lay.setSpacing(6)

        # Viewer control toolbar
        vctrl = QHBoxLayout()
        self.view_mode_buttons: dict[str, QPushButton] = {}
        for label, key in (
            ("Split Slider", "split"),
            ("Side-by-Side", "side"),
            ("Error Heatmap", "heatmap"),
        ):
            btn = QPushButton(label, right)
            btn.setCheckable(True)
            btn.setChecked(key == "split")
            btn.clicked.connect(lambda _chk=False, m=key: self._set_view_mode(m))
            vctrl.addWidget(btn)
            self.view_mode_buttons[key] = btn

        self.split_slider = QSlider(Qt.Orientation.Horizontal, right)
        self.split_slider.setRange(0, 100)
        self.split_slider.setValue(50)
        self.split_slider.setFixedWidth(110)
        self.split_slider.setToolTip("Split divider position (Left=Original, Right=SPERR)")
        self.split_slider.valueChanged.connect(self._on_view_controls_changed)
        vctrl.addWidget(self.split_slider)

        vctrl.addStretch(1)

        vctrl.addWidget(QLabel("Stretch:", right))
        self.stretch_combo = QComboBox(right)
        for label, key in (("Min-Max", "minmax"), ("2%–98%", "p2_98"), ("Manual", "manual")):
            self.stretch_combo.addItem(label, key)
        self.stretch_combo.currentIndexChanged.connect(self._on_stretch_changed)
        vctrl.addWidget(self.stretch_combo)

        self.vmin_edit = QLineEdit(right)
        self.vmin_edit.setPlaceholderText("min")
        self.vmin_edit.setFixedWidth(64)
        self.vmin_edit.setVisible(False)
        self.vmin_edit.editingFinished.connect(self._on_view_controls_changed)
        vctrl.addWidget(self.vmin_edit)

        self.vmax_edit = QLineEdit(right)
        self.vmax_edit.setPlaceholderText("max")
        self.vmax_edit.setFixedWidth(64)
        self.vmax_edit.setVisible(False)
        self.vmax_edit.editingFinished.connect(self._on_view_controls_changed)
        vctrl.addWidget(self.vmax_edit)

        vctrl.addWidget(QLabel("Colormap:", right))
        self.colormap_combo = QComboBox(right)
        for key in COLORMAP_MODES:
            self.colormap_combo.addItem(key.title(), key)
        self.colormap_combo.currentIndexChanged.connect(self._on_view_controls_changed)
        vctrl.addWidget(self.colormap_combo)

        reset_zoom_btn = QPushButton("Fit (0)", right)
        reset_zoom_btn.clicked.connect(lambda: self.viewport.reset_zoom())
        vctrl.addWidget(reset_zoom_btn)
        r_lay.addLayout(vctrl)

        # Purged .raw banner
        self.purged_banner = QWidget(right)
        self.purged_banner.setStyleSheet(
            "background-color: #3b2a10; border: 1px solid #b45309; border-radius: 4px;"
        )
        pb_lay = QHBoxLayout(self.purged_banner)
        pb_lay.setContentsMargins(8, 5, 8, 5)
        self.purged_banner_label = QLabel(
            "Temporary .raw files are purged or chunk was not decompressed. Rehydrate from .stream to inspect pixels.",
            self.purged_banner,
        )
        self.purged_banner_label.setStyleSheet("color: #fbbf24; border: none;")
        pb_lay.addWidget(self.purged_banner_label, 1)
        self.rehydrate_btn = QPushButton("Rehydrate from .stream", self.purged_banner)
        self.rehydrate_btn.setProperty("primary", True)
        self.rehydrate_btn.clicked.connect(self.rehydrate_current_run)
        pb_lay.addWidget(self.rehydrate_btn)
        self.purged_banner.hide()
        r_lay.addWidget(self.purged_banner)

        # Native Viewport
        self.viewport = ComparisonViewport(right)
        self.viewport.pixel_hovered.connect(self._on_pixel_hovered)
        self.viewport.paths_dropped.connect(self._on_paths_dropped)
        r_lay.addWidget(self.viewport, 3)

        # Pixel readout + Purge button
        px_row = QHBoxLayout()
        self.pixel_readout_label = QLabel(
            "Hover over canvas for exact float32 pixel readout (orig / recon / |err|)", right
        )
        self.pixel_readout_label.setStyleSheet("font-family: monospace; color: #93c5fd; font-size: 11px;")
        px_row.addWidget(self.pixel_readout_label, 1)

        self.purge_raw_btn = QPushButton("Purge Temp .raw", right)
        self.purge_raw_btn.setEnabled(False)
        self.purge_raw_btn.clicked.connect(lambda: self.purge_current_raw(confirm=True))
        px_row.addWidget(self.purge_raw_btn)
        r_lay.addLayout(px_row)

        # High-FPS Transport Bar
        self.transport = TransportBar(right)
        self.transport.setStyleSheet("background-color: #181c26; border: 1px solid #2b3140; border-radius: 4px;")
        self.transport.frame_changed.connect(self._on_transport_frame_changed)
        r_lay.addWidget(self.transport)

        # Progress bar
        prog_row = QHBoxLayout()
        self.run_progress_bar = QProgressBar(right)
        self.run_progress_bar.setRange(0, 100)
        self.run_progress_bar.setValue(0)
        self.run_progress_bar.setVisible(False)
        prog_row.addWidget(self.run_progress_bar, 1)
        self.run_progress_label = QLabel("", right)
        self.run_progress_label.setStyleSheet("color: #9ca3af; font-size: 11px;")
        prog_row.addWidget(self.run_progress_label)
        r_lay.addLayout(prog_row)

        # KPI Cards
        kpi_row = QHBoxLayout()
        self.kpi_ratio = self._make_kpi_card("Compression Ratio", right, kpi_row)
        self.kpi_reduction = self._make_kpi_card("Size Reduction", right, kpi_row)
        self.kpi_psnr = self._make_kpi_card("SPERR RAW PSNR", right, kpi_row)
        self.kpi_maxae = self._make_kpi_card("Max Absolute Error", right, kpi_row)
        self.kpi_pwe_badge = self._make_kpi_card("PWE Verification", right, kpi_row)
        r_lay.addLayout(kpi_row)

        # Metrics Table + Exports
        exp_row = QHBoxLayout()
        exp_lbl = QLabel("Storage & Accuracy Report", right)
        exp_lbl.setStyleSheet("font-weight: 700; color: #93c5fd;")
        exp_row.addWidget(exp_lbl, 1)

        self.export_zip_btn = QPushButton("Export .stream Archive (.zip)", right)
        self.export_zip_btn.setEnabled(False)
        self.export_zip_btn.clicked.connect(self.export_archive_zip)
        exp_row.addWidget(self.export_zip_btn)

        self.export_csv_btn = QPushButton("Export CSV", right)
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.clicked.connect(self.export_metrics_csv_file)
        exp_row.addWidget(self.export_csv_btn)

        self.export_json_btn = QPushButton("Export JSON", right)
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.clicked.connect(self.export_manifest_json_file)
        exp_row.addWidget(self.export_json_btn)
        r_lay.addLayout(exp_row)

        self.metrics_table = QTableWidget(0, 8, right)
        self.metrics_table.setHorizontalHeaderLabels(
            ["Layer", "Original / RAW", "Compressed", "Ratio", "Reduction", "MAE", "MaxAE", "PSNR"]
        )
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.metrics_table.setMaximumHeight(120)
        self.metrics_table.setAlternatingRowColors(True)
        r_lay.addWidget(self.metrics_table)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1020])
        root.addWidget(splitter)
        return tab

    @staticmethod
    def _make_kpi_card(title: str, parent: QWidget, target_layout: QHBoxLayout) -> QLabel:
        box = QWidget(parent)
        box.setStyleSheet(
            "background-color: #1a1e28; border: 1px solid #2c3342; border-radius: 5px;"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(2)
        lbl = QLabel(title, box)
        lbl.setStyleSheet("color: #9ca3af; font-size: 10px; border: none;")
        val = QLabel("—", box)
        val.setStyleSheet("color: #f3f4f6; font-size: 14px; font-weight: 700; font-family: monospace; border: none;")
        lay.addWidget(lbl)
        lay.addWidget(val)
        target_layout.addWidget(box, 1)
        return val

    def _add_shortcut(self, seq: QKeySequence | Qt.Key | int, slot) -> None:
        sc = QShortcut(QKeySequence(seq), self)
        sc.setContext(Qt.ShortcutContext.WindowShortcut)
        sc.activated.connect(slot)
        self._shortcuts.append(sc)

    def _bind_shortcuts(self) -> None:
        self._add_shortcut(Qt.Key.Key_Space, self.transport.toggle_play)
        self._add_shortcut(Qt.Key.Key_Left, lambda: self.transport.step_frames(-1))
        self._add_shortcut(Qt.Key.Key_Right, lambda: self.transport.step_frames(1))
        self._add_shortcut(Qt.Modifier.SHIFT | Qt.Key.Key_Left, lambda: self.transport.step_seconds(-1.0))
        self._add_shortcut(Qt.Modifier.SHIFT | Qt.Key.Key_Right, lambda: self.transport.step_seconds(1.0))
        self._add_shortcut(Qt.Key.Key_Home, lambda: self.transport.set_frame(0))
        self._add_shortcut(
            Qt.Key.Key_End,
            lambda: self.transport.set_frame(max(0, self.transport.clock.frame_count - 1)),
        )
        self._add_shortcut(Qt.Key.Key_A, self.transport.toggle_mode)
        self._add_shortcut(Qt.Key.Key_0, self.viewport.reset_zoom)
        self._add_shortcut(QKeySequence.StandardKey.Open, self._on_browse_source_file)

    def _refresh_health_badges(self) -> None:
        hw = probe_hardware()
        self.hw_badge.setText(
            f"Hardware: {hw.physical_cores}c/{hw.logical_cores}t • {fmt_bytes(hw.available_ram_bytes)} avail"
        )
        s = self._get_settings()
        sperr_ok = bool(s.sperr3d_path and Path(s.sperr3d_path).is_file())
        ff_ok = bool(s.ffmpeg_path and Path(s.ffmpeg_path).is_file())
        if sperr_ok and s.sperr3d_path:
            ver = probe_sperr3d_version(Path(s.sperr3d_path))
            self.sperr_badge.setText("sperr3d: ok")
            self.sperr_badge.setToolTip(f"{s.sperr3d_path}\n{ver}")
            self.sperr_badge.setStyleSheet(
                "background-color: #14532d; color: #bbf7d0; border-radius: 4px; padding: 3px 8px; font-family: monospace;"
            )
        else:
            self.sperr_badge.setText("sperr3d: missing")
            self.sperr_badge.setStyleSheet(
                "background-color: #7f1d1d; color: #fecaca; border-radius: 4px; padding: 3px 8px; font-family: monospace;"
            )

        if ff_ok:
            self.ffmpeg_badge.setText("ffmpeg: ok")
            self.ffmpeg_badge.setToolTip(str(s.ffmpeg_path))
            self.ffmpeg_badge.setStyleSheet(
                "background-color: #14532d; color: #bbf7d0; border-radius: 4px; padding: 3px 8px; font-family: monospace;"
            )
        else:
            self.ffmpeg_badge.setText("ffmpeg: missing")
            self.ffmpeg_badge.setStyleSheet(
                "background-color: #78350f; color: #fde68a; border-radius: 4px; padding: 3px 8px; font-family: monospace;"
            )

    def open_settings_dialog(self) -> None:
        cur = self._get_settings()
        dlg = SettingsDialog(cur, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            sperr_p, ff_p = dlg.values()
            updated = AppSettings(
                sperr3d_path=sperr_p,
                ffmpeg_path=ff_p,
                runs_dir=cur.runs_dir,
                uploads_dir=cur.uploads_dir,
            )
            save_settings(self.repo_root, updated)
            self._refresh_health_badges()

    def _current_raw_override(self) -> RawSeqGeometry | None:
        if not self.use_raw_override_check.isChecked():
            return None
        bits = int(self.raw_bits_spin.value())
        stride = int(self.raw_stride_spin.value())
        return RawSeqGeometry(
            width=int(self.raw_width_spin.value()),
            height=int(self.raw_height_spin.value()),
            dtype=str(self.raw_dtype_combo.currentData() or "uint16"),  # type: ignore[arg-type]
            endianness=str(self.raw_endian_combo.currentData() or "little"),  # type: ignore[arg-type]
            bit_depth=bits if bits > 0 else None,
            header_bytes=int(self.raw_header_spin.value()),
            frame_stride=stride if stride > 0 else None,
            fps=float(self.raw_fps_spin.value()),
        )

    def _close_preview_source(self) -> None:
        if self._preview_source is not None:
            try:
                self._preview_source.close()
            except Exception:
                pass
            self._preview_source = None

    def _on_browse_source_file(self) -> None:
        start = str(self.repo_root / "samples") if (self.repo_root / "samples").is_dir() else str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video or .seq File",
            start,
            "Media & SEQ (*.seq *.mp4 *.mov *.mkv *.avi *.webm *.tif *.tiff *.png);;All Files (*)",
        )
        if chosen:
            self.inspect_source_path(Path(chosen))

    def _on_browse_source_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Open Image Sequence Folder", str(Path.home()))
        if chosen:
            self.inspect_source_path(Path(chosen))

    def _on_paths_dropped(self, paths: list[Path]) -> None:
        if paths:
            self.inspect_source_path(paths[0])

    def _on_inspect_clicked(self) -> None:
        text = self.source_path_edit.text().strip()
        if not text:
            QMessageBox.information(self, "No Source", "Enter or browse to a video, image folder, or .seq file.")
            return
        self.inspect_source_path(Path(text))

    def inspect_source_path(self, path: Path) -> None:
        """Inspect a local source file/folder, run Pre-Flight + Recommender, and show frame 0."""
        self.transport.pause()
        self._close_preview_source()
        self.current_manifest = None
        self.current_run_dir = None
        self.purged_banner.hide()
        self._set_run_action_buttons(False)

        self.source_path_edit.setText(str(path))
        override = self._current_raw_override()

        try:
            meta = inspect_source(path, raw_override=override, with_preflight=True)
        except Exception as exc:
            self.current_meta = None
            self.run_btn.setEnabled(False)
            self.meta_label.setText(f"Inspect failed: {exc}")
            self.viewport.show_message(f"Cannot inspect source:\n{exc}")
            self.statusBar().showMessage(f"Inspect failed: {exc}")
            return

        self.current_meta = meta

        # Auto-select reasonable band tag for IR .seq vs color video
        if meta.source_type in ("flir_seq", "norpix_seq", "raw_seq") and meta.channels == 1:
            if self.band_tag_combo.currentData() == "Visible":
                lwir_idx = self.band_tag_combo.findData("LWIR")
                if lwir_idx >= 0:
                    self.band_tag_combo.setCurrentIndex(lwir_idx)

        if meta.needs_geometry:
            self.run_btn.setEnabled(False)
            self.apply_rec_btn.setEnabled(False)
            self.meta_label.setText(
                f"Type: {meta.source_type} | File: {fmt_bytes(meta.source_file_size)}\n"
                "⚠ Headerless .seq: fill in Manual Raw .seq Geometry Override, check 'Apply', and click Inspect Source."
            )
            self.viewport.show_message(
                "Headerless .seq detected.\nFill in Manual Raw .seq Geometry Override on the left and re-inspect."
            )
            self.transport.configure(0, 30.0)
            self.statusBar().showMessage("Headerless .seq requires manual geometry override")
            return

        pf = meta.preflight
        lines = [
            f"Type: {meta.source_type} | {meta.width}×{meta.height} | {meta.frame_count}f @ {meta.fps:.1f} fps",
            f"Dtype: {meta.native_dtype} ({meta.bit_depth}-bit) | File: {fmt_bytes(meta.source_file_size)} | Raw f32: {fmt_bytes(meta.estimated_raw_float32_bytes)}",
        ]
        if pf is not None:
            lines.append(
                f"Pre-Flight ({pf.frames_sampled}f): range [{pf.signal_min:.2g}, {pf.signal_max:.2g}] | "
                f"noise σ≈{pf.estimated_noise_std:.3g} | Δt≈{pf.temporal_diff_mean:.3g}"
            )
            if pf.warnings:
                lines.append("⚠ " + "; ".join(pf.warnings))
        self.meta_label.setText("\n".join(lines))

        self.run_btn.setEnabled(meta.frame_count > 0)
        self._refresh_roofline_and_rec()

        # Share source defaults with Sweep tab
        self.sweep_tab.set_default_source(
            str(path),
            str(self.band_tag_combo.currentData() or "Visible"),
            str(self.color_mode_combo.currentData() or "grayscale"),
            override,
        )

        # Open preview reader & render frame 0
        try:
            self._preview_source = open_source(path, raw_override=override)
            self.transport.configure(meta.frame_count, meta.fps)
            self._render_frame(0)
        except Exception as exc:
            self.viewport.show_message(f"Preview unavailable:\n{exc}")

        self.statusBar().showMessage(
            f"Inspected {path.name}: {meta.width}×{meta.height}, {meta.frame_count}f @ {meta.fps:.1f} fps"
        )

    def _refresh_roofline_and_rec(self) -> None:
        self._refresh_roofline_plan()
        self._refresh_recommendation()

    def _refresh_roofline_plan(self) -> None:
        if self.current_meta is None or self.current_meta.needs_geometry:
            return
        try:
            m_w = _parse_opt_int(self.manual_workers_edit.text())
            m_omp = _parse_opt_int(self.manual_omp_edit.text())
        except ValueError:
            self.roofline_summary_label.setText("Invalid manual thread override.")
            return

        hw = probe_hardware()
        ch = 3 if (str(self.color_mode_combo.currentData()) == "rgb" and self.current_meta.channels >= 3) else 1
        plan = plan_roofline_concurrency(
            hw=hw,
            num_tasks=1,
            chunk_frames=min(int(self.chunk_size_spin.value()), max(1, self.current_meta.frame_count)),
            height=max(1, self.current_meta.height),
            width=max(1, self.current_meta.width),
            channels=ch,
            manual_workers=m_w,
            manual_omp_threads=m_omp,
        )
        warn = f"\n⚠ {plan.ram_warning}" if plan.ram_warning else ""
        self.roofline_summary_label.setText(
            f"{'Manual' if plan.manual_override else 'Auto'}: {plan.workers}w × {plan.omp_threads} OMP ({plan.bottleneck})\n"
            f"Working set: {fmt_bytes(plan.total_working_set_bytes)} / {fmt_bytes(plan.ram_budget_bytes)}{warn}"
        )

    def _refresh_recommendation(self) -> None:
        if self.current_meta is None or self.current_meta.needs_geometry:
            self.current_rec = None
            self.apply_rec_btn.setEnabled(False)
            self.rec_label.setText("")
            return
        rec = recommend_config(
            runs_dir=self._get_settings().runs_dir,
            meta=self.current_meta,
            band_tag=str(self.band_tag_combo.currentData() or "Visible"),
            color_mode=str(self.color_mode_combo.currentData() or "grayscale"),
            priority=str(self.rec_priority_combo.currentData() or "balanced"),
        )
        self.current_rec = rec
        self.apply_rec_btn.setEnabled(True)
        self.rec_label.setText(
            f"[{rec.source.upper()}] {rec.sperr_mode.upper()}={rec.sperr_value:g}, chunk={rec.chunk_size} — {rec.rationale}"
        )

    def _on_apply_recommendation(self) -> None:
        if self.current_rec is None:
            return
        rec = self.current_rec
        idx = self.sperr_mode_combo.findData(rec.sperr_mode)
        if idx >= 0:
            self.sperr_mode_combo.setCurrentIndex(idx)
        self.sperr_value_spin.setValue(float(rec.sperr_value))
        self.chunk_size_spin.setValue(int(rec.chunk_size))
        self.normalize_01_check.setChecked(bool(rec.normalize_01))

    def _on_apply_sweep_target(self, mode: str, target: float) -> None:
        idx = self.sperr_mode_combo.findData(mode)
        if idx >= 0:
            self.sperr_mode_combo.setCurrentIndex(idx)
        self.sperr_value_spin.setValue(float(target))
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(f"Applied sweep target: {mode.upper()}={target:g}")

    def _on_add_current_to_batch(self) -> None:
        src = self.source_path_edit.text().strip()
        if not src:
            QMessageBox.information(self, "No Source", "Select a source path first.")
            return
        self.batch_tab.add_source(
            src,
            band_tag=str(self.band_tag_combo.currentData() or "Visible"),
            color_mode=str(self.color_mode_combo.currentData() or "grayscale"),
        )
        self.tabs.setCurrentIndex(1)

    def start_compression_run(self) -> None:
        """Start SPERR compression & verification on a background QThread."""
        if self._active_run_thread is not None and self._active_run_thread.isRunning():
            return
        if self.current_meta is None or self.current_meta.needs_geometry:
            QMessageBox.warning(self, "Source Not Ready", "Inspect a valid source before running compression.")
            return
        try:
            end_f = _parse_opt_int(self.end_frame_edit.text())
            m_w = _parse_opt_int(self.manual_workers_edit.text())
            m_omp = _parse_opt_int(self.manual_omp_edit.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "End Frame, Workers, and OMP Threads must be positive integers.")
            return

        cfg = PipelineConfig(
            source_path=self.source_path_edit.text().strip(),
            band_tag=str(self.band_tag_combo.currentData() or "Visible"),  # type: ignore[arg-type]
            color_mode=str(self.color_mode_combo.currentData() or "grayscale"),  # type: ignore[arg-type]
            start_frame=int(self.start_frame_spin.value()),
            end_frame=end_f,
            chunk_size=int(self.chunk_size_spin.value()),
            sperr_mode=str(self.sperr_mode_combo.currentData() or "pwe"),  # type: ignore[arg-type]
            sperr_value=float(self.sperr_value_spin.value()),
            decompress_scope=str(self.decomp_scope_combo.currentData() or "all"),  # type: ignore[arg-type]
            normalize_01=self.normalize_01_check.isChecked(),
            auto_purge_raw=self.auto_purge_check.isChecked(),
            raw_override=self._current_raw_override(),
            manual_workers=m_w,
            manual_omp_threads=m_omp,
            build_mp4=self.build_mp4_check.isChecked(),
        )
        settings = self._get_settings()

        self.transport.pause()
        self.run_btn.setEnabled(False)
        self.run_progress_bar.setValue(0)
        self.run_progress_bar.setVisible(True)
        self.run_progress_label.setText("Starting compression…")

        self._active_run_thread, _ = start_worker(
            self,
            lambda cb: run_single_pipeline(cfg, settings, progress_cb=cb),
            on_progress=self._on_run_progress,
            on_finished=self._on_run_finished,
            on_failed=self._on_run_failed,
        )

    def _on_run_progress(self, payload: dict[str, Any]) -> None:
        pct = int(round(max(0.0, min(1.0, float(payload.get("progress", 0.0)))) * 100.0))
        self.run_progress_bar.setValue(pct)
        self.run_progress_label.setText(str(payload.get("message", "Running…")))

    def _on_run_finished(self, manifest: RunManifest) -> None:
        self.run_btn.setEnabled(True)
        self.run_progress_bar.setValue(100)
        self.run_progress_label.setText(f"Completed: {manifest.run_id}")
        self.history_tab.refresh_history()
        self.load_run_by_id(manifest.run_id)

    def _on_run_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.run_progress_bar.setVisible(False)
        self.run_progress_label.setText(f"Failed: {err}")
        QMessageBox.critical(self, "Compression Failed", err)

    def _open_run_and_focus(self, run_id: str) -> None:
        self.load_run_by_id(run_id)
        self.tabs.setCurrentIndex(0)

    def _on_preview_restored(self, result: dict[str, Any]) -> None:
        fmt = str(result.get("format", "")).lower()
        out_path_str = str(result.get("output_path", "")).strip()
        if not out_path_str:
            return
        target = Path(out_path_str)

        if fmt in ("tiff", "png"):
            frames_dir_str = str(result.get("frames_dir", "")).strip()
            if frames_dir_str and Path(frames_dir_str).is_dir():
                target = Path(frames_dir_str)
            elif (target.parent / "frames").is_dir():
                target = target.parent / "frames"

        if not target.exists():
            QMessageBox.warning(self, "Restored Output Missing", f"Cannot find restored output:\n{target}")
            return

        if fmt == "raw":
            shape = result.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) >= 3:
                height = int(shape[1])
                width = int(shape[2])
                fps = float(result.get("fps") or 30.0)
                self.raw_width_spin.setValue(max(1, width))
                self.raw_height_spin.setValue(max(1, height))
                idx = self.raw_dtype_combo.findData("float32")
                if idx >= 0:
                    self.raw_dtype_combo.setCurrentIndex(idx)
                self.raw_header_spin.setValue(0)
                self.raw_stride_spin.setValue(0)
                self.raw_fps_spin.setValue(max(0.05, fps))
                self.use_raw_override_check.setChecked(True)
        else:
            self.use_raw_override_check.setChecked(False)

        self.tabs.setCurrentIndex(0)
        self.inspect_source_path(target)

    def load_run_by_id(self, run_id: str) -> None:
        """Load a completed run from `runs/<run_id>/manifest.json` into the inspector."""
        self.transport.pause()
        self._close_preview_source()

        run_dir = self._get_settings().runs_dir / Path(run_id).name
        mp = run_dir / "manifest.json"
        if not mp.is_file():
            QMessageBox.warning(self, "Run Not Found", f"Manifest not found:\n{mp}")
            return

        manifest = RunManifest.model_validate_json(mp.read_text(encoding="utf-8"))
        self.current_manifest = manifest
        self.current_run_dir = run_dir
        self.current_meta = manifest.source
        self.source_path_edit.setText(manifest.source.path)
        self.restore_tab.set_manifest_path(str(mp))

        total_frames = sum(c.frame_count for c in manifest.chunks)
        self.transport.configure(total_frames, manifest.source.fps)
        self._populate_kpis_and_metrics(manifest)
        self._set_run_action_buttons(True)
        self.purge_raw_btn.setEnabled(not manifest.raw_purged)
        self._render_frame(0)
        self.statusBar().showMessage(
            f"Loaded {manifest.run_id} ({manifest.band_tag}, {manifest.config.sperr_mode.upper()}={manifest.config.sperr_value:g})"
        )

    def _set_run_action_buttons(self, enabled: bool) -> None:
        self.purge_raw_btn.setEnabled(enabled)
        self.export_zip_btn.setEnabled(enabled)
        self.export_csv_btn.setEnabled(enabled)
        self.export_json_btn.setEnabled(enabled)

    def _populate_kpis_and_metrics(self, manifest: RunManifest) -> None:
        rm = manifest.raw_metrics
        vm = manifest.video_metrics
        if rm is not None:
            self.kpi_ratio.setText(f"{rm.compression_ratio:.2f}:1")
            self.kpi_reduction.setText(f"{rm.size_reduction_pct:.1f}%")
            self.kpi_psnr.setText(f"{rm.psnr_display} dB" if rm.psnr_display != "inf" else "inf dB")
            self.kpi_maxae.setText(f"{rm.maxae:.4g}")
            if rm.pwe_passed is True:
                self.kpi_pwe_badge.setText("PASS")
            elif rm.pwe_passed is False:
                self.kpi_pwe_badge.setText("FAIL")
            else:
                self.kpi_pwe_badge.setText(manifest.config.sperr_mode.upper())

        rows: list[tuple[str, str, str, str, str, str, str, str]] = []
        if rm is not None:
            rows.append(
                (
                    "SPERR RAW (float32)",
                    fmt_bytes(rm.total_raw_size),
                    fmt_bytes(rm.total_stream_size),
                    f"{rm.compression_ratio:.2f}:1",
                    f"{rm.size_reduction_pct:.1f}%",
                    f"{rm.mae:.4g}",
                    f"{rm.maxae:.4g}",
                    rm.psnr_display,
                )
            )
        if vm is not None:
            ratio_v = (
                f"{vm.orig_mp4_size / max(1, vm.recon_mp4_size):.2f}:1"
                if vm.orig_mp4_size and vm.recon_mp4_size
                else "—"
            )
            rows.append(
                (
                    "End-to-End MP4",
                    fmt_bytes(vm.orig_mp4_size),
                    fmt_bytes(vm.recon_mp4_size),
                    ratio_v,
                    "—",
                    f"{vm.mae:.4g}",
                    f"{vm.maxae:.4g}",
                    vm.psnr_display,
                )
            )

        self.metrics_table.setRowCount(len(rows))
        for r_idx, r_vals in enumerate(rows):
            for c_idx, val in enumerate(r_vals):
                self.metrics_table.setItem(r_idx, c_idx, QTableWidgetItem(val))

    def _view_options(self) -> dict[str, Any]:
        stretch = str(self.stretch_combo.currentData() or "minmax")
        vmin = None
        vmax = None
        if stretch == "manual":
            try:
                vmin = _parse_opt_float(self.vmin_edit.text())
                vmax = _parse_opt_float(self.vmax_edit.text())
            except ValueError:
                vmin, vmax = None, None
        return {
            "view_mode": self._view_mode,
            "split_ratio": self.split_slider.value() / 100.0,
            "stretch": stretch,
            "colormap": str(self.colormap_combo.currentData() or "gray"),
            "vmin": vmin,
            "vmax": vmax,
        }

    def _set_view_mode(self, mode: str) -> None:
        if mode not in VIEW_MODES:
            return
        self._view_mode = mode
        for key, btn in self.view_mode_buttons.items():
            btn.setChecked(key == mode)
        self.split_slider.setEnabled(mode == "split")
        self._on_view_controls_changed()

    def _on_stretch_changed(self, _idx: int) -> None:
        is_manual = str(self.stretch_combo.currentData() or "minmax") == "manual"
        self.vmin_edit.setVisible(is_manual)
        self.vmax_edit.setVisible(is_manual)
        self._on_view_controls_changed()

    def _on_view_controls_changed(self, *_args) -> None:
        opts = self._view_options()
        self.viewport.set_view_options(**opts)

    def _on_transport_frame_changed(self, frame_index: int) -> None:
        self._render_frame(frame_index)

    def _render_frame(self, frame_index: int) -> None:
        opts = self._view_options()
        if self.current_manifest is not None and self.current_run_dir is not None:
            try:
                orig, recon, ref_min, ref_max = load_frame_pair(
                    self.current_run_dir, self.current_manifest, frame_index
                )
            except RawFilesPurgedError as exc:
                self.purged_banner_label.setText(str(exc))
                self.purged_banner.show()
                self.viewport.show_message(
                    f"{exc}\n\nClick 'Rehydrate from .stream' above to restore pixel-exact inspection."
                )
                return
            except Exception as exc:
                self.viewport.show_message(f"Frame {frame_index} unavailable:\n{exc}")
                return

            self.purged_banner.hide()
            self.viewport.set_comparison_frames(orig, recon, ref_min, ref_max, **opts)
            return

        if self._preview_source is not None:
            try:
                frame = self._preview_source.read_preview_frame(frame_index)
            except Exception as exc:
                self.viewport.show_message(f"Preview frame {frame_index} failed:\n{exc}")
                return
            self.purged_banner.hide()
            self.viewport.set_preview_frame(
                frame,
                stretch=opts["stretch"],
                colormap=opts["colormap"],
                vmin=opts["vmin"],
                vmax=opts["vmax"],
            )

    def _on_pixel_hovered(self, text: str) -> None:
        self.pixel_readout_label.setText(text)

    def purge_current_raw(self, *, confirm: bool = True) -> None:
        """Delete temporary .raw files for the active run while keeping .stream archive."""
        if self.current_manifest is None or self.current_run_dir is None:
            return
        if confirm:
            ans = QMessageBox.question(
                self,
                "Purge Temporary .raw Files",
                "Delete temporary float32 .raw files for this run?\n"
                "The compact .stream archive and manifest.json will remain intact.",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        reclaimed = purge_run_raw_files(self.current_run_dir)
        self.current_manifest.raw_purged = True
        self.purge_raw_btn.setEnabled(False)
        self.purged_banner_label.setText(
            f"Temporary .raw files purged ({fmt_bytes(reclaimed)} reclaimed). Click Rehydrate to inspect pixels."
        )
        self.purged_banner.show()
        self.statusBar().showMessage(f"Purged temporary .raw files: reclaimed {fmt_bytes(reclaimed)}")

    def rehydrate_current_run(self) -> None:
        """Decompress .stream files back to temporary .raw on a background QThread."""
        if self.current_run_dir is None:
            return
        if self._active_rehydrate_thread is not None and self._active_rehydrate_thread.isRunning():
            return
        run_dir = self.current_run_dir
        settings = self._get_settings()

        self.rehydrate_btn.setEnabled(False)
        self.statusBar().showMessage("Rehydrating .raw files from .stream archive…")

        self._active_rehydrate_thread, _ = start_worker(
            self,
            lambda _cb: rehydrate_run_from_streams(run_dir, settings),
            on_finished=self._on_rehydrate_finished,
            on_failed=self._on_rehydrate_failed,
        )

    def _on_rehydrate_finished(self, manifest: RunManifest) -> None:
        self.rehydrate_btn.setEnabled(True)
        self.current_manifest = manifest
        self.purge_raw_btn.setEnabled(not manifest.raw_purged)
        self.purged_banner.hide()
        self._render_frame(self.transport.clock.frame_index)
        self.statusBar().showMessage(f"Rehydrated {manifest.run_id} from .stream archive")

    def _on_rehydrate_failed(self, err: str) -> None:
        self.rehydrate_btn.setEnabled(True)
        QMessageBox.critical(self, "Rehydrate Failed", err)

    def export_archive_zip(self) -> None:
        if self.current_manifest is None or self.current_run_dir is None:
            return
        default_name = str(self.current_run_dir / f"{self.current_manifest.run_id}_archive.zip")
        chosen, _ = QFileDialog.getSaveFileName(self, "Export .stream Archive (.zip)", default_name, "ZIP (*.zip)")
        if not chosen:
            return
        with zipfile.ZipFile(chosen, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            mp = self.current_run_dir / "manifest.json"
            if mp.is_file():
                zf.write(mp, arcname="manifest.json")
            for rec in self.current_manifest.chunks:
                for rel in rec.stream_files.values():
                    sp = self.current_run_dir / rel
                    if sp.is_file():
                        zf.write(sp, arcname=rel)
        self.statusBar().showMessage(f"Exported archive: {chosen}")

    def export_metrics_csv_file(self) -> None:
        if self.current_manifest is None or self.current_run_dir is None:
            return
        default_name = str(self.current_run_dir / f"{self.current_manifest.run_id}_metrics.csv")
        chosen, _ = QFileDialog.getSaveFileName(self, "Export Metrics CSV", default_name, "CSV (*.csv)")
        if not chosen:
            return
        Path(chosen).write_text(export_metrics_csv(self.current_manifest), encoding="utf-8")
        self.statusBar().showMessage(f"Exported CSV: {chosen}")

    def export_manifest_json_file(self) -> None:
        if self.current_manifest is None or self.current_run_dir is None:
            return
        default_name = str(self.current_run_dir / f"{self.current_manifest.run_id}_manifest.json")
        chosen, _ = QFileDialog.getSaveFileName(self, "Export Manifest JSON", default_name, "JSON (*.json)")
        if not chosen:
            return
        Path(chosen).write_text(
            json.dumps(self.current_manifest.model_dump(), indent=2), encoding="utf-8"
        )
        self.statusBar().showMessage(f"Exported JSON: {chosen}")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.transport.pause()
        self._close_preview_source()

        for thread in (self._active_run_thread, self._active_rehydrate_thread):
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait(5000)

        self.batch_tab.shutdown()
        self.sweep_tab.shutdown()
        self.restore_tab.shutdown()

        app = QApplication.instance()
        if app is not None and hasattr(self, "_shortcut_filter"):
            app.removeEventFilter(self._shortcut_filter)

        super().closeEvent(event)