"""Dark theme stylesheet and formatting helpers for the wesperr desktop GUI."""

from __future__ import annotations

import math

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #14171f;
    color: #e5e7eb;
}
QWidget {
    color: #e5e7eb;
    font-size: 12px;
}
QTabWidget::pane {
    border: 1px solid #2b3140;
    background-color: #14171f;
}
QTabBar::tab {
    background-color: #1c202b;
    color: #9ca3af;
    border: 1px solid #2b3140;
    border-bottom: none;
    padding: 6px 14px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}
QTabBar::tab:selected {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background-color: #262c3a;
    color: #e5e7eb;
}
QGroupBox {
    background-color: #1a1e28;
    border: 1px solid #2c3342;
    border-radius: 6px;
    margin-top: 10px;
    padding: 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #93c5fd;
}
QPushButton, QToolButton {
    background-color: #262c3a;
    color: #e5e7eb;
    border: 1px solid #3a4254;
    border-radius: 4px;
    padding: 5px 10px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #323a4c;
    border-color: #4f5a73;
}
QPushButton:pressed, QToolButton:pressed {
    background-color: #1f2430;
}
QPushButton:checked, QToolButton:checked {
    background-color: #1d4ed8;
    border-color: #60a5fa;
    color: #ffffff;
    font-weight: 600;
}
QPushButton:disabled, QToolButton:disabled {
    background-color: #1b1e26;
    color: #6b7280;
    border-color: #262b36;
}
QPushButton[primary="true"] {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}
QPushButton[primary="true"]:hover {
    background-color: #1d4ed8;
}
QPushButton[primary="true"]:disabled {
    background-color: #1e293b;
    border-color: #334155;
    color: #64748b;
}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background-color: #10131a;
    color: #e5e7eb;
    border: 1px solid #323a4c;
    border-radius: 4px;
    padding: 3px 6px;
}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3b82f6;
}
QComboBox QAbstractItemView {
    background-color: #1c202b;
    color: #e5e7eb;
    selection-background-color: #2563eb;
}
QTableWidget {
    background-color: #10131a;
    alternate-background-color: #161a24;
    border: 1px solid #2c3342;
    gridline-color: #252b38;
    selection-background-color: #1e3a8a;
}
QHeaderView::section {
    background-color: #1c202b;
    color: #9ca3af;
    border: none;
    border-right: 1px solid #2c3342;
    border-bottom: 1px solid #2c3342;
    padding: 4px 6px;
    font-weight: 600;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #2b3140;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #60a5fa;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #2563eb;
    border-radius: 3px;
}
QProgressBar {
    background-color: #10131a;
    border: 1px solid #323a4c;
    border-radius: 4px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 3px;
}
QSplitter::handle {
    background-color: #2b3140;
}
QStatusBar {
    background-color: #181c26;
    border-top: 1px solid #2b3140;
    color: #9ca3af;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
"""


def fmt_bytes(num: int | float | None) -> str:
    """Format a byte count into a human-readable string."""
    if num is None:
        return "—"
    val = float(num)
    if not math.isfinite(val) or val < 0:
        return "—"
    if val == 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    idx = 0
    while val >= 1024.0 and idx < len(units) - 1:
        val /= 1024.0
        idx += 1
    if idx == 0:
        return f"{int(round(val))} B"
    return f"{val:.2f} {units[idx]}"


def fmt_clock(seconds: float) -> str:
    """Format elapsed/duration seconds as MM:SS.d."""
    sec = float(seconds)
    if not math.isfinite(sec) or sec < 0.0:
        sec = 0.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"