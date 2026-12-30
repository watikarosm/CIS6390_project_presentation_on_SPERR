"""Zoomable, pannable native QGraphicsView for float32 before/after SPERR inspection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QImage,
    QMouseEvent,
    QPixmap,
    QResizeEvent,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QWidget,
)

from sperr_ui.viewer import _COLORMAP_MAP, _resolve_display_window, _scale_to_uint8

VIEW_MODES: tuple[str, ...] = ("split", "side", "heatmap")
STRETCH_MODES: tuple[str, ...] = ("minmax", "p2_98", "manual")
COLORMAP_MODES: tuple[str, ...] = ("gray", "inferno", "viridis", "turbo")

_MIN_ZOOM = 1.0
_MAX_ZOOM = 32.0


def _to_rgb_u8(arr: np.ndarray, lo: float, hi: float, colormap: str) -> np.ndarray:
    """Convert a 2D grayscale or 3D RGB float32/uint array into contiguous RGB888."""
    u8 = _scale_to_uint8(arr, lo, hi)
    if u8.ndim == 3:
        if u8.shape[2] >= 3:
            return np.ascontiguousarray(u8[:, :, :3], dtype=np.uint8)
        u8 = u8[:, :, 0]
    cmap_key = (colormap or "gray").lower()
    if cmap_key in _COLORMAP_MAP:
        bgr = cv2.applyColorMap(u8, _COLORMAP_MAP[cmap_key])
        return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
    return np.ascontiguousarray(np.stack((u8, u8, u8), axis=-1), dtype=np.uint8)


def _render_heatmap_rgb(orig: np.ndarray, recon: np.ndarray, colormap: str) -> np.ndarray:
    """Render spatial absolute error |orig - recon| as contiguous RGB888."""
    abs_err = np.abs(orig.astype(np.float32, copy=False) - recon.astype(np.float32, copy=False))
    if abs_err.ndim == 3:
        abs_err = np.max(abs_err, axis=-1)
    max_err = float(abs_err.max()) if abs_err.size > 0 else 0.0
    if max_err <= 1e-12:
        u8 = np.zeros(abs_err.shape, dtype=np.uint8)
    else:
        u8 = np.clip((abs_err / np.float32(max_err)) * np.float32(255.0), 0.0, 255.0).astype(
            np.uint8
        )
    cv_cmap = _COLORMAP_MAP.get((colormap or "inferno").lower(), cv2.COLORMAP_INFERNO)
    bgr = cv2.applyColorMap(u8, cv_cmap)
    return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)


class ComparisonViewport(QGraphicsView):
    """Native QGraphicsView supporting Split Slider, Side-by-Side, Error Heatmap, and 32x zoom."""

    pixel_hovered = Signal(str)
    zoom_changed = Signal(float)
    paths_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._scene.setBackgroundBrush(QColor("#0d1016"))
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)

        self._scene_rect = QRectF(0.0, 0.0, 1.0, 1.0)
        self._display_size: tuple[int, int] | None = None
        self._zoom_factor: float = 1.0
        self._current_qimage: QImage | None = None

        self._orig: np.ndarray | None = None
        self._recon: np.ndarray | None = None
        self._ref_min: float = 0.0
        self._ref_max: float = 255.0
        self._view_mode: str = "split"
        self._split_ratio: float = 0.5
        self._stretch: str = "minmax"
        self._colormap: str = "gray"
        self._vmin: float | None = None
        self._vmax: float | None = None

        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)

        self._hud_label = QLabel(self.viewport())
        self._hud_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._hud_label.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(16, 19, 26, 200);"
            "  color: #e5e7eb;"
            "  border: 1px solid rgba(75, 85, 99, 150);"
            "  border-radius: 4px;"
            "  padding: 3px 8px;"
            "  font-family: monospace;"
            "  font-size: 11px;"
            "}"
        )
        self._hud_label.hide()

        self._message_label = QLabel(self.viewport())
        self._message_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message_label.setWordWrap(True)
        self._message_label.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(24, 28, 38, 225);"
            "  color: #d1d5db;"
            "  border: 1px solid #374151;"
            "  border-radius: 6px;"
            "  padding: 14px 20px;"
            "  font-size: 13px;"
            "}"
        )
        self.show_message("Select or drop a video, image folder, or .seq file, then click Inspect Source.")

    @property
    def zoom_factor(self) -> float:
        return self._zoom_factor

    @property
    def view_mode(self) -> str:
        return self._view_mode

    @property
    def current_image(self) -> QImage | None:
        return self._current_qimage

    def show_message(self, text: str) -> None:
        self._orig = None
        self._recon = None
        self._current_qimage = None
        self._display_size = None
        self._pixmap_item.setPixmap(QPixmap())
        self._hud_label.hide()
        self._message_label.setText(text)
        self._message_label.show()
        self._layout_overlays()

    def clear_message(self) -> None:
        if self._message_label.isVisible():
            self._message_label.hide()

    def set_preview_frame(
        self,
        frame: np.ndarray,
        *,
        stretch: str = "minmax",
        colormap: str = "gray",
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        """Display a single raw preview frame before compression."""
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            # OpenCV sources return BGR; convert to RGB for display consistency
            arr = arr[:, :, 2::-1].copy()
        self._orig = arr
        self._recon = None
        self._ref_min = float(arr.min()) if arr.size > 0 else 0.0
        self._ref_max = float(arr.max()) if arr.size > 0 else 255.0
        self._stretch = stretch if stretch in STRETCH_MODES else "minmax"
        self._colormap = colormap if colormap in COLORMAP_MODES else "gray"
        self._vmin = vmin
        self._vmax = vmax
        self._rerender()

    def set_comparison_frames(
        self,
        orig: np.ndarray,
        recon: np.ndarray,
        ref_min: float,
        ref_max: float,
        *,
        view_mode: str = "split",
        split_ratio: float = 0.5,
        stretch: str = "minmax",
        colormap: str = "gray",
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        """Display an aligned float32 original vs. SPERR-reconstructed frame pair."""
        self._orig = np.asarray(orig, dtype=np.float32)
        self._recon = np.asarray(recon, dtype=np.float32)
        self._ref_min = float(ref_min)
        self._ref_max = float(ref_max)
        if view_mode in VIEW_MODES:
            self._view_mode = view_mode
        self._split_ratio = max(0.0, min(1.0, float(split_ratio)))
        if stretch in STRETCH_MODES:
            self._stretch = stretch
        if colormap in COLORMAP_MODES:
            self._colormap = colormap
        self._vmin = vmin
        self._vmax = vmax
        self._rerender()

    def set_view_options(
        self,
        *,
        view_mode: str | None = None,
        split_ratio: float | None = None,
        stretch: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        """Update display controls and re-render the currently loaded frame(s)."""
        if view_mode is not None and view_mode in VIEW_MODES:
            self._view_mode = view_mode
        if split_ratio is not None:
            self._split_ratio = max(0.0, min(1.0, float(split_ratio)))
        if stretch is not None and stretch in STRETCH_MODES:
            self._stretch = stretch
        if colormap is not None and colormap in COLORMAP_MODES:
            self._colormap = colormap
        if vmin is not None or stretch != "manual":
            self._vmin = vmin
        if vmax is not None or stretch != "manual":
            self._vmax = vmax
        if self._orig is not None:
            self._rerender()

    def _rerender(self) -> None:
        if self._orig is None or self._orig.size == 0:
            return
        self.clear_message()

        orig = self._orig
        recon = self._recon
        lo, hi = _resolve_display_window(
            orig, self._ref_min, self._ref_max, self._stretch, self._vmin, self._vmax
        )

        if recon is None:
            rgb = _to_rgb_u8(orig, lo, hi, self._colormap)
            mode_tag = "PREVIEW"
        elif self._view_mode == "heatmap":
            rgb = _render_heatmap_rgb(orig, recon, self._colormap)
            mode_tag = "ERROR HEATMAP"
        elif self._view_mode == "side":
            orig_rgb = _to_rgb_u8(orig, lo, hi, self._colormap)
            recon_rgb = _to_rgb_u8(recon, lo, hi, self._colormap)
            rgb = np.ascontiguousarray(np.concatenate((orig_rgb, recon_rgb), axis=1), dtype=np.uint8)
            mode_tag = "ORIG | SPERR"
        else:
            orig_rgb = _to_rgb_u8(orig, lo, hi, self._colormap)
            recon_rgb = _to_rgb_u8(recon, lo, hi, self._colormap)
            h, w = orig_rgb.shape[:2]
            split_x = max(0, min(w, int(round(self._split_ratio * w))))
            rgb = recon_rgb.copy()
            if split_x > 0:
                rgb[:, :split_x, :] = orig_rgb[:, :split_x, :]
            if 0 < split_x < w:
                rgb[:, split_x : min(w, split_x + 2), :] = np.array([96, 165, 250], dtype=np.uint8)
            mode_tag = f"SPLIT {int(round(self._split_ratio * 100))}%"

        rgb_h, rgb_w = rgb.shape[:2]
        qimg = QImage(rgb.data, rgb_w, rgb_h, 3 * rgb_w, QImage.Format.Format_RGB888).copy()
        self._current_qimage = qimg

        size_changed = self._display_size != (rgb_w, rgb_h)
        self._display_size = (rgb_w, rgb_h)
        self._scene_rect = QRectF(0.0, 0.0, float(rgb_w), float(rgb_h))
        self._scene.setSceneRect(self._scene_rect)
        self._pixmap_item.setPixmap(QPixmap.fromImage(qimg))

        if size_changed:
            if self._zoom_factor <= _MIN_ZOOM:
                self._apply_fit()
            else:
                self._apply_zoom_transform()

        src_h, src_w = orig.shape[:2]
        zoom_str = f" | {self._zoom_factor:.1f}x" if self._zoom_factor > _MIN_ZOOM else ""
        self._hud_label.setText(
            f"{mode_tag} | {src_w}×{src_h} | {self._stretch} | {self._colormap}{zoom_str}"
        )
        self._hud_label.show()
        self._layout_overlays()

    def format_pixel_readout(self, scene_x: float, scene_y: float) -> str:
        """Return exact float32 pixel values at `(scene_x, scene_y)`, safely clamped."""
        if self._orig is None or self._orig.size == 0:
            return "Hover over canvas for exact float32 pixel readout (orig / recon / |err|)"

        h, w = self._orig.shape[:2]
        sx = int(scene_x)
        if self._recon is not None and self._view_mode == "side" and sx >= w:
            sx = sx - w
        px = max(0, min(w - 1, sx))
        py = max(0, min(h - 1, int(scene_y)))

        if self._recon is None:
            if self._orig.ndim == 3:
                r, g, b = (float(self._orig[py, px, i]) for i in range(3))
                return f"({px}, {py})  R:{r:.3f}  G:{g:.3f}  B:{b:.3f}"
            val = float(self._orig[py, px])
            return f"({px}, {py})  val: {val:.4f}"

        if self._orig.ndim == 3:
            parts: list[str] = []
            for idx, name in enumerate(("R", "G", "B")):
                ov = float(self._orig[py, px, idx])
                rv = float(self._recon[py, px, idx])
                parts.append(f"{name}: {ov:.3f} / {rv:.3f} (|err|={abs(ov - rv):.4g})")
            return f"({px}, {py})  " + "  ".join(parts)

        ov = float(self._orig[py, px])
        rv = float(self._recon[py, px])
        return f"({px}, {py})  orig={ov:.4f}  recon={rv:.4f}  |err|={abs(ov - rv):.4g}"

    def reset_zoom(self) -> None:
        self.set_zoom(_MIN_ZOOM)

    def set_zoom(self, factor: float, anchor_vp_pos: QPoint | None = None) -> None:
        clamped = max(_MIN_ZOOM, min(_MAX_ZOOM, float(factor)))
        if clamped <= _MIN_ZOOM + 1e-3:
            clamped = _MIN_ZOOM

        changed = abs(clamped - self._zoom_factor) > 1e-6
        old_scene_pt = (
            self.mapToScene(anchor_vp_pos)
            if (anchor_vp_pos is not None and self._display_size is not None)
            else None
        )
        self._zoom_factor = clamped

        if self._zoom_factor <= _MIN_ZOOM:
            self._apply_fit()
        else:
            self._apply_zoom_transform()
            if old_scene_pt is not None and anchor_vp_pos is not None:
                new_vp_pt = self.mapFromScene(old_scene_pt)
                delta = new_vp_pt - anchor_vp_pos
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + delta.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() + delta.y())

        if self._orig is not None:
            src_h, src_w = self._orig.shape[:2]
            zoom_str = f" | {self._zoom_factor:.1f}x" if self._zoom_factor > _MIN_ZOOM else ""
            mode_tag = "PREVIEW" if self._recon is None else self._view_mode.upper()
            self._hud_label.setText(
                f"{mode_tag} | {src_w}×{src_h} | {self._stretch} | {self._colormap}{zoom_str}"
            )
            self._layout_overlays()

        if changed:
            self.zoom_changed.emit(self._zoom_factor)

    def _apply_fit(self) -> None:
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.resetTransform()
        if self._display_size is not None:
            self.fitInView(self._scene_rect, Qt.AspectRatioMode.KeepAspectRatio)

    def _apply_zoom_transform(self) -> None:
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        if self._display_size is not None:
            disp_w, disp_h = self._display_size
            vw = max(1, self.viewport().width())
            vh = max(1, self.viewport().height())
            fit_scale = min(vw / float(disp_w), vh / float(disp_h))
            total_scale = max(1e-4, fit_scale * self._zoom_factor)
            self.setTransform(QTransform.fromScale(total_scale, total_scale))

    def _layout_overlays(self) -> None:
        self._hud_label.adjustSize()
        self._hud_label.move(10, 10)
        if self._message_label.isVisible():
            vp_rect = self.viewport().rect()
            self._message_label.setMaximumWidth(max(220, vp_rect.width() - 48))
            self._message_label.adjustSize()
            msg_rect = self._message_label.rect()
            cx = max(12, (vp_rect.width() - msg_rect.width()) // 2)
            cy = max(12, (vp_rect.height() - msg_rect.height()) // 2)
            self._message_label.move(cx, cy)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._display_size is None:
            event.ignore()
            return
        dy = event.angleDelta().y()
        if dy == 0:
            event.ignore()
            return
        step = 1.25 if dy > 0 else (1.0 / 1.25)
        self.set_zoom(self._zoom_factor * step, anchor_vp_pos=event.position().toPoint())
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        super().mouseMoveEvent(event)
        if self._orig is not None:
            pt = self.mapToScene(event.position().toPoint())
            self.pixel_hovered.emit(self.format_pixel_readout(pt.x(), pt.y()))

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_zoom()
        event.accept()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._display_size is not None:
            if self._zoom_factor <= _MIN_ZOOM:
                self._apply_fit()
            else:
                self._apply_zoom_transform()
        self._layout_overlays()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        paths = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()