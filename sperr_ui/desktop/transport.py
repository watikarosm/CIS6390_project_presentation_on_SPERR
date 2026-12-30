"""High-FPS playback clock and transport bar for smooth 1000+ fps desktop playback."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from sperr_ui.desktop.theme import fmt_clock

DISPLAY_FPS_PRESETS: tuple[float, ...] = (1.0, 5.0, 10.0, 15.0, 24.0, 30.0, 60.0, 0.0)
SPEED_PRESETS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
VALID_MODES: tuple[str, ...] = ("realtime", "all_frames")
_DEFAULT_CADENCE_HZ = 60.0


class PlaybackClock:
    """Pure-Python high-FPS playback clock supporting display FPS caps and slow-mo."""

    def __init__(self) -> None:
        self._frame_count: int = 0
        self._source_fps: float = 30.0
        self._frame_index: int = 0
        self._frame_pos: float = 0.0
        self._is_playing: bool = False
        self._display_fps: float = 30.0
        self._speed: float = 1.0
        self._mode: str = "realtime"
        self._loop: bool = True
        self._accum_sec: float = 0.0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def source_fps(self) -> float:
        return self._source_fps

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @is_playing.setter
    def is_playing(self, value: bool) -> None:
        new_val = bool(value) and self._frame_count > 1
        if new_val != self._is_playing:
            self._is_playing = new_val
            self._accum_sec = 0.0

    @property
    def display_fps(self) -> float:
        return self._display_fps

    @display_fps.setter
    def display_fps(self, value: float) -> None:
        val = float(value)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"display_fps must be finite >= 0, got {value!r}")
        self._display_fps = val
        self._accum_sec = 0.0

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        val = float(value)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"speed must be finite > 0, got {value!r}")
        self._speed = max(0.1, min(16.0, val))

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        key = value.strip().lower()
        if key not in VALID_MODES:
            raise ValueError(f"Unsupported mode {value!r}; expected one of {VALID_MODES}")
        if key != self._mode:
            self._mode = key
            self._accum_sec = 0.0

    @property
    def loop(self) -> bool:
        return self._loop

    @loop.setter
    def loop(self, value: bool) -> None:
        self._loop = bool(value)

    @property
    def duration_sec(self) -> float:
        if self._frame_count <= 0 or self._source_fps <= 0.0:
            return 0.0
        return self._frame_count / self._source_fps

    @property
    def elapsed_sec(self) -> float:
        if self._frame_count <= 0 or self._source_fps <= 0.0:
            return 0.0
        return self._frame_index / self._source_fps

    @property
    def effective_fps(self) -> float:
        """Effective playback frame rate in frames per second."""
        if self._mode == "all_frames":
            base = self._display_fps if self._display_fps > 0.0 else self._source_fps
            return max(0.05, base * self._speed)
        return max(0.01, self._source_fps * self._speed)

    def configure(self, frame_count: int, source_fps: float) -> None:
        """Reset clock for a new media sequence."""
        self._frame_count = max(0, int(frame_count))
        fps_f = float(source_fps)
        self._source_fps = fps_f if (math.isfinite(fps_f) and fps_f > 0.0) else 30.0
        self._frame_index = 0
        self._frame_pos = 0.0
        self._is_playing = False
        self._accum_sec = 0.0

    def seek(self, frame_index: int) -> int:
        """Clamp and jump to `frame_index`."""
        if self._frame_count <= 0:
            self._frame_index = 0
            self._frame_pos = 0.0
            return 0
        target = max(0, min(self._frame_count - 1, int(frame_index)))
        self._frame_index = target
        self._frame_pos = float(target)
        self._accum_sec = 0.0
        return target

    def step(self, delta: int) -> int:
        """Move by exact integer `delta` frames (wrapping if `loop` is enabled)."""
        if self._frame_count <= 1:
            return self.seek(0)
        d = int(delta)
        if self._loop:
            target = (self._frame_index + d) % self._frame_count
        else:
            target = max(0, min(self._frame_count - 1, self._frame_index + d))
        self._frame_index = target
        self._frame_pos = float(target)
        self._accum_sec = 0.0
        return target

    def advance(self, dt_wall_sec: float) -> int | None:
        """Advance playback by `dt_wall_sec`; return new frame index or `None` if unchanged."""
        dt = float(dt_wall_sec)
        if not math.isfinite(dt) or dt <= 0.0:
            return None
        if not self._is_playing or self._frame_count <= 1:
            if self._frame_count <= 1:
                self._is_playing = False
            return None

        self._accum_sec += dt
        cap_fps = self._display_fps if self._display_fps > 0.0 else _DEFAULT_CADENCE_HZ

        if self._mode == "all_frames":
            base_fps = self._display_fps if self._display_fps > 0.0 else self._source_fps
            interval = 1.0 / max(0.05, base_fps * self._speed)
            if self._accum_sec < interval - 0.001:
                return None
            self._accum_sec = max(0.0, min(self._accum_sec - interval, interval * 0.5))

            next_idx = self._frame_index + 1
            if next_idx >= self._frame_count:
                if self._loop:
                    next_idx = 0
                else:
                    self._is_playing = False
                    return None
            self._frame_index = next_idx
            self._frame_pos = float(next_idx)
            return next_idx

        # RealTime mode: gate high-FPS streams (> cap_fps) to clean uniform display ticks
        if self._display_fps > 0.0 and self._source_fps * self._speed > cap_fps + 0.5:
            interval = 1.0 / cap_fps
            if self._accum_sec < interval - 0.001:
                return None
            step_dt = self._accum_sec
            self._accum_sec = 0.0
        else:
            step_dt = self._accum_sec
            self._accum_sec = 0.0

        new_pos = self._frame_pos + step_dt * self._speed * self._source_fps
        wrapped = False
        ended = False
        if new_pos >= self._frame_count:
            if self._loop:
                new_pos = new_pos % self._frame_count
                target = int(math.floor(new_pos + 1e-9)) % self._frame_count
                wrapped = True
            else:
                new_pos = float(self._frame_count - 1)
                target = self._frame_count - 1
                ended = True
        else:
            target = min(self._frame_count - 1, int(math.floor(new_pos + 1e-9)))

        self._frame_pos = new_pos
        if ended:
            self._is_playing = False

        if target == self._frame_index and not wrapped:
            return None
        self._frame_index = target
        return target


class TransportBar(QWidget):
    """Desktop transport bar with seek slider, Display FPS cap, and RealTime/All-Frames toggle."""

    frame_changed = Signal(int)
    playing_changed = Signal(bool)
    mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.clock = PlaybackClock()
        self._syncing = False
        self._last_tick = time.perf_counter()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(6)

        self.play_btn = QPushButton("▶", self)
        self.play_btn.setFixedWidth(36)
        self.play_btn.setToolTip("Play / Pause (Space)")
        self.play_btn.clicked.connect(self.toggle_play)
        layout.addWidget(self.play_btn)

        self.prev_btn = QPushButton("◄", self)
        self.prev_btn.setFixedWidth(30)
        self.prev_btn.setToolTip("Previous Frame (←)")
        self.prev_btn.clicked.connect(lambda: self.step_frames(-1))
        layout.addWidget(self.prev_btn)

        self.next_btn = QPushButton("►", self)
        self.next_btn.setFixedWidth(30)
        self.next_btn.setToolTip("Next Frame (→)")
        self.next_btn.clicked.connect(lambda: self.step_frames(1))
        layout.addWidget(self.next_btn)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.seek_slider, 1)

        self.frame_label = QLabel("F: 0/0", self)
        self.frame_label.setStyleSheet("font-family: monospace; color: #d1d5db; padding: 0 4px;")
        layout.addWidget(self.frame_label)

        self.time_label = QLabel("00:00.0 / 00:00.0", self)
        self.time_label.setStyleSheet("font-family: monospace; color: #9ca3af; padding: 0 4px;")
        layout.addWidget(self.time_label)

        self.rate_label = QLabel("30.0 fps", self)
        self.rate_label.setStyleSheet("font-family: monospace; color: #7dd3fc; padding: 0 4px;")
        self.rate_label.setToolTip(
            "Effective playback rate (RealTime: source FPS × speed; All-Frames: display FPS × speed)"
        )
        layout.addWidget(self.rate_label)

        self.speed_combo = QComboBox(self)
        for spd in SPEED_PRESETS:
            self.speed_combo.addItem(f"{spd:g}x", spd)
        self.speed_combo.setCurrentIndex(self.speed_combo.findData(1.0))
        self.speed_combo.setToolTip("Playback speed multiplier")
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        layout.addWidget(self.speed_combo)

        self.display_fps_combo = QComboBox(self)
        for dfps in DISPLAY_FPS_PRESETS:
            label = "Cap: Native" if dfps <= 0.0 else f"Cap: {int(round(dfps))} fps"
            self.display_fps_combo.addItem(label, dfps)
        self.display_fps_combo.setCurrentIndex(self.display_fps_combo.findData(30.0))
        self.display_fps_combo.setToolTip(
            "Display rate cap (RealTime: caps UI redraw for high-FPS streams; All-Frames: sets step rate)"
        )
        self.display_fps_combo.currentIndexChanged.connect(self._on_display_fps_changed)
        layout.addWidget(self.display_fps_combo)

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("RealTime", "realtime")
        self.mode_combo.addItem("All-Frames", "all_frames")
        self.mode_combo.setToolTip("Toggle RealTime (frame-skipping) vs All-Frames slow-mo (A)")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        layout.addWidget(self.mode_combo)

        self.loop_btn = QPushButton("∞", self)
        self.loop_btn.setCheckable(True)
        self.loop_btn.setChecked(True)
        self.loop_btn.setFixedWidth(32)
        self.loop_btn.setToolTip("Loop playback")
        self.loop_btn.toggled.connect(self._on_loop_toggled)
        layout.addWidget(self.loop_btn)

    def configure(self, frame_count: int, source_fps: float) -> None:
        self.pause()
        self.clock.configure(frame_count, source_fps)
        self._sync_ui()

    def set_frame(self, frame_index: int) -> None:
        idx = self.clock.seek(frame_index)
        self._sync_ui()
        self.frame_changed.emit(idx)

    def toggle_play(self) -> bool:
        if self.clock.frame_count <= 1:
            return False
        playing = not self.clock.is_playing
        self.clock.is_playing = playing
        if self.clock.is_playing:
            self._last_tick = time.perf_counter()
            self._timer.start()
            self.play_btn.setText("⏸")
        else:
            self._timer.stop()
            self.play_btn.setText("▶")
        self.playing_changed.emit(self.clock.is_playing)
        return self.clock.is_playing

    def pause(self) -> None:
        was_playing = self.clock.is_playing
        self._timer.stop()
        self.clock.is_playing = False
        self.play_btn.setText("▶")
        if was_playing:
            self.playing_changed.emit(False)

    def step_frames(self, delta: int) -> None:
        if self.clock.frame_count <= 0:
            return
        self.pause()
        idx = self.clock.step(delta)
        self._sync_ui()
        self.frame_changed.emit(idx)

    def step_seconds(self, delta_sec: float) -> None:
        if self.clock.frame_count <= 0:
            return
        frames = int(round(delta_sec * self.clock.source_fps))
        if frames == 0:
            frames = 1 if delta_sec >= 0 else -1
        self.step_frames(frames)

    def toggle_mode(self) -> str:
        new_mode = "all_frames" if self.clock.mode == "realtime" else "realtime"
        idx = self.mode_combo.findData(new_mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        return self.clock.mode

    def _on_tick(self) -> None:
        now = time.perf_counter()
        dt = max(0.0, now - self._last_tick)
        self._last_tick = now
        next_idx = self.clock.advance(dt)
        if not self.clock.is_playing:
            self._timer.stop()
            self.play_btn.setText("▶")
            self.playing_changed.emit(False)
        if next_idx is not None:
            self._sync_ui()
            self.frame_changed.emit(next_idx)

    def _on_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        idx = self.clock.seek(value)
        self._sync_ui()
        self.frame_changed.emit(idx)

    def _on_speed_changed(self, _idx: int) -> None:
        data = self.speed_combo.currentData()
        if data is not None:
            self.clock.speed = float(data)
            self._update_rate_label()

    def _on_display_fps_changed(self, _idx: int) -> None:
        data = self.display_fps_combo.currentData()
        if data is not None:
            self.clock.display_fps = float(data)
            self._update_rate_label()

    def _on_mode_changed(self, _idx: int) -> None:
        data = self.mode_combo.currentData()
        if data:
            self.clock.mode = str(data)
            self._update_rate_label()
            self.mode_changed.emit(self.clock.mode)

    def _on_loop_toggled(self, checked: bool) -> None:
        self.clock.loop = bool(checked)

    def _update_rate_label(self) -> None:
        eff = self.clock.effective_fps
        if eff >= 100.0:
            txt = f"{eff:.0f} fps"
        elif eff >= 1.0:
            txt = f"{eff:.1f} fps"
        else:
            txt = f"{eff:.2f} fps"
        self.rate_label.setText(txt)

    def _sync_ui(self) -> None:
        self._syncing = True
        try:
            max_idx = max(0, self.clock.frame_count - 1)
            if self.seek_slider.maximum() != max_idx:
                self.seek_slider.setRange(0, max_idx)
            self.seek_slider.setValue(self.clock.frame_index)
        finally:
            self._syncing = False

        if self.clock.frame_count > 0:
            self.frame_label.setText(f"F: {self.clock.frame_index + 1}/{self.clock.frame_count}")
        else:
            self.frame_label.setText("F: 0/0")
        self.time_label.setText(
            f"{fmt_clock(self.clock.elapsed_sec)} / {fmt_clock(self.clock.duration_sec)}"
        )
        self._update_rate_label()