"""PySide6 single-window CT acquisition console.

Talks to the instrument exclusively through :class:`vzctsim.client.InstrumentClient`; it
never imports :mod:`vzctsim.phantom` or :mod:`vzctsim.physics` (nor NumPy).

Layout (left, scrollable):

* **Stage** - Step (0.01 to 1.0 mm), Stage X/Y/Z (mm) with - / + jog buttons and sliders,
  ``Angle θ (°)`` (-360 to 360), and ``Set Stage Position``.
* **Source & Detector** - ``SOD (mm)`` and ``ODD (mm)`` (both start close at 42.0 mm),
  with - / + jog buttons, sliders, ``Set S/D Position``, and a red ``Interlock`` warning
  only when the pose would collide.
* **X-ray Source** - ``kVp`` and ``Time (s)`` per frame, and ``Set Source``.
* **Acquisition** - ``Circular (Start/End/Projections)`` with ``Tomo Scan`` (``Cancel``
  while running), followed by ``Target`` (``View A`` / ``View B``), ``Single Shot``, and
  ``Reference``. (``--no-trajectory`` hides trajectory JSON loading.)

Right: ``View A`` / ``View B`` (empty until a Single Shot is taken) over the readouts
(``Cursor: (u, v) px | Intensity | T``, the ROI statistics and transmission summary)
and the scan history, all in resizable splitters.  ``(u, v)`` are the column / row indices of
``projections.npy`` (row index grows with +z); Intensity is the detected count and T the
flat-normalised transmission.  Left-drag on a view draws an ROI (size in px and in mm at the
detector, min / mean T inside); right-click or double-click clears it.

Quotes (collision interlock) are re-requested 150 ms after the last change.  Spin
boxes, sliders and combo boxes ignore the mouse wheel unless they have keyboard focus.  There is
no reconstruction in the console: use ``vzct-recon`` / Python scripts.

    python -m vzctsim.console_gui --url unix:///run/ctsim/ctsim.sock --public-dir /var/lib/ctsim/public --maximized
    python -m vzctsim.console_gui --url http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any, Callable

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .client import (
    DEFAULT_URL,
    InstrumentClient,
    InstrumentError,
    decode_float_plane,
    decode_preview_image,
    load_trajectory_file,
    new_request_id,
)

WINDOW_TITLE = "VZCT Scan Console"
LOW_TRANSMISSION = 0.05  # min transmission below which the console warns
DET_PITCH_MM = 0.1  # fallback when a preview does not report det_pitch_mm
LEGACY_SDD_MM = 200.0  # SDD of scans requested with zoom_m only (overridden by /status)
QUOTE_DEBOUNCE_MS = 150
JOG_STEPS_MM = (0.01, 0.05, 0.1, 0.5, 1.0)
SLIDER_SCALE = 10  # coarse sliders move in 0.1 mm
BUTTON_MIN_H = 40
SHOT_TEXT = "Single Shot"
REFERENCE_TEXT = "Reference"
TOMO_TEXT = "Tomo Scan"
CANCEL_TEXT = "Cancel"
INTERLOCK_TEXT = "Interlock: Collision Risk — adjust SOD/SDD or Stage"
LOCK_TEXT = "Finish Acquisition (Lock)"
CIRCULAR_TEXT = "Circular (Start/End/Projections)"
TRAJECTORY_TEXT = "Trajectory (JSON)"
VIEW_NAMES = ("View A", "View B")
R1_LABEL = "SOD (mm)"
R2_LABEL = "ODD (mm)"


# ---------------------------------------------------------------------------
# Wheel-safe input widgets: the wheel only edits a value when the widget has focus
# ---------------------------------------------------------------------------
class _WheelGuard:
    """Mixin: ignore wheel events unless focused, so they scroll the panel instead."""

    def _init_wheel_guard(self) -> None:
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # the wheel never grabs focus

    def wheelEvent(self, ev) -> None:  # noqa: N802
        if not self.hasFocus():
            ev.ignore()  # propagates to the scroll area
            return
        super().wheelEvent(ev)


class WheelSafeDoubleSpinBox(_WheelGuard, QDoubleSpinBox):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._init_wheel_guard()


class WheelSafeSpinBox(_WheelGuard, QSpinBox):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._init_wheel_guard()


class WheelSafeSlider(_WheelGuard, QSlider):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._init_wheel_guard()


class WheelSafeComboBox(_WheelGuard, QComboBox):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._init_wheel_guard()


# ---------------------------------------------------------------------------
# Pixel / ROI readouts (pure functions; unit-tested)
# ---------------------------------------------------------------------------
def format_readout(u: int, v: int, intensity: float | None, trans: float | None) -> str:
    """``Cursor: (u, v) px | Intensity: <counts> | T: <transmission>``."""
    i_txt = "n/a" if intensity is None else f"{intensity:.0f}"
    t_txt = "n/a" if trans is None else f"{trans:.4f}"
    return f"Cursor: ({u}, {v}) px | Intensity: {i_txt} | T: {t_txt}"


def roi_stats(plane, width: int, height: int, rect: tuple[int, int, int, int],
              pitch_mm: float = DET_PITCH_MM) -> dict[str, Any]:
    """Statistics of a row-major ``plane`` (transmission) inside ``rect = (c0, r0, c1, r1)`` (inclusive image
    columns / rows; any corner order).  Sizes are in pixels and in mm at the detector plane."""
    c0, c1 = sorted((max(0, min(width - 1, rect[0])), max(0, min(width - 1, rect[2]))))
    r0, r1 = sorted((max(0, min(height - 1, rect[1])), max(0, min(height - 1, rect[3]))))
    w, h = c1 - c0 + 1, r1 - r0 + 1
    out: dict[str, Any] = {"rect": (c0, r0, c1, r1), "w_px": w, "h_px": h, "w_mm": w * pitch_mm, "h_mm": h * pitch_mm,
                           "min_t": None, "mean_t": None}
    if plane is not None:
        vals = [plane[r * width + c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        out["min_t"] = min(vals)
        out["mean_t"] = sum(vals) / len(vals)
    return out


def format_roi(st: dict[str, Any]) -> str:
    t = ("T min n/a, mean n/a" if st["min_t"] is None else f"T min {st['min_t']:.4f}, mean {st['mean_t']:.4f}")
    return (f"ROI: {st['w_px']} × {st['h_px']} px ({st['w_mm']:.2f} × {st['h_mm']:.2f} mm at detector) | {t}")


# ---------------------------------------------------------------------------
# Projection view
# ---------------------------------------------------------------------------
class ProjectionView(QWidget):
    """One projection with crosshair (nominal axis), orientation labels, cursor readout and a manual ROI.

    Hovering emits ``cursorMoved(text)`` with ``Cursor: (u, v) px | Intensity | T``.  A left-drag
    draws an ROI and emits ``roiChanged(text)``; right-click or double-click clears it (empty text).
    """

    cursorMoved = Signal(str)
    roiChanged = Signal(str)

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.title = title
        self.image: QImage | None = None
        self.counts = None  # array('f') row-major, row 0 == top (+z)
        self.trans = None
        self.angle_deg: float | None = None
        self.scan_id: str = ""
        self.sod_mm: float | None = None
        self.odd_mm: float | None = None
        self.stage_mm: list[float] = [0.0, 0.0, 0.0]
        self.det_pitch_mm: float = DET_PITCH_MM
        self.roi: tuple[int, int, int, int] | None = None
        self.roi_info: dict[str, Any] | None = None
        self.cursor_text: str = ""
        self._drag_start: tuple[int, int] | None = None
        self.setMinimumSize(260, 260)
        self.setObjectName(title)
        self.setAccessibleName(title)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

    def set_view(self, view: dict[str, Any], geometry: dict[str, Any], scan_id: str) -> None:
        data, w, h = decode_preview_image(view)
        self._buf = bytes(data)  # keep alive for QImage
        self.image = QImage(self._buf, w, h, w, QImage.Format.Format_Grayscale8).copy()
        self.counts = decode_float_plane(view, "counts_b64")
        self.trans = decode_float_plane(view, "transmission_b64")
        self.angle_deg = float(view["angle_deg"])
        self.scan_id = scan_id
        self.sod_mm = float(view["sod_mm"]) if "sod_mm" in view else None
        self.odd_mm = float(view["odd_mm"]) if "odd_mm" in view else None
        st = view.get("stage_offset_mm", geometry.get("stage_offset_mm", [0.0, 0.0, 0.0]))
        self.stage_mm = [float(v) for v in st]
        self.det_pitch_mm = float(geometry.get("det_pitch_mm", DET_PITCH_MM))
        self.clear_roi()
        self.update()

    def has_image(self) -> bool:
        return self.image is not None and not self.image.isNull()

    def _axis_labels(self) -> tuple[str, str]:
        """(left, right) object-axis labels.  Detector +u == lab +x == Rz(theta)-rotated object axis."""
        a = (self.angle_deg or 0.0) % 360.0
        cands = {0: ("-X (R)", "+X (L)"), 90: ("+Y (P)", "-Y (A)"), 180: ("+X (L)", "-X (R)"), 270: ("-Y (A)", "+Y (P)")}
        return cands[int(round(a / 90.0)) % 4 * 90]

    # ------------------------------------------------------------ geometry
    def image_rect(self) -> QRectF:
        side = max(1.0, min(self.width(), self.height() - 26.0))
        return QRectF((self.width() - side) / 2.0, 24.0, side, side)

    def widget_to_pixel(self, pos: QPointF) -> tuple[float, float] | None:
        """Preview pixel ``(px, py)`` (pixel centres at integers) under widget point ``pos``; None outside."""
        if not self.has_image():
            return None
        t = self.image_rect()
        if not t.contains(pos):
            return None
        sx = t.width() / self.image.width()
        sy = t.height() / self.image.height()
        return (pos.x() - t.left()) / sx - 0.5, (pos.y() - t.top()) / sy - 0.5

    def pixel_to_widget(self, px: float, py: float) -> QPointF:
        t = self.image_rect()
        sx = t.width() / self.image.width()
        sy = t.height() / self.image.height()
        return QPointF(t.left() + (px + 0.5) * sx, t.top() + (py + 0.5) * sy)

    def _index(self, pos: QPointF) -> tuple[int, int] | None:
        p = self.widget_to_pixel(pos)
        if p is None:
            return None
        c = max(0, min(self.image.width() - 1, int(math.floor(p[0] + 0.5))))
        r = max(0, min(self.image.height() - 1, int(math.floor(p[1] + 0.5))))
        return c, r

    # ------------------------------------------------------------ readouts
    def readout_at(self, col: int, row: int) -> str:
        """Readout of image pixel (``col``, ``row`` from the top): detector ``(u, v) = (col, nv - 1 - row)``."""
        w, h = self.image.width(), self.image.height()
        i = row * w + col
        inten = float(self.counts[i]) if self.counts is not None else None
        tr = float(self.trans[i]) if self.trans is not None else None
        return format_readout(col, h - 1 - row, inten, tr)

    def set_roi(self, c0: int, r0: int, c1: int, r1: int) -> dict[str, Any] | None:
        if not self.has_image():
            return None
        self.roi_info = roi_stats(self.trans, self.image.width(), self.image.height(), (c0, r0, c1, r1),
                                  self.det_pitch_mm)
        self.roi = self.roi_info["rect"]
        self.roiChanged.emit(f"{self.title} · {format_roi(self.roi_info)}")
        self.update()
        return self.roi_info

    def clear_roi(self) -> None:
        had = self.roi is not None
        self.roi, self.roi_info, self._drag_start = None, None, None
        if had:
            self.roiChanged.emit("")
        self.update()

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.RightButton:
            self.clear_roi()
            ev.accept()
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            idx = self._index(ev.position())
            if idx is not None:
                self._drag_start = idx
                ev.accept()
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        idx = self._index(ev.position())
        if idx is not None:
            self.cursor_text = f"{self.title} · {self.readout_at(*idx)}"
            self.cursorMoved.emit(self.cursor_text)
            if self._drag_start is not None and (ev.buttons() & Qt.MouseButton.LeftButton):
                if idx != self._drag_start:
                    self.set_roi(*self._drag_start, *idx)
        ev.accept()

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton and self._drag_start is not None:
            idx = self._index(ev.position())
            if idx is not None and idx != self._drag_start:
                self.set_roi(*self._drag_start, *idx)
            self._drag_start = None
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev) -> None:  # noqa: N802
        self.clear_roi()
        ev.accept()

    # ------------------------------------------------------------- painting
    @staticmethod
    def _label(p: QPainter, rect: QRectF, text: str, color: QColor, align=Qt.AlignmentFlag.AlignLeft) -> None:
        """Text on a translucent dark backing (readable over bright and dark projections)."""
        br = p.boundingRect(rect, align | Qt.AlignmentFlag.AlignVCenter, text).adjusted(-3, -1, 3, 1)
        p.fillRect(br, QColor(0, 0, 0, 160))
        p.setPen(color)
        p.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, text)

    def header(self) -> str:
        if self.angle_deg is None:
            return self.title
        geo = ""
        if self.sod_mm is not None and self.odd_mm is not None:
            geo = f", R1 = {self.sod_mm:.2f} mm, R2 = {self.odd_mm:.2f} mm"
        return f"{self.title}  (θ = {self.angle_deg:.1f}°{geo}, {self.scan_id})"

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(18, 18, 18))
        target = self.image_rect()
        f = QFont()
        f.setPointSize(11)
        p.setFont(f)
        p.setPen(QColor(230, 230, 230))
        p.drawText(QRectF(0, 0, self.width(), 22), Qt.AlignmentFlag.AlignCenter, self.header())
        if not self.has_image():
            p.setPen(QPen(QColor(70, 70, 70), 1.0))
            p.drawRect(target)
            p.setPen(QColor(120, 120, 120))
            p.drawText(target, Qt.AlignmentFlag.AlignCenter, "No image")
            p.end()
            return
        p.drawImage(target, self.image)
        p.setPen(QPen(QColor(255, 200, 0), 1.5))  # detector extent
        p.drawRect(target)
        p.setPen(QPen(QColor(0, 220, 255), 1.0))  # detector centre (nominal rotation axis / central ray)
        c = target.center()
        p.drawLine(QPointF(c.x(), target.top()), QPointF(c.x(), target.bottom()))
        p.drawLine(QPointF(target.left(), c.y()), QPointF(target.right(), c.y()))
        green = QColor(0, 255, 120)
        left, right = self._axis_labels()
        self._label(p, QRectF(target.left() + 4, c.y() - 22, 90, 18), left, green)
        self._label(p, QRectF(target.right() - 94, c.y() - 22, 90, 18), right, green, Qt.AlignmentFlag.AlignRight)
        self._label(p, QRectF(c.x() + 4, target.top() + 2, 90, 18), "+Z (S)", green)
        self._label(p, QRectF(c.x() + 4, target.bottom() - 20, 90, 18), "-Z (I)", green)
        if self.roi is not None:
            c0, r0, c1, r1 = self.roi
            rect = QRectF(self.pixel_to_widget(c0 - 0.5, r0 - 0.5), self.pixel_to_widget(c1 + 0.5, r1 + 0.5))
            p.setPen(QPen(QColor(255, 140, 0), 1.5))
            p.drawRect(rect)
            st = self.roi_info
            txt = f"{st['w_px']}×{st['h_px']} px" + ("" if st["min_t"] is None else
                                                    f"  T min {st['min_t']:.3f} / mean {st['mean_t']:.3f}")
            lr = QRectF(max(rect.left(), target.left()) + 2, max(rect.top() - 20, target.top() + 2), 300, 18)
            self._label(p, lr, txt, QColor(255, 170, 60))
        p.end()


# ---------------------------------------------------------------------------
# Background calls
# ---------------------------------------------------------------------------
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(object)


class _Call(QRunnable):
    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self.fn = fn
        self.signals = _Signals()
        self.cancelled = False  # set by the GUI: the result is ignored when it arrives
        self.setAutoDelete(False)  # lifetime managed by ConsoleWindow._calls

    def run(self) -> None:
        try:
            out = self.fn()
        except Exception as e:  # delivered to the GUI thread
            self.signals.failed.emit(e)
        else:
            self.signals.done.emit(out)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
def _spin(lo: float, hi: float, val: float, step: float, decimals: int, suffix: str = "") -> QDoubleSpinBox:
    s = WheelSafeDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    s.setMinimumHeight(32)
    return s


def _button(text: str, name: str | None = None) -> QPushButton:
    b = QPushButton(text)
    name = name or text.replace("&&", "&")
    b.setObjectName(name)
    b.setAccessibleName(name)
    b.setMinimumHeight(BUTTON_MIN_H)
    return b


def _form(parent: QWidget) -> QFormLayout:
    """Form that puts a label above its field when the (scrollable, 360-480 px) panel is too narrow."""
    f = QFormLayout(parent)
    f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return f


def _named(w: QWidget, name: str) -> QWidget:
    w.setObjectName(name)
    w.setAccessibleName(name)
    return w


SPLITTER_STYLE = (
    "QSplitter::handle { background: #6b6b6b; border: 1px solid #4a4a4a; }"
    "QSplitter::handle:hover { background: #4aa3ff; }"
)


class ConsoleWindow(QMainWindow):
    def __init__(self, client: InstrumentClient, public_dir: str | None = None, confirm_lock: bool = True,
                 allow_trajectory: bool = True):
        super().__init__()
        self.client = client
        self.public_dir = public_dir
        self.confirm_lock = confirm_lock
        self.allow_trajectory = allow_trajectory
        self.busy = False
        self.locked = False
        self.total_budget = 0.0
        self.remaining: float | None = None
        self.legacy_sdd_mm = LEGACY_SDD_MM
        self.last_error: str = ""
        self.trajectory: list[dict[str, Any]] | None = None  # loaded per-angle trajectory
        self.trajectory_path: str = ""
        self.transmission_warning: str = ""
        self.last_quote: dict[str, Any] | None = None
        self.last_shot: dict[str, Any] | None = None
        self.shot_collision: str | None = None  # reason when the panel pose (Single Shot) would collide
        self.tomo_collision: str | None = None  # reason when the Tomo Scan would collide
        self.quote_count = 0  # number of /quote round trips (debounce diagnostics)
        self.tomo_running = False  # Tomo Scan in flight: its button reads "Cancel"
        self._tomo_call: _Call | None = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._calls: list[_Call] = []
        self._quote_timer = QTimer(self)
        self._quote_timer.setSingleShot(True)
        self._quote_timer.setInterval(QUOTE_DEBOUNCE_MS)
        self._quote_timer.timeout.connect(self._refresh_quote)
        self._acq_timer = QTimer(self)
        self._acq_timer.setInterval(50)
        self._acq_timer.timeout.connect(self._tick_acq_progress)
        self._acq_t0 = 0.0
        self._acq_label = ""
        self._acq_est_s = 0.5
        self._history_scan_id: str = ""
        self._history_n_frames: int = 1
        self.setWindowTitle(WINDOW_TITLE)
        self._build()
        self.refresh_status(load_transmission=True)

    # ------------------------------------------------------------------ UI
    def _stage_row(self, axis: str, spin: QDoubleSpinBox) -> QWidget:
        row = QWidget()
        lay = QVBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        top = QHBoxLayout()
        minus = _button("−", f"Stage {axis} -")
        plus = _button("+", f"Stage {axis} +")
        for b in (minus, plus):
            b.setFixedWidth(44)
        minus.clicked.connect(lambda: self.jog(axis, -1))
        plus.clicked.connect(lambda: self.jog(axis, +1))
        top.addWidget(minus)
        top.addWidget(spin, 1)
        top.addWidget(plus)
        lay.addLayout(top)
        sl = WheelSafeSlider(Qt.Orientation.Horizontal)
        lo, hi = spin.minimum(), spin.maximum()
        sl.setRange(int(round(lo * SLIDER_SCALE)), int(round(hi * SLIDER_SCALE)))
        sl.setValue(int(round(spin.value() * SLIDER_SCALE)))
        _named(sl, f"Stage {axis} slider")
        sl.valueChanged.connect(lambda v, s=spin: self._slider_moved(s, v))
        spin.valueChanged.connect(lambda v, s=sl: self._sync_slider(s, v))
        lay.addWidget(sl)
        self.stage_sliders[axis] = sl
        self.jog_buttons[axis] = (minus, plus)
        return row

    def _build(self) -> None:
        self.stage_sliders: dict[str, QSlider] = {}
        self.jog_buttons: dict[str, tuple[QPushButton, QPushButton]] = {}
        self.stage_x = _spin(-10.0, 10.0, 0.0, 0.01, 3)
        self.stage_y = _spin(-10.0, 10.0, 0.0, 0.01, 3)
        self.stage_z = _spin(-10.0, 10.0, 0.0, 0.01, 3)
        self.sod = _spin(35.0, 160.0, 35.0, 0.5, 3)
        self.odd = _spin(35.0, 165.0, 35.0, 0.5, 3)
        self.angle = _spin(-360.0, 360.0, 0.0, 1.0, 2)
        self.start_deg = _spin(-720.0, 720.0, 0.0, 1.0, 1)
        self.end_deg = _spin(-720.0, 720.0, 360.0, 1.0, 1)
        self.n_proj = WheelSafeSpinBox()
        self.n_proj.setRange(2, 720)
        self.n_proj.setValue(18)
        self.n_proj.setKeyboardTracking(False)
        self.n_proj.setMinimumHeight(32)
        self.kvp = _spin(60.0, 150.0, 115.0, 5.0, 1)
        self.time_s = _spin(0.05, 10.0, 1.0, 0.05, 2)
        self.active_stage = [self.stage_x.value(), self.stage_y.value(), self.stage_z.value()]
        self.active_angle = self.angle.value()
        self.active_sod = self.sod.value()
        self.active_odd = self.odd.value()
        self.active_kvp = self.kvp.value()
        self.active_time_s = self.time_s.value()
        for name, w in (
            ("Stage X (mm)", self.stage_x),
            ("Stage Y (mm)", self.stage_y),
            ("Stage Z (mm)", self.stage_z),
            (R1_LABEL, self.sod),
            (R2_LABEL, self.odd),
            ("Angle θ (°)", self.angle),
            ("Start (°)", self.start_deg),
            ("End (°)", self.end_deg),
            ("Projections", self.n_proj),
            ("kVp", self.kvp),
            ("Time (s)", self.time_s),
        ):
            _named(w, name)

        # --- Stage
        g_stage = QGroupBox("Stage")
        g_stage.setObjectName("Stage")
        f = _form(g_stage)
        self.jog_step = _named(WheelSafeComboBox(), "Step")
        for s in JOG_STEPS_MM:
            self.jog_step.addItem(f"{s:g} mm", s)
        self.jog_step.setCurrentIndex(JOG_STEPS_MM.index(0.1))
        self.jog_step.setMinimumHeight(32)
        f.addRow("Step", self.jog_step)
        f.addRow("Stage X (mm)", self._stage_row("X", self.stage_x))
        f.addRow("Stage Y (mm)", self._stage_row("Y", self.stage_y))
        f.addRow("Stage Z (mm)", self._stage_row("Z", self.stage_z))
        f.addRow("Angle θ (°)", self.angle)
        self.set_stage_btn = _button("Set Stage Position")
        self.set_stage_btn.clicked.connect(self.on_set_stage)
        f.addRow(self.set_stage_btn)

        # --- Source & Detector
        g_optics = QGroupBox("Source && Detector")
        g_optics.setObjectName("Source & Detector")
        f = _form(g_optics)
        f.addRow(R1_LABEL, self._stage_row("SOD", self.sod))
        f.addRow(R2_LABEL, self._stage_row("ODD", self.odd))
        self.set_optics_btn = _button("Set S/D Position")
        self.set_optics_btn.clicked.connect(self.on_set_optics)
        f.addRow(self.set_optics_btn)
        self.interlock_label = _named(QLabel(INTERLOCK_TEXT), "Interlock")
        self.interlock_label.setWordWrap(True)
        self.interlock_label.setStyleSheet("color: #d33; font-weight: bold;")
        self.interlock_label.setVisible(False)
        f.addRow(self.interlock_label)

        # --- X-ray Source
        g_src = QGroupBox("X-ray Source")
        g_src.setObjectName("X-ray Source")
        f = _form(g_src)
        f.addRow("kVp", self.kvp)
        f.addRow("Time (s)", self.time_s)
        self.set_source_btn = _button("Set Source")
        self.set_source_btn.clicked.connect(self.on_set_source)
        f.addRow(self.set_source_btn)

        # --- Acquisition (Tomography + Single Shot)
        g_acq = QGroupBox("Acquisition")
        g_acq.setObjectName("Acquisition")
        f = _form(g_acq)
        self.circ_radio = QRadioButton(CIRCULAR_TEXT)
        self.traj_radio = QRadioButton(TRAJECTORY_TEXT)
        for r in (self.circ_radio, self.traj_radio):
            _named(r, r.text())
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.circ_radio)
        self.mode_group.addButton(self.traj_radio)
        self.circ_radio.setChecked(True)
        self.traj_radio.setEnabled(False)  # until a trajectory is loaded
        f.addRow(self.circ_radio)
        f.addRow("Start (°)", self.start_deg)
        f.addRow("End (°)", self.end_deg)
        f.addRow("Projections", self.n_proj)
        f.addRow(self.traj_radio)
        tb = QHBoxLayout()
        self.load_traj_btn = _button("Load Trajectory JSON...")
        self.clear_traj_btn = _button("Clear", "Clear Trajectory")
        tb.addWidget(self.load_traj_btn, 3)
        tb.addWidget(self.clear_traj_btn, 1)
        f.addRow(tb)
        self.traj_label = _named(QLabel(""), "Trajectory")
        self.traj_label.setWordWrap(True)
        self.traj_label.setVisible(False)  # shown only while a trajectory is loaded
        f.addRow(self.traj_label)
        if not self.allow_trajectory:
            for w in (self.traj_radio, self.load_traj_btn, self.clear_traj_btn):
                w.setEnabled(False)
                w.setVisible(False)
        self.acquire_btn = _button(TOMO_TEXT)
        self.tomo_btn = self.acquire_btn
        f.addRow(self.acquire_btn)
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        f.addRow(sep)
        self.target = _named(WheelSafeComboBox(), "Target")
        for n in VIEW_NAMES:
            self.target.addItem(n)
        self.target.setMinimumHeight(32)
        f.addRow("Target", self.target)
        self.shot_btn = _button(SHOT_TEXT)
        f.addRow(self.shot_btn)
        self.ref_btn = _button(REFERENCE_TEXT)
        f.addRow(self.ref_btn)
        self.acq_progress = _named(QProgressBar(), "Acquisition Progress")
        self.acq_progress.setRange(0, 100)
        self.acq_progress.setValue(0)
        self.acq_progress.setTextVisible(True)
        self.acq_progress.setVisible(False)
        f.addRow(self.acq_progress)
        self.message = _named(QLabel(""), "Message")
        self.message.setWordWrap(True)
        f.addRow(self.message)
        self.load_traj_btn.clicked.connect(self.on_load_trajectory)
        self.clear_traj_btn.clicked.connect(self.clear_trajectory)
        self.circ_radio.toggled.connect(self._on_mode_changed)

        self.shot_btn.clicked.connect(self.on_single_shot)
        self.ref_btn.clicked.connect(self.on_reference)
        self.acquire_btn.clicked.connect(self.on_acquire)
        for w in (self.stage_x, self.stage_y, self.stage_z, self.sod, self.odd, self.start_deg, self.end_deg,
                  self.n_proj):
            w.valueChanged.connect(self._update_estimates)

        panel = QWidget()
        panel.setObjectName("Controls")
        pv = QVBoxLayout(panel)
        for g in (g_stage, g_optics, g_src, g_acq):
            pv.addWidget(g)
        pv.addStretch(1)
        self.left_scroll = QScrollArea()
        self.left_scroll.setObjectName("Control Panel")
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.left_scroll.setWidget(panel)
        sb = self.left_scroll.verticalScrollBar().sizeHint().width()
        self.left_scroll.setMinimumWidth(max(360, min(480, panel.minimumSizeHint().width() + sb + 4)))
        self.left_scroll.setMaximumWidth(480)

        # Right: View A / View B over the readouts and the scan history
        self.view_a = ProjectionView(VIEW_NAMES[0])
        self.view_b = ProjectionView(VIEW_NAMES[1])
        self.views_split = QSplitter(Qt.Orientation.Horizontal)
        self.views_split.setObjectName("Views Splitter")
        self.views_split.addWidget(self.view_a)
        self.views_split.addWidget(self.view_b)

        views_wrap = QWidget()
        vw_lay = QVBoxLayout(views_wrap)
        vw_lay.setContentsMargins(0, 0, 0, 0)
        vw_lay.setSpacing(4)
        vw_lay.addWidget(self.views_split, 1)
        self.proj_bar = QWidget()
        pb_lay = QHBoxLayout(self.proj_bar)
        pb_lay.setContentsMargins(6, 2, 6, 2)
        self.proj_slider_label = _named(QLabel("Frame 1 / 1"), "Projection Frame")
        self.proj_slider = _named(WheelSafeSlider(Qt.Orientation.Horizontal), "Projection Slider")
        self.proj_slider.setRange(0, 0)
        self.proj_slider.valueChanged.connect(self._on_proj_slider_changed)
        pb_lay.addWidget(self.proj_slider_label)
        pb_lay.addWidget(self.proj_slider, 1)
        self.proj_bar.setVisible(False)
        vw_lay.addWidget(self.proj_bar)

        status = QWidget()
        rv = QVBoxLayout(status)
        self.source_label = _named(QLabel(""), "Active Source")
        self.source_label.setWordWrap(True)
        self._update_active_label()
        rv.addWidget(self.source_label)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.cursor_label = _named(QLabel("Cursor: -"), "Cursor Readout")
        self.roi_label = _named(QLabel("ROI: -"), "ROI Readout")
        for lab in (self.cursor_label, self.roi_label):
            lab.setFont(mono)
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            rv.addWidget(lab)
        for view in (self.view_a, self.view_b):
            view.cursorMoved.connect(self.cursor_label.setText)
            view.roiChanged.connect(lambda t: self.roi_label.setText(t or "ROI: -"))
        self.transmission_label = _named(QLabel("Transmission: -"), "Transmission")
        self.transmission_label.setWordWrap(True)
        rv.addWidget(self.transmission_label)
        self.budget_label = _named(QLabel("Budget: -"), "Exposure Budget")
        rv.addWidget(self.budget_label)
        rv.addWidget(QLabel("Scan History"))
        self.history = _named(QListWidget(), "Scan History")
        self.history.setMinimumHeight(54)
        self.history.setMaximumHeight(96)
        self.history.currentRowChanged.connect(self._on_history_selected)
        rv.addWidget(self.history, 1)
        self.path_label = QLabel("Output: -")
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path_label.setWordWrap(True)
        rv.addWidget(self.path_label)

        self.right_split = QSplitter(Qt.Orientation.Vertical)
        self.right_split.setObjectName("Right Splitter")
        self.right_split.addWidget(views_wrap)
        self.right_split.addWidget(status)
        self.right_split.setStretchFactor(0, 5)
        self.right_split.setStretchFactor(1, 1)
        self.right_split.setSizes([740, 200])

        self.main_split = QSplitter(Qt.Orientation.Horizontal)
        self.main_split.setObjectName("Main Splitter")
        self.main_split.addWidget(self.left_scroll)
        self.main_split.addWidget(self.right_split)
        self.main_split.setStretchFactor(0, 0)
        self.main_split.setStretchFactor(1, 1)
        for sp in (self.main_split, self.right_split, self.views_split):
            sp.setHandleWidth(8)
            sp.setChildrenCollapsible(False)
            sp.setStyleSheet(SPLITTER_STYLE)
        self.main_split.setSizes([self.left_scroll.minimumWidth(), 1600 - self.left_scroll.minimumWidth()])
        self.setCentralWidget(self.main_split)
        status.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.resize(1600, 960)
        self._refresh_quote()

    # ------------------------------------------------------------- helpers
    def _stage(self) -> list[float]:
        return list(self.active_stage)

    def _panel_stage(self) -> list[float]:
        return [self.stage_x.value(), self.stage_y.value(), self.stage_z.value()]

    def _stage_spin(self, axis: str) -> QDoubleSpinBox:
        return {"X": self.stage_x, "Y": self.stage_y, "Z": self.stage_z, "SOD": self.sod, "ODD": self.odd}[axis.upper()]

    def _distances(self) -> dict[str, float]:
        return {"sod_mm": self.active_sod, "odd_mm": self.active_odd}

    def _panel_distances(self) -> dict[str, float]:
        return {"sod_mm": self.sod.value(), "odd_mm": self.odd.value()}

    def _update_active_label(self) -> None:
        self.source_label.setText(
            f"Active: {self.active_kvp:.1f} kV, {self.active_time_s:.2f} s | "
            f"Stage ({self.active_stage[0]:.2f}, {self.active_stage[1]:.2f}, {self.active_stage[2]:.2f}) mm, "
            f"θ={self.active_angle:.1f}° | SOD {self.active_sod:.1f}, ODD {self.active_odd:.1f} mm"
        )

    def on_set_stage(self) -> None:
        self.active_stage = self._panel_stage()
        self.active_angle = float(self.angle.value())
        self._update_active_label()
        self._refresh_quote()

    def on_set_optics(self) -> None:
        self.active_sod = float(self.sod.value())
        self.active_odd = float(self.odd.value())
        self._update_active_label()
        self._refresh_quote()

    def on_set_source(self) -> None:
        self.active_kvp = float(self.kvp.value())
        self.active_time_s = float(self.time_s.value())
        self._update_active_label()
        self._refresh_quote()

    def view(self, name: str) -> ProjectionView:
        return self.view_a if name == VIEW_NAMES[0] else self.view_b

    def _scan_path(self, scan_id: str, server_path: str) -> str:
        return os.path.join(self.public_dir, scan_id) if self.public_dir else server_path

    def _use_trajectory(self) -> bool:
        return self.trajectory is not None and self.traj_radio.isChecked()

    def _acquire_kwargs(self, *, use_panel: bool = False) -> dict[str, Any]:
        st = self._panel_stage() if use_panel else self._stage()
        dist = self._panel_distances() if use_panel else self._distances()
        kw: dict[str, Any] = dict(stage_mm=st, **dist, kvp=self.active_kvp, time_s=self.active_time_s)
        if self._use_trajectory():
            kw["trajectory"] = [dict(f) for f in self.trajectory]
        else:
            kw.update(start_deg=self.start_deg.value(), end_deg=self.end_deg.value(), n_projections=self.n_proj.value())
        return kw

    def _shot_kwargs(self, *, use_panel: bool = False) -> dict[str, Any]:
        st = self._panel_stage() if use_panel else self._stage()
        dist = self._panel_distances() if use_panel else self._distances()
        ang = self.angle.value() if use_panel else self.active_angle
        return dict(angle_deg=ang, stage_mm=st, **dist, kvp=self.active_kvp, time_s=self.active_time_s)

    def _r1r2(self, p: dict[str, Any]) -> tuple[float, float]:
        """(R1, R2) of canonical request params (legacy zoom-only params use the instrument's fixed SDD)."""
        if "sod_mm" in p:
            return float(p["sod_mm"]), float(p["odd_mm"])
        sod = self.legacy_sdd_mm / float(p["zoom_m"])
        return sod, self.legacy_sdd_mm - sod

    # ------------------------------------------------------ stage jogging
    def jog_step_mm(self) -> float:
        return float(self.jog_step.currentData())

    def jog(self, axis: str, direction: int) -> None:
        s = self._stage_spin(axis)
        s.setValue(round(s.value() + direction * self.jog_step_mm(), 6))

    def _slider_moved(self, spin: QDoubleSpinBox, v: int) -> None:
        val = v / SLIDER_SCALE
        if abs(spin.value() - val) >= 0.5 / SLIDER_SCALE:  # do not snap fine values the slider cannot show
            spin.setValue(val)

    @staticmethod
    def _sync_slider(slider: QSlider, v: float) -> None:
        slider.blockSignals(True)
        slider.setValue(int(round(v * SLIDER_SCALE)))
        slider.blockSignals(False)

    # ---------------------------------------------------------- estimates
    def _update_estimates(self, *_a) -> None:
        """Debounced: a single /quote 150 ms after the last change."""
        if not hasattr(self, "interlock_label"):
            return  # still building the form
        self._quote_timer.start()  # (re)start: bursts of changes collapse into one quote

    def flush_estimates(self) -> None:
        """Run a pending debounced quote now (tests, and before decisions that need fresh numbers)."""
        self._quote_timer.stop()
        self._refresh_quote()

    def _refresh_quote(self) -> None:
        self._quote_timer.stop()
        use_traj = self._use_trajectory()
        shot_cl: dict[str, Any] | None = None
        try:
            q = self.client.quote_acquire(**self._acquire_kwargs(use_panel=True))
            self.quote_count += 1
            self.last_quote = q
            self.tomo_collision = q.get("collision_reason") if q.get("collision") else None
            shot_cl = q  # same pose as a Single Shot: the clearance does not depend on the angle
        except Exception:  # noqa: BLE001 - the scan request itself reports the error
            self.last_quote = None
            self.tomo_collision = None
        if use_traj or shot_cl is None:  # the Single Shot uses the panel pose, not the trajectory
            try:
                shot_cl = self.client.quote("single_shot", **self._shot_kwargs(use_panel=True))
                self.quote_count += 1
            except Exception:  # noqa: BLE001
                shot_cl = None
        self.shot_collision = shot_cl.get("collision_reason") if shot_cl and shot_cl.get("collision") else None
        self._show_interlock()
        self._set_controls()

    def _show_interlock(self) -> None:
        """Red interlock line only while the panel pose or the Tomo Scan would collide; hidden otherwise."""
        self.interlock_label.setVisible(bool(self.shot_collision or self.tomo_collision))

    # ---------------------------------------------------------- trajectory
    def load_trajectory(self, path: str) -> bool:
        """Load a ``trajectory.json`` for Tomo Scan; checked (and priced) by the instrument's quote."""
        try:
            frames = load_trajectory_file(path)
        except (OSError, ValueError) as e:  # json.JSONDecodeError is a ValueError
            self._show_message(f"Trajectory not loaded: {e}", error=True)
            return False
        try:
            q = self.client.quote_acquire(stage_mm=self._stage(), **self._distances(), kvp=self.kvp.value(),
                                          time_s=self.time_s.value(), trajectory=frames)
        except InstrumentError as e:
            self._show_message(f"Trajectory refused: {e.message}", error=True)
            return False
        except Exception as e:  # noqa: BLE001
            self._show_message(f"Trajectory not loaded: {e}", error=True)
            return False
        self.trajectory, self.trajectory_path = frames, path
        n = len(q["params"]["trajectory"])
        self.traj_label.setText(f"Trajectory: {os.path.basename(path)} ({n} frames)")
        self.traj_label.setVisible(True)
        self.traj_radio.setEnabled(True)
        self.traj_radio.setChecked(True)  # -> _on_mode_changed
        self.flush_estimates()
        self._show_message(f"Trajectory loaded: {n} frames")
        return True

    def clear_trajectory(self) -> None:
        self.trajectory, self.trajectory_path = None, ""
        self.traj_label.setText("")
        self.traj_label.setVisible(False)
        self.circ_radio.setChecked(True)
        self.traj_radio.setEnabled(False)
        self._apply_mode()
        self.flush_estimates()

    def _apply_mode(self) -> None:
        circ = not self._use_trajectory()
        for w in (self.n_proj, self.start_deg, self.end_deg):
            w.setEnabled(circ)

    def _on_mode_changed(self, *_a) -> None:
        self._apply_mode()
        self._update_estimates()

    def on_load_trajectory(self) -> None:
        start = self.trajectory_path or os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(self, "Load Trajectory JSON", start, "Trajectory JSON (*.json);;All files (*)")
        if path:
            self.load_trajectory(path)

    # --------------------------------------------------------------- status
    def _show_transmission(self, tr: dict[str, Any] | None, scan_id: str = "") -> None:
        if not tr or tr.get("min_transmission") is None:
            self.transmission_label.setText("Transmission: -")
            self.transmission_label.setStyleSheet("")
            self.transmission_warning = ""
            return
        tmin = float(tr["min_transmission"])
        text = f"T ({scan_id}): min {tmin:.3f}, mean {float(tr.get('mean_transmission', 0.0)):.3f} (min counts {tr.get('min_counts', '-')})"
        starved = float(tr.get("starved_pixel_fraction", 0.0))
        warn = ""  # a terse flag only: no advice on how to set up the scan
        if tmin < LOW_TRANSMISSION:
            warn = "photon starvation" if starved > 0.0 else "low transmission"
        self.transmission_warning = warn
        if warn:
            text += f" — ⚠ {warn}"
        self.transmission_label.setText(text)
        color = "#d33" if starved > 0.0 else ("#d80" if warn else "")
        self.transmission_label.setStyleSheet(f"color: {color};" if color else "")

    def _set_budget(self, remaining: float | None, total: float | None = None) -> None:
        if total is not None:
            self.total_budget = float(total)
        self.remaining = None if remaining is None else float(remaining)
        if hasattr(self, "budget_label"):
            if self.total_budget > 0 and self.remaining is not None:
                used = self.exposure_used()
                self.budget_label.setText(f"Budget: {self.remaining:.2f} / {self.total_budget:.2f} remaining (used {used:.2f})")
            else:
                self.budget_label.setText("Budget: unlimited")

    def exposure_used(self) -> float:
        if self.remaining is None or self.total_budget <= 0:
            return 0.0
        return max(0.0, self.total_budget - self.remaining)

    def _set_controls(self) -> None:
        enable = not self.busy and not self.locked
        for b in (self.set_stage_btn, self.set_optics_btn, self.set_source_btn, self.ref_btn,
                  self.load_traj_btn, self.clear_traj_btn, self.circ_radio):
            b.setEnabled(enable)
        self.traj_radio.setEnabled(enable and self.trajectory is not None)
        self.shot_btn.setEnabled(enable and not self.shot_collision)
        if self.tomo_running:  # the Tomo Scan button doubles as Cancel while its scan is in flight
            self.acquire_btn.setText(CANCEL_TEXT)
            self.acquire_btn.setAccessibleName(CANCEL_TEXT)
            self.acquire_btn.setEnabled(True)
        else:
            self.acquire_btn.setText(TOMO_TEXT)
            self.acquire_btn.setAccessibleName(TOMO_TEXT)
            self.acquire_btn.setEnabled(enable and not self.tomo_collision)
        for minus, plus in getattr(self, "jog_buttons", {}).values():
            minus.setEnabled(not self.locked)
            plus.setEnabled(not self.locked)

    def _show_message(self, text: str, error: bool = False) -> None:
        self.message.setStyleSheet("color: #d33;" if error else "")
        self.message.setText(text)
        if error:
            self.last_error = text
        self.statusBar().showMessage(text, 10000)

    def _show_preview(self, pv: dict[str, Any], target: str | None = None) -> None:
        """One-view scans go to ``target`` (default: the selected Target); others fill View A / View B."""
        geo = pv.get("geometry", {})
        views = pv.get("views", [])
        sid = pv.get("scan_id", "")
        if len(views) == 1:
            tname = target or self.target.currentText()
            if tname == VIEW_NAMES[0] and int(pv.get("n_frames", 1)) <= 1:
                self.proj_bar.setVisible(False)
            self.view(tname).set_view(views[0], geo, sid)
        elif len(views) >= 2:
            self.view_a.set_view(views[0], geo, sid)
            self.view_b.set_view(views[1], geo, sid)
        self._show_transmission(pv.get("transmission"), sid)

    def _history_text(self, s: dict[str, Any]) -> str:
        pr = s.get("params", {})
        st = ", ".join(f"{v:+.3f}" for v in pr.get("stage_mm", []))
        tube = f"  {pr.get('kvp')} kV × {pr.get('time_s')} s"
        if "trajectory" in pr:
            tr = pr["trajectory"]
            r1s = [self._r1r2(f)[0] for f in tr]
            return (f"{s['scan_id']}  {s['kind']}  trajectory {len(tr)} frames  R1={min(r1s):.2f}..{max(r1s):.2f} mm  "
                    f"cost {s['cost']:.2f}")
        try:
            r1, r2 = self._r1r2(pr)
            geo = f"R1={r1:.2f} R2={r2:.2f} mm"
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            geo = ""
        extra = ""
        if s["kind"] in ("acquire", "coarse"):
            extra = f"  {pr.get('n_projections')}×[{pr.get('start_deg')}, {pr.get('end_deg')})°"
        elif s["kind"] == "single_shot":
            extra = f"  θ={pr.get('angle_deg')}°"
        elif s["kind"] == "reference":
            extra = "  open-beam"
        return f"{s['scan_id']}  {s['kind']}  {geo}  stage=({st}){extra}{tube}  cost {s['cost']:.2f}"

    def _apply_status(self, st: dict[str, Any]) -> None:
        self.legacy_sdd_mm = float((st.get("clearance") or {}).get("sdd_mm", self.legacy_sdd_mm))
        self._set_budget(st.get("remaining_budget"), st.get("total_budget"))
        self.locked = bool(st.get("locked"))
        self._scans = st.get("scans", [])
        self.history.blockSignals(True)
        self.history.clear()
        for s in self._scans:
            self.history.addItem(self._history_text(s))
        self.history.blockSignals(False)
        if self._scans:
            last = self._scans[-1]
            self.path_label.setText(f"Output: {self._scan_path(last['scan_id'], last['path'])}")
        if self.locked:
            self._show_message("Acquisition locked.")
        self._set_controls()

    def refresh_status(self, load_transmission: bool = False) -> None:
        try:
            st = self.client.status()
        except Exception as e:  # noqa: BLE001
            self._show_message(f"Instrument unreachable: {e}", error=True)
            self._set_controls()
            return
        self._apply_status(st)
        if load_transmission and st.get("scans"):
            sid = st["scans"][-1]["scan_id"]
            try:
                self._show_transmission(self.client.preview(sid).get("transmission"), sid)
            except Exception as e:  # noqa: BLE001
                self._show_message(f"Status of {sid} unavailable: {e}", error=True)

    def _on_history_selected(self, row: int) -> None:
        if self.busy or row < 0 or row >= len(getattr(self, "_scans", [])):
            return
        s = self._scans[row]
        sid = s["scan_id"]
        self.path_label.setText(f"Output: {self._scan_path(sid, s['path'])}")
        try:
            if s["kind"] in ("acquire", "coarse"):
                pv = self.client.preview(sid, raw=True, frame_index=0)
                n_frames = int(pv.get("n_frames", len(pv.get("views", [])) or 1))
                self._history_scan_id = sid
                self._history_n_frames = n_frames
                self.proj_slider.blockSignals(True)
                self.proj_slider.setRange(0, max(0, n_frames - 1))
                self.proj_slider.setValue(0)
                self.proj_slider.blockSignals(False)
                ang = pv["views"][0]["angle_deg"] if pv.get("views") else 0.0
                self.proj_slider_label.setText(f"Frame 1 / {n_frames} · θ = {ang:g}°")
                self.proj_bar.setVisible(n_frames > 1)
                self._show_preview(pv, target=VIEW_NAMES[0])
            else:
                self._history_scan_id = ""
                self._history_n_frames = 1
                self.proj_bar.setVisible(False)
                pv = self.client.preview(sid, raw=True)
                self._show_preview(pv, target=self.target.currentText())
        except Exception as e:  # noqa: BLE001
            self._show_message(f"Preview failed: {e}", error=True)

    def _on_proj_slider_changed(self, idx: int) -> None:
        if not self._history_scan_id:
            return
        try:
            pv = self.client.preview(self._history_scan_id, raw=True, frame_index=idx)
            ang = pv["views"][0]["angle_deg"] if pv.get("views") else 0.0
            self.proj_slider_label.setText(f"Frame {idx + 1} / {self._history_n_frames} · θ = {ang:g}°")
            self._show_preview(pv, target=VIEW_NAMES[0])
        except Exception as e:  # noqa: BLE001
            self._show_message(f"Preview failed: {e}", error=True)

    def _start_acq_progress(self, label: str, est_s: float) -> None:
        self._acq_t0 = time.monotonic()
        self._acq_label = label
        self._acq_est_s = max(0.15, est_s)
        self.acq_progress.setRange(0, 100)
        self.acq_progress.setValue(5)
        self.acq_progress.setVisible(True)
        self._acq_timer.start()

    def _tick_acq_progress(self) -> None:
        elapsed = time.monotonic() - self._acq_t0
        pct = min(95, int(100 * (1.0 - math.exp(-2.2 * elapsed / self._acq_est_s))))
        self.acq_progress.setValue(max(5, pct))
        self._show_message(f"{self._acq_label} … ({elapsed:.1f} s)")

    def _stop_acq_progress(self) -> None:
        self._acq_timer.stop()
        self.acq_progress.setValue(0)
        self.acq_progress.setVisible(False)

    # --------------------------------------------------------------- calls
    def _run(self, label: str, fn: Callable[[], Any], on_done: Callable[[Any], None],
             min_ui_ms: int = 0) -> _Call | None:
        if self.busy or self.locked:
            return None
        self.busy = True
        self._set_controls()
        self._show_message(f"{label} …")
        self._start_acq_progress(label, max(0.25, min_ui_ms / 1000.0))
        t_start = time.monotonic()
        call = _Call(fn)
        self._calls.append(call)

        def finish_done(out):
            if call.cancelled:
                self.refresh_status()
                return
            self._stop_acq_progress()
            self.busy = False
            try:
                on_done(out)
            finally:
                self._set_controls()

        def done(out):
            self._calls.remove(call)
            if call.cancelled:  # result ignored; the instrument has charged it, so resync the history / usage
                self.refresh_status()
                return
            rem_ms = int(min_ui_ms - (time.monotonic() - t_start) * 1000) if min_ui_ms > 0 else 0
            if rem_ms > 0 and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
                QTimer.singleShot(rem_ms, lambda: finish_done(out))
            else:
                finish_done(out)

        def failed(e):
            self._calls.remove(call)
            if call.cancelled:
                self.refresh_status()
                return
            self._stop_acq_progress()
            self.busy = False
            msg = f"{label} refused: {e.message}" if isinstance(e, InstrumentError) else f"{label} failed: {e}"
            self._show_message(msg, error=True)
            self.refresh_status()

        call.signals.done.connect(done, Qt.ConnectionType.QueuedConnection)
        call.signals.failed.connect(failed, Qt.ConnectionType.QueuedConnection)
        self._pool.start(call)
        return call

    def _finish_scan(self, r: dict[str, Any]) -> None:
        self._set_budget(r["remaining_budget"])
        self.refresh_status()
        self.path_label.setText(f"Output: {self._scan_path(r['scan_id'], r['path'])}")
        tr = (r.get("meta") or {}).get("transmission")
        if tr:
            self._show_transmission(tr, r["scan_id"])
        self._show_message(f"{r['scan_id']} ready")

    def on_single_shot(self) -> None:
        rid = new_request_id("shot")
        kw = self._shot_kwargs()
        target = self.target.currentText()

        def fn():
            r = self.client.single_shot(request_id=rid, **kw)
            return r, self.client.preview(r["scan_id"], raw=True)

        def done(out):
            r, pv = out
            self.last_shot = r
            self._show_preview(pv, target)
            self._finish_scan(r)

        self._run(SHOT_TEXT, fn, done, min_ui_ms=350)

    def on_reference(self) -> None:
        rid = new_request_id("ref")
        kw = dict(**self._distances(), kvp=self.active_kvp, time_s=self.active_time_s)
        target = self.target.currentText()

        def fn():
            r = self.client.reference(request_id=rid, **kw)
            return r, self.client.preview(r["scan_id"], raw=True)

        def done(out):
            r, pv = out
            self.last_shot = r
            self._show_preview(pv, target)
            self._finish_scan(r)

        self._run(REFERENCE_TEXT, fn, done, min_ui_ms=350)

    def on_acquire(self) -> None:
        if self.tomo_running:
            self.cancel_tomo()
            return
        rid = new_request_id("acq")
        kw = self._acquire_kwargs()
        label = f"{TOMO_TEXT} (trajectory, {len(kw['trajectory'])} frames)" if "trajectory" in kw else TOMO_TEXT

        def done(r):
            self.tomo_running, self._tomo_call = False, None
            self._finish_scan(r)

        self.tomo_running = True
        call = self._run(label, lambda: self.client.acquire(request_id=rid, **kw), done, min_ui_ms=700)
        if call is None:
            self.tomo_running = False
            self._set_controls()
            return
        self._tomo_call = call
        call.signals.failed.connect(self._tomo_ended, Qt.ConnectionType.QueuedConnection)
        self._set_controls()

    def _tomo_ended(self, *_a) -> None:
        if self._tomo_call is not None and not self._tomo_call.cancelled:
            self.tomo_running, self._tomo_call = False, None
            self._set_controls()

    def cancel_tomo(self) -> None:
        """Stop waiting for the in-flight Tomo Scan: its result is ignored and the controls come back."""
        call = self._tomo_call
        if not self.tomo_running or call is None:
            return
        call.cancelled = True
        self.tomo_running, self._tomo_call = False, None
        self._stop_acq_progress()
        self.busy = False
        self._show_message(f"{TOMO_TEXT} cancelled")
        self._set_controls()

    def on_lock(self) -> None:
        if self.busy or self.locked:
            return
        if self.confirm_lock:
            ans = QMessageBox.question(self, LOCK_TEXT, "Finish and lock acquisition? No further exposures will be "
                                                        "possible; existing scans stay readable.")
            if ans != QMessageBox.StandardButton.Yes:
                return
        rid = new_request_id("lock")

        def done(r):
            self.locked = True
            self._set_budget(r.get("remaining_budget", self.remaining))
            self._show_message("Acquisition locked.")

        self._run(LOCK_TEXT, lambda: self.client.lock(request_id=rid), done)

    def all_buttons(self) -> list[QAbstractButton]:
        return self.findChildren(QAbstractButton)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vzctsim.console_gui", description="VZCT CT scan console")
    ap.add_argument("--url", default=os.environ.get("VZCT_URL", DEFAULT_URL),
                    help="instrument URL: http://127.0.0.1:<port> or unix:///run/ctsim/ctsim.sock")
    ap.add_argument("--public-dir", default=os.environ.get("VZCT_PUBLIC_DIR"), help="where scans appear (for display)")
    ap.add_argument("--no-confirm", action="store_true", help="do not ask before Finish Acquisition (Lock)")
    ap.add_argument("--no-trajectory", action="store_true", help="disable Load Trajectory JSON (circular GUI mode only)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--maximized", action="store_true", help="open maximized (keeps the desktop top bar visible)")
    mode.add_argument("--fullscreen", action="store_true")
    args, qt_args = ap.parse_known_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("vzct-console")
    win = ConsoleWindow(InstrumentClient(args.url), args.public_dir, confirm_lock=not args.no_confirm,
                        allow_trajectory=not args.no_trajectory)
    if args.fullscreen:
        win.showFullScreen()
    elif args.maximized:
        win.showMaximized()
    else:
        win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
