from __future__ import annotations

import array
import math
import wave
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from .theme import MODALITY_COLORS, MODALITY_LABELS, MODALITY_SHAPES, MONO_FONT_FAMILY


def draw_marker_shape(
    painter: QtGui.QPainter,
    shape: str,
    cx: float,
    cy: float,
    r: float = 4.8,
    color: QtGui.QColor | None = None,
) -> None:
    """Draw a distinct geometric marker shape for each modality (color + shape dual encoding)."""
    if color is not None:
        painter.setPen(QtGui.QPen(color, 1.5))
        brush_col = QtGui.QColor(color)
        brush_col.setAlpha(215)
        painter.setBrush(QtGui.QBrush(brush_col))

    if shape == "circle":
        painter.drawEllipse(QtCore.QPointF(cx, cy), r, r)
    elif shape == "diamond":
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(cx, cy - r * 1.25),
                QtCore.QPointF(cx + r * 1.15, cy),
                QtCore.QPointF(cx, cy + r * 1.25),
                QtCore.QPointF(cx - r * 1.15, cy),
            ]
        )
        painter.drawPolygon(poly)
    elif shape == "triangle":
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(cx, cy - r * 1.25),
                QtCore.QPointF(cx + r * 1.15, cy + r * 0.95),
                QtCore.QPointF(cx - r * 1.15, cy + r * 0.95),
            ]
        )
        painter.drawPolygon(poly)
    elif shape == "square":
        painter.drawRect(QtCore.QRectF(cx - r * 0.9, cy - r * 0.9, r * 1.8, r * 1.8))
    elif shape == "cross":
        pen = painter.pen()
        pen.setWidthF(2.2)
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(cx - r, cy), QtCore.QPointF(cx + r, cy))
        painter.drawLine(QtCore.QPointF(cx, cy - r), QtCore.QPointF(cx, cy + r))
    elif shape == "hex":
        pts = [
            QtCore.QPointF(cx + r * 1.15 * math.cos(math.pi / 3 * k), cy + r * 1.15 * math.sin(math.pi / 3 * k))
            for k in range(6)
        ]
        painter.drawPolygon(QtGui.QPolygonF(pts))
    else:  # star
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * (math.pi / 5)
            rad = r * 1.35 if k % 2 == 0 else r * 0.55
            pts.append(QtCore.QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        painter.drawPolygon(QtGui.QPolygonF(pts))


class RingGaugeWidget(QtWidgets.QWidget):
    """Anti-aliased 270-degree circular gauge for hardware & status KPIs."""

    def __init__(self, accent: str = "#22C55E", parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._pct: float = 0.0
        self._text: str = "0%"
        self._accent = QtGui.QColor(accent)
        self.setFixedSize(68, 68)

    def set_value(self, pct: float, text: str | None = None, accent: str | None = None) -> None:
        self._pct = max(0.0, min(100.0, float(pct)))
        self._text = text if text is not None else f"{self._pct:.0f}%"
        if accent:
            self._accent = QtGui.QColor(accent)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(7.0, 7.0, self.width() - 14.0, self.height() - 14.0)

        track_pen = QtGui.QPen(QtGui.QColor("#1E293B"), 6.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        p.setPen(track_pen)
        p.drawArc(r, 225 * 16, -270 * 16)

        if self._pct > 0.5:
            grad = QtGui.QConicalGradient(r.center(), 225)
            grad.setColorAt(0.0, self._accent)
            grad.setColorAt(1.0, QtGui.QColor("#38BDF8"))
            fg_pen = QtGui.QPen(QtGui.QBrush(grad), 6.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
            p.setPen(fg_pen)
            p.drawArc(r, 225 * 16, int(-270.0 * (self._pct / 100.0) * 16))

        p.setPen(QtGui.QColor("#F8FAFC"))
        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 9, QtGui.QFont.Bold))
        p.drawText(self.rect(), QtCore.Qt.AlignCenter, self._text)


class WaveformWidget(QtWidgets.QWidget):
    """Symmetric gradient audio waveform preview widget for TTS audition & dataset samples."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(72)
        self._peaks: list[float] = []
        self._label: str = "点击「生成并试听」或双击下方样本，在此实时显示音频波形"
        self._progress: float = 1.0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._duration_ms: float = 0.0
        self._elapsed_ms: float = 0.0

    def load_wav(self, wav_path: str | Path, label: str = "") -> None:
        p = Path(wav_path)
        peaks: list[float] = []
        dur_sec = 0.0
        try:
            with wave.open(str(p), "rb") as wf:
                n_frames = wf.getnframes()
                rate = max(1, wf.getframerate())
                ch = max(1, wf.getnchannels())
                sw = wf.getsampwidth()
                dur_sec = n_frames / float(rate)
                raw = wf.readframes(n_frames)
            if sw == 2 and raw:
                samples = array.array("h")
                samples.frombytes(raw)
                if ch > 1:
                    samples = samples[::ch]
                n_bars = 140
                step = max(1, len(samples) // n_bars)
                for i in range(0, len(samples), step):
                    chunk = samples[i : i + step]
                    if chunk:
                        pk = max(abs(min(chunk)), abs(max(chunk))) / 32768.0
                        peaks.append(min(1.0, max(0.04, pk)))
                peaks = peaks[:n_bars]
        except Exception:
            peaks = []

        self._peaks = peaks or [0.15 + 0.55 * abs(math.sin(i * 0.25)) for i in range(100)]
        self._label = label or f"{p.name} ({dur_sec:.2f}s)"
        self._duration_ms = max(400.0, dur_sec * 1000.0)
        self._elapsed_ms = 0.0
        self._progress = 0.0
        self._timer.start()
        self.update()

    def _tick(self) -> None:
        self._elapsed_ms += 40.0
        self._progress = min(1.0, self._elapsed_ms / max(1.0, self._duration_ms))
        if self._progress >= 1.0:
            self._timer.stop()
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QtGui.QPen(QtGui.QColor("#1E293B"), 1))
        p.setBrush(QtGui.QColor("#090E1A"))
        p.drawRoundedRect(rect, 8, 8)

        if not self._peaks:
            p.setPen(QtGui.QColor("#64748B"))
            p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 8))
            p.drawText(rect, QtCore.Qt.AlignCenter, self._label)
            return

        pad_x = 12.0
        w = max(20.0, rect.width() - pad_x * 2)
        mid_y = rect.center().y() + 5.0
        max_h = (rect.height() - 22.0) * 0.45
        n = len(self._peaks)
        slot = w / n
        bw = max(2.0, slot * 0.62)

        grad = QtGui.QLinearGradient(rect.left(), 0, rect.right(), 0)
        grad.setColorAt(0.0, QtGui.QColor("#22C55E"))
        grad.setColorAt(1.0, QtGui.QColor("#38BDF8"))

        p.setPen(QtCore.Qt.NoPen)
        for i, pk in enumerate(self._peaks):
            x = rect.left() + pad_x + i * slot
            h = max(2.5, pk * max_h)
            frac = i / max(1, n - 1)
            if frac <= self._progress:
                p.setBrush(grad)
            else:
                p.setBrush(QtGui.QColor("#26344E"))
            p.drawRoundedRect(QtCore.QRectF(x, mid_y - h, bw, h * 2.0), bw * 0.45, bw * 0.45)

        p.setPen(QtGui.QColor("#94A3B8"))
        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 7.5))
        p.drawText(QtCore.QRectF(rect.left() + 10, rect.top() + 3, rect.width() - 20, 14), QtCore.Qt.AlignLeft, self._label)


class LatentScatterWidget(QtWidgets.QWidget):
    """Interactive 2D latent scatter plot with zoom, pan, centroid halo badges, and hover tooltips."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(440, 330)
        self.setMouseTracking(True)
        self._points: list[dict[str, Any]] = []
        self._hidden: set[str] = set()
        self._explained_var: list[float] = [0.0, 0.0]
        self._zoom: float = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self._dragging = False
        self._last_pos = QtCore.QPointF()
        self._screen_pts: list[tuple[float, float, dict[str, Any]]] = []

    def set_data(self, points: list[dict[str, Any]], explained_var: list[float], hidden: set[str]) -> None:
        self._points = points
        self._explained_var = explained_var or [0.0, 0.0]
        self._hidden = set(hidden)
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self.update()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self._zoom = max(0.5, min(8.0, self._zoom * factor))
        self.update()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        self.reset_view()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self._dragging = True
            self._last_pos = event.position()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._dragging = False

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        if self._dragging:
            diff = pos - self._last_pos
            self._pan += diff
            self._last_pos = pos
            self.update()
            return

        best_d = 12.0
        hit: dict[str, Any] | None = None
        for sx, sy, pt in self._screen_pts:
            d = math.hypot(pos.x() - sx, pos.y() - sy)
            if d < best_d:
                best_d = d
                hit = pt
        if hit is not None:
            mod = hit.get("modality", "")
            tip = (
                f"{MODALITY_LABELS.get(mod, mod)}\n"
                f"Regime: {hit.get('regime', '-')}\n"
                f"Emotion: {hit.get('emotion', '-')}\n"
                f"Coord: ({hit.get('x', 0):.3f}, {hit.get('y', 0):.3f})"
            )
            QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QtWidgets.QToolTip.hideText()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#090E1A"))
        p.drawRoundedRect(rect, 8, 8)

        pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 14
        plot = QtCore.QRectF(pad_l, pad_t, max(40, rect.width() - pad_l - pad_r), max(40, rect.height() - pad_t - pad_b))

        p.setPen(QtGui.QPen(QtGui.QColor("#1E293B"), 1))
        p.drawRoundedRect(plot, 6, 6)

        vis = [pt for pt in self._points if pt.get("modality") not in self._hidden]
        self._screen_pts = []
        if not vis:
            p.setPen(QtGui.QColor("#94A3B8"))
            p.drawText(plot, QtCore.Qt.AlignCenter, "无可见模态样本点（滚轮缩放 / 双击重置）")
            return

        xs = [float(pt["x"]) for pt in vis]
        ys = [float(pt["y"]) for pt in vis]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx_data = 0.5 * (min_x + max_x)
        cy_data = 0.5 * (min_y + max_y)
        span_x = max(1e-5, (max_x - min_x) * 1.16) / self._zoom
        span_y = max(1e-5, (max_y - min_y) * 1.16) / self._zoom

        def to_screen(x: float, y: float) -> tuple[float, float]:
            nx = (x - cx_data) / span_x + 0.5
            ny = 0.5 - (y - cy_data) / span_y
            sx = plot.left() + nx * plot.width() + self._pan.x()
            sy = plot.top() + ny * plot.height() + self._pan.y()
            return sx, sy

        p.save()
        p.setClipRect(plot)

        # Subtle radial rings & crosshair
        ox, oy = to_screen(0.0, 0.0)
        p.setPen(QtGui.QPen(QtGui.QColor("#162033"), 1))
        for rad in (65, 130, 195):
            p.drawEllipse(QtCore.QPointF(ox, oy), rad, rad)
        p.setPen(QtGui.QPen(QtGui.QColor("#26344E"), 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(plot.left(), oy), QtCore.QPointF(plot.right(), oy))
        p.drawLine(QtCore.QPointF(ox, plot.top()), QtCore.QPointF(ox, plot.bottom()))

        centroids: dict[str, list[tuple[float, float]]] = {}
        for pt in vis:
            mod = str(pt.get("modality", "motion_ctx"))
            sx, sy = to_screen(float(pt["x"]), float(pt["y"]))
            self._screen_pts.append((sx, sy, pt))
            centroids.setdefault(mod, []).append((sx, sy))
            col = QtGui.QColor(MODALITY_COLORS.get(mod, "#94A3B8"))
            draw_marker_shape(p, MODALITY_SHAPES.get(mod, "circle"), sx, sy, 4.6, col)

        # Centroid glow halo + pill label
        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 8, QtGui.QFont.Bold))
        for mod, pts_list in centroids.items():
            mx = sum(a for a, _ in pts_list) / len(pts_list)
            my = sum(b for _, b in pts_list) / len(pts_list)
            col = QtGui.QColor(MODALITY_COLORS.get(mod, "#94A3B8"))
            halo = QtGui.QColor(col)
            halo.setAlpha(42)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(halo)
            p.drawEllipse(QtCore.QPointF(mx, my), 13, 13)

            label = MODALITY_LABELS.get(mod, mod).split()[0]
            p.setPen(QtGui.QColor("#090E1A"))
            p.drawText(QtCore.QPointF(mx + 8, my - 4), label)
            p.setPen(col)
            p.drawText(QtCore.QPointF(mx + 7, my - 5), label)

        p.restore()

        p.setPen(QtGui.QColor("#94A3B8"))
        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 8))
        ev0 = self._explained_var[0] * 100.0 if len(self._explained_var) > 0 else 0.0
        ev1 = self._explained_var[1] * 100.0 if len(self._explained_var) > 1 else 0.0
        p.drawText(
            QtCore.QRectF(plot.left(), 4, plot.width(), 20),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            f"PC1 {ev0:.1f}% · PC2 {ev1:.1f}%",
        )
        p.setPen(QtGui.QColor("#64748B"))
        p.drawText(
            QtCore.QRectF(plot.left(), 4, plot.width(), 20),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            "滚轮缩放 · 拖拽平移 · 双击复位",
        )


class HeatmapWidget(QtWidgets.QWidget):
    """Annotated numeric matrix heatmap with perceptual ramps, hover highlight, and colorbar."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(440, 320)
        self.setMouseTracking(True)
        self._rows: list[str] = []
        self._cols: list[str] = []
        self._matrix: list[list[float | None]] = []
        self._extra: list[list[Any]] | None = None
        self._mode: str = "cka"  # "cka" | "cosine" | "attn"
        self._rects: list[tuple[QtCore.QRectF, int, int]] = []
        self._hovered: tuple[int, int] | None = None

    def set_data(
        self,
        row_labels: list[str],
        col_labels: list[str],
        matrix: list[list[float | None]],
        mode: str = "cka",
        extra: list[list[Any]] | None = None,
    ) -> None:
        self._rows = row_labels
        self._cols = col_labels
        self._matrix = matrix
        self._mode = mode
        self._extra = extra
        self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hovered = None
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        for r, i, j in self._rects:
            if r.contains(pos):
                if self._hovered != (i, j):
                    self._hovered = (i, j)
                    self.update()
                val = self._matrix[i][j]
                val_str = "N/A (无交集)" if val is None else (f"{val * 100:.1f}%" if self._mode == "attn" else f"{val:.4f}")
                extra_txt = ""
                if self._extra is not None and i < len(self._extra) and j < len(self._extra[i]):
                    extra_txt = f"\nOverlap N: {self._extra[i][j]}"
                tip = f"{self._rows[i]} × {self._cols[j]}\nValue: {val_str}{extra_txt}"
                QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), tip, self)
                return
        if self._hovered is not None:
            self._hovered = None
            self.update()
        QtWidgets.QToolTip.hideText()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#090E1A"))
        p.drawRoundedRect(rect, 8, 8)

        nr = len(self._rows)
        nc = len(self._cols)
        self._rects = []
        if nr == 0 or nc == 0:
            p.setPen(QtGui.QColor("#94A3B8"))
            p.drawText(rect, QtCore.Qt.AlignCenter, "暂无矩阵数据")
            return

        left, top, right, bottom = 104, 34, 24, 12
        gw = max(40.0, rect.width() - left - right)
        gh = max(40.0, rect.height() - top - bottom)
        cw = gw / nc
        ch = gh / nr

        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 8))
        p.setPen(QtGui.QColor("#94A3B8"))
        for j, cl in enumerate(self._cols):
            short = cl.split()[0] if " " in cl else cl
            if cl == "motion_ctx":
                short = "m_ctx"
            elif cl == "visual_rgb":
                short = "vis_rgb"
            p.drawText(QtCore.QRectF(left + j * cw, 6, cw, top - 8), QtCore.Qt.AlignCenter, short[:8])

        for i, rl in enumerate(self._rows):
            p.setPen(QtGui.QColor("#CBD5E1"))
            p.drawText(QtCore.QRectF(6, top + i * ch, left - 14, ch), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, rl[:13])
            for j in range(nc):
                val = self._matrix[i][j] if i < len(self._matrix) and j < len(self._matrix[i]) else None
                cell_rect = QtCore.QRectF(left + j * cw + 2.0, top + i * ch + 2.0, cw - 4.0, ch - 4.0)
                self._rects.append((cell_rect, i, j))
                if val is None:
                    bg = QtGui.QColor("#0E1525")
                    fg = QtGui.QColor("#475569")
                    txt = "N/A"
                else:
                    if self._mode == "cosine":
                        norm = max(0.0, min(1.0, (val + 1.0) * 0.5))
                        bg = QtGui.QColor(16, 185, 129, int(22 + 200 * norm))
                        txt = f"{val:.2f}"
                    elif self._mode == "attn":
                        norm = max(0.0, min(1.0, val * 2.1))
                        bg = QtGui.QColor(56, 189, 248, int(20 + 205 * norm))
                        txt = f"{val * 100:.1f}%"
                    else:
                        norm = max(0.0, min(1.0, val))
                        bg = QtGui.QColor(34, 197, 94, int(22 + 200 * norm))
                        txt = f"{val:.2f}"
                    fg = QtGui.QColor("#F8FAFC")

                is_hov = self._hovered == (i, j)
                p.setPen(QtGui.QPen(QtGui.QColor("#F8FAFC" if is_hov else "#1E293B"), 1.6 if is_hov else 1.0))
                p.setBrush(QtGui.QBrush(bg))
                p.drawRoundedRect(cell_rect, 5, 5)
                p.setPen(fg)
                p.drawText(cell_rect, QtCore.Qt.AlignCenter, txt)

        # Slim colorbar on right edge
        cb_rect = QtCore.QRectF(rect.right() - 14, top + 4, 6, gh - 8)
        cb_grad = QtGui.QLinearGradient(cb_rect.left(), cb_rect.bottom(), cb_rect.left(), cb_rect.top())
        cb_grad.setColorAt(0.0, QtGui.QColor("#0E1525"))
        cb_grad.setColorAt(1.0, QtGui.QColor("#38BDF8" if self._mode == "attn" else "#22C55E"))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(cb_grad)
        p.drawRoundedRect(cb_rect, 3, 3)


class MultiLineChartWidget(QtWidgets.QWidget):
    """Multi-series native line chart with gradient area fill, legend dots, and crosshair."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 240)
        self.setMouseTracking(True)
        self._series: list[dict[str, Any]] = []
        self._x_labels: list[str] = []
        self._y_suffix: str = ""
        self._hover_x: int | None = None

    def set_data(
        self,
        series: list[dict[str, Any]],
        x_labels: list[str] | None = None,
        y_suffix: str = "",
    ) -> None:
        self._series = series
        self._x_labels = x_labels or []
        self._y_suffix = y_suffix
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._series:
            return
        n = max((len(s.get("values", [])) for s in self._series), default=0)
        if n < 2:
            return
        left, right = 48, 34
        gw = max(20.0, self.width() - left - right)
        rel = (event.position().x() - left) / gw
        idx = max(0, min(n - 1, round(rel * (n - 1))))
        self._hover_x = idx
        xlab = self._x_labels[idx] if idx < len(self._x_labels) else str(idx)
        lines = [f"Index: {xlab}"]
        for s in self._series:
            vals = s.get("values", [])
            if idx < len(vals):
                lines.append(f"{s['name']}: {vals[idx]:.3f}{self._y_suffix}")
        QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)
        self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hover_x = None
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#090E1A"))
        p.drawRoundedRect(rect, 8, 8)

        if not self._series or all(not s.get("values") for s in self._series):
            p.setPen(QtGui.QColor("#94A3B8"))
            p.drawText(rect, QtCore.Qt.AlignCenter, "暂无曲线数据")
            return

        left, top, right, bottom = 48, 34, 34, 28
        plot = QtCore.QRectF(left, top, max(40, rect.width() - left - right), max(40, rect.height() - top - bottom))

        all_vals = [float(v) for s in self._series for v in s.get("values", [])]
        min_v = min(all_vals)
        max_v = max(all_vals)
        if abs(max_v - min_v) < 1e-6:
            max_v = min_v + 1.0
        pad_v = (max_v - min_v) * 0.08
        lo = max(0.0, min_v - pad_v) if min_v >= 0.0 else (min_v - pad_v)
        hi = max_v + pad_v

        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 8))
        for k in range(5):
            frac = k / 4.0
            y = plot.bottom() - frac * plot.height()
            p.setPen(QtGui.QPen(QtGui.QColor("#162033"), 1))
            p.drawLine(QtCore.QPointF(plot.left(), y), QtCore.QPointF(plot.right(), y))
            val = lo + frac * (hi - lo)
            p.setPen(QtGui.QColor("#64748B"))
            p.drawText(QtCore.QRectF(2, y - 8, left - 8, 16), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{val:.2f}")

        n = max(len(s.get("values", [])) for s in self._series)

        def pt_xy(i: int, v: float) -> QtCore.QPointF:
            x = plot.left() + (i / max(1, n - 1)) * plot.width()
            y = plot.bottom() - ((v - lo) / max(1e-6, hi - lo)) * plot.height()
            return QtCore.QPointF(x, y)

        if self._hover_x is not None and n > 1:
            hx = plot.left() + (self._hover_x / max(1, n - 1)) * plot.width()
            p.setPen(QtGui.QPen(QtGui.QColor("#475569"), 1, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(hx, plot.top()), QtCore.QPointF(hx, plot.bottom()))

        # Legend with colored dots
        lx = float(left)
        for s in self._series:
            col = QtGui.QColor(s.get("color", "#38BDF8"))
            name = str(s.get("name", ""))
            if lx + len(name) * 7 + 20 > rect.width() - 12:
                break
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(QtCore.QPointF(lx + 4, 15), 3.5, 3.5)
            p.setPen(QtGui.QColor("#CBD5E1"))
            p.drawText(QtCore.QPointF(lx + 11, 19), name)
            lx += max(56, len(name) * 7.2 + 20)

        show_fill = len(self._series) <= 2
        for s in self._series:
            vals = s.get("values", [])
            if not vals:
                continue
            col = QtGui.QColor(s.get("color", "#38BDF8"))
            pts = [pt_xy(i, float(v)) for i, v in enumerate(vals)]
            if show_fill and len(pts) >= 2:
                poly = QtGui.QPolygonF(pts + [QtCore.QPointF(pts[-1].x(), plot.bottom()), QtCore.QPointF(pts[0].x(), plot.bottom())])
                fill_grad = QtGui.QLinearGradient(0, plot.top(), 0, plot.bottom())
                c_top = QtGui.QColor(col)
                c_top.setAlpha(48)
                c_bot = QtGui.QColor(col)
                c_bot.setAlpha(0)
                fill_grad.setColorAt(0.0, c_top)
                fill_grad.setColorAt(1.0, c_bot)
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(fill_grad)
                p.drawPolygon(poly)

            p.setPen(QtGui.QPen(col, 2.2))
            for i in range(len(pts) - 1):
                p.drawLine(pts[i], pts[i + 1])
            if len(pts) <= 12:
                for q in pts:
                    p.setPen(QtGui.QPen(col, 2.0))
                    p.setBrush(QtGui.QColor("#090E1A"))
                    p.drawEllipse(q, 3.6, 3.6)

        p.setPen(QtGui.QColor("#94A3B8"))
        if self._x_labels:
            step = max(1, len(self._x_labels) // 6)
            for i in range(0, len(self._x_labels), step):
                x = plot.left() + (i / max(1, n - 1)) * plot.width()
                p.drawText(QtCore.QRectF(x - 28, plot.bottom() + 4, 56, 18), QtCore.Qt.AlignCenter, self._x_labels[i])


class AblationBarWidget(QtWidgets.QWidget):
    """Horizontal gradient bar chart for modality ablation sensitivity."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self._rows: list[dict[str, Any]] = []

    def set_data(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#090E1A"))
        p.drawRoundedRect(rect, 8, 8)
        if not self._rows:
            p.setPen(QtGui.QColor("#94A3B8"))
            p.drawText(rect, QtCore.Qt.AlignCenter, "暂无消融敏感度数据")
            return

        max_shift = max(0.05, max(float(r.get("pred_shift_l2", 0.0)) for r in self._rows))
        row_h = max(36.0, min(48.0, (rect.height() - 18.0) / len(self._rows)))
        p.setFont(QtGui.QFont(MONO_FONT_FAMILY, 8))

        for idx, r in enumerate(self._rows):
            y = 12.0 + idx * row_h
            mode = str(r.get("mode", ""))
            dmse = float(r.get("mse_delta", 0.0))
            shift = float(r.get("pred_shift_l2", 0.0))
            p.setPen(QtGui.QColor("#E2E8F0" if mode != "baseline" else "#94A3B8"))
            p.drawText(QtCore.QRectF(12, y, rect.width() - 24, 16), QtCore.Qt.AlignLeft, mode)
            p.setPen(QtGui.QColor("#F59E0B" if shift > 1.0 else "#94A3B8"))
            p.drawText(
                QtCore.QRectF(12, y, rect.width() - 24, 16),
                QtCore.Qt.AlignRight,
                f"ΔMSE={dmse:+.4f} · L2={shift:.3f}",
            )
            bar_bg = QtCore.QRectF(12, y + 19, rect.width() - 24, 8)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor("#162033"))
            p.drawRoundedRect(bar_bg, 4, 4)

            frac = min(1.0, max(0.0, shift / max_shift))
            bar_fg = QtCore.QRectF(12, y + 19, max(4.0, (rect.width() - 24) * frac), 8)
            if mode == "baseline":
                p.setBrush(QtGui.QColor("#475569"))
            else:
                g = QtGui.QLinearGradient(bar_fg.left(), 0, bar_fg.right(), 0)
                g.setColorAt(0.0, QtGui.QColor("#F59E0B"))
                g.setColorAt(1.0, QtGui.QColor("#FB7185"))
                p.setBrush(g)
            p.drawRoundedRect(bar_fg, 4, 4)
