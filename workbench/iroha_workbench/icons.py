from __future__ import annotations

import math

from PySide6 import QtCore, QtGui


def make_brand_logo(size: int = 34) -> QtGui.QPixmap:
    """Render an emerald-to-cyan glowing isometric prism + audio wave emblem."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)

    grad = QtGui.QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QtGui.QColor("#22C55E"))
    grad.setColorAt(1.0, QtGui.QColor("#38BDF8"))

    bg_rect = QtCore.QRectF(1.5, 1.5, size - 3.0, size - 3.0)
    p.setPen(QtGui.QPen(grad, 1.5))
    p.setBrush(QtGui.QColor("#0F172A"))
    p.drawRoundedRect(bg_rect, 9.0, 9.0)

    # Stylized audio/neural bars inside emblem
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(grad)
    bars = [0.36, 0.70, 0.92, 0.56, 0.78]
    bw = size * 0.085
    gap = size * 0.065
    start_x = (size - (len(bars) * bw + (len(bars) - 1) * gap)) * 0.5
    mid_y = size * 0.5
    max_h = size * 0.56
    for i, frac in enumerate(bars):
        bh = max_h * frac
        x = start_x + i * (bw + gap)
        p.drawRoundedRect(QtCore.QRectF(x, mid_y - bh * 0.5, bw, bh), bw * 0.5, bw * 0.5)

    p.end()
    return pix


def make_icon(name: str, color: str = "#CBD5E1", size: int = 18) -> QtGui.QIcon:
    """Render crisp vector UI icons using QPainter (no external SVG plugin needed)."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)

    col = QtGui.QColor(color)
    pen = QtGui.QPen(col, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    s = float(size)

    if name == "overview":
        m = s * 0.17
        w = s * 0.27
        g = s * 0.12
        p.drawRoundedRect(QtCore.QRectF(m, m, w, w), 2.5, 2.5)
        p.drawRoundedRect(QtCore.QRectF(m + w + g, m, w, w), 2.5, 2.5)
        p.drawRoundedRect(QtCore.QRectF(m, m + w + g, w, w), 2.5, 2.5)
        p.drawRoundedRect(QtCore.QRectF(m + w + g, m + w + g, w, w), 2.5, 2.5)
    elif name == "voice":
        p.drawRoundedRect(QtCore.QRectF(s * 0.36, s * 0.15, s * 0.28, s * 0.44), s * 0.14, s * 0.14)
        p.drawArc(QtCore.QRectF(s * 0.22, s * 0.28, s * 0.56, s * 0.44), 180 * 16, 180 * 16)
        p.drawLine(QtCore.QPointF(s * 0.5, s * 0.72), QtCore.QPointF(s * 0.5, s * 0.87))
        p.drawLine(QtCore.QPointF(s * 0.34, s * 0.87), QtCore.QPointF(s * 0.66, s * 0.87))
    elif name == "jepa":
        pts = [
            QtCore.QPointF(s * 0.10, s * 0.52),
            QtCore.QPointF(s * 0.28, s * 0.52),
            QtCore.QPointF(s * 0.40, s * 0.20),
            QtCore.QPointF(s * 0.56, s * 0.82),
            QtCore.QPointF(s * 0.70, s * 0.44),
            QtCore.QPointF(s * 0.90, s * 0.44),
        ]
        p.drawPolyline(QtGui.QPolygonF(pts))
    elif name == "probe":
        c = QtCore.QPointF(s * 0.5, s * 0.5)
        nodes = [
            QtCore.QPointF(s * 0.22, s * 0.24),
            QtCore.QPointF(s * 0.78, s * 0.24),
            QtCore.QPointF(s * 0.22, s * 0.76),
            QtCore.QPointF(s * 0.78, s * 0.76),
        ]
        for n in nodes:
            p.drawLine(c, n)
        p.setBrush(col)
        p.drawEllipse(c, s * 0.11, s * 0.11)
        for n in nodes:
            p.drawEllipse(n, s * 0.08, s * 0.08)
    elif name == "play":
        p.setBrush(col)
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(s * 0.30, s * 0.22),
                QtCore.QPointF(s * 0.78, s * 0.50),
                QtCore.QPointF(s * 0.30, s * 0.78),
            ]
        )
        p.drawPolygon(poly)
    elif name == "stop":
        p.setBrush(col)
        p.drawRoundedRect(QtCore.QRectF(s * 0.26, s * 0.26, s * 0.48, s * 0.48), 2.5, 2.5)
    elif name == "refresh":
        p.drawArc(QtCore.QRectF(s * 0.20, s * 0.20, s * 0.60, s * 0.60), 35 * 16, 285 * 16)
        p.drawPolyline(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(s * 0.64, s * 0.18),
                    QtCore.QPointF(s * 0.80, s * 0.24),
                    QtCore.QPointF(s * 0.72, s * 0.40),
                ]
            )
        )
    elif name == "plus":
        p.drawLine(QtCore.QPointF(s * 0.5, s * 0.22), QtCore.QPointF(s * 0.5, s * 0.78))
        p.drawLine(QtCore.QPointF(s * 0.22, s * 0.5), QtCore.QPointF(s * 0.78, s * 0.5))
    elif name == "trash":
        p.drawLine(QtCore.QPointF(s * 0.22, s * 0.28), QtCore.QPointF(s * 0.78, s * 0.28))
        p.drawLine(QtCore.QPointF(s * 0.38, s * 0.28), QtCore.QPointF(s * 0.42, s * 0.18))
        p.drawLine(QtCore.QPointF(s * 0.42, s * 0.18), QtCore.QPointF(s * 0.58, s * 0.18))
        p.drawLine(QtCore.QPointF(s * 0.58, s * 0.18), QtCore.QPointF(s * 0.62, s * 0.28))
        p.drawRoundedRect(QtCore.QRectF(s * 0.28, s * 0.32, s * 0.44, s * 0.50), 2.0, 2.0)
    elif name == "sparkles":
        c = QtCore.QPointF(s * 0.48, s * 0.52)
        pts = []
        for k in range(8):
            ang = k * (math.pi / 4.0)
            rad = s * 0.34 if k % 2 == 0 else s * 0.12
            pts.append(QtCore.QPointF(c.x() + rad * math.cos(ang), c.y() + rad * math.sin(ang)))
        p.setBrush(col)
        p.drawPolygon(QtGui.QPolygonF(pts))
    elif name == "check":
        p.drawPolyline(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(s * 0.22, s * 0.52),
                    QtCore.QPointF(s * 0.42, s * 0.72),
                    QtCore.QPointF(s * 0.78, s * 0.30),
                ]
            )
        )
    else:
        p.drawEllipse(QtCore.QPointF(s * 0.5, s * 0.5), s * 0.25, s * 0.25)

    p.end()
    return QtGui.QIcon(pix)
