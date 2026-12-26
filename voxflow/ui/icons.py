"""Programmatic crisp app & tray icon generator (zero external asset dependencies)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap

from voxflow.ui.theme import STATE_COLORS


def build_app_icon(state: str = "idle", size: int = 64) -> QIcon:
    """Render a sleek rounded dark badge with sound-wave bars colored by pipeline state."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Rounded gradient badge
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#182032"))
    grad.setColorAt(1.0, QColor("#0E131E"))
    p.setBrush(grad)
    accent = QColor(STATE_COLORS.get(state, "#4F8CFF"))
    p.setPen(QPen(accent if state != "idle" else QColor("#313A4E"), max(1.5, size * 0.045)))
    margin = size * 0.08
    p.drawRoundedRect(QRectF(margin, margin, size - 2 * margin, size - 2 * margin), size * 0.26, size * 0.26)

    # Minimal 5-bar waveform emblem
    heights = [0.24, 0.44, 0.58, 0.38, 0.22]
    bar_w = size * 0.075
    gap = size * 0.06
    total_w = len(heights) * bar_w + (len(heights) - 1) * gap
    start_x = (size - total_w) / 2.0
    cy = size / 2.0
    bar_color = accent if state != "idle" else QColor("#6BA0FF")
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bar_color)
    for i, h_frac in enumerate(heights):
        h = size * h_frac
        x = start_x + i * (bar_w + gap)
        p.drawRoundedRect(QRectF(x, cy - h / 2.0, bar_w, h), bar_w / 2.0, bar_w / 2.0)

    p.end()
    return QIcon(pm)
