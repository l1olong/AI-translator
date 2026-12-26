"""Reusable minimalist dark UI widgets."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from voxflow.models import AppState
from voxflow.ui.theme import PALETTE, STATE_COLORS


class StatusDot(QWidget):
    """Subtle animated pulsing status indicator dot."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self._color = QColor(STATE_COLORS["idle"])
        self._pulse = False
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)

    def set_state(self, state: AppState) -> None:
        self._color = QColor(STATE_COLORS.get(state.value, "#64748B"))
        self._pulse = state in (
            AppState.LISTENING,
            AppState.RECOGNIZING,
            AppState.TRANSLATING,
            AppState.SPEAKING,
        )
        if self._pulse:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
            self._phase = 0.0
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.14) % 6.28318
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        import math

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        if self._pulse:
            glow_alpha = int(55 + 50 * math.sin(self._phase))
            glow_r = 5.2 + 1.4 * (0.5 + 0.5 * math.sin(self._phase))
            gc = QColor(self._color)
            gc.setAlpha(glow_alpha)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(gc)
            p.drawEllipse(QRectF(cx - glow_r, cy - glow_r, glow_r * 2, glow_r * 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        r = 3.8
        p.drawEllipse(QRectF(cx - r, cy - r, r * 2, r * 2))
        p.end()


class StatusPill(QFrame):
    """Pill badge combining StatusDot and Ukrainian state label."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusPill")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 12, 5)
        lay.setSpacing(7)
        self.dot = StatusDot(self)
        self.label = QLabel(AppState.IDLE.label_uk, self)
        self.label.setStyleSheet("font-weight: 600; font-size: 12px;")
        lay.addWidget(self.dot)
        lay.addWidget(self.label)
        self.set_state(AppState.IDLE)

    def set_state(self, state: AppState, detail: str = "") -> None:
        self.dot.set_state(state)
        self.label.setText(state.label_uk)
        self.setToolTip(detail or state.label_uk)
        col = STATE_COLORS.get(state.value, "#64748B")
        self.setStyleSheet(
            f"QFrame#StatusPill {{ background-color: rgba(255,255,255,0.04); "
            f"border: 1px solid {col}55; border-radius: 14px; }}"
        )


class AudioLevelMeter(QWidget):
    """Sleek thin horizontal audio level meter proving live WASAPI loopback capture."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(8)
        self.setMinimumWidth(120)
        self._level = 0.0
        self._peak = 0.0

    def set_level(self, level: float) -> None:
        lvl = max(0.0, min(1.0, float(level)))
        self._level = self._level * 0.45 + lvl * 0.55
        if self._level >= self._peak:
            self._peak = self._level
        else:
            self._peak = max(self._level, self._peak - 0.03)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        r = h / 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1D2330"))
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

        fill_w = w * self._level
        if fill_w > 1.0:
            col = QColor(PALETTE["success"])
            if self._level > 0.85:
                col = QColor(PALETTE["danger"])
            elif self._level > 0.65:
                col = QColor(PALETTE["warning"])
            p.setBrush(col)
            p.drawRoundedRect(QRectF(0, 0, fill_w, h), r, r)

        if self._peak > 0.04:
            px = min(w - 2.0, w * self._peak)
            p.setBrush(QColor("#E2E8F0"))
            p.drawRoundedRect(QRectF(px, 0, 2.0, h), 1.0, 1.0)
        p.end()


class NoticeBanner(QFrame):
    """Dismissible status/internet/error banner."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("NoticeBanner")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 8, 8)
        lay.setSpacing(10)
        self.lbl = QLabel("", self)
        self.lbl.setWordWrap(True)
        self.lbl.setStyleSheet("font-size: 12px;")
        self.btn_close = QPushButton("✕", self)
        self.btn_close.setFixedSize(24, 24)
        self.btn_close.setStyleSheet("border: none; background: transparent; padding: 0; font-size: 12px;")
        self.btn_close.clicked.connect(self.hide)
        lay.addWidget(self.lbl, 1)
        lay.addWidget(self.btn_close)
        self.hide()

    def show_message(self, level: str, text: str) -> None:
        self.setProperty("level", level)
        self.style().unpolish(self)
        self.style().polish(self)
        self.lbl.setText(text)
        self.show()
