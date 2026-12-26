"""Always-on-top minimal translucent floating subtitle overlay."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from voxflow.models import AppState
from voxflow.ui.theme import STATE_COLORS


class SubtitleOverlay(QWidget):
    """Frameless draggable translucent subtitle bar hovering over games/videos."""

    toggle_requested = Signal()
    mute_requested = Signal()
    close_requested = Signal()
    geometry_changed = Signal(int, int, int, int)

    def __init__(self, opacity: float = 0.88, show_source: bool = True, font_size: int = 16) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(360, 88)
        self.resize(680, 126)

        self._opacity = max(0.35, min(1.0, opacity))
        self._show_source = show_source
        self._font_size = font_size
        self._drag_pos: QPoint | None = None
        self._accent = QColor(STATE_COLORS["idle"])

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 14, 12)
        root.setSpacing(4)

        # Compact header controls
        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_status = QLabel("VoxFlow UA · Очікування", self)
        self.lbl_status.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        hdr.addWidget(self.lbl_status)
        hdr.addStretch(1)

        btn_style = (
            "QPushButton { background: rgba(255,255,255,0.08); border: none; border-radius: 6px; "
            "color: #E2E8F0; font-size: 11px; padding: 3px 8px; }"
            "QPushButton:hover { background: rgba(255,255,255,0.18); }"
        )
        self.btn_toggle = QPushButton("▶", self)
        self.btn_toggle.setToolTip("Старт / Стоп")
        self.btn_toggle.setStyleSheet(btn_style)
        self.btn_toggle.clicked.connect(self.toggle_requested.emit)

        self.btn_mute = QPushButton("🔊", self)
        self.btn_mute.setToolTip("Вимкнути / увімкнути озвучення")
        self.btn_mute.setStyleSheet(btn_style)
        self.btn_mute.clicked.connect(self.mute_requested.emit)

        self.btn_close = QPushButton("✕", self)
        self.btn_close.setToolTip("Сховати оверлей")
        self.btn_close.setStyleSheet(btn_style)
        self.btn_close.clicked.connect(self.close_requested.emit)

        hdr.addWidget(self.btn_toggle)
        hdr.addWidget(self.btn_mute)
        hdr.addWidget(self.btn_close)
        root.addLayout(hdr)

        self.lbl_source = QLabel("", self)
        self.lbl_source.setWordWrap(True)
        self.lbl_source.setStyleSheet("color: rgba(203,213,225,0.85); font-size: 12px;")
        self.lbl_source.setVisible(show_source)
        root.addWidget(self.lbl_source)

        self.lbl_target = QLabel("Очікування англійського мовлення…", self)
        self.lbl_target.setWordWrap(True)
        self._apply_font_size(font_size)
        root.addWidget(self.lbl_target, 1)

    def _apply_font_size(self, size: int) -> None:
        self._font_size = max(12, min(32, int(size)))
        self.lbl_target.setStyleSheet(
            f"color: #FFFFFF; font-size: {self._font_size}px; font-weight: 600;"
        )

    def configure(self, opacity: float, show_source: bool, font_size: int) -> None:
        self._opacity = max(0.35, min(1.0, opacity))
        self._show_source = show_source
        self.lbl_source.setVisible(show_source)
        self._apply_font_size(font_size)
        self.update()

    def set_state(self, state: AppState, running: bool) -> None:
        self._accent = QColor(STATE_COLORS.get(state.value, "#64748B"))
        self.lbl_status.setText(f"VoxFlow UA · {state.label_uk}")
        self.btn_toggle.setText("⏹" if running else "▶")
        self.update()

    def set_muted(self, muted: bool) -> None:
        self.btn_mute.setText("🔇" if muted else "🔊")

    def set_partial_source(self, text: str) -> None:
        self.lbl_source.setText(text)

    def set_translation(self, source_text: str, target_text: str) -> None:
        self.lbl_source.setText(source_text)
        self.lbl_target.setText(target_text)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg = QColor(11, 13, 18, int(255 * self._opacity))
        border = QColor(self._accent)
        border.setAlpha(120)
        p.setBrush(bg)
        p.setPen(border)
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 14, 14)
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None:
            self._drag_pos = None
            g = self.geometry()
            self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())
            event.accept()
