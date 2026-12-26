"""Modern minimalist dark design system (Windows 11 Fluent / Linear inspired)."""

from __future__ import annotations

PALETTE = {
    "bg_root": "#0B0D12",
    "bg_sidebar": "#10131A",
    "bg_card": "#141821",
    "bg_card_elevated": "#191E2A",
    "bg_input": "#0F1219",
    "border": "#232938",
    "border_strong": "#313A4E",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent": "#4F8CFF",
    "accent_hover": "#6BA0FF",
    "accent_soft": "rgba(79, 140, 255, 0.14)",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#A78BFA",
    "cyan": "#22D3EE",
}

STATE_COLORS = {
    "idle": "#64748B",
    "listening": "#22C55E",
    "recognizing": "#4F8CFF",
    "translating": "#A78BFA",
    "speaking": "#22D3EE",
    "error": "#EF4444",
}

DARK_QSS = f"""
* {{
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
    color: {PALETTE["text_primary"]};
}}

QMainWindow, QDialog {{
    background-color: {PALETTE["bg_root"]};
}}

QWidget#Sidebar {{
    background-color: {PALETTE["bg_sidebar"]};
    border-right: 1px solid {PALETTE["border"]};
}}

QWidget#TopBar {{
    background-color: {PALETTE["bg_sidebar"]};
    border-bottom: 1px solid {PALETTE["border"]};
}}

QFrame#Card {{
    background-color: {PALETTE["bg_card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 14px;
}}

QFrame#SubCard {{
    background-color: {PALETTE["bg_card_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
}}

QFrame#NoticeBanner {{
    background-color: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 10px;
}}

QFrame#NoticeBanner[level="error"] {{
    background-color: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.38);
}}

QFrame#NoticeBanner[level="info"] {{
    background-color: rgba(79, 140, 255, 0.10);
    border: 1px solid rgba(79, 140, 255, 0.30);
}}

QLabel#AppTitle {{
    font-size: 17px;
    font-weight: 700;
    color: {PALETTE["text_primary"]};
    letter-spacing: -0.2px;
}}

QLabel#SectionTitle {{
    font-size: 12px;
    font-weight: 600;
    color: {PALETTE["text_secondary"]};
    text-transform: uppercase;
    letter-spacing: 0.6px;
}}

QLabel#PageTitle {{
    font-size: 18px;
    font-weight: 650;
    color: {PALETTE["text_primary"]};
}}

QLabel#Muted {{
    color: {PALETTE["text_muted"]};
    font-size: 12px;
}}

QLabel#Secondary {{
    color: {PALETTE["text_secondary"]};
    font-size: 12px;
}}

QLabel#LiveSourceText {{
    font-size: 16px;
    color: #CBD5E1;
    line-height: 1.45;
}}

QLabel#LiveTargetText {{
    font-size: 20px;
    font-weight: 600;
    color: #FFFFFF;
    line-height: 1.45;
}}

QPushButton {{
    background-color: {PALETTE["bg_card_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 9px;
    padding: 7px 14px;
    font-weight: 500;
    color: {PALETTE["text_primary"]};
}}

QPushButton:hover {{
    background-color: #212838;
    border-color: {PALETTE["border_strong"]};
}}

QPushButton:pressed {{
    background-color: #151A25;
}}

QPushButton:disabled {{
    color: {PALETTE["text_muted"]};
    background-color: #12151E;
}}

QPushButton#PrimaryButton {{
    background-color: {PALETTE["accent"]};
    border: 1px solid {PALETTE["accent"]};
    color: #FFFFFF;
    font-weight: 600;
    padding: 9px 20px;
    border-radius: 10px;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {PALETTE["accent_hover"]};
    border-color: {PALETTE["accent_hover"]};
}}

QPushButton#DangerButton {{
    background-color: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(239, 68, 68, 0.55);
    color: #FCA5A5;
    font-weight: 600;
    padding: 9px 20px;
    border-radius: 10px;
}}

QPushButton#DangerButton:hover {{
    background-color: rgba(239, 68, 68, 0.26);
    color: #FFFFFF;
}}

QPushButton#NavButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    text-align: left;
    padding: 9px 12px;
    color: {PALETTE["text_secondary"]};
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: #181D28;
    color: {PALETTE["text_primary"]};
}}

QPushButton#NavButton:checked {{
    background-color: {PALETTE["accent_soft"]};
    border: 1px solid rgba(79, 140, 255, 0.28);
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton#IconToggle {{
    background-color: {PALETTE["bg_card_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 9px;
    padding: 7px 12px;
    font-weight: 500;
}}

QPushButton#IconToggle:checked {{
    background-color: {PALETTE["accent_soft"]};
    border: 1px solid rgba(79, 140, 255, 0.5);
    color: #93C5FD;
}}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {PALETTE["bg_input"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    padding: 6px 10px;
    color: {PALETTE["text_primary"]};
    selection-background-color: {PALETTE["accent"]};
}}

QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {PALETTE["border_strong"]};
}}

QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {PALETTE["accent"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {PALETTE["bg_card_elevated"]};
    border: 1px solid {PALETTE["border_strong"]};
    border-radius: 8px;
    selection-background-color: {PALETTE["accent"]};
    outline: none;
    padding: 4px;
}}

QTextEdit, QPlainTextEdit {{
    background-color: {PALETTE["bg_input"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    padding: 10px;
    color: {PALETTE["text_primary"]};
    selection-background-color: {PALETTE["accent"]};
}}

QSlider::groove:horizontal {{
    border: none;
    height: 4px;
    background: #232A3B;
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {PALETTE["accent"]};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: #FFFFFF;
    border: 2px solid {PALETTE["accent"]};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background: #E0ECFF;
}}

QCheckBox {{
    spacing: 8px;
    color: {PALETTE["text_primary"]};
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {PALETTE["border_strong"]};
    background: {PALETTE["bg_input"]};
}}

QCheckBox::indicator:checked {{
    background: {PALETTE["accent"]};
    border-color: {PALETTE["accent"]};
}}

QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: #273044;
    border-radius: 4px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: #36415B;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QTabWidget::pane {{
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
    background: {PALETTE["bg_card"]};
    top: -1px;
}}

QTabBar::tab {{
    background: transparent;
    border: none;
    padding: 9px 16px;
    color: {PALETTE["text_secondary"]};
    font-weight: 500;
}}

QTabBar::tab:selected {{
    color: #FFFFFF;
    border-bottom: 2px solid {PALETTE["accent"]};
}}

QTabBar::tab:hover {{
    color: {PALETTE["text_primary"]};
}}

QTableWidget {{
    background-color: {PALETTE["bg_card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
    gridline-color: #1E2433;
    selection-background-color: rgba(79, 140, 255, 0.22);
    alternate-background-color: #11151E;
}}

QHeaderView::section {{
    background-color: {PALETTE["bg_card_elevated"]};
    color: {PALETTE["text_secondary"]};
    border: none;
    border-bottom: 1px solid {PALETTE["border"]};
    padding: 8px 10px;
    font-weight: 600;
    font-size: 12px;
}}

QToolTip {{
    background-color: #1E2433;
    color: #F1F5F9;
    border: 1px solid {PALETTE["border_strong"]};
    border-radius: 6px;
    padding: 5px 8px;
}}
"""
