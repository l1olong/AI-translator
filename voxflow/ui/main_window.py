"""Main desktop application window with system tray, global hotkeys, and live streaming UI."""

from __future__ import annotations

import logging
from collections import deque

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSlider,
    QStackedWidget,
    QSystemTrayIcon,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from voxflow import __app_name__, __version__
from voxflow.audio.devices import list_output_devices
from voxflow.config import AppConfig, save_config
from voxflow.history import HistoryStore
from voxflow.hotkeys import GlobalHotkeyManager
from voxflow.models import AppState, LatencyMetrics, TranslationItem
from voxflow.pipeline import PipelineCallbacks, TranslationPipeline
from voxflow.tts.edge_tts_provider import EdgeTTSProvider
from voxflow.tts.sapi_tts_provider import SapiTTSProvider
from voxflow.ui.history_view import HistoryView
from voxflow.ui.icons import build_app_icon
from voxflow.ui.overlay import SubtitleOverlay
from voxflow.ui.settings_dialog import SettingsPanel
from voxflow.ui.theme import PALETTE
from voxflow.ui.widgets import AudioLevelMeter, NoticeBanner, StatusPill

logger = logging.getLogger(__name__)


class PipelineSignalBridge(QObject):
    """Marshals background worker & hotkey callbacks cleanly onto the Qt GUI thread."""

    state_changed = Signal(object, str)
    level_changed = Signal(float)
    partial_source = Signal(str, str)
    translation_ready = Signal(object)
    latency_updated = Signal(object)
    notice_received = Signal(str, str)
    error_received = Signal(str)
    info_received = Signal(str)
    hk_toggle = Signal()
    hk_mute = Signal()
    hk_overlay = Signal()


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig, history: HistoryStore) -> None:
        super().__init__()
        self.cfg = config
        self.history = history
        self._quitting = False
        self._recent_feed: deque[TranslationItem] = deque(maxlen=40)
        self._syncing_quick = False

        self.setWindowTitle(f"{__app_name__} — Живий перекладач системного звуку")
        self.setMinimumSize(900, 620)
        self.resize(config.window_width, config.window_height)
        self.setWindowIcon(build_app_icon("idle", 64))

        self.bridge = PipelineSignalBridge()
        self.bridge.state_changed.connect(self._on_state_changed)
        self.bridge.level_changed.connect(self._on_level_changed)
        self.bridge.partial_source.connect(self._on_partial_source)
        self.bridge.translation_ready.connect(self._on_translation_ready)
        self.bridge.latency_updated.connect(self._on_latency_updated)
        self.bridge.notice_received.connect(self._on_notice)
        self.bridge.error_received.connect(self._on_error)
        self.bridge.info_received.connect(self._on_info)
        self.bridge.hk_toggle.connect(self.toggle_translation)
        self.bridge.hk_mute.connect(self.toggle_mute_tts)
        self.bridge.hk_overlay.connect(self.toggle_overlay)

        callbacks = PipelineCallbacks(
            on_state=lambda s, d: self.bridge.state_changed.emit(s, d),
            on_level=lambda lvl: self.bridge.level_changed.emit(lvl),
            on_partial_source=lambda txt, lang: self.bridge.partial_source.emit(txt, lang),
            on_translation=lambda item: self.bridge.translation_ready.emit(item),
            on_latency_update=lambda lat: self.bridge.latency_updated.emit(lat),
            on_notice=lambda lvl, msg: self.bridge.notice_received.emit(lvl, msg),
            on_error=lambda msg: self.bridge.error_received.emit(msg),
            on_info=lambda msg: self.bridge.info_received.emit(msg),
        )
        self.pipeline = TranslationPipeline(self.cfg, self.history, callbacks=callbacks)
        self.hotkeys = GlobalHotkeyManager()

        # Floating overlay
        self.overlay = SubtitleOverlay(
            opacity=config.overlay_opacity,
            show_source=config.overlay_show_source,
            font_size=config.overlay_font_size,
        )
        if config.overlay_x >= 0 and config.overlay_y >= 0:
            self.overlay.move(config.overlay_x, config.overlay_y)
        self.overlay.resize(config.overlay_width, config.overlay_height)
        self.overlay.toggle_requested.connect(self.toggle_translation)
        self.overlay.mute_requested.connect(self.toggle_mute_tts)
        self.overlay.close_requested.connect(lambda: self.set_overlay_visible(False))
        self.overlay.geometry_changed.connect(self._save_overlay_geometry)

        self._build_ui()
        self._build_tray()
        self._register_hotkeys()
        self._refresh_quick_controls()
        self._update_network_badge()

        # Slight UI hint if internet is needed right away
        QTimer.singleShot(400, self._check_initial_status)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Sidebar
        sidebar = QWidget(self)
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(210)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(14, 18, 14, 16)
        sb.setSpacing(8)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        logo = QLabel(self)
        logo.setPixmap(build_app_icon("recognizing", 32).pixmap(32, 32))
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        lbl_app = QLabel(__app_name__, self)
        lbl_app.setObjectName("AppTitle")
        lbl_ver = QLabel(f"v{__version__} · Windows", self)
        lbl_ver.setObjectName("Muted")
        title_box.addWidget(lbl_app)
        title_box.addWidget(lbl_ver)
        brand.addWidget(logo)
        brand.addLayout(title_box)
        brand.addStretch(1)
        sb.addLayout(brand)
        sb.addSpacing(14)

        self.btn_nav_live = QPushButton("  ◉   Переклад наживо", self)
        self.btn_nav_history = QPushButton("  ▤   Історія", self)
        self.btn_nav_settings = QPushButton("  ⚙   Налаштування і API", self)
        self._nav_buttons = [self.btn_nav_live, self.btn_nav_history, self.btn_nav_settings]
        for idx, b in enumerate(self._nav_buttons):
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            sb.addWidget(b)
        self.btn_nav_live.setChecked(True)

        sb.addStretch(1)

        # Network & Mode summary card in sidebar
        info_card = QFrame(self)
        info_card.setObjectName("SubCard")
        ic = QVBoxLayout(info_card)
        ic.setContentsMargins(10, 9, 10, 9)
        ic.setSpacing(4)
        self.lbl_net_badge = QLabel("● Перевірка…", self)
        self.lbl_net_badge.setStyleSheet("font-size: 11px; font-weight: 600;")
        self.lbl_net_detail = QLabel("", self)
        self.lbl_net_detail.setObjectName("Muted")
        self.lbl_net_detail.setWordWrap(True)
        self.lbl_hk_hint = QLabel("", self)
        self.lbl_hk_hint.setObjectName("Muted")
        ic.addWidget(self.lbl_net_badge)
        ic.addWidget(self.lbl_net_detail)
        ic.addWidget(self.lbl_hk_hint)
        sb.addWidget(info_card)

        outer.addWidget(sidebar)

        # Right area: Top bar + Stacked pages
        right = QWidget(self)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        topbar = QWidget(self)
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(64)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(20, 0, 20, 0)
        tb.setSpacing(10)

        self.status_pill = StatusPill(self)
        tb.addWidget(self.status_pill)

        self.lbl_latency = QLabel("Затримка: —", self)
        self.lbl_latency.setObjectName("Secondary")
        tb.addWidget(self.lbl_latency)

        tb.addStretch(1)

        self.btn_mute = QPushButton("🔊 Озвучення", self)
        self.btn_mute.setObjectName("IconToggle")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setChecked(not self.cfg.tts_enabled)
        self.btn_mute.clicked.connect(self.toggle_mute_tts)
        tb.addWidget(self.btn_mute)

        self.btn_overlay = QPushButton("▣ Оверлей", self)
        self.btn_overlay.setObjectName("IconToggle")
        self.btn_overlay.setCheckable(True)
        self.btn_overlay.setChecked(self.cfg.overlay_enabled)
        self.btn_overlay.clicked.connect(self.toggle_overlay)
        tb.addWidget(self.btn_overlay)

        btn_tray = QPushButton("У трей", self)
        btn_tray.setToolTip("Згорнути у фоновий режим (системний трей Windows)")
        btn_tray.clicked.connect(self.hide_to_tray)
        tb.addWidget(btn_tray)

        self.btn_start_stop = QPushButton("▶  Запустити переклад", self)
        self.btn_start_stop.setObjectName("PrimaryButton")
        self.btn_start_stop.setMinimumWidth(182)
        self.btn_start_stop.clicked.connect(self.toggle_translation)
        tb.addWidget(self.btn_start_stop)

        rl.addWidget(topbar)

        # Notice banner
        banner_wrap = QWidget(self)
        bw = QVBoxLayout(banner_wrap)
        bw.setContentsMargins(20, 10, 20, 0)
        self.banner = NoticeBanner(self)
        bw.addWidget(self.banner)
        rl.addWidget(banner_wrap)

        # Pages
        self.stack = QStackedWidget(self)
        self.live_page = self._build_live_page()
        self.history_page = HistoryView(self.history, self)
        self.settings_page = SettingsPanel(self.cfg, self)
        self.settings_page.settings_saved.connect(self._on_settings_saved)
        self.settings_page.test_voice_requested.connect(lambda: self.pipeline.test_voice())

        self.stack.addWidget(self.live_page)
        self.stack.addWidget(self.history_page)
        self.stack.addWidget(self.settings_page)
        rl.addWidget(self.stack, 1)

        outer.addWidget(right, 1)

    def _build_live_page(self) -> QWidget:
        page = QWidget(self)
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 14, 20, 18)
        v.setSpacing(12)

        # Audio level row
        lvl_row = QHBoxLayout()
        lvl_row.setSpacing(10)
        lbl_sig = QLabel("Рівень системного звуку:", self)
        lbl_sig.setObjectName("Muted")
        self.level_meter = AudioLevelMeter(self)
        self.lbl_engine_info = QLabel("Натисніть «Запустити переклад», щоб почати прослуховування звуку ПК.", self)
        self.lbl_engine_info.setObjectName("Muted")
        lvl_row.addWidget(lbl_sig)
        lvl_row.addWidget(self.level_meter, 0)
        lvl_row.addSpacing(10)
        lvl_row.addWidget(self.lbl_engine_info, 1)
        v.addLayout(lvl_row)

        # Live EN / UK cards side-by-side (or stacked — side-by-side reads great at 1080px!)
        cards = QHBoxLayout()
        cards.setSpacing(12)

        card_src = QFrame(self)
        card_src.setObjectName("Card")
        cs = QVBoxLayout(card_src)
        cs.setContentsMargins(16, 14, 16, 14)
        cs.setSpacing(8)
        sh = QHBoxLayout()
        lbl_sh = QLabel("ОРИГІНАЛ (СИСТЕМНИЙ ЗВУК)", self)
        lbl_sh.setObjectName("SectionTitle")
        self.lbl_det_lang = QLabel("EN", self)
        self.lbl_det_lang.setStyleSheet(
            "background: rgba(79,140,255,0.16); color: #93C5FD; border-radius: 6px; "
            "padding: 2px 8px; font-size: 11px; font-weight: 700;"
        )
        sh.addWidget(lbl_sh)
        sh.addStretch(1)
        sh.addWidget(self.lbl_det_lang)
        cs.addLayout(sh)
        self.lbl_live_source = QLabel("Тут з'явиться розпізнане англійське мовлення…", self)
        self.lbl_live_source.setObjectName("LiveSourceText")
        self.lbl_live_source.setWordWrap(True)
        self.lbl_live_source.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_live_source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cs.addWidget(self.lbl_live_source, 1)
        cards.addWidget(card_src, 1)

        card_tgt = QFrame(self)
        card_tgt.setObjectName("Card")
        ct = QVBoxLayout(card_tgt)
        ct.setContentsMargins(16, 14, 16, 14)
        ct.setSpacing(8)
        th = QHBoxLayout()
        lbl_th = QLabel("ПЕРЕКЛАД (УКРАЇНСЬКА)", self)
        lbl_th.setObjectName("SectionTitle")
        self.lbl_tr_badge = QLabel("", self)
        self.lbl_tr_badge.setObjectName("Muted")
        btn_copy_last = QPushButton("Копіювати", self)
        btn_copy_last.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        btn_copy_last.clicked.connect(lambda: QApplication.clipboard().setText(self.lbl_live_target.text()))
        th.addWidget(lbl_th)
        th.addStretch(1)
        th.addWidget(self.lbl_tr_badge)
        th.addWidget(btn_copy_last)
        ct.addLayout(th)
        self.lbl_live_target = QLabel("Тут з'явиться живий AI-переклад українською…", self)
        self.lbl_live_target.setObjectName("LiveTargetText")
        self.lbl_live_target.setWordWrap(True)
        self.lbl_live_target.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_live_target.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        ct.addWidget(self.lbl_live_target, 1)
        cards.addWidget(card_tgt, 1)

        v.addLayout(cards, 2)

        # Quick controls bar (Device, Voice, Speed, Volume, AI model)
        qc_card = QFrame(self)
        qc_card.setObjectName("Card")
        qc = QHBoxLayout(qc_card)
        qc.setContentsMargins(16, 12, 16, 12)
        qc.setSpacing(14)

        def _col(label_text: str, widget: QWidget, stretch: int = 1) -> None:
            col = QVBoxLayout()
            col.setSpacing(4)
            lbl = QLabel(label_text, self)
            lbl.setObjectName("Muted")
            col.addWidget(lbl)
            col.addWidget(widget)
            qc.addLayout(col, stretch)

        self.q_output = QComboBox(self)
        self.q_output.currentIndexChanged.connect(self._on_quick_change)
        _col("Пристрій виведення", self.q_output, 2)

        self.q_voice = QComboBox(self)
        self.q_voice.currentIndexChanged.connect(self._on_quick_change)
        _col("Голос озвучення", self.q_voice, 2)

        self.q_ai = QComboBox(self)
        self.q_ai.addItem("Швидкий онлайн (без ключа)", "quick_web")
        self.q_ai.addItem("Gemini AI (контекст)", "gemini")
        self.q_ai.addItem("Groq Llama AI", "groq")
        self.q_ai.addItem("OpenAI GPT-4o mini", "openai")
        self.q_ai.addItem("Ollama (офлайн)", "ollama")
        self.q_ai.addItem("Argos (офлайн)", "argos")
        self.q_ai.currentIndexChanged.connect(self._on_quick_ai_change)
        _col("AI-переклад", self.q_ai, 2)

        spd_wrap = QWidget(self)
        sl = QHBoxLayout(spd_wrap)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        self.q_rate = QSlider(Qt.Orientation.Horizontal, self)
        self.q_rate.setRange(70, 170)
        self.q_rate.valueChanged.connect(self._on_quick_slider_change)
        self.lbl_q_rate = QLabel("1.1×", self)
        self.lbl_q_rate.setMinimumWidth(34)
        sl.addWidget(self.q_rate, 1)
        sl.addWidget(self.lbl_q_rate)
        _col("Швидкість", spd_wrap, 1)

        vol_wrap = QWidget(self)
        vl = QHBoxLayout(vol_wrap)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(6)
        self.q_vol = QSlider(Qt.Orientation.Horizontal, self)
        self.q_vol.setRange(0, 150)
        self.q_vol.valueChanged.connect(self._on_quick_slider_change)
        self.lbl_q_vol = QLabel("90%", self)
        self.lbl_q_vol.setMinimumWidth(36)
        vl.addWidget(self.q_vol, 1)
        vl.addWidget(self.lbl_q_vol)
        _col("Гучність", vol_wrap, 1)

        v.addWidget(qc_card)

        # Rolling transcript feed
        feed_card = QFrame(self)
        feed_card.setObjectName("Card")
        fl = QVBoxLayout(feed_card)
        fl.setContentsMargins(16, 12, 16, 12)
        fl.setSpacing(6)
        fh = QHBoxLayout()
        lbl_fh = QLabel("ОСТАННІ РЕПЛІКИ", self)
        lbl_fh.setObjectName("SectionTitle")
        btn_clear_feed = QPushButton("Очистити стрічку", self)
        btn_clear_feed.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        btn_clear_feed.clicked.connect(self._clear_feed)
        fh.addWidget(lbl_fh)
        fh.addStretch(1)
        fh.addWidget(btn_clear_feed)
        fl.addLayout(fh)

        self.feed_view = QTextEdit(self)
        self.feed_view.setReadOnly(True)
        self.feed_view.setPlaceholderText("Історія поточного сеансу з'явиться тут…")
        fl.addWidget(self.feed_view, 1)
        v.addWidget(feed_card, 2)

        return page

    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(build_app_icon("idle", 64), self)
        self.tray.setToolTip(f"{__app_name__} — Очікування")

        menu = QMenu(self)
        menu.setStyleSheet(
            f"QMenu {{ background: #141821; border: 1px solid {PALETTE['border_strong']}; padding: 4px; }}"
            "QMenu::item { padding: 6px 20px; border-radius: 5px; }"
            f"QMenu::item:selected {{ background: {PALETTE['accent']}; color: white; }}"
        )
        self.act_show = QAction("Показати вікно", self)
        self.act_show.triggered.connect(self.show_from_tray)
        self.act_toggle = QAction("Запустити переклад", self)
        self.act_toggle.triggered.connect(self.toggle_translation)
        self.act_mute = QAction("Вимкнути озвучення", self)
        self.act_mute.setCheckable(True)
        self.act_mute.triggered.connect(self.toggle_mute_tts)
        self.act_overlay = QAction("Мінімальний оверлей", self)
        self.act_overlay.setCheckable(True)
        self.act_overlay.triggered.connect(self.toggle_overlay)
        act_quit = QAction("Вихід", self)
        act_quit.triggered.connect(self.quit_app)

        menu.addAction(self.act_show)
        menu.addSeparator()
        menu.addAction(self.act_toggle)
        menu.addAction(self.act_mute)
        menu.addAction(self.act_overlay)
        menu.addSeparator()
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            if self.isVisible():
                self.activateWindow()
                self.raise_()
            else:
                self.show_from_tray()

    def _switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        for i, b in enumerate(self._nav_buttons):
            b.setChecked(i == idx)
        if idx == 1:
            self.history_page.refresh()
        elif idx == 2:
            self.settings_page.refresh_devices()

    def _refresh_quick_controls(self) -> None:
        self._syncing_quick = True
        try:
            self.q_output.clear()
            self.q_output.addItem("За замовчуванням", "")
            for d in list_output_devices():
                self.q_output.addItem(d.name, d.name)
            self._select_combo_data(self.q_output, self.cfg.playback_device_name)

            self.q_voice.clear()
            voices = (
                EdgeTTSProvider.list_voices(self.cfg.target_lang)
                if self.cfg.tts_provider == "edge_tts"
                else SapiTTSProvider.list_voices(self.cfg.target_lang)
            )
            for vid, vlabel in voices:
                self.q_voice.addItem(vlabel, vid)
            self._select_combo_data(self.q_voice, self.cfg.tts_voice)

            self._select_combo_data(self.q_ai, self.cfg.translate_provider)
            self.q_rate.setValue(int(round(self.cfg.tts_rate * 100)))
            self.lbl_q_rate.setText(f"{self.cfg.tts_rate:.2f}×")
            self.q_vol.setValue(int(round(self.cfg.tts_volume * 100)))
            self.lbl_q_vol.setText(f"{int(round(self.cfg.tts_volume * 100))}%")

            self._sync_mute_ui()
            self.btn_overlay.setChecked(self.overlay.isVisible())
            self.act_overlay.setChecked(self.overlay.isVisible())
        finally:
            self._syncing_quick = False

    @staticmethod
    def _select_combo_data(combo: QComboBox, val: str) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == val:
                combo.setCurrentIndex(i)
                return

    def _on_quick_change(self) -> None:
        if self._syncing_quick:
            return
        self.cfg.playback_device_name = str(self.q_output.currentData() or "")
        if self.q_voice.count():
            self.cfg.tts_voice = str(self.q_voice.currentData() or self.cfg.tts_voice)
        save_config(self.cfg)
        self.pipeline.update_live_config(self.cfg)

    def _on_quick_slider_change(self) -> None:
        if self._syncing_quick:
            return
        self.cfg.tts_rate = self.q_rate.value() / 100.0
        self.cfg.tts_volume = self.q_vol.value() / 100.0
        self.lbl_q_rate.setText(f"{self.cfg.tts_rate:.2f}×")
        self.lbl_q_vol.setText(f"{self.q_vol.value()}%")
        save_config(self.cfg)
        self.pipeline.update_live_config(self.cfg)

    def _on_quick_ai_change(self) -> None:
        if self._syncing_quick:
            return
        new_p = str(self.q_ai.currentData() or "quick_web")
        if new_p == self.cfg.translate_provider:
            return
        self.cfg.translate_provider = new_p
        save_config(self.cfg)
        self.settings_page.load_from_config(self.cfg)
        self._update_network_badge()
        if self.pipeline.is_running:
            self.banner.show_message("info", "Змінено AI-перекладач — перезапуск потоку…")
            self._restart_pipeline()

    def _update_network_badge(self) -> None:
        needs_net, reasons = self.cfg.requires_internet()
        if needs_net:
            self.lbl_net_badge.setText("🌐 Потрібен інтернет")
            self.lbl_net_badge.setStyleSheet("color: #60A5FA; font-size: 11px; font-weight: 600;")
            self.lbl_net_detail.setText(", ".join(reasons))
        else:
            self.lbl_net_badge.setText("🟢 Автономно (офлайн)")
            self.lbl_net_badge.setStyleSheet("color: #4ADE80; font-size: 11px; font-weight: 600;")
            self.lbl_net_detail.setText("Працює локально на ПК")
        self.lbl_hk_hint.setText(f"Старт/Стоп: {self.cfg.hotkey_toggle or '—'}")

    def _check_initial_status(self) -> None:
        if self.cfg.overlay_enabled:
            self.set_overlay_visible(True)
        needs_net, reasons = self.cfg.requires_internet()
        if needs_net and not self.pipeline.net.is_online(force=True):
            self.banner.show_message(
                "warning",
                f"Інтернет зараз недоступний. Обрані модулі ({', '.join(reasons)}) потребують мережі.",
            )

    def _register_hotkeys(self) -> None:
        bindings = [
            (self.cfg.hotkey_toggle, lambda: self.bridge.hk_toggle.emit()),
            (self.cfg.hotkey_mute, lambda: self.bridge.hk_mute.emit()),
            (self.cfg.hotkey_overlay, lambda: self.bridge.hk_overlay.emit()),
        ]
        self.hotkeys.register_all(bindings)

    def toggle_translation(self) -> None:
        if self.pipeline.is_running:
            self.pipeline.stop()
            self.btn_start_stop.setText("▶  Запустити переклад")
            self.btn_start_stop.setObjectName("PrimaryButton")
            self.btn_start_stop.style().unpolish(self.btn_start_stop)
            self.btn_start_stop.style().polish(self.btn_start_stop)
            self.act_toggle.setText("Запустити переклад")
        else:
            self.banner.hide()
            self.pipeline.config = self.cfg
            self.pipeline.start()
            self.btn_start_stop.setText("⏹  Зупинити переклад")
            self.btn_start_stop.setObjectName("DangerButton")
            self.btn_start_stop.style().unpolish(self.btn_start_stop)
            self.btn_start_stop.style().polish(self.btn_start_stop)
            self.act_toggle.setText("Зупинити переклад")

    def _restart_pipeline(self) -> None:
        self.pipeline.stop()
        QTimer.singleShot(250, self.toggle_translation)

    def toggle_mute_tts(self) -> None:
        self.cfg.tts_enabled = not self.cfg.tts_enabled
        save_config(self.cfg)
        self.pipeline.update_live_config(self.cfg)
        self._sync_mute_ui()
        self.settings_page.chk_tts_enabled.setChecked(self.cfg.tts_enabled)

    def _sync_mute_ui(self) -> None:
        muted = not self.cfg.tts_enabled
        self.btn_mute.setChecked(muted)
        self.btn_mute.setText("🔇 Лише текст" if muted else "🔊 Озвучення")
        self.act_mute.setChecked(muted)
        self.overlay.set_muted(muted)

    def toggle_overlay(self) -> None:
        self.set_overlay_visible(not self.overlay.isVisible())

    def set_overlay_visible(self, visible: bool) -> None:
        self.cfg.overlay_enabled = visible
        save_config(self.cfg)
        self.overlay.setVisible(visible)
        self.btn_overlay.setChecked(visible)
        self.act_overlay.setChecked(visible)

    def _save_overlay_geometry(self, x: int, y: int, w: int, h: int) -> None:
        self.cfg.overlay_x = x
        self.cfg.overlay_y = y
        self.cfg.overlay_width = w
        self.cfg.overlay_height = h
        save_config(self.cfg)

    def _on_settings_saved(self, new_cfg: AppConfig) -> None:
        was_running = self.pipeline.is_running
        self.cfg = new_cfg
        save_config(self.cfg)
        self.overlay.configure(new_cfg.overlay_opacity, new_cfg.overlay_show_source, new_cfg.overlay_font_size)
        self._register_hotkeys()
        self._refresh_quick_controls()
        self._update_network_badge()
        self.pipeline.update_live_config(new_cfg)
        if was_running:
            self.banner.show_message("info", "Налаштування оновлено — перезапуск пайплайну…")
            self._restart_pipeline()

    def _on_state_changed(self, state: AppState, detail: str) -> None:
        self.status_pill.set_state(state, detail)
        icon = build_app_icon(state.value, 64)
        self.tray.setIcon(icon)
        self.tray.setToolTip(f"{__app_name__} — {state.label_uk}")
        self.overlay.set_state(state, self.pipeline.is_running)

        if state in (AppState.IDLE, AppState.ERROR):
            self.btn_start_stop.setText("▶  Запустити переклад")
            self.btn_start_stop.setObjectName("PrimaryButton")
            self.btn_start_stop.style().unpolish(self.btn_start_stop)
            self.btn_start_stop.style().polish(self.btn_start_stop)
            self.act_toggle.setText("Запустити переклад")
        if detail and state == AppState.RECOGNIZING:
            self.lbl_engine_info.setText(detail)

    def _on_level_changed(self, level: float) -> None:
        self.level_meter.set_level(level)

    def _on_partial_source(self, text: str, lang: str) -> None:
        self.lbl_live_source.setText(text)
        self.lbl_det_lang.setText((lang or "en").upper())
        self.overlay.set_partial_source(text)

    def _on_translation_ready(self, item: TranslationItem) -> None:
        self.lbl_live_source.setText(item.source_text)
        self.lbl_live_target.setText(item.translated_text)
        self.lbl_det_lang.setText(item.source_lang.upper())
        self.lbl_tr_badge.setText(item.provider_label)
        self.lbl_latency.setText(f"Затримка: {item.latency.summary_short()}")
        self.overlay.set_translation(item.source_text, item.translated_text)

        self._recent_feed.appendleft(item)
        self._render_feed()

    def _on_latency_updated(self, lat: LatencyMetrics) -> None:
        self.lbl_latency.setText(f"Затримка: {lat.summary_short()}")

    def _render_feed(self) -> None:
        blocks: list[str] = []
        for it in self._recent_feed:
            src_esc = it.source_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            tr_esc = it.translated_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            blocks.append(
                f"<div style='margin-bottom:9px;'>"
                f"<span style='color:#64748B; font-size:11px;'>[{it.timestamp}] {it.source_lang.upper()}</span> "
                f"<span style='color:#94A3B8; font-size:12px;'>{src_esc}</span><br>"
                f"<span style='color:#F8FAFC; font-size:13px; font-weight:600;'>→ {tr_esc}</span>"
                f"</div>"
            )
        self.feed_view.setHtml("".join(blocks))

    def _clear_feed(self) -> None:
        self._recent_feed.clear()
        self.feed_view.clear()

    def _on_notice(self, level: str, message: str) -> None:
        self.banner.show_message(level, message)

    def _on_error(self, message: str) -> None:
        self.banner.show_message("error", message)

    def _on_info(self, message: str) -> None:
        self.lbl_engine_info.setText(message)

    def hide_to_tray(self) -> None:
        self.hide()
        self.tray.showMessage(
            __app_name__,
            "Програма працює у фоновому режимі. Натисніть на іконку, щоб повернути вікно.",
            QSystemTrayIcon.MessageIcon.Information,
            2500,
        )

    def show_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.cfg.window_width = self.width()
        self.cfg.window_height = self.height()
        save_config(self.cfg)
        if not self._quitting and self.cfg.minimize_to_tray and self.tray.isVisible():
            event.ignore()
            self.hide_to_tray()
            return
        self._shutdown()
        event.accept()

    def quit_app(self) -> None:
        self._quitting = True
        self._shutdown()
        QApplication.quit()

    def _shutdown(self) -> None:
        self.hotkeys.stop()
        self.pipeline.stop()
        self.overlay.close()
        self.tray.hide()
