"""Settings & Models/API configuration panel with DPAPI-secured key storage."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from voxflow.audio.devices import list_loopback_devices, list_output_devices
from voxflow.config import AppConfig
from voxflow.languages import SUPPORTED_SOURCE_LANGUAGES, SUPPORTED_TARGET_LANGUAGES
from voxflow.secrets import get_secret, has_secret, set_secret
from voxflow.tts.edge_tts_provider import EdgeTTSProvider
from voxflow.tts.sapi_tts_provider import SapiTTSProvider


def _make_card(title: str) -> tuple[QFrame, QFormLayout]:
    card = QFrame()
    card.setObjectName("Card")
    v = QVBoxLayout(card)
    v.setContentsMargins(16, 14, 16, 14)
    v.setSpacing(10)
    lbl = QLabel(title)
    lbl.setObjectName("SectionTitle")
    v.addWidget(lbl)
    form = QFormLayout()
    form.setSpacing(10)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
    v.addLayout(form)
    return card, form


class SettingsPanel(QWidget):
    """Full settings & AI models/API editor embedded as a page in the main window."""

    settings_saved = Signal(object)  # emits updated AppConfig
    test_voice_requested = Signal()

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = config

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        title = QLabel("Налаштування та Моделі", self)
        title.setObjectName("PageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.lbl_saved = QLabel("", self)
        self.lbl_saved.setStyleSheet("color: #22C55E; font-size: 12px; font-weight: 600;")
        hdr.addWidget(self.lbl_saved)
        self.btn_save = QPushButton("Зберегти налаштування", self)
        self.btn_save.setObjectName("PrimaryButton")
        self.btn_save.clicked.connect(self.save)
        hdr.addWidget(self.btn_save)
        root.addLayout(hdr)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_audio_tab(), "Аудіо і VAD")
        self.tabs.addTab(self._build_models_tab(), "AI-моделі та API")
        self.tabs.addTab(self._build_tts_tab(), "Голос (TTS)")
        self.tabs.addTab(self._build_ui_tab(), "Інтерфейс і клавіші")
        root.addWidget(self.tabs, 1)

        self.load_from_config(config)

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        sa = QScrollArea(self)
        sa.setWidgetResizable(True)
        sa.setWidget(inner)
        return sa

    def _build_audio_tab(self) -> QScrollArea:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(12)

        card_dev, form = _make_card("Пристрої Windows (WASAPI Loopback — без мікрофона)")
        self.cb_capture = QComboBox()
        self.cb_playback = QComboBox()
        btn_refresh = QPushButton("Оновити пристрої")
        btn_refresh.clicked.connect(self.refresh_devices)
        row_cap = QHBoxLayout()
        row_cap.addWidget(self.cb_capture, 1)
        row_cap.addWidget(btn_refresh)
        form.addRow("Джерело системного звуку:", row_cap)
        form.addRow("Пристрій виведення перекладу:", self.cb_playback)
        self.chk_echo = QCheckBox("Автоматичний захист від самоперекладу (коли джерело і вихід — один пристрій)")
        form.addRow("", self.chk_echo)
        v.addWidget(card_dev)

        card_lang, f_lang = _make_card("Мови (із запасом на розширення)")
        self.cb_src_lang = QComboBox()
        for code, spec in SUPPORTED_SOURCE_LANGUAGES.items():
            self.cb_src_lang.addItem(f"{spec.name_uk} ({spec.native_name})", code)
        self.cb_tgt_lang = QComboBox()
        for code, spec in SUPPORTED_TARGET_LANGUAGES.items():
            self.cb_tgt_lang.addItem(f"{spec.name_uk} ({spec.native_name})", code)
        self.chk_filter_target = QCheckBox("Ігнорувати мовлення, яке вже звучить цільовою мовою (укр.)")
        f_lang.addRow("Мова оригіналу:", self.cb_src_lang)
        f_lang.addRow("Мова перекладу:", self.cb_tgt_lang)
        f_lang.addRow("", self.chk_filter_target)
        v.addWidget(card_lang)

        card_vad, f_vad = _make_card("Розумна сегментація пауз (баланс затримки 1–3 с)")
        self.cb_vad_mode = QComboBox()
        self.cb_vad_mode.addItem("Silero VAD (нейромережа — краще для ігор і музики)", "silero")
        self.cb_vad_mode.addItem("Адаптивний енергетичний VAD (легкий)", "energy")
        self.sp_vad_thresh = QDoubleSpinBox()
        self.sp_vad_thresh.setRange(0.15, 0.90)
        self.sp_vad_thresh.setSingleStep(0.05)
        self.sp_silence_ms = QSpinBox()
        self.sp_silence_ms.setRange(200, 2000)
        self.sp_silence_ms.setSingleStep(50)
        self.sp_silence_ms.setSuffix(" мс")
        self.sp_soft_max = QSpinBox()
        self.sp_soft_max.setRange(1500, 12000)
        self.sp_soft_max.setSingleStep(250)
        self.sp_soft_max.setSuffix(" мс")
        self.sp_hard_max = QSpinBox()
        self.sp_hard_max.setRange(2500, 16000)
        self.sp_hard_max.setSingleStep(500)
        self.sp_hard_max.setSuffix(" мс")
        f_vad.addRow("Детектор мовлення:", self.cb_vad_mode)
        f_vad.addRow("Чутливість Silero VAD:", self.sp_vad_thresh)
        f_vad.addRow("Пауза для завершення фрази:", self.sp_silence_ms)
        f_vad.addRow("М'який ліміт довгої фрази:", self.sp_soft_max)
        f_vad.addRow("Жорсткий ліміт безперервної мови:", self.sp_hard_max)
        v.addWidget(card_vad)

        v.addStretch(1)
        return self._wrap_scroll(page)

    def _build_models_tab(self) -> QScrollArea:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(12)

        card_stt, f_stt = _make_card("Розпізнавання мовлення (STT)")
        self.cb_stt_provider = QComboBox()
        self.cb_stt_provider.addItem("Локальний faster-whisper (офлайн, GTX 1660 SUPER / CPU)", "faster_whisper")
        self.cb_stt_provider.addItem("Хмарний Whisper API (OpenAI / Groq — потрібен інтернет)", "openai_whisper")
        self.cb_whisper_model = QComboBox()
        for m, desc in (
            ("tiny", "tiny — найшвидша (~75 MB, базова якість)"),
            ("base", "base — швидка (~145 MB, хороша якість)"),
            ("small", "small — рекомендована (~480 MB, баланс 1–2 с)"),
            ("medium", "medium — висока точність (~1.5 GB, GPU рекомендовано)"),
            ("large-v3-turbo", "large-v3-turbo — максимальна точність (~1.6 GB, GPU)"),
        ):
            self.cb_whisper_model.addItem(desc, m)
        self.cb_whisper_dev = QComboBox()
        self.cb_whisper_dev.addItem("Авто (CUDA GPU → CPU)", "auto")
        self.cb_whisper_dev.addItem("CUDA GPU (NVIDIA)", "cuda")
        self.cb_whisper_dev.addItem("Тільки CPU (int8)", "cpu")
        self.sp_beam = QSpinBox()
        self.sp_beam.setRange(1, 5)
        self.ed_cloud_stt_url = QLineEdit()
        self.ed_cloud_stt_model = QLineEdit()
        self.ed_stt_key = QLineEdit()
        self.ed_stt_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_stt_key.setPlaceholderText("Залиште порожнім, щоб не змінювати збережений ключ")
        f_stt.addRow("Двигун STT:", self.cb_stt_provider)
        f_stt.addRow("Модель Whisper:", self.cb_whisper_model)
        f_stt.addRow("Обчислення:", self.cb_whisper_dev)
        f_stt.addRow("Beam size (1 = найшвидше):", self.sp_beam)
        f_stt.addRow("Cloud STT Base URL:", self.ed_cloud_stt_url)
        f_stt.addRow("Cloud STT Модель:", self.ed_cloud_stt_model)
        f_stt.addRow("Cloud STT API Key:", self.ed_stt_key)
        v.addWidget(card_stt)

        card_tr, f_tr = _make_card("AI-перекладач (контекстний переклад EN → UK)")
        self.cb_tr_provider = QComboBox()
        self.cb_tr_provider.addItem("Швидкий онлайн (без API-ключа, інтернет)", "quick_web")
        self.cb_tr_provider.addItem("Google Gemini API (природний контекстний AI, інтернет)", "gemini")
        self.cb_tr_provider.addItem("Groq API (надшвидкий Llama AI, інтернет)", "groq")
        self.cb_tr_provider.addItem("OpenAI API (GPT-4o mini, інтернет)", "openai")
        self.cb_tr_provider.addItem("Ollama локально (100% офлайн LLM на ПК)", "ollama")
        self.cb_tr_provider.addItem("Argos Translate (100% офлайн, без LLM)", "argos")
        self.cb_tr_provider.addItem("Власний OpenAI-сумісний API", "custom")

        self.cb_tr_style = QComboBox()
        self.cb_tr_style.addItem("Природний розмовний (для відео та діалогів)", "natural")
        self.cb_tr_style.addItem("Ігровий / стріми (лаконічний і живий)", "gaming")
        self.cb_tr_style.addItem("Максимально точний / дослівний", "literal")

        self.sp_ctx_turns = QSpinBox()
        self.sp_ctx_turns.setRange(0, 10)
        self.ed_gemini_model = QLineEdit()
        self.ed_openai_model = QLineEdit()
        self.ed_groq_model = QLineEdit()
        self.ed_ollama_url = QLineEdit()
        self.ed_ollama_model = QLineEdit()
        self.ed_custom_url = QLineEdit()
        self.ed_custom_model = QLineEdit()

        f_tr.addRow("Провайдер перекладу:", self.cb_tr_provider)
        f_tr.addRow("Стиль перекладу:", self.cb_tr_style)
        f_tr.addRow("Реплік у пам'яті контексту:", self.sp_ctx_turns)
        f_tr.addRow("Gemini модель:", self.ed_gemini_model)
        f_tr.addRow("OpenAI модель:", self.ed_openai_model)
        f_tr.addRow("Groq модель:", self.ed_groq_model)
        f_tr.addRow("Ollama URL:", self.ed_ollama_url)
        f_tr.addRow("Ollama модель:", self.ed_ollama_model)
        f_tr.addRow("Custom Base URL:", self.ed_custom_url)
        f_tr.addRow("Custom модель:", self.ed_custom_model)
        v.addWidget(card_tr)

        card_keys, f_keys = _make_card("Безпечне сховище API-ключів (Windows Credential Manager / DPAPI)")
        self.ed_gemini_key = QLineEdit()
        self.ed_gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_openai_key = QLineEdit()
        self.ed_openai_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_groq_key = QLineEdit()
        self.ed_groq_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_custom_key = QLineEdit()
        self.ed_custom_key.setEchoMode(QLineEdit.EchoMode.Password)

        f_keys.addRow("Gemini API Key:", self.ed_gemini_key)
        f_keys.addRow("OpenAI API Key:", self.ed_openai_key)
        f_keys.addRow("Groq API Key:", self.ed_groq_key)
        f_keys.addRow("Custom API Key:", self.ed_custom_key)
        sec_hint = QLabel("Ключі НЕ записуються у відкритий JSON — вони шифруються через Windows Credential Manager.")
        sec_hint.setObjectName("Muted")
        sec_hint.setWordWrap(True)
        f_keys.addRow("", sec_hint)
        v.addWidget(card_keys)

        v.addStretch(1)
        return self._wrap_scroll(page)

    def _build_tts_tab(self) -> QScrollArea:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(12)

        card, form = _make_card("Голосове озвучення перекладу")
        self.chk_tts_enabled = QCheckBox("Автоматично озвучувати переклад українською")
        self.cb_tts_provider = QComboBox()
        self.cb_tts_provider.addItem("Edge Neural AI Voice (природний голос, потрібен інтернет)", "edge_tts")
        self.cb_tts_provider.addItem("Windows SAPI5 (офлайн системний голос)", "sapi")
        self.cb_tts_provider.currentIndexChanged.connect(self._populate_voices)

        self.cb_voice = QComboBox()
        self.sl_rate = QSlider(Qt.Orientation.Horizontal)
        self.sl_rate.setRange(70, 170)
        self.lbl_rate = QLabel("1.10×")
        self.sl_rate.valueChanged.connect(lambda val: self.lbl_rate.setText(f"{val / 100.0:.2f}×"))
        row_rate = QHBoxLayout()
        row_rate.addWidget(self.sl_rate, 1)
        row_rate.addWidget(self.lbl_rate)

        self.sl_vol = QSlider(Qt.Orientation.Horizontal)
        self.sl_vol.setRange(0, 150)
        self.lbl_vol = QLabel("90%")
        self.sl_vol.valueChanged.connect(lambda val: self.lbl_vol.setText(f"{val}%"))
        row_vol = QHBoxLayout()
        row_vol.addWidget(self.sl_vol, 1)
        row_vol.addWidget(self.lbl_vol)

        self.sp_pitch = QSpinBox()
        self.sp_pitch.setRange(-20, 20)
        self.sp_pitch.setSuffix(" Гц")
        self.chk_auto_speedup = QCheckBox("Трохи прискорювати мовлення, якщо накопичується черга фраз")
        self.chk_offline_fallback = QCheckBox("Переходити на офлайн Windows SAPI5 при втраті інтернету")
        btn_test = QPushButton("🔊 Перевірити голос")
        btn_test.clicked.connect(self._on_test_voice)

        form.addRow("", self.chk_tts_enabled)
        form.addRow("Двигун синтезу:", self.cb_tts_provider)
        form.addRow("Голос:", self.cb_voice)
        form.addRow("Швидкість озвучення:", row_rate)
        form.addRow("Гучність:", row_vol)
        form.addRow("Висота тону:", self.sp_pitch)
        form.addRow("", self.chk_auto_speedup)
        form.addRow("", self.chk_offline_fallback)
        form.addRow("", btn_test)
        v.addWidget(card)
        v.addStretch(1)
        return self._wrap_scroll(page)

    def _build_ui_tab(self) -> QScrollArea:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(12)

        card_bg, f_bg = _make_card("Фонова робота та системний трей")
        self.chk_tray = QCheckBox("Згортати в системний трей при закритті вікна")
        self.chk_history = QCheckBox("Зберігати історію перекладів локально (тільки текст)")
        f_bg.addRow("", self.chk_tray)
        f_bg.addRow("", self.chk_history)
        v.addWidget(card_bg)

        card_ov, f_ov = _make_card("Мінімальний оверлей поверх вікон")
        self.sl_ov_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sl_ov_opacity.setRange(40, 100)
        self.lbl_ov_op = QLabel("88%")
        self.sl_ov_opacity.valueChanged.connect(lambda val: self.lbl_ov_op.setText(f"{val}%"))
        row_op = QHBoxLayout()
        row_op.addWidget(self.sl_ov_opacity, 1)
        row_op.addWidget(self.lbl_ov_op)
        self.chk_ov_src = QCheckBox("Показувати англійський оригінал над перекладом")
        self.sp_ov_font = QSpinBox()
        self.sp_ov_font.setRange(12, 30)
        self.sp_ov_font.setSuffix(" px")
        f_ov.addRow("Прозорість:", row_op)
        f_ov.addRow("Розмір шрифту:", self.sp_ov_font)
        f_ov.addRow("", self.chk_ov_src)
        v.addWidget(card_ov)

        card_hk, f_hk = _make_card("Глобальні гарячі клавіші Windows")
        self.ed_hk_toggle = QLineEdit()
        self.ed_hk_mute = QLineEdit()
        self.ed_hk_overlay = QLineEdit()
        f_hk.addRow("Старт / Стоп перекладу:", self.ed_hk_toggle)
        f_hk.addRow("Вимкнути / увімкнути голос:", self.ed_hk_mute)
        f_hk.addRow("Показати / сховати оверлей:", self.ed_hk_overlay)
        hk_hint = QLabel("Формат: Ctrl+Shift+T, Ctrl+Alt+M, Alt+F9 тощо. Працює поверх ігор і браузера.")
        hk_hint.setObjectName("Muted")
        f_hk.addRow("", hk_hint)
        v.addWidget(card_hk)

        v.addStretch(1)
        return self._wrap_scroll(page)

    def refresh_devices(self) -> None:
        cur_cap = self.cb_capture.currentData() if self.cb_capture.count() else self.cfg.capture_device_name
        cur_out = self.cb_playback.currentData() if self.cb_playback.count() else self.cfg.playback_device_name

        self.cb_capture.clear()
        self.cb_capture.addItem("За замовчуванням (системний звук Windows)", "")
        for d in list_loopback_devices():
            tag = " [за замовч.]" if d.is_default else ""
            self.cb_capture.addItem(f"{d.name}{tag}", d.name)

        self.cb_playback.clear()
        self.cb_playback.addItem("За замовчуванням (системний вихід Windows)", "")
        for d in list_output_devices():
            tag = " [за замовч.]" if d.is_default else ""
            self.cb_playback.addItem(f"{d.name}{tag}", d.name)

        self._select_data(self.cb_capture, cur_cap)
        self._select_data(self.cb_playback, cur_out)

    def _populate_voices(self) -> None:
        provider = self.cb_tts_provider.currentData() or "edge_tts"
        tgt = self.cb_tgt_lang.currentData() or "uk"
        cur = self.cb_voice.currentData() if self.cb_voice.count() else self.cfg.tts_voice
        self.cb_voice.clear()
        voices = EdgeTTSProvider.list_voices(tgt) if provider == "edge_tts" else SapiTTSProvider.list_voices(tgt)
        if not voices:
            self.cb_voice.addItem("Системний голос за замовчуванням", "")
        for vid, vlabel in voices:
            self.cb_voice.addItem(vlabel, vid)
        self._select_data(self.cb_voice, cur)

    @staticmethod
    def _select_data(combo: QComboBox, value: str) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return

    def _update_key_placeholders(self) -> None:
        pairs = (
            (self.ed_gemini_key, "gemini_api_key"),
            (self.ed_openai_key, "openai_api_key"),
            (self.ed_groq_key, "groq_api_key"),
            (self.ed_custom_key, "custom_api_key"),
            (self.ed_stt_key, "stt_api_key"),
        )
        for edit, name in pairs:
            edit.clear()
            if has_secret(name):
                edit.setPlaceholderText("✓ Збережено безпечно (введіть новий, щоб замінити)")
            else:
                edit.setPlaceholderText("Не задано — введіть API-ключ")

    def load_from_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.refresh_devices()
        self._select_data(self.cb_capture, cfg.capture_device_name)
        self._select_data(self.cb_playback, cfg.playback_device_name)
        self.chk_echo.setChecked(cfg.echo_guard_enabled)

        self._select_data(self.cb_src_lang, cfg.source_lang)
        self._select_data(self.cb_tgt_lang, cfg.target_lang)
        self.chk_filter_target.setChecked(cfg.auto_filter_target_lang)

        self._select_data(self.cb_vad_mode, cfg.vad_mode)
        self.sp_vad_thresh.setValue(cfg.vad_threshold)
        self.sp_silence_ms.setValue(cfg.silence_end_ms)
        self.sp_soft_max.setValue(cfg.soft_max_ms)
        self.sp_hard_max.setValue(cfg.hard_max_ms)

        self._select_data(self.cb_stt_provider, cfg.stt_provider)
        self._select_data(self.cb_whisper_model, cfg.whisper_model)
        self._select_data(self.cb_whisper_dev, cfg.whisper_device)
        self.sp_beam.setValue(cfg.whisper_beam_size)
        self.ed_cloud_stt_url.setText(cfg.cloud_stt_base_url)
        self.ed_cloud_stt_model.setText(cfg.cloud_stt_model)

        self._select_data(self.cb_tr_provider, cfg.translate_provider)
        self._select_data(self.cb_tr_style, cfg.translation_style)
        self.sp_ctx_turns.setValue(cfg.context_turns)
        self.ed_gemini_model.setText(cfg.gemini_model)
        self.ed_openai_model.setText(cfg.openai_model)
        self.ed_groq_model.setText(cfg.groq_model)
        self.ed_ollama_url.setText(cfg.ollama_base_url)
        self.ed_ollama_model.setText(cfg.ollama_model)
        self.ed_custom_url.setText(cfg.custom_base_url)
        self.ed_custom_model.setText(cfg.custom_model)

        self._update_key_placeholders()

        self.chk_tts_enabled.setChecked(cfg.tts_enabled)
        self._select_data(self.cb_tts_provider, cfg.tts_provider)
        self._populate_voices()
        self._select_data(self.cb_voice, cfg.tts_voice)
        self.sl_rate.setValue(int(round(cfg.tts_rate * 100)))
        self.sl_vol.setValue(int(round(cfg.tts_volume * 100)))
        self.sp_pitch.setValue(cfg.tts_pitch_hz)
        self.chk_auto_speedup.setChecked(cfg.tts_auto_speedup)
        self.chk_offline_fallback.setChecked(cfg.tts_offline_fallback)

        self.chk_tray.setChecked(cfg.minimize_to_tray)
        self.chk_history.setChecked(cfg.save_history)
        self.sl_ov_opacity.setValue(int(round(cfg.overlay_opacity * 100)))
        self.chk_ov_src.setChecked(cfg.overlay_show_source)
        self.sp_ov_font.setValue(cfg.overlay_font_size)
        self.ed_hk_toggle.setText(cfg.hotkey_toggle)
        self.ed_hk_mute.setText(cfg.hotkey_mute)
        self.ed_hk_overlay.setText(cfg.hotkey_overlay)

    def _apply_to_config(self) -> AppConfig:
        c = self.cfg
        c.capture_device_name = str(self.cb_capture.currentData() or "")
        c.playback_device_name = str(self.cb_playback.currentData() or "")
        c.echo_guard_enabled = self.chk_echo.isChecked()

        c.source_lang = str(self.cb_src_lang.currentData() or "auto")
        c.target_lang = str(self.cb_tgt_lang.currentData() or "uk")
        c.auto_filter_target_lang = self.chk_filter_target.isChecked()

        c.vad_mode = str(self.cb_vad_mode.currentData() or "silero")
        c.vad_threshold = float(self.sp_vad_thresh.value())
        c.silence_end_ms = int(self.sp_silence_ms.value())
        c.soft_max_ms = int(self.sp_soft_max.value())
        c.hard_max_ms = max(c.soft_max_ms + 500, int(self.sp_hard_max.value()))

        c.stt_provider = str(self.cb_stt_provider.currentData() or "faster_whisper")
        c.whisper_model = str(self.cb_whisper_model.currentData() or "small")
        c.whisper_device = str(self.cb_whisper_dev.currentData() or "auto")
        c.whisper_beam_size = int(self.sp_beam.value())
        c.cloud_stt_base_url = self.ed_cloud_stt_url.text().strip()
        c.cloud_stt_model = self.ed_cloud_stt_model.text().strip()

        c.translate_provider = str(self.cb_tr_provider.currentData() or "quick_web")
        c.translation_style = str(self.cb_tr_style.currentData() or "natural")
        c.context_turns = int(self.sp_ctx_turns.value())
        c.gemini_model = self.ed_gemini_model.text().strip() or "gemini-2.5-flash-lite"
        c.openai_model = self.ed_openai_model.text().strip() or "gpt-4o-mini"
        c.groq_model = self.ed_groq_model.text().strip() or "llama-3.3-70b-versatile"
        c.ollama_base_url = self.ed_ollama_url.text().strip() or "http://localhost:11434/v1"
        c.ollama_model = self.ed_ollama_model.text().strip() or "qwen2.5:7b"
        c.custom_base_url = self.ed_custom_url.text().strip()
        c.custom_model = self.ed_custom_model.text().strip()

        c.tts_enabled = self.chk_tts_enabled.isChecked()
        c.tts_provider = str(self.cb_tts_provider.currentData() or "edge_tts")
        c.tts_voice = str(self.cb_voice.currentData() or "uk-UA-PolinaNeural")
        c.tts_rate = self.sl_rate.value() / 100.0
        c.tts_volume = self.sl_vol.value() / 100.0
        c.tts_pitch_hz = int(self.sp_pitch.value())
        c.tts_auto_speedup = self.chk_auto_speedup.isChecked()
        c.tts_offline_fallback = self.chk_offline_fallback.isChecked()

        c.minimize_to_tray = self.chk_tray.isChecked()
        c.save_history = self.chk_history.isChecked()
        c.overlay_opacity = self.sl_ov_opacity.value() / 100.0
        c.overlay_show_source = self.chk_ov_src.isChecked()
        c.overlay_font_size = int(self.sp_ov_font.value())
        c.hotkey_toggle = self.ed_hk_toggle.text().strip()
        c.hotkey_mute = self.ed_hk_mute.text().strip()
        c.hotkey_overlay = self.ed_hk_overlay.text().strip()
        return c

    def _on_test_voice(self) -> None:
        self._apply_to_config()
        self.test_voice_requested.emit()

    def save(self) -> None:
        # Save only non-empty secret inputs into Windows Credential Manager
        for edit, name in (
            (self.ed_gemini_key, "gemini_api_key"),
            (self.ed_openai_key, "openai_api_key"),
            (self.ed_groq_key, "groq_api_key"),
            (self.ed_custom_key, "custom_api_key"),
            (self.ed_stt_key, "stt_api_key"),
        ):
            val = edit.text().strip()
            if val:
                set_secret(name, val)
        self._update_key_placeholders()

        updated = self._apply_to_config()
        self.settings_saved.emit(updated)
        self.lbl_saved.setText("✓ Збережено")
        # Clear badge after 2.5 s safely via QTimer
        from PySide6.QtCore import QTimer

        QTimer.singleShot(2500, lambda: self.lbl_saved.setText(""))
