"""Persistent application configuration stored in %APPDATA%\\VoxFlowUA\\config.json."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def get_app_data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    path = Path(base) / "VoxFlowUA"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    path = get_app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


CONFIG_PATH = get_app_data_dir() / "config.json"


@dataclass
class AppConfig:
    # Languages
    source_lang: str = "auto"  # "auto" | "en" | "de" | ...
    target_lang: str = "uk"
    auto_filter_target_lang: bool = True  # skip audio already in target_lang (prevents self-echo)
    min_lang_prob: float = 0.45

    # Audio devices
    capture_device_name: str = ""  # empty = default Windows playback loopback
    playback_device_name: str = ""  # empty = default Windows output device
    echo_guard_enabled: bool = True
    echo_guard_tail_ms: int = 160

    # VAD & Smart Pause Segmentation
    vad_mode: str = "silero"  # "silero" | "energy"
    vad_threshold: float = 0.42
    silence_end_ms: int = 280
    min_speech_ms: int = 240
    soft_max_ms: int = 1800
    hard_max_ms: int = 2800
    pre_roll_ms: int = 160
    energy_threshold: float = 0.012

    # Speech-to-Text
    stt_provider: str = "faster_whisper"  # "faster_whisper" | "openai_whisper"
    whisper_model: str = "base"  # tiny | base | small | medium | large-v3-turbo
    whisper_device: str = "auto"  # auto | cuda | cpu
    whisper_compute_type: str = "auto"  # auto | float16 | int8_float16 | int8
    whisper_beam_size: int = 1  # 1 = fastest greedy (~2x lower latency on GTX 1650/1660)
    cloud_stt_base_url: str = "https://api.groq.com/openai/v1"
    cloud_stt_model: str = "whisper-large-v3-turbo"

    # Translation
    translate_provider: str = "quick_web"  # gemini | openai | groq | ollama | argos | quick_web | custom
    gemini_model: str = "gemini-3.5-flash-lite"
    openai_model: str = "gpt-4o-mini"
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"
    custom_base_url: str = "https://api.openai.com/v1"
    custom_model: str = "gpt-4o-mini"
    context_turns: int = 5
    translation_style: str = "natural"  # "natural" | "literal" | "gaming"

    # TTS
    tts_enabled: bool = True
    tts_provider: str = "edge_tts"  # "edge_tts" | "sapi"
    tts_voice: str = "uk-UA-PolinaNeural"
    tts_rate: float = 1.10  # 0.7 .. 1.8
    tts_volume: float = 0.90  # 0.0 .. 1.5
    tts_pitch_hz: int = 0  # -20 .. +20
    tts_max_queue: int = 2  # drop stale utterances if behind to stay real-time
    tts_auto_speedup: bool = True  # gently speed up when 2+ utterances are queued
    tts_offline_fallback: bool = True

    # UI & Behavior
    minimize_to_tray: bool = True
    start_minimized: bool = False
    overlay_enabled: bool = False
    overlay_opacity: float = 0.88
    overlay_show_source: bool = True
    overlay_font_size: int = 16
    overlay_x: int = -1
    overlay_y: int = -1
    overlay_width: int = 680
    overlay_height: int = 128

    # Global Hotkeys (Windows native RegisterHotKey format)
    hotkey_toggle: str = "Ctrl+Shift+T"
    hotkey_mute: str = "Ctrl+Shift+M"
    hotkey_overlay: str = "Ctrl+Shift+O"

    # History
    save_history: bool = True
    max_history_items: int = 1000

    # Window geometry
    window_width: int = 1080
    window_height: int = 740

    def requires_internet(self) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if self.stt_provider == "openai_whisper":
            reasons.append("Хмарне розпізнавання мовлення (STT)")
        if self.translate_provider in ("gemini", "openai", "groq", "quick_web"):
            reasons.append("Хмарний AI-переклад")
        elif self.translate_provider == "custom" and not any(
            h in self.custom_base_url.lower() for h in ("localhost", "127.0.0.1")
        ):
            reasons.append("Зовнішній API-переклад")
        if self.tts_enabled and self.tts_provider == "edge_tts":
            reasons.append("Природне озвучення Edge TTS")
        return (len(reasons) > 0, reasons)


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    if not path.exists():
        cfg = AppConfig()
        save_config(cfg, path)
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid_keys = {f.name for f in fields(AppConfig)}
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return AppConfig(**filtered)
    except Exception:
        return AppConfig()


def save_config(cfg: AppConfig, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
