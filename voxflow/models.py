"""Core domain models and state enums for VoxFlow UA."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class AppState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    RECOGNIZING = "recognizing"
    TRANSLATING = "translating"
    SPEAKING = "speaking"
    ERROR = "error"

    @property
    def label_uk(self) -> str:
        return {
            AppState.IDLE: "Очікування",
            AppState.LISTENING: "Прослуховування",
            AppState.RECOGNIZING: "Розпізнавання",
            AppState.TRANSLATING: "Переклад",
            AppState.SPEAKING: "Озвучення",
            AppState.ERROR: "Помилка",
        }[self]


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Represents a Windows audio capture (WASAPI loopback) or output device."""

    id: str
    name: str
    kind: str  # "loopback" | "output"
    sample_rate: int
    channels: int
    is_default: bool = False
    hostapi_name: str = ""
    index: int = -1


@dataclass
class LatencyMetrics:
    vad_wait_ms: float = 0.0
    stt_ms: float = 0.0
    translate_ms: float = 0.0
    tts_ms: float = 0.0

    @property
    def total_s(self) -> float:
        return (self.stt_ms + self.translate_ms + self.tts_ms) / 1000.0

    def summary_short(self) -> str:
        parts = []
        if self.stt_ms > 0:
            parts.append(f"STT {self.stt_ms / 1000.0:.2f}с")
        if self.translate_ms > 0:
            parts.append(f"AI {self.translate_ms / 1000.0:.2f}с")
        if self.tts_ms > 0:
            parts.append(f"TTS {self.tts_ms / 1000.0:.2f}с")
        return " · ".join(parts) if parts else "—"


@dataclass
class TranslationItem:
    source_text: str
    translated_text: str
    source_lang: str = "en"
    target_lang: str = "uk"
    lang_prob: float = 1.0
    latency: LatencyMetrics = field(default_factory=LatencyMetrics)
    provider_label: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    created_iso: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    id: int | None = None
