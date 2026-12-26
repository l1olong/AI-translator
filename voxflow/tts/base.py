"""Abstract base class for TTS providers returning in-memory PCM buffers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TTSAudio:
    pcm: np.ndarray  # float32 mono in [-1, 1]
    sample_rate: int
    latency_ms: float


class TTSProvider(ABC):
    label: str = "TTS"
    requires_internet: bool = False

    @abstractmethod
    def synthesize(self, text: str, voice: str, rate: float = 1.0, pitch_hz: int = 0) -> TTSAudio:
        """Synthesize text strictly in memory and return float32 mono PCM."""

    @staticmethod
    def list_voices(target_lang: str = "uk") -> list[tuple[str, str]]:
        return []
