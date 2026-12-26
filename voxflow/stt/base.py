"""Abstract base class for pluggable STT providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class STTResult:
    text: str
    language: str
    language_prob: float
    duration_s: float = 0.0
    latency_ms: float = 0.0


class STTProvider(ABC):
    label: str = "STT"
    requires_internet: bool = False

    @abstractmethod
    def load(self, on_progress=None) -> None:
        """Prepare/warm up the model."""

    @abstractmethod
    def transcribe(self, audio_16k: np.ndarray, source_lang: str = "auto") -> STTResult:
        """Transcribe 16 kHz mono float32 audio in memory."""

    def unload(self) -> None:
        """Release model resources."""
