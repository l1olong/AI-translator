"""Factory for pluggable TTS providers."""

from __future__ import annotations

from voxflow.config import AppConfig
from voxflow.tts.base import TTSProvider
from voxflow.tts.edge_tts_provider import EdgeTTSProvider
from voxflow.tts.sapi_tts_provider import SapiTTSProvider


def create_tts_provider(cfg: AppConfig) -> TTSProvider:
    if cfg.tts_provider == "sapi":
        return SapiTTSProvider()
    return EdgeTTSProvider()
