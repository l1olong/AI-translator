"""Factory for instantiating pluggable STT providers."""

from __future__ import annotations

from voxflow.config import AppConfig
from voxflow.secrets import get_secret
from voxflow.stt.base import STTProvider
from voxflow.stt.cloud_whisper_stt import CloudWhisperSTT
from voxflow.stt.faster_whisper_stt import FasterWhisperSTT


def create_stt_provider(cfg: AppConfig) -> STTProvider:
    if cfg.stt_provider == "openai_whisper":
        api_key = get_secret("stt_api_key") or get_secret("groq_api_key") or get_secret("openai_api_key")
        return CloudWhisperSTT(
            base_url=cfg.cloud_stt_base_url,
            api_key=api_key,
            model=cfg.cloud_stt_model,
        )
    return FasterWhisperSTT(
        model_size=cfg.whisper_model,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
        beam_size=cfg.whisper_beam_size,
    )
