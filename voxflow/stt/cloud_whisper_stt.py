"""Cloud Whisper API STT (OpenAI / Groq compatible), encoding WAV strictly in memory."""

from __future__ import annotations

import io
import time
import wave

import httpx
import numpy as np

from voxflow.stt.base import STTProvider, STTResult
from voxflow.stt.faster_whisper_stt import is_hallucination


def _pcm16_wav_bytes(audio_16k: np.ndarray) -> bytes:
    pcm = np.clip(audio_16k, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class CloudWhisperSTT(STTProvider):
    requires_internet = True

    def __init__(self, base_url: str, api_key: str, model: str = "whisper-large-v3-turbo") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.label = f"Cloud STT ({model})"
        self._client = httpx.Client(timeout=15.0)

    def load(self, on_progress=None) -> None:
        if not self.api_key:
            raise ValueError("Не вказано API-ключ для хмарного STT (OpenAI/Groq Whisper).")

    def transcribe(self, audio_16k: np.ndarray, source_lang: str = "auto") -> STTResult:
        if not self.api_key:
            raise ValueError("Не вказано API-ключ для хмарного STT.")
        t0 = time.monotonic()
        wav_bytes = _pcm16_wav_bytes(audio_16k)
        data = {
            "model": self.model,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if source_lang and source_lang != "auto":
            data["language"] = source_lang

        url = f"{self.base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = self._client.post(
            url,
            headers=headers,
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        )
        resp.raise_for_status()
        payload = resp.json()
        text = str(payload.get("text", "")).strip()
        if is_hallucination(text):
            text = ""
        lang = str(payload.get("language", source_lang if source_lang != "auto" else "en")).lower()
        # Normalize full language names returned by OpenAI/Groq verbose_json
        lang_map = {
            "english": "en",
            "ukrainian": "uk",
            "german": "de",
            "polish": "pl",
            "spanish": "es",
            "french": "fr",
            "italian": "it",
            "japanese": "ja",
            "korean": "ko",
            "russian": "ru",
        }
        lang = lang_map.get(lang, lang[:2] if len(lang) > 2 else lang)
        latency_ms = (time.monotonic() - t0) * 1000.0
        return STTResult(
            text=text,
            language=lang,
            language_prob=1.0,
            duration_s=audio_16k.size / 16000.0,
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
