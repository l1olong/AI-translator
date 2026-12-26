"""Offline Windows SAPI5 TTS fallback using pyttsx3 + in-memory temporary pipe."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
import wave

import numpy as np

from voxflow.tts.base import TTSAudio, TTSProvider

logger = logging.getLogger(__name__)


def _read_wav_as_float32(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    if n_channels > 1:
        usable = (pcm.size // n_channels) * n_channels
        pcm = pcm[:usable].reshape(-1, n_channels).mean(axis=1)
    return pcm, sr


class SapiTTSProvider(TTSProvider):
    requires_internet = False
    label = "Windows SAPI5 (офлайн)"

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def synthesize(self, text: str, voice: str = "", rate: float = 1.0, pitch_hz: int = 0) -> TTSAudio:
        clean = text.strip()
        if not clean:
            return TTSAudio(pcm=np.empty(0, dtype=np.float32), sample_rate=22050, latency_ms=0.0)
        t0 = time.monotonic()
        tmp_path = ""
        try:
            import pyttsx3

            with self._lock:
                # COM requires initialization on worker threads
                try:
                    import pythoncom

                    pythoncom.CoInitialize()
                except Exception:
                    pass
                engine = pyttsx3.init("sapi5")
                engine.setProperty("rate", int(round(175 * max(0.6, min(2.0, rate)))))
                if voice:
                    for v in engine.getProperty("voices") or []:
                        if voice.lower() in str(v.id).lower() or voice.lower() in str(v.name).lower():
                            engine.setProperty("voice", v.id)
                            break
                fd, tmp_path = tempfile.mkstemp(prefix="voxflow_sapi_", suffix=".wav")
                os.close(fd)
                engine.save_to_file(clean, tmp_path)
                engine.runAndWait()
                engine.stop()
            pcm, sr = _read_wav_as_float32(tmp_path)
            latency_ms = (time.monotonic() - t0) * 1000.0
            return TTSAudio(pcm=pcm, sample_rate=sr, latency_ms=latency_ms)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def list_voices(target_lang: str = "uk") -> list[tuple[str, str]]:
        voices: list[tuple[str, str]] = []
        try:
            import pyttsx3

            engine = pyttsx3.init("sapi5")
            for v in engine.getProperty("voices") or []:
                vid = str(v.id)
                vname = str(v.name)
                voices.append((vid, vname))
            engine.stop()
        except Exception as exc:
            logger.debug("Could not list SAPI voices: %s", exc)
        return voices
