"""Natural neural Ukrainian TTS via Microsoft Edge TTS, decoded strictly in memory with PyAV.

Optimized with a persistent background asyncio loop and optional streaming chunk callback
so playback can start immediately instead of waiting for the full MP3 download.
"""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from collections.abc import Callable

import av
import numpy as np

from voxflow.languages import SUPPORTED_TARGET_LANGUAGES
from voxflow.tts.base import TTSAudio, TTSProvider

logger = logging.getLogger(__name__)


def _decode_mp3_bytes_in_memory(mp3_bytes: bytes, trim_silence: bool = True) -> tuple[np.ndarray, int]:
    """Decode MP3 bytes to mono float32 PCM using PyAV without writing any file."""
    if not mp3_bytes:
        return np.empty(0, dtype=np.float32), 24000
    buf = io.BytesIO(mp3_bytes)
    chunks: list[np.ndarray] = []
    sample_rate = 24000
    with av.open(buf, format="mp3") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return np.empty(0, dtype=np.float32), sample_rate
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
        for frame in container.decode(stream):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray()
                chunks.append(arr[0].astype(np.float32, copy=False) if arr.ndim == 2 else arr.astype(np.float32, copy=False))
        for rframe in resampler.resample(None):
            arr = rframe.to_ndarray()
            chunks.append(arr[0].astype(np.float32, copy=False) if arr.ndim == 2 else arr.astype(np.float32, copy=False))
    if not chunks:
        return np.empty(0, dtype=np.float32), sample_rate
    pcm = np.concatenate(chunks)
    if trim_silence:
        thresh = 0.004
        nonzero = np.where(np.abs(pcm) > thresh)[0]
        if nonzero.size > 0:
            pad = int(sample_rate * 0.03)
            start = max(0, int(nonzero[0]) - pad)
            end = min(pcm.size, int(nonzero[-1]) + pad)
            pcm = pcm[start:end]
    return pcm, sample_rate


def _rate_to_edge_str(rate: float) -> str:
    pct = int(round((max(0.5, min(2.0, rate)) - 1.0) * 100.0))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def _pitch_to_edge_str(pitch_hz: int) -> str:
    p = int(max(-30, min(30, pitch_hz)))
    return f"+{p}Hz" if p >= 0 else f"{p}Hz"


class _AsyncLoopRunner:
    """Keeps a single reusable asyncio event loop on a daemon thread (lower latency on Windows)."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="EdgeTTSLoop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coro, timeout: float):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)


_LOOP_RUNNER: _AsyncLoopRunner | None = None
_RUNNER_LOCK = threading.Lock()


def _get_runner() -> _AsyncLoopRunner:
    global _LOOP_RUNNER
    with _RUNNER_LOCK:
        if _LOOP_RUNNER is None:
            _LOOP_RUNNER = _AsyncLoopRunner()
        return _LOOP_RUNNER


class EdgeTTSProvider(TTSProvider):
    requires_internet = True
    label = "Edge Neural TTS"

    def __init__(self, timeout_s: float = 12.0) -> None:
        self.timeout_s = timeout_s

    async def _fetch_mp3(self, text: str, voice: str, rate_str: str, pitch_str: str) -> bytes:
        import edge_tts

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate_str,
            pitch=pitch_str,
        )
        audio_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    audio_bytes.extend(data)
        return bytes(audio_bytes)

    def synthesize(self, text: str, voice: str = "uk-UA-PolinaNeural", rate: float = 1.0, pitch_hz: int = 0) -> TTSAudio:
        clean = text.strip()
        if not clean:
            return TTSAudio(pcm=np.empty(0, dtype=np.float32), sample_rate=24000, latency_ms=0.0)
        t0 = time.monotonic()
        rate_str = _rate_to_edge_str(rate)
        pitch_str = _pitch_to_edge_str(pitch_hz)
        mp3_bytes = _get_runner().run(
            self._fetch_mp3(clean, voice, rate_str, pitch_str),
            timeout=self.timeout_s,
        )
        pcm, sr = _decode_mp3_bytes_in_memory(mp3_bytes)
        latency_ms = (time.monotonic() - t0) * 1000.0
        return TTSAudio(pcm=pcm, sample_rate=sr, latency_ms=latency_ms)

    def synthesize_stream_mp3(
        self,
        text: str,
        voice: str = "uk-UA-PolinaNeural",
        rate: float = 1.0,
        pitch_hz: int = 0,
        on_pcm_chunk: Callable[[np.ndarray, int], None] | None = None,
    ) -> TTSAudio:
        """Stream MP3 audio and emit decoded PCM chunks as soon as data arrives (low TTFA)."""
        clean = text.strip()
        if not clean:
            return TTSAudio(pcm=np.empty(0, dtype=np.float32), sample_rate=24000, latency_ms=0.0)
        t0 = time.monotonic()
        first_chunk_ms = 0.0
        rate_str = _rate_to_edge_str(rate)
        pitch_str = _pitch_to_edge_str(pitch_hz)

        async def _stream_run() -> tuple[int, float]:
            nonlocal first_chunk_ms
            import edge_tts

            communicate = edge_tts.Communicate(
                text=clean, voice=voice, rate=rate_str, pitch=pitch_str
            )
            buf = bytearray()
            total_samples = 0
            # Emit decoded batches once ~10KB of MP3 frames arrive for crisp low-latency playback
            codec = av.CodecContext.create("mp3", "r")
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=24000)

            def _decode_available(data: bytes) -> np.ndarray:
                out_chunks: list[np.ndarray] = []
                for packet in codec.parse(data):
                    for frame in codec.decode(packet):
                        for rframe in resampler.resample(frame):
                            arr = rframe.to_ndarray()
                            out_chunks.append(arr[0].astype(np.float32, copy=False) if arr.ndim == 2 else arr.astype(np.float32, copy=False))
                return np.concatenate(out_chunks) if out_chunks else np.empty(0, dtype=np.float32)

            async for chunk in communicate.stream():
                if chunk.get("type") != "audio":
                    continue
                data = chunk.get("data")
                if not data:
                    continue
                buf.extend(data)
                if len(buf) >= 2400:
                    pcm = _decode_available(bytes(buf))
                    buf.clear()
                    if pcm.size > 0:
                        if first_chunk_ms <= 0:
                            first_chunk_ms = (time.monotonic() - t0) * 1000.0
                        total_samples += pcm.size
                        if on_pcm_chunk:
                            on_pcm_chunk(pcm, 24000)
            if buf:
                pcm = _decode_available(bytes(buf))
                if pcm.size > 0:
                    if first_chunk_ms <= 0:
                        first_chunk_ms = (time.monotonic() - t0) * 1000.0
                    total_samples += pcm.size
                    if on_pcm_chunk:
                        on_pcm_chunk(pcm, 24000)
            return total_samples, first_chunk_ms

        total_samples, ttfa = _get_runner().run(_stream_run(), timeout=self.timeout_s)
        latency_ms = ttfa if ttfa > 0 else (time.monotonic() - t0) * 1000.0
        return TTSAudio(pcm=np.empty(0, dtype=np.float32), sample_rate=24000, latency_ms=latency_ms)

    @staticmethod
    def list_voices(target_lang: str = "uk") -> list[tuple[str, str]]:
        spec = SUPPORTED_TARGET_LANGUAGES.get(target_lang)
        if spec and spec.default_edge_voices:
            return list(spec.default_edge_voices)
        return list(SUPPORTED_TARGET_LANGUAGES["uk"].default_edge_voices)
