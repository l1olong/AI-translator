"""Real-time Windows WASAPI loopback audio capture streaming 16kHz mono float32 chunks."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from voxflow.audio.devices import _strip_loopback_suffix
from voxflow.models import AudioDeviceInfo

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32 ms at 16 kHz — ideal for Silero VAD & low latency


def _resample_to_16k(mono: np.ndarray, src_rate: int) -> np.ndarray:
    """Fast streaming linear resampling to 16 kHz mono float32 (zero disk I/O)."""
    if src_rate == TARGET_SAMPLE_RATE or mono.size == 0:
        return mono.astype(np.float32, copy=False)
    # Fast exact decimation for common Windows rates (48000 -> 16000 = 3x, 32000 -> 16000 = 2x)
    if src_rate % TARGET_SAMPLE_RATE == 0:
        factor = src_rate // TARGET_SAMPLE_RATE
        n = (mono.size // factor) * factor
        if n > 0:
            return mono[:n].reshape(-1, factor).mean(axis=1).astype(np.float32)
    out_len = max(1, int(round(mono.size * TARGET_SAMPLE_RATE / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


class WasapiLoopbackCapture:
    """Streams Windows system output audio via WASAPI loopback (no microphone)."""

    def __init__(
        self,
        device_name: str = "",
        on_error: Callable[[str], None] | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        self.device_name = device_name
        self.on_error = on_error
        self.on_level = on_level
        self.frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=250)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_device: AudioDeviceInfo | None = None
        self._level_emit_ts = 0.0
        self._muted = False  # used by echo guard when TTS plays on same device

    @property
    def active_device(self) -> AudioDeviceInfo | None:
        return self._active_device

    def set_echo_muted(self, muted: bool) -> None:
        self._muted = muted

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._drain_queue()
        self._thread = threading.Thread(
            target=self._run_loop, name="WasapiLoopbackCapture", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        self._drain_queue()
        if self.on_level:
            self.on_level(0.0)

    def _drain_queue(self) -> None:
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def _resolve_device(self, pa, pyaudio):
        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_out = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

        if self.device_name:
            target = _strip_loopback_suffix(self.device_name).lower()
            for loopback in pa.get_loopback_device_info_generator():
                clean = _strip_loopback_suffix(str(loopback.get("name", ""))).lower()
                if clean == target or target in clean:
                    return loopback

        # Fallback to loopback matching the default Windows output device
        if not default_out.get("isLoopbackDevice", False):
            for loopback in pa.get_loopback_device_info_generator():
                if default_out["name"] in loopback["name"]:
                    return loopback
        return default_out

    def _run_loop(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            msg = "Бібліотеку PyAudioWPatch не встановлено — захоплення системного звуку недоступне."
            logger.error(msg)
            if self.on_error:
                self.on_error(msg)
            return

        pa = pyaudio.PyAudio()
        stream = None
        try:
            dev_info = self._resolve_device(pa, pyaudio)
            src_rate = int(dev_info.get("defaultSampleRate", 48000))
            channels = max(1, int(dev_info.get("maxInputChannels", 2)))
            dev_index = int(dev_info["index"])
            clean_name = _strip_loopback_suffix(str(dev_info.get("name", "WASAPI Loopback")))
            self._active_device = AudioDeviceInfo(
                id=f"loopback:{dev_index}:{clean_name}",
                name=clean_name,
                kind="loopback",
                sample_rate=src_rate,
                channels=channels,
                hostapi_name="WASAPI Loopback",
                index=dev_index,
            )
            logger.info(
                "Opening WASAPI loopback: %s (%d Hz, %d ch)", clean_name, src_rate, channels
            )

            # Read ~32ms chunks at device rate via non-blocking callback (float32 preferred, fallback int16)
            chunk_frames = max(256, int(src_rate * 0.032))
            raw_pending = np.empty(0, dtype=np.float32)
            pending = np.empty(0, dtype=np.float32)
            last_audio_ts = time.monotonic()
            use_float = True
            exact_factor = src_rate // TARGET_SAMPLE_RATE if (src_rate % TARGET_SAMPLE_RATE == 0) else 0

            def _make_callback(fmt_is_float: bool):
                def _cb(in_data, _frame_count, _time_info, _status):
                    nonlocal raw_pending, pending, last_audio_ts
                    if self._stop_event.is_set():
                        return (None, pyaudio.paComplete)
                    if not in_data:
                        return (None, pyaudio.paContinue)
                    last_audio_ts = time.monotonic()
                    if fmt_is_float:
                        pcm = np.frombuffer(in_data, dtype=np.float32)
                    else:
                        pcm = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        usable = (pcm.size // channels) * channels
                        if usable == 0:
                            return (None, pyaudio.paContinue)
                        mono = pcm[:usable].reshape(-1, channels).mean(axis=1)
                    else:
                        mono = pcm

                    if exact_factor > 1:
                        combined = np.concatenate([raw_pending, mono]) if raw_pending.size else mono
                        n = (combined.size // exact_factor) * exact_factor
                        raw_pending = combined[n:].copy() if n < combined.size else np.empty(0, dtype=np.float32)
                        if n == 0:
                            return (None, pyaudio.paContinue)
                        mono_16k = combined[:n].reshape(-1, exact_factor).mean(axis=1).astype(np.float32)
                    else:
                        mono_16k = _resample_to_16k(mono, src_rate)

                    now = time.monotonic()
                    if self.on_level and (now - self._level_emit_ts) >= 0.05:
                        rms = float(np.sqrt(np.mean(np.square(mono_16k)))) if mono_16k.size else 0.0
                        level = min(1.0, max(0.0, (rms * 7.5) ** 0.7))
                        self.on_level(0.0 if self._muted else level)
                        self._level_emit_ts = now

                    if self._muted:
                        mono_16k = np.zeros_like(mono_16k)

                    pending = np.concatenate([pending, mono_16k]) if pending.size else mono_16k
                    while pending.size >= FRAME_SAMPLES:
                        frame = pending[:FRAME_SAMPLES].copy()
                        pending = pending[FRAME_SAMPLES:]
                        try:
                            self.frame_queue.put_nowait(frame)
                        except queue.Full:
                            try:
                                self.frame_queue.get_nowait()
                            except queue.Empty:
                                pass
                            try:
                                self.frame_queue.put_nowait(frame)
                            except queue.Full:
                                pass
                    return (None, pyaudio.paContinue)

                return _cb

            def _open_stream(fmt, fmt_is_float: bool):
                return pa.open(
                    format=fmt,
                    channels=channels,
                    rate=src_rate,
                    input=True,
                    input_device_index=dev_index,
                    frames_per_buffer=chunk_frames,
                    stream_callback=_make_callback(fmt_is_float),
                )

            try:
                stream = _open_stream(pyaudio.paFloat32, True)
            except Exception:
                use_float = False
                stream = _open_stream(pyaudio.paInt16, False)

            stream.start_stream()
            silence_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            while not self._stop_event.is_set():
                self._stop_event.wait(0.032)
                # Windows WASAPI loopback emits no packets during total silence.
                # Inject zero frames so VAD closes the final sentence cleanly and VU meter decays.
                if (time.monotonic() - last_audio_ts) >= 0.096:
                    if self.on_level:
                        self.on_level(0.0)
                    try:
                        self.frame_queue.put_nowait(silence_frame)
                    except queue.Full:
                        pass
        except Exception as exc:
            msg = f"Помилка захоплення системного аудіо: {exc}"
            logger.exception(msg)
            if self.on_error:
                self.on_error(msg)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()
