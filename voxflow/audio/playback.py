"""Non-blocking audio playback queue for synthesized Ukrainian speech (in-memory PCM)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from voxflow.audio.devices import find_output_by_name

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    pcm: np.ndarray  # float32 mono or stereo in [-1, 1]
    sample_rate: int
    utterance_id: int = 0


def _resample_pcm(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1D or 2D float32 PCM from src_rate to dst_rate cleanly in memory."""
    if src_rate == dst_rate or pcm.size == 0 or src_rate <= 0 or dst_rate <= 0:
        return pcm.astype(np.float32, copy=False)
    n_in = pcm.shape[0]
    n_out = max(1, int(round(n_in * dst_rate / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=n_in, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    if pcm.ndim == 1:
        return np.interp(x_new, x_old, pcm).astype(np.float32)
    cols = [np.interp(x_new, x_old, pcm[:, ch]) for ch in range(pcm.shape[1])]
    return np.column_stack(cols).astype(np.float32)


class AudioPlayer:
    """Streams PCM audio buffers to the selected Windows output device without disk writes."""

    def __init__(
        self,
        output_device_name: str = "",
        volume: float = 0.9,
        max_queue: int = 2,
        on_speaking_changed: Callable[[bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.output_device_name = output_device_name
        self.volume = volume
        self.max_queue = max(1, max_queue)
        self.on_speaking_changed = on_speaking_changed
        self.on_error = on_error

        self._queue: queue.Queue[AudioChunk | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._interrupt_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_speaking = False
        self._active_utterance_id: int = 0
        self._last_speak_end_ts = 0.0
        self._lock = threading.Lock()

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def pending_count(self) -> int:
        """Count distinct queued utterances waiting to be spoken (not raw audio chunks)."""
        with self._queue.mutex:
            ids = {
                c.utterance_id
                for c in self._queue.queue
                if c is not None and c.utterance_id != self._active_utterance_id
            }
            return len(ids)

    def ms_since_last_speech(self) -> float:
        if self._is_speaking:
            return 0.0
        if self._last_speak_end_ts <= 0.0:
            return 999999.0
        return (time.monotonic() - self._last_speak_end_ts) * 1000.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._interrupt_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="AudioPlayer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._interrupt_event.set()
        self.clear()
        self._queue.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._set_speaking(False)

    def clear(self) -> None:
        """Drop all pending audio and interrupt the currently playing clip."""
        self._interrupt_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def enqueue(self, pcm: np.ndarray, sample_rate: int, utterance_id: int = 0) -> None:
        if pcm.size == 0 or sample_rate <= 0:
            return
        # Drop stale older utterances ONLY (never drop chunks belonging to the same streaming utterance!)
        if utterance_id == 0:
            while self._queue.qsize() >= self.max_queue:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        else:
            with self._queue.mutex:
                # Never drop remaining chunks of the currently playing utterance (prevents mid-sentence cutoff!)
                # Only drop unstarted queued utterances if backlog exceeds max_queue.
                active_id = self._active_utterance_id
                droppable_ids = list(dict.fromkeys(
                    c.utterance_id
                    for c in self._queue.queue
                    if c is not None and c.utterance_id != utterance_id and c.utterance_id != active_id
                ))
                while len(droppable_ids) >= self.max_queue:
                    drop_id = droppable_ids.pop(0)
                    new_dq = type(self._queue.queue)(
                        c for c in self._queue.queue if c is None or c.utterance_id != drop_id
                    )
                    self._queue.queue = new_dq
        self._queue.put(AudioChunk(pcm=pcm.astype(np.float32, copy=False), sample_rate=sample_rate, utterance_id=utterance_id))

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.5, float(volume)))

    def set_device(self, device_name: str) -> None:
        with self._lock:
            self.output_device_name = device_name

    def _set_speaking(self, speaking: bool) -> None:
        if self._is_speaking == speaking:
            return
        self._is_speaking = speaking
        if not speaking:
            self._last_speak_end_ts = time.monotonic()
        if self.on_speaking_changed:
            try:
                self.on_speaking_changed(speaking)
            except Exception:
                pass

    def _resolve_sd_device(self) -> tuple[int | None, int, int]:
        with self._lock:
            name = self.output_device_name
        dev = find_output_by_name(name)
        if dev is None:
            return None, 2, 48000
        return dev.index, max(1, min(2, dev.channels)), int(dev.sample_rate or 48000)

    @staticmethod
    def _pick_supported_rate(sd, device_idx: int | None, channels: int, preferred: int, device_rate: int) -> int:
        """Choose a sample rate supported by the Windows output device (WASAPI typically requires 48000/44100)."""
        candidates = []
        for r in (device_rate, preferred, 48000, 44100):
            if r > 0 and r not in candidates:
                candidates.append(r)
        for rate in candidates:
            try:
                sd.check_output_settings(
                    device=device_idx,
                    channels=channels,
                    samplerate=rate,
                    dtype="float32",
                )
                return rate
            except Exception:
                continue
        return device_rate if device_rate > 0 else 48000

    def _run_loop(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            if self.on_error:
                self.on_error("sounddevice не встановлено — озвучення недоступне.")
            return

        block_samples = 1024
        stream = None
        stream_key: tuple[int | None, int, int] | None = None

        def _close_stream() -> None:
            nonlocal stream, stream_key
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                stream = None
                stream_key = None

        try:
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.35)
                except queue.Empty:
                    _close_stream()
                    self._active_utterance_id = 0
                    if self._is_speaking:
                        self._set_speaking(False)
                    continue
                if item is None or self._stop_event.is_set():
                    break

                self._interrupt_event.clear()
                self._active_utterance_id = item.utterance_id

                try:
                    device_idx, out_channels, dev_rate = self._resolve_sd_device()
                    out_rate = self._pick_supported_rate(
                        sd, device_idx, out_channels, item.sample_rate, dev_rate
                    )

                    pcm = item.pcm
                    if item.sample_rate != out_rate:
                        pcm = _resample_pcm(pcm, item.sample_rate, out_rate)

                    if pcm.ndim == 1:
                        if out_channels == 2:
                            pcm = np.column_stack([pcm, pcm])
                        else:
                            pcm = pcm.reshape(-1, 1)
                    elif pcm.shape[1] == 1 and out_channels == 2:
                        pcm = np.repeat(pcm, 2, axis=1)
                    elif pcm.shape[1] > out_channels:
                        pcm = pcm[:, :out_channels]

                    desired_key = (device_idx, pcm.shape[1], out_rate)
                    if stream is None or stream_key != desired_key:
                        _close_stream()
                        stream = sd.OutputStream(
                            samplerate=out_rate,
                            channels=pcm.shape[1],
                            dtype="float32",
                            device=device_idx,
                            blocksize=block_samples,
                        )
                        stream.start()
                        stream_key = desired_key

                    self._set_speaking(True)
                    pos = 0
                    total = pcm.shape[0]
                    while pos < total and not self._stop_event.is_set() and not self._interrupt_event.is_set():
                        end = min(total, pos + block_samples)
                        chunk = np.clip(pcm[pos:end] * self.volume, -1.0, 1.0)
                        stream.write(chunk)
                        pos = end

                    if self._interrupt_event.is_set():
                        _close_stream()
                except Exception as exc:
                    _close_stream()
                    logger.warning("Playback error: %s", exc)
                    if self.on_error:
                        self.on_error(f"Помилка відтворення звуку: {exc}")
                finally:
                    if self._queue.empty():
                        self._active_utterance_id = 0
                        self._set_speaking(False)
        finally:
            _close_stream()
            self._active_utterance_id = 0
            self._set_speaking(False)
