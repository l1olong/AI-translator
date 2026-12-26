"""Streaming Voice Activity Detection (Silero VAD ONNX + adaptive energy fallback)
and smart pause endpointing for low-latency sentence-level translation.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voxflow.audio.capture import FRAME_SAMPLES, TARGET_SAMPLE_RATE

logger = logging.getLogger(__name__)


def _find_bundled_silero_onnx() -> Path | None:
    """Locate Silero VAD ONNX bundled inside faster-whisper assets (no extra download!)."""
    try:
        import faster_whisper

        assets = Path(faster_whisper.__file__).resolve().parent / "assets"
        for name in ("silero_vad_v6.onnx", "silero_vad.onnx"):
            candidate = assets / name
            if candidate.exists():
                return candidate
        for candidate in assets.glob("silero*.onnx"):
            return candidate
    except Exception as exc:
        logger.debug("Could not inspect faster_whisper assets for Silero ONNX: %s", exc)
    return None


class SileroStreamDetector:
    """Lightweight frame-by-frame Silero VAD runner via onnxruntime."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._session = None
        self._available = False
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sr = np.array(TARGET_SAMPLE_RATE, dtype=np.int64)
        self._is_v5_plus = True
        self._context = np.zeros((1, 64), dtype=np.float32)

        path = model_path or _find_bundled_silero_onnx()
        if path is None or not path.exists():
            return

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            input_names = [i.name for i in self._session.get_inputs()]
            self._is_v5_plus = "state" in input_names
            self._available = True
            logger.info("Loaded Silero VAD ONNX from %s (v5+=%s)", path.name, self._is_v5_plus)
        except Exception as exc:
            logger.warning("Silero VAD ONNX unavailable, falling back to energy VAD: %s", exc)
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def reset(self) -> None:
        self._state.fill(0.0)
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)

    def speech_prob(self, frame_512: np.ndarray) -> float:
        if not self._available or self._session is None:
            return 0.0
        if frame_512.size != FRAME_SAMPLES:
            return 0.0
        x = frame_512.astype(np.float32, copy=False).reshape(1, -1)
        try:
            if self._is_v5_plus:
                x_ctx = np.concatenate([self._context, x], axis=1)
                out, state = self._session.run(
                    None, {"input": x_ctx, "state": self._state, "sr": self._sr}
                )
                self._state = state
                self._context = x[:, -64:]
                return float(out[0][0])
            else:
                out, h, c = self._session.run(
                    None, {"input": x, "h": self._h, "c": self._c, "sr": self._sr}
                )
                self._h = h
                self._c = c
                return float(out[0][0])
        except Exception as exc:
            logger.debug("Silero inference error: %s", exc)
            self._available = False
            return 0.0


@dataclass
class SpeechSegment:
    audio: np.ndarray  # 16kHz mono float32
    duration_s: float
    wait_ms: float
    reason: str  # "pause" | "soft_max" | "hard_max" | "flush"


class SmartSpeechSegmenter:
    """Streaming endpointing segmenter that forms natural phrases with low latency.

    Combines Silero VAD neural speech detection (with adaptive RMS fallback) plus:
    - pre-roll buffer so opening consonants are never clipped
    - smart natural pause endpointing (default ~580ms)
    - soft-max cut on brief micro-pauses for long continuous monologues (1-3s feel)
    - hard-max safety cap so streams never stall translation
    """

    def __init__(
        self,
        vad_mode: str = "silero",
        vad_threshold: float = 0.42,
        energy_threshold: float = 0.012,
        silence_end_ms: int = 580,
        min_speech_ms: int = 380,
        soft_max_ms: int = 4800,
        hard_max_ms: int = 7500,
        pre_roll_ms: int = 280,
    ) -> None:
        self.frame_ms = (FRAME_SAMPLES / TARGET_SAMPLE_RATE) * 1000.0  # 32 ms
        self.vad_mode = vad_mode
        self.vad_threshold = vad_threshold
        self.energy_threshold = energy_threshold
        self.silence_end_ms = silence_end_ms
        self.min_speech_ms = min_speech_ms
        self.soft_max_ms = soft_max_ms
        self.hard_max_ms = hard_max_ms
        self.pre_roll_ms = pre_roll_ms

        self._silero = SileroStreamDetector() if vad_mode == "silero" else None
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, int(round(pre_roll_ms / self.frame_ms))))
        self._active_frames: list[np.ndarray] = []
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._speech_start_ts = 0.0
        self._noise_floor = 0.003

    @property
    def using_silero(self) -> bool:
        return bool(self._silero and self._silero.available)

    def update_params(
        self,
        vad_threshold: float | None = None,
        energy_threshold: float | None = None,
        silence_end_ms: int | None = None,
        min_speech_ms: int | None = None,
        soft_max_ms: int | None = None,
        hard_max_ms: int | None = None,
    ) -> None:
        if vad_threshold is not None:
            self.vad_threshold = vad_threshold
        if energy_threshold is not None:
            self.energy_threshold = energy_threshold
        if silence_end_ms is not None:
            self.silence_end_ms = silence_end_ms
        if min_speech_ms is not None:
            self.min_speech_ms = min_speech_ms
        if soft_max_ms is not None:
            self.soft_max_ms = soft_max_ms
        if hard_max_ms is not None:
            self.hard_max_ms = hard_max_ms

    def reset(self) -> None:
        self._pre_roll.clear()
        self._active_frames.clear()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        if self._silero:
            self._silero.reset()

    def _is_speech(self, frame: np.ndarray) -> tuple[bool, float]:
        rms = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0
        if self._silero and self._silero.available and self.vad_mode == "silero":
            # Skip silent zero-filled echo-guard frames cheaply
            if rms < 0.0008:
                return False, 0.0
            prob = self._silero.speech_prob(frame)
            return prob >= self.vad_threshold, prob
        # Adaptive energy VAD fallback
        if not self._in_speech:
            self._noise_floor = 0.96 * self._noise_floor + 0.04 * min(rms, 0.02)
        dyn_thresh = max(self.energy_threshold, self._noise_floor * 2.8)
        return rms >= dyn_thresh, min(1.0, rms / max(dyn_thresh, 1e-5))

    def process_frame(self, frame: np.ndarray) -> SpeechSegment | None:
        is_speech, _ = self._is_speech(frame)

        if not self._in_speech:
            self._pre_roll.append(frame)
            if is_speech:
                self._in_speech = True
                self._active_frames = list(self._pre_roll)
                self._pre_roll.clear()
                self._speech_ms = self.frame_ms
                self._silence_ms = 0.0
                self._total_ms = len(self._active_frames) * self.frame_ms
                self._speech_start_ts = time.monotonic()
            return None

        # Currently inside a speech phrase
        self._active_frames.append(frame)
        self._total_ms += self.frame_ms
        if is_speech:
            self._speech_ms += self.frame_ms
            self._silence_ms = 0.0
        else:
            self._silence_ms += self.frame_ms

        # 1. Natural pause endpoint
        if self._silence_ms >= self.silence_end_ms:
            if self._speech_ms >= self.min_speech_ms:
                return self._emit("pause")
            self._cancel()
            return None

        # 2. Soft max: cut on a short micro-pause (>= 120 ms) to maintain low real-time latency
        if self._total_ms >= self.soft_max_ms and self._silence_ms >= 120.0:
            if self._speech_ms >= self.min_speech_ms:
                return self._emit("soft_max")
            self._cancel()
            return None

        # 3. Hard max: prevent starvation during nonstop commentary
        if self._total_ms >= self.hard_max_ms:
            return self._emit("hard_max")

        return None

    def flush(self) -> SpeechSegment | None:
        if self._in_speech and self._speech_ms >= self.min_speech_ms:
            return self._emit("flush")
        self._cancel()
        return None

    def _emit(self, reason: str) -> SpeechSegment:
        audio = np.concatenate(self._active_frames).astype(np.float32, copy=False)
        duration_s = audio.size / float(TARGET_SAMPLE_RATE)
        wait_ms = max(0.0, (time.monotonic() - self._speech_start_ts) * 1000.0)
        self._active_frames.clear()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        return SpeechSegment(audio=audio, duration_s=duration_s, wait_ms=wait_ms, reason=reason)

    def _cancel(self) -> None:
        self._active_frames.clear()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
