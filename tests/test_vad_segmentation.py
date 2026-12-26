"""Verify Silero VAD ONNX loading and SmartSpeechSegmenter endpointing logic."""

from __future__ import annotations

import numpy as np

from voxflow.audio.capture import FRAME_SAMPLES
from voxflow.audio.vad import SmartSpeechSegmenter


def main() -> None:
    seg = SmartSpeechSegmenter(
        vad_mode="silero",
        silence_end_ms=512,
        min_speech_ms=256,
        soft_max_ms=2000,
        hard_max_ms=3000,
        pre_roll_ms=160,
    )
    print(f"Silero VAD loaded: {seg.using_silero}")
    assert seg.using_silero, "Expected bundled Silero VAD ONNX to load!"

    # Test energy fallback segmentation cleanly
    eseg = SmartSpeechSegmenter(
        vad_mode="energy",
        energy_threshold=0.05,
        silence_end_ms=320,
        min_speech_ms=200,
        soft_max_ms=1600,
        hard_max_ms=2500,
        pre_roll_ms=128,
    )
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(FRAME_SAMPLES) / 16000.0).astype(np.float32)

    emitted = []
    for _ in range(8):
        s = eseg.process_frame(silence)
        if s:
            emitted.append(s)
    for _ in range(15):  # 480ms speech
        s = eseg.process_frame(tone)
        if s:
            emitted.append(s)
    for _ in range(12):  # 384ms silence -> should emit!
        s = eseg.process_frame(silence)
        if s:
            emitted.append(s)

    assert len(emitted) == 1, f"Expected 1 emitted segment, got {len(emitted)}"
    assert emitted[0].reason == "pause", f"Expected pause reason, got {emitted[0].reason}"
    assert emitted[0].duration_s >= 0.8, f"Expected pre-roll included duration >= 0.8s, got {emitted[0].duration_s}"
    print(f"Energy segmenter emitted: duration={emitted[0].duration_s:.2f}s, reason={emitted[0].reason}")

    # Test hard_max cap for nonstop audio
    emitted2 = []
    for _ in range(90):  # ~2.88s continuous
        s = eseg.process_frame(tone)
        if s:
            emitted2.append(s)
    assert len(emitted2) >= 1 and emitted2[0].reason == "hard_max", f"Expected hard_max cut, got {emitted2}"
    print(f"Hard-max cap emitted: duration={emitted2[0].duration_s:.2f}s, reason={emitted2[0].reason}")
    print("OK: VAD & smart segmentation tests passed.")


if __name__ == "__main__":
    main()
