"""End-to-end smoke test measuring real-time warm streaming latency:
Synthetic EN speech -> Silero VAD -> faster-whisper (CUDA) -> EN->UK Translate -> Streaming Edge TTS.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from voxflow.audio.capture import FRAME_SAMPLES
from voxflow.audio.vad import SmartSpeechSegmenter
from voxflow.history import HistoryStore
from voxflow.models import LatencyMetrics, TranslationItem
from voxflow.secrets import get_secret, set_secret
from voxflow.stt.faster_whisper_stt import FasterWhisperSTT, detect_best_device
from voxflow.translate.quick_web import QuickWebTranslator
from voxflow.tts.edge_tts_provider import EdgeTTSProvider


def _resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return pcm.astype(np.float32)
    out_len = max(1, int(round(pcm.size * dst_sr / float(src_sr))))
    x0 = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
    x1 = np.linspace(0.0, 1.0, out_len, endpoint=False)
    return np.interp(x1, x0, pcm).astype(np.float32)


def main() -> None:
    dev, comp = detect_best_device()
    print(f"Detected Whisper best device: {dev} / {comp}")

    tts = EdgeTTSProvider()
    phrases = [
        "Hey everyone, welcome back to the stream!",
        "Watch out, there are two players pushing from the left side right now.",
    ]

    stt = FasterWhisperSTT(model_size="small", device="auto", compute_type="auto", beam_size=1)
    stt.load(on_progress=lambda m: print(f"  [STT] {m}"))
    tr = QuickWebTranslator()

    for idx, phrase in enumerate(phrases, 1):
        en_audio = tts.synthesize(phrase, voice="en-US-GuyNeural", rate=1.0)
        en_16k = _resample_linear(en_audio.pcm, en_audio.sample_rate, 16000)

        seg = SmartSpeechSegmenter(vad_mode="silero", silence_end_ms=480, min_speech_ms=300)
        stream = np.concatenate([np.zeros(4800, dtype=np.float32), en_16k, np.zeros(11200, dtype=np.float32)])
        found = []
        for i in range(0, len(stream) - FRAME_SAMPLES, FRAME_SAMPLES):
            s = seg.process_frame(stream[i : i + FRAME_SAMPLES])
            if s is not None:
                found.append(s)
        assert found, f"VAD failed on phrase {idx}"

        stt_res = stt.transcribe(found[0].audio, source_lang="auto")
        assert stt_res.text and stt_res.language == "en"

        tr_res = tr.translate(stt_res.text, source_lang="en", target_lang="uk")
        assert tr_res.text

        chunks_count = 0
        total_samples = 0

        def _on_chunk(pcm_c: np.ndarray, _sr: int) -> None:
            nonlocal chunks_count, total_samples
            chunks_count += 1
            total_samples += pcm_c.size

        ttfa_res = tts.synthesize_stream_mp3(
            tr_res.text, voice="uk-UA-PolinaNeural", rate=1.10, on_pcm_chunk=_on_chunk
        )
        assert chunks_count > 0 and total_samples > 1000
        total_s = (stt_res.latency_ms + tr_res.latency_ms + ttfa_res.latency_ms) / 1000.0
        tag = "COLD" if idx == 1 else "WARM"
        print(
            f"[{tag} #{idx}] STT={stt_res.latency_ms:.0f}ms | AI={tr_res.latency_ms:.0f}ms | "
            f"TTS_TTFA={ttfa_res.latency_ms:.0f}ms ({chunks_count} chunks, {total_samples/24000:.2f}s PCM) | "
            f"TOTAL={total_s:.2f}s"
        )
        print(f"   EN: {stt_res.text}")
        print(f"   UK: {tr_res.text}")

    tr.close()

    with tempfile.TemporaryDirectory() as td:
        h = HistoryStore(db_path=Path(td) / "hist.db")
        h.add(
            TranslationItem(
                source_text="stream test",
                translated_text="тест стріму",
                source_lang="en",
                target_lang="uk",
                latency=LatencyMetrics(stt_ms=200, translate_ms=150, tts_ms=400),
                provider_label="test",
            )
        )
        assert len(h.query("stream")) == 1
        print("History SQLite round-trip + clean file close: OK")

    set_secret("__voxflow_test_key__", "demo-secret-1234")
    assert get_secret("__voxflow_test_key__") == "demo-secret-1234"
    set_secret("__voxflow_test_key__", "")
    print("Windows Credential Manager (DPAPI) round-trip: OK")
    print("OK: Full warm streaming end-to-end test PASSED!")


if __name__ == "__main__":
    main()
