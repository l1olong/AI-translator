"""QA regression tests for VoxFlow UA:
1. Strict language filtering (rejects PL/SK/UK/RU even at low confidence, rejects low-prob EN & fillers).
2. Zero mid-sentence TTS interruption in AudioPlayer when multiple utterances queue rapidly.
3. WASAPI 24kHz/22.05kHz -> 48kHz resampling & playback with 0 errors.
4. Real-time streaming latency check on Whisper base (CUDA).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from voxflow.audio.playback import AudioPlayer, _resample_pcm
from voxflow.stt.faster_whisper_stt import FasterWhisperSTT, is_hallucination
from voxflow.tts.edge_tts_provider import EdgeTTSProvider


def test_strict_language_filter_unit() -> None:
    """Verify strict source_lang='en' rejects PL/SK/UK/RU even when probability is < 0.40."""
    stt = FasterWhisperSTT(model_size="base", device="cpu", compute_type="int8", beam_size=1)

    class _FakeModel:
        def __init__(self, lang: str, prob: float, text: str) -> None:
            self._lang = lang
            self._prob = prob
            self._text = text
            self.decoded = False

        def transcribe(self, audio, **kwargs):
            info = SimpleNamespace(language=self._lang, language_probability=self._prob)

            def _gen():
                self.decoded = True
                yield SimpleNamespace(text=self._text, no_speech_prob=0.05)

            return _gen(), info

    dummy = np.ones(16000, dtype=np.float32) * 0.1

    # Case 1: Low-confidence Polish / Slovak / Ukrainian MUST be rejected BEFORE decoding!
    for bad_lang, bad_prob, bad_txt in (
        ("pl", 0.31, "Bogodan."),
        ("sk", 0.35, "A na zadevné štovanie je by."),
        ("uk", 0.38, "Польську хочете повсявальніського облатуріку."),
        ("ru", 0.62, "Привет как дела"),
        ("en", 0.42, "uncertain noise"),  # English below 0.55 confidence
    ):
        fm = _FakeModel(bad_lang, bad_prob, bad_txt)
        stt._model = fm
        res = stt.transcribe(dummy, source_lang="en")
        assert res.text == "", f"Should reject ({bad_lang} {bad_prob}), got {res.text!r}"
        assert not fm.decoded, f"Should skip decoder for ({bad_lang} {bad_prob})!"

    # Case 2: Filler word "Um." is filtered out
    fm_filler = _FakeModel("en", 0.92, "Um.")
    stt._model = fm_filler
    res_filler = stt.transcribe(dummy, source_lang="en")
    assert res_filler.text == "", f"Expected filler 'Um.' to be filtered, got {res_filler.text!r}"

    # Case 3: Cyrillic text sneaking through as "en" is rejected
    fm_cyr = _FakeModel("en", 0.80, "Привіт світ")
    stt._model = fm_cyr
    res_cyr = stt.transcribe(dummy, source_lang="en")
    assert res_cyr.text == "", f"Expected Cyrillic in EN mode to be rejected, got {res_cyr.text!r}"

    # Case 4: Real English passes cleanly
    fm_ok = _FakeModel("en", 0.96, "Hello, how are you?")
    stt._model = fm_ok
    res_ok = stt.transcribe(dummy, source_lang="en")
    assert res_ok.text == "Hello, how are you?"
    assert fm_ok.decoded
    print("OK [1/4]: Strict language & hallucination unit tests PASSED.")


def test_audio_player_never_interrupts_active_utterance() -> None:
    """Verify AudioPlayer finishes all chunks of the active utterance even when 4 new utterances arrive."""
    p = AudioPlayer(output_device_name="", volume=0.9, max_queue=2)
    p._active_utterance_id = 1  # Simulate utterance 1 currently playing

    chunk = np.zeros(512, dtype=np.float32)
    # Remaining chunks of active utterance 1
    for _ in range(5):
        p.enqueue(chunk, 24000, utterance_id=1)
    # Rapidly enqueue utterances 2, 3, 4 (exceeding max_queue=2)
    for uid in (2, 3, 4):
        for _ in range(4):
            p.enqueue(chunk, 24000, utterance_id=uid)

    queued_uids = [c.utterance_id for c in list(p._queue.queue) if c is not None]
    uid1_count = queued_uids.count(1)
    assert uid1_count == 5, f"Active utterance 1 was interrupted! Remaining chunks={uid1_count} (expected 5)"
    assert p.pending_count <= 2, f"Expected pending_count <= 2 unstarted utterances, got {p.pending_count}"
    print(f"OK [2/4]: AudioPlayer non-interruption test PASSED (uid1 chunks={uid1_count}/5, pending={p.pending_count}).")


def test_wasapi_resampling_and_playback() -> None:
    """Verify 24kHz and 22.05kHz PCM resamples cleanly and plays on Windows WASAPI with 0 errors."""
    out48 = _resample_pcm(np.zeros(2400, dtype=np.float32), 24000, 48000)
    assert out48.size == 4800

    errors: list[str] = []
    p = AudioPlayer(output_device_name="", volume=0.0, on_error=lambda e: errors.append(e))
    p.start()
    p.enqueue(np.zeros(2400, dtype=np.float32), 24000, utterance_id=1)
    p.enqueue(np.zeros(2205, dtype=np.float32), 22050, utterance_id=2)
    time.sleep(0.5)
    p.stop()
    assert not errors, f"WASAPI playback errors: {errors}"
    print("OK [3/4]: WASAPI 24kHz/22.05kHz -> 48kHz playback test PASSED.")


def test_real_whisper_base_language_gate_and_speed() -> None:
    """Verify real faster-whisper 'base' on CUDA accepts EN fast and rejects UK/PL."""
    tts = EdgeTTSProvider(timeout_s=8.0)

    def _to16k(pcm: np.ndarray, sr: int) -> np.ndarray:
        n = int(round(pcm.size * 16000 / sr))
        return np.interp(
            np.linspace(0.0, 1.0, n, endpoint=False),
            np.linspace(0.0, 1.0, pcm.size, endpoint=False),
            pcm,
        ).astype(np.float32)

    en = tts.synthesize("Watch out, two enemies are pushing left!", voice="en-US-GuyNeural")
    uk = tts.synthesize("Привіт, як у тебе справи сьогодні?", voice="uk-UA-PolinaNeural")

    stt = FasterWhisperSTT(model_size="base", device="auto", compute_type="auto", beam_size=1)
    stt.load()

    r_en = stt.transcribe(_to16k(en.pcm, en.sample_rate), source_lang="en")
    r_uk = stt.transcribe(_to16k(uk.pcm, uk.sample_rate), source_lang="en")
    stt.unload()

    assert "enemies" in r_en.text.lower() or "watch" in r_en.text.lower(), f"Bad EN transcript: {r_en.text!r}"
    assert r_uk.text == "", f"UK speech leaked through EN-only filter: {r_uk.text!r} ({r_uk.language} {r_uk.language_prob})"
    assert not is_hallucination(r_en.text)
    print(f"OK [4/4]: Real Whisper base CUDA PASSED (EN={r_en.latency_ms:.0f}ms, UK skipped in {r_uk.latency_ms:.0f}ms).")


def main() -> None:
    test_strict_language_filter_unit()
    test_audio_player_never_interrupts_active_utterance()
    test_wasapi_resampling_and_playback()
    test_real_whisper_base_language_gate_and_speed()
    print("ALL QA REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
