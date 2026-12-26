"""Real-time streaming translation pipeline:
WASAPI Loopback -> Smart VAD -> STT -> AI Translate -> Ukrainian TTS -> Output Audio.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

from voxflow.audio.capture import WasapiLoopbackCapture
from voxflow.audio.devices import is_same_physical_device
from voxflow.audio.playback import AudioPlayer
from voxflow.audio.vad import SmartSpeechSegmenter, SpeechSegment
from voxflow.config import AppConfig
from voxflow.history import HistoryStore
from voxflow.models import AppState, LatencyMetrics, TranslationItem
from voxflow.netcheck import ConnectivityMonitor
from voxflow.stt.base import STTProvider, STTResult
from voxflow.stt.factory import create_stt_provider
from voxflow.translate.base import TranslatorProvider
from voxflow.translate.factory import create_translator
from voxflow.tts.base import TTSProvider
from voxflow.tts.factory import create_tts_provider
from voxflow.tts.sapi_tts_provider import SapiTTSProvider

logger = logging.getLogger(__name__)


class PipelineCallbacks:
    """Thread-safe callback bundle consumed by the GUI bridge."""

    def __init__(
        self,
        on_state: Callable[[AppState, str], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_partial_source: Callable[[str, str], None] | None = None,
        on_translation: Callable[[TranslationItem], None] | None = None,
        on_notice: Callable[[str, str], None] | None = None,  # (level, message)
        on_error: Callable[[str], None] | None = None,
        on_info: Callable[[str], None] | None = None,
        on_latency_update: Callable[[LatencyMetrics], None] | None = None,
    ) -> None:
        self.on_state = on_state
        self.on_level = on_level
        self.on_partial_source = on_partial_source
        self.on_translation = on_translation
        self.on_notice = on_notice
        self.on_error = on_error
        self.on_info = on_info
        self.on_latency_update = on_latency_update


class TranslationPipeline:
    """Coordinates capture, VAD segmentation, STT, AI translation, and TTS playback."""

    def __init__(
        self,
        config: AppConfig,
        history: HistoryStore,
        callbacks: PipelineCallbacks | None = None,
    ) -> None:
        self.config = config
        self.history = history
        self.cb = callbacks or PipelineCallbacks()
        self.net = ConnectivityMonitor()

        self._running = False
        self._stop_event = threading.Event()
        self._state = AppState.IDLE
        self._state_lock = threading.Lock()
        self._utterance_seq = 0
        self._same_device = True

        self._capture: WasapiLoopbackCapture | None = None
        self._player: AudioPlayer | None = None
        self._segmenter: SmartSpeechSegmenter | None = None
        self._stt: STTProvider | None = None
        self._translator: TranslatorProvider | None = None
        self._tts: TTSProvider | None = None
        self._sapi_fallback = SapiTTSProvider()

        self._seg_queue: queue.Queue[SpeechSegment | None] = queue.Queue(maxsize=4)
        self._tr_queue: queue.Queue[tuple[SpeechSegment, STTResult] | None] = queue.Queue(maxsize=3)
        self._tts_queue: queue.Queue[tuple[int, TranslationItem] | None] = queue.Queue(maxsize=3)

        self._threads: list[threading.Thread] = []
        self._echo_guard_active = False
        self._echo_tail_until = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def state(self) -> AppState:
        return self._state

    def _emit_state(self, state: AppState, detail: str = "") -> None:
        with self._state_lock:
            self._state = state
        if self.cb.on_state:
            try:
                self.cb.on_state(state, detail)
            except Exception:
                pass

    def _emit_notice(self, level: str, message: str) -> None:
        if self.cb.on_notice:
            try:
                self.cb.on_notice(level, message)
            except Exception:
                pass

    def _emit_error(self, message: str) -> None:
        logger.error("Pipeline error: %s", message)
        if self.cb.on_error:
            try:
                self.cb.on_error(message)
            except Exception:
                pass

    def update_live_config(self, cfg: AppConfig) -> None:
        """Apply safe live parameter updates without restarting the audio stream."""
        self.config = cfg
        if self._player:
            self._player.set_volume(cfg.tts_volume)
            self._player.set_device(cfg.playback_device_name)
            self._player.max_queue = max(1, cfg.tts_max_queue)
            if not cfg.tts_enabled:
                self._player.clear()
        if self._segmenter:
            self._segmenter.update_params(
                vad_threshold=cfg.vad_threshold,
                energy_threshold=cfg.energy_threshold,
                silence_end_ms=cfg.silence_end_ms,
                min_speech_ms=cfg.min_speech_ms,
                soft_max_ms=cfg.soft_max_ms,
                hard_max_ms=cfg.hard_max_ms,
            )
        self._same_device = is_same_physical_device(cfg.capture_device_name, cfg.playback_device_name)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        boot_thread = threading.Thread(target=self._boot_and_run, name="PipelineBoot", daemon=True)
        boot_thread.start()

    def _boot_and_run(self) -> None:
        cfg = self.config
        self._emit_state(AppState.RECOGNIZING, "Ініціалізація моделей…")

        # Check internet requirement notice upfront
        needs_net, reasons = cfg.requires_internet()
        if needs_net and not self.net.is_online(force=True):
            self._emit_notice(
                "warning",
                f"Немає інтернет-з'єднання. Для роботи потрібні: {', '.join(reasons)}. "
                "Перемкніть на локальні моделі або перевірте мережу.",
            )

        try:
            self._same_device = is_same_physical_device(cfg.capture_device_name, cfg.playback_device_name)

            # Instantiate pluggable providers
            self._stt = create_stt_provider(cfg)
            self._translator = create_translator(cfg)
            self._tts = create_tts_provider(cfg)

            # Load STT model (may download on first run)
            def _progress(msg: str) -> None:
                if self.cb.on_info:
                    self.cb.on_info(msg)
                self._emit_state(AppState.RECOGNIZING, msg)

            self._stt.load(on_progress=_progress)
            if self._stop_event.is_set():
                self._cleanup()
                return

            # Segmenter (Silero ONNX bundled with faster-whisper, fallback energy)
            self._segmenter = SmartSpeechSegmenter(
                vad_mode=cfg.vad_mode,
                vad_threshold=cfg.vad_threshold,
                energy_threshold=cfg.energy_threshold,
                silence_end_ms=cfg.silence_end_ms,
                min_speech_ms=cfg.min_speech_ms,
                soft_max_ms=cfg.soft_max_ms,
                hard_max_ms=cfg.hard_max_ms,
                pre_roll_ms=cfg.pre_roll_ms,
            )
            vad_desc = "Silero VAD (нейромережевий)" if self._segmenter.using_silero else "Адаптивний енергетичний VAD"

            # Audio player
            self._player = AudioPlayer(
                output_device_name=cfg.playback_device_name,
                volume=cfg.tts_volume,
                max_queue=cfg.tts_max_queue,
                on_speaking_changed=self._on_speaking_changed,
                on_error=lambda m: self._emit_notice("warning", m),
            )
            self._player.start()

            # WASAPI loopback capture
            self._capture = WasapiLoopbackCapture(
                device_name=cfg.capture_device_name,
                on_error=self._on_capture_error,
                on_level=self.cb.on_level,
            )
            self._capture.start()

            # Drain queues
            self._drain_queue(self._seg_queue)
            self._drain_queue(self._tr_queue)
            self._drain_queue(self._tts_queue)

            # Worker threads (decoupled STT -> Translate -> TTS for overlapped low-latency streaming)
            self._threads = [
                threading.Thread(target=self._vad_loop, name="VADWorker", daemon=True),
                threading.Thread(target=self._stt_loop, name="STTWorker", daemon=True),
                threading.Thread(target=self._translate_loop, name="TranslateWorker", daemon=True),
                threading.Thread(target=self._tts_loop, name="TTSWorker", daemon=True),
            ]
            for t in self._threads:
                t.start()

            if self.cb.on_info:
                guard = "увімк. (один пристрій)" if (self._same_device and cfg.echo_guard_enabled) else "не потрібен"
                self.cb.on_info(
                    f"Активно · {self._stt.label} · {self._translator.label} · {vad_desc} · Захист від луни: {guard}"
                )
            self._emit_state(AppState.LISTENING, "Очікування англійського мовлення…")
        except Exception as exc:
            self._emit_error(str(exc))
            self._emit_state(AppState.ERROR, str(exc))
            self._cleanup()

    def stop(self) -> None:
        if not self._running and self._state == AppState.IDLE:
            return
        self._stop_event.set()
        self._running = False
        self._cleanup()
        self._emit_state(AppState.IDLE, "Зупинено")

    def _cleanup(self) -> None:
        if self._capture:
            self._capture.stop()
        try:
            self._seg_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._tr_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._tts_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._player:
            self._player.stop()
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=1.5)
        self._threads.clear()
        if self._translator:
            self._translator.close()
        if self._stt:
            self._stt.unload()
        self._capture = None
        self._player = None
        self._segmenter = None
        self._stt = None
        self._translator = None
        self._tts = None
        self._running = False

    def _on_capture_error(self, message: str) -> None:
        self._emit_error(message)
        self._emit_state(AppState.ERROR, message)

    def _on_speaking_changed(self, speaking: bool) -> None:
        if speaking:
            self._echo_guard_active = True
            if self._same_device and self.config.echo_guard_enabled and self._capture:
                self._capture.set_echo_muted(True)
            if not self._stop_event.is_set():
                self._emit_state(AppState.SPEAKING, "Відтворення українського перекладу…")
        else:
            self._echo_guard_active = False
            tail_s = max(0.05, self.config.echo_guard_tail_ms / 1000.0)
            self._echo_tail_until = time.monotonic() + tail_s
            if not self._stop_event.is_set():
                self._emit_state(AppState.LISTENING, "Прослуховування системного звуку…")

    def _vad_loop(self) -> None:
        assert self._capture is not None and self._segmenter is not None
        while not self._stop_event.is_set():
            # Release echo-guard mute after tail window completes
            if (
                self._capture
                and self._same_device
                and self.config.echo_guard_enabled
                and not self._echo_guard_active
                and self._echo_tail_until > 0
                and time.monotonic() >= self._echo_tail_until
            ):
                self._echo_tail_until = 0.0
                self._capture.set_echo_muted(False)
                self._segmenter.reset()

            try:
                frame = self._capture.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            seg = self._segmenter.process_frame(frame)
            if seg is not None:
                # Drop oldest segment if STT queue backs up to preserve real-time sync
                if self._seg_queue.full():
                    try:
                        self._seg_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self._seg_queue.put_nowait(seg)
                except queue.Full:
                    pass

    def _stt_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                seg = self._seg_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if seg is None or self._stop_event.is_set():
                break
            if not self._stt:
                continue

            cfg = self.config
            try:
                self._emit_state(AppState.RECOGNIZING, "Розпізнавання мовлення…")
                stt_res = self._stt.transcribe(seg.audio, source_lang=cfg.source_lang)
            except Exception as exc:
                self._emit_notice("warning", f"Помилка розпізнавання: {exc}")
                self._emit_state(AppState.LISTENING, "Прослуховування…")
                continue

            if not stt_res.text:
                if not self._echo_guard_active:
                    self._emit_state(AppState.LISTENING, "Прослуховування…")
                continue

            # Strict source-language and target-language guard
            det_lang = (stt_res.language or "en").lower()
            src_cfg = (cfg.source_lang or "auto").strip().lower()
            if src_cfg != "auto" and det_lang != src_cfg:
                logger.debug("Skipping non-%s audio (%s %.2f): %s", src_cfg, det_lang, stt_res.language_prob, stt_res.text)
                if not self._echo_guard_active:
                    self._emit_state(AppState.LISTENING, "Прослуховування…")
                continue
            if cfg.auto_filter_target_lang and det_lang == cfg.target_lang.lower():
                logger.debug("Skipping target-language audio (%s %.2f): %s", det_lang, stt_res.language_prob, stt_res.text)
                if not self._echo_guard_active:
                    self._emit_state(AppState.LISTENING, "Прослуховування…")
                continue

            # Immediately push recognized original text to UI
            if self.cb.on_partial_source:
                try:
                    self.cb.on_partial_source(stt_res.text, det_lang)
                except Exception:
                    pass

            # Hand off to dedicated translation thread so Whisper can start on next phrase immediately
            if self._tr_queue.full():
                try:
                    self._tr_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._tr_queue.put_nowait((seg, stt_res))
            except queue.Full:
                pass

    def _translate_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                entry = self._tr_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if entry is None or self._stop_event.is_set():
                break
            if not self._translator:
                continue

            seg, stt_res = entry
            cfg = self.config
            det_lang = (stt_res.language or "en").lower()

            # Translate using configured AI provider
            try:
                self._emit_state(AppState.TRANSLATING, f"Переклад ({self._translator.label})…")
                tr_res = self._translator.translate(
                    stt_res.text,
                    source_lang=det_lang,
                    target_lang=cfg.target_lang,
                )
            except Exception as exc:
                msg = f"Помилка перекладу ({self._translator.label}): {exc}"
                self._emit_notice("warning", msg)
                if self._translator.requires_internet and not self.net.is_online(force=True):
                    self._emit_notice("error", "Втрачено інтернет-з'єднання для перекладу.")
                self._emit_state(AppState.LISTENING, "Прослуховування…")
                continue

            if not tr_res.text:
                self._emit_state(AppState.LISTENING, "Прослуховування…")
                continue

            self._utterance_seq += 1
            uid = self._utterance_seq
            item = TranslationItem(
                source_text=stt_res.text,
                translated_text=tr_res.text,
                source_lang=det_lang,
                target_lang=cfg.target_lang,
                lang_prob=stt_res.language_prob,
                latency=LatencyMetrics(
                    vad_wait_ms=seg.wait_ms,
                    stt_ms=stt_res.latency_ms,
                    translate_ms=tr_res.latency_ms,
                    tts_ms=0.0,
                ),
                provider_label=tr_res.provider_label,
            )

            # Save text-only history
            if cfg.save_history:
                try:
                    item.id = self.history.add(item)
                except Exception as exc:
                    logger.debug("History insert failed: %s", exc)

            # Deliver translation immediately to UI (even before TTS finishes synthesizing!)
            if self.cb.on_translation:
                try:
                    self.cb.on_translation(item)
                except Exception:
                    pass

            # Queue for voice synthesis if TTS enabled
            if cfg.tts_enabled and self._tts:
                if self._tts_queue.full():
                    try:
                        self._tts_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self._tts_queue.put_nowait((uid, item))
                except queue.Full:
                    pass
            elif not self._echo_guard_active:
                self._emit_state(AppState.LISTENING, "Прослуховування…")

    def _tts_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                entry = self._tts_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if entry is None or self._stop_event.is_set():
                break
            uid, item = entry
            cfg = self.config
            if not cfg.tts_enabled or not self._tts or not self._player:
                continue

            # Slight adaptive catch-up speed boost when queue builds up
            rate = cfg.tts_rate
            backlog = self._tts_queue.qsize() + self._player.pending_count
            if cfg.tts_auto_speedup and backlog >= 1:
                rate = min(1.65, rate + 0.14 * min(2, backlog))

            audio = None
            streamed_any = False
            try:
                if hasattr(self._tts, "synthesize_stream_mp3"):
                    def _push_chunk(pcm_chunk, sr: int) -> None:
                        nonlocal streamed_any
                        if not cfg.tts_enabled or self._stop_event.is_set() or not self._player:
                            return
                        streamed_any = True
                        self._player.enqueue(pcm_chunk, sr, utterance_id=uid)

                    audio = self._tts.synthesize_stream_mp3(
                        item.translated_text,
                        voice=cfg.tts_voice,
                        rate=rate,
                        pitch_hz=cfg.tts_pitch_hz,
                        on_pcm_chunk=_push_chunk,
                    )
                else:
                    audio = self._tts.synthesize(
                        item.translated_text,
                        voice=cfg.tts_voice,
                        rate=rate,
                        pitch_hz=cfg.tts_pitch_hz,
                    )
            except Exception as exc:
                logger.warning("Primary TTS (%s) failed: %s", self._tts.label, exc)
                if not streamed_any and cfg.tts_offline_fallback and self._tts.requires_internet:
                    try:
                        audio = self._sapi_fallback.synthesize(
                            item.translated_text,
                            voice="",
                            rate=rate,
                        )
                        self._emit_notice(
                            "warning",
                            "Edge TTS недоступний (перевірте інтернет) — використано офлайн Windows SAPI5.",
                        )
                    except Exception as exc2:
                        self._emit_notice("warning", f"Помилка озвучення: {exc2}")
                elif not streamed_any:
                    self._emit_notice("warning", f"Помилка озвучення: {exc}")

            if audio is not None and cfg.tts_enabled and not self._stop_event.is_set():
                if not streamed_any and audio.pcm.size > 0:
                    self._player.enqueue(audio.pcm, audio.sample_rate, utterance_id=uid)
                if streamed_any or audio.pcm.size > 0:
                    item.latency.tts_ms = audio.latency_ms
                    # Update latency telemetry in UI without duplicating the translation line
                    if self.cb.on_latency_update:
                        try:
                            self.cb.on_latency_update(item.latency)
                        except Exception:
                            pass

    def test_voice(self, text: str = "Привіт! Голосовий AI-перекладач готовий до роботи.") -> None:
        """Synthesize and play a sample phrase immediately to test TTS & output device."""

        def _worker() -> None:
            cfg = self.config
            try:
                provider = create_tts_provider(cfg)
                audio = provider.synthesize(text, voice=cfg.tts_voice, rate=cfg.tts_rate, pitch_hz=cfg.tts_pitch_hz)
                if self._player:
                    self._player.enqueue(audio.pcm, audio.sample_rate)
                else:
                    tmp_player = AudioPlayer(output_device_name=cfg.playback_device_name, volume=cfg.tts_volume)
                    tmp_player.start()
                    tmp_player.enqueue(audio.pcm, audio.sample_rate)
                    # Wait briefly until clip finishes then close temp player
                    est_s = max(1.0, audio.pcm.size / max(1, audio.sample_rate) + 0.6)
                    time.sleep(est_s)
                    tmp_player.stop()
            except Exception as exc:
                self._emit_notice("warning", f"Не вдалося перевірити голос: {exc}")

        threading.Thread(target=_worker, name="TestVoice", daemon=True).start()

    @staticmethod
    def _drain_queue(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
