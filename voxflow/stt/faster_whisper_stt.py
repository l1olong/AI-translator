"""Local faster-whisper (CTranslate2) STT with CUDA acceleration & CPU fallback."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from voxflow.config import get_models_dir
from voxflow.stt.base import STTProvider, STTResult

logger = logging.getLogger(__name__)

# Common Whisper hallucinations on silence, music, or game SFX
_HALLUCINATION_PATTERNS = (
    r"^thanks?\s+(you\s+)?for\s+watching[.!]*$",
    r"^thank\s+you\s+very\s+much[.!]*$",
    r"^please\s+subscribe[.!]*$",
    r"^subscribe\s+to\s+(the|my)\s+channel[.!]*$",
    r"^subtitles?\s+by\s+.+$",
    r"^captions?\s+by\s+.+$",
    r"^amara\.org.*$",
    r"^\[?(music|applause|laughter|silence|cheering|♪)+\]?$",
    r"^\.+$",
    r"^you$",
    r"^bye[.!]*$",
    r"^MBC\s+뉴스.*$",
    r"^ご視聴.*$",
)
_HALLUCINATION_RE = re.compile("|".join(f"(?:{p})" for p in _HALLUCINATION_PATTERNS), re.IGNORECASE)

_CUDA_DLLS_CONFIGURED = False


def ensure_cuda_dll_paths() -> bool:
    """Register pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL folders on Windows."""
    global _CUDA_DLLS_CONFIGURED
    if _CUDA_DLLS_CONFIGURED:
        return True
    if sys.platform != "win32":
        _CUDA_DLLS_CONFIGURED = True
        return True

    added: list[str] = []
    for pkg_name in ("nvidia.cublas.lib", "nvidia.cudnn.lib", "nvidia.cuda_nvrtc.lib"):
        try:
            mod = __import__(pkg_name, fromlist=["__path__"])
            for p in getattr(mod, "__path__", []):
                bin_dir = Path(p).parent / "bin"
                for candidate in (bin_dir, Path(p)):
                    if candidate.is_dir() and str(candidate) not in added:
                        try:
                            os.add_dll_directory(str(candidate))
                        except Exception:
                            pass
                        os.environ["PATH"] = str(candidate) + os.pathsep + os.environ.get("PATH", "")
                        added.append(str(candidate))
        except Exception:
            continue
    # Also scan site-packages/nvidia/*/bin directly (works in PyInstaller bundles too)
    for base in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia", Path(getattr(sys, "_MEIPASS", "")) / "nvidia"):
        if base.is_dir():
            for bin_dir in base.glob("*/bin"):
                if str(bin_dir) not in added:
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except Exception:
                        pass
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                    added.append(str(bin_dir))
    _CUDA_DLLS_CONFIGURED = True
    return len(added) > 0


def detect_best_device() -> tuple[str, str]:
    """Detect whether CUDA CTranslate2 works cleanly on this GPU (GTX 1660 SUPER etc.)."""
    ensure_cuda_dll_paths()
    try:
        import ctranslate2

        cuda_count = ctranslate2.get_cuda_device_count()
        if cuda_count > 0:
            types = ctranslate2.get_supported_compute_types("cuda")
            if "int8_float16" in types:
                return "cuda", "int8_float16"
            if "float16" in types:
                return "cuda", "float16"
            if "int8" in types:
                return "cuda", "int8"
            return "cuda", "float32"
    except Exception as exc:
        logger.info("CUDA not available for CTranslate2 (%s); using CPU.", exc)
    return "cpu", "int8"


def is_hallucination(text: str, no_speech_prob: float = 0.0) -> bool:
    t = text.strip()
    if not t or len(t) < 2:
        return True
    if no_speech_prob >= 0.85:
        return True
    if _HALLUCINATION_RE.match(t):
        return True
    # Filter degenerate repetition like "the the the the the"
    words = t.lower().split()
    if len(words) >= 5 and len(set(words)) == 1:
        return True
    return False


class FasterWhisperSTT(STTProvider):
    requires_internet = False

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 1,
    ) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.requested_compute_type = compute_type
        self.beam_size = max(1, min(5, int(beam_size)))
        self._model = None
        self.active_device = "cpu"
        self.active_compute = "int8"
        self.label = f"Whisper ({model_size})"

    def load(self, on_progress: Callable[[str], None] | None = None) -> None:
        if self._model is not None:
            return
        ensure_cuda_dll_paths()
        from faster_whisper import WhisperModel

        models_dir = get_models_dir() / "whisper"
        models_dir.mkdir(parents=True, exist_ok=True)

        if self.requested_device == "auto":
            dev, comp = detect_best_device()
        else:
            dev = self.requested_device
            if self.requested_compute_type == "auto":
                _, comp = detect_best_device() if dev == "cuda" else ("cpu", "int8")
            else:
                comp = self.requested_compute_type

        if self.requested_compute_type != "auto" and self.requested_device == "auto":
            comp = self.requested_compute_type

        if on_progress:
            on_progress(f"Завантаження Whisper '{self.model_size}' ({dev.upper()}, {comp})…")

        try:
            self._model = WhisperModel(
                self.model_size,
                device=dev,
                compute_type=comp,
                download_root=str(models_dir),
                cpu_threads=max(2, (os.cpu_count() or 4) // 2),
            )
            self.active_device = dev
            self.active_compute = comp
        except Exception as exc:
            if dev == "cuda":
                logger.warning("CUDA Whisper load failed (%s). Falling back to CPU int8.", exc)
                if on_progress:
                    on_progress(f"CUDA недоступний, перемикаю Whisper '{self.model_size}' на CPU…")
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=str(models_dir),
                    cpu_threads=max(2, (os.cpu_count() or 4) // 2),
                )
                self.active_device = "cpu"
                self.active_compute = "int8"
            else:
                raise

        self.label = f"Whisper {self.model_size} ({self.active_device.upper()})"
        logger.info("Loaded faster-whisper %s on %s/%s", self.model_size, self.active_device, self.active_compute)
        # Quick warm-up with 0.5s silence so first real sentence is ultra fast
        try:
            dummy = np.zeros(8000, dtype=np.float32)
            segs, _ = self._model.transcribe(dummy, beam_size=1, language="en", condition_on_previous_text=False)
            list(segs)
        except Exception as exc:
            logger.debug("Warm-up skipped: %s", exc)

    def transcribe(self, audio_16k: np.ndarray, source_lang: str = "auto") -> STTResult:
        if self._model is None:
            self.load()
        assert self._model is not None

        t0 = time.monotonic()
        lang_arg = None if (not source_lang or source_lang == "auto") else source_lang

        try:
            segments, info = self._model.transcribe(
                audio_16k,
                language=lang_arg,
                beam_size=self.beam_size,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
                no_speech_threshold=0.65,
            )
            texts: list[str] = []
            max_no_speech = 0.0
            for seg in segments:
                nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                max_no_speech = max(max_no_speech, nsp)
                txt = (seg.text or "").strip()
                if txt and not is_hallucination(txt, nsp):
                    texts.append(txt)
        except RuntimeError as exc:
            # Handle runtime cuBLAS/cuDNN DLL issues cleanly by dropping to CPU once
            if self.active_device == "cuda" and ("cublas" in str(exc).lower() or "cudnn" in str(exc).lower() or "cuda" in str(exc).lower()):
                logger.warning("Runtime CUDA error (%s); switching Whisper to CPU int8.", exc)
                self.unload()
                self.requested_device = "cpu"
                self.requested_compute_type = "int8"
                self.load()
                return self.transcribe(audio_16k, source_lang)
            raise

        latency_ms = (time.monotonic() - t0) * 1000.0
        full_text = " ".join(texts).strip()
        if is_hallucination(full_text, 0.0):
            full_text = ""

        det_lang = getattr(info, "language", lang_arg or "en") or "en"
        det_prob = float(getattr(info, "language_probability", 1.0) or 0.0)
        duration_s = float(audio_16k.size) / 16000.0
        return STTResult(
            text=full_text,
            language=det_lang,
            language_prob=det_prob,
            duration_s=duration_s,
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        self._model = None
