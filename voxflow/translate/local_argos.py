"""Optional 100% offline local translation using Argos Translate (CTranslate2)."""

from __future__ import annotations

import logging
import time

from voxflow.translate.base import TranslatorProvider, TranslationResult

logger = logging.getLogger(__name__)


class ArgosLocalTranslator(TranslatorProvider):
    """Offline neural translation via Argos Translate (no internet required once model installed)."""

    requires_internet = False
    label = "Argos (офлайн локальний)"

    def __init__(self, context_turns: int = 0, style: str = "natural") -> None:
        super().__init__(context_turns=context_turns, style=style)
        self._installed_checked = False

    def _ensure_installed(self, source_lang: str, target_lang: str) -> None:
        try:
            import argostranslate.translate as at
            import argostranslate.package as ap
        except ImportError as exc:
            raise RuntimeError(
                "Модуль argostranslate не встановлено. Встановіть його командою: "
                "pip install argostranslate — або використовуйте Ollama (локальний LLM) / Gemini / Швидкий онлайн."
            ) from exc

        langs = {l.code: l for l in at.get_installed_languages()}
        if source_lang in langs and target_lang in langs:
            if langs[source_lang].get_translation(langs[target_lang]):
                self._installed_checked = True
                return

        logger.info("Downloading Argos language package %s -> %s", source_lang, target_lang)
        ap.update_package_index()
        available = ap.get_available_packages()
        pkg = next(
            (p for p in available if p.from_code == source_lang and p.to_code == target_lang),
            None,
        )
        if pkg is None:
            raise RuntimeError(
                f"Локальний мовний пакет Argos для {source_lang}→{target_lang} не знайдено."
            )
        ap.install_from_path(pkg.download())
        self._installed_checked = True

    def translate(self, text: str, source_lang: str = "en", target_lang: str = "uk") -> TranslationResult:
        sl = "en" if (not source_lang or source_lang == "auto") else source_lang
        if not self._installed_checked:
            self._ensure_installed(sl, target_lang)
        import argostranslate.translate as at

        t0 = time.monotonic()
        out_text = str(at.translate(text.strip(), sl, target_lang)).strip()
        latency_ms = (time.monotonic() - t0) * 1000.0
        return TranslationResult(text=out_text, latency_ms=latency_ms, provider_label=self.label)
