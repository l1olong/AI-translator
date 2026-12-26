"""Zero-key fast online translator (works immediately out of the box, requires internet)."""

from __future__ import annotations

import time

import httpx

from voxflow.translate.base import TranslatorProvider, TranslationResult


class QuickWebTranslator(TranslatorProvider):
    """Fast no-API-key Google Translate GTX endpoint for immediate plug-and-play use."""

    requires_internet = True
    label = "Швидкий онлайн (без ключа)"

    def __init__(self, context_turns: int = 0, style: str = "natural") -> None:
        super().__init__(context_turns=context_turns, style=style)
        self._client = httpx.Client(
            timeout=8.0,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )

    def translate(self, text: str, source_lang: str = "en", target_lang: str = "uk") -> TranslationResult:
        t0 = time.monotonic()
        sl = source_lang if source_lang and source_lang != "auto" else "auto"
        resp = self._client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={
                "client": "gtx",
                "sl": sl,
                "tl": target_lang,
                "dt": "t",
                "q": text.strip(),
            },
        )
        resp.raise_for_status()
        data = resp.json()
        out_parts: list[str] = []
        if isinstance(data, list) and data and isinstance(data[0], list):
            for chunk in data[0]:
                if isinstance(chunk, list) and chunk and chunk[0]:
                    out_parts.append(str(chunk[0]))
        out_text = "".join(out_parts).strip()
        latency_ms = (time.monotonic() - t0) * 1000.0
        return TranslationResult(text=out_text, latency_ms=latency_ms, provider_label=self.label)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
