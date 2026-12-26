"""Google Gemini AI translator (ultra-low latency via REST, thinking disabled when supported)."""

from __future__ import annotations

import time

import httpx

from voxflow.translate.base import TranslatorProvider, TranslationResult, build_system_prompt


class GeminiTranslator(TranslatorProvider):
    requires_internet = True

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        context_turns: int = 5,
        style: str = "natural",
    ) -> None:
        super().__init__(context_turns=context_turns, style=style)
        self.api_key = api_key.strip()
        raw_model = model.strip() or "gemini-3.5-flash-lite"
        if raw_model == "gemini-2.5-flash-lite":
            raw_model = "gemini-3.5-flash-lite"
        self.model = raw_model
        self.label = f"Gemini ({self.model})"
        self._client = httpx.Client(timeout=12.0)

    def translate(self, text: str, source_lang: str = "en", target_lang: str = "uk") -> TranslationResult:
        if not self.api_key:
            raise ValueError("Не вказано Gemini API-ключ. Додайте його в «Моделі та API» або оберіть інший перекладач.")

        t0 = time.monotonic()
        sys_prompt = build_system_prompt(target_lang, self.style)
        ctx = self.format_context_block()
        user_prompt = f"{ctx}Translate this line ({source_lang} -> {target_lang}):\n{text.strip()}"

        gen_config: dict = {
            "temperature": 0.2,
            "maxOutputTokens": 256,
        }
        # Disable thinking tokens on flash models for minimal voice-translation latency
        if "2.5-flash" in self.model or "3.5-flash" in self.model:
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        resp = self._client.post(url, params={"key": self.api_key}, json=payload)
        if resp.status_code >= 400:
            # Retry once without thinkingConfig if a model variant rejects it
            if "thinkingConfig" in gen_config and resp.status_code == 400:
                gen_config.pop("thinkingConfig", None)
                payload["generationConfig"] = gen_config
                resp = self._client.post(url, params={"key": self.api_key}, json=payload)
            if resp.status_code >= 400:
                detail = resp.text[:240]
                raise RuntimeError(f"Gemini API помилка ({resp.status_code}): {detail}")

        data = resp.json()
        candidates = data.get("candidates") or []
        out_text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts") or []
            out_text = "".join(str(p.get("text", "")) for p in parts).strip()
        out_text = out_text.strip().strip('"').strip("«»")
        latency_ms = (time.monotonic() - t0) * 1000.0
        self.record_turn(text, out_text)
        return TranslationResult(text=out_text, latency_ms=latency_ms, provider_label=self.label)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
