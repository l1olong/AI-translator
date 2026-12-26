"""OpenAI-compatible AI translator (OpenAI, Groq, Ollama local, DeepSeek, OpenRouter, LM Studio)."""

from __future__ import annotations

import time

import httpx

from voxflow.translate.base import TranslatorProvider, TranslationResult, build_system_prompt


class OpenAICompatTranslator(TranslatorProvider):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        label_prefix: str = "AI",
        requires_internet: bool = True,
        context_turns: int = 5,
        style: str = "natural",
    ) -> None:
        super().__init__(context_turns=context_turns, style=style)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.requires_internet = requires_internet
        self.label = f"{label_prefix} ({self.model})"
        self._client = httpx.Client(timeout=18.0)

    def translate(self, text: str, source_lang: str = "en", target_lang: str = "uk") -> TranslationResult:
        if self.requires_internet and not self.api_key:
            raise ValueError(f"Не вказано API-ключ для {self.label}. Вкажіть ключ у «Моделі та API».")

        t0 = time.monotonic()
        sys_prompt = build_system_prompt(target_lang, self.style)
        ctx = self.format_context_block()
        user_prompt = f"{ctx}Translate this line ({source_lang} -> {target_lang}):\n{text.strip()}"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        url = f"{self.base_url}/chat/completions"
        resp = self._client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"{self.label} помилка ({resp.status_code}): {resp.text[:220]}")

        data = resp.json()
        choices = data.get("choices") or []
        out_text = ""
        if choices:
            out_text = str(choices[0].get("message", {}).get("content", "")).strip()
        out_text = out_text.strip().strip('"').strip("«»")
        latency_ms = (time.monotonic() - t0) * 1000.0
        self.record_turn(text, out_text)
        return TranslationResult(text=out_text, latency_ms=latency_ms, provider_label=self.label)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
