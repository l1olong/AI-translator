"""Abstract base class & context-aware prompt builder for translators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

from voxflow.languages import get_language_label


@dataclass
class TranslationResult:
    text: str
    latency_ms: float
    provider_label: str


_STYLE_GUIDANCE = {
    "natural": (
        "Translate naturally and idiomatically as a native speaker would say it aloud in real-time voice dubbing. "
        "Keep it concise so it can be spoken quickly without losing meaning, emotion, or tone."
    ),
    "gaming": (
        "Translate for live gaming, streams, and voice chat. Keep callouts, slang, humor, and emotions punchy, "
        "natural, and short so the player understands instantly."
    ),
    "literal": (
        "Translate accurately and faithfully while remaining grammatically correct and clear."
    ),
}


def build_system_prompt(target_lang: str, style: str = "natural") -> str:
    target_name = get_language_label(target_lang)
    style_hint = _STYLE_GUIDANCE.get(style, _STYLE_GUIDANCE["natural"])
    return (
        f"You are a simultaneous voice interpreter translating live speech into {target_name} ({target_lang}).\n"
        f"{style_hint}\n"
        "Rules:\n"
        "- Output ONLY the translated text. No quotes, no explanations, no labels, no markdown.\n"
        "- Use the previous dialogue context ONLY to resolve pronouns, tone, and split sentences.\n"
        "- Do NOT repeat previous translations unless they appear again in the current line.\n"
        "- Preserve names, numbers, and natural spoken punctuation."
    )


class TranslatorProvider(ABC):
    label: str = "Translator"
    requires_internet: bool = False

    def __init__(self, context_turns: int = 5, style: str = "natural") -> None:
        self.context_turns = max(0, context_turns)
        self.style = style
        self._history: deque[tuple[str, str]] = deque(maxlen=max(1, context_turns))

    def clear_context(self) -> None:
        self._history.clear()

    def record_turn(self, source: str, translated: str) -> None:
        if self.context_turns > 0 and source.strip() and translated.strip():
            self._history.append((source.strip(), translated.strip()))

    def format_context_block(self) -> str:
        if not self._history or self.context_turns <= 0:
            return ""
        lines = ["Recent context (do not re-translate):"]
        for s, t in self._history:
            lines.append(f"SRC: {s} => TR: {t}")
        return "\n".join(lines) + "\n\n"

    @abstractmethod
    def translate(self, text: str, source_lang: str = "en", target_lang: str = "uk") -> TranslationResult:
        """Translate a single utterance with optional rolling context."""

    def close(self) -> None:
        """Release HTTP sessions or model resources."""
