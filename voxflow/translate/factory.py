"""Factory for pluggable AI translation providers."""

from __future__ import annotations

from voxflow.config import AppConfig
from voxflow.secrets import get_secret
from voxflow.translate.base import TranslatorProvider
from voxflow.translate.gemini_translator import GeminiTranslator
from voxflow.translate.local_argos import ArgosLocalTranslator
from voxflow.translate.openai_compat import OpenAICompatTranslator
from voxflow.translate.quick_web import QuickWebTranslator


def create_translator(cfg: AppConfig) -> TranslatorProvider:
    p = cfg.translate_provider
    if p == "gemini":
        return GeminiTranslator(
            api_key=get_secret("gemini_api_key"),
            model=cfg.gemini_model,
            context_turns=cfg.context_turns,
            style=cfg.translation_style,
        )
    if p == "openai":
        return OpenAICompatTranslator(
            base_url="https://api.openai.com/v1",
            api_key=get_secret("openai_api_key"),
            model=cfg.openai_model,
            label_prefix="OpenAI",
            requires_internet=True,
            context_turns=cfg.context_turns,
            style=cfg.translation_style,
        )
    if p == "groq":
        return OpenAICompatTranslator(
            base_url="https://api.groq.com/openai/v1",
            api_key=get_secret("groq_api_key"),
            model=cfg.groq_model,
            label_prefix="Groq",
            requires_internet=True,
            context_turns=cfg.context_turns,
            style=cfg.translation_style,
        )
    if p == "ollama":
        is_local = any(h in cfg.ollama_base_url.lower() for h in ("localhost", "127.0.0.1"))
        return OpenAICompatTranslator(
            base_url=cfg.ollama_base_url,
            api_key="ollama",
            model=cfg.ollama_model,
            label_prefix="Ollama локально" if is_local else "Ollama",
            requires_internet=not is_local,
            context_turns=cfg.context_turns,
            style=cfg.translation_style,
        )
    if p == "custom":
        is_local = any(h in cfg.custom_base_url.lower() for h in ("localhost", "127.0.0.1"))
        return OpenAICompatTranslator(
            base_url=cfg.custom_base_url,
            api_key=get_secret("custom_api_key"),
            model=cfg.custom_model,
            label_prefix="Custom AI",
            requires_internet=not is_local,
            context_turns=cfg.context_turns,
            style=cfg.translation_style,
        )
    if p == "argos":
        return ArgosLocalTranslator(context_turns=0, style=cfg.translation_style)
    return QuickWebTranslator(context_turns=0, style=cfg.translation_style)
