"""Extensible language registry for future multi-language support."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name_uk: str
    native_name: str
    whisper_code: str
    default_edge_voices: tuple[tuple[str, str], ...] = ()


SUPPORTED_SOURCE_LANGUAGES: dict[str, LanguageSpec] = {
    "auto": LanguageSpec(
        code="auto",
        name_uk="Автовизначення (пріоритет EN)",
        native_name="Auto",
        whisper_code="",
    ),
    "en": LanguageSpec(
        code="en",
        name_uk="Англійська",
        native_name="English",
        whisper_code="en",
    ),
    "de": LanguageSpec(
        code="de",
        name_uk="Німецька",
        native_name="Deutsch",
        whisper_code="de",
    ),
    "pl": LanguageSpec(
        code="pl",
        name_uk="Польська",
        native_name="Polski",
        whisper_code="pl",
    ),
    "es": LanguageSpec(
        code="es",
        name_uk="Іспанська",
        native_name="Español",
        whisper_code="es",
    ),
    "fr": LanguageSpec(
        code="fr",
        name_uk="Французька",
        native_name="Français",
        whisper_code="fr",
    ),
    "it": LanguageSpec(
        code="it",
        name_uk="Італійська",
        native_name="Italiano",
        whisper_code="it",
    ),
    "ja": LanguageSpec(
        code="ja",
        name_uk="Японська",
        native_name="日本語",
        whisper_code="ja",
    ),
    "ko": LanguageSpec(
        code="ko",
        name_uk="Корейська",
        native_name="한국어",
        whisper_code="ko",
    ),
}

SUPPORTED_TARGET_LANGUAGES: dict[str, LanguageSpec] = {
    "uk": LanguageSpec(
        code="uk",
        name_uk="Українська",
        native_name="Українська",
        whisper_code="uk",
        default_edge_voices=(
            ("uk-UA-PolinaNeural", "Поліна — жіночий (природний AI)"),
            ("uk-UA-OstapNeural", "Остап — чоловічий (природний AI)"),
        ),
    ),
    "en": LanguageSpec(
        code="en",
        name_uk="Англійська",
        native_name="English",
        whisper_code="en",
        default_edge_voices=(
            ("en-US-AriaNeural", "Aria — Female (US)"),
            ("en-US-GuyNeural", "Guy — Male (US)"),
        ),
    ),
    "pl": LanguageSpec(
        code="pl",
        name_uk="Польська",
        native_name="Polski",
        whisper_code="pl",
        default_edge_voices=(
            ("pl-PL-ZofiaNeural", "Zofia — Female"),
            ("pl-PL-MarekNeural", "Marek — Male"),
        ),
    ),
    "de": LanguageSpec(
        code="de",
        name_uk="Німецька",
        native_name="Deutsch",
        whisper_code="de",
        default_edge_voices=(
            ("de-DE-KatjaNeural", "Katja — Female"),
            ("de-DE-ConradNeural", "Conrad — Male"),
        ),
    ),
}


def get_language_label(code: str) -> str:
    if code in SUPPORTED_SOURCE_LANGUAGES:
        return SUPPORTED_SOURCE_LANGUAGES[code].name_uk
    if code in SUPPORTED_TARGET_LANGUAGES:
        return SUPPORTED_TARGET_LANGUAGES[code].name_uk
    return code.upper()
