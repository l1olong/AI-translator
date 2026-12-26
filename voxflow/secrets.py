"""Secure API key storage using Windows Credential Manager (DPAPI via keyring)."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

SERVICE_NAME = "VoxFlowUA"

SECRET_KEYS = (
    "gemini_api_key",
    "openai_api_key",
    "groq_api_key",
    "custom_api_key",
    "stt_api_key",
)

# In-memory fallback only if OS keyring backend is unavailable in a restricted session
_memory_cache: dict[str, str] = {}


def get_secret(name: str) -> str:
    """Retrieve a secret from Windows Credential Manager (or env var override)."""
    env_override = {
        "gemini_api_key": "GEMINI_API_KEY",
        "openai_api_key": "OPENAI_API_KEY",
        "groq_api_key": "GROQ_API_KEY",
    }.get(name)
    try:
        import keyring

        val = keyring.get_password(SERVICE_NAME, name)
        if val:
            return val
    except Exception as exc:
        logger.debug("keyring get_password failed for %s: %s", name, exc)
    if name in _memory_cache:
        return _memory_cache[name]
    if env_override and os.environ.get(env_override):
        return os.environ[env_override]
    return ""


def set_secret(name: str, value: str) -> bool:
    """Store or delete a secret in Windows Credential Manager."""
    value = value.strip()
    try:
        import keyring

        if value:
            keyring.set_password(SERVICE_NAME, name, value)
        else:
            try:
                keyring.delete_password(SERVICE_NAME, name)
            except Exception:
                pass
        _memory_cache.pop(name, None)
        return True
    except Exception as exc:
        logger.warning("keyring set_password failed for %s: %s", name, exc)
        if value:
            _memory_cache[name] = value
        else:
            _memory_cache.pop(name, None)
        return False


def has_secret(name: str) -> bool:
    return bool(get_secret(name))


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "•" * len(value)
    return f"{value[:4]}{'•' * 8}{value[-4:]}"
