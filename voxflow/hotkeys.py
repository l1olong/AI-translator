"""Native Windows global hotkeys using user32 RegisterHotKey (no admin rights needed)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import sys
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_VK_MAP = {
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
    "SPACE": 0x20,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    "HOME": 0x24,
    "END": 0x23,
    "PAUSE": 0x13,
}


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse 'Ctrl+Shift+T' -> (modifiers, vk_code)."""
    if not spec or not spec.strip():
        return None
    parts = [p.strip().upper() for p in spec.split("+") if p.strip()]
    if not parts:
        return None
    mods = MOD_NOREPEAT
    vk = 0
    for p in parts:
        if p in ("CTRL", "CONTROL"):
            mods |= MOD_CONTROL
        elif p == "SHIFT":
            mods |= MOD_SHIFT
        elif p == "ALT":
            mods |= MOD_ALT
        elif p in ("WIN", "META", "SUPER"):
            mods |= MOD_WIN
        elif p in _VK_MAP:
            vk = _VK_MAP[p]
        else:
            return None
    if vk == 0:
        return None
    return mods, vk


class GlobalHotkeyManager:
    """Registers Windows system-wide hotkeys on a dedicated Win32 message thread."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._ready = threading.Event()
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._bindings: list[tuple[int, str, Callable[[], None]]] = []

    def register_all(self, bindings: list[tuple[str, Callable[[], None]]]) -> None:
        """Replace registered hotkeys with the provided list of (hotkey_str, callback)."""
        self.stop()
        if sys.platform != "win32":
            return
        self._bindings = [(idx + 1, spec, cb) for idx, (spec, cb) in enumerate(bindings) if spec]
        if not self._bindings:
            return
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="GlobalHotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.0)

    def stop(self) -> None:
        if sys.platform == "win32" and self._thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = 0
        self._callbacks.clear()

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        registered_ids: list[int] = []
        self._callbacks.clear()
        for hid, spec, cb in self._bindings:
            parsed = parse_hotkey(spec)
            if not parsed:
                logger.warning("Invalid hotkey syntax: %s", spec)
                continue
            mods, vk = parsed
            ok = user32.RegisterHotKey(None, hid, mods, vk)
            if ok:
                registered_ids.append(hid)
                self._callbacks[hid] = cb
                logger.info("Registered global hotkey %s (id=%d)", spec, hid)
            else:
                logger.warning("Could not register hotkey %s (may be in use by another app)", spec)

        self._ready.set()

        msg = ctypes.wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
                if msg.message == WM_HOTKEY:
                    hid = int(msg.wParam)
                    cb = self._callbacks.get(hid)
                    if cb:
                        try:
                            cb()
                        except Exception as exc:
                            logger.exception("Hotkey callback error: %s", exc)
        finally:
            for hid in registered_ids:
                try:
                    user32.UnregisterHotKey(None, hid)
                except Exception:
                    pass
            self._thread_id = 0
