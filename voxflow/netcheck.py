"""Lightweight internet connectivity checker (cached to avoid blocking)."""

from __future__ import annotations

import socket
import threading
import time


class ConnectivityMonitor:
    def __init__(self, check_interval_s: float = 15.0) -> None:
        self._interval = check_interval_s
        self._last_check = 0.0
        self._online = True
        self._lock = threading.Lock()

    def is_online(self, force: bool = False) -> bool:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_check) < self._interval:
                return self._online
        online = self._probe()
        with self._lock:
            self._online = online
            self._last_check = time.monotonic()
        return online

    @staticmethod
    def _probe() -> bool:
        for host, port in (("1.1.1.1", 443), ("8.8.8.8", 53), ("dns.google", 443)):
            try:
                with socket.create_connection((host, port), timeout=1.5):
                    return True
            except OSError:
                continue
        return False
