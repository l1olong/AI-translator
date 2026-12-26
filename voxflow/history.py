"""SQLite-backed translation history (text only — zero audio saved to disk)."""

from __future__ import annotations

from contextlib import closing
import sqlite3
import threading
from pathlib import Path

from voxflow.config import get_app_data_dir
from voxflow.models import LatencyMetrics, TranslationItem


class HistoryStore:
    def __init__(self, db_path: Path | None = None, max_items: int = 1000) -> None:
        self.db_path = db_path or (get_app_data_dir() / "history.db")
        self.max_items = max_items
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_iso TEXT NOT NULL,
                    time_label TEXT NOT NULL,
                    source_lang TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    provider_label TEXT NOT NULL,
                    stt_ms REAL DEFAULT 0,
                    translate_ms REAL DEFAULT 0,
                    tts_ms REAL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_created ON translations(id DESC)"
            )
            conn.commit()

    def add(self, item: TranslationItem) -> int:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO translations
                (created_iso, time_label, source_lang, target_lang, source_text,
                 translated_text, provider_label, stt_ms, translate_ms, tts_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.created_iso,
                    item.timestamp,
                    item.source_lang,
                    item.target_lang,
                    item.source_text,
                    item.translated_text,
                    item.provider_label,
                    item.latency.stt_ms,
                    item.latency.translate_ms,
                    item.latency.tts_ms,
                ),
            )
            row_id = int(cur.lastrowid or 0)
            if self.max_items > 0:
                conn.execute(
                    """
                    DELETE FROM translations
                    WHERE id NOT IN (
                        SELECT id FROM translations ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (self.max_items,),
                )
            conn.commit()
            return row_id

    def query(self, search: str = "", limit: int = 300) -> list[TranslationItem]:
        with self._lock, closing(self._connect()) as conn:
            if search.strip():
                like = f"%{search.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM translations
                    WHERE source_text LIKE ? OR translated_text LIKE ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM translations ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        items: list[TranslationItem] = []
        for r in rows:
            items.append(
                TranslationItem(
                    id=r["id"],
                    created_iso=r["created_iso"],
                    timestamp=r["time_label"],
                    source_lang=r["source_lang"],
                    target_lang=r["target_lang"],
                    source_text=r["source_text"],
                    translated_text=r["translated_text"],
                    provider_label=r["provider_label"],
                    latency=LatencyMetrics(
                        stt_ms=float(r["stt_ms"] or 0),
                        translate_ms=float(r["translate_ms"] or 0),
                        tts_ms=float(r["tts_ms"] or 0),
                    ),
                )
            )
        return items

    def clear(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("DELETE FROM translations")
            conn.commit()

    def count(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM translations").fetchone()
            return int(row[0]) if row else 0
