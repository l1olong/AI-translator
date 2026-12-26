"""Application bootstrap: logging, dark theme, single-instance guard, Qt event loop."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from voxflow import __app_name__
from voxflow.config import get_app_data_dir, load_config
from voxflow.history import HistoryStore
from voxflow.ui.main_window import MainWindow
from voxflow.ui.theme import DARK_QSS


def _setup_logging() -> None:
    log_path: Path = get_app_data_dir() / "voxflow.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(str(log_path), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def main() -> int:
    _setup_logging()
    # Enable crisp HiDPI scaling on Windows 10/11
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(DARK_QSS)

    cfg = load_config()
    history = HistoryStore(max_items=cfg.max_history_items)
    win = MainWindow(cfg, history)
    if not cfg.start_minimized:
        win.show()
    return app.exec()
