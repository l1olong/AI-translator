"""Searchable translation history panel with copy, export, and clear actions."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from voxflow.history import HistoryStore


class HistoryView(QWidget):
    def __init__(self, store: HistoryStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = store

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        hdr = QHBoxLayout()
        title = QLabel("Історія перекладів", self)
        title.setObjectName("PageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.lbl_count = QLabel("0 записів", self)
        self.lbl_count.setObjectName("Muted")
        hdr.addWidget(self.lbl_count)
        lay.addLayout(hdr)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Пошук за англійським або українським текстом…")
        self.search_edit.textChanged.connect(self.refresh)
        bar.addWidget(self.search_edit, 1)

        btn_copy = QPushButton("Копіювати", self)
        btn_copy.clicked.connect(self._copy_selected)
        btn_export = QPushButton("Експорт .txt", self)
        btn_export.clicked.connect(self._export_txt)
        btn_clear = QPushButton("Очистити", self)
        btn_clear.clicked.connect(self._clear_all)
        bar.addWidget(btn_copy)
        bar.addWidget(btn_export)
        bar.addWidget(btn_clear)
        lay.addLayout(bar)

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["Час", "Мова", "Оригінал", "Переклад", "Затримка"])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        hdr_v = self.table.horizontalHeader()
        hdr_v.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr_v.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr_v.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr_v.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr_v.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.table, 1)

        note = QLabel("Зберігається лише текст перекладів локально на ПК. Аудіо не записується на диск.", self)
        note.setObjectName("Muted")
        lay.addWidget(note)

    def refresh(self) -> None:
        items = self.store.query(search=self.search_edit.text(), limit=300)
        self.table.setRowCount(len(items))
        for row, it in enumerate(items):
            t_item = QTableWidgetItem(it.timestamp)
            t_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            l_item = QTableWidgetItem(f"{it.source_lang.upper()}→{it.target_lang.upper()}")
            l_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            s_item = QTableWidgetItem(it.source_text)
            tr_item = QTableWidgetItem(it.translated_text)
            lat_item = QTableWidgetItem(it.latency.summary_short())
            lat_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 0, t_item)
            self.table.setItem(row, 1, l_item)
            self.table.setItem(row, 2, s_item)
            self.table.setItem(row, 3, tr_item)
            self.table.setItem(row, 4, lat_item)
        self.table.resizeRowsToContents()
        self.lbl_count.setText(f"{len(items)} записів")

    def _copy_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            return
        lines = []
        for r in rows:
            src = self.table.item(r, 2).text() if self.table.item(r, 2) else ""
            tr = self.table.item(r, 3).text() if self.table.item(r, 3) else ""
            lines.append(f"{src}\n→ {tr}")
        QApplication.clipboard().setText("\n\n".join(lines))

    def _export_txt(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Експорт історії", "voxflow_history.txt", "Text files (*.txt)")
        if not path:
            return
        items = self.store.query(limit=1000)
        lines = [
            f"[{it.created_iso}] ({it.source_lang}->{it.target_lang}) {it.source_text}\n    → {it.translated_text}"
            for it in reversed(items)
        ]
        Path(path).write_text("\n\n".join(lines), encoding="utf-8")

    def _clear_all(self) -> None:
        reply = QMessageBox.question(
            self,
            "Очистити історію",
            "Видалити всі збережені текстові переклади?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.store.clear()
            self.refresh()
