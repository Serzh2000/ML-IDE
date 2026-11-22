"""Окно «Горячие клавиши»: список строится из реально зарегистрированных действий окна."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout

from . import style


class ShortcutsDialog(QDialog):
    def __init__(self, entries, mouse_html="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Горячие клавиши")
        self.resize(640, 640)
        lay = QVBoxLayout(self)
        tbl = QTableWidget(len(entries), 2)
        tbl.setHorizontalHeaderLabels(["Действие", "Клавиши"])
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        for r, (name, keys) in enumerate(sorted(entries, key=lambda e: e[0].lower())):
            tbl.setItem(r, 0, QTableWidgetItem(name))
            tbl.setItem(r, 1, QTableWidgetItem(keys))
        self.table = tbl
        lay.addWidget(tbl, 1)
        note = QLabel("Однобуквенные клавиши работают и при русской раскладке (на той же физической клавише).")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{style.MUTED}")
        lay.addWidget(note)
        if mouse_html:
            head = mouse_html.split("<h3>Клавиатура</h3>")[0]
            lab = QLabel(head)
            lab.setWordWrap(True)
            lay.addWidget(lab)
