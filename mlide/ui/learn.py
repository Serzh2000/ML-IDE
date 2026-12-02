"""Справочник, советник по настройкам, запуск и «живое» объяснение обучения."""
from __future__ import annotations

from . import winflags

import csv
import html
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QProcess, QProcessEnvironment, QRectF, QThread, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
                               QTextBrowser, QVBoxLayout, QWidget)

from .. import paths, textio
from .. import knowledge as K
from ..i18n import T
from . import icons, style

def find_python() -> str:
    """Default interpreter for training. A path under WindowsApps is usually the Microsoft Store stub
    (it opens the Store instead of running anything), so any other interpreter is preferred over it."""
    fallback = ""
    for name in ("python", "python3", "py"):
        p = shutil.which(name)
        if p and "windowsapps" not in p.lower():
            return p
        fallback = fallback or p or ""
    return fallback


def find_latest_csv(folder_text: str):
    """runs/<task?>/<name>/results.csv самого свежего запуска (ограниченная глубина); None, если папки/файлов нет."""
    if not (folder_text or "").strip():
        return None
    d = Path(folder_text.strip()) / "runs"
    try:
        if not d.is_dir():
            return None
        files = [p for pat in ("*/results.csv", "*/*/results.csv") for p in d.glob(pat)]
        files.sort(key=lambda p: p.stat().st_mtime)
    except OSError:
        return None
    return files[-1] if files else None


_LIVE_THREADS: set = set()          # потоки поиска живут до своего конца, даже если окно уже закрыто


class BgFunc(QThread):
    """Выполняет fn(*args) вне GUI-потока и отдаёт результат сигналом result."""
    result = Signal(object)

    def __init__(self, fn, *args):
        super().__init__()
        self._fn, self._args = fn, args
        self.cancelled = False
        _LIVE_THREADS.add(self)
        self.finished.connect(lambda: _LIVE_THREADS.discard(self))

    def run(self):
        try:
            r = self._fn(*self._args)
        except Exception:  # noqa
            r = None
        if not self.cancelled:
            self.result.emit(r)


PROC_ERRORS = {
    QProcess.FailedToStart: "не удалось запустить - проверьте путь к Python (файл не найден или это не программа)",
    QProcess.Crashed: "процесс аварийно завершился",
}


def cards_html(items):
    """Render status messages with a compact icon and an aligned heading and body."""
    rows = []
    for level, title, text in items:
        rows.append(
            f"<tr><td width='24' valign='top' style='padding:2px 6px 0 4px'>{icons.status_img(level, 14)}</td>"
            f"<td valign='top' style='padding:0 6px 12px 0'>"
            f"<p style='margin:0 0 3px 0'><b>{title}</b></p>{text}</td></tr>"
        )
    return f"<table width='100%' cellspacing='0' cellpadding='0'>{''.join(rows)}</table>" if rows else ""


# =============================================================================== справочник
class HelpDialog(QDialog):
    def __init__(self, shortcuts_html: str, parent=None, start: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Справочник")
        self.resize(980, 640)
        self.entries: list[tuple[str, str, str]] = []     # (section, title, html)
        for t, h in K.GUIDES:
            self.entries.append(("Руководства", t, f"<h2>{t}</h2>{h}"))
        self.entries.append(("Руководства", "Горячие клавиши", shortcuts_html))
        for g in K.GLOSSARY:
            self.entries.append(("Словарь терминов", g[0], K.glossary_html(g)))

        lay = QHBoxLayout(self)
        sp = QSplitter()
        lay.addWidget(sp)
        left = QWidget()
        v = QVBoxLayout(left)
        v.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск: mAP, переобучение, batch…")
        self.search.textChanged.connect(self._fill)
        self.lst = QListWidget()
        v.addWidget(self.search)
        v.addWidget(self.lst, 1)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        sp.addWidget(left)
        sp.addWidget(self.view)
        sp.setSizes([300, 680])
        self.lst.currentItemChanged.connect(self._show)
        self._fill()
        if start:
            for r in range(self.lst.count()):
                if self.lst.item(r).text().startswith(start):
                    self.lst.setCurrentRow(r)
                    break

    def _fill(self):
        q = self.search.text().strip().lower()
        self.lst.blockSignals(True)
        self.lst.clear()
        last = None
        for sec, title, h in self.entries:
            if q and q not in title.lower() and q not in re.sub("<[^>]+>", " ", h).lower():
                continue
            if sec != last:
                it = QListWidgetItem(T(sec).upper())
                it.setFlags(Qt.NoItemFlags)
                f = it.font()
                f.setBold(True)
                f.setPointSize(8)
                it.setFont(f)
                self.lst.addItem(it)
                last = sec
            it = QListWidgetItem("   " + title)
            it.setData(Qt.UserRole, h)
            self.lst.addItem(it)
        self.lst.blockSignals(False)
        for r in range(self.lst.count()):
            if self.lst.item(r).data(Qt.UserRole):
                self.lst.setCurrentRow(r)
                break
        else:
            self.view.setHtml("<p>Ничего не найдено.</p>")

    def _show(self, cur, _):
        if cur is not None and cur.data(Qt.UserRole):
            self.view.setHtml(cur.data(Qt.UserRole))


# =============================================================================== советник
class AdvisorDialog(QDialog):
    def __init__(self, project, parent=None, can_apply=True):
        super().__init__(parent)
        self.setWindowTitle("Советник по настройкам")
        self.resize(720, 640)
        self.settings, advice = K.analyze(project)
        lay = QVBoxLayout(self)
        intro = QLabel("Анализ вашего датасета: что в нём хорошо, что стоит исправить и какие настройки обучения "
                       "подойдут. Это эвристики на основе практики - ориентир, а не закон.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        v = QTextBrowser()
        v.setHtml(cards_html([(a.level, a.title, a.text) for a in advice]))
        lay.addWidget(v, 1)
        b = QDialogButtonBox()
        if self.settings and can_apply:
            b.addButton("Применить к экспорту", QDialogButtonBox.AcceptRole)
        b.addButton(QDialogButtonBox.Close)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        lay.addWidget(b)


# =============================================================================== графики
def fill_quality_chart(chart, S):
    """Select quality metrics for the trained task."""
    if any(v is not None for v in S.get("miou", [])):
        chart.series = [("miou", "mIoU", "#2ecc71"), ("pixel_acc", "Точность по пикселям", "#a29bfe")]
        chart.set_data(S["epoch"], {"miou": S["miou"], "pixel_acc": S["pixel_acc"]})
    elif any(v is not None for v in S.get("acc", [])) and not any(v is not None for v in S["map50"]):
        chart.series = [("acc", "точность top-1 (accuracy)", "#2ecc71")]
        chart.set_data(S["epoch"], {"acc": S["acc"]})
    else:
        chart.series = [("map50", "mAP50", "#2ecc71"), ("p", "precision", "#a29bfe"), ("r", "recall", "#fd79a8")]
        chart.set_data(S["epoch"], {"map50": S["map50"], "p": S["p"], "r": S["r"]})


class LineChart(QWidget):
    def __init__(self, title, hint, series, parent=None):
        super().__init__(parent)
        self.title, self.hint, self.series = title, hint, series     # series: [(key, label, color)]
        self.xs, self.data = [], {}
        self.setMinimumHeight(170)
        self.setToolTip(hint)

    def set_data(self, xs, data):
        self.xs, self.data = xs, data
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(style.CHART))
        p.setPen(QColor(style.TEXT))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.drawText(10, 16, self.title)
        # легенда
        x = 10
        p.setFont(QFont("Segoe UI", 8))
        for key, label, col in self.series:
            p.setPen(QPen(QColor(style.chart_color(col)), 3))
            p.drawLine(x, 30, x + 14, 30)
            p.setPen(QColor(style.MUTED))
            p.drawText(x + 18, 34, label)
            x += 24 + p.fontMetrics().horizontalAdvance(T(label)) + 8
        r = QRectF(44, 42, self.width() - 56, self.height() - 62)
        vals = [v for k, _l, _c in self.series for v in self.data.get(k, []) if v is not None and np.isfinite(v)]
        if not vals or len(self.xs) < 1:
            p.setPen(QColor(style.MUTED))
            p.drawText(r, Qt.AlignCenter, "ждём данные первой эпохи…")
            return
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            hi = lo + 1
        pad = (hi - lo) * 0.08
        lo, hi = max(0, lo - pad) if lo >= 0 else lo - pad, hi + pad
        x0, x1 = min(self.xs), max(self.xs)
        if x1 == x0:
            x1 = x0 + 1
        p.setPen(QPen(QColor(style.BORDER), 1))
        for i in range(5):
            y = r.top() + r.height() * i / 4
            p.drawLine(r.left(), y, r.right(), y)
            p.setPen(QColor(style.MUTED))
            p.drawText(2, int(y + 4), f"{hi - (hi - lo) * i / 4:.2f}")
            p.setPen(QPen(QColor(style.BORDER), 1))
        p.setPen(QColor(style.MUTED))
        p.drawText(int(r.left()), int(r.bottom() + 14), f"эпоха {x0:.0f}")
        p.drawText(int(r.right() - 60), int(r.bottom() + 14), f"эпоха {x1:.0f}")
        for key, _l, col in self.series:
            ys = self.data.get(key, [])
            pts = [QPointF(r.left() + (xv - x0) / (x1 - x0) * r.width(),
                           r.bottom() - (yv - lo) / (hi - lo) * r.height())
                   for xv, yv in zip(self.xs, ys) if yv is not None and np.isfinite(yv)]
            if len(pts) >= 2:
                p.setPen(QPen(QColor(style.chart_color(col)), 2))
                p.drawPolyline(QPolygonF(pts))
            elif pts:
                p.setBrush(QColor(style.chart_color(col)))
                p.drawEllipse(pts[0], 3, 3)


# =============================================================================== обучение


def diagnose_exit(code, log):
    """Переводит код выхода и хвост журнала в понятное объяснение: (заголовок, html-текст)."""
    c = code & 0xFFFFFFFF
    low = log.lower()
    why, todo = [], []
    if "[ml ide] resume unavailable:" in low:
        why.append("В выбранном файле нет состояния незавершённого обучения.")
        todo.append("Выберите last.pt из прерванного запуска, в котором завершилась хотя бы одна эпоха.")
    if "[ml ide] resume dataset missing:" in low:
        why.append("Исходный датасет по пути из чекпоинта не найден.")
        todo.append("Верните датасет по исходному пути, указанному в журнале, и продолжите обучение.")
    if "'val:' key missing" in log or "'train' and 'val' are required" in low:
        why.append("В data.yaml нет проверочной части (val).")
        todo.append("Сделайте экспорт заново (окно «Экспорт датасета»): новая версия всегда записывает val. "
                    "Если картинок мало или все похожи - добавьте ещё изображений.")
    if "no module named" in low and "ultralytics" in low:
        why.append("Не установлен пакет ultralytics.")
        todo.append("Нажмите «Установить ultralytics».")
    if "out of memory" in low or "winerror 1455" in low or "paging file" in low:
        why.append("Не хватило памяти (видеопамяти или оперативной).")
        todo.append("В экспорте уменьшите batch (например до 4) и размер изображения (например до 416), закройте другие программы.")
    if "cuda" in low and ("error" in low or "not available" in low) and not why:
        why.append("Проблема с видеокартой или драйвером CUDA.")
        todo.append("Нажмите «Видеокарта…» и установите PyTorch под вашу видеокарту, либо обучайте на процессоре.")
    if c == 0xC0000005 and not why:
        why.append("Python аварийно завершился (ошибка доступа к памяти, код 0xC0000005). Обычно так бывает, "
                   "когда не хватает оперативной памяти, при сбое установленного PyTorch или из-за антивируса.")
        todo.append("В экспорте поставьте batch 4 и размер изображения 416, закройте другие программы и запустите снова. "
                    "Если повторяется - нажмите «Установить ultralytics» (переустановит пакеты) или запустите train.py "
                    "в окне командной строки и пришлите последние строки журнала.")
    elif c in (0xC000013A, 0xC0000142) and not why:
        why.append("Процесс был закрыт (окно, антивирус или завершение Python).")
    if not why:
        why.append(f"Обучение завершилось с кодом {code}.")
        todo.append("Последние строки журнала внизу показывают причину.")
    err = ""
    for ln in reversed([x.strip() for x in log.splitlines() if x.strip()]):
        if re.search(r"(error|exception|ошибка)", ln, re.I):
            err = ln[:300]
            break
    text = " ".join(html.escape(x) for x in why) + "<br><br><b>Что делать:</b> " + " ".join(html.escape(x) for x in todo)
    if err:
        text += "<br><br><i>Последняя ошибка в журнале:</i> " + html.escape(err)
    return "Обучение прервалось", text


def export_failed_card(log):
    """Обучение завершилось, но экспорт ONNX упал: это не «обучение прервано»."""
    reason = ""
    for ln in reversed(log.splitlines()):
        if "[ML IDE] export failed:" in ln:
            reason = ln.split("export failed:", 1)[1].strip()[:300]
            break
    text = ("Обучение завершено, модель сохранена в runs/.../weights (best.pt). Не удалось только преобразовать её в ONNX "
            "(он нужен для автоаннотации в ML IDE).")
    if reason:
        text += "<br><br><i>Причина:</i> " + html.escape(reason)
    text += ("<br><br><b>Что делать:</b> проверьте, что установлены пакеты <code>onnx</code> и <code>onnxruntime</code> "
             "(<code>pip install onnx onnxruntime</code>), и выполните в папке экспорта: "
             "<code>yolo export model=runs/.../weights/best.pt format=onnx</code>. Либо используйте окно «Экспорт модели».")
    return ("warn", "Обучение завершено, экспорт ONNX не удался", text)


class TrainDialog(QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обучение модели")
        scr = self.screen().availableGeometry() if self.screen() else None
        self.resize(min(1180, int(scr.width() * 0.95)) if scr else 1180, min(780, int(scr.height() * 0.9)) if scr else 780)
        self.project = project
        self.proc: QProcess | None = None
        self.total_epochs = 0
        self.started_mtime = 0.0
        self._last_csv = None
        self._resume_dir = None

        lay = winflags.scroll_layout(self)
        intro = QLabel("Запускает <code>train.py</code> из папки экспорта (формат Ultralytics) или продолжает обучение из "
                       "<code>last.pt</code>, рисует графики и "
                       "<b>объясняет простым языком</b>, что сейчас происходит и что делать. Нужны Python с пакетом "
                       "<code>ultralytics</code> (кнопка «Установить» сделает это) - желательно с видеокартой Nvidia.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        f = QFormLayout()
        row = QHBoxLayout()
        self._synced_dir = project.export.get("out_dir", "")
        self.folder = QLineEdit(self._synced_dir)
        self.folder.textChanged.connect(self._folder_changed)
        b = QPushButton("Обзор…")
        b.clicked.connect(self._browse)
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        f.addRow("Папка экспорта (с train.py)", row)
        row = QHBoxLayout()
        self.py = QLineEdit(find_python())
        b = QPushButton("Проверить")
        b.clicked.connect(self.check_env)
        b2 = QPushButton("Установить ultralytics")
        b2.clicked.connect(self.install)
        row.addWidget(self.py, 1)
        bg = QPushButton("Видеокарта…")
        bg.setToolTip("<p>Есть ли у вас видеокарта Nvidia и как включить её для обучения (CUDA); бесплатные варианты с GPU.</p>")
        bg.clicked.connect(lambda: __import__("mlide.ui.help_dialogs", fromlist=["x"]).GpuHelpDialog(self).exec())
        row.addWidget(b)
        row.addWidget(b2)
        row.addWidget(bg)
        f.addRow("Python", row)
        lay.addLayout(f)

        row = QHBoxLayout()
        self.start_btn = QPushButton("Начать обучение")
        self.start_btn.setIcon(icons.icon("start"))
        self.start_btn.clicked.connect(self.start)
        self.resume_btn = QPushButton("Продолжить из чекпоинта…")
        self.resume_btn.setIcon(icons.icon("refresh"))
        self.resume_btn.clicked.connect(self.resume)
        self.stop_btn = QPushButton("Остановить")
        self.stop_btn.setIcon(icons.icon("stop"))
        self.stop_btn.clicked.connect(self._stop_clicked)
        self.stop_btn.setEnabled(False)
        ob = QPushButton("Открыть папку результатов")
        ob.clicked.connect(self.open_results)
        self.status = QLabel("")
        for _b in (self.start_btn, self.resume_btn, self.stop_btn, ob):
            _b.setAutoDefault(False)
            _b.setMinimumWidth(_b.sizeHint().width() + 12)
        row.addWidget(self.start_btn)
        row.addWidget(self.resume_btn)
        row.addWidget(self.stop_btn)
        row.addWidget(ob)
        row.addWidget(self.status, 1)
        lay.addLayout(row)

        sp = QSplitter(Qt.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.c_loss = LineChart("Ошибка (loss) - чем меньше, тем лучше",
                                "Ошибка модели. Должна плавно снижаться. Если на проверке (val) растёт - переобучение.",
                                [("tbox", "обучение (train)", "#4da3ff"), ("vbox", "проверка (val)", "#ff9f43")])
        self.c_map = LineChart("Качество - чем больше, тем лучше",
                               "mAP50 - общее качество; precision - доля верных находок; recall - доля найденных объектов.",
                               [("map50", "mAP50", "#2ecc71"), ("p", "precision", "#a29bfe"), ("r", "recall", "#fd79a8")])
        lv.addWidget(self.c_loss)
        lv.addWidget(self.c_map)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        lv.addWidget(QLabel("Журнал"))
        lv.addWidget(self.log, 1)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("<b>Что сейчас происходит</b>"))
        self.explain = QTextBrowser()
        rv.addWidget(self.explain, 1)
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setSizes([640, 520])
        lay.addWidget(sp, 1)

        self.folder.setToolTip("<p>Папка, в которую вы экспортировали датасет: в ней лежат train.py, data.yaml и появится runs/.</p>")
        self.py.setToolTip("<p>Путь к python.exe, в котором установлен ultralytics. Если пакета нет - нажмите «Установить ultralytics».</p>")
        self.start_btn.setToolTip("<p>Запустить train.py. Окно можно закрыть: обучение продолжится в фоне.</p>")
        self.resume_btn.setToolTip("<p>Выберите last.pt из прерванного запуска. Исходный датасет и число эпох берутся из чекпоинта.</p>")
        self.stop_btn.setToolTip("<p>Остановить обучение. Уже завершённые эпохи сохраняются в weights/last.pt.</p>")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(2000)
        self._first_load()

    # ---- helpers
    def set_project(self, project):
        """Called every time the dialog is shown: follow the project's latest export folder (unless busy)."""
        self.project = project
        d = project.export.get("out_dir", "")
        if not self.running and d and d != self._synced_dir:
            self._synced_dir = d
            self.folder.setText(d)
            self._first_load()

    def _dir(self) -> Path:
        return Path(self.folder.text().strip())

    def _folder_changed(self):
        if not self.running:
            self._resume_dir = None
            self._last_csv = None

    def _browse(self):
        if self.running:
            return
        d = QFileDialog.getExistingDirectory(self, "Папка экспорта", self.folder.text())
        if d:
            self.folder.setText(d)
            self._first_load()

    def _append(self, text):
        self.log.appendPlainText(text)

    def _find_csv(self):
        return find_latest_csv(self.folder.text())

    def _read_total_epochs(self):
        try:
            t = (self._dir() / "train.py").read_text(encoding="utf-8")
            m = re.search(r"epochs=(\d+)", t)
            self.total_epochs = int(m.group(1)) if m else 0
        except Exception:
            self.total_epochs = 0

    @property
    def running(self):
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def _first_load(self):
        self._read_total_epochs()
        self.poll(force=True)

    # ---- environment
    def _idle_status(self):
        """Статус после «Проверки»/«Установки»: если обучение ещё идёт - возвращаем его статус, а не пустую строку."""
        self.status.setText("идёт обучение…" if self.running else "")

    def _run_quick(self, args, title):
        py = self.py.text().strip()
        if not py:
            QMessageBox.warning(self, title, "Укажите путь к Python (python.exe).")
            return
        pr = QProcess(self)
        env = paths.child_qenv()
        env.insert("PYTHONIOENCODING", "utf-8")
        pr.setProcessEnvironment(env)
        pr.setProcessChannelMode(QProcess.MergedChannels)
        pr.finished.connect(lambda *_: (self._append(textio.decode_stream(pr, pr.readAllStandardOutput())),
                                        self._idle_status(), pr.deleteLater()))

        def failed(err):
            if err == QProcess.FailedToStart:       # `finished` is never emitted in this case
                self._append(f"--- {title}: {PROC_ERRORS[err]}: {py} ---")
                self._idle_status()
        pr.errorOccurred.connect(failed)
        self.status.setText(f"{title}…")
        with paths.child_launch():           # без каталога DLL приложения (иначе Python падает с 0xC0000005)
            pr.start(py, args)
            pr.waitForStarted(8000)
        return pr

    def check_env(self):
        self._append("--- проверка окружения ---")
        self._chk = self._run_quick(["-c", "import sys;print(sys.version);import ultralytics,torch;"
                                           "print('ultralytics',ultralytics.__version__,'torch',torch.__version__,"
                                           "'CUDA доступна:',torch.cuda.is_available())"], "Проверка")

    def install(self):
        if QMessageBox.question(self, "Установка", "Будет выполнено <b>pip install ultralytics</b> (скачает несколько "
                                "сотен МБ, включая PyTorch). Продолжить?") != QMessageBox.Yes:
            return
        self._append("--- установка ultralytics (это может занять несколько минут) ---")
        self._inst = self._run_quick(["-m", "pip", "install", "ultralytics"], "Установка")
        if self._inst:
            self._inst.readyReadStandardOutput.connect(
                lambda: self._append(textio.decode_stream(self._inst, self._inst.readAllStandardOutput()).rstrip()))

    def _torch_cuda_state(self, py):
        """Проверка PyTorch выбранного Python в фоновом потоке (окно остаётся живым): 'yes' / 'no' / 'unknown'."""
        from .help_dialogs import torch_cuda_state
        return self._bg_call(lambda: torch_cuda_state(py), "unknown", "проверка видеокарты в PyTorch…")

    def _gpu_info(self):
        """nvidia-smi в фоне (результат кэшируется); пока идёт - окно живое, статус «Проверяю видеокарту…»."""
        from .help_dialogs import cached_gpu, detect_gpu
        g = cached_gpu()
        return g if g is not None else self._bg_call(detect_gpu, {"found": False}, "Проверяю видеокарту…")

    def _bg_call(self, fn, default, text):
        import threading
        from PySide6.QtCore import QEventLoop
        res = {}
        th = threading.Thread(target=lambda: res.setdefault("v", fn()), daemon=True)
        th.start()
        self.status.setText(text)
        self.start_btn.setEnabled(False)                  # нельзя нажать «Начать» повторно, пока идёт проверка
        self.resume_btn.setEnabled(False)
        loop = QEventLoop()
        tm = QTimer()
        tm.timeout.connect(lambda: loop.quit() if not th.is_alive() else None)
        tm.start(100)
        loop.exec()
        tm.stop()
        self.start_btn.setEnabled(True)
        self.resume_btn.setEnabled(True)
        self.status.setText("")
        return res.get("v", default)

    # ---- start / stop
    def start(self):
        if self.running:
            return
        if not self.folder.text().strip():
            QMessageBox.warning(self, "Обучение", "Укажите папку экспорта (в ней лежит train.py).")
            return
        d = self._dir()
        if not (d / "train.py").exists():
            box = QMessageBox(QMessageBox.Question, "Обучение", "В папке нет train.py. Нужно сделать экспорт в формате "
                              "Ultralytics с галочкой «Создать train.py». Открыть окно экспорта сейчас?", parent=self)
            go = box.addButton("Открыть экспорт", QMessageBox.AcceptRole)
            box.addButton("Отмена", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is not go:
                return
            main = self.parent()
            if main is None or not hasattr(main, "export"):
                return
            main.export()                                   # то же окно, что Ctrl+E
            out = self.project.export.get("out_dir", "")
            if out:
                self.folder.setText(out)
                self._synced_dir = out
            if (self._dir() / "train.py").exists():
                self.raise_()
                self.start()                                # экспорт готов - сразу продолжаем обучение
            return
        py = self.py.text().strip()
        if not py:
            QMessageBox.warning(self, "Обучение", "Укажите путь к Python.")
            return
        self._read_total_epochs()
        if not getattr(self, "_gpu_checked", False) and (self.total_epochs == 0 or self.total_epochs > 10):
            from .help_dialogs import GpuHelpDialog
            has_gpu = bool(self._gpu_info().get("found"))
            warn = ""
            if not has_gpu:
                warn = ("Видеокарта Nvidia не найдена, обучение пойдёт на процессоре. Это в десятки раз медленнее: полное обучение "
                        "(100 эпох) может занять много часов. Для пробы в экспорте поставьте 5-10 эпох и меньший размер изображения.")
            elif self._torch_cuda_state(py) == "no":
                warn = ("Видеокарта Nvidia есть, но установленный в этом Python PyTorch её не видит (версия без CUDA), поэтому обучение "
                        "пойдёт на процессоре и будет в десятки раз медленнее. Нажмите «Про видеокарту…», чтобы поставить PyTorch с CUDA.")
            if warn:
                box = QMessageBox(QMessageBox.Warning, "Обучение", warn, parent=self)
                go = box.addButton("Всё равно начать", QMessageBox.AcceptRole)
                gpu = box.addButton("Про видеокарту…", QMessageBox.ActionRole)
                box.addButton("Отмена", QMessageBox.RejectRole)
                box.exec()
                if box.clickedButton() is gpu:
                    GpuHelpDialog(self, python=py).exec()
                    return
                if box.clickedButton() is not go:
                    return
            self._gpu_checked = True                        # предупреждаем один раз за сеанс окна
        self._launch(py, d, ["-u", "train.py"])

    def resume(self):
        if self.running:
            return
        py = self.py.text().strip()
        if not py:
            QMessageBox.warning(self, "Обучение", "Укажите путь к Python.")
            return
        previous = self._resume_dir
        if previous is None and self._last_csv is not None:
            previous = self._last_csv.parent
        initial = previous / "weights" / "last.pt" if previous else self._dir()
        selected, _ = QFileDialog.getOpenFileName(self, "Выберите last.pt из прерванного запуска", str(initial),
                                                  "Чекпоинт PyTorch (*.pt)")
        if not selected:
            return
        checkpoint = Path(selected).resolve()
        if not checkpoint.is_file() or checkpoint.suffix.lower() != ".pt":
            QMessageBox.warning(self, "Обучение", "Укажите существующий чекпоинт .pt.")
            return
        run_dir = checkpoint.parent.parent if checkpoint.parent.name.lower() == "weights" else checkpoint.parent
        directory = next((p for p in (run_dir, *run_dir.parents) if (p / "train.py").is_file()), run_dir)
        self.total_epochs = 0
        self._launch(py, directory, ["-u", str(paths.resource("assets/train_resume.py")), str(checkpoint)],
                     resume_dir=run_dir)

    def _launch(self, py, directory, args, resume_dir=None):
        scan = getattr(self, "_scan_th", None)
        if scan is not None:
            scan.cancelled = True
            self._scan_th = None
        self._poll_again = None
        self._resume_dir = resume_dir
        self._stopped = False
        self._tail = ""
        self._head: list[str] = []
        self._cr_open = False
        proc = self.proc = QProcess(self)
        proc.setWorkingDirectory(str(directory))
        env = paths.child_qenv()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_out)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        import time
        self.started_mtime = time.time()
        self.log.clear()
        self.c_loss.set_data([], {})
        self.c_map.set_data([], {})
        self.start_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.folder.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText("идёт обучение…")
        self.explain.setHtml(cards_html(K.explain_training(K.parse_rows([]), self.total_epochs)))
        # last: a failed start reports through errorOccurred synchronously, from inside start()
        with paths.child_launch():           # без каталога DLL приложения (иначе Python падает с 0xC0000005)
            proc.start(py, args)
            proc.waitForStarted(8000)

    def _stop_clicked(self):
        if not self.running:
            return
        if QMessageBox.question(self, "Остановить обучение?", "Обучение будет прервано. Уже сохранённые эпохи останутся "
                                "в папке запуска (weights/last.pt и best.pt). Остановить?") == QMessageBox.Yes:
            self.stop()

    def stop(self, wait=False):
        if not self.running:
            return
        self._stopped = True
        pid = self.proc.processId()
        if sys.platform == "win32" and pid:
            # kill() ends only the main python.exe; DataLoader workers would live on and keep the GPU busy
            import subprocess
            try:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=10,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            except Exception:
                pass
        self.proc.kill()
        self._append("--- остановлено пользователем ---")
        if wait:
            self.proc.waitForFinished(5000)

    def _on_error(self, err):
        if err != QProcess.FailedToStart:           # other errors are followed by `finished`
            return
        self.start_btn.setEnabled(True)
        self.resume_btn.setEnabled(True)
        self.folder.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status.setText("не запущено")
        msg = f"{PROC_ERRORS[err]}: {self.py.text().strip()}"
        self._append(f"--- {msg} ---")
        self.explain.setHtml(cards_html([("warn", "Обучение не запустилось", html.escape(msg))]))
        if self.proc is not None:
            self.proc.deleteLater()
            self.proc = None

    def _on_out(self):
        text = textio.decode_stream(self.proc, self.proc.readAllStandardOutput())
        self._feed_log(text)

    def _feed_log(self, text):
        """Добавляет вывод в журнал: неполная строка ждёт продолжения, '\\r' (прогресс tqdm) заменяет последнюю строку,
        первые строки (например, ссылка на загрузку весов) хранятся отдельно и не вытесняются."""
        text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", getattr(self, "_tail", "") + text)
        parts = re.split(r"(\r\n|\n|\r)", text)
        self._tail = parts.pop()                      # незавершённый хвост
        i = 0
        while i + 1 < len(parts):
            ln, sep = parts[i].rstrip(), parts[i + 1]
            i += 2
            if not ln.strip():
                continue
            if getattr(self, "_resume_dir", None) is not None and ln.startswith("[ML IDE] resume run: "):
                try:
                    info = json.loads(ln.removeprefix("[ML IDE] resume run: "))
                    self._resume_dir = Path(info["directory"])
                    self.total_epochs = int(info["epochs"])
                except (KeyError, TypeError, ValueError):
                    pass
                continue
            if getattr(self, "_cr_open", False):
                self._replace_last(ln)
            else:
                self._append(ln)
                if len(self._head) < 30:
                    self._head.append(ln)
            self._cr_open = (sep == "\r")

    def _replace_last(self, ln):
        cur = self.log.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        cur.movePosition(cur.MoveOperation.StartOfBlock, cur.MoveMode.KeepAnchor)
        cur.removeSelectedText()
        cur.insertText(ln)

    def _log_text_for_diag(self):
        """Хвост журнала + сохранённое начало (если оно уже вытеснено)."""
        tail = self.log.toPlainText()[-6000:] + (("\n" + self._tail) if getattr(self, "_tail", "") else "")
        return "\n".join(getattr(self, "_head", [])) + "\n" + tail

    def _on_finished(self, code, _status):
        self.start_btn.setEnabled(True)
        self.resume_btn.setEnabled(True)
        self.folder.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if self.proc is not None:
            try:
                self._feed_log(textio.decode_stream(self.proc, self.proc.readAllStandardOutput()))
            except Exception:  # noqa
                pass
        if self._tail.strip():
            self._append(self._tail.strip())
            self._tail = ""
        log = self._log_text_for_diag()
        stopped = getattr(self, "_stopped", False)
        export_failed = (not stopped) and code == 0 and "[ML IDE] export failed:" in log
        extra = []
        if stopped:
            self.status.setText("остановлено пользователем")
            extra = [("info", "Остановлено пользователем",
                      "После первой сохранённой эпохи можно продолжить обучение. Нажмите «Продолжить из чекпоинта…» "
                      "и выберите <code>weights/last.pt</code> из папки запуска.")]
        elif export_failed:
            self.status.setText("обучение завершено, экспорт ONNX не удался")
            extra = [export_failed_card(log)]
        elif code == 0:
            self.status.setText("завершено")
        else:
            self.status.setText("обучение прервано, причина - справа")
            title, text = diagnose_exit(code, log[-6000:])
            extra = [("warn", title, text)]
        self.poll(force=True, finished=True, extra=extra)
        if self.proc is not None:
            self.proc.deleteLater()
            self.proc = None

    # ---- polling results.csv
    def poll(self, force=False, finished=None, extra=None):
        if not (self.running or force):
            return
        extra = list(extra or [])
        if finished is None:
            finished = not self.running                  # старый завершённый запуск не «растёт» - процесса нет
        if self._resume_dir is not None:
            csv_path = self._resume_dir / "results.csv"
            self._poll_apply(csv_path if csv_path.is_file() else None, finished, extra)
            return
        txt = self.folder.text().strip()
        if not txt or not (Path(txt) / "runs").is_dir():          # нечего сканировать - без потока
            self._poll_apply(None, finished, extra)
            return
        old = getattr(self, "_scan_th", None)
        if old is not None and old.isRunning():                   # поиск уже идёт - повторим после него
            self._poll_again = (finished, extra)
            return
        if not self.running and not self.status.text():
            self.status.setText("Ищу результаты…")
        th = self._scan_th = BgFunc(find_latest_csv, txt)
        th.result.connect(lambda p, th=th: self._scan_done(th, p, finished, extra))
        th.start()

    def _scan_done(self, th, csvp, finished, extra):
        if th.cancelled:
            return
        if self.status.text() == "Ищу результаты…":
            self.status.setText("")
        self._poll_apply(csvp, finished, extra)
        again = getattr(self, "_poll_again", None)
        self._poll_again = None
        if again:
            self.poll(force=True, finished=again[0], extra=again[1])

    def _poll_apply(self, csvp, finished, extra):
        if not csvp:
            if extra:                                    # старый результат, ждём новый (но итоговые карточки показываем)
                self.explain.setHtml(cards_html(extra))
            return
        try:
            if self.running and self._resume_dir is None and csvp.stat().st_mtime < self.started_mtime - 5:
                return
            with open(csvp, encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            if extra:
                self.explain.setHtml(cards_html(extra))
            return
        S = K.parse_rows(rows)
        self._last_csv = csvp
        self.c_loss.set_data(S["epoch"], {"tbox": S["tbox"], "vbox": S["vbox"]})
        fill_quality_chart(self.c_map, S)
        self.explain.setHtml(cards_html(extra + list(K.explain_training(S, self.total_epochs, finished=finished))))

    def open_results(self):
        d = self._resume_dir or self._dir() / "runs"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d if d.exists() else self._dir())))

    def closeEvent(self, e):
        if self.running:
            self.hide()            # обучение продолжается в фоне; окно можно открыть снова из меню
            e.ignore()
        else:
            self._cancel_scan()
            super().closeEvent(e)

    def _cancel_scan(self):
        th = getattr(self, "_scan_th", None)
        if th is not None:
            th.cancelled = True

    def reject(self):
        if self.running:
            self.hide()
            return
        self._cancel_scan()
        super().reject()
