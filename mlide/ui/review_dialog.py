"""Проверка разметки обученной моделью: поиск возможных ошибок и «что размечать дальше»."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QWidget)

from .. import autolabel, dataset_eval, imgio, semantic
from ..formats import TASK_OF
from ..i18n import T
from . import winflags
from .dialogs import _guess_format, add_tips


def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def analyze_labels(gt, preds, names, conf_hi=0.5):
    """gt: [(cls, box)], preds: [Detection]. Возвращает (score, [описания проблем])."""
    issues, score = [], 0.0
    nm = lambda c: names[c] if 0 <= c < len(names) else f"#{c}"
    used = set()
    for cls, box in gt:
        best, bi = 0.0, -1
        for j, d in enumerate(preds):
            if j in used:
                continue
            v = _iou(box, d.box)
            if v > best:
                best, bi = v, j
        if bi >= 0 and best >= 0.5:
            used.add(bi)
            d = preds[bi]
            if d.cls != cls and d.conf >= conf_hi:
                issues.append(f"класс «{nm(cls)}», модель уверена ({d.conf:.2f}): «{nm(d.cls)}»")
                score += 1.0 + d.conf
        elif best < 0.3:
            issues.append(f"рамка «{nm(cls)}»: модель там ничего не видит (возможно лишняя или неточная)")
            score += 0.6
        else:
            issues.append(f"рамка «{nm(cls)}»: плохо совпадает с моделью (IoU {best:.2f}) - проверьте границы")
            score += 0.4
    for j, d in enumerate(preds):
        if j in used or d.conf < conf_hi:
            continue
        if all(_iou(d.box, b) < 0.3 for _c, b in gt):
            issues.append(f"модель видит «{nm(d.cls)}» ({d.conf:.2f}), а в разметке пусто - возможно, объект пропущен")
            score += 1.0 + d.conf
    return score, issues


def analyze_tag(tag, preds, names, conf_hi=0.5):
    """Классификация: тег кадра (индекс класса) против предсказания модели (Detection.is_cls).
    Возвращает (score, [описания], имя_предсказанного | None)."""
    nm = lambda c: names[c] if 0 <= c < len(names) else f"#{c}"
    cl = [d for d in preds if getattr(d, "is_cls", False)]
    if not cl:
        return 0.0, [], None
    top = max(cl, key=lambda d: d.conf)
    if top.cls == tag or top.conf < conf_hi:
        return 0.0, [], nm(top.cls)
    return 1.0 + top.conf, [f"класс кадра «{nm(tag)}», модель предсказывает «{nm(top.cls)}» ({top.conf:.2f})"], nm(top.cls)


class _Worker(QThread):
    progress = Signal(int, int)
    row = Signal(str, float, str)         # путь изображения, оценка, описание
    evaluation = Signal(object, int)
    done = Signal()
    failed = Signal(str)

    def __init__(self, project, model_path, mode, conf, imgsz=640, *, task="detect", iou=0.5):
        super().__init__()
        self.model_path, self.mode, self.conf, self.imgsz = model_path, mode, conf, imgsz
        self.task, self.iou = task, iou
        self._cancel = False
        # снимок данных делаем здесь, в потоке интерфейса: пока идёт проверка, пользователь может править проект
        self.names = list(project.class_names())
        self.todo = []
        for e in project.images:
            if mode == 2:
                if task == "classify":
                    if e.tag is not None and 0 <= e.tag < len(self.names):
                        self.todo.append((str(e.path), [], e.tag))
                else:
                    actual = dataset_eval.annotations_for_task(e.anns, task)
                    background = e.reviewed and e.tag is None and all(a.suggested for a in e.anns)
                    if actual or background:
                        self.todo.append((str(e.path), deepcopy(actual), None))
                continue
            real = [(a.cls, a.bbox()) for a in e.anns if not a.suggested]
            tag = getattr(e, "tag", None)
            if mode == 0 and real:
                self.todo.append((str(e.path), real, None))
            elif mode == 0 and tag is not None:                 # классификация: класс кадра без рамок
                self.todo.append((str(e.path), [], int(tag)))
            elif mode == 1 and not real and tag is None:
                self.todo.append((str(e.path), real, None))

    def cancel(self):
        self._cancel = True

    def _evaluate(self, model):
        dataset_eval.check_model_task(model, self.task)
        model_names = getattr(model, "names", None)
        if self.task == "semantic":
            names = semantic.semantic_names(self.names)
            mapping = dataset_eval.class_mapping(semantic.mask_model_names(model_names),
                                                 [semantic.canonical_mask_name(name) for name in names])
            result = semantic.SemanticMetrics(names)
        else:
            mapping = dataset_eval.class_mapping(model_names, self.names)
            result = dataset_eval.EvaluationCounts()
        skipped = 0
        for index, (path, annotations, tag) in enumerate(self.todo, 1):
            if self._cancel:
                return
            self.progress.emit(index, len(self.todo))
            try:
                image = imgio.imread(path)
            except (OSError, ValueError):
                skipped += 1
                continue
            if self.task == "semantic":
                height, width = image.shape[:2]
                target = semantic.rasterize_regions(annotations, width, height, self.names)
                accuracy = result.add(target, model.predict_mask(image), mapping)
                if accuracy is not None and accuracy < 1:
                    error = 1 - accuracy
                    self.row.emit(path, error, f"{T('Доля пикселей с ошибкой')}: {error:.1%}")
                continue
            preds = model.predict(image, 0 if self.task == "classify" else self.conf, 0.45)
            counts = dataset_eval.evaluate_frame(self.task, annotations, tag, preds, mapping=mapping,
                                                 num_classes=len(self.names), iou_threshold=self.iou)
            result += counts
            if self.task == "classify":
                if not counts.matches:
                    self.row.emit(path, 1.0, T("Неверный класс кадра"))
            else:
                bad_points = counts.keypoints - counts.correct_keypoints
                score = counts.false_positives + counts.false_negatives + bad_points
                if score:
                    details = [f"FP {counts.false_positives}", f"FN {counts.false_negatives}"]
                    if bad_points:
                        details.append(f"{T('Неточные точки')}: {bad_points}")
                    self.row.emit(path, score, ", ".join(details))
        self.evaluation.emit(result, skipped)

    def run(self):
        if self.mode == 2 and not self.todo:
            self.failed.emit(T("В проекте нет проверочных изображений для выбранной задачи."))
            return
        try:
            model = autolabel.load_model(self.model_path, self.imgsz, cancel=lambda: self._cancel)
        except autolabel.Cancelled:
            self.done.emit()
            return
        except Exception as e:  # noqa
            self.failed.emit(f"Не удалось загрузить модель: {e}")
            return
        names = self.names
        todo = self.todo
        try:
            if self.mode == 2:
                self._evaluate(model)
                self.done.emit()
                return
            if getattr(model, "task", None) == "semantic":
                raise ValueError(T("Выберите режим оценки и задачу «Семантическая сегментация»."))
            for k, (path, gt, tag) in enumerate(todo):
                if self._cancel:
                    break
                self.progress.emit(k, len(todo))
                i = path
                try:
                    img = imgio.imread(path)
                except Exception:
                    continue
                preds = model.predict(img, 0.10 if self.mode == 1 else self.conf, 0.45)
                if self.mode == 0 and tag is not None:
                    score, issues, _pred = analyze_tag(tag, preds, names, self.conf)
                    if issues:
                        self.row.emit(i, score, "; ".join(issues))
                elif self.mode == 0:
                    score, issues = analyze_labels(gt, [d for d in preds if d.conf >= self.conf], names)
                    if issues:
                        self.row.emit(i, score, "; ".join(issues[:3]) + (f" (+{len(issues) - 3})" if len(issues) > 3 else ""))
                else:
                    # самые поучительные кадры - где модель сомневается (уверенность около 0.5)
                    if not preds:
                        self.row.emit(i, 0.05, "модель ничего не нашла: либо пустой кадр, либо незнакомый объект")
                        continue
                    unc = [1 - abs(2 * d.conf - 1) for d in preds]
                    score = sum(unc) / len(unc) + 0.1 * len(preds)
                    mid = sum(1 for d in preds if 0.25 <= d.conf <= 0.65)
                    self.row.emit(i, score, f"находок: {len(preds)}, из них неуверенных: {mid}")
            self.done.emit()
        except Exception as ex:  # noqa
            self.failed.emit(f"{type(ex).__name__}: {ex}")


class ReviewDialog(QDialog):
    goto = Signal(int)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Проверка разметки моделью")
        self.resize(980, 620)
        self.project, self.worker = project, None
        lay = winflags.scroll_layout(self)
        intro = QLabel("Обученная модель просматривает изображения и подсказывает, куда смотреть в первую очередь. "
                       "Это <b>подсказки, а не приговор</b>: модель тоже ошибается, решение за вами.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        row = QHBoxLayout()
        self.path = QLineEdit(project.export.get("auto_model", ""))
        self.path.setPlaceholderText("Модель .onnx / .pt")
        b = QPushButton("Обзор…")
        b.clicked.connect(self._browse)
        row.addWidget(QLabel("Модель:"))
        row.addWidget(self.path, 1)
        row.addWidget(b)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Найти ошибки в моей разметке", "Что размечать дальше (неуверенные кадры)",
                            "Оценить модель на размеченных изображениях проекта"])
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.05, 0.95)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.35)
        self.go = QPushButton("Запустить")
        self.go.setProperty("primary", True)
        self.go.clicked.connect(self._run)
        row.addWidget(QLabel("Режим:"))
        row.addWidget(self.mode, 1)
        row.addWidget(QLabel("Порог уверенности:"))
        row.addWidget(self.conf)
        row.addWidget(self.go)
        lay.addLayout(row)
        self.eval_options = QWidget()
        options = QHBoxLayout(self.eval_options)
        options.setContentsMargins(0, 0, 0, 0)
        self.task = QComboBox()
        for name, value in (("Детекция", "detect"), ("Сегментация", "segment"), ("Повёрнутые рамки", "obb"),
                            ("Ключевые точки", "pose"), ("Классификация", "classify"),
                            ("Семантическая сегментация", "semantic")):
            self.task.addItem(name, value)
        task = "semantic" if project.export.get("fmt") == "ultra_sem" else TASK_OF[_guess_format(project)]
        self.task.setCurrentIndex(self.task.findData(task))
        self.iou = QDoubleSpinBox()
        self.iou.setRange(0.05, 1.0)
        self.iou.setSingleStep(0.05)
        self.iou.setValue(0.50)
        options.addWidget(QLabel("Задача"))
        options.addWidget(self.task)
        options.addWidget(QLabel("Порог IoU"))
        options.addWidget(self.iou)
        options.addStretch()
        lay.addWidget(self.eval_options)
        self.eval_note = QLabel("Для оценки на новых данных откройте отдельный проект с проверочной разметкой. "
                                "Подсказки авторазметки исключаются. Имена классов модели и проекта должны совпадать.")
        self.eval_note.setWordWrap(True)
        lay.addWidget(self.eval_note)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.task.currentIndexChanged.connect(self._mode_changed)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.status = QLabel("")
        self.status.setTextFormat(Qt.PlainText)
        lay.addWidget(self.status)
        self.metrics = QLabel("")
        self.metrics.setWordWrap(True)
        lay.addWidget(self.metrics)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Изображение", "Подозрительность", "Что заметила модель"])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setColumnWidth(0, 230)
        self.table.setColumnWidth(1, 120)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(self._open)
        lay.addWidget(self.table, 1)
        self._mode_changed()
        lay.addWidget(QLabel("<span style='color:#8b92a1'>Двойной щелчок по строке открывает изображение в главном окне. "
                             "Окно можно оставить открытым и переключаться между кадрами.</span>"))
        add_tips(self, {
            self.mode: "«Найти ошибки»: сравнивает модель с вашей разметкой на размеченных кадрах (пропущенные объекты, не тот класс, неточные рамки). "
                       "«Что размечать дальше»: на неразмеченных кадрах ищет те, где модель неуверена - они полезнее всего для обучения.",
            self.conf: "Находки модели с уверенностью ниже этого порога игнорируются. Выше - меньше ложных подозрений, но и меньше найденных ошибок.",
            self.path: "Лучше использовать модель, обученную на этом же датасете (best.onnx из окна «Результаты»).",
        })

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Модель", self.path.text(), "YOLO (*.onnx *.pt)")
        if p:
            self.path.setText(p)

    def _mode_changed(self):
        evaluation = self.mode.currentIndex() == 2
        self.eval_options.setVisible(evaluation)
        self.eval_note.setVisible(evaluation)
        thresholds = not evaluation or self.task.currentData() not in {"classify", "semantic"}
        self.conf.setEnabled(thresholds)
        self.iou.setEnabled(thresholds)
        self.table.setHorizontalHeaderLabels(["Изображение", "Ошибки", "Что заметила модель"] if evaluation else
                                             ["Изображение", "Подозрительность", "Что заметила модель"])

    def _run(self):
        mp = self.path.text().strip()
        if not Path(mp).is_file():
            QMessageBox.warning(self, "Проверка разметки", "Укажите файл модели (.onnx или .pt).")
            return
        self.project.export["auto_model"] = mp
        self.table.setRowCount(0)
        self.go.setEnabled(False)
        self.mode.setEnabled(False)
        self.task.setEnabled(False)
        self.conf.setEnabled(False)
        self.iou.setEnabled(False)
        self.metrics.clear()
        self.status.clear()
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        mode, task = self.mode.currentIndex(), self.task.currentData()
        self.worker = _Worker(self.project, mp, mode, self.conf.value(), imgsz=224 if mode == 2 and task == "classify" else 640,
                              task=task, iou=self.iou.value())
        self.worker.progress.connect(lambda d, t: (self.bar.setRange(0, t), self.bar.setValue(d)))
        self.worker.row.connect(self._row)
        self.worker.evaluation.connect(self._metrics)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _metrics(self, counts, skipped):
        def percent(value, total=1):
            return f"{value / total:.1%}" if value is not None and total else "—"

        lines = [f"{T('Изображений оценено')}: {counts.images}"]
        if skipped:
            lines[0] += f". {T('Не удалось прочитать')}: {skipped}"
        if self.worker.task == "classify":
            lines.append(f"Top-1 accuracy: {percent(counts.matches, counts.images)} ({counts.matches}/{counts.images})")
        elif self.worker.task == "semantic":
            accuracy, miou = counts.pixel_accuracy, counts.miou
            lines.append(f"{T('Точность по пикселям')}: {percent(accuracy)} · mIoU: {percent(miou)}")
            classes = [f"{name} {value:.1%}" for name, value in zip(counts.names, counts.per_class_iou)
                       if value is not None]
            if classes:
                lines.append(f"{T('IoU по классам')}: {', '.join(classes)}")
        else:
            lines.append(f"Precision: {percent(counts.matches, counts.predictions)} · Recall: {percent(counts.matches, counts.labels)} · "
                         f"{T('Средний IoU')}: {percent(counts.overlap_sum, counts.matches)}")
            lines.append(f"TP: {counts.matches} · FP: {counts.false_positives} · FN: {counts.false_negatives} · "
                         f"{T('Уверенность')} ≥ {self.worker.conf:.2f} · IoU ≥ {self.worker.iou:.2f}")
            if self.worker.task == "pose":
                lines.append(f"PCK@0.2: {percent(counts.correct_keypoints, counts.keypoints)} "
                             f"({T('точки в сопоставленных объектах, 20% длинной стороны рамки')})")
        self.metrics.setText("\n".join(lines))

    def _finish(self):
        self.go.setEnabled(True)
        self.mode.setEnabled(True)
        self.task.setEnabled(True)
        self.bar.setVisible(False)
        self._mode_changed()

    def _failed(self, message):
        self.status.setText(message)
        self._finish()

    def _row(self, i, score, text):
        r = self.table.rowCount()
        self.table.insertRow(r)
        it0 = QTableWidgetItem(Path(i).name)
        it0.setData(Qt.UserRole, i)                         # путь, а не индекс: список кадров может измениться
        it1 = QTableWidgetItem(f"{score:.2f}")
        it1.setData(Qt.UserRole, score)
        self.table.setItem(r, 0, it0)
        self.table.setItem(r, 1, it1)
        self.table.setItem(r, 2, QTableWidgetItem(text))

    def _done(self):
        rows = []
        for r in range(self.table.rowCount()):
            rows.append((self.table.item(r, 1).data(Qt.UserRole), self.table.item(r, 0).data(Qt.UserRole),
                         self.table.item(r, 0).text(), self.table.item(r, 1).text(), self.table.item(r, 2).text()))
        rows.sort(key=lambda x: -x[0])
        self.table.setRowCount(0)
        for _s, i, name, sc, txt in rows[:2000]:
            r = self.table.rowCount()
            self.table.insertRow(r)
            it0 = QTableWidgetItem(name)
            it0.setData(Qt.UserRole, i)
            self.table.setItem(r, 0, it0)
            self.table.setItem(r, 1, QTableWidgetItem(sc))
            self.table.setItem(r, 2, QTableWidgetItem(txt))
        self._finish()
        shown = min(len(rows), 2000)
        self.status.setText((f"Найдено кадров для просмотра: {len(rows)}" + (f" (показаны первые {shown})." if len(rows) > shown else "."))
                            if rows else "" if self.worker.mode == 2 else "Подозрительных кадров не найдено")

    def _open(self, row, _c):
        p = self.table.item(row, 0).data(Qt.UserRole)
        if p is None:
            return
        for i, e in enumerate(self.project.images):          # индекс ищем по пути в момент открытия
            if e.path == p:
                self.goto.emit(i)
                return
        self.status.setText("Этого изображения уже нет в проекте")

    def reject(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        super().reject()
