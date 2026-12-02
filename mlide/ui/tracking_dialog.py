"""Train and validate a multi-object tracker from the ML IDE tools menu."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
                               QSpinBox, QTableWidget, QTableWidgetItem, QWidget)

from ..autolabel import Cancelled
from ..i18n import T
from ..tracking import TrackingCancelled, TrackingModel
from ..tracking_data import TrackingDataCancelled, load_tracking_sequences, split_tracking_sequences
from ..tracking_workflow import evaluate_tracking, parse_class_map, train_tracking
from . import icons, winflags


class _TrackingRun(QThread):
    progress = Signal(str, int, int)
    saved = Signal(str)
    complete = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, dataset, model, detector, class_map, train_options, parent=None, *, tracker_engine="mlide"):
        super().__init__(parent)
        self.dataset, self.model, self.detector = dataset, model, detector
        self.class_map, self.train_options = class_map, train_options
        self.tracker_engine = tracker_engine

    def run(self):
        cancel = self.isInterruptionRequested
        try:
            self.progress.emit("Читаю датасет трекинга…", 0, 0)
            sequences = load_tracking_sequences(self.dataset, cancel=cancel)
            if cancel():
                raise TrackingCancelled()
            if self.train_options:
                fraction, gap, epochs, threshold = self.train_options
                train_set, sequences = split_tracking_sequences(sequences, fraction)
                model, counts = train_tracking(
                    train_set, max_gap=gap, epochs=epochs, cancel=cancel,
                    frame_progress=lambda name, done, total: self.progress.emit(T("Читаю обучающие кадры") + f" ({name})", done, total),
                    fit_progress=lambda epoch, total, loss: self.progress.emit(f"Loss {loss:.4f}", epoch, total),
                )
                if cancel():
                    raise TrackingCancelled()
                model = replace(model, threshold=threshold)
                model.save(self.model)
                self.saved.emit(str(self.model))
            elif self.tracker_engine == "mlide":
                model, counts = TrackingModel.load(self.model), None
                self.saved.emit(str(self.model))
            else:
                model, counts = None, None
            self.progress.emit("Готовлю проверку трекера…", 0, 0)
            report = evaluate_tracking(
                model, sequences, detector_path=self.detector, class_map=self.class_map, cancel=cancel,
                progress=lambda name, done, total: self.progress.emit(T("Проверяю трекер") + f" ({name})", done, total),
                tracker_engine=self.tracker_engine,
            )
            self.complete.emit((report, counts))
        except (Cancelled, TrackingCancelled, TrackingDataCancelled):
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class TrackingDialog(QDialog):
    open_live = Signal(str, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обучение и проверка трекера")
        self.resize(820, 600)
        self.worker = None
        self._close_after_finish = False
        self._live_model = ""
        self._live_detector = ""
        self._live_engine = ""

        layout = winflags.scroll_layout(self)
        self.form = QFormLayout()
        layout.addLayout(self.form)

        self.mode = QComboBox()
        self.mode.addItem("Обучить и проверить", True)
        self.mode.addItem("Проверить трекер", False)
        self.form.addRow("Режим", self.mode)
        self.tracker_engine = QComboBox()
        self.tracker_engine.addItem("ML IDE", "mlide")
        self.tracker_engine.addItem("ByteTrack", "bytetrack")
        self.tracker_engine.setToolTip("Для ML IDE нужен обученный файл .json. ByteTrack использует рамки и оценки детектора.")
        self.form.addRow("Алгоритм трекинга", self.tracker_engine)
        self.dataset = QLineEdit()
        self.dataset.setPlaceholderText("Папка с последовательностями MOT или CVAT")
        self._path_field("Датасет трекинга", self.dataset, self._browse_dataset)
        self.model = QLineEdit()
        self.model.setPlaceholderText("Файл трекера .json")
        self._model_row = self._path_field("Файл трекера", self.model, self._browse_model)
        self.detector = QLineEdit()
        self.detector.setPlaceholderText("Детектор .onnx / .pt (необязательно)")
        self.detector.setToolTip("Оставьте поле пустым, чтобы проверить трекер на рамках из разметки.")
        self._path_field("Детектор для проверки", self.detector, self._browse_detector)

        self.mapping = QLineEdit()
        self.mapping.setAccessibleName(T("Классы датасета → YOLO"))
        self.mapping.setPlaceholderText("Например 1:0 для MOT и COCO YOLO")
        self.mapping.setToolTip("Перечислите пары датасет:YOLO через запятую. Учитываются только указанные классы. Пустое поле оставляет номера классов без изменений.")
        self.form.addRow("Классы датасета → YOLO", self.mapping)

        self.fraction = QSpinBox()
        self.fraction.setRange(1, 99)
        self.fraction.setSuffix(" %")
        self.fraction.setValue(20)
        self.form.addRow("Видео для проверки", self.fraction)
        self.gap = QSpinBox()
        self.gap.setRange(1, 1000)
        self.gap.setValue(15)
        self.gap.setToolTip("Максимальный интервал между наблюдениями одного объекта в кадрах.")
        self.form.addRow("Интервал между наблюдениями", self.gap)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setValue(100)
        self.form.addRow("Эпохи", self.epochs)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.01, 0.99)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(0.5)
        self.form.addRow("Порог связывания", self.threshold)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        row = QHBoxLayout()
        self.start_button = QPushButton("Запустить")
        self.start_button.setProperty("primary", True)
        self.start_button.setIcon(icons.primary_icon("start"))
        self.start_button.setDefault(True)
        self.start_button.clicked.connect(self._start)
        self.stop_button = QPushButton("Остановить")
        self.stop_button.clicked.connect(self.stop)
        self.live_button = QPushButton("Открыть видеотест")
        self.live_button.clicked.connect(lambda: self.open_live.emit(self._live_model, self._live_detector, self._live_engine))
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        row.addStretch()
        row.addWidget(self.live_button)
        layout.addLayout(row)

        self.progress = QProgressBar()
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.details)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Последовательность", "IDF1", "MOTA", "Смены ID",
                                              "Пропуски", "Лишние рамки", "Совпадения", "Кадры"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(155)
        self.table.verticalHeader().hide()
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        self.mode.currentIndexChanged.connect(self._update_controls)
        self.tracker_engine.currentIndexChanged.connect(self._update_controls)
        self.detector.textChanged.connect(self._update_controls)
        self._update_controls()

    def _path_field(self, caption, edit, callback):
        edit.setAccessibleName(T(caption))
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Обзор…")
        button.setAutoDefault(False)
        button.setAccessibleName(T(caption))
        button.clicked.connect(callback)
        row.addWidget(edit, 1)
        row.addWidget(button)
        self.form.addRow(caption, box)
        return box

    @property
    def running(self):
        return self.worker is not None

    def _selected_engine(self):
        return "mlide" if self.mode.currentData() else self.tracker_engine.currentData()

    def _update_controls(self):
        train = self.mode.currentData()
        engine = self._selected_engine()
        detector_selected = bool(self.detector.text().strip())
        self.form.setRowVisible(self.tracker_engine, not train)
        self.form.setRowVisible(self._model_row, engine == "mlide")
        for field in (self.fraction, self.gap, self.epochs, self.threshold):
            self.form.setRowVisible(field, train)
        self.hint.setText(
            "Нужны минимум две разные видеопоследовательности. В обучающей части нужны повторяющиеся ID и разные объекты одного класса."
            if train else "Для независимой оценки выберите последовательности, которые не использовались для обучения."
        )
        self.form.setRowVisible(self.mapping, detector_selected)
        for i in range(self.form.count()):
            widget = self.form.itemAt(i).widget()
            if widget is not None:
                widget.setEnabled(not self.running)
        self.stop_button.setEnabled(self.running)
        self.start_button.setEnabled(not self.running)
        self.live_button.setEnabled(not self.running and bool(self._live_engine))

    def _browse_dataset(self):
        path = QFileDialog.getExistingDirectory(self, "Выберите папку датасета трекинга", self.dataset.text())
        if path:
            self.dataset.setText(path)

    def _browse_model(self):
        mask = "Модель трекинга (*.json)"
        if self.mode.currentData():
            initial = self.model.text() or str(Path(self.dataset.text() or Path.home()) / "tracker.json")
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить трекер", initial, mask,
                                                  options=QFileDialog.DontConfirmOverwrite)
            if path and not Path(path).suffix:
                path += ".json"
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Выбрать модель трекинга", self.model.text(), mask)
        if path:
            self.model.setText(path)

    def _browse_detector(self):
        path, _ = QFileDialog.getOpenFileName(self, "Детектор для проверки", self.detector.text(), "Модель (*.onnx *.pt)")
        if path:
            self.detector.setText(path)

    def _start(self):
        if self.running:
            return
        train = self.mode.currentData()
        engine = self._selected_engine()
        dataset = self.dataset.text().strip()
        model = Path(self.model.text().strip()) if engine == "mlide" else None
        detector = self.detector.text().strip()
        try:
            if not dataset or not Path(dataset).is_dir():
                raise ValueError("Укажите папку с датасетом трекинга.")
            if model is not None and (model.suffix.lower() != ".json" or model.is_dir() or (not train and not model.is_file())):
                raise ValueError("Укажите файл обученного трекера (.json)." if not train else "Укажите путь для сохранения трекера (.json).")
            if detector and (Path(detector).suffix.lower() not in (".onnx", ".pt") or not Path(detector).is_file()):
                raise ValueError("Укажите существующий файл детектора (.onnx или .pt).")
            class_map = parse_class_map(self.mapping.text()) if detector else {}
        except ValueError as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if train and model.exists() and QMessageBox.question(self, self.windowTitle(),
                "Файл трекера уже существует. Перезаписать его?") != QMessageBox.Yes:
            return
        options = (self.fraction.value() / 100, self.gap.value(), self.epochs.value(), self.threshold.value()) if train else None
        self.table.setRowCount(0)
        self.details.clear()
        self._live_model, self._live_detector, self._live_engine = "", detector, ""
        self.worker = _TrackingRun(dataset, model.resolve() if model is not None else None, detector, class_map, options, self,
                                   tracker_engine=engine)
        self.worker.progress.connect(self._progress)
        self.worker.saved.connect(self._saved)
        self.worker.complete.connect(self._complete)
        self.worker.failed.connect(self._failed)
        self.worker.cancelled.connect(self._cancelled)
        self.worker.finished.connect(self._finished)
        self._update_controls()
        self.worker.start()

    def _progress(self, message, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.status.setText(message)

    def _saved(self, path):
        self._live_model = path
        self._live_engine = "mlide"

    def _complete(self, result):
        report, samples = result
        self.status.setText("Проверка завершена.")
        self._live_engine = report.engine
        if report.engine == "bytetrack":
            source = ("Рамки из разметки (уверенность 1.0)" if report.mode == "annotations"
                      else "Детектор (рамки от 0.10, уверенные от 0.35, размер 640)")
            detail = "ByteTrack · " + T(source)
        else:
            detail = "ML IDE · " + T("Рамки из разметки" if report.mode == "annotations" else "Детектор YOLO (порог 0.35, размер 640)")
        if samples is not None:
            detail += T(" · Обучающие пары (совпадения / другие объекты)") + f" {samples[0]} / {samples[1]}"
        self.details.setText(detail)
        rows = [(T("Всего"), report.total), *report.sequences]
        self.table.setRowCount(len(rows))
        for index, (name, metrics) in enumerate(rows):
            mota = "—" if metrics.mota is None else f"{metrics.mota:.1%}"
            idf1 = "—" if metrics.idf1 is None else f"{metrics.idf1:.1%}"
            values = [name, idf1, mota, metrics.id_switches, metrics.false_negatives,
                      metrics.false_positives, metrics.matches, metrics.frames]
            for column, value in enumerate(values):
                self.table.setItem(index, column, QTableWidgetItem(str(value)))
        self.table.resizeColumnsToContents()

    def _failed(self, error):
        self.progress.reset()
        self.status.setText(T("Операция завершилась с ошибкой.") + " " + T(error))
        if self._live_model:
            self.details.setText(T("Файл трекера доступен") + f" · {self._live_model}")

    def _cancelled(self):
        self.progress.reset()
        self.status.setText("Операция остановлена.")
        if self._live_model:
            self.details.setText(T("Файл трекера доступен") + f" · {self._live_model}")

    def _finished(self):
        self.worker.deleteLater()
        self.worker = None
        self._update_controls()
        if self._close_after_finish:
            self._close_after_finish = False
            super().reject()

    def stop(self, wait=False):
        if self.running:
            self.worker.requestInterruption()
            if wait:
                self.worker.wait()

    def reject(self):
        if self.running:
            self._close_after_finish = True
            self.stop()
        else:
            super().reject()
