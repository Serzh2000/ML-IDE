"""Проверка модели на видео / веб-камере и замер скорости (FPS)."""
from __future__ import annotations

from . import winflags

import os
import statistics
import sys
import time
from collections import deque
from contextlib import ExitStack
from html import escape
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event, Thread

import cv2
import numpy as np
import yaml
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSizePolicy, QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from .. import autolabel, imgio, video
from ..i18n import T
from ..model import PALETTE
from ..tracking import TrackingModel
from ..tracking_workflow import check_tracking_detector, create_tracker, predict_tracking_boxes
from .dialogs import add_tips, hex_to_bgr
from . import icons, style
from .learn import cards_html


def class_names_for(model_path: str, project) -> list[str]:
    nm = autolabel.model_names(model_path)                    # названия в самой модели - самый надёжный источник (порядок обучения)
    if nm:
        return nm
    p = Path(model_path).resolve()
    for up in [p.parent, p.parent.parent, p.parent.parent.parent, p.parent.parent.parent.parent]:
        y = up / "data.yaml"
        if y.exists():
            try:
                n = yaml.safe_load(y.read_text(encoding="utf-8")).get("names")
                return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
            except Exception:
                pass
    return project.class_names()


def draw_dets(img, dets, names, track_ids=None, trails=None):
    out = img
    pal = [hex_to_bgr(c) for c in PALETTE]
    th = max(2, round(max(out.shape[:2]) / 500))
    for i, d in enumerate(dets):
        track_id = track_ids[i] if track_ids is not None else None
        col = pal[(track_id if track_id is not None else d.cls) % len(pal)]
        nm = names[d.cls] if d.cls < len(names) else (d.name or str(d.cls))
        x1, y1, x2, y2 = map(int, d.box)
        if track_id is not None and trails:
            trail = trails.get(track_id)
            if trail and len(trail) > 1:
                points = np.array([point for _, point in trail], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [points], False, col, max(1, th - 1), cv2.LINE_AA)
        if d.poly and len(d.poly) >= 3:                       # сегментация / повёрнутая рамка: контур с полупрозрачной заливкой
            poly = np.array(d.poly, np.int32).reshape(-1, 1, 2)
            if not d.obb:
                ov = out.copy()
                cv2.fillPoly(ov, [poly], col)
                cv2.addWeighted(ov, 0.35, out, 0.65, 0, out)
            cv2.polylines(out, [poly], True, col, th)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        for kp in d.kps or []:                                # ключевые точки (pose)
            if len(kp) > 2 and kp[2] > 0:
                cv2.circle(out, (int(kp[0]), int(kp[1])), max(2, th + 1), col, -1)
        label = f"{nm} {d.conf:.2f}" if track_id is None else f"#{track_id} {nm} {d.conf:.2f}"
        cv2.putText(out, label, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, th / 3), col,
                    max(1, th - 1), cv2.LINE_AA)
    return out


def draw_semantic(img, mask, names):
    """Overlay semantic classes with stable colors and keep void pixels visible."""
    from ..semantic import mask_model_names

    names = mask_model_names(names)
    palette = np.asarray([hex_to_bgr(color) for color in PALETTE], dtype=np.uint8)
    active = (mask >= 0) & (mask != 255)
    classes = names.items() if isinstance(names, dict) else enumerate(names)
    for class_id, name in classes:
        if name == "background":
            active &= mask != class_id
    colors = palette[mask % len(palette)]
    blended = cv2.addWeighted(img, 0.55, colors, 0.45, 0)
    np.copyto(blended, img, where=~active[..., None])
    return blended


_ALIVE = set()          # потоки живут, пока не завершатся, даже если окно уже закрыто (иначе падение при удалении QThread)
_TRAIL_FRAMES = 32


def _keep(th):
    _ALIVE.add(th)
    th.finished.connect(lambda t=th: (_ALIVE.discard(t), t.deleteLater()))
    return th


def open_source(src, stack):
    """Камера (номер) или файл. Файл открывается через video._open_capture (короткое имя / хардлинк / копия для не-ASCII путей);
    очистка - через ExitStack. Бросает ValueError, если не открылось."""
    if str(src).isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(int(src))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError("Не удалось открыть камеру (занята другим приложением или не подключена).")
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)              # без очереди старых кадров: меньше задержка
        except Exception:
            pass
        return cap
    return stack.enter_context(video._open_capture(src))


class _VideoExport:
    """Stage a playable MP4 in the destination directory before publishing."""

    def __init__(self, destination, directory):
        self.destination = Path(destination)
        self.temp = Path(directory) / "frames.mp4"
        self.writer = None
        self.frames = 0
        self.size = None

    def write(self, image, fps):
        height, width = image.shape[:2]
        size = (width + width % 2, height + height % 2)
        if self.writer is None:
            self.size = size
            folder = video._short_path(str(self.temp.parent)) or str(self.temp.parent)
            path = str(Path(folder) / self.temp.name)
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self.writer.isOpened():
                raise ValueError("Не удалось открыть файл для записи MP4. Проверьте папку и путь.")
        if size != self.size:
            raise ValueError("Размер кадров изменился. Сохранение видео остановлено.")
        if width % 2 or height % 2:
            image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
        self.writer.write(image)
        self.frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def publish(self, cancel):
        self.close()
        if not self.frames or not self.temp.is_file():
            raise ValueError("Не удалось записать видео. Проверьте место на диске.")
        with video._open_capture(self.temp) as capture:
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            readable, _ = capture.read()
        if not readable or (count > 0 and round(count) != self.frames):
            raise ValueError("Записанный MP4 повреждён или содержит не все кадры.")
        if cancel():
            return False
        os.replace(self.temp, self.destination)
        return True


def _scan_cameras(cancel, results):
    """Find cameras without retaining Qt objects or waiting for the camera driver on exit."""
    out = []
    for i in range(5):
        if cancel.is_set():
            return
        try:
            with ExitStack() as stack:
                cap = open_source(str(i), stack)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                out.append((i, f"{w}x{h}" if w and h else ""))
        except (ValueError, cv2.error, OverflowError):
            continue
    results.put(out)


class _Runner(QThread):
    frame = Signal(QImage, float, float)      # картинка, мс на кадр (модель), FPS
    ended = Signal(str)
    dets = Signal(list)                       # для фото: [(имя класса, уверенность), ...]
    exported = Signal(str)

    def __init__(self, model_path, src, conf, iou, imgsz, names, tracking_path="", output_path="", *, tracker_engine=None):
        super().__init__()
        self.model_path, self.src, self.conf, self.iou, self.imgsz, self.names = model_path, src, conf, iou, imgsz, names
        self.tracking_path = tracking_path
        self.tracker_engine = tracker_engine or ("mlide" if tracking_path else "none")
        self.output_path = output_path
        self.expected_frames = self.written_frames = 0
        self._stop = False
        self._busy = False                        # интерфейс ещё рисует прошлый кадр: новые не шлём (нет разрастания очереди)

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def ack(self):
        self._busy = False

    def run(self):
        try:
            self._run()
        except Exception as e:  # noqa
            self.ended.emit(f"Ошибка во время проверки: {type(e).__name__}: {e}")

    def _run(self):
        if self.output_path and (str(self.src).isdigit() or imgio.is_image(self.src)):
            self.ended.emit("Для сохранения результата выберите видеофайл.")
            return
        if self.output_path and Path(self.output_path).resolve() == Path(self.src).resolve():
            self.ended.emit("Выберите другой путь для сохранения. Исходное видео нельзя перезаписывать.")
            return
        tracker = None
        if self.tracker_engine != "none":
            if imgio.is_image(self.src):
                self.ended.emit("Для трекинга выберите видео или камеру.")
                return
            try:
                tracking_model = TrackingModel.load(self.tracking_path) if self.tracker_engine == "mlide" else None
                tracker = create_tracker(self.tracker_engine, tracking_model, confidence=self.conf)
            except (OSError, ValueError) as e:
                self.ended.emit(f"Не удалось загрузить трекер: {e}")
                return
        try:
            model = autolabel.load_model(self.model_path, self.imgsz, cancel=lambda: self._stop)
        except autolabel.Cancelled:
            self.ended.emit("")
            return
        except Exception as e:  # noqa
            self.ended.emit(f"Не удалось загрузить модель: {e}")
            return
        if self._stop:
            self.ended.emit("")
            return
        if tracker is not None:
            try:
                check_tracking_detector(model)
            except ValueError as e:
                self.ended.emit(str(e))
                return
        if getattr(model, "task", None) == "semantic":
            self.names = model.names
        elif getattr(model, "names", None):                        # названия классов, записанные в самой модели, надёжнее файла рядом
            self.names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        if imgio.is_image(self.src):                      # одиночное фото: одна проверка и показ результата
            try:
                img = imgio.imread(self.src)
            except (OSError, ValueError):
                self.ended.emit("Не удалось открыть изображение.")
                return
            t0 = time.perf_counter()
            semantic = getattr(model, "task", None) == "semantic"
            predictions = model.predict_mask(img) if semantic else model.predict(img, self.conf, self.iou)
            ms = (time.perf_counter() - t0) * 1000
            if semantic:
                vis = draw_semantic(img, predictions, self.names)
            else:
                vis = draw_dets(img.copy(), predictions, self.names)
                self.dets.emit([(self.names[d.cls] if d.cls < len(self.names) else (d.name or str(d.cls)), d.conf)
                                for d in predictions])
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.frame.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy(), ms, 0.0)
            self.ended.emit("")
            return
        t_prev, ema = time.perf_counter(), None
        with ExitStack() as st:                              # камера/временный файл освобождаются и при ошибке
            try:
                cap = open_source(self.src, st)
            except ValueError as e:
                self.ended.emit(str(e) or "Не удалось открыть источник видео (проверьте файл или номер камеры).")
                return
            exporter = None
            if self.output_path:
                directory = st.enter_context(TemporaryDirectory(dir=Path(self.output_path).parent, prefix=".mlide-video-"))
                exporter = _VideoExport(self.output_path, directory)
                st.callback(exporter.close)
            msg = self._loop(cap, model, t_prev, ema, tracker, exporter)
        self.ended.emit(msg or "")

    def _loop(self, cap, model, t_prev, ema, tracker=None, exporter=None):
        is_cam = str(self.src).isdigit()
        fps_src = 0.0
        if not is_cam:
            try:
                fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            except Exception:
                fps_src = 0.0
            if not (0 < fps_src < 1000):
                fps_src = 0.0
        period = 1.0 / fps_src if fps_src else 0.0           # файл играем в реальном времени, а не «как быстро считается»
        if exporter is not None:
            if not fps_src:
                return "Не удалось определить частоту кадров исходного видео."
            count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.expected_frames = round(count) if 0 < count < float("inf") else 0
            period = 0.0
        cam_fails = 0
        frame_index = 0
        tracking_confidence = getattr(tracker, "low_threshold", self.conf)
        semantic = getattr(model, "task", None) == "semantic"
        trails = {}
        while not self._stop and not self.isInterruptionRequested():
            if self._busy:
                self.msleep(5)
                continue
            t_loop = time.perf_counter()
            ok, img = cap.read()
            frame_index += 1
            if not ok:
                if exporter is not None:
                    if self.expected_frames and exporter.frames < self.expected_frames:
                        return "Чтение видео прервалось до последнего кадра."
                    if exporter.publish(lambda: self._stop or self.isInterruptionRequested()):
                        self.exported.emit(str(exporter.destination))
                    return ""
                if is_cam:
                    cam_fails += 1
                    if cam_fails >= 5:
                        return "Камера перестала отдавать кадры (отключена или занята другой программой)."
                    self.msleep(60)
                    continue
                fails = getattr(self, "_fails", 0) + 1
                self._fails = fails
                if fails >= 3:                                # после перемотки кадров снова нет: в файле нет читаемых кадров
                    return "В видеофайле нет читаемых кадров (файл пустой или повреждён)."
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)          # видеофайл: по кругу
                if tracker is not None:
                    tracker.reset()
                    trails.clear()
                    frame_index = 0
                continue
            self._fails = 0
            cam_fails = 0
            t0 = time.perf_counter()
            track_ids = None
            if semantic:
                mask = model.predict_mask(img)
            elif tracker is None:
                dets = model.predict(img, self.conf, self.iou)
            else:
                predictions = predict_tracking_boxes(model, img, tracking_confidence, self.iou)
                ids = tracker.update(img, predictions, frame_number=frame_index)
                dets, track_ids = [], []
                for detection, track_id in zip(predictions, ids):
                    if track_id is not None:
                        dets.append(detection)
                        track_ids.append(track_id)
            ms = (time.perf_counter() - t0) * 1000
            if track_ids is not None:
                trails = {tid: trail for tid, trail in trails.items() if frame_index - trail[-1][0] < _TRAIL_FRAMES}
                for track_id, detection in zip(track_ids, dets):
                    x1, y1, x2, y2 = detection.box
                    center = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    trail = trails.get(track_id)
                    if trail is None:
                        trail = trails[track_id] = deque(maxlen=_TRAIL_FRAMES)
                    trail.append((frame_index, center))
            vis = draw_semantic(img, mask, self.names) if semantic else draw_dets(img.copy(), dets, self.names, track_ids, trails)
            if exporter is not None:
                exporter.write(vis, fps_src)
                self.written_frames = exporter.frames
            now = time.perf_counter()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            ema = fps if ema is None else 0.9 * ema + 0.1 * fps
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self._busy = True
            self.frame.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy(), ms, ema)
            if period:
                while not self._stop and time.perf_counter() - t_loop < period:
                    self.msleep(2)
        return ""


class _Bench(QThread):
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, model_path, imgsz, src):
        super().__init__()
        self.model_path, self.imgsz, self.src = model_path, imgsz, src

    def _grab(self):
        """Кадр из выбранного источника (в потоке, а не в интерфейсе); None - случайная картинка."""
        if not self.src:
            return None
        if imgio.is_image(self.src):
            try:
                return imgio.imread(self.src)
            except (OSError, ValueError):
                return None
        try:
            with ExitStack() as st:
                ok, fr = open_source(self.src, st).read()
                return fr if ok else None
        except Exception:  # noqa
            return None

    def run(self):
        try:
            model = autolabel.load_model(self.model_path, self.imgsz, cancel=self.isInterruptionRequested)
            frame = self._grab()
            img = frame if frame is not None else np.random.randint(0, 255, (self.imgsz, self.imgsz, 3), np.uint8)
            if getattr(model, "task", None) == "semantic":
                predict = lambda: model.predict_mask(img)
            else:
                predict = lambda: model.predict(img, 0.25, 0.45)
            for _ in range(5):
                if self.isInterruptionRequested():
                    return
                predict()
            ts = []
            for _ in range(60):
                if self.isInterruptionRequested():
                    return
                t = time.perf_counter()
                predict()
                ts.append((time.perf_counter() - t) * 1000)
            ts.sort()
            self.done.emit({"mean": statistics.mean(ts), "median": statistics.median(ts), "p95": ts[int(len(ts) * 0.95) - 1],
                            "min": ts[0], "n": len(ts)})
        except autolabel.Cancelled:
            return
        except Exception as e:  # noqa
            self.failed.emit(f"{type(e).__name__}: {e}")


class LiveTestDialog(QDialog):
    def __init__(self, project, parent=None, *, tracking_path="", detector_path="", tracker_engine=None):
        super().__init__(parent)
        self.setWindowTitle("Проверка модели на видео и камере")
        self.resize(1000, 780)
        self.project, self.runner, self.bench, self._last = project, None, None, None
        lay = winflags.scroll_layout(self)
        row = QHBoxLayout()
        self.model = QLineEdit(str(detector_path or project.export.get("auto_model", "")))
        self.model.setPlaceholderText("Модель .onnx / .pt")
        self._pending = False
        self._scan_cancel = None
        self._scanned = False
        self._scan_timer = QTimer(self)
        self._scan_timer.setInterval(50)
        self._scan_timer.timeout.connect(self._poll_camera_scan)
        b = QPushButton("Обзор…")
        b.clicked.connect(self._browse_model)
        row.addWidget(QLabel("Модель:"))
        row.addWidget(self.model, 1)
        row.addWidget(b)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.tracker_engine = QComboBox()
        self.tracker_engine.addItem("Без трекера", "none")
        self.tracker_engine.addItem("ML IDE", "mlide")
        self.tracker_engine.addItem("ByteTrack", "bytetrack")
        track_label = QLabel("Трекер:")
        track_label.setBuddy(self.tracker_engine)
        row.addWidget(track_label)
        row.addWidget(self.tracker_engine)
        self._tracker_file = QWidget()
        file_row = QHBoxLayout(self._tracker_file)
        file_row.setContentsMargins(0, 0, 0, 0)
        self.track_model = QLineEdit()
        self.track_model.setPlaceholderText("Файл трекера .json")
        self.track_model.setClearButtonEnabled(True)
        self.track_model.setAccessibleName(T("Модель трекинга"))
        browse_tracker = QPushButton("Обзор…")
        browse_tracker.setAccessibleName(T("Выбрать модель трекинга"))
        browse_tracker.clicked.connect(self._browse_tracker)
        file_row.addWidget(self.track_model, 1)
        file_row.addWidget(browse_tracker)
        row.addWidget(self._tracker_file, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.src = QComboBox()
        self.src.addItem("Поиск камер…", None)
        self.src.setToolTip("<p>Подключённая камера, либо выбранные вами видеофайл или фото.</p>")
        bs = QPushButton("Видео…")
        bs.setIcon(icons.icon("video"))
        bs.clicked.connect(self._browse_src)
        bp = QPushButton("Фото…")
        bp.setIcon(icons.icon("images"))
        bp.setToolTip("<p>Проверить модель на одной картинке: результат показывается сразу.</p>")
        bp.clicked.connect(self._browse_photo)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.05, 0.95)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.35)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(32, 2048)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(640)
        row.addWidget(QLabel("Источник:"))
        row.addWidget(self.src, 1)
        row.addWidget(bs)
        row.addWidget(bp)
        row.addWidget(QLabel("Порог:"))
        row.addWidget(self.conf)
        row.addWidget(QLabel("Размер:"))
        row.addWidget(self.imgsz)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.output = QLineEdit()
        self.output.setPlaceholderText("Выходной MP4 (необязательно)")
        self.output.setAccessibleName(T("Сохранить видео с разметкой"))
        self.output.setClearButtonEnabled(True)
        self.output.setToolTip("Сохраняет видеофайл с рамками и треками в MP4 без звука, с постоянной частотой кадров.")
        output_label = QLabel("Сохранить видео:")
        output_label.setBuddy(self.output)
        browse_output = QPushButton("Обзор…")
        browse_output.setAccessibleName(T("Выбрать путь для сохранения видео"))
        browse_output.clicked.connect(self._browse_output)
        row.addWidget(output_label)
        row.addWidget(self.output, 1)
        row.addWidget(browse_output)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.start = QPushButton("Запустить")
        self.start.setIcon(icons.primary_icon("start"))
        self.start.setProperty("primary", True)
        self.start.clicked.connect(self._start)
        self.stop = QPushButton("Остановить")
        self.stop.setIcon(icons.icon("stop"))
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self._stop)
        self.benchbtn = QPushButton("Замерить скорость")
        self.benchbtn.setIcon(icons.icon("timer"))
        self.benchbtn.setToolTip("Отдельный замер скорости модели. Время работы трекера отображается при проверке видео или камеры.")
        self.benchbtn.clicked.connect(self._bench)
        self.stats = QLabel("")
        row.addWidget(self.start)
        row.addWidget(self.stop)
        row.addWidget(self.benchbtn)
        row.addWidget(self.stats, 1)
        lay.addLayout(row)
        self.view = QLabel("Выберите модель и источник, затем нажмите «Запустить»")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(640, 400)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)     # pixmap не должен мешать уменьшать окно
        self.view.setStyleSheet(f"background:{style.CANVAS};border-radius:8px;")
        lay.addWidget(self.view, 1)
        self.result = QTextBrowser()
        self.result.setMaximumHeight(150)
        lay.addWidget(self.result)
        add_tips(self, {
            self.model: "Модель для проверки: .onnx (работает без torch) или .pt. Для .pt берётся готовый .onnx рядом, а если его нет - файл конвертируется (нужен Python с ultralytics, его ставит окно «Обучение»).",
            self.tracker_engine: "Для ML IDE нужен обученный файл .json. ByteTrack использует рамки и оценки детектора.",
            self.track_model: "Обученный трекер связывает находки между кадрами видео или камеры и показывает ID и траектории.",
            self.conf: "Показывать только находки с уверенностью не ниже этого значения.",
            self.imgsz: "Размер входа модели (как при обучении/экспорте). Меньше - быстрее, но мелкие объекты хуже видны.",
        })
        self.tracker_engine.currentIndexChanged.connect(self._tracker_changed)
        self.set_tracker(tracker_engine or ("mlide" if tracking_path else "none"), tracking_path)

    def set_tracker(self, engine, path=""):
        index = self.tracker_engine.findData(engine)
        if index < 0:
            raise ValueError("Неизвестный алгоритм трекинга.")
        self.tracker_engine.setCurrentIndex(index)
        self.track_model.setText(str(path))
        self._tracker_changed()

    def _tracker_changed(self):
        engine = self.tracker_engine.currentData()
        self._tracker_file.setVisible(engine == "mlide")
        self.conf.setToolTip(T("ByteTrack использует этот порог для уверенных рамок и может продолжать треки по слабым рамкам.")
                               if engine == "bytetrack" else T("Показывать только находки с уверенностью не ниже этого значения."))

    def showEvent(self, e):
        super().showEvent(e)
        if not self._scanned and self._scan_cancel is None:
            self._scan_cancel = Event()
            self._scan_results = SimpleQueue()
            Thread(target=_scan_cameras, args=(self._scan_cancel, self._scan_results), daemon=True).start()
            self._scan_timer.start()

    def _poll_camera_scan(self):
        try:
            cameras = self._scan_results.get_nowait()
        except Empty:
            return
        self._scan_timer.stop()
        self._scan_cancel = None
        self._scanned = True
        self._cams_found(cameras)

    def _browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Модель", self.model.text(), "YOLO (*.onnx *.pt)")
        if p:
            self.model.setText(p)

    def _browse_tracker(self):
        p, _ = QFileDialog.getOpenFileName(self, "Модель трекинга", self.track_model.text(), "Модель трекинга (*.json)")
        if p:
            self.track_model.setText(p)

    def _browse_output(self):
        source = self._src_value()
        initial = self.output.text().strip()
        if not initial and source and not source.isdigit() and not imgio.is_image(source):
            path = Path(source)
            initial = str(path.with_name(f"{path.stem}_annotated.mp4"))
        p, _ = QFileDialog.getSaveFileName(self, "Сохранить видео с разметкой", initial, "MP4 (*.mp4)",
                                          options=QFileDialog.DontConfirmOverwrite)
        if p:
            self.output.setText(p if Path(p).suffix else p + ".mp4")

    def _browse_src(self):
        p, _ = QFileDialog.getOpenFileName(self, "Видео", "", "Видео (*.mp4 *.avi *.mov *.mkv *.wmv *.webm);;Все файлы (*)")
        if p:
            self._add_source(f"Видео: {Path(p).name}", p)

    def _browse_photo(self):
        p, _ = QFileDialog.getOpenFileName(self, "Фото", "", "Изображения (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;Все файлы (*)")
        if p:
            self._add_source(f"Фото: {Path(p).name}", p)
            if self.model.text().strip() and self.tracker_engine.currentData() == "none" and not self.output.text().strip():
                self._start()                               # фото проверяем сразу

    def _add_source(self, label, value):
        i = self.src.findData(value)
        if i < 0:
            self.src.addItem(label, value)
            i = self.src.count() - 1
        self.src.setCurrentIndex(i)

    def _src_value(self):
        v = self.src.currentData()
        return "" if v is None else str(v)

    def _cams_found(self, cams):
        previous = self.src.currentData()
        keep = [(self.src.itemText(i), self.src.itemData(i)) for i in range(self.src.count())
                if self.src.itemData(i) is not None and not str(self.src.itemData(i)).isdigit()]
        self.src.clear()
        for i, res in cams:
            self.src.addItem(f"Камера {i}" + (f" ({res})" if res else ""), str(i))
        for t, d in keep:
            self.src.addItem(t, d)
        if self.src.count() == 0:
            self.src.addItem("Камеры не найдены - выберите видео или фото", None)
        self.src.setCurrentIndex(max(0, self.src.findData(previous)))

    def _check(self):
        m = self.model.text().strip()
        if not m or not Path(m).is_file():
            QMessageBox.warning(self, "Проверка модели", "Укажите файл модели (.onnx или .pt).")
            return None
        return m

    def _start(self):
        m = self._check()
        if not m:
            return
        self.project.export["auto_model"] = m
        src = self._src_value()
        if not src:
            QMessageBox.information(self, "Проверка модели", "Выберите камеру, видео или фото.")
            return
        tracker_engine = self.tracker_engine.currentData()
        tracking_path = self.track_model.text().strip() if tracker_engine == "mlide" else ""
        if tracker_engine != "none" and imgio.is_image(src):
            QMessageBox.information(self, "Проверка модели", "Для трекинга выберите видео или камеру.")
            return
        if tracker_engine == "mlide" and not Path(tracking_path).is_file():
            QMessageBox.warning(self, "Проверка модели", "Укажите файл обученного трекера (.json).")
            return
        output_path = self.output.text().strip()
        if output_path:
            if src.isdigit() or imgio.is_image(src):
                QMessageBox.information(self, "Сохранить видео с разметкой", "Для сохранения результата выберите видеофайл.")
                return
            destination = Path(output_path).expanduser().resolve()
            if destination == Path(src).resolve():
                QMessageBox.warning(self, "Сохранить видео с разметкой",
                                    "Выберите другой путь для сохранения. Исходное видео нельзя перезаписывать.")
                return
            if destination.suffix.lower() != ".mp4" or not destination.parent.is_dir() or destination.is_dir():
                QMessageBox.warning(self, "Сохранить видео с разметкой", "Укажите путь к файлу .mp4 в существующей папке.")
                return
            output_path = str(destination)
        if self.runner is not None:                       # прежний ещё жив: никогда не запускаем второй поверх - останавливаем и ждём finished
            self.runner.stop()
            self._pending = True
            self.stats.setText("остановка предыдущей проверки…")
            return
        if output_path and destination.exists() and QMessageBox.question(
                self, "Сохранить видео с разметкой", "Выходной файл уже существует. Перезаписать его?") != QMessageBox.Yes:
            return
        self._pending = False
        self.result.clear()
        r = _keep(_Runner(m, src, self.conf.value(), 0.45, self.imgsz.value(), class_names_for(m, self.project),
                         tracking_path, output_path, tracker_engine=tracker_engine))
        self.runner = r
        r.frame.connect(self._frame)
        r.dets.connect(self._photo_dets)
        r.ended.connect(self._ended)
        r.exported.connect(self._exported)
        r.finished.connect(self._runner_finished)
        r.start()
        self.start.setEnabled(False)
        self.tracker_engine.setEnabled(False)
        self._tracker_file.setEnabled(False)
        self.stop.setEnabled(True)
        self.stats.setText("запуск…")

    def _runner_finished(self):
        self.runner = None
        self.start.setEnabled(True)
        self.tracker_engine.setEnabled(True)
        self._tracker_file.setEnabled(True)
        self.stop.setEnabled(False)
        if self._pending and self.isVisible():
            self._start()

    def _frame(self, img, ms, fps):
        if self.runner is not None and self.runner._stop:
            self.runner.ack()
            return
        self._last = img
        self.view.setPixmap(QPixmap.fromImage(img).scaled(self.view.size(), Qt.KeepAspectRatio, Qt.FastTransformation))
        label = "модель" if self.runner is None or self.runner.tracker_engine == "none" else "модель и трекер"
        status = f"{label}: {ms:.0f} мс" + (f"/кадр · показ: {fps:.1f} кадр/с" if fps else "")
        if self.runner is not None:
            if self.runner.output_path:
                status += f" · Обработано кадров: {self.runner.written_frames}"
                if self.runner.expected_frames:
                    status += f"/{self.runner.expected_frames}"
            self.runner.ack()
        self.stats.setText(status)

    def _exported(self, path):
        self.stats.setText("Видео сохранено.")
        self.result.setHtml(cards_html([("ok", "Видео сохранено.", escape(path))]))

    def _photo_dets(self, items):
        if not items:
            body = "Модель ничего не нашла на этом фото. Попробуйте снизить «Порог» или проверьте другую картинку."
        else:
            cnt = {}
            for n, c in items:
                cnt.setdefault(n, []).append(c)
            body = "; ".join(f"{n}: {len(v)} (уверенность до {max(v):.2f})" for n, v in sorted(cnt.items()))
        self.result.setHtml(cards_html([("ok" if items else "warn", f"Найдено объектов: {len(items)}", body)]))

    def _ended(self, msg):
        if msg:
            self.stats.setText(f"<span style='color:#ff6b6b'>{escape(msg)}</span>")

    def _stop(self):
        self._pending = False
        if self.runner:
            self.runner.stop()
            if self.runner.output_path:
                self.stats.setText("Сохранение видео остановлено.")

    def _bench(self):
        if self.bench is not None:
            return
        m = self._check()
        if not m:
            return
        self.benchbtn.setEnabled(False)
        self.stats.setText("замер… (около 10 секунд)")
        b = _keep(_Bench(m, self.imgsz.value(), self._src_value()))      # кадр берётся внутри потока, не в интерфейсе
        self.bench = b
        b.done.connect(self._bench_done)
        b.failed.connect(self._bench_failed)
        b.finished.connect(self._bench_finished)
        b.start()

    def _bench_failed(self, e):
        self.stats.setText(f"<span style='color:#ff6b6b'>{e}</span>")

    def _bench_finished(self):
        self.bench = None
        self.benchbtn.setEnabled(True)

    def _bench_done(self, r):
        self.benchbtn.setEnabled(True)
        fps = 1000 / r["mean"]
        self.stats.setText(f"≈ {fps:.1f} кадр/с")
        verdict = ("для камеры 30 кадр/с запаса хватает" if r["mean"] <= 33 else
                   "для камеры 30 кадр/с маловато: уменьшите размер входа (imgsz), возьмите модель меньше (n) или экспортируйте в "
                   "OpenVINO/TensorRT" if fps < 15 else "хватит для задач без жёсткого реального времени")
        self.result.setHtml(cards_html([
            ("info", f"Скорость: {r['mean']:.1f} мс на кадр (≈{fps:.1f} кадр/с)",
             f"Медиана {r['median']:.1f} мс, 95% кадров быстрее {r['p95']:.1f} мс, лучший {r['min']:.1f} мс ({r['n']} запусков, "
             f"вход {self.imgsz.value()} px, процессор). Вывод: {verdict}. Замер включает подготовку картинки и расшифровку ответа."),
            ("info", "Как читать", "На видеокарте/в TensorRT модель обычно в разы быстрее; на ESP32-S3 и подобных устройствах - в десятки раз "
                                   "медленнее, чем на ПК.")]))

    def _shutdown(self):
        """Останавливаем потоки и отключаем их сигналы. Сами потоки доживают в _ALIVE до завершения (удалять живой QThread нельзя)."""
        self._pending = False
        self._scan_timer.stop()
        if self._scan_cancel is not None:
            self._scan_cancel.set()
            self._scan_cancel = None
        links = ((self.runner, (("frame", self._frame), ("dets", self._photo_dets), ("ended", self._ended),
                                ("exported", self._exported), ("finished", self._runner_finished))),
                 (self.bench, (("done", self._bench_done), ("failed", self._bench_failed), ("finished", self._bench_finished))))
        for th, sigs in links:
            if th is None:
                continue
            try:
                th.requestInterruption()
                if hasattr(th, "stop"):
                    th.stop()
            except RuntimeError:
                continue
            for s, slot in sigs:                          # только свои слоты: служебное удаление по finished остаётся
                try:
                    getattr(th, s).disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self.runner = self.bench = None

    def closeEvent(self, e):
        self._shutdown()
        super().closeEvent(e)

    def reject(self):
        self._shutdown()
        super().reject()
