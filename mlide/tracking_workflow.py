"""Train and evaluate a tracking model on annotated frame sequences."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from . import imgio
from .autolabel import Detection, load_model
from .tracking import AssociationTrainer, OnlineTracker, TrackingCancelled, TrackingModel
from .tracking_data import TrackingSequence
from .tracking_metrics import TrackingMetrics, TrackingScorer


@dataclass(frozen=True)
class TrackingEvaluation:
    mode: str
    sequences: tuple[tuple[str, TrackingMetrics], ...]
    engine: str = "mlide"

    @property
    def total(self):
        return TrackingMetrics.combine(metrics for _, metrics in self.sequences)


def parse_class_map(text: str) -> dict[int, int]:
    """Parse dataset:YOLO pairs and return YOLO → dataset. Blank uses matching IDs."""
    reverse = {}
    targets = set()
    try:
        for pair in text.split(",") if text.strip() else ():
            dataset_id, yolo_id = map(int, pair.split(":"))
            if min(dataset_id, yolo_id) < 0 or dataset_id in targets or yolo_id in reverse:
                raise ValueError
            reverse[yolo_id] = dataset_id
            targets.add(dataset_id)
    except ValueError:
        raise ValueError("Введите уникальные неотрицательные номера классов парами, например 1:0, 2:1.") from None
    return reverse


def check_tracking_detector(model):
    task = getattr(model, "task", None) or getattr(getattr(model, "model", None), "task", None)
    if task in ("classify", "semantic") or getattr(model, "_cls_pre", False):
        raise ValueError("Для трекинга нужна модель, которая находит объекты на кадре.")


def predict_tracking_boxes(model, image, confidence, iou):
    boxes = []
    for prediction in model.predict(image, confidence, iou):
        if prediction.is_cls:
            raise ValueError("Для трекинга нужна модель, которая находит объекты на кадре.")
        x1, y1, x2, y2 = prediction.box
        if all(map(isfinite, prediction.box)) and x2 > x1 and y2 > y1:
            boxes.append(prediction)
    return boxes


def create_tracker(engine, model=None, *, confidence=0.35):
    """Create a fresh tracker for one sequence."""
    if engine == "mlide":
        if model is None:
            raise ValueError("Укажите файл обученного трекера (.json).")
        return OnlineTracker(model)
    if engine == "bytetrack":
        from .bytetrack import ByteTracker

        return ByteTracker(high_threshold=confidence, low_threshold=min(0.10, confidence))
    raise ValueError("Неизвестный алгоритм трекинга.")


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise TrackingCancelled()


def train_tracking(sequences: list[TrackingSequence], *, max_gap=15, epochs=100, seed=42, cancel=None,
                   frame_progress=None, fit_progress=None) -> tuple[TrackingModel, tuple[int, int]]:
    trainer = AssociationTrainer(max_gap=max_gap, seed=seed)
    total = sum(len(sequence.frames) for sequence in sequences)
    done = 0
    for sequence in sequences:
        trainer.start_sequence()
        for frame in sequence.frames:
            _check_cancel(cancel)
            image = imgio.imread(frame.image)
            trainer.add_frame(image, frame.labels, [label.track_id for label in frame.labels], frame.number)
            done += 1
            if frame_progress and (done == 1 or done % 32 == 0 or done == total):
                frame_progress(sequence.name, done, total)
    model = trainer.fit(epochs=epochs, cancel=cancel, progress=fit_progress)
    return model, trainer.sample_counts


def evaluate_tracking(model: TrackingModel | None, sequences: list[TrackingSequence], *, detector_path="",
                      class_map=None, cancel=None, progress=None, tracker_engine="mlide") -> TrackingEvaluation:
    """Measure IDF1/MOTA with annotated boxes or with detections from a model."""
    _check_cancel(cancel)
    class_map = class_map if detector_path else None
    dataset_classes = set(class_map.values()) if class_map else set()
    if not any(not dataset_classes or label.cls in dataset_classes
               for sequence in sequences for frame in sequence.frames for label in frame.labels):
        raise ValueError("В выборке для проверки нет размеченных объектов выбранных классов.")
    detector = load_model(detector_path, 640, cancel=cancel) if detector_path else None
    if detector is not None:
        check_tracking_detector(detector)
    total = sum(len(sequence.frames) for sequence in sequences)
    done = 0
    scores = []
    for sequence in sequences:
        tracker = create_tracker(tracker_engine, model)
        confidence = getattr(tracker, "low_threshold", 0.35)
        scorer = TrackingScorer()
        for frame in sequence.frames:
            _check_cancel(cancel)
            image = imgio.imread(frame.image)
            labels = [label for label in frame.labels if not dataset_classes or label.cls in dataset_classes]
            if detector is None:
                detections = [Detection(label.cls, 1.0, label.box) for label in labels]
            else:
                predictions = predict_tracking_boxes(detector, image, confidence, 0.45)
                detections = [Detection(class_map[pred.cls], pred.conf, pred.box)
                              for pred in predictions if pred.cls in class_map] if class_map else predictions
            ids = tracker.update(image, detections, frame.number)
            scorer.add_frame(labels, detections, ids)
            done += 1
            if progress and (done == 1 or done % 32 == 0 or done == total):
                progress(sequence.name, done, total)
        scores.append((sequence.name, scorer.result()))
    _check_cancel(cancel)
    return TrackingEvaluation("detector" if detector is not None else "annotations", tuple(scores), tracker_engine)
