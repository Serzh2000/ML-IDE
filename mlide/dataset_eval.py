"""Evaluate model predictions against an annotated project at fixed thresholds."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from .tracking import assign, box_iou


@dataclass(frozen=True)
class EvaluationCounts:
    images: int = 0
    labels: int = 0
    predictions: int = 0
    matches: int = 0
    overlap_sum: float = 0.0
    keypoints: int = 0
    correct_keypoints: int = 0

    def __add__(self, other):
        return EvaluationCounts(self.images + other.images, self.labels + other.labels,
                                self.predictions + other.predictions, self.matches + other.matches,
                                self.overlap_sum + other.overlap_sum, self.keypoints + other.keypoints,
                                self.correct_keypoints + other.correct_keypoints)

    @property
    def false_positives(self):
        return self.predictions - self.matches

    @property
    def false_negatives(self):
        return self.labels - self.matches


def annotations_for_task(annotations, task):
    kind = {"segment": "poly", "semantic": "poly", "obb": "obb", "pose": "pose"}.get(task)
    return [annotation for annotation in annotations
            if not annotation.suggested and (kind is None or annotation.kind == kind)]


def class_mapping(model_names, project_names):
    """Return model ID → project ID. Use IDs when metadata is unavailable."""
    if not model_names:
        return None
    items = list(model_names.items()) if isinstance(model_names, dict) else list(enumerate(model_names))
    if all(str(index) == name for index, name in items):
        return None
    ids = {name: index for index, name in enumerate(project_names)}
    folded = {}
    for name, index in ids.items():
        key = name.casefold()
        folded[key] = index if key not in folded else None
    matched = {}
    for index, name in items:
        if isinstance(name, str):
            project_id = ids.get(name, folded.get(name.casefold()))
            if project_id is not None:
                matched[int(index)] = project_id
    if not matched:
        raise ValueError("У модели и проекта нет классов с одинаковыми именами.")
    return matched


def check_model_task(model, task):
    known = getattr(model, "task", None) or getattr(getattr(model, "model", None), "task", None)
    if known is None and getattr(model, "_cls_pre", False):
        known = "classify"
    if known and known != task and (task != "detect" or known in {"classify", "semantic", "depth"}):
        raise ValueError("Тип модели не соответствует выбранной задаче.")


def _polygon_iou(ground, prediction, *, oriented):
    if prediction is None or len(prediction) < 3 or len(ground) < 3:
        return 0.0
    a, b = np.asarray(ground, dtype=np.float32), np.asarray(prediction, dtype=np.float32)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    if oriented:
        a, b = cv2.convexHull(a), cv2.convexHull(b)
        areas = cv2.contourArea(a), cv2.contourArea(b)
        if min(areas) <= 0:
            return 0.0
        intersection, _ = cv2.intersectConvexConvex(a, b)
        union = sum(areas) - intersection
        return float(np.clip(intersection / union, 0, 1)) if union > 0 else 0.0

    if cv2.contourArea(a) <= 0 or cv2.contourArea(b) <= 0:
        return 0.0
    # Rasterize in the pair's bounding region, with a bound on memory for large images.
    low, high = np.minimum(a.min(axis=0), b.min(axis=0)), np.maximum(a.max(axis=0), b.max(axis=0))
    scale = min(1.0, 1024 / max(high - low))
    width, height = np.ceil((high - low) * scale).astype(int) + 1
    mask_a = np.zeros((height, width), dtype=np.uint8)
    mask_b = np.zeros_like(mask_a)
    cv2.fillPoly(mask_a, [np.rint((a - low) * scale).astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [np.rint((b - low) * scale).astype(np.int32)], 1)
    union = np.count_nonzero(mask_a | mask_b)
    return np.count_nonzero(mask_a & mask_b) / union if union else 0.0


def _pose_points(annotation, detection):
    x1, y1, x2, y2 = annotation.bbox()
    radius = 0.2 * max(x2 - x1, y2 - y1)
    predicted = detection.kps or ()
    total = correct = 0
    for index, (x, y, visible) in enumerate(annotation.kps or ()):
        if not visible:
            continue
        total += 1
        if index < len(predicted):
            px, py, visibility = predicted[index]
            correct += visibility > 0 and hypot(px - x, py - y) <= radius
    return total, correct


def evaluate_frame(task, annotations, tag, predictions, *, mapping=None, num_classes, iou_threshold=0.5):
    """Score one image. Annotation objects must already be filtered for the selected task."""
    def project_id(detection):
        cls = detection.cls
        return mapping.get(cls) if mapping is not None else (cls if 0 <= cls < num_classes else None)

    if task == "classify":
        labels = [d for d in predictions if d.is_cls]
        if predictions and not labels:
            raise ValueError("Тип модели не соответствует выбранной задаче.")
        best = max(labels, key=lambda detection: detection.conf, default=None)
        correct = best is not None and project_id(best) == tag
        return EvaluationCounts(images=1, labels=1, predictions=int(best is not None), matches=int(correct))

    if any(d.is_cls for d in predictions):
        raise ValueError("Тип модели не соответствует выбранной задаче.")
    items = [(project_id(d), d) for d in predictions]
    items = [(cls, d) for cls, d in items if cls is not None]
    classes = np.array([cls for cls, _ in items])
    boxes = np.array([d.box for _, d in items], dtype=float).reshape(-1, 4)
    scores = np.zeros((len(annotations), len(items)))
    for row, annotation in enumerate(annotations):
        overlaps = box_iou(np.asarray(annotation.bbox()), boxes)
        if task in ("segment", "obb"):
            for col in np.flatnonzero((overlaps > 0) & (classes == annotation.cls)):
                det = items[col][1]
                if det.obb == (task == "obb"):
                    scores[row, col] = _polygon_iou(annotation.pts, det.poly, oriented=det.obb)
        else:
            scores[row] = np.where(classes == annotation.cls, overlaps, 0)
    # Maximize the number of threshold-qualified pairs first and their IoU second.
    bonus = min(scores.shape)
    qualified = np.where(scores >= iou_threshold, scores + bonus, -np.inf)
    matched = assign(qualified, bonus + iou_threshold)
    total_points = correct_points = 0
    if task == "pose":
        for row, col in matched:
            total, correct = _pose_points(annotations[row], items[col][1])
            total_points += total
            correct_points += correct
    return EvaluationCounts(1, len(annotations), len(items), len(matched),
                            sum(float(scores[row, col]) for row, col in matched), total_points, correct_points)
