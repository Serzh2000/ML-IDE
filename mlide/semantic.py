"""Class-index masks and pixel metrics for semantic segmentation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np


IGNORE_INDEX = 255
_BACKGROUND_NAMES = {"background", "фон"}


def _is_background(name: str) -> bool:
    return name.strip().casefold() in _BACKGROUND_NAMES


def semantic_names(names: Sequence[str]) -> list[str]:
    """Keep every project class ID and add a background class if needed."""
    names = list(names)
    background = sum(map(_is_background, names))
    if background > 1:
        raise ValueError("Для семантической сегментации укажите один класс фона.")
    if len(names) <= background:
        raise ValueError("Добавьте хотя бы один класс для семантической сегментации.")
    if not background:
        names.append("background")
    if len(names) > IGNORE_INDEX:
        raise ValueError("Семантическая маска поддерживает до 255 классов вместе с фоном.")
    return names


def rasterize_regions(annotations, width: int, height: int, names: Sequence[str]) -> np.ndarray:
    """Rasterize the supplied polygon regions at image size. Later regions win overlaps."""
    labels = semantic_names(names)
    background = next(i for i, name in enumerate(labels) if _is_background(name))
    mask = np.full((height, width), background, dtype=np.uint8)
    for annotation in annotations:
        if annotation.kind != "poly" or not 0 <= annotation.cls < len(names):
            continue
        points = np.asarray(annotation.pts, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            continue
        points = np.rint(np.clip(points, -(1 << 30), 1 << 30)).astype(np.int32)
        cv2.fillPoly(mask, [points], int(annotation.cls))
    return mask


def canonical_mask_name(name: str) -> str:
    return "background" if _is_background(name) else name


def mask_model_names(names):
    """Normalize background names and expand the upstream single-logit class convention."""
    if not names:
        return []
    if isinstance(names, Mapping):
        labels = {int(index): canonical_mask_name(name) for index, name in names.items()}
        return ["background", next(iter(labels.values()))] if len(labels) == 1 else labels
    labels = [canonical_mask_name(name) for name in names]
    return ["background", *labels] if len(labels) == 1 else labels


class SemanticMetrics:
    """Accumulate global per-class intersections and unions, omitting void targets."""

    def __init__(self, names: Sequence[str]):
        self.names = tuple(names)
        self.intersections = np.zeros(len(names), dtype=np.int64)
        self.unions = np.zeros(len(names), dtype=np.int64)
        self.images = 0
        self.pixels = 0

    @property
    def pixel_accuracy(self) -> float | None:
        return float(self.intersections.sum() / self.pixels) if self.pixels else None

    @property
    def per_class_iou(self) -> tuple[float | None, ...]:
        return tuple(float(intersection / union) if union else None
                     for intersection, union in zip(self.intersections, self.unions))

    @property
    def miou(self) -> float | None:
        valid = self.unions > 0
        return float(np.mean(self.intersections[valid] / self.unions[valid])) if valid.any() else None

    def add(self, target: np.ndarray, prediction: np.ndarray,
            mapping: Mapping[int, int] | None = None) -> float | None:
        """Update with one image and return its accuracy, or None without scored pixels."""
        if target.ndim != 2 or target.shape != prediction.shape:
            raise ValueError("Размер предсказанной семантической маски не совпадает с разметкой.")
        if not (np.issubdtype(target.dtype, np.integer) and np.issubdtype(prediction.dtype, np.integer)):
            raise ValueError("Семантическая маска должна содержать целочисленные ID классов.")
        count = len(self.names)
        lookup = np.full(IGNORE_INDEX + 1, -1, dtype=np.int16)
        pairs = mapping.items() if mapping is not None else enumerate(range(count))
        for source, dest in pairs:
            if 0 <= source < IGNORE_INDEX and 0 <= dest < count:
                lookup[source] = dest

        truth, predicted = target.reshape(-1), prediction.reshape(-1)
        total = correct = 0
        intersections = np.zeros_like(self.intersections)
        unions = np.zeros_like(self.unions)
        block_size = 1 << 20
        for start in range(0, truth.size, block_size):
            ref = truth[start:start + block_size]
            valid = ref != IGNORE_INDEX
            ref = ref[valid]
            if (ref < 0).any() or (ref >= count).any():
                raise ValueError("В семантической разметке есть неизвестный класс.")
            ref = ref.astype(np.intp, copy=False)
            raw = predicted[start:start + block_size][valid]
            known = (raw >= 0) & (raw < IGNORE_INDEX)
            mapped = np.full(raw.shape, -1, dtype=np.int16)
            mapped[known] = lookup[raw[known]]
            matched = ref == mapped
            intersection = np.bincount(ref[matched], minlength=count)
            union = np.bincount(ref, minlength=count) + np.bincount(mapped[mapped >= 0], minlength=count) - intersection
            intersections += intersection
            unions += union
            correct += int(matched.sum())
            total += len(ref)
        self.intersections += intersections
        self.unions += unions
        self.images += 1
        self.pixels += total
        return correct / total if total else None
