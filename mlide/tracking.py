"""Learn associations between object detections and preserve identities across video frames."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import operator
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np


MODEL_FORMAT = "mlide-tracker"
MODEL_VERSION = 1
FEATURES = (
    "last_iou", "predicted_iou", "last_distance", "predicted_distance", "width_change", "height_change",
    "color_distance", "brightness_distance", "frame_gap",
)
_COLOR_BINS = 48
_APPEARANCE_SIZE = _COLOR_BINS + 8


class TrackingCancelled(RuntimeError):
    """Association training was stopped by the caller."""


def _checked_gap(value):
    gap = operator.index(value)
    if not 1 <= gap <= 10_000:
        raise ValueError("max_gap must be between 1 and 10000")
    return gap


def _checked_threshold(value):
    threshold = float(value)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1 (exclusive)")
    return threshold


def _value_range(values, mean, scale):
    return np.clip((values - mean) / scale, -8.0, 8.0)


@dataclass(frozen=True)
class TrackingModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    threshold: float = 0.5
    max_gap: int = 15

    def __post_init__(self):
        for field in ("mean", "scale", "weights"):
            array = np.array(getattr(self, field), dtype=np.float64)
            if array.shape != (len(FEATURES),) or not np.isfinite(array).all():
                raise ValueError(f"{field} must have {len(FEATURES)} finite values")
            array.setflags(write=False)
            object.__setattr__(self, field, array)
        if np.any(self.scale <= 0):
            raise ValueError("Feature scales must be positive")
        bias = float(self.bias)
        if not math.isfinite(bias):
            raise ValueError("Model bias must be finite")
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "threshold", _checked_threshold(self.threshold))
        object.__setattr__(self, "max_gap", _checked_gap(self.max_gap))

    def probability(self, features):
        values = _value_range(features, self.mean, self.scale)
        logits = np.clip(values @ self.weights + self.bias, -40, 40)
        return 1.0 / (1.0 + np.exp(-logits))

    def save(self, path):
        """Atomically replace a model file after writing all of its parameters."""
        path = Path(path)
        payload = {
            "format": MODEL_FORMAT, "version": MODEL_VERSION, "features": FEATURES,
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "weights": self.weights.tolist(), "bias": self.bias,
            "threshold": self.threshold, "max_gap": self.max_gap,
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=f".{path.stem}.", suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
                json.dump(payload, file, indent=2, allow_nan=False)
                file.write("\n")
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as file:
            serialized = file.read(65537)
        if len(serialized) > 65536:
            raise ValueError("Tracker model exceeds the supported file size")
        payload = json.loads(serialized)
        if (not isinstance(payload, dict) or payload.get("format") != MODEL_FORMAT
                or type(payload.get("version")) is not int or payload["version"] != MODEL_VERSION
                or payload.get("features") != list(FEATURES)):
            raise ValueError("Unsupported tracker model format or version")
        try:
            return cls(**{name: payload[name] for name in ("mean", "scale", "weights", "bias", "threshold", "max_gap")})
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid tracker model parameters: {error}") from error


def assign(scores: np.ndarray, min_score: float) -> list[tuple[int, int]]:
    """Maximum-weight one-to-one partial matching of finite scores at or above the threshold."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not math.isfinite(min_score) or min_score < 0:
        raise ValueError("Expected a score matrix and a finite nonnegative threshold")
    valid = np.isfinite(scores) & (scores >= min_score)
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    if not len(rows):
        return []
    valid = valid[np.ix_(rows, cols)]
    scores = scores[np.ix_(rows, cols)]
    transpose = len(rows) > len(cols)
    if transpose:
        valid = valid.T
        scores = scores.T
    n, m = scores.shape
    # One dummy column per row allows an unmatched row at zero cost.
    cost = np.zeros((n, m + n))
    cost[:, :m] = np.where(valid, -scores, 1.0)
    width = cost.shape[1] + 1
    row_potential = np.zeros(n + 1)
    col_potential = np.zeros(width)
    row_at = np.zeros(width, dtype=int)
    previous = np.zeros(width, dtype=int)
    for row in range(1, n + 1):
        row_at[0] = row
        col = 0
        distance = np.full(width, np.inf)
        visited = np.zeros(width, dtype=bool)
        while True:
            visited[col] = True
            active = row_at[col]
            remaining = np.flatnonzero(~visited)
            reduced = cost[active - 1, remaining - 1] - row_potential[active] - col_potential[remaining]
            better = reduced < distance[remaining]
            improved = remaining[better]
            distance[improved] = reduced[better]
            previous[improved] = col
            next_col = remaining[np.argmin(distance[remaining])]
            delta = distance[next_col]
            row_potential[row_at[visited]] += delta
            col_potential[visited] -= delta
            distance[remaining] -= delta
            col = next_col
            if not row_at[col]:
                break
        while col:
            prior = previous[col]
            row_at[col] = row_at[prior]
            col = prior
    pairs = [(row - 1, col) for col, row in enumerate(row_at[1:m + 1]) if row and valid[row - 1, col]]
    if transpose:
        pairs = [(j, i) for i, j in pairs]
    return sorted((int(rows[i]), int(cols[j])) for i, j in pairs)


def _histogram(channel, image, bins, limits):
    histogram = cv2.calcHist([image], channel, None, bins, limits).ravel()
    return np.sqrt(histogram / histogram.sum())


def _appearance(image, box):
    h, w = image.shape[:2]
    visible = np.clip(box, 0, 1)
    x1, y1 = np.floor(visible[:2] * (w, h)).astype(int)
    x2, y2 = np.ceil(visible[2:] * (w, h)).astype(int)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(_APPEARANCE_SIZE)
    crop = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return np.concatenate((
        _histogram([0, 1], hsv, [12, 4], [0, 180, 0, 256]),
        _histogram([2], hsv, [8], [0, 256]),
    ))


def _observations(image, detections):
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Tracking requires a nonempty uint8 BGR image")
    if any(getattr(detection, "is_cls", False) for detection in detections):
        raise ValueError("Object tracking requires detections with object boxes")
    boxes = np.asarray([detection.box for detection in detections], dtype=np.float64)
    if not detections:
        boxes = boxes.reshape(0, 4)
    if boxes.shape != (len(detections), 4) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("Tracking cannot use nonfinite or empty detection boxes")
    h, w = image.shape[:2]
    boxes /= (w, h, w, h)
    classes = np.array([operator.index(detection.cls) for detection in detections])
    appearance = np.asarray([_appearance(image, box) for box in boxes]).reshape(-1, _APPEARANCE_SIZE)
    return boxes, classes, appearance


def box_iou(box, boxes):
    """Return one IoU per candidate box, with xyxy coordinates for all boxes."""
    intersection_size = np.maximum(0.0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]))
    intersection = intersection_size.prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(union, 1e-12)


@dataclass
class _Track:
    box: np.ndarray
    cls: int
    appearance: np.ndarray
    number: int
    velocity: np.ndarray | None = None

    def update(self, box, appearance, number):
        movement = ((box[:2] + box[2:]) - (self.box[:2] + self.box[2:])) / (2 * (number - self.number))
        self.velocity = movement if self.velocity is None else 0.6 * movement + 0.4 * self.velocity
        self.box = box
        self.number = number
        self.appearance = 0.7 * appearance + 0.3 * self.appearance
        for section in (self.appearance[:_COLOR_BINS], self.appearance[_COLOR_BINS:]):
            norm = np.linalg.norm(section)
            if norm:
                section /= norm

    def features(self, boxes, appearance, number):
        gap = number - self.number
        predicted = self.box if self.velocity is None else self.box + np.tile(self.velocity * gap, 2)
        centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        box_size = np.maximum(self.box[2:] - self.box[:2], 1e-8)
        old_offset = centers - (self.box[:2] + self.box[2:]) * 0.5
        new_offset = centers - (predicted[:2] + predicted[2:]) * 0.5
        size_change = np.abs(np.log(np.maximum(boxes[:, 2:] - boxes[:, :2], 1e-8) / box_size))
        appearance_known = (np.any(appearance, axis=1) & np.any(self.appearance))
        color_overlap = appearance[:, :_COLOR_BINS] @ self.appearance[:_COLOR_BINS]
        brightness_overlap = appearance[:, _COLOR_BINS:] @ self.appearance[_COLOR_BINS:]
        return np.column_stack((
            box_iou(self.box, boxes), box_iou(predicted, boxes),
            np.log1p(np.linalg.norm(old_offset / box_size, axis=1)),
            np.log1p(np.linalg.norm(new_offset / box_size, axis=1)),
            size_change,
            np.where(appearance_known, np.clip(1 - color_overlap, 0, 1), 0.5),
            np.where(appearance_known, np.clip(1 - brightness_overlap, 0, 1), 0.5),
            np.full(len(boxes), np.log1p(gap - 1)),
        ))


class _TrackHistory:
    def __init__(self, max_gap):
        self.max_gap = _checked_gap(max_gap)
        self.reset()

    def reset(self):
        self._number = 0
        self._tracks: dict[int, _Track] = {}

    def _begin_frame(self, image, detections, frame_number):
        number = self._number + 1 if frame_number is None else operator.index(frame_number)
        if number <= self._number:
            raise ValueError("Tracking frame numbers must be positive and strictly increasing")
        observations = _observations(image, detections)
        self._number = number
        self._tracks = {
            index: track for index, track in self._tracks.items() if number - track.number <= self.max_gap
        }
        return observations

    def _remember(self, ids, boxes, classes, appearance, history=None):
        history = self._tracks if history is None else history
        for index, box, category, descriptor in zip(ids, boxes, classes, appearance):
            previous = history.get(index)
            if previous is not None and previous.cls == category:
                previous.update(box, descriptor, self._number)
            else:
                history[index] = _Track(box, category, descriptor, self._number)


class OnlineTracker(_TrackHistory):
    """Run a learned tracker over a single video, in frame order."""

    def __init__(self, model: TrackingModel, threshold=None, max_gap=None):
        super().__init__(model.max_gap if max_gap is None else max_gap)
        self.model = model
        self.threshold = model.threshold if threshold is None else _checked_threshold(threshold)

    def reset(self):
        super().reset()
        self._next_id = 1

    def update(self, image, detections, frame_number=None) -> list[int]:
        detections = list(detections)
        boxes, classes, appearance = self._begin_frame(image, detections, frame_number)
        track_ids = list(self._tracks)
        scores = np.full((len(track_ids), len(detections)), -np.inf)
        for i, track_id in enumerate(track_ids):
            track = self._tracks[track_id]
            candidates = np.flatnonzero(classes == track.cls)
            if len(candidates):
                features = track.features(boxes[candidates], appearance[candidates], self._number)
                scores[i, candidates] = self.model.probability(features)
        ids = [0] * len(detections)
        for i, j in assign(scores, self.threshold):
            ids[j] = track_ids[i]
        for j, index in enumerate(ids):
            if not index:
                ids[j] = self._next_id
                self._next_id += 1
        self._remember(ids, boxes, classes, appearance)
        return ids


class _Reservoir:
    def __init__(self, limit):
        self.values = np.empty((limit, len(FEATURES)), dtype=np.float64)
        self.seen = 0

    def add(self, features, rng):
        if not len(features):
            return
        limit = len(self.values)
        copy_count = max(0, min(len(features), limit - self.seen))
        self.values[self.seen:self.seen + copy_count] = features[:copy_count]
        self.seen += copy_count
        extra = features[copy_count:]
        locations = rng.integers(0, np.arange(self.seen + 1, self.seen + 1 + len(extra)))
        for i in np.flatnonzero(locations < limit):
            self.values[locations[i]] = extra[i]
        self.seen += len(extra)

    def samples(self):
        return self.values[:min(len(self.values), self.seen)]


class AssociationTrainer(_TrackHistory):
    """Fit a class-independent association model from labeled sequences."""

    def __init__(self, max_gap=15, max_samples=200_000, seed=0):
        super().__init__(max_gap)
        samples = operator.index(max_samples)
        if samples < 2:
            raise ValueError("max_samples must be at least two")
        self._positive = _Reservoir(samples // 2)
        self._negative = _Reservoir(samples - samples // 2)
        self._rng = np.random.default_rng(seed)
        self._gap_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])

    def reset(self):
        super().reset()
        self._gap_tracks: dict[int, _Track] = {}

    def start_sequence(self):
        """Clear sequence-local tracks while retaining collected training samples."""
        self.reset()

    @property
    def sample_counts(self):
        return len(self._positive.samples()), len(self._negative.samples())

    def _collect_pairs(self, history, ids, boxes, classes, appearance, require_match=False):
        for index, track in history.items():
            candidates = np.flatnonzero(classes == track.cls)
            same = ids[candidates] == index
            if not len(candidates) or (require_match and not same.any()):
                continue
            features = track.features(boxes[candidates], appearance[candidates], self._number)
            self._positive.add(features[same], self._rng)
            self._negative.add(features[~same], self._rng)

    def add_frame(self, image, detections, track_ids, frame_number=None):
        detections = list(detections)
        ids = np.asarray([operator.index(index) for index in track_ids], dtype=np.int64)
        if len(ids) != len(detections) or len(set(ids)) != len(ids):
            raise ValueError("Expected one unique track ID for each object in the frame")
        boxes, classes, appearance = self._begin_frame(image, detections, frame_number)
        self._collect_pairs(self._tracks, ids, boxes, classes, appearance)
        if self.max_gap > 1:
            # Keep a second history over a subset of real observations to train for missed detections
            # even when every frame is annotated. Start each track with enough boxes to estimate velocity.
            self._gap_tracks = {index: track for index, track in self._gap_tracks.items()
                                if self._number - track.number <= self.max_gap}
            missed = {index: track for index, track in self._gap_tracks.items()
                      if self._number - track.number > 1 and self._tracks[index].number != track.number}
            self._collect_pairs(missed, ids, boxes, classes, appearance, require_match=True)
            keep = self._gap_rng.random(len(ids)) < 0.25
            for position, index in enumerate(ids):
                alternate = self._gap_tracks.get(index)
                if alternate is None or alternate.velocity is None:
                    keep[position] = True
            self._remember(ids[keep], boxes[keep], classes[keep], appearance[keep], self._gap_tracks)
        self._remember(ids, boxes, classes, appearance)

    def fit(self, epochs=100, cancel=None, progress=None) -> TrackingModel:
        """Fit balanced logistic regression; progress(epoch, total, loss) uses one-based epochs."""
        epochs = operator.index(epochs)
        if epochs < 1:
            raise ValueError("epochs must be positive")
        if cancel is not None and cancel():
            raise TrackingCancelled()
        positive = self._positive.samples()
        negative = self._negative.samples()
        if not len(positive):
            raise ValueError("No matching ID pairs. Label each object in multiple frames within max_gap.")
        if not len(negative):
            raise ValueError("No negative pairs. Add distinct objects of the same class in nearby frames.")

        mean = (positive.mean(axis=0) + negative.mean(axis=0)) / 2
        variance = (((positive - mean) ** 2).mean(axis=0) + ((negative - mean) ** 2).mean(axis=0)) / 2
        scale = np.maximum(np.sqrt(variance), 0.02)
        features = _value_range(np.concatenate((positive, negative)), mean, scale)
        labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
        balancing = np.r_[np.full(len(positive), 0.5 / len(positive)), np.full(len(negative), 0.5 / len(negative))]
        weights = np.zeros(len(FEATURES))
        bias = 0.0
        for epoch in range(1, epochs + 1):
            if cancel is not None and cancel():
                raise TrackingCancelled()
            logits = features @ weights + bias
            residuals = (1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40))) - labels) * balancing
            weights -= 0.25 * (features.T @ residuals + 0.01 * weights)
            bias -= 0.25 * residuals.sum()
            if progress is not None:
                loss = float((np.logaddexp(0.0, logits) - labels * logits) @ balancing)
                progress(epoch, epochs, loss)
        return TrackingModel(mean, scale, weights, bias, max_gap=self.max_gap)
