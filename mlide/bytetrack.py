"""ByteTrack association for the ML IDE detector interface.

Algorithm: Zhang et al., ECCV 2022, https://arxiv.org/abs/2110.06864.
"""
from __future__ import annotations

from dataclasses import dataclass
import operator

import numpy as np

from .tracking import assign, box_iou


_POSITION_NOISE = 1 / 20
_VELOCITY_NOISE = 1 / 160
_HIGH_MATCH_SIMILARITY = 0.20     # minimum IoU × confidence for established tracks
_LOW_MATCH_IOU = 0.50            # minimum IoU for weak detections
_CONFIRM_MATCH_SIMILARITY = 0.30  # minimum IoU × confidence to confirm a new track


def _measurements(boxes):
    sizes = boxes[:, 2:] - boxes[:, :2]
    return np.column_stack(((boxes[:, :2] + boxes[:, 2:]) * 0.5, sizes[:, 0] / sizes[:, 1], sizes[:, 1]))


@dataclass
class _Motion:
    # Kalman state: center x/y, aspect ratio, height, then their velocities.
    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def start(cls, measurement):
        mean = np.concatenate((measurement, np.zeros(4)))
        height = measurement[3]
        position = 2 * height * _POSITION_NOISE
        velocity = 10 * height * _VELOCITY_NOISE
        deviations = np.array([position, position, 0.01, position, velocity, velocity, 0.00001, velocity])
        return cls(mean, np.diag(deviations ** 2))

    def predict(self, transition, elapsed, lost):
        if lost:
            self.mean[7] = 0.0
        height = max(self.mean[3], 1e-6)
        position, velocity = height * _POSITION_NOISE, height * _VELOCITY_NOISE
        deviations = np.array([position, position, 0.01, position, velocity, velocity, 0.00001, velocity])
        self.mean = transition @ self.mean
        self.covariance = transition @ self.covariance @ transition.T + np.diag(elapsed * deviations ** 2)

    def observe(self, measurement):
        height = max(self.mean[3], 1e-6)
        position = height * _POSITION_NOISE
        noise = np.diag(np.square([position, position, 0.1, position]))
        cross = self.covariance[:, :4]
        gain = np.linalg.solve(self.covariance[:4, :4] + noise, cross.T).T
        self.mean += gain @ (measurement - self.mean[:4])
        self.covariance -= gain @ cross.T
        self.covariance = (self.covariance + self.covariance.T) * 0.5

    def box(self):
        height = max(self.mean[3], 1e-6)
        width = max(self.mean[2], 1e-6) * height
        half = np.array([width, height]) * 0.5
        return np.concatenate((self.mean[:2] - half, self.mean[:2] + half))


@dataclass
class _Tracklet:
    identity: int
    category: int
    started: int
    last_seen: int
    confirmed: bool
    motion: _Motion


def _associate(tracks, indices, boxes, categories, confidence, minimum):
    """Match one stage, pricing an unmatched pair at the similarity cutoff."""
    if not tracks or not len(indices):
        return [], tracks, indices
    candidates = boxes[indices]
    candidate_classes = categories[indices]
    similarity = np.array([
        np.where(candidate_classes == track.category, box_iou(track.motion.box(), candidates), -np.inf)
        for track in tracks
    ])
    if confidence is not None:
        # Multiplication on eligible cells preserves -inf for different classes at zero confidence.
        eligible = np.isfinite(similarity)
        similarity[eligible] *= np.broadcast_to(confidence[indices], similarity.shape)[eligible]
    profit = similarity - minimum
    pairs = assign(profit, 0.0)
    used_tracks = {row for row, _ in pairs}
    used_detections = {col for _, col in pairs}
    return (
        [(tracks[row], indices[col]) for row, col in pairs],
        [track for row, track in enumerate(tracks) if row not in used_tracks],
        np.array([index for col, index in enumerate(indices) if col not in used_detections], dtype=int),
    )


class ByteTracker:
    """Associate objects without learned weights. IDs are aligned to the input detections."""

    def __init__(self, high_threshold=0.35, low_threshold=0.10, track_buffer=30):
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.track_buffer = operator.index(track_buffer)
        if not 0 <= self.low_threshold <= self.high_threshold <= 1:
            raise ValueError("ByteTrack thresholds must satisfy 0 <= low <= high <= 1")
        if not 0 <= self.track_buffer <= 10_000:
            raise ValueError("ByteTrack buffer must be between 0 and 10000 frames")
        self.reset()

    def reset(self):
        """Start a new sequence, including a new ID namespace."""
        self._number = 0
        self._next_id = 1
        self._tracks: list[_Tracklet] = []

    def update(self, image, detections, frame_number=None) -> list[int | None]:
        """Accept xyxy detections and return None until a track is confirmed.

        The image is accepted for the common tracker interface. A confidence
        below the high threshold can extend a track seen on the previous frame.
        """
        previous = self._number
        number = previous + 1 if frame_number is None else operator.index(frame_number)
        if number <= previous:
            raise ValueError("Tracking frame numbers must be positive and strictly increasing")
        detections = list(detections)
        if any(getattr(detection, "is_cls", False) for detection in detections):
            raise ValueError("Object tracking requires detections with object boxes")
        boxes = np.asarray([detection.box for detection in detections], dtype=float)
        if not detections:
            boxes = boxes.reshape(0, 4)
        if boxes.shape != (len(detections), 4) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError("Tracking cannot use nonfinite or empty detection boxes")
        categories = np.array([operator.index(detection.cls) for detection in detections], dtype=int)
        # A labeled ground-truth box supplies an exact observation in metrics-only evaluation.
        confidence = np.array([getattr(detection, "conf", 1.0) for detection in detections], dtype=float)
        if not np.all(np.isfinite(confidence) & (confidence >= 0) & (confidence <= 1)):
            raise ValueError("Detection confidence must be a finite value between 0 and 1")
        measured = _measurements(boxes)
        high = np.flatnonzero(confidence >= self.high_threshold)
        low = np.flatnonzero((confidence > self.low_threshold) & (confidence < self.high_threshold))

        elapsed = number - previous
        live, tentative = [], []
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4) * elapsed
        for track in self._tracks:
            missing = number - track.last_seen - 1
            if track.confirmed and missing <= self.track_buffer:
                track.motion.predict(transition, elapsed, missing > 0)
                live.append(track)
            elif not track.confirmed and missing == 0:
                tentative.append(track)

        first, unmatched, high = _associate(live, high, boxes, categories, confidence, _HIGH_MATCH_SIMILARITY)
        available = [track for track in unmatched if track.last_seen == number - 1]
        second, _, _ = _associate(available, low, boxes, categories, None, _LOW_MATCH_IOU)
        confirmed, _, high = _associate(tentative, high, boxes, categories, confidence, _CONFIRM_MATCH_SIMILARITY)

        updated = {}
        for track, index in first + second + confirmed:
            track.motion.observe(measured[index])
            track.last_seen = number
            track.confirmed = True
            updated[index] = track
        for index in high:
            track = _Tracklet(self._next_id, int(categories[index]), number, number, previous == 0,
                              _Motion.start(measured[index]))
            self._next_id += 1
            updated[index] = track

        lost = [track for track in unmatched if track.last_seen < number]
        duplicates = self._duplicates(updated.values(), lost)
        self._tracks = [track for track in (*updated.values(), *lost) if track.identity not in duplicates]
        self._number = number
        ids = [None] * len(detections)
        for index, track in updated.items():
            if track.confirmed and track.identity not in duplicates:
                ids[index] = track.identity
        return ids

    @staticmethod
    def _duplicates(active, lost):
        if not lost:
            return set()
        duplicates = set()
        lost_boxes = np.array([track.motion.box() for track in lost])
        lost_classes = np.array([track.category for track in lost])
        for tracked in active:
            for index in np.flatnonzero((lost_classes == tracked.category)
                                        & (box_iou(tracked.motion.box(), lost_boxes) > 0.85)):
                other = lost[index]
                chosen = other if tracked.last_seen - tracked.started > other.last_seen - other.started else tracked
                duplicates.add(chosen.identity)
        return duplicates
