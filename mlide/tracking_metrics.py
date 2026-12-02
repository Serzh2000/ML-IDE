"""CLEAR MOTA and IDF1 over annotated bounding boxes and track identities."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

from .tracking import assign, box_iou
from .tracking_data import TrackLabel

if TYPE_CHECKING:
    from .autolabel import Detection


@dataclass(frozen=True)
class TrackingMetrics:
    frames: int = 0
    ground_truth: int = 0
    predictions: int = 0
    matches: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    id_switches: int = 0
    id_true_positives: int = 0
    id_false_positives: int = 0
    id_false_negatives: int = 0

    @property
    def mota(self) -> float | None:
        if not self.ground_truth:
            return None
        return 1 - (self.false_positives + self.false_negatives + self.id_switches) / self.ground_truth

    @property
    def idf1(self) -> float | None:
        total = 2 * self.id_true_positives + self.id_false_positives + self.id_false_negatives
        return 2 * self.id_true_positives / total if total else None

    @classmethod
    def combine(cls, metrics: Iterable[TrackingMetrics]) -> TrackingMetrics:
        """Aggregate sequence counts before evaluating ratios."""
        metrics = tuple(metrics)
        return cls(**{field.name: sum(getattr(result, field.name) for result in metrics)
                      for field in fields(cls)})


class TrackingScorer:
    """Evaluate one sequence. Call add_frame once for each available frame, in order."""

    def __init__(self, iou_threshold: float = 0.5):
        if not 0 < iou_threshold <= 1:
            raise ValueError("Порог IoU должен быть больше 0 и не больше 1")
        self.iou_threshold = iou_threshold
        self._prev: dict[int, int] = {}
        self._last: dict[int, int] = {}
        self._identity_pairs: Counter[tuple[int, int]] = Counter()
        self._frames = 0
        self._ground_truth = 0
        self._predictions = 0
        self._matches = 0
        self._switches = 0

    def add_frame(self, labels: Sequence[TrackLabel], detections: Sequence[Detection],
                  track_ids: Sequence[int | None]) -> None:
        """Evaluate class-matched tracks. A detection with ID None has no emitted track."""
        if len(detections) != len(track_ids):
            raise ValueError("Число предсказаний не совпадает с числом ID треков")
        gt_ids = [label.track_id for label in labels]
        tracks = [(track_id, detection) for track_id, detection in zip(track_ids, detections)
                  if track_id is not None]
        pred_ids = [track_id for track_id, _ in tracks]
        pred_index = {track_id: index for index, track_id in enumerate(pred_ids)}
        if len(set(gt_ids)) != len(gt_ids) or len(pred_index) != len(pred_ids):
            raise ValueError("ID треков должны быть уникальными внутри каждого кадра")

        scores = np.full((len(gt_ids), len(pred_ids)), -np.inf)
        if labels and tracks:
            boxes = np.asarray([detection.box for _, detection in tracks], dtype=float)
            classes = np.asarray([detection.cls for _, detection in tracks])
            for index, label in enumerate(labels):
                scores[index] = np.where(classes == label.cls, box_iou(np.asarray(label.box), boxes), -np.inf)

        eligible = scores >= self.iou_threshold
        # Identity metrics use every eligible co-occurrence, independently of CLEAR matches.
        for row, col in zip(*np.nonzero(eligible)):
            self._identity_pairs[gt_ids[row], pred_ids[col]] += 1

        continued = []
        for row, gt_id in enumerate(gt_ids):
            col = pred_index.get(self._prev.get(gt_id))
            if col is not None and eligible[row, col]:
                continued.append((row, col))
        held_rows = {row for row, _ in continued}
        held_cols = {col for _, col in continued}
        remaining_rows = [row for row in range(len(gt_ids)) if row not in held_rows]
        remaining_cols = [col for col in range(len(pred_ids)) if col not in held_cols]
        remaining = scores[np.ix_(remaining_rows, remaining_cols)]
        matched = continued + [(remaining_rows[row], remaining_cols[col])
                               for row, col in assign(remaining, self.iou_threshold)]

        self._prev = {gt_ids[row]: pred_ids[col] for row, col in matched}
        for gt_id, track_id in self._prev.items():
            if gt_id in self._last and self._last[gt_id] != track_id:
                self._switches += 1
        self._last.update(self._prev)
        self._frames += 1
        self._ground_truth += len(gt_ids)
        self._predictions += len(pred_ids)
        self._matches += len(matched)

    def result(self) -> TrackingMetrics:
        """Finalize global identity assignment for the frames scored so far."""
        gt_ids = sorted({gt_id for gt_id, _ in self._identity_pairs})
        pred_ids = sorted({track_id for _, track_id in self._identity_pairs})
        gt_index = {gt_id: index for index, gt_id in enumerate(gt_ids)}
        pred_index = {track_id: index for index, track_id in enumerate(pred_ids)}
        scores = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        for (gt_id, track_id), count in self._identity_pairs.items():
            scores[gt_index[gt_id], pred_index[track_id]] = count
        id_matches = sum(int(scores[row, col]) for row, col in assign(scores, 1))

        return TrackingMetrics(
            frames=self._frames,
            ground_truth=self._ground_truth,
            predictions=self._predictions,
            matches=self._matches,
            false_positives=self._predictions - self._matches,
            false_negatives=self._ground_truth - self._matches,
            id_switches=self._switches,
            id_true_positives=id_matches,
            id_false_positives=self._predictions - id_matches,
            id_false_negatives=self._ground_truth - id_matches,
        )
