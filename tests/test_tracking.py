"""Association trainer and online tracking. Run with python tests/test_tracking.py."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlide.autolabel import Detection
from mlide.tracking import AssociationTrainer, OnlineTracker, TrackingCancelled, TrackingModel, assign


def sample(number, reverse=False, categories=(0, 0), shift=0):
    image = np.full((72, 128, 3), 25, dtype=np.uint8)
    centers = (20 + 3 * number + shift, 108 - 3 * number + shift)
    detections = []
    for x, y, color, category in zip(centers, (22, 42), ((0, 0, 240), (240, 0, 0)), categories):
        x1, y1, x2, y2 = x - 8, y - 8, x + 8, y + 8
        image[y1:y2, x1:x2] = color
        detections.append(Detection(category, 0.9, (x1, y1, x2, y2)))
    return image, detections[::-1] if reverse else detections


def train(callback=None, max_samples=200_000):
    trainer = AssociationTrainer(max_gap=3, max_samples=max_samples, seed=7)
    for shift in (-4, 0, 4):
        trainer.start_sequence()
        for number in (1, 2, 4, 5, 6, 8, 9):
            image, detections = sample(number, shift=shift)
            trainer.add_frame(image, detections, [42, 84], frame_number=number)
    return trainer, trainer.fit(epochs=70, progress=callback)


def test_assignment():
    assert assign([[0.90, 0.80], [0.80, 0.00]], 0.50) == [(0, 1), (1, 0)]
    assert assign([[np.nan, 0.40, 0.90], [0.80, -np.inf, 0.80], [0.50, 0.1, 0.15], [0.0, 0.0, 0.0]], .5) == [
        (0, 2), (1, 0)
    ]
    assert assign(np.empty((0, 5)), 0.5) == []
    assert assign(np.empty((5, 0)), 0.5) == []
    assert assign([[0.99, 0.41], [0.40, -np.inf]], 0.4) == [(0, 0)]


def test_fit_and_roundtrip():
    losses = []
    trainer, model = train(lambda epoch, total, loss: losses.append((epoch, total, loss)), max_samples=24)
    assert trainer.sample_counts == (12, 12)
    assert losses[0][0:2] == (1, 70) and losses[-1][0:2] == (70, 70)
    assert losses[-1][2] < losses[0][2] * 0.25
    _, duplicate = train(max_samples=24)
    np.testing.assert_array_equal(model.weights, duplicate.weights)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "трекер.json"
        model.save(file)
        loaded = TrackingModel.load(file)
        np.testing.assert_array_equal(model.weights, loaded.weights)
        assert loaded.max_gap == 3 and loaded.threshold == model.threshold
        payload = json.loads(file.read_text(encoding="utf-8"))
        payload["scale"][0] = 0
        file.write_text(json.dumps(payload), encoding="utf-8")
        try:
            TrackingModel.load(file)
        except ValueError as error:
            assert "scales must be positive" in str(error)
        else:
            raise AssertionError("Invalid scale was loaded")


def test_tracking_retains_ids_and_expires_tracks():
    _, model = train()
    tracker = OnlineTracker(model)
    assert tracker.update(*sample(1), frame_number=1) == [1, 2]
    assert tracker.update(*sample(2, reverse=True), frame_number=2) == [2, 1]
    image, _ = sample(3)
    assert tracker.update(image, [], frame_number=3) == []
    assert tracker.update(*sample(4, reverse=True), frame_number=4) == [2, 1]
    assert tracker.update(*sample(5, categories=(4, 0)), frame_number=5) == [3, 2]
    assert tracker.update(*sample(9), frame_number=9) == [4, 5]
    tracker.reset()
    assert tracker.update(*sample(1), frame_number=1) == [1, 2]


def test_training_with_dense_labels_handles_detection_gaps():
    def crossing(frame):
        image = np.zeros((50, 500, 3), dtype=np.uint8)
        detections = [
            Detection(0, 0.9, (x - 10, 15, x + 10, 35))
            for x in (100 + 10 * frame, 400 - 10 * frame)
        ]
        return image, detections

    trainer = AssociationTrainer(max_gap=15, seed=42)
    for frame in range(1, 12):
        trainer.add_frame(*crossing(frame), [25, 30], frame_number=frame)
    assert trainer.sample_counts[0] > 20  # 20 adjacent pairs plus real pairs at greater frame distances
    tracker = OnlineTracker(trainer.fit())
    for frame in (8, 9, 20):
        assert tracker.update(*crossing(frame), frame_number=frame) == [1, 2]


def test_sequence_boundaries_and_errors():
    trainer = AssociationTrainer()
    for number in (1, 2):
        trainer.start_sequence()
        image, detections = sample(number)
        trainer.add_frame(image, detections, [1, 2], frame_number=number)
    assert trainer.sample_counts == (0, 0)
    try:
        trainer.fit()
    except ValueError as error:
        assert "No matching ID pairs" in str(error)
    else:
        raise AssertionError("Training accepted no matching pairs")

    image, detections = sample(3)
    trainer.add_frame(image, detections[:1], [1], frame_number=3)
    trainer.start_sequence()
    for number in (1, 2, 3):
        image, detections = sample(number)
        trainer.add_frame(image, detections[:1], [1])
    assert trainer.sample_counts[0] > 0

    trainer = AssociationTrainer()
    trainer.add_frame(*sample(1), [1, 2])
    try:
        trainer.fit(cancel=lambda: True)
    except TrackingCancelled:
        pass
    else:
        raise AssertionError("Training did not cancel")

    for number in (1, 2):
        image, detections = sample(number)
        if number == 1:
            trainer.start_sequence()
        trainer.add_frame(image, detections[:1], [1])
    try:
        trainer.fit()
    except ValueError as error:
        assert "No negative pairs" in str(error)
    else:
        raise AssertionError("Training accepted no negative pairs")


if __name__ == "__main__":
    test_assignment()
    test_fit_and_roundtrip()
    test_tracking_retains_ids_and_expires_tracks()
    test_training_with_dense_labels_handles_detection_gaps()
    test_sequence_boundaries_and_errors()
    print("tracking engine OK")
