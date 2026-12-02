"""Verify the bundled ByteTrack tracker. Run with python tests/test_bytetrack.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlide.autolabel import Detection
from mlide.bytetrack import ByteTracker
from mlide.tracking_data import TrackLabel


def box(x, conf=0.9, cls=0):
    return Detection(cls, conf, (x, 0, x + 20, 40))


def test_two_stage_matching_keeps_input_order():
    tracker = ByteTracker()
    assert tracker.update(None, [box(0), box(60), box(120, 0.25)]) == [1, 2, None]
    assert tracker.update(None, [box(62, 0.19), box(2), box(120, 0.24), box(3, 0.10)]) == [2, 1, None, None]
    assert tracker.update(None, [box(4), box(64)]) == [1, 2]


def test_confirmation_gap_and_confidence_boundaries():
    tracker = ByteTracker(track_buffer=1)
    assert tracker.update(None, [box(0, 0.35)], 1) == [1]
    assert tracker.update(None, [], 2) == []
    assert tracker.update(None, [box(0, 0.35)], 3) == [1]
    assert tracker.update(None, [box(0)], 6) == [None]  # sparse source jumps beyond the buffer
    assert tracker.update(None, [box(0)], 7) == [2]
    assert tracker.update(None, [], 8) == []
    assert tracker.update(None, [box(0, 0.3)], 9) == [None]  # weak boxes cannot reactivate a lost track

    tracker = ByteTracker(high_threshold=0.40, low_threshold=0.40)
    assert tracker.update(None, [box(0, 0.40)]) == [1]
    assert tracker.update(None, [box(0, 0.39)]) == [None]


def test_class_gating_labels_and_sequence_reset():
    tracker = ByteTracker()
    assert tracker.update(None, [TrackLabel(521, 0, (0, 0, 20, 40))]) == [1]
    assert tracker.update(None, [box(0, cls=1)]) == [None]
    assert tracker.update(None, [box(0, cls=1), box(0)]) == [2, 1]

    fresh = ByteTracker()
    assert fresh.update(None, [box(100)]) == [1]
    tracker.reset()
    assert tracker.update(None, [box(50)], 50) == [1]
    try:
        tracker.update(None, [], 50)
    except ValueError as error:
        assert "strictly increasing" in str(error)
    else:
        raise AssertionError("A duplicate frame number was accepted")


if __name__ == "__main__":
    test_two_stage_matching_keeps_input_order()
    test_confirmation_gap_and_confidence_boundaries()
    test_class_gating_labels_and_sequence_reset()
    print("ByteTrack OK")
