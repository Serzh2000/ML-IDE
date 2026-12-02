"""Tracking metrics regressions. Run: python tests/test_tracking_metrics.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlide.autolabel import Detection
from mlide.tracking_data import TrackLabel
from mlide.tracking_metrics import TrackingMetrics, TrackingScorer


BOX = (0, 0, 10, 10)
OVERLAP = (1, 0, 11, 10)
FAR = (20, 20, 30, 30)


def _label(track_id=1, box=BOX, cls=2):
    return TrackLabel(track_id, cls, box)


def _detection(box=BOX, cls=2):
    return Detection(cls=cls, conf=0.9, box=box)


class TrackingMetricsTests(unittest.TestCase):
    def test_perfect_and_id_scope_across_sequences(self):
        first = TrackingScorer()
        first.add_frame([_label()], [_detection()], [17])
        first.add_frame([_label(box=OVERLAP)], [_detection(OVERLAP)], [17])
        second = TrackingScorer()
        second.add_frame([_label()], [_detection()], [21])
        combined = TrackingMetrics.combine([first.result(), second.result()])
        self.assertEqual(combined, TrackingMetrics(frames=3, ground_truth=3, predictions=3,
                                                   matches=3, id_true_positives=3))
        self.assertEqual((combined.mota, combined.idf1), (1.0, 1.0))

    def test_switch_counts_after_gap(self):
        scorer = TrackingScorer()
        scorer.add_frame([_label()], [_detection()], [17])
        scorer.add_frame([], [], [])
        scorer.add_frame([_label()], [_detection()], [21])
        stats = scorer.result()
        self.assertEqual(stats.id_switches, 1)
        self.assertEqual(stats.id_true_positives, 1)
        self.assertEqual((stats.mota, stats.idf1), (0.5, 0.5))

    def test_previous_frame_match_takes_precedence_over_larger_iou(self):
        scorer = TrackingScorer()
        scorer.add_frame([_label()], [_detection(), _detection(OVERLAP)], [17, 21])
        scorer.add_frame([_label()], [_detection(OVERLAP), _detection()], [17, 21])
        stats = scorer.result()
        self.assertEqual(stats.id_switches, 0)
        self.assertEqual(stats.matches, 2)
        self.assertEqual(stats.false_positives, 2)

    def test_idf1_uses_all_eligible_pairs_not_only_clear_matches(self):
        scorer = TrackingScorer()
        scorer.add_frame([_label()], [_detection(), _detection(OVERLAP)], [17, 21])
        scorer.add_frame([_label()], [_detection()], [21])
        stats = scorer.result()
        self.assertEqual(stats.id_switches, 1)
        self.assertEqual(stats.id_true_positives, 2)
        self.assertEqual(stats.id_false_positives, 1)
        self.assertEqual(stats.id_false_negatives, 0)
        self.assertEqual(stats.idf1, 0.8)

    def test_false_positives_and_misses(self):
        scorer = TrackingScorer()
        scorer.add_frame([_label()], [_detection(cls=3), _detection(FAR)], [17, 21])
        scorer.add_frame([_label()], [_detection()], [None])
        stats = scorer.result()
        self.assertEqual(stats.matches, 0)
        self.assertEqual(stats.false_positives, 2)
        self.assertEqual(stats.false_negatives, 2)
        self.assertEqual((stats.mota, stats.idf1), (-1.0, 0.0))

    def test_undefined_metrics_and_invalid_ids(self):
        scorer = TrackingScorer()
        self.assertEqual((scorer.result().mota, scorer.result().idf1), (None, None))
        scorer.add_frame([], [_detection()], [17])
        self.assertEqual((scorer.result().mota, scorer.result().idf1), (None, 0.0))
        with self.assertRaisesRegex(ValueError, "числом ID"):
            scorer.add_frame([], [_detection()], [])
        with self.assertRaisesRegex(ValueError, "уникальными"):
            scorer.add_frame([_label(), _label()], [], [])
        with self.assertRaisesRegex(ValueError, "уникальными"):
            scorer.add_frame([], [_detection(), _detection()], [17, 17])
        self.assertEqual(scorer.result().frames, 1)


if __name__ == "__main__":
    unittest.main()
