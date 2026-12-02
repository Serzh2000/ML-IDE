"""Project model evaluation for each supported task. Run: python tests/test_dataset_eval.py"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from mlide import dataset_eval
from mlide.autolabel import Detection
from mlide.model import Annotation, ImageEntry, Project
from mlide.ui import review_dialog


def score(task, annotations, predictions, *, tag=None, mapping=None):
    actual = dataset_eval.annotations_for_task(annotations, task)
    return dataset_eval.evaluate_frame(task, actual, tag, predictions, mapping=mapping, num_classes=2)


def box(poly):
    a = np.asarray(poly)
    return (*a.min(axis=0), *a.max(axis=0))


class EvaluationTests(unittest.TestCase):
    def test_detection_counts_unmatched_predictions_and_ignores_suggestions(self):
        annotations = [Annotation(0, "box", [[0, 0], [20, 20]]),
                       Annotation(1, "box", [[2, 2], [4, 4]]),
                       Annotation(0, "box", [[60, 60], [65, 65]], suggested=True)]
        detections = [Detection(0, 0.9, (0, 0, 20, 20)), Detection(0, 0.9, (2, 2, 4, 4)),
                      Detection(6, 0.9, (60, 60, 65, 65))]
        counts = score("detect", annotations, detections)
        self.assertEqual((counts.matches, counts.false_positives, counts.false_negatives), (1, 1, 1))
        self.assertEqual(counts.overlap_sum, 1)

    def test_segmentation_counts_overlap_of_masks_instead_of_boxes(self):
        target = [[0, 0], [0, 20], [20, 0]]
        opposite = [[20, 20], [0, 20], [20, 0]]
        annotation = Annotation(0, "poly", target)
        self.assertEqual(score("segment", [annotation], [Detection(0, 0.9, box(opposite), opposite)]).matches, 0)
        counts = score("segment", [annotation], [Detection(0, 0.9, box(target), target)])
        self.assertEqual((counts.matches, counts.overlap_sum), (1, 1.0))

    def test_obb_uses_rotated_geometry(self):
        target = cv2.boxPoints(((15, 15), (24, 2), 45)).tolist()
        crossed = cv2.boxPoints(((15, 15), (24, 2), -45)).tolist()
        annotation = Annotation(0, "obb", target)
        crossed_detection = Detection(0, 0.9, box(crossed), crossed, obb=True)
        self.assertEqual(score("detect", [annotation], [crossed_detection]).matches, 1)
        self.assertEqual(score("obb", [annotation], [crossed_detection]).matches, 0)
        counts = score("obb", [annotation], [Detection(0, 0.9, box(target), target, obb=True)])
        self.assertEqual(counts.matches, 1)
        self.assertAlmostEqual(counts.overlap_sum, 1, places=5)

    def test_pose_pck_only_uses_labeled_points_in_matches(self):
        target = Annotation(0, "pose", [[0, 0], [10, 20]], kps=[[2, 2, 2], [5, 5, 1], [6, 6, 0]])
        detection = Detection(0, 0.9, (0, 0, 10, 20), kps=[[6, 2, 2], [10, 5, 2], [6, 6, 2]])
        counts = score("pose", [target], [detection])
        self.assertEqual((counts.matches, counts.correct_keypoints, counts.keypoints), (1, 1, 2))
        self.assertEqual(score("pose", [target], []).keypoints, 0)

    def test_class_mapping_preserves_top_prediction(self):
        mapping = dataset_eval.class_mapping({0: "DOG", 1: "CAT", 2: "other"}, ["cat", "dog"])
        cat = Detection(1, 0.9, (0, 0, 1, 1), is_cls=True)
        other = Detection(2, 0.99, (0, 0, 1, 1), is_cls=True)
        self.assertEqual(score("classify", [], [cat], tag=0, mapping=mapping).matches, 1)
        self.assertEqual(score("classify", [], [cat, other], tag=0, mapping=mapping).matches, 0)
        self.assertIsNone(dataset_eval.class_mapping(["0", "1"], ["cat", "dog"]))
        self.assertEqual(dataset_eval.class_mapping(["CAT", "cat", "Cat"], ["CAT", "cat"]), {0: 0, 1: 1})
        with self.assertRaises(ValueError):
            dataset_eval.class_mapping(["person"], ["cat", "dog"])
        with self.assertRaises(ValueError):
            dataset_eval.check_model_task(SimpleNamespace(model=SimpleNamespace(task="obb")), "segment")

    def test_review_worker_reuses_model_loader_and_reports_skipped_frames(self):
        app = QApplication.instance() or QApplication([])
        project = Project()
        project.add_class("cat")
        accepted = Annotation(0, "box", [[0, 0], [10, 10]])
        suggested = Annotation(0, "box", [[0, 0], [10, 10]], suggested=True)
        project.images = [ImageEntry("labeled.jpg", 10, 10, [accepted, suggested]),
                          ImageEntry("empty.jpg", 10, 10, [suggested], reviewed=True),
                          ImageEntry("missing.jpg", 10, 10, [accepted]),
                          ImageEntry("suggested.jpg", 10, 10, [suggested])]
        worker = review_dialog._Worker(project, "fake.onnx", 2, 0.35, task="detect", iou=0.5)
        self.assertEqual([path for path, _, _ in worker.todo], ["labeled.jpg", "empty.jpg", "missing.jpg"])
        evaluated, failures, rows = [], [], []
        worker.evaluation.connect(lambda *args: evaluated.append(args))
        worker.failed.connect(failures.append)
        worker.row.connect(lambda *args: rows.append(args))
        detector = SimpleNamespace(task="detect", names={0: "cat"},
                                   predict=lambda *args: [Detection(0, 0.9, (0, 0, 10, 10))])
        with patch.object(review_dialog.autolabel, "load_model", return_value=detector) as loader, \
                patch.object(review_dialog.imgio, "imread", side_effect=[np.zeros((10, 10, 3)),
                                                                         np.zeros((10, 10, 3)), OSError()]):
            worker.run()
        app.processEvents()
        loader.assert_called_once()
        self.assertFalse(failures)
        counts, skipped = evaluated[0]
        self.assertEqual((counts.images, counts.matches, counts.false_positives, skipped), (2, 1, 1, 1))
        self.assertEqual(rows[0][0], "empty.jpg")


if __name__ == "__main__":
    unittest.main()
