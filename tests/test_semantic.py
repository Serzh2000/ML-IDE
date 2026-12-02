"""Semantic segmentation labels and evaluation. Run: python tests/test_semantic.py"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PySide6.QtWidgets import QApplication

from mlide import semantic
from mlide.model import Annotation, ImageEntry, Project
from mlide.ui import review_dialog


class SemanticTests(unittest.TestCase):
    def test_explicit_background_and_overlap(self):
        names = ["Фон", "leaf", "flower"]
        plant = Annotation(1, "poly", [[1, 1], [6, 1], [6, 6], [1, 6]])
        tip = Annotation(2, "poly", [[4, 4], [8, 4], [8, 8], [4, 8]])
        box = Annotation(2, "box", [[0, 0], [1, 1]])
        mask = semantic.rasterize_regions((plant, tip, box), 10, 9, names)
        self.assertEqual(semantic.semantic_names(names), names)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, (9, 10))
        self.assertEqual((mask[0, 0], mask[2, 2], mask[5, 5], mask[7, 7]), (0, 1, 2, 2))

    def test_implicit_background_class_and_binary_model_names(self):
        names = ["leaf", "flower"]
        self.assertEqual(semantic.semantic_names(names), [*names, "background"])
        self.assertEqual(np.unique(semantic.rasterize_regions([], 5, 7, names)).tolist(), [2])
        self.assertEqual(semantic.mask_model_names({0: "leaf"}), ["background", "leaf"])
        self.assertEqual(semantic.mask_model_names({0: "leaf", 1: "Фон"}), {0: "leaf", 1: "background"})
        with self.assertRaises(ValueError):
            semantic.semantic_names(["фон"])
        with self.assertRaises(ValueError):
            semantic.semantic_names([str(i) for i in range(255)])

    def test_global_mask_metrics_ignore_void_and_count_unknown_predictions(self):
        counts = semantic.SemanticMetrics(["leaf", "flower", "background"])
        target = np.array([[0, 0, 1, 1, 255, 2]], dtype=np.uint8)
        predicted = np.array([[5, 0, 0, 1, 1, 99]], dtype=np.uint8)
        accuracy = counts.add(target, predicted, {5: 0, 0: 1, 1: 1})
        self.assertEqual((counts.images, counts.pixels, accuracy, counts.pixel_accuracy), (1, 5, 0.6, 0.6))
        self.assertEqual(counts.per_class_iou, (1 / 2, 2 / 3, 0.0))
        self.assertAlmostEqual(counts.miou, (1 / 2 + 2 / 3) / 3)
        self.assertIsNone(counts.add(np.array([[255]]), np.array([[0]])))
        with self.assertRaises(ValueError):
            counts.add(np.array([[9]]), np.array([[0]]))
        self.assertEqual(counts.images, 2)

    def test_project_evaluation_uses_semantic_prediction_and_class_names(self):
        app = QApplication.instance() or QApplication([])
        project = Project()
        project.add_class("leaf")
        project.add_class("flower")
        actual = Annotation(0, "poly", [[1, 1], [1, 5], [5, 5], [5, 1]])
        ignored_suggestion = Annotation(1, "poly", [[0, 0], [0, 8], [8, 8], [8, 0]], suggested=True)
        project.images = [ImageEntry("image.png", 9, 9, [actual, ignored_suggestion])]
        expected = semantic.rasterize_regions([actual], 9, 9, project.class_names())
        remapped = np.array([1, 0, 2], dtype=np.uint8)[expected]
        model = SimpleNamespace(task="semantic", names={0: "flower", 1: "leaf", 2: "background"},
                                predict_mask=lambda _: remapped)
        worker = review_dialog._Worker(project, "semantic.onnx", 2, 0.35, task="semantic")
        reports, errors = [], []
        worker.evaluation.connect(lambda *args: reports.append(args))
        worker.failed.connect(errors.append)
        with patch.object(review_dialog.autolabel, "load_model", return_value=model), \
                patch.object(review_dialog.imgio, "imread", return_value=np.zeros((9, 9, 3), dtype=np.uint8)):
            worker.run()
        app.processEvents()
        self.assertFalse(errors)
        score, skipped = reports[0]
        self.assertEqual((score.pixel_accuracy, score.miou, skipped), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
