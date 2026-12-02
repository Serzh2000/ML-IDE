"""Exercise the tracking menu, background training, saved model, and detector evaluation."""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ML_IDE_NO_TOUR"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from mlide import imgio, tracking_workflow
from mlide.autolabel import Detection
from mlide.tracking import TrackingModel
from mlide.ui.main_window import MainWindow


def _write_sequence(root, name, offset):
    image_dir = root / name / "img1"
    labels = root / name / "gt" / "gt.txt"
    image_dir.mkdir(parents=True)
    labels.parent.mkdir()
    rows = []
    for frame in range(1, 13):
        image = np.zeros((96, 128, 3), dtype=np.uint8)
        for tid, x, y, color in [(1, 10 + frame + offset, 10, (0, 0, 255)),
                                 (2, 95 - frame, 56, (0, 255, 0))]:
            image[y:y + 16, x:x + 16] = color
            rows.append(f"{frame},{tid},{x+1},{y+1},16,16,1,1,1")
        imgio.imwrite(image_dir / f"{frame:06}.png", image)
    labels.write_text("\n".join(rows), encoding="utf-8")


class _TestDetector:
    def predict(self, image, conf, iou):
        results = [Detection(0, 0.9, (0, 0, 0, 0))]
        for channel in (1, 2):
            rows, cols = np.nonzero(image[:, :, channel])
            results.append(Detection(0, 0.9, (min(cols), min(rows), max(cols) + 1, max(rows) + 1)))
        results.append(Detection(8, 0.9, (100, 5, 120, 25)))
        return results


class TrackingWorkflowTest(unittest.TestCase):
    def _wait(self, dialog):
        if not dialog.running:
            return
        loop = QEventLoop()
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        dialog.worker.finished.connect(loop.quit)
        timeout.start(30_000)
        loop.exec()
        if dialog.running:
            dialog.stop(wait=True)
            self.fail("tracking worker timed out")

    def test_train_saved_artifact_and_second_evaluation(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            os.environ["MLIDE_SETTINGS_FILE"] = str(root / "settings.ini")
            _write_sequence(root, "first", 0)
            _write_sequence(root, "second", 4)
            tracker = root / "трекер.json"
            window = MainWindow()
            window.a_track_train.trigger()
            dialog = window.tracking_dlg
            dialog.dataset.setText(str(root))
            dialog.model.setText(str(tracker))
            dialog.start_button.click()
            self.assertTrue(dialog.running)
            self._wait(dialog)
            self.assertTrue(tracker.is_file(), dialog.status.text())
            self.assertTrue(dialog.live_button.isEnabled())
            self.assertEqual(dialog.table.rowCount(), 2)
            self.assertEqual(dialog.table.item(0, 1).text(), "100.0%")
            self.assertEqual(dialog.table.item(0, 2).text(), "100.0%")

            self.assertEqual(TrackingModel.load(tracker).max_gap, 15)
            detector = root / "detector.onnx"
            detector.touch()
            dialog.mode.setCurrentIndex(1)
            dialog.dataset.setText(str(root / "second"))
            dialog.detector.setText(str(detector))
            dialog.mapping.setText("1:0")
            with patch.object(tracking_workflow, "load_model", return_value=_TestDetector()):
                dialog.start_button.click()
                self._wait(dialog)
            self.assertIn("YOLO", dialog.details.text())
            self.assertEqual(dialog.table.rowCount(), 2)
            self.assertEqual(dialog.table.item(0, 1).text(), "100.0%")
            self.assertEqual(dialog.table.item(0, 2).text(), "100.0%")
            self.assertEqual(dialog.table.item(0, 5).text(), "0")
            self.assertEqual(dialog.table.item(0, 6).text(), "24")
            window.close()
            app.processEvents()

    def test_invalid_class_mapping_and_classifier(self):
        for text in ("1:0,1:2", "1:0,2:0", "-1:2", "1", "1:2,"):
            with self.subTest(mapping=text), self.assertRaises(ValueError):
                tracking_workflow.parse_class_map(text)
        with self.assertRaises(ValueError):
            tracking_workflow.check_tracking_detector(SimpleNamespace(model=SimpleNamespace(task="classify")))


if __name__ == "__main__":
    unittest.main()
