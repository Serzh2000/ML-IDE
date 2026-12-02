"""Exercise both tracker selections through live-video playback and MP4 export."""
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from mlide.autolabel import Detection
from mlide.model import Project
from mlide.tracking import FEATURES, TrackingModel
from mlide.ui import live_test


class _Detector:
    task = "detect"
    names = ["person"]

    def __init__(self):
        self.frame = 0

    def predict(self, _image, _confidence, _iou):
        self.frame += 1
        x = self.frame + 4
        return [Detection(0, 0.96, (x, 7, x + 12, 31)), Detection(0, 0.92, (39, 9, 54, 35))]


def _write_video(path, frames, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened()
    try:
        for frame in range(frames):
            writer.write(np.full((48, 64, 3), 30 + frame, dtype=np.uint8))
    finally:
        writer.release()


def _verify_engine(app, root, engine, detector, source, model, number_of_frames, fps):
    options = {"tracking_path": str(model)} if engine == "mlide" else {"tracker_engine": engine}
    dialog = live_test.LiveTestDialog(Project(), detector_path=str(detector), **options)
    try:
        dialog._scanned = True  # Video-file playback does not need a camera scan.
        dialog.show()
        app.processEvents()
        assert dialog.tracker_engine.currentData() == engine
        if engine == "mlide":
            assert dialog.track_model.isEnabled() and dialog.track_model.isVisible()
            assert Path(dialog.track_model.text()).resolve() == model.resolve()
            dialog.tracker_engine.setCurrentIndex(dialog.tracker_engine.findData("bytetrack"))
            assert not dialog.track_model.isVisible()
            dialog.tracker_engine.setCurrentIndex(dialog.tracker_engine.findData("mlide"))
            assert dialog.track_model.isVisible() and Path(dialog.track_model.text()).resolve() == model.resolve()
        else:
            assert not dialog.track_model.isVisible()
            assert not dialog.track_model.text()

        destination = root / f"{engine}.mp4"
        dialog._add_source("Source video", str(source))
        dialog.output.setText(str(destination))
        ids_by_frame = []
        draw = live_test.draw_dets

        def capture(image, detections, names, ids=None, trails=None):
            ids_by_frame.append(tuple(ids) if ids is not None else None)
            return draw(image, detections, names, ids, trails)

        with patch.object(live_test.autolabel, "load_model", return_value=_Detector()), \
                patch.object(live_test, "draw_dets", side_effect=capture):
            dialog._start()
            assert dialog.runner is not None
            assert not dialog.tracker_engine.isEnabled()
            deadline = time.monotonic() + 10
            while dialog.runner is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.005)
            assert dialog.runner is None, "video playback did not reach end of file"
            assert dialog.tracker_engine.isEnabled()

        assert len(ids_by_frame) == number_of_frames
        tail = ids_by_frame[-3:]
        assert tail[0] is not None and None not in tail[0] and len(set(tail[0])) == 2, ids_by_frame
        assert all(ids == tail[0] for ids in tail), ids_by_frame
        assert destination.is_file(), dialog.stats.text()
        with live_test.video._open_capture(destination) as reader:
            assert round(reader.get(cv2.CAP_PROP_FPS)) == fps
            assert round(reader.get(cv2.CAP_PROP_FRAME_COUNT)) == number_of_frames
            ok, frame = reader.read()
            assert ok and frame.max() > 100, "tracking overlay was not saved"
    finally:
        if dialog.runner is not None:
            dialog.runner.stop()
            dialog.runner.wait(10000)
            app.processEvents()
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_tracking_engines_live():
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        source = root / "clip.avi"
        detector = root / "detector.onnx"
        detector.touch()  # Inference is the only substituted component of playback.
        model = root / "tracker.json"
        features = len(FEATURES)
        TrackingModel(np.zeros(features), np.ones(features), np.zeros(features), 2.0).save(model)
        frames, fps = 8, 24
        _write_video(source, frames, fps)
        for engine in ("mlide", "bytetrack"):
            _verify_engine(app, root, engine, detector, source, model, frames, fps)


if __name__ == "__main__":
    test_tracking_engines_live()
    print("both tracking engines live OK")
