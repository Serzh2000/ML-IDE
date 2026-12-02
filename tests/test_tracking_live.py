"""Verify rewind, missing camera frames and legacy detection in the live test."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from mlide.autolabel import Detection
from mlide.tracking import FEATURES, TrackingModel
from mlide.ui import live_test


class _Capture:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.rewinds = 0

    def get(self, _):
        return 0

    def set(self, prop, value):
        assert prop == live_test.cv2.CAP_PROP_POS_FRAMES and value == 0
        self.rewinds += 1
        return True

    def read(self):
        frame = next(self.frames)
        return (frame is not None, frame)


class _Detector:
    def predict(self, frame, conf, iou):
        box_x = int(frame[0, 0, 0]) + 3
        return [Detection(0, 0.9, (box_x, 10, box_x + 10, 20))]


def _play(src, frames, path):
    results = []
    cap = _Capture([None if f is None else np.full((32, 32, 3), f, np.uint8) for f in frames])
    runner = live_test._Runner("test.onnx", src, 0.25, 0.45, 640, ["item"], path)
    runner.msleep = lambda _: None

    def draw(image, detections, names, ids=None, trails=None):
        results.append((ids, {tid: tuple(trail) for tid, trail in (trails or {}).items()}))
        return image

    def displayed(*args):
        runner.ack()
        if len(results) == 3:
            runner.stop()

    errors = []
    runner.frame.connect(displayed)
    runner.ended.connect(errors.append)
    with patch.object(live_test.autolabel, "load_model", return_value=_Detector()), \
            patch.object(live_test, "open_source", return_value=cap), patch.object(live_test, "draw_dets", side_effect=draw):
        runner.run()
    assert errors == [""], errors
    return results, cap.rewinds


def test_tracking_playback():
    model = TrackingModel(np.zeros(len(FEATURES)), np.ones(len(FEATURES)), np.zeros(len(FEATURES)), 1.0, max_gap=1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "трекер.json"
        model.save(path)
        video, rewinds = _play("example.mp4", [0, 1, None, 0], str(path))
        assert rewinds == 1
        assert [ids for ids, _ in video] == [[1], [1], [1]]
        assert [len(trails[1]) for _, trails in video] == [1, 2, 1]

        camera, rewinds = _play("0", [0, None, 1, 2], str(path))
        assert rewinds == 0
        assert [ids for ids, _ in camera] == [[1], [2], [2]]

    legacy, _ = _play("example.mp4", [0, 1, 2], "")
    assert legacy == [(None, {})] * 3


def test_annotated_video_export():
    cv2 = live_test.cv2
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "source.avi"
        destination = root / "результат"
        destination.mkdir()
        destination /= "выход.mp4"
        source_writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 17, (64, 48))
        assert source_writer.isOpened()
        try:
            for value in (0, 1, 2):
                source_writer.write(np.full((48, 64, 3), value, np.uint8))
        finally:
            source_writer.release()

        def export(cancel=False):
            exported = []
            errors = []
            runner = live_test._Runner("test.onnx", str(source), 0.25, 0.45, 640, ["item"], output_path=str(destination))

            def displayed(*args):
                runner.ack()
                if cancel:
                    runner.stop()

            runner.frame.connect(displayed)
            runner.ended.connect(errors.append)
            runner.exported.connect(exported.append)
            with patch.object(live_test.autolabel, "load_model", return_value=_Detector()):
                runner.run()
            return exported, errors

        destination.write_bytes(b"existing")
        assert export(cancel=True) == ([], [""])
        assert destination.read_bytes() == b"existing"
        assert not list(destination.parent.glob(".mlide-video-*"))

        assert export() == ([str(destination)], [""])
        assert not list(destination.parent.glob(".mlide-video-*"))
        with live_test.video._open_capture(destination) as reader:
            assert reader.get(cv2.CAP_PROP_FPS) == 17
            assert reader.get(cv2.CAP_PROP_FRAME_COUNT) == 3
            ok, frame = reader.read()
            assert ok and frame[10:20, :15].max() > 100, "The overlay was not saved"


if __name__ == "__main__":
    test_tracking_playback()
    test_annotated_video_export()
    print("live tracking OK")
