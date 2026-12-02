"""Разбор выводов ONNX (детекция, сегментация, повёрнутые рамки, ключевые точки, классификация) совпадает с Ultralytics.

Регрессия: сегментационную модель раньше разбирали как детектор - на кадре получались сотни ложных «находок», картинка заливалась цветом.
Проверка экспорта требует ultralytics. Модели создаются из yaml без предобучения и проверяют раскладку выводов.
В CI синтетические тензоры проверяют декодирование независимо от ultralytics.
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlide import autolabel  # noqa: E402

try:
    from ultralytics import YOLO
except Exception:  # noqa
    YOLO = None

CASES = [("yolo11n.yaml", "detect"), ("yolo11n-seg.yaml", "segment"), ("yolo11n-pose.yaml", "pose"), ("yolo11n-obb.yaml", "obb"),
         ("yolo11n-cls.yaml", "classify")]
END_TO_END_CASES = [("yolo26n.yaml", "detect"), ("yolo26n-seg.yaml", "segment"),
                    ("yolo26n-pose.yaml", "pose"), ("yolo26n-obb.yaml", "obb")]


def check(cfg, task, work):
    os.chdir(work)
    m = YOLO(cfg)
    onnx = Path(m.export(format="onnx", imgsz=64, simplify=False, verbose=False))
    ref = YOLO(str(onnx), task=task)
    ours = autolabel.OnnxYolo(str(onnx), 64)
    assert ours.task == task, (ours.task, task)
    rng = np.random.default_rng(1)
    img = (rng.random((90, 120, 3)) * 255).astype(np.uint8)              # шум: случайная модель даёт много слабых «находок»
    r = ref.predict(img, conf=0.01, iou=0.45, imgsz=64, verbose=False)[0]
    d = ours.predict(img, 0.0 if task == "classify" else 0.01, 0.45)
    if task == "classify":
        assert d and d[0].cls == int(r.probs.top1), (d[:1], r.probs.top1)
        return
    if task == "obb":
        rb = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
        rc = r.obb.conf.cpu().numpy()
    else:
        rb = r.boxes.xyxy.cpu().numpy()
        rc = r.boxes.conf.cpu().numpy()
    top = np.argsort(-rc)[:3]
    assert len(d) > 0 or len(rc) == 0, "ours found nothing where Ultralytics did"
    ours_sorted = sorted(d, key=lambda x: -x.conf)[:3]
    for k, x in zip(top, ours_sorted):
        assert abs(x.conf - float(rc[k])) < 5e-3, (task, x.conf, rc[k])
        if task == "obb":
            c = np.array(x.poly)
            assert np.abs(np.sort(c, 0) - np.sort(rb[k], 0)).max() < 1.5, (task, c, rb[k])
        else:
            assert np.abs(np.array(x.box) - rb[k]).max() < 1.0, (task, x.box, rb[k])
    if task == "segment":
        assert all(x.poly is None or len(x.poly) >= 3 for x in d)            # у случайной модели маски пустые - важна форма
    if task == "pose":
        assert all(x.kps and len(x.kps) == 17 for x in d)
    # главное для регрессии: число находок разумное (не сотни, как у детектора, читающего чужие выводы)
    assert len(d) <= max(3 * len(rc), 20), (task, len(d), len(rc))


def check_end_to_end(cfg, task, work):
    os.chdir(work)
    net = YOLO(cfg)
    exported = net.export(format="onnx", imgsz=64, nms=False, max_det=8, simplify=False, verbose=False)
    model = autolabel.OnnxYolo(exported, 64)
    assert model.task == task and model.end2end is True
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (64, 64), swapRB=True)
    raw = model.sess.run(None, {model.input_name: blob})[0][0]
    detections = model.predict(img, conf=1e-6)
    rows = raw[raw[:, 4] >= 1e-6]
    assert len(detections) == len(rows) and len(rows) > 0
    for hit, row in zip(detections, rows):
        assert hit.cls == int(row[5]) and abs(hit.conf - row[4]) < 1e-7
        if task == "obb":
            x, y, w, h = map(float, row[:4])
            points = cv2.boxPoints(((x, y), (w, h), float(np.rad2deg(row[6]))))
            assert hit.obb and np.allclose(hit.poly, np.clip(points, 0, 64), atol=1e-5)
        else:
            assert np.allclose(hit.box, np.clip(row[:4], 0, 64), atol=1e-5)
        if task == "pose":
            raw_points = row[6:].reshape(17, 3)
            assert np.allclose(np.asarray(hit.kps)[:, :2], np.clip(raw_points[:, :2], 0, 64), atol=1e-5)


def check_end_to_end_geometry():
    """Controlled boxes and mask prototypes also cover two-class output ambiguity."""
    model = autolabel.OnnxYolo.__new__(autolabel.OnnxYolo)
    model.end2end = True
    model.nms_in_graph = False
    model.names = ["a", "b"]
    model.input_name = "image"
    model.kpt_shape = (2, 3)
    model.size = (64, 64)
    model._cls_pre = model.nhwc = model.fp16 = model.rtdetr = False
    img = np.zeros((32, 64, 3), dtype=np.uint8)
    first = [10, 20, 28, 36, 0.92, 1]
    second = [10, 20, 28, 36, 0.89, 1]
    low = [5, 20, 8, 36, 0.15, 0]

    def predict(task, rows, *extra, conf=0.5):
        model.task = task
        outputs = [np.array([rows], dtype=np.float32), *extra]
        model.sess = SimpleNamespace(run=lambda *_: outputs)
        return model.predict(img, conf=conf)

    hit1, hit2 = predict("detect", [first, second, low])
    assert hit1.box == hit2.box == (10, 4, 28, 20)
    assert hit1.name == hit2.name == "b"

    proto = np.ones((1, 2, 16, 16), dtype=np.float32)
    seg1, seg2 = predict("segment", [first + [1, 0], second + [-1, 0]], proto)
    assert seg1.box == (10, 4, 28, 20)
    assert {tuple(point) for point in seg1.poly} == {(10, 4), (27, 4), (27, 19), (10, 19)}
    assert seg2.poly is None

    pose, = predict("pose", [first + [14, 22, 0.9, 20, 31, 0.2]])
    assert pose.kps == [[14, 6, 2], [20, 15, 0]]

    angle = np.pi / 6
    rotated, = predict("obb", [[30, 32, 18, 12, 0.92, 1, angle]])
    corners = cv2.boxPoints(((30, 16), (18, 12), 30.0))
    assert rotated.obb and np.allclose(rotated.poly, corners, atol=1e-5)
    assert np.allclose(rotated.box, [*corners.min(axis=0), *corners.max(axis=0)], atol=1e-5)

    model.end2end = False
    model.nms_in_graph = True
    detected, = predict("segment", [first + [1, 0], [0] * 8], proto, conf=0)
    assert detected.box == seg1.box and detected.poly == seg1.poly

    model.nms_in_graph = False
    raw, = predict("segment", [[19, 28, 18, 16, 0.1, 0.92, 1, 0]], proto)
    assert raw.cls == seg1.cls and raw.box == seg1.box and raw.poly == seg1.poly

    model.names.append("c")
    without_metadata, = predict("segment", [first + [1, 0]], proto)
    assert without_metadata.box == seg1.box and without_metadata.poly == seg1.poly


def main():
    check_end_to_end_geometry()
    if YOLO is None:
        print("ultralytics не установлен: проверка экспорта пропущена")
        print("ALL OK")
        return
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as work:
        try:
            for cfg, task in CASES:
                check(cfg, task, work)
                print("ok", task)
            for cfg, task in END_TO_END_CASES:
                check_end_to_end(cfg, task, work)
                print("ok end-to-end", task)
        finally:
            os.chdir(cwd)
    print("ALL OK")


if __name__ == "__main__":
    main()
