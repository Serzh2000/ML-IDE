"""Тесты: мульти-контурный SAM, рамка позы, классификация в проверке разметки, SAM-воркер."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from mlide import sam
from mlide.model import Annotation, ImageEntry
from mlide.ui.canvas import Canvas
from mlide.ui import review_dialog as rd

# --- 1. mask_to_polygons
m = np.zeros((200, 200), np.uint8)
cv2.rectangle(m, (10, 10), (100, 100), 255, -1)      # большой
cv2.rectangle(m, (120, 120), (160, 160), 255, -1)    # 1600/8100 = 20% -> берём
cv2.rectangle(m, (180, 10), (185, 15), 255, -1)      # мелкий -> отбрасываем
polys = sam.mask_to_polygons(m)
assert len(polys) == 2, len(polys)
assert sam.mask_to_polygon(m) is not None
assert sam.mask_to_polygons(np.zeros((50, 50), np.uint8)) == []
m2 = np.zeros((300, 300), np.uint8)
for i in range(8):
    cv2.rectangle(m2, (i * 35, 10), (i * 35 + 20, 30), 255, -1)
assert len(sam.mask_to_polygons(m2)) == 5

# --- 2. canvas: принятие нескольких частей, рамка позы
from PySide6.QtGui import QImage
from PySide6.QtCore import QPointF
from mlide.model import Project

pr = Project()
pr.classes = [{"name": "a", "color": "#ff0000"}]
cv = Canvas(lambda: pr)
img = QImage(200, 200, QImage.Format_RGB32)
img.fill(0)
e = ImageEntry("x.png", 200, 200, [])
cv.set_image(img, e) if hasattr(cv, "set_image") else None
cv.entry, cv.image = e, img
cv.set_sam_preview(polys[0], polys[1:])
assert cv.accept_sam()
assert len(e.anns) == 2 and all(a.kind == "poly" for a in e.anns)

pose = Annotation(0, "pose", [[10, 10], [100, 100]], kps=[[20, 20, 2], [90, 90, 2], [0, 0, 0]])
e.anns.append(pose)
hints = []
cv.hint.connect(hints.append)
cv._move_handle(pose, 4, QPointF(50, 50), (10, 10, 100, 100))        # правый нижний угол внутрь точек: отказ
assert pose.pts == [[10, 10], [100, 100]] and hints
cv._move_handle(pose, 4, QPointF(150, 150), (10, 10, 100, 100))      # расширение допустимо
assert pose.pts == [[10, 10], [150, 150]]

# --- 3. проверка классификации
names = ["cat", "dog"]
D = lambda c, p: SimpleNamespace(cls=c, conf=p, box=(0, 0, 1, 1), is_cls=True)
s, iss, pr_name = rd.analyze_tag(0, [D(1, 0.9), D(0, 0.1)], names)
assert iss and "dog" in iss[0] and "cat" in iss[0] and pr_name == "dog" and s > 1
assert rd.analyze_tag(1, [D(1, 0.9)], names)[1] == []
assert rd.analyze_tag(0, [D(1, 0.3)], names)[1] == []
assert rd.analyze_tag(0, [], names)[1] == []
p2 = Project()
p2.classes = [{"name": "cat", "color": "#fff"}, {"name": "dog", "color": "#fff"}]
p2.images = [ImageEntry("t.png", 10, 10, [], False, 1), ImageEntry("u.png", 10, 10, [])]
w = rd._Worker(p2, "m.onnx", 0, 0.35)
assert w.todo == [("t.png", [], 1)], w.todo
assert len(rd._Worker(p2, "m.onnx", 1, 0.35).todo) == 1

# --- 4. SAM-воркер: ошибка уходит сигналом, а не исключением
wk = sam.SamWorker(None, "nonexistent.png", None, [(1, 1, 1)])
res = []
wk.failed.connect(res.append)
wk.start()
wk.wait(10000)
app.processEvents()
assert res, "failed signal expected"

print("ALL OK")
