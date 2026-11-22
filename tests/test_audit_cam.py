"""Аудит: autolabel (letterbox не квадрат, fp16, метаданные, маска), imgio (атомарная запись), video (маркер, длина), AutoWorker."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlide import autolabel, imgio, video  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="mlide_cam_"))

# 1. letterbox в неквадратный вход
img = np.zeros((480, 1280, 3), np.uint8)
lb, r, left, top = autolabel._letterbox(img, (384, 640))
assert lb.shape == (384, 640, 3), lb.shape
assert abs(r - 0.5) < 1e-9 and left == 0 and top == (384 - 240) // 2, (r, left, top)
lb2, r2, l2, t2 = autolabel._letterbox(img, 640)           # старый вызов числом
assert lb2.shape == (640, 640, 3)
cc = autolabel._center_crop_resize(np.zeros((300, 600, 3), np.uint8), (224, 224))
assert cc.shape == (224, 224, 3)
assert autolabel._round32(100) == 128 and autolabel._round32(640) == 640

# 15/1. маска: прототипы из одного «пятна» внутри рамки, неквадратный вход 384x640, картинка 480x1280
sh, sw = 384, 640
protos = -np.ones((1, 96, 160), np.float32) * 10
protos[0, 40:60, 60:100] = 10                              # в координатах входа: x 240..400, y 160..240
coef = np.array([1.0], np.float32)
box_lb = (230, 150, 410, 250)
poly = autolabel.OnnxYolo._mask_poly(coef, protos, box_lb, (left, top, r), (1280, 480), sh, sw)
assert poly, "маска не найдена"
xs, ys = [p[0] for p in poly], [p[1] for p in poly]
# вход x 240..400 -> исходный x 480..800; вход y 160..240 -> (160-72)/0.5=176 .. 336
assert abs(min(xs) - 480) < 8 and abs(max(xs) - 800) < 8, (min(xs), max(xs))
assert abs(min(ys) - 176) < 8 and abs(max(ys) - 336) < 8, (min(ys), max(ys))

# 18. imwrite
p = tmp / "a.jpg"
imgio.imwrite(p, np.full((20, 20, 3), 128, np.uint8))
assert p.exists() and not list(tmp.glob("*.tmp"))
try:
    imgio.imwrite(tmp / "a.xyz", np.zeros((4, 4, 3), np.uint8))
    raise SystemExit("ожидался IOError")
except IOError:
    pass
assert not (tmp / "a.xyz").exists() and not list(tmp.glob("*.tmp"))

# 6/13/2/14. ONNX: метаданные без сессии, fp16 вход/выход, внешняя классификация
import onnx  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402

inp = helper.make_tensor_value_info("images", TensorProto.FLOAT16, [1, 3, 384, 640])
out = helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 3])
nodes = [helper.make_node("GlobalAveragePool", ["images"], ["g"]), helper.make_node("Flatten", ["g"], ["output"])]
m = helper.make_model(helper.make_graph(nodes, "g", [inp], [out]), opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 8
for k, v in (("task", "classify"), ("names", "{0: 'a', 1: 'b', 2: 'c'}")):
    e = m.metadata_props.add()
    e.key, e.value = k, v
mp = tmp / "cls.onnx"
onnx.save(m, str(mp))
assert autolabel.model_names(mp) == ["a", "b", "c"], autolabel.model_names(mp)
assert autolabel.onnx_metadata(mp)["task"] == "classify"
mod = autolabel.OnnxYolo(str(mp))
assert mod.fp16 and mod.size == (384, 640) and mod._cls_pre
bgr = np.zeros((300, 500, 3), np.uint8)
bgr[:, :, 2] = 255                                          # красный -> канал 0 (после swapRB) = 0, канал 2 = 1
d = mod.predict(bgr, 0.01)
assert d and d[0].is_cls and d[0].name in ("a", "b", "c")

# динамический вход округляется до 32
inp2 = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, "h", "w"])
out2 = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])
m2 = helper.make_model(helper.make_graph(nodes, "g2", [inp2], [out2]), opset_imports=[helper.make_opsetid("", 13)])
m2.ir_version = 8
onnx.save(m2, str(tmp / "dyn.onnx"))
assert autolabel.OnnxYolo(str(tmp / "dyn.onnx"), 600).size == (608, 608)

# 12/17. video: marker и протяжённость
vp = tmp / "clip.avi"
vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
for i in range(30):
    vw.write(np.full((48, 64, 3), i * 8, np.uint8))
vw.release()
inf = {}
files = video.extract_frames(vp, tmp / "o1", every_n=1, info=inf)
assert len(files) == 30 and inf["fps_assumed"] is False, (len(files), inf)
# перенос проекта: тот же ролик из другой папки -> тот же префикс (без дублей)
sub = tmp.parent / "moved_root" / tmp.name           # перенос всей папки проекта: имя папки с видео то же, путь другой
sub.mkdir(parents=True, exist_ok=True)
vp2 = sub / "clip.avi"
vp2.write_bytes(vp.read_bytes())
files2 = video.extract_frames(vp2, tmp / "o1", every_n=1)
assert {f.name for f in files2} == {f.name for f in files}, "префикс изменился после переноса"
# другой ролик с тем же именем - другой префикс
vp3 = sub / "other" / "clip.avi"
vp3.parent.mkdir()
vw = cv2.VideoWriter(str(vp3), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
for i in range(5):
    vw.write(np.zeros((48, 64, 3), np.uint8))
vw.release()
files3 = video.extract_frames(vp3, tmp / "o1", every_n=1)
assert files3 and files3[0].name.split("_")[0:1] == ["clip"] and files3[0].name not in {f.name for f in files}
assert video.video_info(vp)["frames"] == 30

# 4. resolve_weights: отмена не виснет (без ultralytics и без .onnx рядом) - только проверка класса исключения
assert issubclass(autolabel.Cancelled, RuntimeError)

# 5. AutoWorker: результаты применяются в GUI-потоке, done не включает прерванное
from PySide6.QtWidgets import QApplication  # noqa: E402
app = QApplication.instance() or QApplication([])
from mlide.ui.dialogs import AutoWorker  # noqa: E402
from mlide.model import Annotation, Project  # noqa: E402


class FakeModel:
    names = ["a"]

    def predict(self, img, conf, iou):
        return [autolabel.Detection(0, 0.9, (1, 1, 5, 5), None, "a")]


class Ent:
    def __init__(self, path):
        self.path, self.anns, self.tag = path, [Annotation(0, "box", [[0, 0], [1, 1]], suggested=True)], None


imgs = []
for i in range(11):
    q = tmp / f"i{i}.jpg"
    imgio.imwrite(q, np.zeros((20, 20, 3), np.uint8))
    imgs.append(q)
ents = [Ent(str(q)) for q in imgs] + [Ent(str(tmp / "missing.jpg"))]
proj = Project()
proj.add_class("a")
orig = autolabel.load_model
autolabel.load_model = lambda *a, **k: FakeModel()
try:
    w = AutoWorker(proj, ents, "x.onnx", 0.25, 0.45, 640, [], False, True)
    res = []
    w.done.connect(lambda a, b: res.append((a, b)))
    w.start()
    w.wait()
    assert res == [(11, 11)], res
    assert w.skipped == 1 and w.last_error
    assert all(len(e.anns) == 1 and not e.anns[0].suggested is False for e in ents[:11])
    assert proj.dirty
finally:
    autolabel.load_model = orig

print("ALL OK")
