"""Регрессии аудита холста/классов/дублей. Запуск: python -X utf8 tests/test_audit_canvas.py"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MLIDE_SETTINGS_FILE", os.path.join(tempfile.gettempdir(), "mlide_test_settings.ini"))
os.environ.setdefault("ML_IDE_NO_TOUR", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mlide import dedupe, imgio, sam
from mlide.classtools import remap_classes
from mlide.model import Annotation, Project
from mlide.ui.main_window import MainWindow
from mlide.ui.style import apply_dark

app = QApplication([])
apply_dark(app)


def pt(cv, x, y):
    q = cv.to_view(x, y)
    return QPoint(round(q.x()), round(q.y()))


def drag(cv, a, b, steps=6, mods=Qt.NoModifier):
    QTest.mousePress(cv, Qt.LeftButton, mods, a)
    for i in range(1, steps + 1):
        QTest.mouseMove(cv, QPoint(a.x() + (b.x() - a.x()) * i // steps, a.y() + (b.y() - a.y()) * i // steps))
        app.processEvents()
    QTest.mouseRelease(cv, Qt.LeftButton, mods, b)
    app.processEvents()


def inside(a, W, H):
    return all(-1e-6 <= x <= W + 1e-6 and -1e-6 <= y <= H + 1e-6 for x, y in a.pts + [k[:2] for k in (a.kps or []) if k[2] > 0])


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mlide_audit_"))
    for i in range(2):
        imgio.imwrite(tmp / f"img_{i}.png", np.full((300, 400, 3), 60, np.uint8))
    pr = Project("a")
    pr.add_class("cat")
    pr.add_class("dog")
    pr.add_images(sorted(tmp.glob("*.png")))
    pr.save(tmp / "p.mlide.json")
    w = MainWindow()
    w.resize(1300, 800)
    w.show()
    w._open_path(str(tmp / "p.mlide.json"))
    app.processEvents()
    cv, e = w.canvas, w.entry
    W, H = cv.image.width(), cv.image.height()

    # 1. полигон из 3 вершин двойным щелчком не теряет вершину
    w.set_tool("poly")
    for p in ((50, 50), (150, 60)):
        QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, pt(cv, *p))
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, pt(cv, 100, 150))
    QTest.mouseDClick(cv, Qt.LeftButton, Qt.NoModifier, pt(cv, 100, 150))
    polys = [a for a in e.anns if a.kind == "poly"]
    assert polys and len(polys[-1].pts) >= 3, "3-вершинный полигон потерян"

    # коллинеарный полигон отвергается
    n0 = len(e.anns)
    for p in ((10, 250), (60, 250), (110, 250)):
        QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, pt(cv, *p))
    QTest.keyClick(cv, Qt.Key_Return)
    assert len(e.anns) == n0, "полигон нулевой площади создан"

    # 2. стрелки не выводят объект за кадр; автоповтор = один шаг undo
    e.anns.clear()
    box = Annotation(0, "box", [[1, 1], [41, 41]])
    e.anns.append(box)
    w.on_changed()
    w.set_tool("select")
    cv.select(box.id)
    for _ in range(5):
        QTest.keyClick(cv, Qt.Key_Left)
    assert box.bbox()[0] >= -1e-9, "стрелка вывела рамку за кадр"
    # 3. разворот угла: якорь не прыгает
    drag(cv, pt(cv, *box.bbox()[2:]), pt(cv, 150, 150))
    ox = box.bbox()
    x1, y1 = ox[0], ox[1]
    drag(cv, pt(cv, ox[2], ox[3]), pt(cv, x1 - 20 if x1 > 25 else 0, y1 - 20 if y1 > 25 else 0))
    nb = box.bbox()
    assert nb[2] >= nb[0] and nb[3] >= nb[1]
    assert abs(nb[2] - x1) < 1.5 and abs(nb[3] - y1) < 1.5, f"якорь сместился: {nb} vs {(x1, y1)}"

    # 4. changed не шлётся на каждое движение
    cnt = []
    cv.changed.connect(lambda: cnt.append(1))
    cv.select(box.id)
    b = box.bbox()
    drag(cv, pt(cv, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2), pt(cv, 200, 200), steps=12)
    assert len(cnt) == 1, f"changed послан {len(cnt)} раз"
    assert w.project.dirty

    # 2b. obb: поворот и угол не выходят за границы
    e.anns.clear()
    ob = Annotation(0, "obb", [[2, 2], [102, 2], [102, 32], [2, 32]])
    e.anns.append(ob)
    cv.select(ob.id)
    for _ in range(10):
        QTest.keyClick(cv, Qt.Key_BracketRight, Qt.ShiftModifier)
        assert inside(ob, W, H), "obb вышел за кадр при повороте"
    ob.pts = [[300, 100], [390, 100], [390, 130], [300, 130]]
    drag(cv, pt(cv, 390, 130), pt(cv, 700, 600))
    assert inside(ob, W, H), "obb вышел за кадр при растяжении угла"

    # pose: сдвиг учитывает ключевые точки
    pose = Annotation(0, "pose", [[100, 100], [150, 150]], kps=[[160, 100, 2], [0, 0, 0]])
    e.anns.append(pose)
    cv.select(pose.id)
    for _ in range(300):
        QTest.keyClick(cv, Qt.Key_Right)
    assert inside(pose, W, H), "ключевая точка вышла за кадр"

    # obb-превью: ширина урезана границами кадра
    from PySide6.QtCore import QPointF
    cs = cv._obb_corners(QPointF(10, 10), QPointF(100, 10), QPointF(50, 5000))
    assert all(0 <= x <= W and 0 <= y <= H for x, y in cs), cs

    # 8. remap с «осиротевшим» классом не падает
    p2 = Project("r")
    for n in "abc":
        p2.add_class(n)
    p2.add_images(sorted(tmp.glob("*.png")))
    p2.images[0].anns = [Annotation(0, "box", [[0, 0], [5, 5]]), Annotation(7, "box", [[0, 0], [5, 5]])]
    rep = remap_classes(p2, {0: None})
    assert rep["orphans"] == 1 and len(p2.classes) == 2 and p2.images[0].anns[0].cls == 6

    # 9/10. source_key и отмена
    d1, d2 = tmp / "x" / "v", tmp / "y" / "v"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    for d in (d1, d2):
        imgio.imwrite(d / "clip_001.png", np.random.RandomState(len(str(d))).randint(0, 255, (60, 60, 3), np.uint8))
    g = dedupe.build_groups([str(d1 / "clip_001.png"), str(d2 / "clip_001.png")], use_hash=False)
    assert len(set(g.values())) == 2, "одноимённые папки слились"
    g = dedupe.build_groups([str(d1 / "clip_001.png"), str(d2 / "clip_001.png")], progress=lambda a, b: False)
    assert g.cancelled
    try:
        dedupe.find_near_duplicates([str(d1 / "clip_001.png"), str(d2 / "clip_001.png")], progress=lambda a, b: False, raise_on_cancel=True)
        raise AssertionError("нет Cancelled")
    except dedupe.Cancelled:
        pass

    # sam: полигон согласован с mask_to_box
    m = np.zeros((50, 60), np.uint8)
    m[10:30, 5:40] = 255
    poly = sam.mask_to_polygon(m, min_area_frac=0)
    xs = [p[0] for p in poly]
    bx = sam.mask_to_box(m)
    assert abs(max(xs) - bx[2]) <= 0.51 and abs(min(xs) - bx[0]) <= 0.51

    # 13. copy_prev: obb при разных пропорциях пропускается, нулевые размеры не падают
    w.load_image(0)
    w.entry.anns[:] = [Annotation(0, "obb", [[10, 10], [50, 10], [50, 30], [10, 30]]), Annotation(0, "box", [[1, 1], [5, 5]])]
    w.load_image(1)
    w.project.images[1].w, w.project.images[1].h = 200, 300
    w.project.images[1].anns.clear()
    w.copy_prev()
    assert [a.kind for a in w.entry.anns] == ["box"], (w.idx, [a.kind for a in w.entry.anns], [a.kind for a in w.project.images[0].anns])

    # undo: ограничение памяти
    for _ in range(300):
        w.push_undo()
    assert len(w.undo_stack[w.entry.path]) <= 100

    print("ALL OK")


if __name__ == "__main__":
    main()
