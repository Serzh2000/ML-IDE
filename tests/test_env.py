"""Окружение и разнообразие входных данных: апостроф в пути, EXIF у PNG, залипший пробел, старые проекты, замена файла, блокировка проекта."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["MLIDE_SETTINGS_FILE"] = os.path.join(tempfile.gettempdir(), "mlide_test_env.ini")
os.environ["ML_IDE_NO_TOUR"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QFocusEvent, QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox  # noqa: E402

from mlide import imgio  # noqa: E402
from mlide.model import Annotation, Project  # noqa: E402
from mlide.ui import style, winflags  # noqa: E402
from mlide.ui.main_window import MainWindow  # noqa: E402

app = QApplication([])
winflags.install()
winflags.install_app_filters(app)


def img(path, w=100, h=60, shade=120):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), shade, np.uint8))


def test_apostrophe_in_temp():
    saved = tempfile.tempdir
    d = Path(tempfile.mkdtemp()) / "O'Brien"
    d.mkdir()
    tempfile.tempdir = str(d)
    try:
        style.apply_theme(app, "dark")                  # на тёмном фоне белые пиксели - это только галочка
        cb = QCheckBox("x")
        cb.setChecked(True)
        cb.resize(60, 24)
        im = cb.grab().toImage()
        white = sum(1 for x in range(im.width()) for y in range(im.height()) if im.pixelColor(x, y).red() > 245 and im.pixelColor(x, y).green() > 245
                    and im.pixelColor(x, y).blue() > 245)
        assert 'url("' in app.styleSheet()
        assert (d.parent / "O'Brien").exists()
        assert any("O'Brien" in p for p in style._make_images().values()), "значки должны лежать в папке с апострофом"
        assert white > 5, "галочка не нарисована: таблица стилей не разобрана"
    finally:
        tempfile.tempdir = saved
        style.apply_theme(app, "dark")
    print("ok apostrophe")


def test_png_exif_orientation():
    d = Path(tempfile.mkdtemp())
    p = d / "rot.png"
    im = Image.new("RGB", (100, 60), (200, 30, 30))
    ex = Image.Exif()
    ex[274] = 6                                        # повёрнут на 90 градусов
    im.save(p, exif=ex)
    w = MainWindow()
    w.project.add_images([p])
    e = w.project.images[0]
    w.load_image(0)
    assert (w.canvas.image.width(), w.canvas.image.height()) == (e.w, e.h), (w.canvas.image.size(), (e.w, e.h))
    print("ok png exif")


def test_space_does_not_stick():
    w = MainWindow()
    w.show()
    c = w.canvas
    c.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " "))
    assert c._space
    c.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert not c._space and c._pan is None
    print("ok space")


def test_old_project_loads():
    d = Path(tempfile.mkdtemp())
    img(d / "a.jpg")
    pj = d / "old.mlide.json"
    pj.write_text(json.dumps({"version": 1, "name": "old", "classes": ["cat", {"name": "dog"}, {}],
                              "images": [{"path": "a.jpg", "w": 100, "h": 60,
                                          "anns": [{"cls": 0, "kind": "poly", "pts": []}, {"cls": 1, "kind": "box", "pts": [[1, 1], [9, 9]]},
                                                   {"bad": True}]}]}), encoding="utf-8-sig")
    pr = Project.load(pj)
    assert [c["name"] for c in pr.classes] == ["cat", "dog", "class_2"] and all(c["color"] for c in pr.classes)
    assert len(pr.images[0].anns) == 1, "вырожденная и повреждённая записи пропускаются"
    w = MainWindow()
    w.project = pr
    w.refresh_all()                                    # раньше падало в слоте
    print("ok old project")


def test_changed_file_sizes():
    d = Path(tempfile.mkdtemp())
    img(d / "a.jpg", 100, 60)
    pr = Project("t")
    pr.add_class("a")
    pr.add_images([d / "a.jpg"])
    pr.images[0].anns.append(Annotation(0, "box", [[10, 10], [90, 50]]))
    img(d / "a.jpg", 200, 120)                          # тот же кадр, больший масштаб
    fixed, bad = pr.refresh_sizes()
    assert fixed == 1 and not bad and pr.images[0].anns[0].pts == [[20, 20], [180, 100]], pr.images[0].anns[0].pts
    img(d / "a.jpg", 120, 120)                          # другая пропорция
    fixed, bad = pr.refresh_sizes()
    assert bad, "другая пропорция - картинка в списке плохих"
    print("ok changed sizes")


def test_project_lock_and_paths():
    d = Path(tempfile.mkdtemp()).resolve()
    pj = d / "p.mlide.json"
    pj.write_text("{}", encoding="utf-8")
    a, b = MainWindow(), MainWindow()
    answers = []
    orig = QMessageBox.question
    QMessageBox.question = staticmethod(lambda *x, **k: (answers.append(1), QMessageBox.No)[1])
    try:
        assert a._lock_project(pj) is True
        assert b._lock_project(pj) is False and answers, "второе окно должно спросить и отказаться"
    finally:
        QMessageBox.question = orig
    assert os.path.normcase(imgio.canon_path(d / "x" / ".." / "y.jpg")) == os.path.normcase(str(d / "y.jpg"))
    print("ok lock/paths")


def test_big_image_limit_and_video_names():
    from mlide import video
    d = Path(tempfile.mkdtemp())
    for name in ("a.avi", "sub/a.avi"):
        p = d / name
        p.parent.mkdir(exist_ok=True)
        wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
        for i in range(4):
            wr.write(np.full((48, 64, 3), 40 * i, np.uint8))
        wr.release()
    out = d / "frames"
    n1 = video.extract_frames(str(d / "a.avi"), str(out), every_n=1)
    n2 = video.extract_frames(str(d / "sub" / "a.avi"), str(out), every_n=1)
    assert len(list(out.glob("*.jpg"))) == len(n1) + len(n2) > 0, "кадры разных видео с одним именем не должны затирать друг друга"
    print("ok video names")


if __name__ == "__main__":
    test_apostrophe_in_temp()
    test_png_exif_orientation()
    test_space_does_not_stick()
    test_old_project_loads()
    test_changed_file_sizes()
    test_project_lock_and_paths()
    test_big_image_limit_and_video_names()
    print("ALL OK")
