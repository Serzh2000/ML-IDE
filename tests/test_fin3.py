"""Leftovers: min window width, AVIF/HEIC reading, Darknet ASCII names, COCO 1-based ids. Run: python -X utf8 tests/test_fin3.py"""
from __future__ import annotations

import json
import os
import tempfile as _tf

os.environ.setdefault("MLIDE_SETTINGS_FILE", os.path.join(_tf.mkdtemp(prefix="mlide_set_"), "s.ini"))   # не трогать реальные настройки
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mlide import imgio  # noqa: E402
from mlide.formats import ExportOptions, _ascii_name, export_dataset  # noqa: E402
from mlide.importers import import_coco  # noqa: E402
from mlide.model import Annotation, Project  # noqa: E402
from test_formats import build_project, opts  # noqa: E402


def test_min_width():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mlide.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    app.processEvents()
    mw = w.minimumSizeHint().width()
    assert mw <= 900, mw
    w.resize(mw, 600)
    app.processEvents()
    w.close()


def test_avif_and_exif():
    from PIL import features
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        arr = np.zeros((40, 80, 3), np.uint8)
        arr[:, :, 0] = 200
        if features.check("avif"):
            p = td / "картинка.avif"
            Image.fromarray(arr).save(p)
            assert ".avif" in imgio.IMAGE_EXTS and imgio.is_image(p)
            img = imgio.imread(p)
            assert img.shape[:2] == (40, 80) and img[0, 0, 2] > 150 and img[0, 0, 0] < 60     # BGR: красный в канале 2
            assert imgio.size_of(p) == (80, 40)
        # EXIF-поворот в PNG: Pillow-путь не нужен, но size_of/imread должны согласоваться
        p = td / "r.jpg"
        im = Image.fromarray(arr)
        ex = im.getexif()
        ex[274] = 6
        im.save(p, exif=ex)
        assert imgio.size_of(p) == imgio.imread(p).shape[1::-1]
        # без pillow_heif .heic не объявляется читаемым
        try:
            import pillow_heif  # noqa: F401
        except Exception:
            assert ".heic" not in imgio.IMAGE_EXTS
        assert "*.jpg" in imgio.dialog_filter()


def test_ascii_name():
    assert _ascii_name("Кошка Мурка.JPG") == "Koshka_Murka.jpg"
    assert _ascii_name("a.png") == "a.png"
    assert _ascii_name("日本.png").endswith(".png") and _ascii_name("日本.png").isascii()


def test_darknet_ascii_unique():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        from test_formats import make_image
        pr = Project("t")
        pr.add_class("a")
        paths = []
        for i, nm in enumerate(("Фото кошки.png", "Фото_кошки.png", "ФОТО кошки.png", "ok.png")):
            q = td / f"d{i}" / nm
            make_image(q, 100, 80, i)
            paths.append(q)
        pr.add_images(paths)
        for e in pr.images:
            e.anns.append(Annotation(0, "box", [[5, 5], [50, 50]]))
        out = td / "dk"
        msg = export_dataset(pr, opts(out, "darknet", train=1.0, val=0.0))
        files = sorted(p.name for p in (out / "data" / "obj").iterdir())
        assert all(f.isascii() for f in files), files
        assert len([f for f in files if f.endswith(".png")]) == 4 and len(set(f.lower() for f in files)) == len(files)
        for line in (out / "train.txt").read_text().splitlines():
            assert line.isascii() and line.startswith("data/obj/") and (out / line).exists(), line
        assert "Darknet" in msg


def test_coco_one_based_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pr = build_project(td / "src", n=4)
        out = td / "c"
        export_dataset(pr, opts(out, "coco", train=1.0, val=0.0))
        d = json.loads((out / "annotations" / "instances_train.json").read_text())
        assert [c["id"] for c in d["categories"]] == [1, 2, 3]
        assert min(a["category_id"] for a in d["annotations"]) >= 1
        for zero_based in (False, True):                                  # и новый, и старый (0-based) файл
            dd = json.loads(json.dumps(d))
            if zero_based:
                for c in dd["categories"]:
                    c["id"] -= 1
                for a in dd["annotations"]:
                    a["category_id"] -= 1
            jp = td / f"z{int(zero_based)}.json"
            jp.write_text(json.dumps(dd), encoding="utf-8")
            pr2 = Project("r")
            import_coco(pr2, jp, images_dir=out / "train")
            assert pr2.class_names() == pr.class_names()
            src = {e.name: e for e in pr.images}
            for e2 in pr2.images:
                assert [a.cls for a in e2.anns] == [a.cls for a in src[e2.name].anns]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    print("ALL OK")
