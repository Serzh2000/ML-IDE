"""UX-аудит: кириллические горячие клавиши, цифры 10+, доступность, пустые состояния, геометрия окна, тур, окно клавиш."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
INI = os.path.join(tempfile.gettempdir(), "mlide_test_audit_ux.ini")
if os.path.exists(INI):
    os.remove(INI)
os.environ["MLIDE_SETTINGS_FILE"] = INI
os.environ["ML_IDE_NO_TOUR"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut  # noqa: E402,F401
from PySide6.QtWidgets import QApplication  # noqa: E402

from mlide.ui import style, winflags  # noqa: E402
from mlide.ui.main_window import MainWindow, with_cyr  # noqa: E402
from mlide.ui.welcome import WelcomePage  # noqa: E402

app = QApplication([])
winflags.install()


def lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_cyrillic_shortcuts():
    assert [k.toString() for k in with_cyr("Y")] == ["Y", "Н"]
    assert [k.toString() for k in with_cyr("Ctrl+Shift+Z")][1] == "Ctrl+Shift+Я"
    assert len(with_cyr("PgUp")) == 1
    w = MainWindow()
    seen = {}
    for a in w.actions():
        for k in a.shortcuts():
            seen.setdefault(k.toString(), []).append(a.text())
    for sc in w.findChildren(QShortcut):
        seen.setdefault(sc.key().toString(), []).append("QShortcut")
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    assert not dup, dup
    for latin, cyr in (("Y", "Н"), ("R", "К"), ("A", "Ф"), ("D", "В"), ("F", "А"), ("V", "М"), ("W", "Ц"), ("P", "З"),
                       ("S", "Ы"), ("G", "П"), ("O", "Щ"), ("K", "Л"), ("T", "Е")):
        assert latin in seen and cyr in seen, (latin, cyr)
    print("ok cyrillic shortcuts")


def test_digits_10plus():
    w = MainWindow()
    for i in range(12):
        w.project.add_class(f"c{i}")
    w.refresh_classes()
    w.class_digit(1)                         # ждём вторую цифру
    assert w._digit == 1
    w.class_digit(2)
    assert w.cls_list.currentRow() == 11, w.cls_list.currentRow()
    w.class_digit(3)                         # 30 > 12 классов: сразу класс 3
    assert w.cls_list.currentRow() == 2
    w.class_digit(1)
    w._digit_commit()                        # таймер истёк: класс 1
    assert w.cls_list.currentRow() == 0
    assert "10" in w.cls_list.item(9).text() and "две цифры" in w.cls_list.toolTip()
    print("ok digits 10+")


def test_access_and_hints():
    w = MainWindow()
    w.show()
    assert w.img_list.accessibleName() and w.cls_list.accessibleName() and w.ann_list.accessibleName()
    names = [w.tools_bar.widgetForAction(a).accessibleName() for a in w.tools_bar.actions()]
    assert all(names), names
    assert w.toolbar.widgetForAction(w.a_prev).accessibleName()
    assert w.toolbar.widgetForAction(w.a_ref).accessibleName()
    assert w.cls_list.count() == 0 and any(h.view is w.cls_list and not h.isHidden() for h in w._hints)
    w.project.add_class("x")
    w.refresh_classes()
    assert all(h.isHidden() for h in w._hints if h.view is w.cls_list)
    # буквы в списках - не горячие клавиши окна
    ev = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_A, Qt.NoModifier, "a")
    ev.ignore()
    app.sendEvent(w.ann_list, ev)
    assert ev.isAccepted()
    ev2 = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_S, Qt.ControlModifier, "s")
    ev2.ignore()
    app.sendEvent(w.ann_list, ev2)
    assert not ev2.isAccepted()
    print("ok access and hints")


def test_welcome_cards_keyboard():
    wp = WelcomePage()
    got = []
    wp.importImages.connect(lambda: got.append("img"))
    from mlide.ui.welcome import _Card
    cards = [c for c in wp.findChildren(_Card) if c.objectName() == "wcard"]
    assert len(cards) == 4
    for c in cards:
        assert c.focusPolicy() == Qt.StrongFocus and c.accessibleName()
    app.sendEvent(cards[0], QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
    app.sendEvent(cards[0], QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " "))
    assert got == ["img", "img"], got
    print("ok welcome cards")


def test_style_focus_and_contrast():
    from mlide.ui.style import THEMES
    th = THEMES["light"]
    assert contrast(th["MUTED"], th["CANVAS"]) >= 4.5, contrast(th["MUTED"], th["CANVAS"])
    assert contrast(th["MUTED"], th["SURFACE_HI"]) >= 4.5
    style.apply_theme(app, "dark")
    css = app.styleSheet()
    for sel in ("QPushButton:focus", "QListView:focus", "QCheckBox:focus"):
        assert sel in css, sel
    print("ok style")


def test_geometry_roundtrip():
    w = MainWindow()
    w.resize(731, 517)
    w._save_window()
    w2 = MainWindow()
    assert w2.width() == 731 and w2.height() == 517, (w2.width(), w2.height())
    from mlide import settings
    settings.get().setValue("window/geometry", b"garbage")
    MainWindow()                              # битые данные не роняют окно
    print("ok geometry")


def test_shortcuts_dialog_and_tour():
    w = MainWindow()
    reg = w.shortcut_registry()
    assert ("Сохранить", "Ctrl+S") in reg and all(k.isascii() for _n, k in reg)
    w.show_help()
    d = w._unique["shortcuts"]
    assert d.table.rowCount() == len(reg)
    d.close()
    from mlide.ui.tour import TourOverlay
    w.show()
    t = TourOverlay(w, [(None, "a", "b"), (None, "c", "d")])
    assert "Esc" in t.step_lbl.text()
    t.next.setFocus()
    assert t.focusNextPrevChild(True)
    assert t.focusWidget() in (t.skip, t.back, t.next)
    t.finish()
    print("ok shortcuts dialog and tour")


if __name__ == "__main__":
    test_cyrillic_shortcuts()
    test_digits_10plus()
    test_access_and_hints()
    test_welcome_cards_keyboard()
    test_style_focus_and_contrast()
    test_geometry_roundtrip()
    test_shortcuts_dialog_and_tour()
    print("ALL OK")
