"""Финал 2: nvidia-smi и поиск результатов вне GUI-потока, цвета сравнения в светлой теме, размеры окон на 1366x768."""
import os
import tempfile as _tf

os.environ.setdefault("MLIDE_SETTINGS_FILE", os.path.join(_tf.mkdtemp(prefix="mlide_set_"), "s.ini"))   # не трогать реальные настройки
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from mlide.model import Project
from mlide.ui import compare_dialog, help_dialogs as H, learn, style, winflags


def _wait(cond, sec=8):
    t = time.time()
    while time.time() - t < sec and not cond():
        app.processEvents()
        time.sleep(0.01)
    return cond()


def test_gpu_not_in_gui_thread():
    H._GPU_CACHE = None
    calls = []
    import subprocess
    real = subprocess.run
    import threading
    main = threading.current_thread()

    def fake(*a, **k):
        calls.append(threading.current_thread() is main)
        assert k.get("timeout") == 5
        class R:
            stdout = "GeForce X, 551.1, 8192 MiB\nCUDA Version: 12.4"
        return R()
    H.subprocess.run = fake
    real_which = H.shutil.which
    H.shutil.which = lambda n: "nvidia-smi" if n == "nvidia-smi" else real_which(n)
    try:
        dlg = H.GpuHelpDialog(python="p")
        assert "Проверяю видеокарту" in dlg.view.toPlainText()          # заглушка, а не блокировка
        assert _wait(lambda: H.cached_gpu() is not None)
        assert _wait(lambda: "GeForce X" in dlg.view.toPlainText())
        assert calls and not any(calls), calls                           # все вызовы - не в главном потоке
        n = len(calls)
        H.detect_gpu()
        assert len(calls) == n                                           # кэш
    finally:
        H.subprocess.run = real
        H.shutil.which = real_which
        H._GPU_CACHE = None


def test_find_csv_and_poll_async():
    assert learn.find_latest_csv("") is None
    assert learn.find_latest_csv(r"Z:\no\such\dir") is None
    with tempfile.TemporaryDirectory() as d:
        assert learn.find_latest_csv(d) is None
        run = Path(d) / "runs" / "detect" / "train"
        run.mkdir(parents=True)
        (run / "results.csv").write_text("epoch\n1\n", encoding="utf-8")
        assert learn.find_latest_csv(d) == run / "results.csv"
        from mlide.ui.results import ResultsDialog
        p = Project()
        p.export["out_dir"] = d
        dlg = ResultsDialog(p)
        assert _wait(lambda: dlg.runs.count() == 1), dlg.runs.count()
        dlg.done(0)
        assert dlg._scan_th.cancelled


def test_compare_colors_light():
    old = style._current
    try:
        style._current = "light"
        assert all(style.chart_color(c) != c for c in compare_dialog.COLORS)
        style._current = "dark"
        assert all(style.chart_color(c) == c for c in compare_dialog.COLORS)
    finally:
        style._current = old


def test_dialog_min_sizes_1366x768():
    from mlide.ui.model_export import ModelExportDialog
    from mlide.ui.results import ResultsDialog
    avail = QRect(0, 0, 1366, 728)
    p = Project()
    for cls in (lambda: ResultsDialog(p), lambda: compare_dialog.CompareDialog(p), lambda: ModelExportDialog(p)):
        dlg = cls()
        winflags.fit_to_screen(dlg, avail)
        m = dlg.minimumSizeHint()
        assert m.width() <= 1366 and m.height() <= 700, (type(dlg).__name__, m)
        assert dlg.width() <= 1366 and dlg.height() <= 728, (type(dlg).__name__, dlg.size())


def test_guess_weights_bounded():
    from mlide.ui.model_export import ModelExportDialog
    p = Project()
    p.export["out_dir"] = ""
    assert ModelExportDialog._guess_weights(type("X", (), {"project": p})()) == ""
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "runs" / "detect" / "train" / "weights"
        w.mkdir(parents=True)
        (w / "best.pt").write_bytes(b"x")
        p.export["out_dir"] = d
        assert ModelExportDialog._guess_weights(type("X", (), {"project": p})()).endswith("best.pt")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("ALL OK")
