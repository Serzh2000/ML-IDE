"""Аудит обучения: размеры по семействам, try/except в train.py, сравнение cls, журнал, статусы."""
import os
import tempfile as _tf

os.environ.setdefault("MLIDE_SETTINGS_FILE", os.path.join(_tf.mkdtemp(prefix="mlide_set_"), "s.ini"))   # не трогать реальные настройки
import sys
import tempfile
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from mlide import formats as F
from mlide.ui import learn
from mlide.ui.compare_dialog import CompareDialog, RunInfo
from mlide.ui import help_dialogs as H


def test_sizes():
    assert F.map_size("YOLOv9", "n") == "t" and F.map_size("YOLOv9", "x") == "e" and F.map_size("YOLOv9", "l") == "c"
    assert F.map_size("YOLO11", "n") == "n" and F.map_size("YOLO11", "t") == "n"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        F.write_train_script(out, F.ExportOptions(fmt="ultra_det", family="YOLOv9", size="n"))
        t = (out / "train.py").read_text(encoding="utf-8")
        assert 'YOLO("yolov9t.pt")' in t and "does not exist" in t
        compile(t, "train.py", "exec")
        assert "export failed" in t and "resume=True" in t
        F.write_train_script(out, F.ExportOptions(fmt="ultra_seg", family="YOLOv9", size="x"))   # откат на YOLO11-seg
        assert "yolo11x-seg.pt" in (out / "train.py").read_text(encoding="utf-8")


def test_export_dialog_sizes():
    from mlide.model import Project
    from mlide.ui.dialogs import ExportDialog
    dlg = ExportDialog(Project())
    dlg.family.setCurrentText("YOLOv9")
    assert [dlg.size.itemText(i) for i in range(dlg.size.count())] == ["t", "s", "m", "c", "e"]
    assert dlg.size.currentText() == "t"
    dlg.family.setCurrentText("YOLO11")
    assert dlg.size.currentText() == "n" and dlg.size.count() == 5


def _run(S, **a):
    r = RunInfo("x/" + a.pop("name", "r"), Path("."), S, {}, 0)
    return r


def test_compare_cls():
    S1 = {"epoch": [1.0, 2.0], "map50": [None, None], "map": [None, None], "acc": [0.5, 0.8], "p": [None] * 2, "r": [None] * 2}
    S2 = {"epoch": [1.0, 2.0], "map50": [None, None], "map": [None, None], "acc": [0.4, 0.6], "p": [None] * 2, "r": [None] * 2}
    r1, r2 = _run(S1, name="a"), _run(S2, name="b")
    r1.best_i = r2.best_i = 1
    d = CompareDialog.__new__(CompareDialog)
    cards = CompareDialog._verdict(d, [r1, r2])
    assert "top-1" in cards[0][2] and "0.800" in cards[0][2], cards
    one = CompareDialog._verdict(d, [r1])
    assert "top-1" in one[0][2]
    r3 = _run({"epoch": [1.0], "map50": [None], "map": [None], "acc": [None], "p": [None], "r": [None]})
    CompareDialog._verdict(d, [r3, r3])                    # без исключений


def test_log_feed_and_stop():
    dlg = learn.TrainDialog.__new__(learn.TrainDialog)
    from PySide6.QtWidgets import QDialog, QPlainTextEdit
    QDialog.__init__(dlg)
    dlg.log = QPlainTextEdit()
    dlg._tail, dlg._head, dlg._cr_open = "", [], False
    dlg._feed_log("Downloading https://x/y.pt\nEpoch 1  10%\r")
    dlg._feed_log("Epoch 1  50%\rEpoch 1 100%\nline spl")
    dlg._feed_log("it\n")
    lines = dlg.log.toPlainText().splitlines()
    assert lines == ["Downloading https://x/y.pt", "Epoch 1 100%", "line split"], lines
    assert dlg._head[0].startswith("Downloading")


def test_export_failed_card():
    lvl, title, text = learn.export_failed_card("a\n[ML IDE] export failed: no module named onnx\n")
    assert lvl == "warn" and "ONNX" in title and "no module named onnx" in text


def test_torch_state_and_gpu_flag():
    assert H.torch_cuda_state("") == "unknown"
    assert H.torch_cuda_state(r"Z:\no\such\python.exe") == "unknown"
    dlg = H.GpuHelpDialog(python="py-test")
    assert dlg.py.text() == "py-test"


def test_find_csv_empty_folder():
    dlg = learn.TrainDialog.__new__(learn.TrainDialog)
    from PySide6.QtWidgets import QDialog, QLineEdit
    QDialog.__init__(dlg)
    dlg.folder = QLineEdit("")
    assert dlg._find_csv() is None


def test_resume_dialog_uses_selected_run():
    from mlide.model import Project

    dlg = learn.TrainDialog(Project())
    dlg.py.setText(sys.executable)
    with tempfile.TemporaryDirectory() as folder:
        export = Path(folder)
        (export / "train.py").touch()
        run = export / "runs" / "resume test"
        checkpoint = run / "weights" / "last.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        with patch.object(learn.QFileDialog, "getOpenFileName", return_value=(str(checkpoint), "")):
            dlg._launch = Mock()
            dlg.resume()
        command = dlg._launch.call_args
        assert command.args[:2] == (sys.executable, export.resolve())
        assert command.args[2][0] == "-u"
        assert Path(command.args[2][1]).name == "train_resume.py"
        assert command.args[2][2] == str(checkpoint.resolve())
        assert command.kwargs["resume_dir"] == run.resolve()

        dlg._resume_dir = run
        dlg._tail, dlg._head, dlg._cr_open = "", [], False
        actual = export / "runs" / "actual"
        import json
        dlg._feed_log("[ML IDE] resume run: " + json.dumps({"directory": str(actual), "epochs": 4}) + "\n")
        assert dlg._resume_dir == actual and dlg.total_epochs == 4
        dlg._poll_apply = Mock()
        actual.mkdir()
        (actual / "results.csv").touch()
        dlg.poll(force=True)
        assert dlg._poll_apply.call_args.args[0] == actual / "results.csv"
    dlg.close()


def test_resume_worker_restores_checkpoint():
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        checkpoint = directory / "last.pt"
        data = directory / "data.yaml"
        data.touch()
        model = Mock()
        model.ckpt = {"epoch": 1, "optimizer": {}, "train_args": {"epochs": 3, "data": str(data)}}
        implementation = run_path(str(Path(__file__).resolve().parents[1] / "assets" / "train_resume.py"))
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=model))}):
            with patch("builtins.print") as output:
                model.train.side_effect = lambda **_: model.add_callback.call_args.args[1](
                    SimpleNamespace(save_dir=directory, epochs=3))
                assert implementation["main"](str(checkpoint)) == 0
                assert output.call_args.args[0].startswith("[ML IDE] resume run: ")
                model.train.assert_called_once_with(resume=True)
                model.export.assert_called_once_with(format="onnx")

                model.train.reset_mock()
                data.unlink()
                assert implementation["main"](str(checkpoint)) == 2
                assert output.call_args.args[0].startswith("[ML IDE] resume dataset missing:")
                model.train.assert_not_called()

                model.ckpt["optimizer"] = None
                assert implementation["main"](str(checkpoint)) == 2
                assert output.call_args.args[0].startswith("[ML IDE] resume unavailable:")
                model.train.assert_not_called()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("ALL OK")
