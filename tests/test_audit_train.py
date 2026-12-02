"""Аудит обучения: размеры по семействам, try/except в train.py, сравнение cls, журнал, статусы."""
import os
import tempfile as _tf

os.environ.setdefault("MLIDE_SETTINGS_FILE", os.path.join(_tf.mkdtemp(prefix="mlide_set_"), "s.ini"))   # не трогать реальные настройки
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from runpy import run_path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QCoreApplication, QEvent, QProcess, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from mlide import formats as F
from mlide.ui import learn
from mlide.ui.compare_dialog import CompareDialog, RunInfo
from mlide.ui import help_dialogs as H


def _drain_qt():
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _join_scans(last_scan=None):
    workers = set(learn._LIVE_THREADS)
    if last_scan is not None:
        workers.add(last_scan)
    for worker in workers:
        worker.cancelled = True
    for worker in workers:
        assert worker.wait(5000), "Training results scan did not finish"
    _drain_qt()
    assert not learn._LIVE_THREADS, "Training results scans were not released"


@contextmanager
def _managed_dialog(dialog):
    try:
        yield dialog
    finally:
        for timer in dialog.findChildren(QTimer):
            timer.stop()
        for process in dialog.findChildren(QProcess):
            if process.state() != QProcess.NotRunning:
                process.kill()
                assert process.waitForFinished(5000), "Training test subprocess did not finish"
        dialog.close()
        _join_scans(getattr(dialog, "_scan_th", None))
        dialog.deleteLater()
        _drain_qt()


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
    with _managed_dialog(ExportDialog(Project())) as dlg:
        dlg.family.setCurrentText("YOLOv9")
        assert [dlg.size.itemText(i) for i in range(dlg.size.count())] == ["t", "s", "m", "c", "e"]
        assert dlg.size.currentText() == "t"
        dlg.family.setCurrentText("YOLO11")
        assert dlg.size.currentText() == "n" and dlg.size.count() == 5


def test_training_initialization_and_rtdetr_sources():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        out = root / "export"
        out.mkdir()
        checkpoint = root / "my model's best.PT"
        checkpoint.write_bytes(b"custom weights")
        checkpoint_name = checkpoint.with_suffix(".pt").name
        architecture = root / "yolo11s-custom.yaml"
        architecture.write_text("head: []\n", encoding="utf-8")

        def generate(**options):
            F.write_train_script(out, F.ExportOptions(**options))
            code = (out / "train.py").read_text(encoding="utf-8")
            compile(code, "train.py", "exec")
            return code

        code = generate(model_init="checkpoint", model_path=str(checkpoint))
        assert checkpoint_name in code and "resume=False" in code and "pretrained=False" not in code
        assert (out / "model_init" / checkpoint_name).read_bytes() == checkpoint.read_bytes()
        code = generate(model_init="scratch", model_path=str(architecture), freeze=10)
        assert architecture.name in code and "pretrained=False" in code and "freeze=10" not in code
        assert (out / "model_init" / architecture.name).read_bytes() == architecture.read_bytes()
        assert 'YOLO("yolov5s.yaml")' in generate(family="YOLOv5 (u)", size="s", model_init="scratch")
        assert 'YOLO("yolo12n-seg.yaml")' in generate(fmt="ultra_seg", family="YOLO12", model_init="scratch")
        assert 'RTDETR("rtdetr-l.pt")' in generate(family="RT-DETR")
        assert 'RTDETR("rtdetr-x.yaml")' in generate(family="RT-DETR", size="x", model_init="scratch")
        assert 'YOLO("yolo26n-sem.yaml")' in generate(fmt="ultra_sem", model_init="scratch")
        for invalid in (
            F.ExportOptions(fmt="ultra_seg", family="RT-DETR"),
            F.ExportOptions(model_init="checkpoint", model_path=str(architecture)),
            F.ExportOptions(model_init="scratch", model_path=str(checkpoint)),
        ):
            try:
                F.validate_training_source(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid training source accepted: {invalid}")


def test_export_dialog_initialization_modes():
    from mlide.model import Project
    from mlide.ui.dialogs import ExportDialog

    with _managed_dialog(ExportDialog(Project())) as dlg:
        dlg.family.setCurrentText("RT-DETR")
        assert [dlg.size.itemText(i) for i in range(dlg.size.count())] == ["l", "x"]
        dlg.model_init.setCurrentIndex(dlg.model_init.findData("checkpoint"))
        assert dlg.model_path.isEnabled() and not dlg.size.isEnabled()
        dlg.model_path.setText("custom.pt")
        dlg.model_init.setCurrentIndex(dlg.model_init.findData("scratch"))
        assert dlg.model_path.text() == "" and dlg.size.isEnabled() and not dlg.freeze.isEnabled()
        dlg.model_path.setText("custom.yaml")
        assert not dlg.size.isEnabled()
        dlg.model_init.setCurrentIndex(dlg.model_init.findData("checkpoint"))
        assert dlg.model_path.text() == "custom.pt"
        dlg.fmt.setCurrentIndex(dlg.fmt.findData("ultra_seg"))
        assert dlg.family.currentText() == "YOLO11"
        assert not dlg.family.model().item(dlg.family.findText("RT-DETR")).isEnabled()
        dlg.fmt.setCurrentIndex(dlg.fmt.findData("ultra_sem"))
        assert dlg.family.currentText() == "YOLO26"
        assert not dlg.family.model().item(dlg.family.findText("YOLO11")).isEnabled()


def test_export_dialog_retains_other_settings_until_export_succeeds():
    from mlide.model import Project
    from mlide.ui import dialogs

    project = Project()
    initial = {"auto_model": "detector.onnx", "out_dir": "previous dataset", "family": "YOLO11"}
    project.export = initial.copy()
    project.dirty = False
    with tempfile.TemporaryDirectory() as folder, _managed_dialog(dialogs.ExportDialog(project)) as dialog:
        new_output = str(Path(folder) / "new dataset")
        dialog.out.setText(new_output)
        with patch.object(dialogs, "ExportWorker") as worker:
            worker.return_value.isRunning.return_value = False
            for error in ("fixture error", "Отменено."):
                dialog._run()
                assert project.export == initial and not project.dirty
                dialog._failed(error)
                assert project.export == initial and not project.dirty
            dialog._run()
            dialog._done("fixture success")
        assert project.export["out_dir"] == new_output and project.dirty
        assert project.export["auto_model"] == initial["auto_model"]


def test_export_copies_checkpoint_and_removes_previous_copy_on_new_training_script():
    import numpy as np
    from mlide import imgio
    from mlide.model import Project

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "original.pt"
        source.write_bytes(b"checkpoint")
        image = root / "image.png"
        imgio.imwrite(image, np.zeros((12, 12, 3), dtype=np.uint8))
        project = Project()
        project.add_class("box")
        project.add_images([image])
        target = root / "export"
        options = F.ExportOptions(out_dir=str(target), include_unlabeled=True, model_init="checkpoint", model_path=str(source))
        F.export_dataset(project, options)
        copied = target / "model_init" / source.name
        assert copied.read_bytes() == b"checkpoint"
        options.model_path = str(copied)
        F.export_dataset(project, options)
        assert copied.read_bytes() == b"checkpoint"
        F.export_dataset(project, F.ExportOptions(out_dir=str(target), include_unlabeled=True))
        assert not copied.exists() and source.is_file()
        assert 'YOLO("yolo11n.pt")' in (target / "train.py").read_text(encoding="utf-8")
        copied.parent.mkdir()
        foreign = copied.parent / "notes.txt"
        foreign.write_text("not an ML IDE export", encoding="utf-8")
        options.model_path = str(source)
        try:
            F.export_dataset(project, options)
        except ValueError as exc:
            assert "model_init" in str(exc)
        else:
            raise AssertionError("Export accepted an unrelated model_init directory")
        assert foreign.read_text(encoding="utf-8") == "not an ML IDE export"


def test_semantic_export_writes_index_masks_and_dataset_yaml():
    import cv2
    import numpy as np
    import yaml
    from mlide import imgio
    from mlide.model import Annotation, Project

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        paths = [root / "regions.jpg", root / "boxes.png"]
        for path in paths:
            imgio.imwrite(path, np.zeros((10, 12, 3), dtype=np.uint8))
        project = Project()
        project.add_class("leaf")
        project.add_class("flower")
        project.add_images(paths)
        images = {image.name: image for image in project.images}
        images["regions.jpg"].anns = [
            Annotation(0, "poly", [[1, 1], [8, 1], [8, 8], [1, 8]]),
            Annotation(1, "poly", [[4, 4], [9, 4], [9, 8], [4, 8]]),
            Annotation(0, "poly", [[0, 0], [11, 0], [11, 9], [0, 9]], suggested=True),
        ]
        images["boxes.png"].anns = [Annotation(0, "box", [[1, 1], [8, 8]])]
        out = root / "semantic"
        F.export_dataset(project, F.ExportOptions(fmt="ultra_sem", out_dir=str(out), model_init="scratch"))
        cfg = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        assert cfg["masks_dir"] == "masks" and cfg["names"] == {0: "leaf", 1: "flower", 2: "background"}
        assert cfg["nc"] == 3 and cfg["val"] == cfg["train"] == "images/train"
        exported, = (out / "images/train").iterdir()
        assert exported.stem == "regions"
        mask_path, = (out / "masks/train").iterdir()
        mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert mask_path.stem == exported.stem and mask.shape == (10, 12)
        assert (mask[0, 0], mask[2, 2], mask[5, 5]) == (2, 0, 1)
        assert 'YOLO("yolo26n-sem.yaml")' in (out / "train.py").read_text(encoding="utf-8")


def test_semantic_export_preserves_mask_stems_across_extensions_and_augmentations():
    import cv2
    import numpy as np
    from mlide import imgio
    from mlide.augment import AugParams
    from mlide.model import Annotation, Project

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        paths = [root / name for name in ("same.jpg", "same.png", "same_aug0.png")]
        for path in paths:
            imgio.imwrite(path, np.zeros((12, 12, 3), dtype=np.uint8))
        project = Project()
        project.add_class("leaf")
        project.add_images(paths)
        for index, image in enumerate(project.images):
            image.anns = [Annotation(0, "poly", [[index, 1], [9, 1], [9, 9], [index, 9]])]
        out = root / "export"
        F.export_dataset(project, F.ExportOptions(
            fmt="ultra_sem", out_dir=str(out), train=1, val=0, bake_aug=True, write_train_script=False,
            aug=AugParams(copies=1, fliplr=0, translate=0, scale=0)))
        images = list((out / "images/train").iterdir())
        masks = list((out / "masks/train").glob("*.png"))
        assert len(images) == len(masks) == len({path.stem.casefold() for path in images}) == 6
        assert {path.stem for path in images} == {path.stem for path in masks}
        foreground_counts = []
        for path in masks:
            mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            foreground_counts.append(int(np.count_nonzero(mask == 0)))
        assert sorted(foreground_counts) == [72, 72, 81, 81, 90, 90]


def _run(S, **a):
    r = RunInfo("x/" + a.pop("name", "r"), Path("."), S, {}, 0)
    return r


def test_compare_cls():
    S1 = {"epoch": [1.0, 2.0], "map50": [None, None], "map": [None, None], "acc": [0.5, 0.8], "p": [None] * 2, "r": [None] * 2}
    S2 = {"epoch": [1.0, 2.0], "map50": [None, None], "map": [None, None], "acc": [0.4, 0.6], "p": [None] * 2, "r": [None] * 2}
    r1, r2 = _run(S1, name="a"), _run(S2, name="b")
    r1.best_i = r2.best_i = 1
    d = SimpleNamespace(_f3=CompareDialog._f3)
    cards = CompareDialog._verdict(d, [r1, r2])
    assert "top-1" in cards[0][2] and "0.800" in cards[0][2], cards
    one = CompareDialog._verdict(d, [r1])
    assert "top-1" in one[0][2]
    r3 = _run({"epoch": [1.0], "map50": [None], "map": [None], "acc": [None], "p": [None], "r": [None]})
    CompareDialog._verdict(d, [r3, r3])                    # без исключений


def test_log_feed_and_stop():
    from mlide.model import Project

    with _managed_dialog(learn.TrainDialog(Project())) as dlg:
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
    with patch.object(H, "cached_gpu", return_value={"found": False}), _managed_dialog(H.GpuHelpDialog(python="py-test")) as dlg:
        assert dlg.py.text() == "py-test"


def test_find_csv_empty_folder():
    from mlide.model import Project

    with _managed_dialog(learn.TrainDialog(Project())) as dlg:
        assert dlg._find_csv() is None


def test_training_window_close_and_escape_cancel_pending_scan():
    from mlide.model import Project

    for use_escape in (False, True):
        entered, release = Event(), Event()

        def delayed_scan(_folder):
            entered.set()
            release.wait(5)

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "runs").mkdir()
            project = Project()
            project.export["out_dir"] = folder
            with patch.object(learn, "find_latest_csv", side_effect=delayed_scan), \
                    _managed_dialog(learn.TrainDialog(project)) as dlg:
                try:
                    dlg.show()
                    assert dlg.isVisible() and entered.wait(5)
                    assert dlg._scan_th.isRunning()
                    if use_escape:
                        QTest.keyClick(dlg, Qt.Key.Key_Escape)
                    else:
                        assert dlg.close()
                    assert not dlg.isVisible() and dlg._scan_th.cancelled
                finally:
                    release.set()


def test_training_window_stays_available_while_process_runs():
    from mlide.model import Project

    with _managed_dialog(learn.TrainDialog(Project())) as dlg:
        rejected = Mock()
        dlg.rejected.connect(rejected)
        dlg.proc = SimpleNamespace(state=lambda: QProcess.Running)
        try:
            dlg.show()
            dlg.close()
            assert dlg.running and not dlg.isVisible()
            dlg.show()
            QTest.keyClick(dlg, Qt.Key.Key_Escape)
            assert dlg.running and not dlg.isVisible()
            rejected.assert_not_called()
        finally:
            dlg.proc = None


def test_resume_dialog_uses_selected_run():
    from mlide.model import Project

    with tempfile.TemporaryDirectory() as folder, _managed_dialog(learn.TrainDialog(Project())) as dlg:
        dlg.py.setText(sys.executable)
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
    try:
        for n, f in list(globals().items()):
            if n.startswith("test_"):
                f()
    finally:
        _join_scans()
        app.shutdown()
    print("ALL OK")
