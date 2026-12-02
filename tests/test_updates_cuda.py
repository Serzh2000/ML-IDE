"""Проверка обновлений и помощника по CUDA (логика без сети и без установки PyTorch). Запуск: python tests/test_updates_cuda.py"""
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic, time
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ML_IDE_NO_TOUR", "1")
os.environ.setdefault("MLIDE_SETTINGS_FILE", os.path.join(tempfile.mkdtemp(prefix="mlide_set_"), "s.ini"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QProcess, QTimer
from PySide6.QtWidgets import QApplication, QPushButton
from shiboken6 import isValid

from mlide import i18n, updates
from mlide.ui import help_dialogs as H


def _app():
    return QApplication.instance() or QApplication([])


def _drain():
    _app().processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _wait_for(predicate, timeout_ms=8000):
    if not predicate():
        loop, poll, limit = QEventLoop(), QTimer(), QTimer()
        poll.timeout.connect(lambda: loop.quit() if predicate() else None)
        limit.setSingleShot(True)
        limit.timeout.connect(loop.quit)
        poll.start(10)
        limit.start(timeout_ms)
        loop.exec()
        poll.stop()
        limit.stop()
    assert predicate(), "Timed out waiting for Qt worker"


@contextmanager
def _managed(widget):
    try:
        yield widget
    finally:
        for timer in widget.findChildren(QTimer):
            timer.stop()
        for process in widget.findChildren(QProcess):
            if process.state() != QProcess.NotRunning:
                process.kill()
                assert process.waitForFinished(5000)
        widget.close()
        for worker in _app().findChildren(H._UpdateWorker):
            worker.shutdown()
        if isValid(widget):
            widget.deleteLater()
        _drain()


def _latest():
    name = "ML-IDE-9.9.9-setup.exe"
    url = f"https://github.com/{updates.REPO}/releases/download/v9.9.9/{name}"
    return {"tag": "v9.9.9", "name": "Test release", "url": "https://example.invalid/r",
            "body": "## Notes\n<b>literal</b>\n**fixed**",
            "assets": [{"name": name, "url": url, "size": 6, "digest": "sha256:" + sha256(b"update").hexdigest()}]}


def test_versions():
    assert updates.parse_version("v0.4.0") == (0, 4, 0)
    assert updates.is_newer("0.4.0", "v0.4.1") and updates.is_newer("0.9.9", "0.10.0")
    assert not updates.is_newer("0.4.0", "v0.4.0") and not updates.is_newer("1.0", "0.9.9")
    assert updates.is_newer("0.4", "0.4.0.1")


def test_check_with_fake_network():
    fake = {"tag": "v9.9.9", "name": "x", "url": "https://example.invalid/r", "body": "notes", "assets": []}
    r = updates.check("0.4.0", fetch=lambda: fake)
    assert r["status"] == "new" and r["latest"]["tag"] == "v9.9.9"
    assert updates.check("9.9.9", fetch=lambda: fake)["status"] == "current"

    def boom():
        raise OSError("offline")
    assert updates.check("0.4.0", fetch=boom)["status"] == "error"


def test_cuda_plan():
    exists = {130, 128, 126, 124, 121, 118}
    probe = lambda tag: tag in exists
    assert H.parse_cuda("12.8") == 128 and H.parse_cuda("13.0") == 130 and H.parse_cuda("?") == 0
    p = H.torch_cuda_plan("12.9", probe)                      # 129 нет -> берём 128
    assert p["ok"] and p["tag"] == "cu128" and p["install"][-1].endswith("/cu128")
    assert H.torch_cuda_plan("12.5", probe)["tag"] == "cu124"
    assert H.torch_cuda_plan("11.7", probe)["ok"] is False
    assert H.torch_cuda_plan("", probe)["ok"] is False
    assert "uninstall" in H.torch_cuda_plan("12.4", probe)["uninstall"]


def test_install_chain_runs_commands():
    """Цепочка шагов установки выполняется по порядку (вместо pip - безобидные команды Python)."""
    app = _app()
    py = sys.executable
    with patch.object(H, "cached_gpu", return_value={"found": False}):
        with _managed(H.GpuHelpDialog()) as dialog:
            dialog._steps = [(py, ["-c", "print('step1')"]), (py, ["-c", "print('step2')"]),
                             (py, ["-c", "print('torch X | CUDA доступна: True | fake')"])]
            dialog.install_btn.setEnabled(False)
            dialog._next_step()
            _wait_for(dialog.install_btn.isEnabled, 30_000)
            log = dialog.log.toPlainText()
            assert "step1" in log and "step2" in log and "Готово" in log, log
        # A failed step prevents the rest of the install chain from running.
        with _managed(H.GpuHelpDialog()) as dialog:
            dialog._steps = [(py, ["-c", "import sys; sys.exit(3)"]), (py, ["-c", "print('must not run')"])]
            dialog.install_btn.setEnabled(False)
            dialog._next_step()
            _wait_for(dialog.install_btn.isEnabled, 30_000)
            log = dialog.log.toPlainText()
            assert "must not run" not in log and "кодом 3" in log, log


def test_update_dialog_renders():
    app = _app()
    latest = _latest()
    with _managed(H.UpdateDialog(result={"status": "new", "latest": {**latest, "assets": []}})) as dialog:
        text = dialog.view.toPlainText()
        assert latest["tag"] in text and "<b>literal</b>" in text and "fixed" in text
        assert dialog.download_btn.isHidden() and dialog.open_btn.isEnabled()
        with patch.object(H.QDesktopServices, "openUrl", return_value=True) as open_url:
            dialog.open_btn.click()
        assert open_url.call_args.args[0].toString() == f"https://github.com/{updates.REPO}/releases/tag/{latest['tag']}"
    with _managed(H.UpdateDialog(result={"status": "current", "latest": latest})) as dialog:
        assert "последняя версия" in dialog.view.toPlainText()
        assert dialog.download_btn.isHidden()
    with _managed(H.UpdateDialog(result={"status": "error", "error": "OSError: offline"})) as dialog:
        assert "offline" in dialog.view.toPlainText()
        assert not dialog.open_btn.isEnabled()


def test_update_dialog_preserves_release_note_language():
    original_language = i18n.lang()
    note = "Проверка обновления из окна приложения."
    i18n.set_language("en")
    try:
        assert i18n.T(note) != note  # Exercise the case where the widget translator would change the notes.
        latest = {**_latest(), "body": f"{note}\n<b>literal</b>"}
        with _managed(H.UpdateDialog(result={"status": "new", "latest": latest})) as dialog:
            text = dialog.view.toPlainText()
            assert "What’s new" in text and note in text and "<b>literal</b>" in text
    finally:
        i18n.set_language(original_language)


def test_update_download_and_apply():
    app = _app()
    latest = _latest()
    asset, = latest["assets"]
    apply_update = Mock()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ML IDE Update.exe"

        def download(release, selected, target, progress, cancel, timeout):
            assert (release, selected, target) == (latest, asset, path)
            assert timeout > 0 and not cancel()
            progress(3, 6)
            target.write_bytes(b"update")
            progress(6, 6)

        with patch.object(updates, "download_update", side_effect=download) as transfer, \
                patch.object(H, "_update_destination", return_value=path) as destination, \
                _managed(H.UpdateDialog(result={"status": "new", "latest": latest}, apply_update=apply_update)) as dialog:
            assert not dialog.download_btn.isHidden()
            assert not path.exists()
            dialog.download_btn.click()
            _wait_for(lambda: dialog.download_worker is None)
            assert dialog.saved_path == path and path.read_bytes() == b"update", dialog.status.text()
            assert dialog.progress.value() == 100 and dialog.progress.isHidden()
            assert "Файл скачан и проверен" in dialog.status.text()
            assert "Установить обновление" in dialog.download_btn.text()
            destination.assert_called_once_with(asset)
            transfer.assert_called_once()
            apply_update.assert_not_called()
            dialog.download_btn.click()
            apply_update.assert_called_once_with(path, latest, asset)

            path.write_bytes(b"edited")
            dialog.download_btn.click()
            assert apply_update.call_count == 1
            assert dialog.saved_path is None and "изменён или удалён" in dialog.status.text()


def test_update_download_cancel():
    app = _app()
    latest = _latest()
    asset, = latest["assets"]
    entered = Event()

    def download(release, selected, target, progress, cancel, timeout):
        assert (release, selected, target) == (latest, asset, path)
        entered.set()
        progress(1, 6)
        deadline = monotonic() + 5.0
        delay = Event()
        while not cancel() and monotonic() < deadline:
            delay.wait(0.01)
        assert cancel(), "HTTPS transfer did not receive cancellation"
        raise OSError("cancelled fixture")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ML IDE Update.exe"
        with patch.object(updates, "download_update", side_effect=download), \
                patch.object(H, "_update_destination", return_value=path), \
                _managed(H.UpdateDialog(result={"status": "new", "latest": latest})) as dialog:
            dialog.download_btn.click()
            assert entered.wait(5)
            assert "Отменить" in dialog.download_btn.text()
            dialog.download_btn.click()
            assert not dialog.download_btn.isEnabled()
            _wait_for(lambda: dialog.download_worker is None)
            assert dialog.download_btn.isEnabled() and dialog.progress.isHidden()
            assert "Загрузка отменена" in dialog.status.text()
            assert not path.exists() and dialog.saved_path is None


def test_update_download_cache_failure_leaves_retry_available():
    app = _app()
    latest = _latest()
    with patch.object(H, "_update_destination", side_effect=PermissionError("test cache is read-only")), \
            patch.object(updates, "download_update") as transfer, \
            _managed(H.UpdateDialog(result={"status": "new", "latest": latest})) as dialog:
        dialog.download_btn.click()
        transfer.assert_not_called()
        assert dialog.download_worker is None and dialog.progress.isHidden()
        assert dialog.download_btn.isEnabled() and dialog.saved_path is None
        assert not dialog.status.isHidden() and "test cache is read-only" in dialog.status.text()


def test_update_destination_uses_installed_and_portable_caches():
    asset, = _latest()["assets"]
    with tempfile.TemporaryDirectory() as folder:
        cache, portable = Path(folder) / "cache", Path(folder) / "portable" / "data"
        with patch.object(H.QStandardPaths, "writableLocation", return_value=str(cache)) as location:
            for portable_root, root in ((None, cache), (portable, portable)):
                with patch.object(H.paths, "portable_root", return_value=portable_root):
                    destination = H._update_destination(asset)
                    other = H._update_destination({**asset, "digest": "sha256:" + "a" * 64})
                assert destination == root / "updates" / f"ML-IDE-9.9.9-setup-{asset['digest'][7:23]}.exe"
                assert destination != other
                assert destination.parent.is_dir()
            location.assert_called_with(H.QStandardPaths.CacheLocation)


def test_update_cache_cleans_only_stale_update_artifacts():
    asset, = _latest()["assets"]
    with tempfile.TemporaryDirectory() as folder, patch.object(H.paths, "portable_root", return_value=Path(folder)):
        destination = H._update_destination(asset)
        stale = destination.parent / ".mlide-update-stale.part"
        active = destination.parent / ".mlide-update-active.part"
        legacy = destination.parent / "ML IDE Update.exe"
        unrelated = destination.parent / "notes.txt"
        old = time() - 8 * 86400
        for path in (stale, active, legacy, unrelated):
            path.touch()
        for path in (stale, unrelated):
            os.utime(path, (old, old))
        assert H._update_destination(asset) == destination
        assert not stale.exists() and active.exists() and legacy.exists() and unrelated.exists()
        os.utime(legacy, (old, old))
        H._update_destination(asset)
        assert not legacy.exists()


def test_update_shutdown_does_not_wait_for_network():
    app = _app()
    entered, release, finished = Event(), Event(), Event()
    callback = Mock()

    def blocked(current):
        entered.set()
        release.wait(5)
        finished.set()
        return {"status": "error", "error": "offline"}

    with patch.object(updates, "check", side_effect=blocked):
        worker = H.start_update_check(callback)
        try:
            assert entered.wait(1)
            started = monotonic()
            worker.shutdown()
            assert monotonic() - started < 0.5
            assert not finished.is_set()
        finally:
            release.set()
            assert finished.wait(1)
        _drain()
        callback.assert_not_called()


def test_startup_update_result_only_opens_new_release():
    app = _app()
    from mlide.ui import main_window

    latest = _latest()
    with patch.object(main_window, "start_update_check") as check, _managed(main_window.MainWindow()) as window:
        window._check_updates_on_startup()
        check.assert_not_called()
        window.show()
        window._check_updates_on_startup()
        check.assert_called_once()
        result_callback, = check.call_args.args
        result_callback({"status": "current", "latest": latest})
        result_callback({"status": "error", "error": "offline"})
        assert "update" not in getattr(window, "_unique", {})
        result_callback({"status": "new", "latest": latest})
        dialog = window._unique["update"]
        assert dialog.latest is latest and dialog.isVisible()
        later = next(button for button in dialog.findChildren(QPushButton) if button.text() == "Позже")
        result_callback({"status": "new", "latest": latest})
        assert window._unique["update"] is dialog
        window._check_updates_on_startup()
        assert check.call_count == 1
        later.click()
        _drain()
        assert "update" not in window._unique
        window.hide()
        result_callback({"status": "new", "latest": latest})
        assert "update" not in window._unique


def test_apply_update_honors_close_and_targets_portable_install():
    app = _app()
    from mlide.ui import main_window

    installer = Path("update.exe")
    latest = _latest()
    asset, = latest["assets"]
    with tempfile.TemporaryDirectory() as folder, _managed(main_window.MainWindow()) as window:
        window.show()
        target = Path(folder).resolve() / "ML IDE installation"
        target.mkdir()
        marker = target / "portable.flag"
        for portable in (False, True):
            if portable:
                marker.touch()
            fake_app = SimpleNamespace(topLevelWidgets=lambda: [window], quit=Mock())
            with patch.object(main_window.QApplication, "instance", return_value=fake_app), \
                    patch.object(main_window.sys, "frozen", True, create=True), \
                    patch.object(main_window.sys, "executable", str(target / "ML IDE.exe")), \
                    patch.object(window, "close", return_value=False) as close:
                window._apply_update(installer, latest, asset)
                close.assert_called_once()
                fake_app.quit.assert_not_called()
                assert not hasattr(fake_app, "_pending_update")
                close.return_value = True
                window._apply_update(installer, latest, asset)
                fake_app.quit.assert_called_once()
                assert fake_app._pending_update == (installer, target, portable, latest, asset)


def test_update_installer_backend_flags():
    installation = Path("ML IDE portable")
    latest = _latest()
    asset, = latest["assets"]
    lock_file = H._locked_update_file if os.name == "nt" else lambda path: path.open("rb")

    def verify_clean_restart(*_args):
        assert os.environ["PYINSTALLER_RESET_ENVIRONMENT"] == "1"

    with tempfile.TemporaryDirectory(prefix="Download Folder ") as folder:
        installer = (Path(folder) / "update.exe").resolve()
        installer.write_bytes(b"update")
        for portable in (False, True):
            with patch.object(H, "sys", SimpleNamespace(platform="win32")), \
                    patch.object(H, "_locked_update_file", lock_file), \
                    patch.dict(os.environ, {"PYINSTALLER_RESET_ENVIRONMENT": "previous"}), \
                    patch.object(os, "startfile", side_effect=verify_clean_restart, create=True) as launch:
                H.launch_update_installer(installer, installation, portable, latest, asset)
                assert os.environ["PYINSTALLER_RESET_ENVIRONMENT"] == "previous"
            path, action, arguments, directory = launch.call_args.args
            assert path == str(installer) and action == "open" and directory == str(installer.parent)
            assert "/MLIDE_UPDATE=1" in arguments and f"/MLIDE_PID={os.getpid()}" in arguments
            assert subprocess.list2cmdline([f"/DIR={installation}"]) in arguments
            for flag in ("/MLIDE_PORTABLE_UPDATE=1", "/CURRENTUSER"):
                assert (flag in arguments) == portable

        installer.write_bytes(b"edited")
        with patch.object(H, "sys", SimpleNamespace(platform="win32")), \
                patch.object(H, "_locked_update_file", lock_file), \
                patch.object(os, "startfile", create=True) as launch:
            try:
                H.launch_update_installer(installer, installation, True, latest, asset)
            except OSError as error:
                assert "изменён или удалён" in str(error)
            else:
                raise AssertionError("A changed installer was accepted at handoff")
            launch.assert_not_called()


def test_handoff_file_lock_prevents_replace_and_write():
    if os.name != "nt":
        return
    with tempfile.TemporaryDirectory() as folder:
        installer = Path(folder) / "update.exe"
        replacement = Path(folder) / "replacement.exe"
        installer.write_bytes(b"update")
        replacement.write_bytes(b"edited")
        with H._locked_update_file(installer) as file:
            assert file.read() == b"update"
            for modify in (lambda: installer.write_bytes(b"edited"), lambda: os.replace(replacement, installer)):
                try:
                    modify()
                except PermissionError:
                    pass
                else:
                    raise AssertionError("The installer was writable during final verification")
        os.replace(replacement, installer)
        assert installer.read_bytes() == b"edited"


if __name__ == "__main__":
    app = _app()
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print("ok", name)
    finally:
        _drain()
        app.shutdown()
    print("ALL OK")
