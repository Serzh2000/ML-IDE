"""Вспомогательные окна: помощь с видеокартой (CUDA) и примеры кода для запуска обученной модели."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from html import escape
from pathlib import Path
from threading import Event, Thread
from time import time

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QStandardPaths, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__, paths, textio, updates
from ..i18n import T, lang

from .learn import cards_html


_GPU_CACHE: dict | None = None


def cached_gpu() -> dict | None:
    """Результат detect_gpu(), если он уже получен (без запуска процессов); иначе None."""
    return _GPU_CACHE


def detect_gpu(force: bool = False) -> dict:
    """Читает nvidia-smi (результат запоминается на сеанс). Возвращает {found, name, driver, cuda, mem}.
    Запускает процессы: из окна вызывайте только в фоновом потоке (GpuProbe) или через cached_gpu()."""
    global _GPU_CACHE
    if _GPU_CACHE is not None and not force:
        return _GPU_CACHE
    exe = shutil.which("nvidia-smi")
    if not exe:
        _GPU_CACHE = {"found": False}
        return _GPU_CACHE
    try:
        # CUDA-версия есть только в шапке обычного вывода, имя/драйвер/память надёжно даёт CSV: два коротких вызова, по 5 с максимум
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        q = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=5, creationflags=flags)
        name, driver, mem = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
        m = re.search(r"CUDA Version:\s*([\d.]+)", _smi_full(exe, flags))
        _GPU_CACHE = {"found": True, "name": name, "driver": driver, "mem": mem, "cuda": m.group(1) if m else "?"}
    except Exception as e:  # noqa
        _GPU_CACHE = {"found": False, "error": str(e)}
    return _GPU_CACHE


def _smi_full(exe, flags) -> str:
    try:
        return subprocess.run([exe], capture_output=True, text=True, timeout=5, creationflags=flags).stdout
    except Exception:  # noqa
        return ""


def torch_cuda_state(py: str, timeout: int = 40) -> str:
    """Что видит PyTorch в данном Python: 'yes' (CUDA доступна), 'no' (torch есть, CUDA нет), 'unknown'."""
    if not py:
        return "unknown"
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        r = subprocess.run([py, "-c", "import torch;print('CUDA_OK' if torch.cuda.is_available() else 'CUDA_NO')"],
                           capture_output=True, text=True, timeout=timeout, creationflags=flags, env=paths.child_env())
        out = r.stdout or ""
        return "yes" if "CUDA_OK" in out else "no" if "CUDA_NO" in out else "unknown"
    except Exception:  # noqa
        return "unknown"


class GpuHelpDialog(QDialog):
    def __init__(self, parent=None, python: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Видеокарта и ускорение обучения")
        self.resize(760, 600)
        lay = QVBoxLayout(self)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        lay.addWidget(self.view, 1)
        pr = QHBoxLayout()
        from .learn import find_python         # тот же выбор Python, что и в окне «Обучение» (без заглушки Microsoft Store)
        self.py = QLineEdit(python or find_python())
        self.py.setToolTip("<p>Python, в котором установлен (или будет установлен) PyTorch. Тот же путь указан в окне «Обучение».</p>")
        self.install_btn = QPushButton("Установить PyTorch с CUDA…")
        self.install_btn.setProperty("primary", True)
        self.install_btn.setToolTip("<p>Подберёт сборку под ваш драйвер, заменит версию без GPU и проверит результат. Скачивается 2-3 ГБ.</p>")
        self.install_btn.clicked.connect(self._install)
        pr.addWidget(QLabel("Python:"))
        pr.addWidget(self.py, 1)
        pr.addWidget(self.install_btn)
        lay.addLayout(pr)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(150)
        self.log.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        self.log.setVisible(False)
        lay.addWidget(self.log)
        self.proc = None
        self._steps = []
        self._raw = ""
        row = QHBoxLayout()
        row.addStretch(1)
        site = QPushButton("Открыть pytorch.org: выбор сборки")
        site.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://pytorch.org/get-started/locally/")))
        close = QPushButton("Закрыть")
        close.clicked.connect(self.accept)
        row.addWidget(site)
        row.addWidget(close)
        lay.addLayout(row)
        self._probe_timer = QTimer(self)
        self._probe_timer.timeout.connect(self._gpu_ready)
        self._fill()

    def _install(self):
        g = cached_gpu()
        if g is None:
            QMessageBox.information(self, "PyTorch с CUDA", "Ещё проверяю видеокарту - повторите через несколько секунд.")
            return
        if not g.get("found"):
            QMessageBox.information(self, "PyTorch с CUDA", "Видеокарта Nvidia не найдена (nvidia-smi недоступен). "
                                    "Ставить сборку с CUDA нет смысла.")
            return
        py = self.py.text().strip()
        if not py:
            QMessageBox.warning(self, "PyTorch с CUDA", "Укажите путь к Python.")
            return
        self.install_btn.setEnabled(False)
        self.log.setVisible(True)
        self.log.setPlainText("Подбираю подходящую сборку PyTorch…")
        __import__('PySide6.QtWidgets', fromlist=['x']).QApplication.processEvents()
        plan = torch_cuda_plan(g.get("cuda", ""))
        if not plan["ok"]:
            self.log.appendPlainText(plan["reason"])
            self.install_btn.setEnabled(True)
            return
        cmd = f"{py} {' '.join(plan['uninstall'])}\n{py} {' '.join(plan['install'])}"
        if QMessageBox.question(self, "PyTorch с CUDA", f"Будет установлена сборка <b>{plan['tag']}</b> (подходит к вашему драйверу, CUDA до {g['cuda']}).\n\n"
                                f"Команды:\n{cmd}\n\nСкачивается 2-3 ГБ, версия без GPU будет заменена. Продолжить?") != QMessageBox.Yes:
            self.install_btn.setEnabled(True)
            self.log.setVisible(False)
            return
        self._steps = [(py, plan["uninstall"]), (py, plan["install"]),
                       (py, ["-c", "import torch;print('torch', torch.__version__, '| CUDA доступна:', torch.cuda.is_available(), "
                                   "'|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"])]
        self._next_step()

    def _next_step(self):
        if not self._steps:
            self.install_btn.setEnabled(True)
            ok = "CUDA доступна: True" in self._raw[-600:]
            self.log.appendPlainText("\nГотово: видеокарта доступна для обучения." if ok else
                                     "\nВнимание: установка завершена, но CUDA недоступна. Перезапустите компьютер или обновите драйвер Nvidia.")
            return
        py, args = self._steps.pop(0)
        self.log.appendPlainText("\n$ " + py + " " + " ".join(args))
        self.proc = QProcess(self)
        env = paths.child_qenv()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._on_out)
        self.proc.finished.connect(lambda code, _s: self._next_step() if (code == 0 or "uninstall" in " ".join(args)) else self._failed(code))
        with paths.child_launch():           # без каталога DLL приложения (иначе Python падает с 0xC0000005)
            self.proc.start(py, args)
            self.proc.waitForStarted(8000)

    def _on_out(self):
        text = textio.decode_stream(self.proc, self.proc.readAllStandardOutput())
        self._raw += text
        self.log.appendPlainText(text.rstrip())

    def _failed(self, code):
        self._steps = []
        self.install_btn.setEnabled(True)
        self.log.appendPlainText(f"\nОшибка: команда завершилась с кодом {code}. Если пакет не удалился или не скачался - повторите позже "
                                 "или выполните команды вручную.")

    def reject(self):
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            if QMessageBox.question(self, "Установка идёт", "Установка ещё не завершена. Прерывание может оставить окружение Python в "
                                    "неполном состоянии (потом пригодится повторная установка). Прервать?") != QMessageBox.Yes:
                return
            self.proc.kill()
            self.proc.waitForFinished(2000)
        super().reject()

    def _gpu_ready(self):
        if cached_gpu() is not None:
            self._probe_timer.stop()
            self._fill()

    def _fill(self):
        g = cached_gpu()
        if g is None:                                  # nvidia-smi - в фоне, окно не зависает
            self.view.setHtml(cards_html([("info", "Проверяю видеокарту…", "Запрашиваю nvidia-smi, это займёт секунду.")]))
            # The probe only updates the cache. It never keeps Qt widgets or a QThread alive.
            Thread(target=detect_gpu, daemon=True).start()
            self._probe_timer.start(100)
            return
        cards = []
        if g.get("found"):
            cards.append(("ok", f"Найдена видеокарта Nvidia: {g['name']}",
                          f"Память {g['mem']}, драйвер {g['driver']}, поддерживаемая версия CUDA до {g['cuda']}."))
            cards.append(("warn", "Но обучение может идти на процессоре",
                          "Обычная установка <code>pip install ultralytics</code> на Windows ставит PyTorch <b>без поддержки видеокарты</b> "
                          "(в названии версии есть <code>+cpu</code>). Проверка: в окне «Обучение» нажмите «Проверить» - должно быть "
                          "«CUDA доступна: True»."))
            cards.append(("info", "Как включить видеокарту",
                          "1. Откройте страницу выбора сборки (кнопка внизу): Stable → Windows → Pip → Python → <b>CUDA</b> "
                          f"(выберите версию не выше {g['cuda']}).<br>"
                          "2. Сайт покажет команду вида <code>pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX</code>.<br>"
                          "3. Сначала удалите CPU-версию: <code>pip uninstall -y torch torchvision</code>, затем выполните команду с сайта "
                          "в том же Python, который указан в окне «Обучение».<br>"
                          "4. В «Обучении» нажмите «Проверить» - убедитесь, что CUDA доступна. Дальше YOLO сама использует видеокарту "
                          "(batch можно увеличить до 32-64 или поставить -1)."))
        else:
            cards.append(("info", "Видеокарта Nvidia не найдена",
                          "Команда <code>nvidia-smi</code> недоступна: либо видеокарты Nvidia нет, либо не установлен драйвер. "
                          "Обучение пойдёт на процессоре - для небольших датасетов (до нескольких сотен картинок, модель n) это терпимо."))
            cards.append(("info", "Бесплатные варианты с GPU",
                          "<b>Google Colab</b> и <b>Kaggle Notebooks</b> дают бесплатную видеокарту. Экспортируйте датасет из IDE (формат Ultralytics), "
                          "загрузите папку вместе с <code>train.py</code> и запустите там <code>python train.py</code>; готовый <code>best.pt</code> "
                          "скачайте обратно и откройте результаты в IDE.<br>AMD/Intel: возможны OpenVINO (Intel) и DirectML, но "
                          "обучение на них менее надёжно - для обучения проще Nvidia или облако."))
        self.view.setHtml(cards_html(cards))


# --------------------------------------------------------------------------- примеры кода
SNIPPET_DETECT_PY = '# Запуск ONNX-модели YOLO без PyTorch: детекция, сегментация, повёрнутые рамки, ключевые точки, классификация.\n# Задача, названия классов и размер входа читаются из самой модели.\n#   pip install onnxruntime opencv-python numpy\n#   python detect.py photo.jpg\nimport ast\nimport sys\n\nimport cv2\nimport numpy as np\nimport onnxruntime as ort\n\nMODEL = "@MODEL@"\nNAMES = @NAMES@                                  # запасной список: если в модели записаны названия, берутся они\nCONF, IOU = 0.25, 0.45\n\nwith open(MODEL, "rb") as f:                      # через байты: работает и с кириллицей в пути\n    sess = ort.InferenceSession(f.read(), providers=["CPUExecutionProvider"])\ninp = sess.get_inputs()[0]\nSIZE = tuple(inp.shape[2:4]) if all(isinstance(v, int) for v in inp.shape[2:4]) else (@IMGSZ@, @IMGSZ@)\nmeta = sess.get_modelmeta().custom_metadata_map or {}\nTASK = meta.get("task")\nif "names" in meta:\n    _n = ast.literal_eval(meta["names"])\n    NAMES = [_n[k] for k in sorted(_n)] if isinstance(_n, dict) else list(_n)\nKPT = tuple(ast.literal_eval(meta["kpt_shape"])) if "kpt_shape" in meta else (17, 3)\n\n\ndef letterbox(img, size):\n    h, w = img.shape[:2]\n    r = min(size / h, size / w)\n    nh, nw = int(round(h * r)), int(round(w * r))\n    canvas = np.full((size, size, 3), 114, np.uint8)\n    top, left = (size - nh) // 2, (size - nw) // 2\n    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))\n    return canvas, r, left, top\n\n\ndef mask_polygon(coef, protos, box, lbinfo, wh):\n    """Контур маски объекта (сегментация): коэффициенты x прототипы -> сигмоида -> обрезка по рамке -> контур."""\n    left, top, r = lbinfo\n    W, H = wh\n    nm, mh, mw = protos.shape\n    m = 1.0 / (1.0 + np.exp(-(coef @ protos.reshape(nm, -1)).reshape(mh, mw)))\n    m = cv2.resize(m, (SIZE[1], SIZE[0]))\n    x1, y1, x2, y2 = [max(0, int(round(v))) for v in box]\n    crop = np.zeros_like(m)\n    crop[y1:y2, x1:x2] = m[y1:y2, x1:x2]\n    nw, nh = int(round(W * r)), int(round(H * r))\n    crop = crop[int(round(top)):int(round(top)) + nh, int(round(left)):int(round(left)) + nw]\n    if crop.size == 0:\n        return None\n    mask = (cv2.resize(crop, (W, H)) > 0.5).astype(np.uint8)\n    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)\n    if not cnts:\n        return None\n    c = max(cnts, key=cv2.contourArea)\n    c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True)\n    return [(float(x), float(y)) for x, y in c.reshape(-1, 2)] if len(c) >= 3 else None\n\n\ndef detect(img):\n    """-> список словарей: name, conf, box (x1, y1, x2, y2) и, смотря по задаче, polygon / points."""\n    H, W = img.shape[:2]\n    lb, r, left, top = letterbox(img, SIZE[0])\n    blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (SIZE[1], SIZE[0]), swapRB=True).astype(np.float32)\n    outs = sess.run(None, {inp.name: blob})\n    task = TASK or ("segment" if len(outs) > 1 and outs[1].ndim == 4 else "classify" if outs[0].ndim == 2 else "detect")\n    nm = lambda c: NAMES[c] if 0 <= c < len(NAMES) else str(c)  # noqa: E731\n    if task == "classify":\n        p = outs[0].reshape(-1)\n        k = int(p.argmax())\n        return [{"name": nm(k), "conf": float(p[k]), "box": (0, 0, W, H)}] if p[k] >= CONF else []\n    o = outs[0][0]\n    protos = outs[1][0] if task == "segment" else None\n    extra = {"segment": protos.shape[0] if protos is not None else 32, "pose": KPT[0] * KPT[1], "obb": 1}.get(task, 0)\n    chan = 4 + len(NAMES) + extra\n    if o.shape[0] == chan and o.shape[1] != chan:\n        o = o.T                                   # (4 + классы + доп., кандидаты) -> (кандидаты, ...)\n    elif o.shape[1] != chan and o.shape[0] < o.shape[1]:\n        o = o.T\n    n_cls = o.shape[1] - 4 - extra\n    sc = o[:, 4:4 + n_cls]\n    cls, conf = sc.argmax(1), sc.max(1)\n    keep = conf >= CONF\n    o, cls, conf = o[keep], cls[keep], conf[keep]\n    if not len(o):\n        return []\n    cx, cy, w, h = o[:, 0], o[:, 1], o[:, 2], o[:, 3]\n    off = cls * 10000.0                           # NMS отдельно по классам\n    if task == "obb":\n        rects = [((float(x + oo), float(y)), (float(a), float(b)), float(np.degrees(t))) for x, y, a, b, t, oo in zip(cx, cy, w, h, o[:, 4 + n_cls], off)]\n        idx = cv2.dnn.NMSBoxesRotated(rects, conf.astype(float).tolist(), CONF, IOU)\n    else:\n        rects = [[float(x - a / 2 + oo), float(y - b / 2), float(a), float(b)] for x, y, a, b, oo in zip(cx, cy, w, h, off)]\n        idx = cv2.dnn.NMSBoxes(rects, conf.astype(float).tolist(), CONF, IOU)\n    result = []\n    for k in np.array(idx).reshape(-1).astype(int):\n        x1, y1, x2, y2 = cx[k] - w[k] / 2, cy[k] - h[k] / 2, cx[k] + w[k] / 2, cy[k] + h[k] / 2\n        d = {"name": nm(int(cls[k])), "conf": float(conf[k]), "box": ((x1 - left) / r, (y1 - top) / r, (x2 - left) / r, (y2 - top) / r)}\n        if task == "segment":\n            d["polygon"] = mask_polygon(o[k, 4 + n_cls:], protos, (x1, y1, x2, y2), (left, top, r), (W, H))\n        elif task == "pose":\n            kp = o[k, 4 + n_cls:].reshape(KPT)\n            d["points"] = [((x - left) / r, (y - top) / r, float(v[0]) if len(v) else 1.0) for x, y, *v in kp]\n        elif task == "obb":\n            q = cv2.boxPoints(((float(cx[k]), float(cy[k])), (float(w[k]), float(h[k])), float(np.degrees(o[k, 4 + n_cls]))))\n            d["polygon"] = [((x - left) / r, (y - top) / r) for x, y in q]\n            xs, ys = [p[0] for p in d["polygon"]], [p[1] for p in d["polygon"]]\n            d["box"] = (min(xs), min(ys), max(xs), max(ys))\n        result.append(d)\n    return result\n\n\ndef draw(img, dets):\n    for d in dets:\n        x1, y1, x2, y2 = [int(v) for v in d["box"]]\n        if d.get("polygon"):\n            cv2.polylines(img, [np.array(d["polygon"], np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)\n        else:\n            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)\n        for x, y, v in d.get("points", []):\n            if v >= 0.5:\n                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)\n        cv2.putText(img, f"{d[\'name\']} {d[\'conf\']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)\n    return img\n\n\nif __name__ == "__main__":\n    img = cv2.imread(sys.argv[1])\n    dets = detect(img)\n    for d in dets:\n        print(d["name"], round(d["conf"], 2), [round(v) for v in d["box"]])\n    cv2.imwrite("result.jpg", draw(img, dets))\n'


def snippets(weights_name: str, names: list[str], imgsz: int = 640) -> dict[str, str]:
    base = weights_name.rsplit(".", 1)[0]
    ultra = f'''# pip install ultralytics
from ultralytics import YOLO

model = YOLO("{weights_name}")                 # .pt или .onnx
results = model.predict("photo.jpg", conf=0.25, imgsz={imgsz})
for r in results:
    if r.probs is not None:                    # классификация: класс всего кадра
        print(model.names[int(r.probs.top1)], round(float(r.probs.top1conf), 2))
    elif r.obb is not None:                    # повёрнутые рамки
        for b in r.obb:
            print(model.names[int(b.cls)], round(float(b.conf), 2), b.xyxyxyxy[0].tolist())
    else:                                      # рамки (для сегментации маски - r.masks.xy, для поз точки - r.keypoints.xy)
        for b in r.boxes:
            print(model.names[int(b.cls)], round(float(b.conf), 2), [round(v) for v in b.xyxy[0].tolist()])
    r.save("result.jpg")                      # картинка с нарисованными результатами
'''
    cv = SNIPPET_DETECT_PY.replace("@MODEL@", base + ".onnx").replace("@NAMES@", repr(list(names))).replace("@IMGSZ@", str(imgsz))
    cam = '''# Камера в реальном времени (на базе detect.py из соседней вкладки).   Выход - клавиша Q
import cv2
from detect import detect, draw

cap = cv2.VideoCapture(0)
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("model", draw(frame, detect(frame)))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
'''
    return {"Python · ultralytics": ultra, "Python · ONNX (onnxruntime)": cv, "Python · камера": cam}


class CodeSnippetsDialog(QDialog):
    def __init__(self, weights_name: str, names: list[str], imgsz: int = 640, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Примеры кода для запуска модели")
        self.resize(860, 640)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Готовые скрипты: скопируйте, положите рядом с файлом модели и запустите. Названия классов подставлены "
                             "из вашего проекта."))
        self.tabs = QTabWidget()
        self.boxes: dict[str, QPlainTextEdit] = {}
        for title, code in snippets(weights_name, names, imgsz).items():
            w = QWidget()
            v = QVBoxLayout(w)
            ed = QPlainTextEdit(code)
            ed.setReadOnly(True)
            ed.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
            b = QPushButton("Скопировать")
            b.clicked.connect(lambda _=False, e=ed: QGuiApplication.clipboard().setText(e.toPlainText()))
            v.addWidget(ed, 1)
            v.addWidget(b)
            self.tabs.addTab(w, title)
            self.boxes[title] = ed
        lay.addWidget(self.tabs, 1)
        note = QLabel("<span style='color:#8b92a1'>Для C++, C#, Java и мобильных платформ используйте тот же ONNX-файл: "
                      "алгоритм подготовки картинки (letterbox, нормализация 0..1, RGB) и разбора ответа (кандидаты → NMS, маски, точки) "
                      "остаётся тем же, что в скрипте на вкладке ONNX.</span>")
        note.setWordWrap(True)
        lay.addWidget(note)


# --------------------------------------------------------------------------- PyTorch с CUDA
CUDA_TAGS = [130, 129, 128, 126, 124, 121, 118]          # индексы https://download.pytorch.org/whl/cuNNN


def parse_cuda(v: str) -> int:
    """'12.8' -> 128, '13.0' -> 130; 0 при ошибке."""
    m = re.match(r"(\d+)\.(\d+)", v or "")
    return int(m.group(1)) * 10 + int(m.group(2)) if m else 0


def probe_index(tag: int, timeout: float = 15.0) -> bool:
    import urllib.request
    try:
        req = urllib.request.Request(f"https://download.pytorch.org/whl/cu{tag}/torch/", method="HEAD",
                                     headers={"User-Agent": "mlide-cuda-helper"})
        return urllib.request.urlopen(req, timeout=timeout).status == 200
    except Exception:
        return False


def torch_cuda_plan(driver_cuda: str, probe=probe_index) -> dict:
    """Какую сборку PyTorch ставить: самая новая из существующих, не выше версии CUDA, которую поддерживает драйвер."""
    limit = parse_cuda(driver_cuda)
    if not limit:
        return {"ok": False, "reason": "Не удалось определить версию CUDA драйвера (nvidia-smi)."}
    for tag in CUDA_TAGS:
        if tag <= limit and probe(tag):
            url = f"https://download.pytorch.org/whl/cu{tag}"
            return {"ok": True, "tag": f"cu{tag}", "index": url,
                    "uninstall": ["-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"],
                    "install": ["-m", "pip", "install", "torch", "torchvision", "--index-url", url]}
    return {"ok": False, "reason": f"Для CUDA {driver_cuda} не нашлось подходящей сборки PyTorch. Обновите драйвер Nvidia."}


# --------------------------------------------------------------------------- проверка обновлений
def _update_job(latest, asset, destination, stop, state):
    """Run network I/O without retaining Qt objects from the application."""
    if destination is None:
        state["result"] = updates.check(__version__)
        return

    def report(done, total):
        state["progress"] = done / total

    try:
        updates.download_update(latest, asset, destination, progress=report, cancel=stop.is_set, timeout=8)
    except Exception as error:
        result = {"status": "cancelled"} if stop.is_set() else {"status": "error", "error": str(error)}
    else:
        result = {"status": "saved", "path": destination}
    state["result"] = result


class _UpdateWorker(QObject):
    done = Signal(dict)
    progress = Signal(float)

    def __init__(self, latest=None, asset=None, destination=None):
        super().__init__(QGuiApplication.instance())
        self.latest, self.asset, self.destination = latest, asset, destination
        self._stop = Event()
        self._state = {}
        self._last_progress = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)

    def start(self):
        QGuiApplication.instance().aboutToQuit.connect(self.shutdown)
        self._timer.start(40)
        Thread(target=_update_job, args=(self.latest, self.asset, self.destination, self._stop, self._state),
               daemon=True).start()

    def requestInterruption(self):
        self._stop.set()

    def shutdown(self):
        self.requestInterruption()
        self._timer.stop()
        self.deleteLater()

    def _poll(self):
        result = self._state.get("result")
        progress = self._state.get("progress")
        if progress is not None and progress != self._last_progress:
            self._last_progress = progress
            self.progress.emit(progress)
        if result is not None:
            self._timer.stop()
            self.done.emit(result)
            self.deleteLater()


def start_update_check(on_result):
    worker = _UpdateWorker()
    worker.done.connect(on_result)
    worker.start()
    return worker


@contextmanager
def _locked_update_file(path):
    """Open the installer for reading, denying writes and renames through the launch."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel.CreateFileW
    create_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create_file.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL.
    handle = create_file(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        close_handle(handle)
        raise
    with os.fdopen(descriptor, "rb") as file:
        yield file


def launch_update_installer(installer, installation_dir, portable, latest, asset):
    if sys.platform != "win32":
        raise OSError(T("Установщик обновления доступен для Windows."))
    installer = installer.resolve(strict=True)
    args = []
    if installation_dir is not None:
        language = "russian" if lang() == "ru" else "english"
        args = ["/MLIDE_UPDATE=1", "/SILENT", "/SP-", "/NORESTART", f"/LANG={language}",
                f"/MLIDE_PID={os.getpid()}", f"/DIR={installation_dir}"]
        if portable:
            args += ["/MLIDE_PORTABLE_UPDATE=1", "/CURRENTUSER"]
    from os import startfile
    reset_key = "PYINSTALLER_RESET_ENVIRONMENT"
    previous = os.environ.get(reset_key)
    with _locked_update_file(installer) as file:
        if not updates.verify_update_stream(latest, asset, file):
            raise OSError(T("Скачанный файл изменён или удалён. Скачайте его снова."))
        os.environ[reset_key] = "1"
        try:
            with paths.child_launch():
                startfile(str(installer), "open", subprocess.list2cmdline(args), str(installer.parent))
        finally:
            if previous is None:
                os.environ.pop(reset_key, None)
            else:
                os.environ[reset_key] = previous


def _update_destination(asset):
    cache = QStandardPaths.writableLocation(QStandardPaths.CacheLocation)
    root = paths.portable_root() or (Path(cache) if cache else Path.home() / ".mlide")
    folder = root / "updates"
    folder.mkdir(parents=True, exist_ok=True)
    cutoff = time() - 7 * 86400
    try:
        for path in folder.iterdir():
            if path.name != "ML IDE Update.exe" and not re.fullmatch(
                    r"ML-IDE-[0-9.]+-setup-[0-9a-f]{16}\.exe|\.mlide-update-[\w-]+\.part", path.name):
                continue
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass
    except OSError:
        pass
    return folder / f"{Path(asset['name']).stem}-{asset['digest'][7:23]}.exe"


class UpdateDialog(QDialog):
    def __init__(self, parent=None, *, result=None, startup=False, apply_update=None):
        super().__init__(parent)
        self.setWindowTitle("Проверка обновлений")
        self.resize(620, 420)
        self.url = ""
        self.worker = self.download_worker = None
        self.latest = self.asset = self.saved_path = None
        self.apply_update = apply_update
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(T("Установленная версия: <b>") + f"{__version__}</b>"))
        self.view = QTextBrowser()
        self.view.setPlainText(T("Проверяю обновления…"))
        lay.addWidget(self.view, 1)
        self.progress = QProgressBar()
        self.progress.hide()
        lay.addWidget(self.progress)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.hide()
        lay.addWidget(self.status)
        row = QHBoxLayout()
        self.open_btn = QPushButton("Открыть страницу релиза")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.url)))
        row.addWidget(self.open_btn)
        row.addStretch(1)
        self.download_btn = QPushButton("Скачать обновление")
        self.download_btn.setProperty("primary", True)
        self.download_btn.hide()
        self.download_btn.clicked.connect(self._download_or_open)
        row.addWidget(self.download_btn)
        close = QPushButton("Позже" if startup else "Закрыть")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        lay.addLayout(row)
        if result is None:
            self.worker = start_update_check(self._done)
        else:
            self._done(result)

    def _done(self, r):
        self.worker = None
        if r["status"] == "error":
            self.view.setHtml(cards_html([("warn", T("Не удалось проверить"),
                                          T("Нет связи с GitHub или он не ответил.") + f"<br><code>{escape(r['error'])}</code>")]))
            return
        lt = r["latest"]
        tag = lt["tag"]
        self.url = f"https://github.com/{updates.REPO}/releases/tag/{tag}" if re.fullmatch(r"v[0-9]+(?:\.[0-9]+)+", tag) else updates.PAGE
        self.open_btn.setEnabled(True)
        if r["status"] == "current":
            self.view.setHtml(cards_html([("ok", T("У вас последняя версия"),
                                           T("Последний релиз на GitHub: ") + escape(tag) + ".")]))
            return
        self.latest = lt
        self.asset = updates.select_asset(lt)
        self.download_btn.setVisible(self.asset is not None)
        notes = re.sub(r"\[([^\]\n]+)\]\(https?://[^)\n]+\)", r"\1", lt["body"].strip()[:5000])
        notes = re.sub(r"(?m)^#{1,6}\s+", "", notes).replace("**", "").replace("`", "")
        detail = (f"{escape(self.asset['name'])} ({self.asset['size'] / 1048576:.0f} {T('МБ')})"
                  if self.asset else T("Загрузка доступна на странице релиза."))
        # Translate the interface labels and keep the release author's text as written.
        self.view.document().setHtml(cards_html([
            ("ok", T("Доступна новая версия ") + escape(tag), detail),
            ("info", T("Что нового"), escape(notes).replace("\n", "<br>") or T("См. страницу релиза.")),
        ]))

    def _download_or_open(self):
        if self.download_worker is not None:
            self.download_worker.requestInterruption()
            self.download_btn.setEnabled(False)
            return
        if self.saved_path is not None:
            self._open_saved_update()
            return
        try:
            destination = _update_destination(self.asset)
        except OSError as error:
            self.status.setText(T("Не удалось скачать обновление.") + " " + str(error))
            self.status.show()
            return
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText(T("Скачиваю обновление…"))
        self.status.show()
        self.download_btn.setText(T("Отменить загрузку"))
        worker = self.download_worker = _UpdateWorker(self.latest, self.asset, destination)
        worker.progress.connect(self._download_progress)
        worker.done.connect(self._download_done)
        worker.start()

    def _download_progress(self, fraction):
        self.progress.setValue(round(fraction * 100))

    def _download_done(self, result):
        self.download_worker = None
        self.download_btn.setEnabled(True)
        self.progress.hide()
        if result["status"] == "saved":
            self.saved_path = result["path"]
            self.download_btn.setText(T("Установить обновление"))
            self.status.setText(T("Файл скачан и проверен.") + " " +
                                T("ML IDE закроется и запустится снова после обновления."))
        else:
            self.download_btn.setText(T("Скачать обновление"))
            self.status.setText(T("Загрузка отменена.") if result["status"] == "cancelled" else
                                T("Не удалось скачать обновление.") + " " + T(result["error"]))

    def _open_saved_update(self):
        if not updates.verify_update(self.latest, self.asset, self.saved_path):
            self.saved_path = None
            self.download_btn.setText(T("Скачать обновление"))
            self.status.setText(T("Скачанный файл изменён или удалён. Скачайте его снова."))
            return
        if self.apply_update is not None:
            self.apply_update(self.saved_path, self.latest, self.asset)

    def reject(self):
        for worker in (self.worker, self.download_worker):
            if worker is not None:
                worker.requestInterruption()
        super().reject()
