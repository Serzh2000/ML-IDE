"""Вспомогательные окна: помощь с видеокартой (CUDA) и примеры кода для запуска обученной модели."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from threading import Thread

from PySide6.QtCore import QProcess, QProcessEnvironment, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QTabWidget,
                               QTextBrowser, QVBoxLayout, QWidget)

from .. import paths, textio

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
class _UpdateWorker(QThread):
    done = Signal(dict)

    def run(self):
        from .. import __version__, updates
        self.done.emit(updates.check(__version__))


class UpdateDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        from .. import __version__
        self.setWindowTitle("Проверка обновлений")
        self.resize(560, 360)
        self.url = ""
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Установленная версия: <b>{__version__}</b>. Проверка выполняется только по этой кнопке: "
                             "программа делает один обычный запрос к GitHub и ничего о вас не отправляет."))
        lay.itemAt(0).widget().setWordWrap(True)
        self.view = QTextBrowser()
        self.view.setHtml("<p>Проверяю…</p>")
        lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.open_btn = QPushButton("Открыть страницу релиза")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.url)))
        close = QPushButton("Закрыть")
        close.clicked.connect(self.accept)
        row.addWidget(self.open_btn)
        row.addWidget(close)
        lay.addLayout(row)
        self.worker = _UpdateWorker()
        self.worker.done.connect(self._done)
        self.worker.start()

    def _done(self, r):
        if r["status"] == "error":
            self.view.setHtml(cards_html([("warn", "Не удалось проверить", f"Нет связи с GitHub или он не ответил.<br><code>{r['error']}</code>")]))
            return
        lt = r["latest"]
        self.url = lt["url"]
        self.open_btn.setEnabled(True)
        notes = re.sub(r"<[^>]+>", "", lt["body"] or "").strip().replace("\n", "<br>")[:1500]
        if r["status"] == "new":
            assets = "<br>".join(f"{a['name']} ({a['size'] / 1048576:.0f} МБ)" for a in lt["assets"])
            self.view.setHtml(cards_html([("ok", f"Доступна новая версия {lt['tag']}", (assets + "<br><br>" if assets else "") + notes),
                                          ("info", "Как обновиться", "Скачайте установщик или архив на странице релиза и установите поверх: проекты и настройки сохранятся.")]))
        else:
            self.view.setHtml(cards_html([("ok", "У вас последняя версия", f"Последний релиз на GitHub: {lt['tag']}.")]))

    def reject(self):
        if self.worker.isRunning():
            self.worker.wait(3000)
        super().reject()
