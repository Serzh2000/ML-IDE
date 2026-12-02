"""Computer-assisted labeling: YOLO ONNX (no torch needed), Ultralytics .pt, GrabCut smart polygon."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    cls: int
    conf: float
    box: tuple                      # x1,y1,x2,y2 in image pixels
    poly: list | None = None        # optional segmentation polygon (или 4 угла повёрнутой рамки при obb=True)
    name: str | None = None
    kps: list | None = None         # ключевые точки [[x, y, v], ...] (pose)
    obb: bool = False               # poly - повёрнутая рамка
    is_cls: bool = False            # результат классификации всего кадра (box - весь кадр, не объект)


class Cancelled(RuntimeError):
    """Операция прервана пользователем."""


def _letterbox(img, size):
    """size - число (квадрат) или (высота, ширина). Возвращает (холст высота x ширина, r, left, top)."""
    sh, sw = (size, size) if isinstance(size, (int, np.integer)) else (int(size[0]), int(size[1]))
    h, w = img.shape[:2]
    r = min(sh / h, sw / w)
    nh, nw = min(sh, max(1, int(round(h * r)))), min(sw, max(1, int(round(w * r))))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (sh - nh) // 2, (sw - nw) // 2
    canvas = np.full((sh, sw, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def _center_crop_resize(img, size):
    """Классификация как в Ultralytics: масштаб по меньшей стороне + центральная обрезка до (высота, ширина)."""
    sh, sw = size
    h, w = img.shape[:2]
    r = max(sh / h, sw / w)
    nh, nw = max(sh, int(round(h * r))), max(sw, int(round(w * r)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (nh - sh) // 2, (nw - sw) // 2
    return resized[top:top + sh, left:left + sw]


def _read_varint(f):
    shift = val = 0
    while True:
        b = f.read(1)
        if not b:
            raise EOFError
        val |= (b[0] & 0x7F) << shift
        if not b[0] & 0x80:
            return val
        shift += 7
        if shift > 70:
            raise ValueError("bad varint")


def onnx_metadata(path) -> dict:
    """custom_metadata_map модели ONNX без создания сессии: разбор protobuf с пропуском больших полей (граф весов не читается)."""
    meta = {}
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        while f.tell() < size:
            tag = _read_varint(f)
            fno, wt = tag >> 3, tag & 7
            if wt == 0:
                _read_varint(f)
            elif wt == 1:
                f.seek(8, 1)
            elif wt == 5:
                f.seek(4, 1)
            elif wt == 2:
                ln = _read_varint(f)
                if fno == 14 and ln < 1 << 24:                     # ModelProto.metadata_props (StringStringEntryProto)
                    buf = f.read(ln)
                    key = val = ""
                    pos = 0
                    while pos < len(buf):
                        t = buf[pos]
                        pos += 1
                        l2 = 0
                        sh_ = 0
                        while True:
                            c = buf[pos]
                            pos += 1
                            l2 |= (c & 0x7F) << sh_
                            sh_ += 7
                            if not c & 0x80:
                                break
                        s = buf[pos:pos + l2].decode("utf-8", "replace")
                        pos += l2
                        if t >> 3 == 1:
                            key = s
                        elif t >> 3 == 2:
                            val = s
                    meta[key] = val
                else:
                    f.seek(ln, 1)
            else:
                raise ValueError("unsupported wire type")
    return meta


def _parse_names(meta):
    import ast
    try:
        nm = ast.literal_eval(meta["names"]) if "names" in meta else None
        if isinstance(nm, dict):
            return [str(nm[k]) for k in sorted(nm)]
        if isinstance(nm, (list, tuple)):
            return [str(x) for x in nm]
    except Exception:  # noqa
        pass
    return None


def _round32(v):
    return max(32, int(-(-int(v) // 32) * 32))


class OnnxYolo:
    """YOLO ONNX (Ultralytics v5/v8/v9/v11/v12, end-to-end v10/v26): детекция, сегментация, повёрнутые рамки, ключевые точки, классификация.

    Задача и классы берутся из метаданных ONNX (их пишет экспорт Ultralytics: task, names, kpt_shape, imgsz); если метаданных нет,
    задача определяется по числу и форме выходов. Размер входа - тот, что зашит в модель при экспорте (а не из поля в окне):
    несовпадение размера раньше ломало разбор выходов.
    """

    def __init__(self, path, imgsz=640):
        import ast
        import os
        import onnxruntime as ort
        p = Path(str(path))
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 2) - 1))     # оставляем ядро интерфейсу
        # внешние веса (.onnx_data / .data рядом): грузим по пути, иначе ORT не найдёт данные; иначе байтами (кириллица в пути)
        ext = any(q.exists() for q in (p.with_name(p.name + "_data"), p.with_suffix(".data")))
        src = str(p) if ext else None
        if src is None:
            with open(p, "rb") as f:
                src = f.read()
        avail = set(ort.get_available_providers())
        provs = [x for x in ("CUDAExecutionProvider", "DmlExecutionProvider") if x in avail]
        self.provider = "CPUExecutionProvider"
        self.sess = None
        for pv in provs:
            try:
                so2 = ort.SessionOptions()
                so2.log_severity_level = 3
                so2.intra_op_num_threads = so.intra_op_num_threads
                if pv == "DmlExecutionProvider":
                    so2.enable_mem_pattern = False
                    so2.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.sess = ort.InferenceSession(src, so2, providers=[pv, "CPUExecutionProvider"])
                self.provider = pv
                break
            except Exception:  # noqa
                self.sess = None
        if self.sess is None:
            self.sess = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.fp16 = inp.type == "tensor(float16)"
        meta = {}
        try:
            meta = dict(self.sess.get_modelmeta().custom_metadata_map or {})
        except Exception:  # noqa
            pass
        shp = list(inp.shape)
        self.nhwc = False
        if len(shp) == 4 and shp[3] in (1, 3) and shp[1] not in (1, 3) and isinstance(shp[1], int):
            self.nhwc = True                                       # вход (1, H, W, C)
            hs, ws = shp[1], shp[2]
        else:
            hs, ws = (shp[2], shp[3]) if len(shp) == 4 else (None, None)
        if isinstance(hs, int) and isinstance(ws, int) and hs > 0 and ws > 0:
            self.size = (int(hs), int(ws))
        else:                                                       # динамический вход: imgsz из метаданных, иначе из окна; кратно 32
            ms = None
            try:
                v = ast.literal_eval(meta["imgsz"]) if "imgsz" in meta else None
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    ms = (_round32(v[0]), _round32(v[1]))
                elif isinstance(v, int):
                    ms = (_round32(v), _round32(v))
            except Exception:  # noqa
                ms = None
            self.size = ms or (_round32(imgsz), _round32(imgsz))
        self.imgsz = self.size[0]
        self.task = (meta.get("task") or "").lower() or None
        model_id = " ".join((meta.get("head", ""), meta.get("description", ""))).lower().replace("-", "")
        self.rtdetr = self.task == "detect" and "rtdetr" in model_id
        self.end2end = meta.get("end2end", "").strip().lower() == "true"
        try:
            args = ast.literal_eval(meta.get("args", "{}"))
        except (SyntaxError, TypeError, ValueError):
            args = {}
        self.nms_in_graph = isinstance(args, dict) and args.get("nms") is True
        self.names = _parse_names(meta)
        try:
            o0s = self.sess.get_outputs()[0].shape
            nout = len(self.sess.get_outputs())
        except Exception:  # noqa
            o0s, nout = [], 0
        self._cls_pre = self.task == "classify" or (self.task is None and nout == 1 and len(o0s) == 2)
        self.kpt_shape = None
        try:
            ks = ast.literal_eval(meta["kpt_shape"]) if "kpt_shape" in meta else None
            if ks and len(ks) == 2:
                self.kpt_shape = (int(ks[0]), int(ks[1]))
        except Exception:  # noqa
            pass

    # ------------------------------------------------------------------ разбор
    def _kind(self, outs):
        """det | seg | pose | obb | cls | e2e - по метаданным, а при их отсутствии по выходам."""
        o0 = outs[0]
        if self.task in ("segment", "pose", "obb", "classify", "detect"):
            kind = {"segment": "seg", "classify": "cls", "detect": "det"}.get(self.task, self.task)
        else:
            kind = None
        if kind is None:
            if len(outs) >= 2 and outs[1].ndim == 4:
                kind = "seg"
            elif o0.ndim == 2 and o0.shape[0] == 1 and o0.shape[1] <= 5000:
                kind = "cls"
            else:
                kind = "det"
        if kind == "det":                                         # end-to-end (v10/v26): (1, 300, 6), числа по строкам
            a = o0[0] if o0.ndim == 3 else o0
            if a.ndim == 2 and a.shape[1] in (6, 7) and a.shape[0] <= 1000 and a.shape[0] != a.shape[1]:
                kind = "e2e"
        return kind

    def _forward(self, img):
        sh, sw = self.size
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if self._cls_pre:                                          # классификация: масштаб + центральная обрезка, без серых полей
            lb, r, left, top = _center_crop_resize(img, (sh, sw)), 1.0, 0, 0
        elif self.rtdetr:                                          # RT-DETR uses scale-fill and normalized coordinates
            lb, r, left, top = cv2.resize(img, (sw, sh)), 1.0, 0, 0
        else:                                                       # сразу в (sh, sw): r/left/top согласованы с реальным входом
            lb, r, left, top = _letterbox(img, (sh, sw))
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (sw, sh), swapRB=True)
        if self.nhwc:
            blob = np.ascontiguousarray(blob.transpose(0, 2, 3, 1))
        blob = blob.astype(np.float16 if self.fp16 else np.float32)
        outs = [np.asarray(x, dtype=np.float32) if getattr(x, "dtype", None) == np.float16 else x
                for x in self.sess.run(None, {self.input_name: blob})]
        return outs, (r, left, top)

    def predict(self, img, conf=0.25, iou=0.45):
        if self.task == "semantic":
            raise ValueError("Для семантической модели выберите просмотр маски или оценку по пикселям.")
        H, W = img.shape[:2]
        outs, (r, left, top) = self._forward(img)
        if self.rtdetr:
            return self._rtdetr_detections(outs[0], conf, W, H)
        kind = self._kind(outs)
        if kind == "cls":
            p = np.asarray(outs[0]).reshape(-1)
            k = int(p.argmax())
            c = float(p[k])
            if c < conf:
                return []
            d = Detection(k, c, (0.0, 0.0, float(W), float(H)), None, self.names[k] if self.names and k < len(self.names) else None)
            d.is_cls = True
            return [d]
        o = np.asarray(outs[0])
        o = o[0] if o.ndim == 3 else o
        extra = 0
        protos = None
        if kind == "seg":
            protos = np.asarray(outs[1])[0]                       # (nm, mh, mw)
            extra = protos.shape[0]
        elif kind == "pose":
            ks = self.kpt_shape or (17, 3)
            extra = ks[0] * ks[1]
        elif kind == "obb":
            extra = 1
        chan = (4 + len(self.names) + extra) if self.names else None
        widths = (6, 7) if kind in ("det", "e2e") else (6 + extra,)
        row_shape = o.ndim == 2 and o.shape[1] in widths
        # Exported postprocessing may omit end2end metadata. A raw prediction
        # axis takes precedence for non-detection models when ambiguous.
        unambiguous_rows = row_shape and o.shape[0] <= 1000 and chan not in o.shape
        if self.end2end or self.nms_in_graph or kind == "e2e" or unambiguous_rows:
            if not row_shape:
                raise RuntimeError(f"Unsupported end-to-end ONNX prediction shape: {o.shape}")
            # Embedded NMS can pad unused rows with zeros.
            valid = (o[:, 4] >= conf) & (o[:, 4] > 0)
            return [self._decode_object(kind, int(row[5]), float(row[4]), row[:4], row[6:],
                                        protos, (left, top, r), (W, H)) for row in o[valid]]
        # какая ось - «каналы» (4 + классы + дополнительные), а какая - «якоря»: по известному числу каналов, иначе по меньшей оси
        # (правило «меньшая ось» одно подводит при очень малом входе и многих классах: якорей меньше, чем каналов)
        transposed = True
        if chan is not None and o.shape[0] == chan and o.shape[1] != chan:
            o = o.T
        elif chan is not None and o.shape[1] == chan:
            transposed = False
        elif o.shape[0] < o.shape[1]:
            o = o.T
        else:
            transposed = False
        C = o.shape[1]
        # старый формат YOLOv5/v7 (без метаданных, выход уже (якоря, 5 + классы)): есть столбец «объектность», оценка = объектность * класс
        v5 = (not transposed) and self.task is None and kind == "det" and not (chan is not None and C == chan)
        nc = C - 5 if v5 else C - 4 - extra
        if self.names and len(self.names) <= nc and kind in ("det", "obb"):
            nc = len(self.names)
        if nc <= 0:
            return []
        sc = o[:, 5:5 + nc] * o[:, 4:5] if v5 else o[:, 4:4 + nc]
        cid = sc.argmax(1)
        cf = sc.max(1)
        m = cf >= conf
        if not m.any():
            return []
        o, cid, cf = o[m], cid[m], cf[m]
        cx, cy, bw, bh = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
        off = cid.astype(np.float64) * 10000.0                    # NMS отдельно по классам
        if kind == "obb":
            ang = o[:, 4 + nc]
            rects = [((float(x), float(y)), (float(w), float(h)), float(np.degrees(a))) for x, y, w, h, a in zip(cx + off, cy, bw, bh, ang)]
            keep = cv2.dnn.NMSBoxesRotated(rects, cf.astype(float).tolist(), conf, iou)
        else:
            rects = [[float(x - w / 2 + oo), float(y - h / 2), float(w), float(h)] for x, y, w, h, oo in zip(cx, cy, bw, bh, off)]
            keep = cv2.dnn.NMSBoxes(rects, cf.astype(float).tolist(), conf, iou)
        keep = np.array(keep).reshape(-1).astype(int)
        res = []
        for k in keep[:300]:
            x, y, w, h = cx[k], cy[k], bw[k], bh[k]
            coords = (x, y, w, h) if kind == "obb" else (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            res.append(self._decode_object(kind, int(cid[k]), float(cf[k]), coords, o[k, 4 + nc:4 + nc + extra],
                                           protos, (left, top, r), (W, H)))
        return res

    def _rtdetr_detections(self, output, conf, width, height):
        rows = np.asarray(output)
        if rows.ndim != 3 or rows.shape[0] != 1:
            raise RuntimeError(f"Unsupported RT-DETR ONNX prediction shape: {rows.shape}")
        rows = rows[0]
        if rows.shape[1] == 6:
            scores, classes = rows[:, 4], rows[:, 5]
        elif self.names and rows.shape[1] == 4 + len(self.names) and len(self.names) != 2:
            # Earlier Ultralytics versions exported one score per class for every query.
            scores, classes = rows[:, 4:].max(axis=1), rows[:, 4:].argmax(axis=1)
        else:
            raise RuntimeError(f"Unsupported RT-DETR ONNX prediction shape: {rows.shape}")
        selected = np.flatnonzero((scores > conf) & np.isfinite(scores) & np.isfinite(classes))
        selected = selected[np.argsort(-scores[selected], kind="stable")[:300]]
        result = []
        for i in selected:
            x, y, w, h = rows[i, :4]
            if not np.isfinite(rows[i, :4]).all() or w <= 0 or h <= 0:
                continue
            box = ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
            result.append(self._mk(int(classes[i]), float(scores[i]), box, width, height))
        return result

    def predict_mask(self, img):
        """Return the semantic class ID of every pixel in the original image."""
        if self.task != "semantic":
            raise ValueError("Для оценки по пикселям нужна модель семантической сегментации.")
        outs, (ratio, left, top) = self._forward(img)
        sh, sw = self.size
        height, width = img.shape[:2]
        bottom = top + min(sh, max(1, round(height * ratio)))
        right = left + min(sw, max(1, round(width * ratio)))

        def resize_plane(plane, interpolation):
            plane = np.asarray(plane, dtype=np.float32)
            if plane.shape != (sh, sw):
                plane = cv2.resize(plane, (sw, sh), interpolation=interpolation)
            unpadded = plane[top:bottom, left:right]
            return cv2.resize(unpadded, (width, height), interpolation=interpolation)

        values = np.asarray(outs[0])
        if values.ndim == 3 and values.shape[0] == 1:
            return resize_plane(values[0], cv2.INTER_NEAREST).astype(np.int32)
        if values.ndim != 4 or values.shape[0] != 1 or not values.shape[1]:
            raise RuntimeError(f"Unsupported semantic ONNX prediction shape: {values.shape}")
        best = resize_plane(values[0, 0], cv2.INTER_LINEAR)
        if values.shape[1] == 1:
            return (best > 0).astype(np.int32)
        mask = np.zeros((height, width), dtype=np.int32)
        for class_id, plane in enumerate(values[0, 1:], 1):
            score = resize_plane(plane, cv2.INTER_LINEAR)
            better = score > best
            mask[better] = class_id
            best[better] = score[better]
        return mask

    def _decode_object(self, kind, cls, score, coords, extra, protos, letterbox, image_size):
        """Convert network-space coordinates and task extras to one detection."""
        left, top, ratio = letterbox
        width, height = image_size
        if kind == "obb":
            x, y, w, h = map(float, coords)
            pts = cv2.boxPoints(((x, y), (w, h), float(np.degrees(extra[0]))))
            poly = [[float(np.clip((x - left) / ratio, 0, width)),
                     float(np.clip((y - top) / ratio, 0, height))] for x, y in pts]
            xs, ys = zip(*poly)
            detection = self._mk(cls, score, (min(xs), min(ys), max(xs), max(ys)), width, height)
            detection.poly = poly
            detection.obb = True
            return detection

        x1, y1, x2, y2 = coords
        box = ((x1 - left) / ratio, (y1 - top) / ratio, (x2 - left) / ratio, (y2 - top) / ratio)
        detection = self._mk(cls, score, box, width, height)
        if kind == "seg":
            detection.poly = self._mask_poly(extra, protos, coords, letterbox, image_size, *self.size)
        elif kind == "pose":
            points, dim = self.kpt_shape or (17, 3)
            detection.kps = [[float(np.clip((x - left) / ratio, 0, width)),
                              float(np.clip((y - top) / ratio, 0, height)),
                              2 if dim < 3 or visibility[0] >= 0.5 else 0]
                             for x, y, *visibility in extra.reshape(points, dim)]
        return detection

    def _mk(self, c, s, box, W, H):
        x1, y1, x2, y2 = box
        nm = self.names[c] if self.names and 0 <= c < len(self.names) else None
        return Detection(c, s, (float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H)), float(np.clip(x2, 0, W)), float(np.clip(y2, 0, H))), None, nm)

    @staticmethod
    def _mask_poly(coef, protos, box_lb, lbinfo, wh, sh, sw):
        """Маска объекта: коэффициенты x прототипы -> сигмоида -> обрезка по рамке -> контур в координатах исходной картинки."""
        left, top, r = lbinfo
        W, H = wh
        nm, mh, mw = protos.shape
        logits = (np.asarray(coef, np.float32) @ protos.reshape(nm, -1).astype(np.float32)).reshape(mh, mw)
        # рамка объекта в координатах исходной картинки; маска считается только внутри неё (не на весь WxH)
        bx1, by1 = max(0, int(np.floor((box_lb[0] - left) / r))), max(0, int(np.floor((box_lb[1] - top) / r)))
        bx2, by2 = min(W, int(np.ceil((box_lb[2] - left) / r))), min(H, int(np.ceil((box_lb[3] - top) / r)))
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 1 or bh < 1:
            return None
        # пиксель (u, v) рамки -> координата в прототипах (центры пикселей, билинейно, как при увеличении маски до входа)
        ax, ay = r * mw / sw, r * mh / sh
        M = np.array([[ax, 0, (bx1 + 0.5) * ax + left * mw / sw - 0.5],
                      [0, ay, (by1 + 0.5) * ay + top * mh / sh - 0.5]], np.float32)
        crop = cv2.warpAffine(logits, M, (bw, bh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        mask = (crop > 0).astype(np.uint8)                         # logit > 0  <=>  сигмоида > 0.5
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 4:
            return None
        c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True)
        return [[float(x + bx1), float(y + by1)] for x, y in c.reshape(-1, 2)] if len(c) >= 3 else None


class UltralyticsModel:
    def __init__(self, path, imgsz=640):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("The 'ultralytics' package is not installed.\n"
                               "Run:  pip install ultralytics\n"
                               "or export your model to ONNX and use the .onnx file.") from e
        self.model = YOLO(str(path))
        self.task = self.model.task
        self.imgsz = imgsz
        self.names = self.model.names

    def predict(self, img, conf=0.25, iou=0.45):
        if self.task == "semantic":
            raise ValueError("Для семантической модели выберите просмотр маски или оценку по пикселям.")
        res = self.model.predict(img, conf=conf, iou=iou, imgsz=self.imgsz, verbose=False)[0]
        dets = []
        H, W = img.shape[:2]
        nm = lambda c: self.names.get(int(c)) if isinstance(self.names, dict) else None  # noqa: E731
        if getattr(res, "probs", None) is not None:                          # классификация
            k = int(res.probs.top1)
            c = float(res.probs.top1conf)
            if c >= conf:
                d = Detection(k, c, (0.0, 0.0, float(W), float(H)), None, nm(k))
                d.is_cls = True
                dets.append(d)
            return dets
        if getattr(res, "obb", None) is not None:                            # повёрнутые рамки
            corners = res.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
            for q, c, s in zip(corners, res.obb.cls.cpu().numpy().astype(int), res.obb.conf.cpu().numpy()):
                poly = [[float(x), float(y)] for x, y in q]
                xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                d = Detection(int(c), float(s), (min(xs), min(ys), max(xs), max(ys)), poly, nm(c))
                d.obb = True
                dets.append(d)
            return dets
        if res.boxes is None:
            return dets
        kp_all = res.keypoints.data.cpu().numpy() if getattr(res, "keypoints", None) is not None else None
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        cf = res.boxes.conf.cpu().numpy()
        polys = res.masks.xy if getattr(res, "masks", None) is not None else [None] * len(cls)
        for j, (b, c, s, p) in enumerate(zip(xyxy, cls, cf, polys)):
            d = Detection(int(c), float(s), tuple(map(float, b)), p.tolist() if p is not None and len(p) >= 3 else None, nm(c))
            if kp_all is not None and j < len(kp_all):
                d.kps = [[float(x), float(y), (2 if (len(k) < 3 or k[2] >= 0.5) else 0)] for k in kp_all[j] for x, y in [k[:2]]]
            dets.append(d)
        return dets

    def predict_mask(self, img):
        if self.task != "semantic":
            raise ValueError("Для оценки по пикселям нужна модель семантической сегментации.")
        result = self.model.predict(img, imgsz=self.imgsz, verbose=False)[0]
        data = result.semantic_mask
        if data is None:
            raise RuntimeError("Semantic model returned no pixel map")
        return data.data.cpu().numpy().astype(np.int32, copy=False)


def model_names(path) -> list | None:
    """Названия классов, записанные в ONNX-модели при экспорте Ultralytics (в порядке номеров), или None."""
    p = Path(path)
    if p.suffix.lower() != ".onnx":
        sib = p.with_suffix(".onnx")
        if not sib.exists():
            return None
        p = sib
    try:                                                       # дёшево: читаем только метаданные, без создания сессии ONNX Runtime
        return _parse_names(onnx_metadata(p))
    except Exception:  # noqa
        return None


def _kill_tree(pr):
    import subprocess
    import sys
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pr.pid)], capture_output=True, timeout=10,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        pr.kill()
    except Exception:  # noqa
        pass
    try:
        pr.communicate(timeout=5)
    except Exception:  # noqa
        pass


def resolve_weights(path, cancel=None) -> str:
    """.pt без установленного ultralytics (так в собранном приложении): берём готовый .onnx рядом или конвертируем
    системным Python, в котором есть ultralytics. Возвращает путь к модели, которую можно загрузить."""
    from pathlib import Path
    p = Path(path)
    if p.suffix.lower() != ".pt":
        return str(p)
    try:
        import ultralytics  # noqa: F401
        return str(p)
    except ImportError:
        pass
    for cand in (p.with_suffix(".onnx"), p.parent / "best.onnx", p.parent / "last.onnx"):
        if cand.exists() and cand.stat().st_mtime >= p.stat().st_mtime - 5:
            return str(cand)
    import shutil
    import subprocess
    import sys
    from . import paths
    py = shutil.which("python") or shutil.which("py")
    if not py:
        raise RuntimeError("Для файла .pt нужен Python с пакетом ultralytics, но Python не найден. Откройте «Результаты» → "
                           "«Экспорт модели…» и сделайте .onnx.")
    code = "from ultralytics import YOLO;import sys;print('OUT:'+str(YOLO(sys.argv[1]).export(format='onnx')))"
    with paths.child_launch():
        pr = subprocess.Popen([py, "-c", code, str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env=paths.child_env(),
                              creationflags=(subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0))
    import subprocess
    import time
    deadline = time.monotonic() + 600
    out = ""
    while True:                                                # короткие ожидания: можно прервать и не зависнуть навсегда
        try:
            out = pr.communicate(timeout=0.3)[0] or ""
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel():
                _kill_tree(pr)
                raise Cancelled("cancelled")
            if time.monotonic() > deadline:
                _kill_tree(pr)
                raise RuntimeError("Преобразование .pt в .onnx не уложилось в 10 минут и было остановлено. "
                                   "Сделайте экспорт вручную: «Результаты» → «Экспорт модели…».")
    if pr.returncode != 0:
        tail = " ".join(out.strip().splitlines()[-2:])
        raise RuntimeError("Не удалось преобразовать .pt в .onnx (в Python нужен пакет ultralytics: Обучение → «Установить "
                           f"ultralytics»). {tail}")
    for ln in out.splitlines():
        if ln.startswith("OUT:") and Path(ln[4:].strip()).exists():
            return ln[4:].strip()
    if p.with_suffix(".onnx").exists():
        return str(p.with_suffix(".onnx"))
    raise RuntimeError("Преобразование в .onnx не создало файл. Сделайте экспорт вручную: «Результаты» → «Экспорт модели…».")


def load_model(path, imgsz=640, cancel=None):
    path = resolve_weights(path, cancel)
    if str(path).lower().endswith(".onnx"):
        return OnnxYolo(path, imgsz)
    return UltralyticsModel(path, imgsz)


# ------------------------------------------------------------------ smart polygon (GrabCut)
def smart_polygon(img, box, iterations=4, epsilon=0.004):
    """Rough box -> object outline. Returns polygon [[x,y],...] in image px, or None."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    pad = int(0.1 * max(x2 - x1, y2 - y1))
    cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    crop = img[cy1:cy2, cx1:cx2]
    scale = 1.0
    if max(crop.shape[:2]) > 640:                    # keep GrabCut fast
        scale = 640 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rect = (int((x1 - cx1) * scale), int((y1 - cy1) * scale),
            int((x2 - x1) * scale), int((y2 - y1) * scale))
    mask = np.zeros(crop.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(crop, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.05 * rect[2] * rect[3]:
        return None
    c = cv2.approxPolyDP(c, epsilon * cv2.arcLength(c, True), True)
    if len(c) < 3:
        return None
    return [[float(p[0][0] / scale + cx1), float(p[0][1] / scale + cy1)] for p in c]
