"""Dataset export (YOLO variants, COCO, VOC) and YOLO label import."""
from __future__ import annotations

import json
import math
import random
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
import yaml

from . import imgio
from .augment import AugParams, augment_sample
from . import textio
from .model import Annotation, ImageEntry, Project

FORMATS = {
    "ultra_det": "Детекция - Ultralytics (YOLO / RT-DETR)",
    "ultra_seg": "YOLO Сегментация - Ultralytics (модели -seg)",
    "ultra_sem": "Семантическая сегментация - Ultralytics (YOLO26-sem)",
    "ultra_obb": "YOLO Повёрнутые рамки - Ultralytics (модели -obb)",
    "ultra_pose": "YOLO Ключевые точки (Pose) - Ultralytics (модели -pose)",
    "ultra_cls": "YOLO Классификация изображений - Ultralytics (модели -cls)",
    "yolov7": "YOLOv7 / YOLOR / структура Roboflow (train/images, train/labels)",
    "darknet": "Darknet YOLOv3 / v4 / Scaled-YOLOv4 (obj.names, obj.data, train.txt)",
    "coco": "COCO JSON (YOLOX, RT-DETR, Detectron2, MMDetection...)",
    "voc": "Pascal VOC XML",
}

TASK_OF = {"ultra_det": "detect", "ultra_seg": "segment", "ultra_obb": "obb", "ultra_pose": "pose",
           "ultra_cls": "classify", "ultra_sem": "semantic"}
_ULTRA_BOXED = ("ultra_det", "ultra_seg", "ultra_obb", "ultra_pose")     # images/<split>, labels/<split>, data.yaml

MODEL_FAMILIES = {
    # детекция, сегментация, повёрнутые рамки, ключевые точки, классификация, семантическая сегментация
    "YOLO26": ("yolo26{s}", "yolo26{s}-seg", "yolo26{s}-obb", "yolo26{s}-pose", "yolo26{s}-cls", "yolo26{s}-sem"),
    "YOLO12": ("yolo12{s}", None, None, None, None, None),      # официальных весов под другие задачи нет
    "YOLO11": ("yolo11{s}", "yolo11{s}-seg", "yolo11{s}-obb", "yolo11{s}-pose", "yolo11{s}-cls", None),
    "YOLOv10": ("yolov10{s}", None, None, None, None, None),
    "YOLOv9": ("yolov9{s}", None, None, None, None, None),      # веса есть не для всех размеров (t/s/m/c/e)
    "YOLOv8": ("yolov8{s}", "yolov8{s}-seg", "yolov8{s}-obb", "yolov8{s}-pose", "yolov8{s}-cls", None),
    "YOLOv5 (u)": ("yolov5{s}u", None, None, None, None, None),
    "RT-DETR": ("rtdetr-{s}", None, None, None, None, None),
}

# допустимые размеры моделей по семействам (по умолчанию n,s,m,l,x)
FAMILY_SIZES = {
    "YOLOv9": ("t", "s", "m", "c", "e"),
    "YOLOv10": ("n", "s", "m", "b", "l", "x"),
    "RT-DETR": ("l", "x"),
}
DEFAULT_SIZES = ("n", "s", "m", "l", "x")
_SIZE_MAP = {"n": "t", "l": "c", "x": "e", "b": "m", "t": "n", "c": "l", "e": "x"}
_MODEL_INIT_DIR = "model_init"
_MODEL_INIT_MARKER = ".mlide-owned"
_MODEL_INIT_RECEIPT = b"ML IDE train.py model initialization\n"


def valid_sizes(family: str) -> tuple:
    return FAMILY_SIZES.get(family, DEFAULT_SIZES)


def map_size(family: str, size: str) -> str:
    """Closest valid size of the family (YOLOv9: n->t, l->c, x->e ...)."""
    ok = valid_sizes(family)
    if size in ok:
        return size
    alt = _SIZE_MAP.get(size, "")
    return alt if alt in ok else ok[0]


@dataclass
class ExportOptions:
    fmt: str = "ultra_det"
    out_dir: str = ""
    train: float = 0.8
    val: float = 0.2
    test: float = 0.0
    seed: int = 0
    include_unlabeled: bool = False      # keep background images (empty label files)
    only_reviewed: bool = False
    skip_suggested: bool = True          # ignore un-accepted auto-suggestions
    bake_aug: bool = False               # offline augmentation of the train split
    aug: AugParams = field(default_factory=AugParams)
    write_train_script: bool = True
    family: str = "YOLO11"
    size: str = "n"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    online_aug: bool = True
    freeze: int = 0            # заморозка первых N слоёв (дообучение на малых данных)
    lr0: float = 0.0           # 0 = по умолчанию; >0 = AdamW с этим шагом
    patience: int = 100
    group_split: bool = False      # похожие кадры (дубли, кадры одного видео) - только в одну часть выборки
    group_hash: bool = True        # искать визуально похожие картинки
    group_names: bool = True       # группировать по шаблону имени файла (clip_0001, clip_0002…)
    model_init: str = "pretrained"
    model_path: str = ""


class Cancelled(Exception):
    pass


# ----------------------------------------------------------------------------- geometry helpers
def _items(entry: ImageEntry, skip_suggested):
    return [a for a in entry.anns if not (skip_suggested and a.suggested)]


def _obb_points(a: Annotation):
    if a.kind == "obb" and len(a.pts) == 4:           # размечено вручную: углы уже точные
        return np.asarray(a.pts, dtype=np.float32)
    pts = np.asarray(a.polygon(), dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    return cv2.boxPoints(rect)


def _clip_box(a: Annotation, w, h):
    """Bounding box clipped to the image, or None when less than 1 px of it is inside.
    Out-of-range coordinates make Ultralytics reject the whole image as corrupt."""
    x1, y1, x2, y2 = a.bbox()
    x1, x2 = min(max(x1, 0), w), min(max(x2, 0), w)
    y1, y2 = min(max(y1, 0), h), min(max(y2, 0), h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def _owned_dirs(out: Path, fmt):
    """Folders a format fully owns inside the export folder; emptied before every export so that files of
    a previous export (another split / seed / filter) cannot leak into the new dataset."""
    if fmt in _ULTRA_BOXED:
        return [out / "images", out / "labels"]
    if fmt == "ultra_sem":
        return [out / "images", out / "masks"]
    if fmt == "ultra_cls":
        return [out / "train", out / "val", out / "test"]
    if fmt == "yolov7":
        return [out / s / d for s in ("train", "val", "test") for d in ("images", "labels")]
    if fmt == "darknet":
        return [out / "data" / "obj"]
    if fmt == "coco":
        return [out / "train", out / "val", out / "test", out / "annotations"]
    if fmt == "voc":
        return [out / "JPEGImages", out / "Annotations", out / "ImageSets"]
    raise ValueError(fmt)


def _check_previous(project: Project, out: Path, fmt):
    owned = [d.resolve() for d in _owned_dirs(out, fmt)]
    for e in project.images:
        src = Path(e.path).resolve()
        if any(d in src.parents for d in owned):
            raise ValueError("Папка экспорта содержит исходные изображения проекта "
                             f"({src.parent}). Выберите для экспорта другую папку.")


def _finite_ann(a) -> bool:
    try:
        vals = [v for p in a.pts for v in p] + [v for k in (a.kps or []) for v in k[:2]]
        return all(math.isfinite(float(v)) for v in vals)
    except (TypeError, ValueError):
        return False


def _clip_area(pts, w, h) -> float:
    """Площадь многоугольника после обрезки координат по кадру (в пикселях); вырожденные фигуры дают ~0."""
    c = [(min(max(x, 0.0), w), min(max(y, 0.0), h)) for x, y in pts]
    s = 0.0
    for i in range(len(c)):
        x1, y1 = c[i]
        x2, y2 = c[(i + 1) % len(c)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def yolo_lines(fmt, anns, w, h, nkpt=0):
    out = []
    for a in anns:
        if fmt == "ultra_pose":
            if a.kind != "pose" or not a.kps:
                continue
            box = _clip_box(a, w, h)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            kp = [list(k) for k in a.kps][:nkpt] + [[0, 0, 0]] * max(0, nkpt - len(a.kps))
            flat = []
            for kx, ky, kv in kp:
                if kv > 0 and 0 <= kx <= w and 0 <= ky <= h:
                    flat += [f"{kx / w:.6f}", f"{ky / h:.6f}", str(int(kv))]
                else:
                    flat += ["0.000000", "0.000000", "0"]
            out.append(f"{a.cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} " + " ".join(flat))
            continue
        if fmt in ("ultra_det", "yolov7", "darknet"):
            box = _clip_box(a, w, h)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            out.append(f"{a.cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        elif fmt == "ultra_seg":
            pts = a.polygon()
            if len(pts) < 3 or _clip_area(pts, w, h) < 1:      # 2 точки превратились бы в «рамку» внутри сегментационного набора
                continue
            flat = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in pts)
            out.append(f"{a.cls} {flat}")
        elif fmt == "ultra_obb":
            try:
                pts = _obb_points(a)
            except (cv2.error, ValueError, IndexError):          # пустой полигон
                continue
            if len(pts) < 4 or _clip_area(pts, w, h) < 1:
                continue
            flat = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in pts)
            out.append(f"{a.cls} {flat}")
    return "\n".join(out) + ("\n" if out else "")


# ----------------------------------------------------------------------------- export
def _split(items, o: ExportOptions, progress=None):
    if getattr(o, "group_split", False) and len(items) > 1:
        from .dedupe import build_groups, split_groups
        groups = build_groups([e.path for e in items], use_hash=o.group_hash, use_names=o.group_names,
                              progress=(lambda d, t: progress(d, t, "поиск похожих кадров")) if progress else None)
        if getattr(groups, "cancelled", False):
            o._warn = ("Поиск похожих кадров прерван: часть кадров могла попасть и в обучающую, и в проверочную выборку. "
                       "Метрики могут быть завышены.")
        res = split_groups(items, lambda e: groups[e.path], {"train": o.train, "val": o.val, "test": o.test}, o.seed)
        res = {k: v for k, v in res.items() if v}
        if not (o.val > 0 and len(items) >= 2 and not res.get("val")):
            return res
        # все кадры оказались «похожими» (одна группа): без проверочной части обучение невозможно
        o._warn = ("Все изображения признаны похожими (одна группа), поэтому проверочная часть получилась пустой. "
                   "Разбиение сделано случайно, без защиты от утечки: метрики могут быть завышены. "
                   "Отключите «Не разделять похожие кадры», чтобы не видеть это предупреждение.")
    rnd = random.Random(o.seed)
    items = list(items)
    rnd.shuffle(items)
    tot = max(1e-9, o.train + o.val + o.test)
    n = len(items)
    n_train = int(round(n * o.train / tot))
    n_val = int(round(n * o.val / tot))
    if o.val > 0 and n >= 2 and n_val == 0:
        n_val = 1
    n_train = min(n_train, n - n_val)
    splits = {"train": items[:n_train], "val": items[n_train:n_train + n_val],
              "test": items[n_train + n_val:]}
    return {k: v for k, v in splits.items() if v}


def _split_stratified(items, o: ExportOptions, key, progress=None):
    """Классификация: каждая часть выборки получает свою долю КАЖДОГО класса (иначе класс может целиком попасть в train)."""
    by: dict = {}
    for it in items:
        by.setdefault(key(it), []).append(it)
    res = {"train": [], "val": [], "test": []}
    tot = max(1e-9, o.train + o.val + o.test)
    groups = None
    if getattr(o, "group_split", False) and len(items) > 1:
        from .dedupe import build_groups
        groups = build_groups([e.path for e in items], use_hash=o.group_hash, use_names=o.group_names,
                              progress=(lambda d, t: progress(d, t, "поиск похожих кадров")) if progress else None)
        if getattr(groups, "cancelled", False):
            o._warn = ("Поиск похожих кадров прерван: часть кадров могла попасть и в обучающую, и в проверочную выборку. "
                       "Метрики могут быть завышены.")
    for k in sorted(by, key=str):
        grp = by[k]
        if groups is not None and len(grp) > 1:                  # похожие кадры одного класса - в одну часть выборки
            from .dedupe import split_groups
            part = split_groups(grp, lambda e: groups[e.path], {"train": o.train, "val": o.val, "test": o.test}, o.seed)
            if len(part) > 1 or o.val <= 0:
                for name in ("train", "val", "test"):
                    res[name] += part.get(name, [])
                continue
        random.Random(f"{o.seed}-{k}").shuffle(grp)
        n = len(grp)
        n_val = int(round(n * o.val / tot))
        n_test = int(round(n * o.test / tot))
        if o.val > 0 and n >= 2 and n_val == 0:
            n_val = 1
        n_val = min(n_val, n - 1) if n > 1 else 0
        n_test = min(n_test, n - 1 - n_val) if n - n_val > 1 else 0
        res["val"] += grp[:n_val]
        res["test"] += grp[n_val:n_val + n_test]
        res["train"] += grp[n_val + n_test:]
    return {k: v for k, v in res.items() if v}


def _unique(name, used):
    """Unique by stem, not by full name: cat.jpg and cat.png would otherwise share one cat.txt label file."""
    stem, ext = Path(name).stem, Path(name).suffix
    cand, i = stem, 1
    while cand.lower() in used:
        cand = f"{stem}_{i}"
        i += 1
    used.add(cand.lower())
    return cand + ext


_TRANSLIT = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                     ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "h",
                      "ts", "ch", "sh", "sch", "", "y", "", "e", "yu", "ya"]))


def _ascii_name(name: str) -> str:
    """Darknet читает пути построчно и плохо переносит не-ASCII и пробелы: кириллица транслитерируется, остальное -> '_'."""
    out = []
    for c in str(name):
        lo = c.lower()
        if lo in _TRANSLIT:
            t = _TRANSLIT[lo]
            out.append(t.capitalize() if c != lo else t)
        elif c.isascii() and (c.isalnum() or c in "._-"):
            out.append(c)
        else:
            out.append("_")
    s = "".join(out).strip(". ")
    p = Path(s)
    return (p.stem.strip("._") or "img") + p.suffix.lower() if p.suffix else (s or "img")


def _safe_dir(name: str) -> str:
    s = "".join(c if (c not in '<>:"/\\|?*' and ord(c) >= 32) else "_" for c in str(name)).strip().rstrip(". ")
    return s or "class"


def _class_dirs(names) -> list[str]:
    """Папки классов: безопасные для Windows и различающиеся без учёта регистра («Cat» и «cat» - разные классы, а не одна папка)."""
    out, seen = [], set()
    for n in names:
        d = base = _safe_dir(n)
        k = 1
        while d.lower() in seen:
            k += 1
            d = f"{base}_{k}"
        seen.add(d.lower())
        out.append(d)
    return out


def _flip_idx(project: Project):
    """Перестановка точек при отражении: пары «левая-правая» меняются местами, остальные остаются."""
    n = len(project.keypoints)
    if not project.flip_pairs or n == 0:
        return None
    idx = list(range(n))
    used: set = set()
    for a, b in project.flip_pairs:
        if 0 <= a < n and 0 <= b < n and a != b and a not in used and b not in used:      # пересекающиеся пары пропускаем
            idx[a], idx[b] = b, a
            used.update((a, b))
    return idx


def _copy_image(src: str, dst: Path):
    """Copy as-is unless EXIF rotation would make labels disagree with pixels."""
    if imgio.exif_orientation(src) in (2, 3, 4, 5, 6, 7, 8):
        imgio.imwrite(dst, imgio.imread(src))
    else:
        shutil.copyfile(src, dst)


def _long_paths_enabled() -> bool:
    if sys.platform != "win32":
        return True
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            return int(winreg.QueryValueEx(k, "LongPathsEnabled")[0]) == 1
    except OSError:
        return False


def _owns_model_init(directory: Path) -> bool:
    marker = directory / _MODEL_INIT_MARKER
    try:
        return (not directory.is_symlink() and directory.resolve() == directory.parent.resolve() / directory.name
                and marker.is_file() and not marker.is_symlink() and marker.stat().st_size == len(_MODEL_INIT_RECEIPT)
                and marker.read_bytes() == _MODEL_INIT_RECEIPT)
    except OSError:
        return False


def _check_model_init_directory(directory: Path):
    if (directory.exists() or directory.is_symlink()) and not _owns_model_init(directory):
        raise ValueError("В папке экспорта уже есть каталог model_init. Выберите другую папку экспорта.")


def _remove_readonly_export_entry(remove, name, error):
    path = Path(name)
    if not isinstance(error[1], PermissionError) or path.is_symlink():
        return
    try:
        info = path.stat()
        if path.is_file() and info.st_nlink > 1:
            return
        path.chmod(info.st_mode | stat.S_IWRITE)
        remove(name)
    except OSError:
        pass


def _publish_export(stage: Path, destination: Path, fmt: str):
    """Keep simultaneous publications to the same folder from interfering."""
    from PySide6.QtCore import QLockFile

    destination = destination.resolve()
    lock = QLockFile(str(destination / ".mlide-export.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise OSError("Папка экспорта занята. Повторите после завершения другого экспорта.")
    try:
        _replace_export_entries(stage, destination, fmt)
    finally:
        lock.unlock()


def _replace_export_entries(stage: Path, destination: Path, fmt: str):
    """Replace the format's managed outputs, restoring previous entries on an I/O failure."""
    entries = {path.relative_to(destination): True for path in _owned_dirs(destination, fmt)}
    entries.update((path.relative_to(stage), False) for path in stage.iterdir() if path.is_file())
    if fmt == "darknet":
        entries.update((Path(name), False) for name in ("train.txt", "valid.txt", "test.txt"))
        backup_dir = destination / "backup"
        if not backup_dir.is_dir():
            entries[Path("backup")] = True
    model_init = destination / _MODEL_INIT_DIR
    if (stage / _MODEL_INIT_DIR).is_dir():
        _check_model_init_directory(model_init)
        entries[Path(_MODEL_INIT_DIR)] = True
    elif (stage / "train.py").is_file() and _owns_model_init(model_init):
        entries[Path(_MODEL_INIT_DIR)] = True

    ordered = sorted(entries)
    for relative in ordered:
        target = destination / relative
        if (target.is_symlink() or target.resolve() != target
                or (target.parent.exists() and not target.parent.is_dir())
                or (target.exists() and not (target.is_dir() if entries[relative] else target.is_file()))):
            raise ValueError(f"Несовместимый путь в папке экспорта: {target}")

    backup = Path(tempfile.mkdtemp(prefix=".mlide-old-", dir=destination.parent))
    previous, deployed, created = [], [], []
    keep_backup = False
    try:
        for relative in ordered:
            target = destination / relative
            if target.exists():
                saved = backup / relative
                saved.parent.mkdir(parents=True, exist_ok=True)
                target.rename(saved)
                previous.append((saved, target))
        for relative in ordered:
            staged = stage / relative
            if not staged.exists():
                continue
            target = destination / relative
            if not target.parent.is_dir():
                target.parent.mkdir()
                created.append(target.parent)
            staged.rename(target)
            deployed.append((target, staged))
    except Exception as error:
        problems = []
        for source, target in [*reversed(deployed), *reversed(previous)]:
            try:
                source.rename(target)
            except OSError as rollback_error:
                problems.append(rollback_error)
        for parent in reversed(created):
            try:
                parent.rmdir()
            except OSError as rollback_error:
                problems.append(rollback_error)
        if problems:
            keep_backup = True
            raise RuntimeError(f"Не удалось полностью вернуть предыдущий экспорт. Резервная папка: {backup}") from error
        raise
    finally:
        if not keep_backup:
            shutil.rmtree(backup, onerror=_remove_readonly_export_entry)


def export_dataset(project: Project, o: ExportOptions, progress=lambda i, n, m: True, *, cancel=None):
    """Build the dataset beside the destination, then publish managed outputs with rollback."""
    import dataclasses
    training_source = validate_training_source(o) if o.write_train_script and o.fmt in TASK_OF else None
    real = Path(o.out_dir)
    real.mkdir(parents=True, exist_ok=True)
    if training_source is not None:
        _check_model_init_directory(real / _MODEL_INIT_DIR)
    _check_previous(project, real, o.fmt)
    fixed, bad = project.refresh_sizes()
    if bad:
        raise ValueError("Размер этих файлов изменился после разметки, и пропорции другие (картинку заменили или обрезали), "
                         "метки не совпадут с кадром: " + ", ".join(Path(p).name for p in bad[:5]) +
                         (f" и ещё {len(bad) - 5}" if len(bad) > 5 else "") + ". Откройте их и перенесите разметку заново.")
    longest = max([len(e.name) for e in project.images] or [20]) + 12
    if len(str(real.resolve())) + 16 + longest > 250 and not _long_paths_enabled():
        raise ValueError("Путь к папке экспорта слишком длинный для Windows (больше 260 знаков вместе с именами файлов). "
                         "Выберите папку ближе к корню диска, например C:/dataset.")
    tmp = Path(tempfile.mkdtemp(prefix=".mlide-", dir=real.resolve().parent))
    o2 = dataclasses.replace(o, out_dir=str(tmp))
    try:
        report = _export_core(project, o2, progress)
        if cancel is not None and cancel():
            raise Cancelled()
        o._warn = getattr(o2, "_warn", "") or (f"Размер {fixed} файлов изменился после разметки: разметка пересчитана." if fixed else "")
        _publish_export(tmp, real, o.fmt)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return report.replace(str(tmp), str(real))


def _export_core(project: Project, o: ExportOptions, progress=lambda i, n, m: True):
    o._warn = ""
    out = Path(o.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = project.class_names()
    cdirs = _class_dirs(names)
    if not names:
        raise ValueError("В проекте нет классов.")
    if o.fmt == "ultra_sem":
        from .semantic import rasterize_regions, semantic_names
        mask_names = semantic_names(names)

    if o.fmt == "ultra_pose" and not project.keypoints:
        raise ValueError("Не заданы ключевые точки: Правка → Настроить ключевые точки…")
    entries = []
    for e in project.images:
        if o.only_reviewed and not e.reviewed:
            continue
        if o.fmt == "ultra_cls":
            if e.tag is None or not (0 <= e.tag < len(names)):
                continue
        elif o.fmt == "ultra_pose":
            if not any(a.kind == "pose" and a.kps for a in _items(e, o.skip_suggested)) and not o.include_unlabeled:
                continue
        elif o.fmt == "ultra_sem":
            if not any(a.kind == "poly" and len(a.pts) >= 3 and 0 <= a.cls < len(names) and _finite_ann(a)
                       for a in _items(e, o.skip_suggested)) and not o.include_unlabeled:
                continue
        elif not _items(e, o.skip_suggested) and not o.include_unlabeled:
            continue
        entries.append(e)
    if not entries:
        raise ValueError("Нечего экспортировать: нет размеченных изображений, подходящих под фильтры." if o.fmt != "ultra_cls" else
                         "Нечего экспортировать: ни одному изображению не присвоен класс (инструмент «Класс кадра»).")

    splits = _split_stratified(entries, o, lambda e: e.tag, progress) if o.fmt == "ultra_cls" else _split(entries, o, progress)
    total = sum(len(v) for v in splits.values())
    done = 0
    rng = np.random.default_rng(o.seed)
    used: dict[str, set] = {}       # per image folder: VOC and Darknet put every split into one folder
    stats = {"images": 0, "labels": 0, "aug": 0}
    def _cat(i, n):
        c = {"id": i, "name": n}
        if project.keypoints:
            c["keypoints"] = list(project.keypoints)
            c["skeleton"] = [[a + 1, b + 1] for a, b in project.skeleton]
        return c

    coco = {s: {"images": [], "annotations": [], "categories": [_cat(i + 1, n) for i, n in enumerate(names)]} for s in splits}
    coco_ann_id = 1
    darknet_lists = {s: [] for s in splits}

    def dirs(split):
        if o.fmt in _ULTRA_BOXED:
            return out / "images" / split, out / "labels" / split
        if o.fmt == "ultra_sem":
            return out / "images" / split, out / "masks" / split
        if o.fmt == "ultra_cls":
            return out / split, None
        if o.fmt == "yolov7":
            return out / split / "images", out / split / "labels"
        if o.fmt == "darknet":
            return out / "data" / "obj", out / "data" / "obj"
        if o.fmt == "coco":
            return out / split, None
        if o.fmt == "voc":
            return out / "JPEGImages", out / "Annotations"
        raise ValueError(o.fmt)

    bad_files: list = []

    def emit(split, entry, img_name, anns_triplets, image_src=None, image_arr=None, w=None, h=None):
        nonlocal coco_ann_id
        idir, ldir = dirs(split)
        if o.fmt == "ultra_cls":
            idir = idir / cdirs[entry.tag]
        idir.mkdir(parents=True, exist_ok=True)
        if ldir:
            ldir.mkdir(parents=True, exist_ok=True)
        try:
            if image_arr is not None:
                imgio.imwrite(idir / img_name, image_arr)
            else:
                _copy_image(image_src, idir / img_name)
        except (OSError, ValueError, cv2.error) as ex:
            bad_files.append(Path(image_src or img_name).name)
            o._warn = (getattr(o, "_warn", "") or "") + (" " if getattr(o, "_warn", "") else "") + \
                f"Пропущены повреждённые файлы ({len(bad_files)}), например: {bad_files[0]}."
            return
        anns = [Annotation(t[0], t[1], [list(p) for p in t[2]], kps=([list(k) for k in t[3]] if len(t) > 3 and t[3] is not None else None))
                for t in anns_triplets]
        stem = Path(img_name).stem
        stats["images"] += 1
        stats["labels"] += len(anns)
        if o.fmt == "ultra_cls":
            stats["labels"] = stats["labels"] - len(anns) + 1
        elif o.fmt == "ultra_sem":
            mask = rasterize_regions(anns, w, h, names)
            imgio.imwrite(ldir / f"{stem}.png", mask)
        elif o.fmt in ("ultra_det", "ultra_seg", "ultra_obb", "ultra_pose", "yolov7", "darknet"):
            (ldir / f"{stem}.txt").write_text(yolo_lines(o.fmt, anns, w, h, len(project.keypoints)), encoding="utf-8", newline="\n")
            if o.fmt == "darknet":
                darknet_lists[split].append(f"data/obj/{img_name}")
        elif o.fmt == "coco":
            iid = len(coco[split]["images"]) + 1
            coco[split]["images"].append({"id": iid, "file_name": img_name, "width": w, "height": h})
            for a in anns:
                box = _clip_box(a, w, h)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                poly = [[min(max(float(x), 0), w), min(max(float(y), 0), h)] for x, y in a.polygon()]
                area = (x2 - x1) * (y2 - y1) if a.kind == "box" else cv2.contourArea(np.float32(poly))
                rec = {
                    "id": coco_ann_id, "image_id": iid, "category_id": a.cls + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "area": round(float(area), 2), "iscrowd": 0,
                    "segmentation": [[round(v, 2) for p in poly for v in p]]}
                if a.kind == "pose" and a.kps:
                    rec["keypoints"] = [round(float(c), 2) if i % 3 != 2 else int(c) for k in a.kps for i, c in enumerate(k)]
                    rec["num_keypoints"] = sum(1 for k in a.kps if k[2] > 0)
                coco[split]["annotations"].append(rec)
                coco_ann_id += 1
        elif o.fmt == "voc":
            objs = []
            for a in anns:
                box = _clip_box(a, w, h)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                xmin, ymin = min(int(round(x1)) + 1, w), min(int(round(y1)) + 1, h)     # VOC is 1-based, inclusive
                xmax, ymax = max(xmin, int(round(x2))), max(ymin, int(round(y2)))
                objs.append(f"<object><name>{escape(names[a.cls])}</name><pose>Unspecified</pose>"
                            f"<truncated>0</truncated><difficult>0</difficult><bndbox>"
                            f"<xmin>{xmin}</xmin><ymin>{ymin}</ymin>"
                            f"<xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox></object>")
            xml = (f"<annotation><folder>JPEGImages</folder><filename>{escape(img_name)}</filename>"
                   f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
                   f"<segmented>0</segmented>{''.join(objs)}</annotation>")
            (ldir / f"{stem}.xml").write_text(xml, encoding="utf-8", newline="\n")
            (out / "ImageSets" / "Main").mkdir(parents=True, exist_ok=True)
            with open(out / "ImageSets" / "Main" / f"{split}.txt", "a", encoding="utf-8") as f:
                f.write(stem + "\n")

    for split, items in splits.items():
        for e in items:
            if not progress(done, total, e.name):
                raise Cancelled()
            done += 1
            anns = [(a.cls, a.kind, a.pts, a.kps) if a.kind == "pose" else (a.cls, a.kind, a.pts)
                    for a in _items(e, o.skip_suggested) if 0 <= a.cls < len(names) and _finite_ann(a)]
            if o.fmt == "ultra_cls":
                anns = []
            elif o.fmt == "ultra_sem":
                anns = [annotation for annotation in anns if annotation[1] == "poly"]
            names_used = used.setdefault(str(dirs(split)[0] / (cdirs[e.tag] if o.fmt == "ultra_cls" else "")), set())
            if o.fmt == "darknet" and _ascii_name(e.name) != e.name:
                name = _unique(_ascii_name(e.name), names_used)
                if not getattr(o, "_dk_note", False):
                    o._dk_note = True
                    o._warn = (getattr(o, "_warn", "") or "") + (" " if getattr(o, "_warn", "") else "") + \
                        "Darknet: имена файлов с не-ASCII символами и пробелами переименованы (кириллица транслитерирована)."
            else:
                name = _unique(e.name, names_used)
            emit(split, e, name, anns, image_src=e.path, w=e.w, h=e.h)
            if o.bake_aug and split == "train" and o.aug.copies > 0 and (anns or o.fmt == "ultra_cls"):
                img = imgio.imread(e.path)
                flip_idx = _flip_idx(project) if o.fmt == "ultra_pose" else None
                for k in range(o.aug.copies):
                    aimg, aanns = augment_sample(img, anns, o.aug, rng, flip_idx=flip_idx)
                    if not aanns and o.fmt != "ultra_cls":
                        continue
                    aname = _unique(f"{Path(name).stem}_aug{k}.jpg", names_used)
                    emit(split, e, aname, aanns, image_arr=aimg, w=e.w, h=e.h)
                    stats["aug"] += 1

    # ---- dataset descriptor files
    if o.fmt == "ultra_cls":
        for s in splits:                     # у каждой части выборки есть папки всех классов (одинаковая нумерация классов)
            for d_ in cdirs:
                (out / s / d_).mkdir(parents=True, exist_ok=True)
        order = sorted(range(len(names)), key=lambda i: cdirs[i])      # Ultralytics нумерует классы по алфавиту папок
        (out / "classes.txt").write_text("\n".join(names[i] for i in order) + "\n", encoding="utf-8", newline="\n")
    elif o.fmt in (*_ULTRA_BOXED, "ultra_sem", "yolov7"):
        # no absolute "path": it is resolved relative to data.yaml, so the folder can be moved / uploaded
        cfg = {}
        for s in splits:
            cfg[s] = f"images/{s}" if o.fmt != "yolov7" else f"{s}/images"
        if "val" not in cfg and "train" in cfg:
            cfg["val"] = cfg["train"]                  # Ultralytics требует ключ val; без проверочной части проверяем на train
            if not getattr(o, "_warn", ""):
                o._warn = "Проверочной части нет: в data.yaml val указывает на train (метрики будут завышены)."
        descriptor_names = mask_names if o.fmt == "ultra_sem" else names
        cfg["nc"] = len(descriptor_names)
        cfg["names"] = {i: n for i, n in enumerate(descriptor_names)}
        if o.fmt == "ultra_sem":
            cfg["masks_dir"] = "masks"
        if o.fmt == "ultra_pose":
            cfg["kpt_shape"] = [len(project.keypoints), 3]
            fi = _flip_idx(project)
            if fi:
                cfg["flip_idx"] = fi
        (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    elif o.fmt == "darknet":
        (out / "obj.names").write_text("\n".join(names) + "\n", encoding="utf-8", newline="\n")
        for s, lst in darknet_lists.items():
            (out / f"{'valid' if s == 'val' else s}.txt").write_text("\n".join(lst) + "\n", encoding="utf-8", newline="\n")
        valid = "valid.txt" if "val" in splits else "train.txt"
        (out / "obj.data").write_text(
            f"classes = {len(names)}\ntrain = train.txt\nvalid = {valid}\nnames = obj.names\nbackup = backup/\n",
            encoding="utf-8")
        (out / "backup").mkdir(exist_ok=True)
    elif o.fmt == "coco":
        (out / "annotations").mkdir(exist_ok=True)
        for s, d in coco.items():
            (out / "annotations" / f"instances_{s}.json").write_text(json.dumps(d), encoding="utf-8", newline="\n")
    elif o.fmt == "voc":
        (out / "labels.txt").write_text("\n".join(names) + "\n", encoding="utf-8", newline="\n")

    if o.write_train_script and o.fmt in TASK_OF:
        write_train_script(out, o)

    sp = ", ".join(f"{k}: {len(v)}" for k, v in splits.items())
    return (f"Экспортировано изображений: {stats['images']} (из них аугментированных: {stats['aug']}), "
            f"объектов: {stats['labels']}.\nРазделение - {sp}\n-> {out}"
            + (f"\nВнимание: {o._warn}" if getattr(o, "_warn", "") else ""))


# ----------------------------------------------------------------------------- training script
def validate_training_source(o: ExportOptions) -> Path | None:
    if o.family == "RT-DETR" and TASK_OF.get(o.fmt) != "detect":
        raise ValueError("RT-DETR доступен только для детекции.")
    if o.model_init == "pretrained":
        return None
    if o.model_init not in ("checkpoint", "scratch"):
        raise ValueError("Выберите способ инициализации модели.")
    filename = str(o.model_path or "").strip()
    if not filename and o.model_init == "scratch":
        return None
    source = Path(filename).expanduser().absolute()
    if o.model_init == "checkpoint" and (source.suffix.lower() != ".pt" or not source.is_file()):
        raise ValueError("Укажите существующий файл весов .pt.")
    if o.model_init == "scratch" and (source.suffix.lower() not in (".yaml", ".yml") or not source.is_file()):
        raise ValueError("Укажите существующую архитектуру .yaml или .yml.")
    return source


def write_train_script(out: Path, o: ExportOptions):
    source = validate_training_source(o)
    task = TASK_OF[o.fmt]
    idx = {"detect": 0, "segment": 1, "obb": 2, "pose": 3, "classify": 4, "semantic": 5}[task]
    family = "YOLO26" if task == "semantic" else o.family
    factory = "RTDETR" if family == "RT-DETR" else "YOLO"
    scratch = o.model_init == "scratch"
    note = ""
    if source is not None:
        folder = out / _MODEL_INIT_DIR
        _check_model_init_directory(folder)
        folder.mkdir(exist_ok=True)
        # Ultralytics may use the stem to select architecture scale and expects lowercase extensions.
        target = folder / source.with_suffix(source.suffix.lower()).name
        if target.is_symlink():
            raise ValueError("Папка model_init содержит ссылку на файл. Выберите другую папку экспорта.")
        if not target.is_file() or not source.samefile(target):
            shutil.copyfile(source, target)
        (folder / _MODEL_INIT_MARKER).write_bytes(_MODEL_INIT_RECEIPT)
        model_arg = f"str(HERE / {_MODEL_INIT_DIR!r} / {target.name!r})"
        source_note = "local architecture" if scratch else "local weights for a new training run"
    else:
        size = map_size(family, o.size)
        tmpl = MODEL_FAMILIES.get(family, MODEL_FAMILIES["YOLO11"])[idx]
        if scratch and family == "YOLO12":
            tmpl = ("yolo12{s}", "yolo12{s}-seg", "yolo12{s}-obb", "yolo12{s}-pose", "yolo12{s}-cls")[idx]
        elif scratch and family == "YOLOv9" and task == "segment" and size in ("c", "e"):
            tmpl = "yolov9{s}-seg"
        if tmpl is None:
            asset = "architectures" if scratch else "weights"
            note += f"# NOTE: {family} has no built-in '{task}' {asset} for this choice; using YOLO11 {asset}.\n"
            family = "YOLO11"
            tmpl = MODEL_FAMILIES[family][idx]
            size = map_size(family, o.size)
        if size != o.size:
            note += f"# NOTE: model size '{o.size}' does not exist for this family - using '{size}' instead.\n"
        stem = tmpl.format(s=size)
        if scratch and family == "YOLOv5 (u)":
            stem = stem.removesuffix("u")
        model_arg = json.dumps(stem + (".yaml" if scratch else ".pt"))
        source_note = "built-in architecture" if scratch else "pretrained weights are downloaded automatically"

    check_family = ""
    if source is not None and task == "detect":
        check_family = f'''    if (model.model.model[-1].__class__.__name__ == "RTDETRDecoder") != {factory == "RTDETR"}:
        raise ValueError("The chosen model architecture does not match the YOLO / RT-DETR family.")
'''
    data_arg = 'str(HERE)' if task == "classify" else 'str(HERE / "data.yaml")'
    imgsz = 224 if (task == "classify" and o.imgsz == 640) else o.imgsz
    hyp = o.aug.ultralytics_hyp()
    if not o.online_aug:            # omitting the keys would silently enable the trainer's own defaults
        hyp = {k: 0.0 for k in hyp}
    aug_note = "augmentation preset (online, applied on the fly by the trainer)" if o.online_aug \
        else "online augmentation switched off in ML IDE"
    hyp_lines = "\n".join(f"        {k}={v!r}," for k, v in hyp.items())
    extra = [f"        patience={o.patience},", "        resume=False,"]
    if scratch:
        extra.append("        pretrained=False,")
    elif o.freeze:
        extra.append(f"        freeze={o.freeze},")
    if o.lr0 > 0:
        extra.append('        optimizer="AdamW",')
        extra.append(f"        lr0={o.lr0},")
    extra_lines = "\n".join(extra)
    code = f'''"""Auto-generated by ML IDE.  Run:  pip install ultralytics  &&  python train.py"""
from pathlib import Path
from ultralytics import {factory}

{note}HERE = Path(__file__).resolve().parent


def main():
    model = {factory}({model_arg})   # {source_note}
    if model.task != {task!r}:
        raise ValueError(f"Model task {{model.task!r}} does not match the expected {task} task.")
{check_family}    model.train(
        data={data_arg},
        epochs={o.epochs},
        imgsz={imgsz},
        batch={o.batch},
        project=str(HERE / "runs"),
{extra_lines}
        # {aug_note}
{hyp_lines}
    )
    # To resume an interrupted run:  model = YOLO("runs/<name>/weights/last.pt"); model.train(resume=True)
    # Training is done and saved at this point: a failure below must not turn into a failed run.
    try:
        model.val()
    except Exception as e:  # noqa
        print("[ML IDE] validation failed:", e)
    try:
        model.export(format="onnx")   # ONNX can be loaded back into ML IDE (Tools > Auto-annotate)
    except Exception as e:  # noqa
        print("[ML IDE] export failed:", e)


if __name__ == "__main__":      # required on Windows: data-loader workers re-import this file
    main()
'''
    (out / "train.py").write_text(code, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- YOLO label import
def read_class_names(path):
    p = Path(path)
    if p.suffix.lower() in (".yaml", ".yml"):
        d = yaml.safe_load(textio.read_text(p))
        n = d.get("names", [])
        return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
    return [ln.strip() for ln in textio.read_text(p).splitlines() if ln.strip()]


def find_label_file(img_path: str):
    p = Path(img_path)
    cands = [p.with_suffix(".txt")]
    parts = list(p.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            q = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            cands.insert(0, q)
            break
    return next((c for c in cands if c.exists()), None)


def import_yolo_labels(entry: ImageEntry, n_classes: int, n_kpts: int = 0, kpt_dim: int = 3, obb: bool = False) -> int:
    lf = find_label_file(entry.path)
    if not lf:
        return 0
    n = 0
    for line in textio.read_text(lf).splitlines():
        t = line.split()
        try:
            cls, v = int(float(t[0])), [float(x) for x in t[1:]]
        except (ValueError, IndexError):
            continue
        if cls < 0 or cls >= n_classes or not all(math.isfinite(x) for x in v):
            continue
        if n_kpts and len(v) == 4 + kpt_dim * n_kpts:     # pose: рамка + (x, y[, видимость]) для каждой точки
            cx, cy, bw, bh = v[:4]
            kp = [[v[4 + kpt_dim * i] * entry.w, v[5 + kpt_dim * i] * entry.h, int(v[6 + kpt_dim * i]) if kpt_dim == 3 else 2]
                  for i in range(n_kpts)]
            entry.anns.append(Annotation(cls, "pose", [[(cx - bw / 2) * entry.w, (cy - bh / 2) * entry.h],
                                                      [(cx + bw / 2) * entry.w, (cy + bh / 2) * entry.h]], kps=kp))
        elif len(v) == 4:
            cx, cy, bw, bh = v
            entry.anns.append(Annotation(cls, "box", [[(cx - bw / 2) * entry.w, (cy - bh / 2) * entry.h],
                                                     [(cx + bw / 2) * entry.w, (cy + bh / 2) * entry.h]]))
        elif len(v) >= 6 and len(v) % 2 == 0:
            pts = [[v[i] * entry.w, v[i + 1] * entry.h] for i in range(0, len(v), 2)]
            entry.anns.append(Annotation(cls, "obb" if (obb and len(pts) == 4) else "poly", pts))
        else:
            continue
        n += 1
    return n
