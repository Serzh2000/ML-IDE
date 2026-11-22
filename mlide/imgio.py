"""Unicode-safe image I/O (cv2.imread breaks on non-ASCII Windows paths)."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


Image.MAX_IMAGE_PIXELS = None            # снимки со спутников и сканы больше 89 Мп - не «бомбы», а обычные данные

_HEIF_STATE = [None]                     # None - не проверяли, True/False - pillow_heif зарегистрирован / недоступен


def _ensure_heif() -> bool:
    if _HEIF_STATE[0] is None:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _HEIF_STATE[0] = True
        except Exception:  # noqa
            _HEIF_STATE[0] = False
    return bool(_HEIF_STATE[0])


def _probe_extra_exts() -> set:
    """Расширения, которые реально читаются в этой установке: AVIF - если Pillow собран с ним, HEIC/HEIF - если есть pillow_heif."""
    ex = set()
    try:
        from PIL import features
        if features.check("avif"):
            ex.add(".avif")
    except Exception:  # noqa
        pass
    try:
        import importlib.util
        if importlib.util.find_spec("pillow_heif") is not None and _ensure_heif():
            ex |= {".heic", ".heif", ".avif"}
    except Exception:  # noqa
        pass
    return ex


EXTRA_EXTS = _probe_extra_exts()
IMAGE_EXTS |= EXTRA_EXTS


def dialog_filter() -> str:
    """Маска для диалога выбора файлов: только то, что читается здесь."""
    return " ".join("*" + e for e in sorted(IMAGE_EXTS, key=lambda e: (e not in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"), e)))


def canon_path(p) -> str:
    """Единый вид пути: полный и нормализованный; короткие имена 8.3 (Users/RUNNER~1) раскрываются, а подстановленные диски
    (subst, сетевые) остаются как есть - иначе относительный путь к проекту терялся бы."""
    s = os.path.abspath(str(p))
    return str(Path(s).resolve()) if "~" in s else s


def is_image(p) -> bool:
    return Path(p).suffix.lower() in IMAGE_EXTS


def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    try:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # applies EXIF orientation
    except cv2.error:                                # пустой или битый файл: cv2.error вместо None
        img = None
    if img is None:
        img = _pil_read(path)                        # AVIF / HEIC и редкие варианты, которых нет в cv2
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def _pil_read(path):
    from PIL import ImageOps
    try:
        if Path(path).suffix.lower() in (".heic", ".heif", ".avif"):
            _ensure_heif()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            arr = np.asarray(im.convert("RGB"))
        return np.ascontiguousarray(arr[:, :, ::-1])
    except Exception:  # noqa
        return None


def imwrite(path, img, quality: int = 95):
    ext = Path(path).suffix.lower() or ".jpg"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    try:
        ok, buf = cv2.imencode(ext, img, params)
    except cv2.error as e:                           # неизвестное расширение / пустой кадр: ошибка ввода-вывода, а не cv2.error
        raise IOError(f"Cannot encode image: {path} ({str(e).strip().splitlines()[-1] if str(e).strip() else 'cv2.error'})") from e
    if not ok:
        raise IOError(f"Cannot encode image: {path}")
    tmp = f"{path}.{os.getpid()}.tmp"                # запись во временный файл и атомарная замена: сбой не оставит обрезанный файл
    try:
        buf.tofile(tmp)
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def exif_orientation(path) -> int:
    try:
        with Image.open(path) as im:
            return int(im.getexif().get(274, 1))
    except Exception:
        return 1


def size_of(path) -> tuple[int, int]:
    """(width, height) honouring EXIF rotation, same as imread()."""
    if Path(path).suffix.lower() in (".heic", ".heif"):
        _ensure_heif()
    with Image.open(path) as im:
        w, h = im.size
        try:
            if im.format != "TIFF" and int(im.getexif().get(274, 1)) in (5, 6, 7, 8):      # TIFF: Pillow уже поменял размер местами
                w, h = h, w
        except Exception:
            pass
    return w, h


def rel_or_abs(path: Path, base: Path) -> str:
    try:
        return os.path.relpath(path, base)
    except ValueError:
        return str(path)
