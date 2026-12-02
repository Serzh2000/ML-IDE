"""Read MOTChallenge and CVAT Video annotations for tracking."""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
import configparser
import math
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrackLabel:
    track_id: int
    cls: int
    box: tuple[float, float, float, float]  # 0-based pixel coordinates, xyxy


@dataclass(frozen=True)
class TrackingFrame:
    number: int  # 1-based frame number in the source sequence
    image: Path
    labels: tuple[TrackLabel, ...]


@dataclass(frozen=True)
class TrackingSequence:
    name: str
    frames: tuple[TrackingFrame, ...]
    fps: float | None = None
    class_names: tuple[str, ...] | None = None  # CVAT IDs are indices in this tuple


class TrackingDataCancelled(RuntimeError):
    """Dataset reading was cancelled by the caller."""


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_MOT17_VARIANT = re.compile(r"(mot17-\d+)-(?:dpm|frcnn|sdp)")


def _is_sequence(path: Path) -> bool:
    return path.is_dir() and ((path / "seqinfo.ini").is_file() or
                              (path / "gt" / "gt.txt").is_file() or (path / "img1").is_dir() or
                              (path / "annotations.xml").is_file())


def _image_paths(folder: Path, extension: str = "", length: int | None = None,
                 *, allow_zero: bool = False, prefix: str = "") -> dict[int, Path]:
    if not folder.is_dir():
        raise ValueError(f"Папка с кадрами не найдена: {folder}")
    extensions = {extension} if extension else _IMAGE_EXTENSIONS
    images = {}
    for path in folder.iterdir():
        stem = path.stem.removeprefix(prefix) if path.stem.startswith(prefix) else ""
        if (path.suffix.lower() not in extensions or not stem.isascii() or
                not stem.isdecimal() or not path.is_file()):
            continue
        number = int(stem)
        if (number == 0 and not allow_zero) or (length is not None and number > length):
            raise ValueError(f"Номер кадра вне диапазона последовательности: {path}")
        if number in images:
            raise ValueError(f"Два изображения с номером кадра {number}: {images[number]} и {path}")
        images[number] = path
    if not images:
        example = f"{prefix}{0 if allow_zero else 1:06d}.jpg"
        raise ValueError(f"В папке нет изображений с номерами кадров (например, {example}): {folder}")
    return images


def _integer(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        number = float(value)
        if number.is_integer():
            return int(number)
        raise ValueError(f"Ожидалось целое число: {value}") from None


def _parse_label(line: str) -> tuple[int, TrackLabel] | None:
    fields = line.strip().split(",")
    if len(fields) not in (6, 7, 8, 9, 10):
        raise ValueError("ожидаются 6–10 полей MOT, разделённых запятыми")
    mark = float(fields[6]) if len(fields) >= 7 else 1.0
    if not math.isfinite(mark):
        raise ValueError("признак учёта объекта должен быть конечным числом")
    if mark == 0:
        return None
    # MOT15 has 10 columns and ends in world coordinates. MOT16/17/20 has 9
    # columns and ends in class and visibility. Missing classes default to person.
    cls = _integer(fields[7]) if len(fields) in (8, 9) else 1
    if len(fields) == 9:
        visible = float(fields[8])
        if visible == 0:
            return None
        if visible != -1 and not 0 < visible <= 1:
            raise ValueError("видимость должна быть в диапазоне 0–1 или -1 (неизвестно)")
    frame, track_id = map(_integer, fields[:2])
    if frame < 1 or track_id < 1 or cls < 0:
        raise ValueError("номер кадра и ID объекта должны быть положительными, класс — неотрицательным")
    x, y, width, height = map(float, fields[2:6])
    if (not all(map(math.isfinite, (x, y, x + width, y + height))) or
            width <= 0 or height <= 0):
        raise ValueError("координаты рамки должны быть конечными, ширина и высота — положительными")
    # MOTChallenge defines the top-left image pixel as (1, 1).
    x -= 1
    y -= 1
    return frame, TrackLabel(track_id, cls, (x, y, x + width, y + height))


def _read_ground_truth(path: Path, images: dict[int, Path]) -> dict[int, dict[int, TrackLabel]]:
    if not path.is_file():
        raise ValueError(f"Не найден файл разметки MOT: {path}")
    labels: dict[int, dict[int, TrackLabel]] = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                parsed = _parse_label(line)
                if parsed is None:
                    continue
                number, label = parsed
                if number not in images:
                    raise ValueError(f"нет изображения для размеченного кадра {number}")
                frame_labels = labels.setdefault(number, {})
                if label.track_id in frame_labels:
                    raise ValueError(f"ID {label.track_id} повторяется в кадре {number}")
                frame_labels[label.track_id] = label
            except ValueError as exc:
                raise ValueError(f"{path}, строка {line_number}: {exc}") from exc
    return labels


def _read_mot_sequence(folder: Path) -> TrackingSequence:
    ini = folder / "seqinfo.ini"
    metadata = configparser.ConfigParser(interpolation=None)
    try:
        if ini.is_file():
            with ini.open(encoding="utf-8-sig") as stream:
                metadata.read_file(stream)
            if "Sequence" not in metadata:
                raise ValueError("нет раздела [Sequence]")
        name = metadata.get("Sequence", "name", fallback=folder.name).strip() or folder.name
        image_dir = folder / metadata.get("Sequence", "imDir", fallback="img1")
        extension = metadata.get("Sequence", "imExt", fallback="").strip().lower()
        if extension and not extension.startswith("."):
            extension = f".{extension}"
        length = metadata.getint("Sequence", "seqLength", fallback=None)
        fps = metadata.getfloat("Sequence", "frameRate", fallback=None)
        if length is not None and length < 1:
            raise ValueError("seqLength должен быть положительным")
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("frameRate должен быть положительным конечным числом")
    except (configparser.Error, OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать параметры последовательности {ini}: {exc}") from exc
    images = _image_paths(image_dir, extension, length)
    labels = _read_ground_truth(folder / "gt" / "gt.txt", images)
    frames = tuple(TrackingFrame(number, image, tuple(labels.get(number, {}).values()))
                   for number, image in sorted(images.items()))
    return TrackingSequence(name, frames, fps)


@dataclass(frozen=True)
class _CvatBox:
    number: int
    outside: bool
    box: tuple[float, float, float, float]


def _read_cvat_boxes(track: ET.Element) -> list[_CvatBox]:
    boxes = []
    for element in track:
        if element.tag != "box" or float(element.get("rotation", "0")) % 360:
            raise ValueError("поддерживаются только треки обычных прямоугольных рамок")
        number = _integer(element.attrib["frame"]) + 1
        outside = element.attrib["outside"]
        x1, y1, x2, y2 = (float(element.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
        if number < 1 or outside not in ("0", "1"):
            raise ValueError("некорректный номер кадра или значение outside")
        if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
            raise ValueError("некорректные координаты рамки")
        boxes.append(_CvatBox(number, outside == "1", (x1, y1, x2, y2)))
    boxes.sort(key=lambda box: box.number)
    if len({box.number for box in boxes}) != len(boxes):
        raise ValueError("у одного трека несколько рамок на одном кадре")
    return boxes


def _interpolate_cvat_track(boxes: list[_CvatBox], numbers: list[int], track_id: int, cls: int,
                            labels: dict[int, list[TrackLabel]]) -> None:
    for index, box in enumerate(boxes):
        if box.outside:
            continue
        next_box = boxes[index + 1] if index + 1 < len(boxes) else None
        start = bisect_left(numbers, box.number)
        stop = bisect_left(numbers, next_box.number) if next_box else len(numbers)
        for frame in numbers[start:stop]:
            coords = box.box
            if next_box is not None and frame != box.number:
                weight = (frame - box.number) / (next_box.number - box.number)
                coords = tuple(a + weight * (b - a) for a, b in zip(box.box, next_box.box))
            labels.setdefault(frame, []).append(TrackLabel(track_id, cls, coords))


def _read_cvat_sequence(folder: Path) -> TrackingSequence:
    xml = folder / "annotations.xml"
    try:
        root = ET.parse(xml).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Не удалось разобрать XML CVAT {xml}: {exc}") from exc
    task = root.find("meta/task")
    if (root.tag != "annotations" or task is None or root.find("image") is not None or
            task.findtext("mode", "interpolation") != "interpolation"):
        raise ValueError(f"Ожидается экспорт одной видеозадачи CVAT Video: {xml}")
    class_names = tuple((name.text or "").strip() for name in task.findall("labels/label/name"))
    if not class_names or not all(class_names) or len(set(class_names)) != len(class_names):
        raise ValueError(f"В CVAT должны быть уникальные имена классов в meta/task/labels: {xml}")
    classes = {name: index for index, name in enumerate(class_names)}

    image_dir = folder / "img1"
    is_native = not image_dir.is_dir()
    if is_native:
        image_dir = folder / "images"
    images = _image_paths(image_dir, allow_zero=True, prefix="frame_" if is_native else "")
    if is_native or 0 in images:
        images = {number + 1: path for number, path in images.items()}
    numbers = sorted(images)
    labels: dict[int, list[TrackLabel]] = {}
    track_ids = set()
    for track in root.findall("track"):
        try:
            track_id = _integer(track.attrib["id"])
            if track_id < 0 or track_id in track_ids:
                raise ValueError("ID трека должен быть уникальным и неотрицательным")
            cls = classes[track.attrib["label"]]
            boxes = _read_cvat_boxes(track)
            for box in boxes:
                if not box.outside and box.number not in images:
                    raise ValueError(f"нет изображения для размеченного кадра {box.number - 1} (номер в XML)")
        except KeyError as exc:
            raise ValueError(f"{xml}, трек {track.get('id', '?')}: неизвестный класс или отсутствует поле {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"{xml}, трек {track.get('id', '?')}: {exc}") from exc
        track_ids.add(track_id)
        _interpolate_cvat_track(boxes, numbers, track_id, cls, labels)

    frames = tuple(TrackingFrame(number, images[number], tuple(labels.get(number, ()))) for number in numbers)
    return TrackingSequence(folder.name, frames, class_names=class_names)


def load_tracking_sequences(source: str | Path, *,
                            cancel: Callable[[], bool] | None = None) -> list[TrackingSequence]:
    """Load one sequence, a folder of sequences, or a dataset with a train subfolder.

    CVAT Video XML uses zero-based frame numbers. Its native images/frame_N files
    also use zero-based numbers. A custom img1/N directory is zero-based only if
    a file with number 0 is present. Otherwise it must use one-based numbers.
    """
    root = Path(source).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Папка датасета трекинга не найдена: {root}")
    try:
        if _is_sequence(root):
            paths = [root]
        else:
            paths = sorted(path for path in root.iterdir() if _is_sequence(path))
            if not paths and (root / "train").is_dir():
                paths = sorted(path for path in (root / "train").iterdir() if _is_sequence(path))
        if not paths:
            raise ValueError(f"Не найдены последовательности MOT или CVAT Video: {root}")
        sequences = []
        for path in paths:
            if cancel is not None and cancel():
                raise TrackingDataCancelled()
            if (path / "annotations.xml").is_file() and not (path / "gt" / "gt.txt").is_file():
                sequences.append(_read_cvat_sequence(path))
            else:
                sequences.append(_read_mot_sequence(path))
        if cancel is not None and cancel():
            raise TrackingDataCancelled()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Не удалось прочитать датасет трекинга в {root}: {exc}") from exc
    if len({sequence.name.casefold() for sequence in sequences}) != len(sequences):
        raise ValueError("В датасете повторяются имена последовательностей")
    class_names = sequences[0].class_names
    if any((sequence.class_names is None) != (class_names is None) for sequence in sequences):
        raise ValueError("Выберите датасет одного формата: MOT или CVAT Video")
    if any(sequence.class_names != class_names for sequence in sequences):
        raise ValueError("Во всех последовательностях CVAT нужны одинаковые классы в одинаковом порядке")
    return sequences


def split_tracking_sequences(sequences: list[TrackingSequence], val_fraction: float = 0.2,
                             seed: int = 42) -> tuple[list[TrackingSequence], list[TrackingSequence]]:
    """Split into train and validation without sharing a sequence across the split."""
    if not 0 < val_fraction < 1:
        raise ValueError("Доля проверки должна быть больше 0 и меньше 1")
    groups: dict[str, list[TrackingSequence]] = {}
    for sequence in sorted(sequences, key=lambda item: item.name.casefold()):
        name = sequence.name.casefold()
        variant = _MOT17_VARIANT.fullmatch(name)  # DPM/FRCNN/SDP variants have identical images
        groups.setdefault(variant[1] if variant else name, []).append(sequence)
    if len(groups) < 2:
        raise ValueError("Для разделения на обучение и проверку нужны хотя бы две разные видеопоследовательности")
    group_names = sorted(groups)
    random.Random(seed).shuffle(group_names)
    num_val = max(1, min(len(groups) - 1, round(len(groups) * val_fraction)))
    train = [sequence for name in group_names[num_val:] for sequence in groups[name]]
    val = [sequence for name in group_names[:num_val] for sequence in groups[name]]
    return train, val
