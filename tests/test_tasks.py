"""Задачи кроме детекции: метрики, экспорт, формат по умолчанию, советник."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlide import knowledge as K  # noqa: E402
from mlide.formats import MODEL_FAMILIES, ExportOptions, write_train_script  # noqa: E402
from mlide.model import Project  # noqa: E402


def test_fitness():
    rows = [{"epoch": "1", "metrics/mAP50(B)": "0.9", "metrics/mAP50-95(B)": "0.8",
             "metrics/mAP50(M)": "0.2", "metrics/mAP50-95(M)": "0.1"}]
    S = K.parse_rows(rows)
    assert S["map50"][0] == 0.2 and S["b_map50"][0] == 0.9      # главная метрика сегментации - маски
    assert K.fitness(S)[0] > 0.1 * 0.2 + 0.9 * 0.1
    S = K.parse_rows([{"epoch": "1", "metrics/accuracy_top1": "0.7"}, {"epoch": "2", "metrics/accuracy_top1": "0.9"}])
    assert K.fitness(S) == [0.7, 0.9]                            # классификация: по точности
    print("ok fitness")


def test_family_fallback():
    assert MODEL_FAMILIES["YOLO12"][1] is None and MODEL_FAMILIES["YOLOv9"][1] is None
    with tempfile.TemporaryDirectory() as d:
        o = ExportOptions(fmt="ultra_seg", family="YOLO12", size="s")
        write_train_script(Path(d), o)
        txt = (Path(d) / "train.py").read_text(encoding="utf-8")
        assert "yolo11s-seg.pt" in txt, txt[:300]
    print("ok family fallback")


def test_guess_format_and_advice():
    from mlide.ui.dialogs import _guess_format
    p = Project()
    assert _guess_format(p) == "ultra_det"
    print("ok guess format")


if __name__ == "__main__":
    test_fitness()
    test_family_fallback()
    test_guess_format_and_advice()
    print("ALL OK")
