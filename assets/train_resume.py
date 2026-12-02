"""Resume an interrupted Ultralytics run using the Python selected in ML IDE."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(path: str) -> int:
    from ultralytics import YOLO

    model = YOLO(path)
    checkpoint = model.ckpt or {}
    next_epoch = checkpoint.get("epoch", -1) + 1
    arguments = checkpoint.get("train_args") or {}
    epochs = arguments.get("epochs")
    if next_epoch <= 0 or checkpoint.get("optimizer") is None or (epochs and next_epoch >= epochs):
        # Some Ultralytics versions otherwise silently begin a fresh, unrelated training run.
        print("[ML IDE] resume unavailable: choose last.pt from an interrupted run after its first saved epoch.")
        return 2
    data = arguments.get("data")
    if isinstance(data, (str, Path)) and Path(data).is_absolute() and not Path(data).exists():
        print(f"[ML IDE] resume dataset missing: {data}")
        return 2

    def report_run(trainer):
        info = {"directory": str(trainer.save_dir.resolve()), "epochs": trainer.epochs}
        print("[ML IDE] resume run: " + json.dumps(info, ensure_ascii=False))

    model.add_callback("on_train_start", report_run)
    model.train(resume=True)
    try:
        model.val()
    except Exception as error:
        print("[ML IDE] validation failed:", error)
    try:
        model.export(format="onnx")
    except Exception as error:
        print("[ML IDE] export failed:", error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
