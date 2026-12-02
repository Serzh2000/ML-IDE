"""Tracking dataset parsing and validation. Run: python tests/test_tracking_data.py"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlide.tracking_data import TrackingDataCancelled, TrackLabel, load_tracking_sequences, split_tracking_sequences


class TrackingDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _sequence(self, path, rows, numbers=(1, 2), image_dir="img1", extension=".jpg", metadata=True):
        folder = self.root / path
        (folder / image_dir).mkdir(parents=True)
        (folder / "gt").mkdir()
        if metadata:
            (folder / "seqinfo.ini").write_text(
                f"[Sequence]\nname={folder.name}\nimDir={image_dir}\nimExt={extension}\n"
                f"seqLength={max(numbers)}\nframeRate=29.97\n",
                encoding="utf-8-sig",
            )
        for number in numbers:
            (folder / image_dir / f"{number:06d}{extension}").touch()
        (folder / "gt" / "gt.txt").write_text(rows, encoding="utf-8-sig")
        return folder

    def _cvat(self, name, tracks, names=("car", "person"), numbers=(0, 1, 2, 3, 4, 5), native=False):
        folder = self.root / name
        image_dir = folder / ("images" if native else "img1")
        image_dir.mkdir(parents=True)
        for number in numbers:
            basename = f"frame_{number:06d}.png" if native else f"{number:06d}.png"
            (image_dir / basename).touch()
        names = "".join(f"<label><name>{name}</name></label>" for name in names)
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<annotations><version>1.1</version><meta><task><mode>interpolation</mode>
<labels>{names}</labels></task></meta>{tracks}</annotations>"""
        (folder / "annotations.xml").write_text(xml, encoding="utf-8")
        return folder

    def test_sparse_frames_class_and_ignored_rows(self):
        folder = self._sequence(
            "Клип 1",
            "7,17,2,4,10,20,1,7,-1\n"
            "1,17,1,1,5,6,1,7,0.25\n"
            "3,999,1,1,5,6,1,2,0\n"
            "4,-1,0,0,0,0,0,0,0\n\n",
            numbers=(7, 1, 3), image_dir="Кадры", extension=".PNG",
        )
        sequence, = load_tracking_sequences(folder)
        self.assertEqual(sequence.name, "Клип 1")
        self.assertEqual(sequence.fps, 29.97)
        self.assertEqual([frame.number for frame in sequence.frames], [1, 3, 7])
        self.assertTrue(sequence.frames[0].image.samefile(folder / "Кадры" / "000001.PNG"))
        self.assertEqual(sequence.frames[0].labels, (TrackLabel(17, 7, (0, 0, 5, 6)),))
        self.assertEqual(sequence.frames[1].labels, ())
        self.assertEqual(sequence.frames[2].labels, (TrackLabel(17, 7, (1, 3, 11, 23)),))

    def test_mot15_defaults_and_standard_dataset_root(self):
        self._sequence("train/legacy-one", "1,1,2.5,-1,5,6,1,-1,-1,-1\n", metadata=False)
        self._sequence("train/legacy-two", "2,1.0,1,1,5,6\n")
        unlabelled = self._sequence("test/held-out", "")
        (unlabelled / "gt" / "gt.txt").unlink()
        one, two = load_tracking_sequences(self.root)
        self.assertEqual((one.name, two.name), ("legacy-one", "legacy-two"))
        self.assertEqual(one.frames[0].labels, (TrackLabel(1, 1, (1.5, -2, 6.5, 4)),))
        self.assertEqual(two.frames[1].labels, (TrackLabel(1, 1, (0, 0, 5, 6)),))

    def test_invalid_ground_truth_has_filename_and_line_number(self):
        for name, rows, expected in (
            ("missing", "3,4,1,1,10,10,1,1,1", "нет изображения для размеченного кадра 3"),
            ("duplicate", "1,4,1,1,10,10\n1,4,1,1,10,10", "ID 4 повторяется в кадре 1"),
            ("invalid_size", "1,4,1,1,0,10", "ширина и высота — положительными"),
        ):
            with self.subTest(name=name):
                folder = self._sequence(name, rows)
                with self.assertRaisesRegex(ValueError, rf"gt\.txt, строка [12]: .*{expected}"):
                    load_tracking_sequences(folder)

    def test_invalid_metadata_and_empty_path(self):
        folder = self._sequence("invalid", "")
        ini = folder / "seqinfo.ini"
        ini.write_text("[Other]\nframeRate=1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"seqinfo\.ini.+\[Sequence\]"):
            load_tracking_sequences(folder)
        with self.assertRaisesRegex(ValueError, "Папка датасета трекинга не найдена"):
            load_tracking_sequences(self.root / "missing")

    def test_split_keeps_mot17_variants_together(self):
        for name in ("MOT17-01-DPM", "MOT17-01-FRCNN", "MOT17-01-SDP", "MOT17-02-DPM", "Different Clip"):
            self._sequence(name, "1,1,1,1,5,6\n")
        sequences = load_tracking_sequences(self.root)
        train, val = split_tracking_sequences(sequences, 0.3, seed=10)
        train_names = {sequence.name for sequence in train}
        val_names = {sequence.name for sequence in val}
        variants = {sequence.name for sequence in sequences if "MOT17-01" in sequence.name}
        self.assertFalse(train_names & val_names)
        self.assertEqual(len(train_names | val_names), 5)
        self.assertTrue(variants <= train_names or variants <= val_names)
        self.assertEqual((train, val), split_tracking_sequences(list(reversed(sequences)), 0.3, seed=10))
        with self.assertRaisesRegex(ValueError, "две разные видеопоследовательности"):
            split_tracking_sequences([sequence for sequence in sequences if sequence.name in variants])
        with self.assertRaisesRegex(ValueError, "Доля проверки"):
            split_tracking_sequences(sequences, 1)

    def test_cvat_interpolates_upright_boxes_and_respects_outside(self):
        folder = self._cvat("Видеозадача", """
<track id="0" label="person">
  <box frame="0" xtl="0" ytl="0" xbr="10" ybr="20" outside="0" keyframe="1"/>
  <box frame="2" xtl="2" ytl="4" xbr="12" ybr="24" outside="1" keyframe="1"/>
  <box frame="4" xtl="4" ytl="6" xbr="14" ybr="26" outside="0" keyframe="1" occluded="1"/>
</track>""")
        sequence, = load_tracking_sequences(folder)
        self.assertEqual(sequence.name, "Видеозадача")
        self.assertEqual(sequence.class_names, ("car", "person"))
        self.assertEqual([frame.number for frame in sequence.frames], [1, 2, 3, 4, 5, 6])
        self.assertTrue(sequence.frames[0].image.samefile(folder / "img1" / "000000.png"))
        self.assertEqual([frame.labels for frame in sequence.frames], [
            (TrackLabel(0, 1, (0, 0, 10, 20)),), (TrackLabel(0, 1, (1, 2, 11, 22)),),
            (), (), (TrackLabel(0, 1, (4, 6, 14, 26)),), (TrackLabel(0, 1, (4, 6, 14, 26)),),
        ])

    def test_cvat_native_and_one_based_numbering(self):
        track = """<track id="19" label="car">
  <box frame="1" xtl="1.5" ytl="2" xbr="10" ybr="20" outside="0" keyframe="1"/>
</track>"""
        self._cvat("native", track, numbers=(1, 2), native=True)
        self._cvat("one-based", track, numbers=(1, 2, 3))
        native, one_based = load_tracking_sequences(self.root)
        self.assertEqual(native.frames[0].number, 2)
        self.assertEqual(native.frames[0].image.name, "frame_000001.png")
        self.assertEqual(native.frames[0].labels, (TrackLabel(19, 0, (1.5, 2, 10, 20)),))
        self.assertEqual(one_based.frames[0].labels, ())
        self.assertEqual(one_based.frames[1].labels, native.frames[0].labels)

    def test_cvat_rejects_mixed_class_orders_or_formats(self):
        first = self._cvat("first", "")
        self._cvat("second", "", names=("person", "car"))
        with self.assertRaisesRegex(ValueError, "одинаковые классы в одинаковом порядке"):
            load_tracking_sequences(self.root)
        # A sequence with both formats is still read as MOT.
        (first / "gt").mkdir()
        (first / "gt" / "gt.txt").write_text("1,1,1,1,10,20", encoding="utf-8")
        (first / "img1" / "000000.png").unlink()
        mot, = load_tracking_sequences(first)
        self.assertIsNone(mot.class_names)
        self.assertEqual(mot.frames[0].labels, (TrackLabel(1, 1, (0, 0, 10, 20)),))
        with self.assertRaisesRegex(ValueError, "датасет одного формата"):
            load_tracking_sequences(self.root)

    def test_cvat_invalid_shape_and_missing_frame(self):
        polygon = '<polygon frame="0" points="0,0;4,5;2,1" outside="0" keyframe="1"/>'
        out_of_range = '<box frame="10" xtl="0" ytl="0" xbr="10" ybr="20" outside="0" keyframe="1"/>'
        for name, shape, error in (
            ("polygon", polygon, "треки обычных прямоугольных рамок"),
            ("missing", out_of_range, "нет изображения для размеченного кадра 10"),
        ):
            with self.subTest(name=name):
                folder = self._cvat(name, f'<track id="7" label="person">{shape}</track>')
                with self.assertRaisesRegex(ValueError, rf"annotations\.xml, трек 7: .*{error}"):
                    load_tracking_sequences(folder)

    def test_cancel_between_sequences(self):
        self._sequence("a", "1,1,1,1,10,10")
        self._sequence("b", "invalid")
        cancel = iter((False, True)).__next__
        with self.assertRaises(TrackingDataCancelled):
            load_tracking_sequences(self.root, cancel=cancel)


if __name__ == "__main__":
    unittest.main()
