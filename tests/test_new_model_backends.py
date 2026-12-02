"""ONNX fixtures for object queries and pixel maps without PyTorch."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnx
from onnx import helper, numpy_helper

from mlide import autolabel, knowledge, tracking_workflow
from mlide.ui.live_test import draw_semantic


def _fixture(path, output, metadata):
    value = numpy_helper.from_array(output)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=value)],
        "model",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 64, 96])],
        [helper.make_tensor_value_info("output0", value.data_type, list(output.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, metadata)
    onnx.save(model, path)
    return autolabel.load_model(path)


class BackendTest(unittest.TestCase):
    def test_rtdetr_stretch_and_normalized_queries(self):
        rows = np.array([[[0.5, 0.5, 0.5, 0.5, 0.95, 1],
                          [0.5, 0.5, 0.5, 0.5, 0.90, 1],
                          [0.2, 0.2, 0.1, 0.1, 0.10, 0]]], np.float32)
        with tempfile.TemporaryDirectory() as work:
            model = _fixture(Path(work) / "best.onnx", rows,
                             {"task": "detect", "head": "RTDETRDecoder", "names": "{0:'a',1:'b'}"})
        original_session = model.sess
        def run(outputs, inputs):
            np.testing.assert_allclose(inputs["images"], 1.0, atol=1e-6)
            return original_session.run(outputs, inputs)
        model.sess = SimpleNamespace(run=run)
        predictions = model.predict(np.full((20, 200, 3), 255, np.uint8), 0.4)
        self.assertEqual(len(predictions), 2)
        self.assertEqual([item.name for item in predictions], ["b", "b"])
        np.testing.assert_allclose(predictions[0].box, [50, 5, 150, 15])

    def test_semantic_crops_borders_and_preserves_class_ids(self):
        image = np.zeros((20, 96, 3), np.uint8)
        logits = np.full((1, 3, 64, 96), -4, np.float32)
        logits[0, 0, 22:42, :48] = 4
        logits[0, 1, 22:42, 48:] = 4
        logits[0, 2, :22] = logits[0, 2, 42:] = 4
        class_map = np.full((1, 64, 96), 2, np.uint8)
        class_map[0, 22:42, :48] = 0
        class_map[0, 22:42, 48:] = 1
        meta = {"task": "semantic", "names": "{0:'background',1:'road',2:'border'}"}
        with tempfile.TemporaryDirectory() as work:
            for name, output in [("logits", logits), ("class_map", class_map)]:
                with self.subTest(name=name):
                    model = _fixture(Path(work) / f"{name}.onnx", output, meta)
                    mask = model.predict_mask(image)
                    self.assertEqual(mask.shape, image.shape[:2])
                    self.assertTrue((mask[:, :48] == 0).all())
                    self.assertTrue((mask[:, 48:] == 1).all())
                    overlay = draw_semantic(image, mask, dict(enumerate(model.names)))
                    self.assertFalse(overlay[:, :48].any())
                    self.assertTrue(overlay[:, 48:].any())
                    with self.assertRaises(ValueError):
                        tracking_workflow.check_tracking_detector(model)

    def test_binary_logits_and_semantic_training_metrics(self):
        image = np.zeros((64, 96, 3), np.uint8)
        logits = np.ones((1, 1, 16, 24), np.float32)
        logits[:, :, :, :12] = -1
        with tempfile.TemporaryDirectory() as work:
            model = _fixture(Path(work) / "binary.onnx", logits, {"task": "semantic", "names": "{0:'road'}"})
            mask = model.predict_mask(image)
        self.assertTrue((mask[:, :48] == 0).all())
        self.assertTrue((mask[:, 48:] == 1).all())
        series = knowledge.parse_rows([
            {"epoch": "1", "metrics/mIoU": "0.24", "metrics/pixel_acc": "0.9"},
            {"epoch": "2", "metrics/mIoU": "0.39", "metrics/pixel_acc": "0.8"},
        ])
        self.assertEqual(knowledge.fitness(series), [0.24, 0.39])
        self.assertEqual(series["pixel_acc"], [0.9, 0.8])


if __name__ == "__main__":
    unittest.main()
