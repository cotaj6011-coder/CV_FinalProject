"""由 CPU 執行的提交版權重與驗證報告回歸測試。"""

import csv
import tempfile
import unittest
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from demo.services.classifier import classify, load_classifier
from demo.services.detector import detect, detection_thresholds, load_detector
from demo.services.explainability import gradcam
from demo.services.inference import results_at_threshold
from demo.utils.device import run_with_cpu_fallback
from demo.utils.image import annotate, decode_image
from tools.factoryvision_common import THRESHOLD_REPORT, filter_detections, read_json, stage_config, stage_module
from tools.optimize_threshold import GRID, SOURCE, five_folds, image_sweep, source_groups
from tools.visualize_gradcam import run as run_gradcam


def fixture_image():
    y, x = np.indices((200, 200))
    return Image.fromarray(((x * 3 + y * 5 + (x // 11) * (y // 7)) % 256).astype("uint8"))


class ThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = stage_config(3)
        cls.classes = cls.config["class_order"]
        cls.records = read_json(SOURCE)
        cls.metrics = stage_module(3, "metrics")

    def test_boundary_and_class_filtering(self):
        predictions = [
            {"class_id": 0, "confidence": 0.25},
            {"class_id": 1, "confidence": 0.25},
            {"class_id": 0, "confidence": 0.249999},
        ]
        self.assertEqual(filter_detections(predictions, [0.25, 0.5]), predictions[:1])
        self.assertEqual(len(predictions), 3)

    def test_archived_baseline_reproduces_per_class_metrics(self):
        summary = self.metrics.evaluate_threshold(self.records, 0.25, self.classes)[0]
        self.assertEqual(summary, read_json(SOURCE.with_name("summary.json"))["fixed_threshold_metrics"])
        self.assertEqual([summary["micro"][key] for key in ("tp", "fp", "fn")], [446, 185, 195])

    def test_sweep_matches_original_at_sparse_thresholds(self):
        count = image_sweep(self.records, len(self.classes), 0.5).sum(axis=0)
        for threshold in (0.01, 0.11, 0.25, 0.54, 0.90):
            with self.subTest(threshold=threshold):
                summary = self.metrics.evaluate_threshold(self.records, threshold, self.classes)[0]
                reference = [[r[key] for key in ("tp", "fp", "fn")] for r in summary["per_class"]]
                np.testing.assert_array_equal(count[list(GRID).index(threshold)], reference)

    def test_full_class_thresholds_match_original(self):
        thresholds = detection_thresholds("T2")
        filtered = [dict(row, predictions=filter_detections(row["predictions"], thresholds)) for row in self.records]
        summary = self.metrics.evaluate_threshold(filtered, 0.0, self.classes)[0]
        self.assertEqual([summary["micro"][key] for key in ("tp", "fp", "fn")], [460, 189, 181])
        with self.assertRaises(ValueError):
            detection_thresholds("manual", float("nan"))

    def test_fold_assignments_hold_source_groups_together(self):
        expected, split = source_groups(self.records)
        self.assertEqual(split, "confirmed_overlap_groups")
        with THRESHOLD_REPORT.with_name("fold_assignments.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({row["image"]: row["group"] for row in rows}, expected)
        by_group = defaultdict(set)
        for row in rows:
            by_group[row["group"]].add(row["fold"])
        self.assertTrue(all(len(folds) == 1 for folds in by_group.values()))
        self.assertEqual({row["fold"] for row in rows}, {"1", "2", "3", "4", "5"})
        images = sorted(expected)
        groups = [expected[image] for image in images]
        actual_folds = {
            images[i]: str(fold)
            for fold, (_, test) in enumerate(five_folds(groups, self.config["seed"]), 1)
            for i in test
        }
        self.assertEqual(actual_folds, {row["image"]: row["fold"] for row in rows})

    def test_external_group_manifest_requires_full_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "groups.csv"
            manifest.write_text("image,group\nVAL_0001.png,coil-a\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                source_groups(self.records, manifest)

    def test_filter_does_not_mutate_cached_analysis(self):
        raw = {"classifications": {}, "requested_device": "cpu", "detection": {
            "predictions": [{"class_id": 0, "confidence": 0.2}], "elapsed_ms": 7.0
        }}
        fixed = results_at_threshold(raw, "fixed", detection_thresholds("fixed"))
        t2 = results_at_threshold(raw, "T2", detection_thresholds("T2"))
        self.assertEqual(fixed["detection"]["predictions"], [])
        self.assertEqual(t2["detection"]["predictions"], raw["detection"]["predictions"])
        self.assertEqual(t2["detection"]["elapsed_ms"], fixed["detection"]["elapsed_ms"])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.image = fixture_image()
        cls.names = tuple(stage_config(3)["class_order"])
        cls.models = [load_classifier(stage) for stage in (1, 2)]

    def test_checkpoint_class_mapping_and_probabilities(self):
        for classifier, shape in zip(self.models, ((1, 1, 128, 128), (1, 3, 224, 224))):
            with self.subTest(shape=shape):
                self.assertEqual(classifier.class_order, self.names)
                self.assertEqual(tuple(classifier.prepare(self.image).shape), shape)
                prediction = classify(classifier, self.image)
                self.assertEqual(tuple(prediction["probabilities"]), self.names)
                self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0, places=5)

    def test_gradcam_produces_image_with_all_parameters_frozen(self):
        for model, layer, shape in zip(self.models, ("features.6", "features.12"), ([32, 32], [7, 7])):
            with self.subTest(layer=layer), torch.inference_mode():
                self.assertTrue(all(not p.requires_grad for p in model.model.parameters()))
                explanation = gradcam(model, self.image, classify(model, self.image)["class_id"])
                self.assertEqual(explanation["target_layer"], layer)
                self.assertEqual(explanation["feature_shape"], shape)
                self.assertFalse(explanation["flat"])
                for kind in ("heatmap", "overlay"):
                    self.assertEqual(explanation[kind].size, self.image.size)
                    self.assertEqual(explanation[kind].mode, "RGB")
                self.assertTrue(all(p.grad is None for p in model.model.parameters()))

    def test_detector_inference_checkpoint_mapping_and_overlay(self):
        detector = load_detector()
        self.assertEqual(detector.model.names, dict(enumerate(self.names)))
        result = detect(detector, self.image)
        self.assertTrue(result["predictions"])
        self.assertEqual(result["candidate_floor"], 0.001)
        self.assertLessEqual(len(result["predictions"]), 300)
        for box in result["predictions"]:
            self.assertEqual(box["class_name"], self.names[box["class_id"]])
            self.assertEqual(len(box["bbox"]), 4)
        self.assertEqual(annotate(self.image.convert("RGB"), result["predictions"]).size, self.image.size)

    def test_gradcam_cli_pipeline_writes_paired_outputs_for_fixture(self):
        # 測試素材與生成結果都留在暫存目錄，專案報告只接受課程原始影像。
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in self.names:
                destination = data / "classification" / "validation" / name
                destination.mkdir(parents=True)
                for i in range(5):
                    self.image.save(destination / f"fixture_{i}.png")
            output = data / "output"
            run_gradcam(data, "cpu", 42, 1, output)
            with (output / "sample_manifest.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(row["purpose"] == "sample" for row in rows), 60)
            self.assertTrue(any("error_wrong_target" in row["purpose"] for row in rows))
            self.assertTrue(all((output / row["heatmap"]).is_file() for row in rows))
            with Image.open(output / "comparison_grid.png") as grid:
                self.assertEqual(grid.size, (1150, 924))

    def test_mps_fallback_and_unrelated_error(self):
        operation = Mock(side_effect=[NotImplementedError("operator not available on MPS"), "CPU result"])
        self.assertEqual(run_with_cpu_fallback("mps", operation), "CPU result")
        self.assertEqual([call.args[0] for call in operation.call_args_list], ["mps", "cpu"])
        with self.assertRaisesRegex(RuntimeError, "bad weights"):
            run_with_cpu_fallback("mps", Mock(side_effect=RuntimeError("bad weights")))

    def test_input_decode_checks_actual_format(self):
        for extension in ("PNG", "JPEG"):
            output = BytesIO()
            self.image.save(output, format=extension)
            self.assertEqual(decode_image(output.getvalue()).mode, "RGB")
        with self.assertRaises(ValueError):
            decode_image(b"not an image")


if __name__ == "__main__":
    unittest.main()
