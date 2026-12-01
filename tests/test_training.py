"""Tests for the metrics, selection rule and training crops. No datasets are needed."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from training.data.crops import Crop, augment, has_punctuation, is_trainable
    from training.metrics import (
        SelectionScores,
        choose_model,
        grouped_interval,
        is_allowed,
        is_amount,
        recognition_metrics,
    )
except ImportError as error:  # the smaller inference install leaves these packages out
    raise unittest.SkipTest(f"training packages are not installed: {error}") from error


class MetricTests(unittest.TestCase):
    def test_hand_calculated_values(self):
        # "cat" is correct. "dogs" -> "dog" misses 1 of 4 characters.
        # "a.b" -> "a,bc" replaces one character and adds another.
        result = recognition_metrics(["cat", "dogs", "a.b"], ["cat", "dog", "a,bc"])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["exact_match"], 33.33)
        self.assertEqual(result["character_error_rate"], 30.0)  # 3 edits / 10 characters
        self.assertEqual(result["mean_edit_distance"], 1.0)
        self.assertEqual(result["mean_normalised_edit_distance"], 0.25)  # (0 + 1/4 + 2/4) / 3
        self.assertEqual(result["character_precision"], 80.0)  # 8 matched / 10 predicted
        self.assertEqual(result["character_recall"], 80.0)  # 8 matched / 10 labelled

    def test_spaces_case_and_punctuation_rules(self):
        result = recognition_metrics(["Rp 10,000", "Lets", "Cafe"], ["Rp10,000", "let's", "CAFE"])
        self.assertEqual(result["exact_match"], 33.33)
        self.assertEqual(result["exact_match_ignore_case"], 66.67)
        self.assertEqual(result["exact_match_ignore_case_and_punctuation"], 100.0)

    def test_empty_predictions_and_empty_input(self):
        result = recognition_metrics(["abc"], [""])
        self.assertEqual(result["character_precision"], 0.0)
        self.assertEqual(result["character_error_rate"], 100.0)
        self.assertEqual(recognition_metrics([], []), {"count": 0})
        with self.assertRaises(ValueError):
            recognition_metrics(["a"], [])

    def test_amounts(self):
        for text in ("45,500", "1.250,50", "Rp 10.000", "-9,545", "$12.00", "Rp.5.000", "0.50"):
            self.assertTrue(is_amount(text), text)
        for text in ("2026", "01/12/2026", "1", "v1.2", "10%", "INV-001", "1,2"):
            self.assertFalse(is_amount(text), text)
        result = recognition_metrics(["1,000", "2.50", "Total"], ["1.000", "2.50", "x"])
        self.assertEqual((result["amount_count"], result["amount_exact_match"]), (2, 50.0))

    def test_interval_resamples_whole_groups(self):
        # Words on each page are all right or all wrong, so there are really two samples.
        correct = np.array([True] * 50 + [False] * 50)
        self.assertEqual(grouped_interval(correct, ["p1"] * 50 + ["p2"] * 50), [0.0, 100.0])


class SelectionTests(unittest.TestCase):
    baseline = SelectionScores(iiit=90, documents=95, amounts=94)

    def test_limits_include_the_boundary(self):
        self.assertTrue(is_allowed(SelectionScores(90, 94.5, 93), self.baseline))
        self.assertFalse(is_allowed(SelectionScores(99, 94.4, 99), self.baseline))
        self.assertFalse(is_allowed(SelectionScores(99, 99, 92.9), self.baseline))

    def test_trained_model_must_pass_the_limits_and_improve_enough(self):
        worse_documents = SelectionScores(99, 90, 99)
        small_gain = SelectionScores(90.4, 95.4, 94)
        clear_gain = SelectionScores(91, 96, 95)
        self.assertEqual(choose_model(self.baseline, {"B": worse_documents}), "A")
        self.assertEqual(choose_model(self.baseline, {"C": small_gain}), "A")
        self.assertEqual(
            choose_model(self.baseline, {"B": worse_documents, "C": clear_gain}), "C"
        )
        self.assertEqual(choose_model(self.baseline, {}), "A")


class CropTests(unittest.TestCase):
    @staticmethod
    def crop(label: str, shape=(20, 60, 3), margin=(0, 0, 0, 0)) -> Crop:
        return Crop("name", "group", label, np.full(shape, 200, np.uint8), margin)

    def test_trainable_labels(self):
        vocab = "ab0"
        self.assertTrue(is_trainable(self.crop("ab 0"), vocab, 4))  # the space is removed
        self.assertTrue(is_trainable(self.crop("aab"), vocab, 4))  # needs one blank
        self.assertFalse(is_trainable(self.crop("aaab"), vocab, 4))  # needs two blanks
        self.assertFalse(is_trainable(self.crop("₹"), vocab, 4))
        self.assertFalse(is_trainable(self.crop(" "), vocab, 4))
        self.assertFalse(is_trainable(self.crop("a", (10, 81, 3)), vocab, 4))

    def test_aspect_ratio_ignores_the_training_margin(self):
        # The image looks fine at 100 x 20, but the labelled word is only 90 x 10.
        crop = self.crop("a", (20, 100, 3), (5, 5, 5, 5))
        self.assertFalse(is_trainable(crop, "a", 4))

    def test_punctuation_filter_keeps_accented_letters(self):
        self.assertTrue(has_punctuation("$12.00"))
        self.assertTrue(has_punctuation("let's"))
        self.assertFalse(has_punctuation("CINÉMA 5"))

    def test_augmentation_is_valid_repeatable_and_keeps_the_original(self):
        for shape, margin in (((20, 60, 3), (3, 3, 3, 3)), ((2, 2, 3), (0, 0, 0, 0))):
            crop = self.crop("a", shape, margin)
            before = crop.image.copy()
            for seed in range(60):
                first = augment(crop, np.random.default_rng(seed), add_lines=True)
                second = augment(crop, np.random.default_rng(seed), add_lines=True)
                np.testing.assert_array_equal(first, second)
                self.assertEqual((first.dtype, first.shape[2]), (np.uint8, 3))
                self.assertGreaterEqual(first.shape[0], shape[0] - margin[0] - margin[2])
                self.assertGreaterEqual(first.shape[1], shape[1] - margin[1] - margin[3])
            np.testing.assert_array_equal(crop.image, before)


class VerifyOnnxTests(unittest.TestCase):
    def test_default_checkpoint_comes_from_the_model_settings(self):
        try:
            from training.verify_onnx import CHECKPOINTS, configured_checkpoint
        except ModuleNotFoundError as error:  # a missing package, not a missing function
            self.skipTest(f"ONNX check packages are not installed: {error}")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for weights, expected in (("C.pt", CHECKPOINTS / "C.pt"), ("docTR pretrained", None)):
                path.write_text(json.dumps({"recogniser": {"weights": weights}}), encoding="utf-8")
                self.assertEqual(configured_checkpoint(path), expected)
        # The included recogniser is C, so C is the default.
        included = Path(__file__).resolve().parents[1] / "models" / "config.json"
        self.assertEqual(configured_checkpoint(included), CHECKPOINTS / "C.pt")


if __name__ == "__main__":
    unittest.main()
