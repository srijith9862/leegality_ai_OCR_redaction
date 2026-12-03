"""Tests for the metrics, selection rule and training crops. No datasets are needed."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
        self.assertEqual(choose_model(self.baseline, {"B": worse_documents, "C": clear_gain}), "C")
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


ROOT = Path(__file__).resolve().parents[1]


class SplitAndScoringTests(unittest.TestCase):
    def test_validation_split_keeps_each_prefix_group_together(self):
        from training.data.iiit5k import Sample, split_validation

        samples = [
            Sample(f"train/{group}_{index}.png", "x")
            for group in range(100, 160)
            for index in range(1, 1 + group % 5)
        ]
        train, val = split_validation(samples)
        self.assertEqual(len(train) + len(val), len(samples))
        self.assertFalse({s.group for s in train} & {s.group for s in val})
        self.assertAlmostEqual(len(val) / len(samples), 0.10, delta=0.03)
        self.assertEqual(split_validation(samples), (train, val))  # same every time

    def test_interval_resamples_whole_groups(self):
        # Two groups that are always right or always wrong give a wide interval; with
        # 50 groups of each, it is narrow and close to 50%.
        few = grouped_interval(np.array([1] * 10 + [0] * 10), ["a"] * 10 + ["b"] * 10)
        groups = [str(i // 2) for i in range(200)]
        many = grouped_interval(np.array([(i // 2) % 2 for i in range(200)]), groups)
        self.assertEqual(few, [0.0, 100.0])
        self.assertTrue(35 < many[0] < 50 < many[1] < 65)

    def test_box_matching_maximises_matches(self):
        try:
            from training.evaluate_pipeline import iou_matrix, match_boxes
        except ModuleNotFoundError as error:
            self.skipTest(f"scipy is not installed: {error}")
        labels = np.array([[0, 0, 10, 10], [0, 8, 10, 18]])
        # The first prediction overlaps both labels; greedy matching by best IoU would
        # give it to the first label and leave the second unmatched.
        predictions = np.array([[0, 1, 10, 11], [0, 6, 10, 15]])
        self.assertAlmostEqual(float(iou_matrix(labels[:1], labels[:1])[0, 0]), 1.0)
        self.assertEqual(sorted(match_boxes(labels, predictions)), [(0, 0), (1, 1)])
        self.assertEqual(match_boxes(labels, np.zeros((0, 4))), [])

    def test_coverage_uses_the_word_outline(self):
        try:
            from training.data.cord import Page, Word
            from training.tune_redaction import word_coverage
        except ModuleNotFoundError as error:
            self.skipTest(f"training packages are not installed: {error}")
        word = Word("x", ((10, 10), (30, 10), (30, 20), (10, 20)))
        page = Page("p", np.zeros((50, 50, 3), np.uint8), (word,), "hash")
        mask = np.zeros((50, 50), np.uint8)
        self.assertEqual(word_coverage(page, mask).tolist(), [0.0])
        mask[10:21, 10:31] = 255
        self.assertEqual(word_coverage(page, mask).tolist(), [1.0])
        mask[10:21, 10:20] = 0
        self.assertTrue(0.4 < word_coverage(page, mask)[0] < 0.6)


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "doctr")),
    "PyTorch and docTR are not installed",
)
class TrainingStepTests(unittest.TestCase):
    def test_learning_rate_warms_up_then_falls(self):
        from training.train import TrainingConfig, learning_rate_factor

        config = TrainingConfig(updates=200, warmup_updates=10)
        self.assertAlmostEqual(learning_rate_factor(0, config), 0.1)
        self.assertAlmostEqual(learning_rate_factor(9, config), 1.0)
        self.assertAlmostEqual(learning_rate_factor(10, config), 1.0)
        self.assertAlmostEqual(learning_rate_factor(200, config), 0.0)
        self.assertGreater(learning_rate_factor(50, config), learning_rate_factor(150, config))

    def test_one_update_trains_weights_but_not_batch_norm_statistics(self):
        import torch
        from doctr.models import crnn_mobilenet_v3_large

        from training.train import set_training_mode

        torch.manual_seed(0)
        model = crnn_mobilenet_v3_large(pretrained=False, pretrained_backbone=False)
        norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        before_stats = [m.running_mean.clone() for m in norms]
        before_weights = [p.clone() for p in model.parameters()]
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)

        set_training_mode(model)
        self.assertTrue(model.training)
        self.assertTrue(all(not m.training for m in norms))
        loss = model(torch.rand(2, 3, 32, 128), target=["ab", "12"])["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimiser.step()

        for before, norm in zip(before_stats, norms, strict=True):
            torch.testing.assert_close(before, norm.running_mean)
        changed = sum(
            not torch.equal(before, after)
            for before, after in zip(before_weights, model.parameters(), strict=True)
        )
        self.assertGreater(changed, 0)


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "doctr", "cv2")),
    "ONNX check packages are not installed",
)
@unittest.skipUnless((ROOT / "checkpoints" / "C.pt").is_file(), "checkpoints/C.pt is missing")
class VerifyOnnxTests(unittest.TestCase):
    def setUp(self):
        # Import normally, so a missing function is an error and not a skipped test.
        from training import verify_onnx

        self.verify = verify_onnx
        patcher = mock.patch.object(verify_onnx, "CHECKPOINTS", ROOT / "checkpoints")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.c = ROOT / "checkpoints" / "C.pt"
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name) / "config.json"

    def write_config(self, weights, checksum=None):
        recogniser = {"weights": weights, "weights_sha256": checksum}
        self.config.write_text(json.dumps({"recogniser": recogniser}), encoding="utf-8")

    def test_default_checkpoint_comes_from_the_model_settings(self):
        self.write_config("docTR pretrained")
        self.assertIsNone(self.verify.configured_checkpoint(self.config))
        # The included recogniser is C, and its checksum matches checkpoints/C.pt.
        included = ROOT / "models" / "config.json"
        self.assertEqual(self.verify.configured_checkpoint(included), self.c)

    def test_wrong_or_missing_checkpoint_is_refused(self):
        self.write_config("C.pt", "0" * 64)
        with self.assertRaisesRegex(ValueError, "not the checkpoint"):
            self.verify.configured_checkpoint(self.config)
        self.write_config("missing.pt")
        with self.assertRaisesRegex(ValueError, "checkpoint not found"):
            self.verify.configured_checkpoint(self.config)

    def test_choice_of_weights_used_by_main(self):
        included = ROOT / "models" / "config.json"
        choose = self.verify.choose_checkpoint
        self.assertEqual(choose(None, False, included), (self.c, None))  # no options: C
        self.assertEqual(choose(self.c, False, included), (self.c, None))
        chosen, note = choose(None, True, included)  # A, which was not exported
        self.assertIsNone(chosen)
        self.assertIn("expected to fail", note)
        with self.assertRaisesRegex(ValueError, "checkpoint not found"):
            choose(ROOT / "checkpoints" / "missing.pt", False, included)


if __name__ == "__main__":
    unittest.main()
