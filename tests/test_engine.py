"""Fast engine tests. They use simple stand-ins, so no model files are needed."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textrecognizer import (
    EngineSettings,
    ImageError,
    ImageTooLargeError,
    ModelError,
    OCREngine,
    RedactionSettings,
    decode_png,
    encode_png,
)
from textrecognizer.config import load_model_config
from textrecognizer.detection import find_boxes, remove_padding, to_pixel_boxes
from textrecognizer.engine import reading_order
from textrecognizer.modes import DEFAULT_MODE, MODES, mode_directory
from textrecognizer.preprocessing import grayscale, scale, sharpen
from textrecognizer.recognition import (
    decode_ctc,
    decode_ctc_with_positions,
    join_by_position,
    part_starts,
    split_wide_crop,
)
from textrecognizer.redaction import build_mask
from textrecognizer.types import Detection
from textrecognizer.views import VIEWS

EMPTY = np.zeros((0, 4))


def png(image: Image.Image, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **options)
    return buffer.getvalue()


class FakeDetector:
    """Return the given results in order, then repeat the last one."""

    def __init__(self, *results: Detection) -> None:
        self.results = list(results)
        self.images: list[np.ndarray] = []

    def detect(self, image: np.ndarray) -> Detection:
        self.images.append(image.copy())
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class FakeRecogniser:
    def __init__(self, *texts: str) -> None:
        self.texts = texts

    def read(self, crops):
        assert len(crops) == len(self.texts)
        return [(text, 0.9) for text in self.texts]


NOTHING = Detection(EMPTY, EMPTY)


class ImageTests(unittest.TestCase):
    def test_transparent_pixels_become_white(self):
        data = png(Image.new("RGBA", (4, 3), (0, 0, 0, 0)))
        self.assertTrue((decode_png(data) == 255).all())

    def test_palette_transparency_becomes_white(self):
        image = Image.new("P", (2, 2), 0)
        image.putpalette([0, 0, 0] + [10, 20, 30] * 255)
        self.assertTrue((decode_png(png(image, transparency=0)) == 255).all())

    def test_grayscale_becomes_rgb(self):
        image = decode_png(png(Image.new("L", (5, 4), 77)))
        self.assertEqual(image.shape, (4, 5, 3))
        self.assertTrue((image == 77).all())

    def test_16_bit_grayscale_is_scaled_not_clipped(self):
        values = np.array([[0, 32_896, 65_535]], dtype=np.uint16)
        image = decode_png(png(Image.fromarray(values)))
        self.assertEqual(image[0, :, 0].tolist(), [0, 128, 255])

    def test_invalid_truncated_and_non_png_files_are_rejected(self):
        pixels = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
        valid = png(Image.fromarray(pixels))
        jpeg = io.BytesIO()
        Image.new("RGB", (4, 4)).save(jpeg, format="JPEG")
        for data in (b"", b"not a png", valid[: len(valid) // 2], jpeg.getvalue()):
            with self.subTest(size=len(data)), self.assertRaises(ImageError):
                decode_png(data)

    def test_size_limit_uses_the_header(self):
        # The header claims a huge image, but there is no pixel data to decode.
        def chunk(kind: bytes, body: bytes) -> bytes:
            return (
                struct.pack(">I", len(body))
                + kind
                + body
                + struct.pack(">I", zlib.crc32(kind + body))
            )

        for side in (10_000, 60_000):
            header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
            data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")
            with self.subTest(side=side), self.assertRaises(ImageTooLargeError):
                decode_png(data)

    def test_damaged_files_only_ever_give_an_image_error(self):
        # Random changes to a valid PNG must never crash with another kind of error.
        rng = np.random.default_rng(7)
        image = Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
        valid = bytearray(png(image))
        for trial in range(300):
            data = bytearray(valid)
            kind = trial % 3
            if kind == 0:  # change a few bytes
                for position in rng.integers(0, len(data), 1 + trial % 8):
                    data[position] = int(rng.integers(0, 256))
            elif kind == 1:  # cut the file short
                data = data[: int(rng.integers(1, len(data)))]
            else:  # insert random bytes
                position = int(rng.integers(0, len(data)))
                data[position:position] = rng.integers(0, 256, 16, dtype=np.uint8).tobytes()
            with self.subTest(trial=trial):
                try:
                    decoded = decode_png(bytes(data))
                except ImageError:
                    continue
                self.assertEqual(decoded.dtype, np.uint8)
                self.assertEqual(decoded.ndim, 3)
                self.assertEqual(decoded.shape[2], 3)

    def test_16_bit_transparent_colour_becomes_white(self):
        values = np.array([[0, 30000], [65535, 0]], dtype=np.uint16)
        data = png(Image.fromarray(values), transparency=0)
        decoded = decode_png(data)
        self.assertEqual(decoded[0, 0].tolist(), [255, 255, 255])  # transparent
        self.assertEqual(decoded[1, 0].tolist(), [255, 255, 255])  # real white
        self.assertEqual(decoded[0, 1].tolist(), [117, 117, 117])

    def test_metadata_and_extra_data_are_not_kept(self):
        # Hidden text in the original file must not end up in the redacted copy.
        info = PngInfo()
        info.add_text("Comment", "SECRET")
        source = png(Image.new("RGB", (4, 4)), pnginfo=info) + b"SECRET"
        self.assertIn(b"SECRET", source)
        self.assertNotIn(b"SECRET", encode_png(decode_png(source)))

    def test_encoding_keeps_every_pixel(self):
        image = np.random.default_rng(1).integers(0, 255, (9, 7, 3), dtype=np.uint8)
        np.testing.assert_array_equal(decode_png(encode_png(image)), image)


class BoxTests(unittest.TestCase):
    def test_pixel_boxes_use_the_written_order_and_round_outward(self):
        # Input: left, top, right, bottom. Output: top, left, bottom, right.
        boxes = np.array([[0.101, 0.205, 0.499, 0.601]])
        self.assertEqual(to_pixel_boxes(boxes, 100, 200).tolist(), [[20, 20, 61, 100]])

    def test_pixel_boxes_are_clipped_and_never_empty(self):
        boxes = np.array([[-0.5, -0.5, 1.5, 1.5], [1.0, 1.0, 1.0, 1.0]])
        result = to_pixel_boxes(boxes, 10, 20)
        self.assertEqual(result[0].tolist(), [0, 0, 10, 20])
        top, left, bottom, right = result[1]
        self.assertTrue(0 <= top < bottom <= 10 and 0 <= left < right <= 20)

    def test_exact_pixel_edges_do_not_gain_a_pixel(self):
        boxes = np.array([[0.1, 0.1, 0.3, 0.7]])  # 0.1 * 30 is slightly above 3
        self.assertEqual(to_pixel_boxes(boxes, 10, 30).tolist(), [[1, 3, 7, 9]])

    def test_detected_area_becomes_a_larger_box(self):
        probability = np.zeros((100, 200), dtype=np.float32)
        probability[40:60, 50:150] = 0.9
        boxes = find_boxes(probability, 0.1, 0.1, 1.0)
        self.assertEqual(len(boxes), 1)
        left, top, right, bottom = boxes[0] * [200, 100, 200, 100]
        self.assertTrue(left < 50 and top < 40 and right > 150 and bottom > 60)

    def test_no_detections_gives_an_empty_array(self):
        self.assertEqual(find_boxes(np.zeros((32, 32)), 0.1, 0.1, 1.0).shape, (0, 4))
        self.assertEqual(to_pixel_boxes(EMPTY, 10, 10).shape, (0, 4))

    def test_padding_is_removed_for_tall_and_wide_images(self):
        # Each box exactly covers the image area inside its padded square.
        tall = remove_padding(np.array([[0.25, 0, 0.75, 1]]), 200, 100)
        wide = remove_padding(np.array([[0, 0.25, 1, 0.75]]), 100, 200)
        np.testing.assert_allclose(tall, [[0, 0, 1, 1]])
        np.testing.assert_allclose(wide, [[0, 0, 1, 1]])

    def test_reading_order_is_by_line_then_left_to_right(self):
        boxes = np.array([[50, 10, 70, 40], [12, 60, 32, 90], [10, 10, 30, 40]])
        self.assertEqual(reading_order(boxes), [2, 1, 0])


class RecognitionTests(unittest.TestCase):
    def test_ctc_merges_repeats_and_removes_blanks(self):
        # Classes: a = 0, b = 1, blank = 2. "aa_ab" becomes "aab".
        path = [0, 0, 2, 0, 1]
        logits = np.full((1, len(path), 3), -5.0, dtype=np.float32)
        logits[0, np.arange(len(path)), path] = 5.0
        text, confidence = decode_ctc(logits, "ab", blank=2)[0]
        self.assertEqual(text, "aab")
        self.assertTrue(0.9 < confidence <= 1)

    def test_all_blanks_gives_empty_text(self):
        logits = np.zeros((1, 4, 3), dtype=np.float32)
        logits[..., 2] = 5
        self.assertEqual(decode_ctc(logits, "ab", blank=2), [("", 0.0)])

    def test_wide_crop_parts_cover_the_whole_crop(self):
        crop = np.tile(np.arange(1005)[None, :, None], (10, 1, 3))
        parts, last_overlap = split_wide_crop(crop)
        self.assertGreater(len(parts), 1)
        covered = set(np.concatenate([part[0, :, 0] for part in parts]).tolist())
        self.assertEqual(covered, set(range(1005)))
        self.assertTrue(0 < last_overlap < 1)

    def test_normal_crop_is_not_split(self):
        self.assertEqual(len(split_wide_crop(np.zeros((10, 80, 3)))[0]), 1)

    @staticmethod
    def reading(text, xs, start, width=100):
        """What a part starting at ``start`` reads: text and positions within the part."""
        return text, [(x - start) / width for x in xs]

    def test_runs_of_one_character_keep_their_length(self):
        # "411111111111111" (15 characters, one every 10 px) in two parts of 100 px that
        # overlap by half. Matching text could not tell how many "1"s were shared.
        xs = [5 + 10 * i for i in range(15)]
        text = "4" + "1" * 14
        left = self.reading(text[:10], xs[:10], 0)
        right = self.reading(text[5:], xs[5:], 50)
        self.assertEqual(join_by_position([left, right], [0, 50], 100), text)

    def test_a_character_read_by_both_parts_is_kept_once(self):
        # Each part places the character at the cut (75 px) slightly differently.
        left = self.reading("0000000", [5, 15, 25, 35, 45, 55, 74], 0)
        right = self.reading("00000", [76, 85, 95, 105, 115], 50)
        self.assertEqual(join_by_position([left, right], [0, 50], 100), "0" * 11)

    def test_close_but_different_characters_are_both_kept(self):
        left = self.reading("abc7", [10, 30, 50, 73], 0)
        right = self.reading("1de", [77, 95, 120], 50)
        self.assertEqual(join_by_position([left, right], [0, 50], 100), "abc71de")

    def test_part_starts_cover_the_crop(self):
        starts, part_width = part_starts(10, 1005)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + part_width, 1005)
        self.assertEqual(part_starts(10, 80), ([0], 80))

    def test_ctc_positions_are_run_centres(self):
        # Classes: a = 0, blank = 1. Runs: a a _ _ a over 5 steps.
        path = [0, 0, 1, 1, 0]
        logits = np.full((1, 5, 2), -5.0, dtype=np.float32)
        logits[0, np.arange(5), path] = 5.0
        text, _, positions = decode_ctc_with_positions(logits, "a", blank=1)[0]
        self.assertEqual(text, "aa")
        np.testing.assert_allclose(positions, [0.2, 0.9])


class DetectorTests(unittest.TestCase):
    def test_box_score_filter_and_opening(self):
        probability = np.zeros((100, 200), dtype=np.float32)
        probability[10:30, 20:120] = 0.9  # a clear word
        probability[60:80, 20:120] = 0.15  # above the binary threshold, but a weak score
        probability[90, 190] = 0.9  # one pixel of noise, removed by the opening
        boxes = find_boxes(probability, binary_threshold=0.1, box_threshold=0.3, unclip_ratio=1.0)
        self.assertEqual(len(boxes), 1)
        top = boxes[0][1] * 100
        self.assertLess(top, 10 + 1)

    def test_normal_regions_are_always_part_of_redaction(self):
        from textrecognizer.config import DetectorConfig
        from textrecognizer.detection import OnnxTextDetector

        detector = OnnxTextDetector.__new__(OnnxTextDetector)  # no model needed
        detector.config = DetectorConfig(
            Path("x"), (64, 64), np.zeros(3), np.ones(3), 0.3, 0.3, 1.0
        )
        detector.redaction_threshold = 0.05
        probability = np.zeros((64, 64), dtype=np.float32)
        probability[10:20, 5:40] = 0.9
        probability[40:50, 5:40] = 0.1  # found only at the lower redaction threshold
        detector.probability_map = lambda image: probability
        detection = detector.detect(np.zeros((64, 64, 3), np.uint8))
        self.assertEqual(len(detection.words), 1)
        self.assertEqual(len(detection.redaction), 3)  # the word, plus both loose regions
        np.testing.assert_array_equal(detection.redaction[0], detection.words[0])

    def test_padding_is_removed_exactly_and_padding_only_boxes_are_dropped(self):
        for height, width in ((3508, 2480), (100, 7000), (1000, 999)):
            with self.subTest(size=(height, width)):
                scale = 1024 / max(height, width)
                inner_h, inner_w = int(height * scale), int(width * scale)
                top = math.ceil((1024 - inner_h) / 2)
                left = math.ceil((1024 - inner_w) / 2)
                image_box = np.array([[left, top, left + inner_w, top + inner_h]]) / 1024
                np.testing.assert_allclose(
                    remove_padding(image_box, height, width), [[0, 0, 1, 1]], atol=1e-12
                )
        # A box entirely in the top padding of a wide image leaves nothing.
        self.assertEqual(remove_padding(np.array([[0.1, 0.0, 0.9, 0.01]]), 100, 7000).shape, (0, 4))

    def test_box_mapping_error_from_padding_is_at_most_one_input_pixel(self):
        # Known limit: padding is removed as docTR does, assuming exact centring.
        for height, width in ((3508, 2480), (100, 7000), (1000, 999)):
            with self.subTest(size=(height, width)):
                scale = 1024 / max(height, width)
                inner_h, inner_w = int(height * scale), int(width * scale)
                top = math.ceil((1024 - inner_h) / 2)
                left = math.ceil((1024 - inner_w) / 2)
                # A box exactly at the image's top-left corner in the padded input.
                box = np.array([[left / 1024, top / 1024, (left + 10) / 1024, (top + 10) / 1024]])
                mapped = remove_padding(box, height, width)[0]
                error = max(abs(mapped[0]) * width, abs(mapped[1]) * height)
                self.assertLessEqual(error, max(height, width) / 1024 + 1e-6)


class RedactionTests(unittest.TestCase):
    def test_mask_covers_the_box_and_its_margin(self):
        mask = build_mask(
            np.array([[0.2, 0.4, 0.8, 0.6]]), 100, 100, expand_ratio=0.2, min_expand=2
        )
        ys, xs = np.nonzero(mask)
        # The box is 20 pixels high, so the margin is 4 pixels on every side.
        self.assertEqual((ys.min(), xs.min(), ys.max() + 1, xs.max() + 1), (36, 16, 64, 84))

    def test_mask_stays_inside_the_image(self):
        mask = build_mask(np.array([[0.0, 0.0, 1.0, 1.0]]), 10, 12, expand_ratio=1, min_expand=5)
        self.assertEqual(mask.shape, (10, 12))
        self.assertTrue(mask.all())


class DarkAreaDetector:
    """Return one exact box around all the black pixels."""

    def detect(self, image: np.ndarray) -> Detection:
        ys, xs = np.nonzero((image == 0).all(axis=2))
        if len(xs) == 0:
            return NOTHING
        height, width = image.shape[:2]
        box = np.array(
            [[xs.min() / width, ys.min() / height, (xs.max() + 1) / width, (ys.max() + 1) / height]]
        )
        return Detection(box, box)


class ViewTests(unittest.TestCase):
    def test_every_view_maps_regions_back_to_the_original(self):
        image = np.full((200, 300, 3), 255, dtype=np.uint8)
        image[20:50, 30:100] = 0
        for name, view in VIEWS.items():
            with self.subTest(view=name):
                boxes = view(DarkAreaDetector(), image)
                self.assertGreater(len(boxes), 0)
                for box in boxes:
                    np.testing.assert_allclose(box, [0.1, 0.1, 1 / 3, 0.25], atol=1e-9)

    def test_views_handle_tiny_images_without_text(self):
        for shape in ((1, 1, 3), (1, 7, 3), (5, 4, 3)):
            for view in VIEWS.values():
                boxes = view(DarkAreaDetector(), np.full(shape, 255, np.uint8))
                self.assertEqual(boxes.shape, (0, 4))


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 200, 3), 255, dtype=np.uint8)
        self.image[40:60, 50:150] = 0
        self.box = np.array([[0.25, 0.4, 0.75, 0.6]])

    def engine(self, detector, *texts, **settings) -> OCREngine:
        # Turn off extra views by default, so each test controls every detector result.
        settings.setdefault("redaction", RedactionSettings(views=()))
        return OCREngine(detector, FakeRecogniser(*texts), EngineSettings(**settings))

    def test_result_fields_box_order_and_original_image(self):
        before = self.image.copy()
        detector = FakeDetector(Detection(self.box, self.box), NOTHING)
        result = self.engine(detector, "Total").process(self.image)
        self.assertEqual(
            result.words_as_dicts(), [{"word": "Total", "bounding_box": [40, 50, 60, 150]}]
        )
        self.assertTrue(all(type(v) is int for v in result.words[0].bounding_box))
        np.testing.assert_array_equal(self.image, before)
        self.assertEqual(result.redacted_image.shape, self.image.shape)
        self.assertEqual(result.redacted_image.min(), 255)  # no black pixels remain
        self.assertEqual(result.warnings, [])

    def test_unreadable_text_is_still_redacted(self):
        detector = FakeDetector(Detection(self.box, self.box), NOTHING)
        result = self.engine(detector, "").process(self.image)
        self.assertEqual(result.words, [])
        self.assertEqual(result.redacted_image.min(), 255)

    def test_image_without_text_is_unchanged_and_still_checked(self):
        detector = FakeDetector(NOTHING)
        result = self.engine(detector).process(self.image)
        self.assertEqual(result.words_as_dicts(), [])
        np.testing.assert_array_equal(result.redacted_image, self.image)
        self.assertEqual(len(detector.images), 2)

    def test_text_found_by_a_later_check_is_removed(self):
        detector = FakeDetector(NOTHING, Detection(self.box, self.box), NOTHING)
        result = self.engine(detector).process(self.image)
        self.assertEqual(result.redacted_image.min(), 255)
        self.assertEqual(result.warnings, [])

    def test_remaining_text_stops_at_the_limit_and_gives_one_warning(self):
        found = Detection(self.box, np.concatenate([self.box, self.box]))
        detector = FakeDetector(found)
        result = self.engine(
            detector, "x", redaction=RedactionSettings(extra_passes=2, views=())
        ).process(self.image)
        # One initial detection, then one check after each of the three inpaintings.
        self.assertEqual(len(detector.images), 4)
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("1 possible text region", result.warnings[0])  # duplicates count once

    def test_preprocessing_keeps_original_detections_and_coordinates(self):
        # Text is found only in the original image, not the preprocessed copy.
        detector = FakeDetector(NOTHING, Detection(self.box, self.box), NOTHING)
        steps = (grayscale(), scale(0.5), sharpen(0.5))
        result = self.engine(detector, preprocessing=steps).process(self.image)
        self.assertEqual(detector.images[0].shape, (50, 100, 3))
        self.assertEqual(detector.images[1].shape, (100, 200, 3))
        self.assertEqual(result.redacted_image.shape, self.image.shape)
        self.assertEqual(result.redacted_image.min(), 255)

        detector = FakeDetector(Detection(self.box, self.box), NOTHING)
        result = self.engine(detector, "a", preprocessing=(scale(0.5),)).process(self.image)
        self.assertEqual(result.words[0].bounding_box, (40, 50, 60, 150))

    def test_whole_image_region_does_not_crash(self):
        everything = np.array([[0.0, 0.0, 1.0, 1.0]])
        detector = FakeDetector(Detection(everything, everything), NOTHING)
        result = self.engine(detector, "x").process(self.image)
        self.assertEqual(result.redacted_image.min(), 255)

    def test_final_mask_marks_every_changed_pixel(self):
        detector = FakeDetector(Detection(self.box, self.box), NOTHING)
        result = self.engine(detector, "x").process(self.image)
        self.assertEqual(result.redaction_mask.shape, self.image.shape[:2])
        changed = (result.redacted_image != self.image).any(axis=2)
        self.assertTrue((result.redaction_mask[changed] == 255).all())
        self.assertTrue((result.redaction_mask[40:60, 50:150] == 255).all())

    def test_repeat_check_only_grows_the_region_found_again(self):
        first = np.array([[0.25, 0.4, 0.5, 0.6]])  # 20 pixels high, so a 4-pixel margin
        second = np.array([[0.75, 0.4, 0.85, 0.6]])  # also 20 pixels on its shorter side
        both = np.concatenate([first, second])
        detector = FakeDetector(Detection(EMPTY, both), Detection(EMPTY, second), NOTHING)
        settings = RedactionSettings(expand_ratio=0.2, views=())
        mask = self.engine(detector, redaction=settings).process(self.image).redaction_mask
        self.assertTrue(mask[50, 46] and not mask[50, 45])  # still 4 pixels
        self.assertTrue(mask[50, 142] and not mask[50, 141])  # now 8 pixels

    def test_default_settings_match_the_validation_results(self):
        settings = RedactionSettings()
        self.assertEqual(settings.views, ("rotated", "padded"))
        self.assertEqual(settings.expand_ratio, 0.3)
        self.assertFalse(settings.recheck_with_views)

    def test_extra_views_are_optional_for_repeat_checks(self):
        detector = FakeDetector(NOTHING)
        views = ("rotated", "padded", "tiles")
        settings = RedactionSettings(views=views)
        self.engine(detector, redaction=settings).process(self.image)
        # Normal + rotated + padded + 4 tiles = 7 checks, then 1 normal repeat check.
        self.assertEqual(len(detector.images), 8)

        detector = FakeDetector(NOTHING)
        settings = RedactionSettings(views=views, recheck_with_views=True)
        self.engine(detector, redaction=settings).process(self.image)
        self.assertEqual(len(detector.images), 14)
        with self.assertRaises(ValueError):
            RedactionSettings(views=("unknown",))

    def test_reversed_and_read_only_arrays_work(self):
        # img[:, :, ::-1] is a common way to convert OpenCV's BGR images to RGB.
        read_only = self.image.copy()
        read_only.setflags(write=False)
        for image in (self.image[:, :, ::-1], self.image[::-1], read_only):
            detector = FakeDetector(Detection(self.box, self.box), NOTHING)
            result = self.engine(detector, "x").process(image)
            self.assertEqual(result.redacted_image.min(), 255)

    def test_large_pages_are_also_checked_in_tiles(self):
        large = np.full((4000, 3000, 3), 255, np.uint8)
        settings = RedactionSettings(views=())

        def detector_runs(box_height, redaction=settings):
            box = np.array([[0.1, 0.1, 0.2, 0.1 + box_height]])
            detector = FakeDetector(Detection(box, box), NOTHING)
            self.engine(detector, "x", redaction=redaction).process(large)
            return len(detector.images)

        # Normal check, 4 tiles before redaction, then the repeat check with 4 tiles.
        self.assertEqual(detector_runs(0.002), 1 + 4 + 1 + 4)
        self.assertEqual(detector_runs(0.02), 1 + 4 + 1 + 4)  # whatever the text size
        off = RedactionSettings(views=(), tiles_above=None)
        self.assertEqual(detector_runs(0.002, off), 2)
        small = np.full((2000, 1500, 3), 255, np.uint8)
        detector = FakeDetector(NOTHING)
        self.engine(detector, redaction=settings).process(small)
        self.assertEqual(len(detector.images), 2)

    def test_tiny_images_skip_the_extra_views(self):
        detector = FakeDetector(NOTHING)
        views = RedactionSettings(views=("rotated", "padded"))
        self.engine(detector, redaction=views).process(np.full((8, 8, 3), 255, np.uint8))
        self.assertEqual(len(detector.images), 2)  # normal check and one repeat check

    def test_margin_of_a_joined_block_is_capped(self):
        # Ten word boxes 10 px tall, and one box joining a block 200 px tall.
        words = [[0.0, i * 0.04, 0.2, i * 0.04 + 0.01] for i in range(10)]
        block = [[0.5, 0.2, 0.9, 0.4]]
        regions = np.array(words + block)
        capped = build_mask(regions, 1000, 1000, expand_ratio=0.3, min_expand=2, margin_cap=3)
        uncapped = build_mask(regions, 1000, 1000, expand_ratio=0.3, min_expand=2)
        # Block margin: 30% of min(200, 3 x 10) = 9 px, instead of 30% of 200 = 60 px.
        self.assertEqual(int(capped[200:400, 491:500].min()), 255)
        self.assertEqual(int(capped[200:400, 480:490].max()), 0)
        self.assertEqual(int(uncapped[200:400, 440:500].min()), 255)

    def test_reversed_and_read_only_arrays_work_with_extra_views(self):
        read_only = self.image.copy()
        read_only.setflags(write=False)
        views = RedactionSettings(views=("rotated", "padded", "tiles"))
        for image in (self.image[:, :, ::-1], self.image[::-1], read_only):
            detector = FakeDetector(Detection(self.box, self.box))
            result = self.engine(detector, "x", redaction=views).process(image)
            self.assertEqual(result.redacted_image.shape, image.shape)
            self.assertEqual(result.redacted_image.min(), 255)

    @unittest.skipUnless(
        all((ROOT / "models" / name).exists() for name in ("detector.onnx", "recogniser.onnx")),
        "the ONNX models are not in models/",
    )
    def test_real_models_mask_every_word_and_change_nothing_else(self):
        image = decode_png((ROOT / "samples" / "invoice.png").read_bytes())
        result = OCREngine.from_pretrained(ROOT / "models").process(image)
        self.assertEqual(len(result.words), 27)
        masked = result.redaction_mask > 0
        for word in result.words:
            top, left, bottom, right = word.bounding_box
            self.assertTrue(masked[top:bottom, left:right].all(), word.word)
        unchanged = (result.redacted_image == image).all(axis=2)
        self.assertTrue(unchanged[~masked].all())

    def test_invalid_arrays_are_rejected(self):
        engine = self.engine(FakeDetector(NOTHING))
        for image in (np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3)), None):
            with self.assertRaises(ImageError):
                engine.process(image)


class ModelConfigTests(unittest.TestCase):
    """The settings and checksum checks run before any model is loaded."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.config = {}
        for part, data in (("detector", b"detector"), ("recogniser", b"recogniser")):
            (self.folder / f"{part}.onnx").write_bytes(data)
            self.config[part] = {
                "file": f"{part}.onnx",
                "sha256": hashlib.sha256(data).hexdigest(),
                "input_size": [32, 128],
                "mean": [0.5, 0.5, 0.5],
                "std": [0.25, 0.25, 0.25],
            }
        self.config["detector"].update(binary_threshold=0.1, box_threshold=0.1, unclip_ratio=1.0)
        self.config["recogniser"].update(vocab="ab", ctc_blank_index=2)

    def load(self):
        (self.folder / "config.json").write_text(json.dumps(self.config), encoding="utf-8")
        return load_model_config(self.folder)

    def test_valid_settings_load(self):
        detector, recogniser = self.load()
        self.assertEqual(detector.input_size, (32, 128))
        self.assertEqual(recogniser.vocab, "ab")

    def test_changed_model_file_is_refused_when_loaded(self):
        from textrecognizer.recognition import OnnxTextRecogniser

        (self.folder / "recogniser.onnx").write_bytes(b"changed")
        _, recogniser = self.load()  # settings are fine; the file is checked on loading
        with self.assertRaisesRegex(ModelError, "recogniser.onnx does not match its checksum"):
            OnnxTextRecogniser(recogniser)

    def test_missing_model_file_or_checksum_is_refused(self):
        (self.folder / "detector.onnx").unlink()
        with self.assertRaisesRegex(ModelError, "model file not found"):
            self.load()
        (self.folder / "detector.onnx").write_bytes(b"detector")
        self.config["recogniser"]["sha256"] = "short"
        with self.assertRaisesRegex(ModelError, "needs a SHA-256 checksum"):
            self.load()

    def test_missing_or_invalid_settings_are_refused(self):
        del self.config["detector"]["mean"]
        with self.assertRaisesRegex(ModelError, "invalid model settings in config.json"):
            self.load()

    def test_blank_index_must_follow_the_character_set(self):
        self.config["recogniser"]["ctc_blank_index"] = 0
        with self.assertRaisesRegex(ModelError, "CTC blank index"):
            self.load()

    def test_model_sizes_must_match_the_settings(self):
        from textrecognizer.runtime import check_model_shapes

        def session(input_shape, output_shape):
            fake = mock.Mock()
            fake.get_inputs.return_value = [mock.Mock(shape=input_shape)]
            fake.get_outputs.return_value = [mock.Mock(shape=output_shape)]
            return fake

        good = session(["batch", 3, 32, 128], ["batch", "time", 127])
        check_model_shapes(good, "rec.onnx", (32, 128), 127)
        with self.assertRaisesRegex(ModelError, "expects input"):
            check_model_shapes(good, "rec.onnx", (64, 128), 127)
        with self.assertRaisesRegex(ModelError, "126 output classes"):
            check_model_shapes(session(["batch", 3, 32, 128], ["b", "t", 126]), "r", (32, 128), 127)

    def test_model_file_changed_after_the_check_is_refused_at_load(self):
        from textrecognizer.runtime import create_session

        path = self.folder / "detector.onnx"
        with self.assertRaisesRegex(ModelError, "does not match its checksum"):
            create_session(path, sha256="0" * 64)

    def test_read_error_without_a_filename_names_the_folder(self):
        error = OSError(5, "Input/output error")  # no filename, as from a failing disk
        (self.folder / "config.json").write_text("{}", encoding="utf-8")
        with mock.patch("textrecognizer.config.Path.read_text", side_effect=error):
            with self.assertRaises(ModelError) as raised:
                load_model_config(self.folder)
        self.assertEqual(
            str(raised.exception),
            f"could not read the models in {self.folder}: Input/output error",
        )


class ModeTests(unittest.TestCase):
    def test_each_mode_is_a_folder_inside_the_models_folder(self):
        models = Path("models")
        self.assertEqual(mode_directory(models, DEFAULT_MODE), models)
        self.assertEqual(mode_directory(models, "iiit5k-both"), models / "iiit5k_both")
        with self.assertRaisesRegex(ModelError, "unknown mode 'x'; choose one of: default"):
            mode_directory(models, "x")

    def test_each_mode_has_its_settings_in_git(self):
        for mode in MODES:
            self.assertTrue((mode_directory(ROOT / "models", mode) / "config.json").is_file())

    @unittest.skipUnless(
        all(
            (ROOT / "models" / name).exists()
            for name in (
                "detector.onnx",
                "recogniser.onnx",
                "iiit5k_recogniser/recogniser.onnx",
                "iiit5k_both/detector.onnx",
            )
        ),
        "the ONNX models for every mode are not in models/",
    )
    def test_every_mode_masks_every_word(self):
        image = decode_png((ROOT / "samples" / "invoice.png").read_bytes())
        words = OCREngine.from_pretrained(ROOT / "models").process(image).words
        self.assertEqual(len(words), 27)
        for mode in MODES:
            if mode == DEFAULT_MODE:
                continue
            with self.subTest(mode=mode):
                engine = OCREngine.from_pretrained(mode_directory(ROOT / "models", mode))
                masked = engine.process(image).redaction_mask > 0
                for word in words:
                    top, left, bottom, right = word.bounding_box
                    self.assertTrue(masked[top:bottom, left:right].all(), word.word)


class SeparationTests(unittest.TestCase):
    def test_engine_does_not_import_interfaces_or_training_packages(self):
        banned = (
            "textrecognizer_cli",
            "textrecognizer_api",
            "fastapi",
            "torch",
            "doctr",
            "pytesseract",
            "training",
        )
        code = (
            f"import sys; sys.path.insert(0, r'{ROOT / 'src'}'); import textrecognizer; "
            f"print([m for m in {banned!r} if m in sys.modules])"
        )
        output = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(output.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
