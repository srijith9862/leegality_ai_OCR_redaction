"""CLI tests. The end-to-end test uses the real models, and is skipped without them."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textrecognizer import OCRResult, WordResult, encode_png  # noqa: E402
from textrecognizer_cli import main as cli  # noqa: E402

HAS_MODELS = all((ROOT / "models" / n).exists() for n in ("detector.onnx", "recogniser.onnx"))


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_cli(self, *arguments) -> tuple[int, str]:
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            code = cli.main([str(argument) for argument in arguments])
        return code, errors.getvalue()

    def files(self) -> list[str]:
        return sorted(path.name for path in self.folder.iterdir())

    def run_with_result(self, result: OCRResult, name: str) -> tuple[int, str]:
        image = self.folder / name
        image.write_bytes(encode_png(np.full((8, 8, 3), 255, np.uint8)))
        with mock.patch.object(cli.OCREngine, "from_pretrained") as load:
            load.return_value.process.return_value = result
            return self.run_cli(image)

    def test_filenames_json_fields_and_warnings(self):
        blank = np.full((8, 8, 3), 255, np.uint8)
        result = OCRResult([WordResult("café", (1, 2, 3, 4), 0.5)], blank, ["check this"])
        code, errors = self.run_with_result(result, "my.scan.png")
        self.assertEqual(code, 0)
        self.assertIn("check this", errors)
        self.assertEqual(
            self.files(), ["my.scan.png", "my.scan_redacted.png", "my.scan_text.json"]
        )
        data = json.loads((self.folder / "my.scan_text.json").read_text(encoding="utf-8"))
        self.assertEqual(data, [{"word": "café", "bounding_box": [1, 2, 3, 4]}])

    def test_no_text_gives_an_empty_list(self):
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        self.assertEqual(self.run_with_result(result, "image.png")[0], 0)
        data = json.loads((self.folder / "image_text.json").read_text(encoding="utf-8"))
        self.assertEqual(data, [])

    def test_invalid_input_returns_2_and_writes_nothing(self):
        bad = self.folder / "bad.png"
        bad.write_bytes(b"not a png")
        for path in (bad, self.folder / "missing.png", self.folder):
            with self.subTest(path=path.name):
                code, errors = self.run_cli(path)
                self.assertEqual(code, 2)
                self.assertTrue(errors.startswith("error:"))
        self.assertEqual(self.files(), ["bad.png"])

    def test_missing_models_return_1_and_write_nothing(self):
        image = self.folder / "image.png"
        image.write_bytes(encode_png(np.full((8, 8, 3), 255, np.uint8)))
        code, errors = self.run_cli(image, "--models", self.folder / "none")
        self.assertEqual(code, 1)
        self.assertIn("model file not found", errors)
        self.assertEqual(self.files(), ["image.png"])

    def test_failed_write_leaves_no_files_behind(self):
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        with mock.patch.object(cli.os, "replace", side_effect=PermissionError(13, "denied")):
            code, errors = self.run_with_result(result, "image.png")
        self.assertEqual(code, 1)
        self.assertIn("could not save", errors)
        self.assertEqual(self.files(), ["image.png"])

    @unittest.skipUnless(HAS_MODELS, "the ONNX models are not in models/")
    def test_real_models_read_and_remove_text(self):
        page = Image.new("RGB", (640, 320), "white")
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default(size=48)
        draw.text((40, 40), "Invoice", fill="black", font=font)
        draw.text((40, 180), "1,250.50", fill="black", font=font)
        path = self.folder / "page.png"
        page.save(path)

        code, errors = self.run_cli(path)
        self.assertEqual((code, errors), (0, ""))
        words = json.loads((self.folder / "page_text.json").read_text(encoding="utf-8"))
        self.assertEqual([word["word"] for word in words], ["Invoice", "1,250.50"])
        for word in words:
            self.assertEqual(set(word), {"word", "bounding_box"})
            top, left, bottom, right = word["bounding_box"]
            self.assertTrue(0 <= top < bottom <= 320 and 0 <= left < right <= 640)
        with Image.open(self.folder / "page_redacted.png") as redacted:
            self.assertEqual(redacted.size, page.size)
            self.assertGreater(int(np.asarray(redacted).min()), 200)  # no dark text is left


if __name__ == "__main__":
    unittest.main()
