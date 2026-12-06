"""CLI tests. The end-to-end test uses the real models, and is skipped without them."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textrecognizer import OCRResult, WordResult, encode_png
from textrecognizer.runtime import threads_per_worker
from textrecognizer_cli import main as cli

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
        self.assertEqual(self.files(), ["my.scan.png", "my.scan_redacted.png", "my.scan_text.json"])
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

    def test_existing_results_stay_unchanged_if_one_file_cannot_be_replaced(self):
        json_path = self.folder / "image_text.json"
        png_path = self.folder / "image_redacted.png"
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        replace = os.replace

        def png_is_open(source, target):
            # An open file cannot be renamed or replaced.
            if png_path in (Path(source), Path(target)):
                raise PermissionError(13, "open in another program")
            replace(source, target)

        for existing in (True, False):
            with self.subTest(existing=existing):
                if existing:
                    json_path.write_bytes(b"old json")
                    png_path.write_bytes(b"old png")
                with mock.patch.object(cli.os, "replace", png_is_open):
                    self.assertEqual(self.run_with_result(result, "image.png")[0], 1)
                if existing:
                    self.assertEqual(json_path.read_bytes(), b"old json")
                    self.assertEqual(png_path.read_bytes(), b"old png")
                    json_path.unlink()
                    png_path.unlink()
                self.assertEqual(self.files(), ["image.png"])

    def test_previous_json_is_kept_if_it_cannot_be_put_back(self):
        json_path = self.folder / "image_text.json"
        png_path = self.folder / "image_redacted.png"
        json_path.write_bytes(b"old json")
        png_path.write_bytes(b"old png")
        replace = os.replace

        def failing(source, target):
            if png_path in (Path(source), Path(target)) or Path(source).suffix == ".old":
                raise PermissionError(13, "open in another program")
            replace(source, target)

        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        with mock.patch.object(cli.os, "replace", failing):
            code, errors = self.run_with_result(result, "image.png")
        self.assertEqual(code, 1)
        self.assertIn("open in another program", errors)
        backups = list(self.folder.glob(".image_text-*.old"))
        self.assertEqual(len(backups), 1)
        self.assertIn(f"the previous image_text.json is now {backups[0]}", errors)
        self.assertIn("Any file now named image_text.json is from this run", errors)
        self.assertEqual(backups[0].read_bytes(), b"old json")  # never partly rewritten
        self.assertEqual(png_path.read_bytes(), b"old png")

    def test_read_only_or_folder_outputs_are_refused_before_any_change(self):
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        json_path = self.folder / "image_text.json"
        png_path = self.folder / "image_redacted.png"
        json_path.write_bytes(b"old json")
        png_path.write_bytes(b"old png")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root can write to read-only files")
        png_path.chmod(stat.S_IREAD)

        def writable_again():  # so the temporary folder can be deleted
            with contextlib.suppress(OSError):
                png_path.chmod(stat.S_IREAD | stat.S_IWRITE)

        self.addCleanup(writable_again)
        code, errors = self.run_with_result(result, "image.png")
        self.assertEqual(code, 1)
        self.assertIn(f"the existing file is read-only: {png_path}", errors)
        self.assertEqual(json_path.read_bytes(), b"old json")
        self.assertEqual(png_path.read_bytes(), b"old png")
        self.assertEqual(self.files(), ["image.png", "image_redacted.png", "image_text.json"])

        png_path.chmod(stat.S_IREAD | stat.S_IWRITE)
        png_path.unlink()
        json_path.unlink()
        json_path.mkdir()
        (json_path / "keep.txt").write_text("user data")
        code, errors = self.run_with_result(result, "image.png")
        self.assertEqual(code, 1)
        self.assertIn("already exists and is not a file", errors)
        self.assertEqual((json_path / "keep.txt").read_text(), "user data")
        self.assertEqual(self.files(), ["image.png", "image_text.json"])

    def test_a_backup_that_cannot_be_deleted_is_reported(self):
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        (self.folder / "image_text.json").write_bytes(b"old json")
        (self.folder / "image_redacted.png").write_bytes(b"old png")
        unlink = Path.unlink

        def locked_backup(path, missing_ok=False):
            if path.suffix == ".old":
                raise PermissionError(13, "in use")
            unlink(path, missing_ok=missing_ok)

        with mock.patch.object(Path, "unlink", locked_backup):
            code, errors = self.run_with_result(result, "image.png")
        self.assertEqual(code, 0)
        self.assertEqual(errors.count("warning: could not delete the previous results"), 2)

    def test_models_folder_can_be_set_by_environment(self):
        image = self.folder / "image.png"
        image.write_bytes(encode_png(np.full((8, 8, 3), 255, np.uint8)))
        with mock.patch.dict(os.environ, {"TEXTRECOGNIZER_MODELS": str(self.folder / "x")}):
            code, errors = self.run_cli(image)
        self.assertEqual(code, 1)
        self.assertIn("model file not found", errors)
        self.assertIn(str(self.folder / "x"), errors)

    def test_mode_chooses_a_folder_inside_the_models_folder(self):
        image = self.folder / "image.png"
        image.write_bytes(encode_png(np.full((8, 8, 3), 255, np.uint8)))
        models = self.folder / "models"
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        with mock.patch.object(cli.OCREngine, "from_pretrained") as load:
            load.return_value.process.return_value = result
            self.assertEqual(self.run_cli(image, "--models", str(models))[0], 0)
            self.assertEqual(
                self.run_cli(image, "--models", str(models), "--mode", "iiit5k-both")[0], 0
            )
            with mock.patch.dict(os.environ, {"TEXTRECOGNIZER_MODE": "iiit5k-recogniser"}):
                self.assertEqual(self.run_cli(image, "--models", str(models))[0], 0)
        folders = [call.args[0] for call in load.call_args_list]
        self.assertEqual(folders, [models, models / "iiit5k_both", models / "iiit5k_recogniser"])

    def test_unknown_mode_is_refused(self):
        image = self.folder / "image.png"
        image.write_bytes(encode_png(np.full((8, 8, 3), 255, np.uint8)))
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
            cli.main([str(image), "--mode", "nope"])
        self.assertEqual(stop.exception.code, 2)
        with mock.patch.dict(os.environ, {"TEXTRECOGNIZER_MODE": "nope"}):
            code, errors = self.run_cli(image)
        self.assertEqual(code, 1)
        self.assertIn("unknown mode 'nope'", errors)

    def test_several_images_load_the_models_once_and_continue_after_a_failure(self):
        blank = encode_png(np.full((8, 8, 3), 255, np.uint8))
        for name in ("a.png", "c.png"):
            (self.folder / name).write_bytes(blank)
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        with mock.patch.object(cli.OCREngine, "from_pretrained") as load:
            load.return_value.process.return_value = result
            code, errors = self.run_cli(
                self.folder / "a.png", self.folder / "missing.png", self.folder / "c.png"
            )
        self.assertEqual(code, 2)  # the first failure: an input that could not be read
        self.assertEqual(load.call_count, 1)
        self.assertIn("could not read", errors)
        self.assertEqual(
            self.files(),
            ["a.png", "a_redacted.png", "a_text.json", "c.png", "c_redacted.png", "c_text.json"],
        )

    def test_image_over_the_pixel_limit_returns_2(self):
        image = self.folder / "big.png"
        Image.new("1", (8000, 6000)).save(image)  # 48 million pixels
        code, errors = self.run_cli(image)
        self.assertEqual(code, 2)
        self.assertIn("image is too large", errors)
        self.assertEqual(self.files(), ["big.png"])

    def test_ctrl_c_while_saving_keeps_the_files_matched(self):
        json_path = self.folder / "image_text.json"
        png_path = self.folder / "image_redacted.png"
        image_path = self.folder / "image.png"
        image_path.write_bytes(b"not used")
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        replace = os.replace

        def interrupted(source, target):
            # Ctrl+C just before the new PNG replaces the old one.
            if Path(target) == png_path and Path(source).suffix == ".tmp":
                raise KeyboardInterrupt
            replace(source, target)

        for existing in (True, False):
            with self.subTest(existing=existing):
                if existing:
                    json_path.write_bytes(b"old json")
                    png_path.write_bytes(b"old png")
                with (
                    mock.patch.object(cli.os, "replace", interrupted),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    cli.save_outputs(result, image_path)
                if existing:
                    self.assertEqual(json_path.read_bytes(), b"old json")
                    self.assertEqual(png_path.read_bytes(), b"old png")
                    json_path.unlink()
                    png_path.unlink()
                self.assertEqual(self.files(), ["image.png"])

    def test_saving_again_replaces_results_and_leaves_no_hidden_files(self):
        first = OCRResult([WordResult("a", (0, 0, 1, 1), 1.0)], np.zeros((8, 8, 3), np.uint8))
        second = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        self.assertEqual(self.run_with_result(first, "image.png")[0], 0)
        self.assertEqual(self.run_with_result(second, "image.png")[0], 0)
        self.assertEqual(self.files(), ["image.png", "image_redacted.png", "image_text.json"])
        data = json.loads((self.folder / "image_text.json").read_text(encoding="utf-8"))
        self.assertEqual(data, [])

    @unittest.skipUnless(os.name == "posix", "file permissions are POSIX only")
    def test_results_get_normal_file_permissions(self):
        result = OCRResult([], np.full((8, 8, 3), 255, np.uint8))
        previous = os.umask(0o022)
        self.addCleanup(os.umask, previous)
        self.assertEqual(self.run_with_result(result, "image.png")[0], 0)
        for name in ("image_text.json", "image_redacted.png"):
            self.assertEqual((self.folder / name).stat().st_mode & 0o777, 0o644)
        # Saving again keeps the permissions that the files already have.
        (self.folder / "image_text.json").chmod(0o640)
        self.assertEqual(self.run_with_result(result, "image.png")[0], 0)
        self.assertEqual((self.folder / "image_text.json").stat().st_mode & 0o777, 0o640)

    def test_unreadable_model_file_has_a_clear_message(self):
        image = self.folder / "image.png"
        image.write_bytes(encode_png(np.full((8, 8, 3), 255, np.uint8)))
        error = PermissionError(13, "Permission denied", "config.json")
        with mock.patch("textrecognizer.config.Path.read_text", side_effect=error):
            code, message = self.run_cli(image)
        self.assertEqual(code, 1)
        self.assertIn("could not read model file config.json", message)

    def test_printing_supports_filenames_the_output_encoding_does_not(self):
        output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = cli.main([str(self.folder / "\u0930\u0938\u0940\u0926.png")])
        output.flush()
        self.assertEqual(code, 2)  # the file does not exist, but printing its name works
        self.assertIn(b"\\u0930", output.buffer.getvalue())

    def test_launcher_ignores_python_files_in_the_current_folder(self):
        if os.name == "nt":
            command = ["cmd", "/c", str(ROOT / "textrecognizer.cmd")]
        elif shutil.which("sh"):
            command = ["sh", str(ROOT / "textrecognizer")]
        else:
            self.skipTest("no shell is available")
        for name in ("json", "argparse", "numpy", "textrecognizer"):
            (self.folder / f"{name}.py").write_text("open('imported', 'w').close()\n")
        environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        # Without a .venv folder, the launcher uses python3 or python from PATH. Make
        # that the Python running these tests, which has the required packages.
        bin_folder = str(Path(sys.executable).parent)
        environment["PATH"] = bin_folder + os.pathsep + environment.get("PATH", "")
        done = subprocess.run(
            [*command, "missing.png"],
            cwd=self.folder,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertFalse((self.folder / "imported").exists())
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("could not read missing.png", done.stderr)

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

    @unittest.skipUnless(HAS_MODELS, "the ONNX models are not in models/")
    def test_workers_give_the_same_results_in_the_same_order(self):
        sample = (ROOT / "samples" / "invoice.png").read_bytes()
        paths = []
        for name in ("a", "b", "c"):
            path = self.folder / name / "invoice.png"
            path.parent.mkdir()
            path.write_bytes(sample)
            paths.append(path)
        self.assertEqual(self.run_cli(paths[0])[0], 0)
        expected = (paths[0].parent / "invoice_text.json").read_bytes()
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(
                [*map(str, paths[1:]), str(self.folder / "missing.png"), "--workers", "3"]
            )
        self.assertEqual(code, 2)
        saved = [line.split(" ", 1)[1] for line in output.getvalue().splitlines()]
        self.assertEqual(saved[::2], [str(path.parent / "invoice_text.json") for path in paths[1:]])
        for path in paths[1:]:
            self.assertEqual((path.parent / "invoice_text.json").read_bytes(), expected)

    def test_workers_report_a_model_error_once(self):
        blank = encode_png(np.full((8, 8, 3), 255, np.uint8))
        images = []
        for name in ("a.png", "b.png"):
            (self.folder / name).write_bytes(blank)
            images.append(self.folder / name)
        code, errors = self.run_cli(*images, "--models", self.folder / "none", "--workers", "2")
        self.assertEqual(code, 1)
        self.assertEqual(errors.count("model file not found"), 1)
        self.assertEqual(self.files(), ["a.png", "b.png"])

    def test_workers_must_be_at_least_one(self):
        self.assertEqual(self.run_cli(self.folder / "a.png", "--workers", "0")[0], 2)

    def test_threads_are_shared_between_workers(self):
        with mock.patch("os.cpu_count", return_value=8):
            self.assertEqual([threads_per_worker(n) for n in (1, 2, 3, 8, 16)], [4, 4, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
