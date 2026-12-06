"""Tests for the ZIP builder's checks. They do not build a ZIP."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_zip", ROOT / "tools" / "build_zip.py")
build_zip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_zip)


def png_with_text(**chunks) -> bytes:
    info = PngInfo()
    for key, (text, kind) in chunks.items():
        if kind == "zTXt":
            info.add_text(key, text, zip=True)
        else:
            info.add_itxt(key, text, zip=kind == "iTXt-compressed")
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


class PrivateContentTests(unittest.TestCase):
    def find(self, name, content, terms=()):
        return build_zip.find_private_content(name, content, list(terms))

    # The samples are split, so the builder does not flag this file itself.
    EMAIL = b"person" + b"@company.co.uk"
    WINDOWS_FOLDER = b"C:" + rb"\Users\someone\x"
    HOME_FOLDER = b"/home" + b"/someone/x"

    def test_text_patterns(self):
        self.assertEqual(self.find("a.md", b"write to " + self.EMAIL), ["an email address"])
        self.assertEqual(self.find("a.md", b"see help" + b"@example.com"), [])
        self.assertEqual(self.find("a.md", self.WINDOWS_FOLDER), ["a Windows user folder"])
        self.assertEqual(self.find("a.md", self.HOME_FOLDER), ["a Unix home folder"])
        self.assertIn("an access token", self.find("a.md", b"hf_" + b"a" * 20))

    def test_private_terms_in_any_encoding(self):
        term = "Secret Name"
        self.assertTrue(self.find("a.md", b"x secret name x", [term]))
        self.assertTrue(self.find("m.onnx", term.encode("utf-16-le"), [term]))

    def test_text_that_is_not_utf8_is_still_searched(self):
        content = b"\xff\xfe broken bytes, then " + self.EMAIL
        self.assertEqual(self.find("a.txt", content), ["an email address"])

    def test_compressed_png_text_is_searched(self):
        for kind in ("zTXt", "iTXt-compressed", "iTXt"):
            with self.subTest(kind=kind):
                data = png_with_text(Comment=("made by Secret Name", kind))
                if kind != "iTXt":  # compressed, so a plain search cannot see it
                    self.assertNotIn(b"Secret Name", data)
                self.assertTrue(self.find("x.png", data, ["secret name"]))

    def test_checkpoint_entries_are_searched(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("C/data.pkl", b"saved from " + self.HOME_FOLDER * 20)
        content = buffer.getvalue()
        self.assertNotIn(self.HOME_FOLDER, content)  # compressed
        self.assertEqual(self.find("C.pt", content), ["a user folder inside a binary file"])


class FileRuleTests(unittest.TestCase):
    def test_blocked_files(self):
        blocked = (
            "data/x.csv",
            "outputs/a.png",
            "notes.pdf",
            "PLAN.md",
            "a/.env",
            ".env.local",
            "x.log",
            "server.pem",
            ".pypirc",
        )
        for name in blocked:
            with self.subTest(name=name):
                self.assertTrue(build_zip.is_blocked(name))
        for name in ("training/data/cord.py", "README.md", "samples/invoice.png"):
            with self.subTest(name=name):
                self.assertFalse(build_zip.is_blocked(name))

    def test_launcher_line_endings(self):
        normalise = build_zip.normalise_line_endings
        self.assertEqual(normalise("textrecognizer", b"a\r\nb\n"), b"a\nb\n")
        self.assertEqual(normalise("textrecognizer.cmd", b"a\nb\r\n"), b"a\r\nb\r\n")
        self.assertEqual(normalise("README.md", b"a\r\nb\n"), b"a\r\nb\n")


@unittest.skipUnless(shutil.which("git"), "Git is not installed")
class BuildTests(unittest.TestCase):
    """Build a ZIP from a small temporary Git repository."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        files = {name: f"content of {name}\n".encode() for name in build_zip.REQUIRED}
        files["textrecognizer"] = b"#!/bin/sh\r\necho hi\r\n"
        files["textrecognizer.cmd"] = b"@echo off\necho hi\n"
        files["models/detector.onnx"] = b"detector"
        files["models/recogniser.onnx"] = b"recogniser"
        files["checkpoints/C.pt"] = b"checkpoint"
        files["samples/invoice.png"] = png_with_text()
        files[".gitignore"] = b"models/**/*.onnx\ncheckpoints/\ndist/\n"
        files[".github/workflows/ci.yml"] = b"name: CI\n"
        digest = {name: hashlib.sha256(files[name]).hexdigest() for name in files}
        config = {
            "detector": {"file": "detector.onnx", "sha256": digest["models/detector.onnx"]},
            "recogniser": {
                "file": "recogniser.onnx",
                "sha256": digest["models/recogniser.onnx"],
                "weights": "C.pt",
                "weights_sha256": digest["checkpoints/C.pt"],
            },
        }
        files["models/config.json"] = json.dumps(config).encode()
        shared = {
            "iiit5k_recogniser": {
                "detector": {"file": "../detector.onnx", "sha256": config["detector"]["sha256"]},
                "recogniser": {
                    "file": "recogniser.onnx",
                    "sha256": digest["models/iiit5k_recogniser/recogniser.onnx"],
                },
            },
            "iiit5k_both": {
                "detector": {
                    "file": "detector.onnx",
                    "sha256": digest["models/iiit5k_both/detector.onnx"],
                },
                "recogniser": {
                    "file": "../iiit5k_recogniser/recogniser.onnx",
                    "sha256": digest["models/iiit5k_recogniser/recogniser.onnx"],
                },
            },
        }
        for folder, mode_config in shared.items():
            files[f"models/{folder}/config.json"] = json.dumps(mode_config).encode()
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "test")
        for name, value in (("ROOT", self.root), ("OUTPUT", self.root / "dist" / "out.zip")):
            patcher = mock.patch.object(build_zip, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def git(self, *arguments):
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *arguments],
            cwd=self.root,
            check=True,
            capture_output=True,
        )

    def build(self, *arguments):
        with (
            mock.patch.object(sys, "argv", ["build_zip.py", *arguments]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            build_zip.main()
        return zipfile.ZipFile(self.root / "dist" / "out.zip")

    def test_builds_the_zip_with_the_right_files_and_line_endings(self):
        archive = self.build()
        names = {name.split("/", 1)[1] for name in archive.namelist()}
        self.assertIn("checkpoints/C.pt", names)
        self.assertIn("models/detector.onnx", names)
        self.assertNotIn(".gitignore", names)
        self.assertFalse([name for name in names if name.startswith(".github/")])
        top = build_zip.TOP_FOLDER
        self.assertEqual(archive.read(f"{top}/textrecognizer"), b"#!/bin/sh\necho hi\n")
        self.assertEqual(archive.read(f"{top}/textrecognizer.cmd"), b"@echo off\r\necho hi\r\n")
        mode = archive.getinfo(f"{top}/textrecognizer").external_attr >> 16
        self.assertEqual(mode & 0o777, 0o755)

    def test_uncommitted_changes_are_refused(self):
        (self.root / "README.md").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "commit your changes"):
            self.build()

    def test_private_terms_and_blocked_files_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "private term"):
            self.build("--private-term", "content of README")
        (self.root / "PLAN.md").write_text("plan", encoding="utf-8")
        self.git("add", "PLAN.md")
        self.git("commit", "-q", "-m", "plan")
        with self.assertRaisesRegex(SystemExit, "unwanted files"):
            self.build()

    def test_a_changed_model_or_checkpoint_is_refused(self):
        (self.root / "checkpoints" / "C.pt").write_bytes(b"other")
        with self.assertRaisesRegex(SystemExit, "C.pt does not match its checksum"):
            self.build()

    def test_every_mode_is_included_and_checked(self):
        names = {name.split("/", 1)[1] for name in self.build().namelist()}
        self.assertIn("models/iiit5k_both/detector.onnx", names)
        self.assertIn("models/iiit5k_recogniser/config.json", names)
        (self.root / "models" / "iiit5k_recogniser" / "recogniser.onnx").write_bytes(b"other")
        with self.assertRaisesRegex(SystemExit, "recogniser.onnx does not match its checksum"):
            self.build()


if __name__ == "__main__":
    unittest.main()
