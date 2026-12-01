"""Tests for the ZIP builder's checks. They do not build a ZIP."""

from __future__ import annotations

import importlib.util
import io
import unittest
import zipfile
from pathlib import Path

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
            "data/x.csv", "outputs/a.png", "notes.pdf", "PLAN.md", "a/.env",
            ".env.local", "x.log", "server.pem", ".pypirc",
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


if __name__ == "__main__":
    unittest.main()
