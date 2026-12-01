"""API tests. The CLI comparison uses the real models, and is skipped without them."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from fastapi.testclient import TestClient

    from textrecognizer_api import ApiSettings, create_app
except (ImportError, RuntimeError) as error:
    raise unittest.SkipTest(f"API test packages are not installed: {error}") from error

from textrecognizer import ModelError, OCRResult, WordResult, decode_png, encode_png  # noqa: E402
from textrecognizer_cli import main as cli  # noqa: E402

HAS_MODELS = all((ROOT / "models" / n).exists() for n in ("detector.onnx", "recogniser.onnx"))
BLANK = np.full((8, 10, 3), 255, np.uint8)


class FakeEngine:
    def process(self, image):
        return OCRResult([WordResult("café", (1, 2, 3, 4), 0.5)], image, ["check this"])


class BlockingEngine(FakeEngine):
    """Wait until the test lets it finish."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def process(self, image):
        self.started.set()
        self.release.wait(10)
        return super().process(image)


def upload(client, data: bytes):
    return client.post("/v1/process", files={"image": ("page.png", data, "image/png")})


class ApiTests(unittest.TestCase):
    def client(self, engine=None, **settings):
        client = TestClient(create_app(ApiSettings(**settings), engine or FakeEngine()))
        self.enterContext(client)
        return client

    def test_success_response(self):
        response = upload(self.client(), encode_png(BLANK))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {"words", "warnings", "redacted_image_base64"})
        self.assertEqual(body["words"], [{"word": "café", "bounding_box": [1, 2, 3, 4]}])
        self.assertEqual(body["warnings"], ["check this"])
        image = decode_png(base64.b64decode(body["redacted_image_base64"]))
        np.testing.assert_array_equal(image, BLANK)

    def test_health(self):
        self.assertEqual(self.client().get("/health").json(), {"status": "ready"})
        # Without the startup step, no engine has been loaded.
        not_started = TestClient(create_app(ApiSettings(), FakeEngine()))
        self.assertEqual(not_started.get("/health").status_code, 503)

    def test_invalid_uploads(self):
        client = self.client()
        self.assertEqual(upload(client, b"not a png").status_code, 400)
        self.assertEqual(upload(client, b"").status_code, 400)
        self.assertEqual(client.post("/v1/process").status_code, 422)  # no file

    def test_image_dimension_limit(self):
        response = upload(self.client(max_pixels=79), encode_png(BLANK))  # 80 pixels
        self.assertEqual(response.status_code, 413)

    def test_file_size_limit_includes_the_boundary(self):
        data = encode_png(BLANK)
        self.assertEqual(
            upload(self.client(max_upload_bytes=len(data)), data).status_code, 200
        )
        self.assertEqual(
            upload(self.client(max_upload_bytes=len(data) - 1), data).status_code, 413
        )

    def test_large_request_is_rejected_by_its_declared_size(self):
        response = upload(self.client(max_upload_bytes=100), b"x" * 200_000)
        self.assertEqual(response.status_code, 413)

    def test_large_request_is_rejected_without_a_declared_size(self):
        sent = 0

        def body():
            nonlocal sent
            yield (
                b'--b\r\nContent-Disposition: form-data; name="image"; '
                b'filename="a.png"\r\nContent-Type: image/png\r\n\r\n'
            )
            for _ in range(20):
                sent += 1
                yield b"x" * 20_000
            yield b"\r\n--b--\r\n"

        response = self.client(max_upload_bytes=100).post(
            "/v1/process",
            content=body(),
            headers={"Content-Type": "multipart/form-data; boundary=b"},
        )
        self.assertNotIn("content-length", response.request.headers)
        self.assertEqual(response.status_code, 413)

    def test_busy_server_returns_503_and_health_still_works(self):
        engine = BlockingEngine()
        client = self.client(engine, max_concurrent=1, max_waiting=0)
        data = encode_png(BLANK)
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(upload, client, data)
            try:
                self.assertTrue(engine.started.wait(5))
                busy = upload(client, data)
                self.assertEqual(busy.status_code, 503)
                self.assertIn("retry-after", busy.headers)
                self.assertEqual(client.get("/health").status_code, 200)
            finally:
                engine.release.set()
            self.assertEqual(first.result(5).status_code, 200)
        self.assertEqual(upload(client, data).status_code, 200)  # the place is free again

    def test_startup_fails_clearly_without_models(self):
        with tempfile.TemporaryDirectory() as folder:
            app = create_app(ApiSettings(models=Path(folder)))
            with self.assertRaises(ModelError), TestClient(app):
                pass

    @unittest.skipUnless(HAS_MODELS, "the ONNX models are not in models/")
    def test_api_and_cli_return_the_same_results(self):
        data = (ROOT / "samples" / "invoice.png").read_bytes()
        with TestClient(create_app()) as client:
            body = upload(client, data).json()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invoice.png"
            path.write_bytes(data)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([str(path)]), 0)
            words = json.loads(path.with_name("invoice_text.json").read_text("utf-8"))
            cli_image = decode_png(path.with_name("invoice_redacted.png").read_bytes())
        self.assertGreater(len(words), 0)
        self.assertEqual(body["words"], words)
        api_image = decode_png(base64.b64decode(body["redacted_image_base64"]))
        np.testing.assert_array_equal(api_image, cli_image)


if __name__ == "__main__":
    unittest.main()
