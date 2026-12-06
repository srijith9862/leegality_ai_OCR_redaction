"""API tests. The CLI comparison uses the real models, and is skipped without them."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import anyio
    from fastapi.testclient import TestClient

    from textrecognizer_api import ApiSettings, create_app
except (ImportError, RuntimeError) as error:
    raise unittest.SkipTest(f"API test packages are not installed: {error}") from error

from textrecognizer import ModelError, OCRResult, WordResult, decode_png, encode_png
from textrecognizer_cli import main as cli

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
        self.assertEqual(upload(self.client(max_upload_bytes=len(data)), data).status_code, 200)
        self.assertEqual(upload(self.client(max_upload_bytes=len(data) - 1), data).status_code, 413)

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

    def test_redact_returns_only_the_png(self):
        client = self.client()
        response = client.post(
            "/v1/redact", files={"image": ("page.png", encode_png(BLANK), "image/png")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertEqual(response.headers["x-redaction-warnings"], "1")  # "check this"
        np.testing.assert_array_equal(decode_png(response.content), BLANK)
        bad = client.post("/v1/redact", files={"image": ("x.png", b"bad", "image/png")})
        self.assertEqual(bad.status_code, 400)
        big = self.client(max_pixels=79).post(
            "/v1/redact", files={"image": ("page.png", encode_png(BLANK), "image/png")}
        )
        self.assertEqual(big.status_code, 413)

    def test_responses_are_not_cached(self):
        client = self.client()
        self.assertEqual(upload(client, encode_png(BLANK)).headers["cache-control"], "no-store")
        self.assertEqual(upload(client, b"bad").headers["cache-control"], "no-store")

    def test_truncated_upload_returns_422(self):
        response = self.client().post(
            "/v1/process",
            content=b'--b\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n',
            headers={"Content-Type": "multipart/form-data; boundary=b"},
        )
        self.assertEqual(response.status_code, 422)

    def test_only_allowed_host_names_are_accepted(self):
        client = self.client(allowed_hosts=("127.0.0.1", "localhost"))
        self.assertEqual(client.get("/health").status_code, 400)  # Host: testserver
        self.assertEqual(client.get("http://localhost/health").status_code, 200)

    def test_no_image_data_or_text_is_logged(self):
        client = self.client()
        with self.assertLogs(level="DEBUG") as logs:
            logging.getLogger("test").debug("start")  # assertLogs needs one record
            response = upload(client, encode_png(BLANK))
            upload(client, b"not a png")
        body = response.json()
        everything = "\n".join(logs.output)
        self.assertNotIn("café", everything)
        self.assertNotIn(body["redacted_image_base64"][:40], everything)

    def test_start_command_listens_locally_by_default(self):
        from textrecognizer_api import __main__ as start

        with mock.patch.object(start.uvicorn, "run") as run:
            start.main([])
        app = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertIn("limit_concurrency", run.call_args.kwargs)
        self.assertEqual(start.build_settings("127.0.0.1").allowed_hosts, start.LOCAL_HOSTS)
        self.assertIsNone(start.build_settings("0.0.0.0").allowed_hosts)
        self.assertTrue(any(m.cls.__name__ == "TrustedHostMiddleware" for m in app.user_middleware))
        self.assertEqual(start.build_settings("127.0.0.1").mode, "default")
        self.assertEqual(start.build_settings("127.0.0.1", "iiit5k-both").mode, "iiit5k-both")
        with mock.patch.dict(os.environ, {"TEXTRECOGNIZER_MODE": "iiit5k-recogniser"}):
            self.assertEqual(start.build_settings("127.0.0.1").mode, "iiit5k-recogniser")

    def test_workers_start_separate_processes_with_shared_threads(self):
        from textrecognizer_api import __main__ as start

        with (
            mock.patch.object(start.uvicorn, "run") as run,
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("os.cpu_count", return_value=8),
        ):
            os.environ.pop("TEXTRECOGNIZER_THREADS", None)
            start.main(["--workers", "2", "--mode", "iiit5k-both"])
            self.assertEqual(run.call_args.args[0], "textrecognizer_api.__main__:create_worker_app")
            self.assertEqual(run.call_args.kwargs["workers"], 2)
            self.assertTrue(run.call_args.kwargs["factory"])
            self.assertEqual(os.environ["TEXTRECOGNIZER_THREADS"], "4")
            settings = start.build_settings(os.environ[start.HOST_VARIABLE])
            self.assertEqual(settings.mode, "iiit5k-both")
            self.assertEqual(settings.threads, 4)
            self.assertEqual(settings.allowed_hosts, start.LOCAL_HOSTS)

    def test_startup_fails_clearly_with_an_unknown_mode(self):
        app = create_app(ApiSettings(mode="nope"))
        with self.assertRaisesRegex(ModelError, "unknown mode 'nope'"), TestClient(app):
            pass


class RawAsgiTests(unittest.TestCase):
    """Send requests straight to the app, to control exactly when data arrives."""

    BODY = (
        b'--b\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n'
        b"Content-Type: image/png\r\n\r\n" + encode_png(BLANK) + b"\r\n--b--\r\n"
    )

    def call(self, app, receive):
        sent = []

        async def send(message):
            sent.append(message)

        async def run():
            async with app.router.lifespan_context(app):
                await app(self.scope(), receive, send)

        anyio.run(run)
        start = next(m for m in sent if m["type"] == "http.response.start")
        return start["status"], dict(start["headers"])

    def test_busy_server_refuses_redact_requests_too(self):
        app = create_app(ApiSettings(max_concurrent=1, max_waiting=0), FakeEngine())

        async def receive():
            raise AssertionError("the upload should not be read")

        async def run_busy():
            async with app.router.lifespan_context(app):
                app.state.active = 1
                sent = []

                async def send(message):
                    sent.append(message)

                scope = self.scope() | {"path": "/v1/redact", "raw_path": b"/v1/redact"}
                await app(scope, receive, send)
                return sent

        sent = anyio.run(run_busy)
        self.assertEqual(next(m for m in sent if m["type"] == "http.response.start")["status"], 503)

    def test_busy_server_refuses_before_reading_the_upload(self):
        app = create_app(ApiSettings(max_concurrent=1, max_waiting=0), FakeEngine())
        reads = 0

        async def receive():
            nonlocal reads
            reads += 1
            return {"type": "http.request", "body": self.BODY, "more_body": False}

        async def run_busy():
            async with app.router.lifespan_context(app):
                app.state.active = 1  # one request is already being processed
                sent = []

                async def send(message):
                    sent.append(message)

                await app(self.scope(), receive, send)
                return sent

        sent = anyio.run(run_busy)
        start = next(m for m in sent if m["type"] == "http.response.start")
        self.assertEqual(start["status"], 503)
        self.assertEqual(dict(start["headers"])[b"retry-after"], b"30")
        self.assertEqual(reads, 0)

    def scope(self):
        return {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/process",
            "raw_path": b"/v1/process",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
        }

    def test_stalled_upload_returns_408(self):
        app = create_app(ApiSettings(receive_timeout_seconds=0.2), FakeEngine())
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": self.BODY[:50], "more_body": True}
            await anyio.sleep(10)  # the rest never arrives

        status, _ = self.call(app, receive)
        self.assertEqual(status, 408)

    def test_request_is_skipped_if_the_client_has_gone(self):
        engine = mock.Mock(wraps=FakeEngine())
        app = create_app(ApiSettings(), engine)
        messages = [{"type": "http.request", "body": self.BODY, "more_body": False}]

        async def receive():
            return messages.pop(0) if messages else {"type": "http.disconnect"}

        status, _ = self.call(app, receive)
        self.assertEqual(status, 499)
        engine.process.assert_not_called()


class StartupAndModelTests(unittest.TestCase):
    def test_many_requests_at_once_are_counted_correctly(self):
        engine = BlockingEngine()
        app = create_app(ApiSettings(max_concurrent=1, max_waiting=3), engine)
        data = encode_png(BLANK)
        with TestClient(app) as client, ThreadPoolExecutor(10) as pool:
            futures = [pool.submit(upload, client, data) for _ in range(10)]
            self.assertTrue(engine.started.wait(5))
            # Requests beyond the 4 places get 503 at once; the rest wait. Release the
            # engine only once all of them have arrived, so no place is freed early.
            deadline = time.monotonic() + 10
            while sum(f.done() for f in futures) < 6 and time.monotonic() < deadline:
                time.sleep(0.01)
            refused = [f.result() for f in futures if f.done()]
            engine.release.set()
            codes = sorted(f.result(20).status_code for f in futures)
            self.assertEqual(app.state.active, 0)  # every place was given back
        self.assertEqual(codes.count(200), 4)
        self.assertEqual(codes.count(503), 6)
        self.assertTrue(all(r.status_code == 503 for r in refused))

    def test_startup_fails_clearly_without_models(self):
        with tempfile.TemporaryDirectory() as folder:
            app = create_app(ApiSettings(models=Path(folder)))
            with self.assertRaises(ModelError), TestClient(app):
                pass

    @unittest.skipUnless(HAS_MODELS, "the ONNX models are not in models/")
    def test_api_and_cli_return_the_same_results(self):
        self.maxDiff = None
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
