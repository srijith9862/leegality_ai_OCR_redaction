"""Command-line interface: handles files, messages and exit codes only.

Exit codes: 0 = success, 1 = model or file-writing error, 2 = invalid input or usage.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from textrecognizer import (
    EngineSettings,
    ImageError,
    OCREngine,
    OCRResult,
    RuntimeOptions,
    TextRecognizerError,
    decode_png,
    encode_png,
)
from textrecognizer.modes import DEFAULT_MODE, MODES, mode_directory
from textrecognizer.runtime import threads_per_worker

from .safe_save import replace_files

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "models"


def default_models() -> Path:
    """The models folder: TEXTRECOGNIZER_MODELS if set, otherwise the project's models/."""
    return Path(os.environ.get("TEXTRECOGNIZER_MODELS") or DEFAULT_MODELS)


def default_mode() -> str:
    """The mode: TEXTRECOGNIZER_MODE if set, otherwise the default mode."""
    return os.environ.get("TEXTRECOGNIZER_MODE") or DEFAULT_MODE


def output_paths(image_path: Path) -> tuple[Path, Path]:
    """``image.png`` -> ``image_text.json`` and ``image_redacted.png``."""
    stem = image_path.stem
    return (
        image_path.with_name(f"{stem}_text.json"),
        image_path.with_name(f"{stem}_redacted.png"),
    )


def format_json(result: OCRResult) -> str:
    """Return a JSON list with one word per line, like the example in the brief."""
    words = [json.dumps(word, ensure_ascii=False) for word in result.words_as_dicts()]
    return "[" + ",\n ".join(words) + "]\n"


def save_outputs(result: OCRResult, image_path: Path) -> tuple[Path, Path]:
    """Save both result files together, or leave any existing results unchanged.

    See ``safe_save.replace_files`` for how failures and interruptions are handled.
    """
    json_path, png_path = output_paths(image_path)
    replace_files(
        {
            json_path: format_json(result).encode("utf-8"),
            png_path: encode_png(result.redacted_image),
        }
    )
    return json_path, png_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="textrecognizer",
        description="Read the text in a PNG and save a copy with the text removed.",
    )
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        metavar="image",
        help="PNG images to process; the models are loaded once for all of them",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=default_models(),
        help=(
            "folder containing the ONNX models and config.json "
            "(default: TEXTRECOGNIZER_MODELS, or the project's models folder)"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=list(MODES),
        default=default_mode(),
        help=(
            "which models to use, inside the models folder "
            f"(default: TEXTRECOGNIZER_MODE, or {DEFAULT_MODE}, which scored best)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "images to process at the same time, each in its own process with its own "
            "copy of the models; the CPU threads are shared between them (default: 1)"
        ),
    )
    return parser


def allow_any_filename() -> None:
    """Stop unusual filenames from causing an error when they are printed.

    Saved or piped output on Windows may not support every character. Unsupported
    characters are shown as codes instead.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")


def main(arguments: list[str] | None = None) -> int:
    """Process each image. Returns 0, or the exit code of the first failure.

    A failure with one image does not stop the others, except a model error, which
    would affect them all. With ``--workers`` above 1, images are processed in parallel,
    and messages are still printed in the order the images were given.
    """
    allow_any_filename()
    args = build_parser().parse_args(arguments)
    if args.workers < 1:
        return _fail("--workers must be at least 1", 2)
    workers = min(args.workers, len(args.images))
    try:
        folder = mode_directory(args.models, args.mode)
    except TextRecognizerError as error:
        return _fail(str(error), 1)
    if workers > 1:
        return _process_in_parallel(args.images, folder, workers)

    engine: OCREngine | None = None  # loaded on the first valid image

    def load() -> OCREngine:
        nonlocal engine
        engine = engine or OCREngine.from_pretrained(folder)
        return engine

    first_failure = 0
    for path in args.images:
        code, model_error = _process_file(path, load)
        first_failure = first_failure or code
        if model_error:
            break
    return first_failure


def _process_in_parallel(paths: list[Path], folder: Path, workers: int) -> int:
    first_failure = 0
    with ProcessPoolExecutor(
        workers, initializer=_start_worker, initargs=(folder, threads_per_worker(workers))
    ) as pool:
        for code, output, errors, model_error in pool.map(_work, paths):
            sys.stdout.write(output)
            sys.stderr.write(errors)
            first_failure = first_failure or code
            if model_error:
                pool.shutdown(cancel_futures=True)
                break
    return first_failure


_worker_folder = Path()
_worker_threads = 1
_worker_engine: OCREngine | None = None


def _start_worker(folder: Path, threads: int) -> None:
    global _worker_folder, _worker_threads
    _worker_folder, _worker_threads = folder, threads
    allow_any_filename()


def _load_worker_engine() -> OCREngine:
    global _worker_engine
    if _worker_engine is None:
        runtime = RuntimeOptions(threads=_worker_threads)
        _worker_engine = OCREngine.from_pretrained(_worker_folder, EngineSettings(runtime=runtime))
    return _worker_engine


def _work(path: Path) -> tuple[int, str, str, bool]:
    """Process one image in a worker, and return its messages for the main process."""
    output, errors = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
        code, model_error = _process_file(path, _load_worker_engine)
    return code, output.getvalue(), errors.getvalue(), model_error


def _process_file(path: Path, load: Callable[[], OCREngine]) -> tuple[int, bool]:
    """Return the exit code, and whether the models could not be loaded."""
    try:
        image = decode_png(path.read_bytes())
    except OSError as error:
        return _fail(f"could not read {path}: {error.strerror or error}", 2), False
    except ImageError as error:
        return _fail(f"{path}: {error}", 2), False
    try:
        engine = load()
    except TextRecognizerError as error:
        return _fail(str(error), 1), True
    return _process(engine, image, path), False


def _process(engine: OCREngine, image, path: Path) -> int:
    try:
        result = engine.process(image)
        json_path, png_path = save_outputs(result, path)
    except TextRecognizerError as error:
        return _fail(str(error), 1)
    except OSError as error:
        return _fail(f"could not save the results for {path}: {_describe(error)}", 1)
    for warning in result.warnings:
        print(f"warning: {path}: {warning}", file=sys.stderr)
    print(f"Saved {json_path}")
    print(f"Saved {png_path}")
    return 0


def _describe(error: OSError) -> str:
    """The reason for an error, with the file it concerns when that is known."""
    if error.strerror and error.filename:
        return f"{error.strerror}: {error.filename}"
    return error.strerror or str(error)


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code
