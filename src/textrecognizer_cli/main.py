"""Command-line interface: handles files, messages and exit codes only.

Exit codes: 0 = success, 1 = model or file-writing error, 2 = invalid input or usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from textrecognizer import (
    ImageError,
    OCREngine,
    OCRResult,
    TextRecognizerError,
    decode_png,
    encode_png,
)

from .safe_save import replace_files

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "models"


def default_models() -> Path:
    """The models folder: TEXTRECOGNIZER_MODELS if set, otherwise the project's models/."""
    return Path(os.environ.get("TEXTRECOGNIZER_MODELS") or DEFAULT_MODELS)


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
    """Process each image in turn. Returns 0, or the exit code of the first failure.

    A failure with one image does not stop the others, except a model error, which
    would affect them all.
    """
    allow_any_filename()
    args = build_parser().parse_args(arguments)
    engine: OCREngine | None = None  # loaded on the first valid image
    first_failure = 0
    for path in args.images:
        try:
            image = decode_png(path.read_bytes())
        except OSError as error:
            code = _fail(f"could not read {path}: {error.strerror or error}", 2)
        except ImageError as error:
            code = _fail(f"{path}: {error}", 2)
        else:
            try:
                engine = engine or OCREngine.from_pretrained(args.models)
            except TextRecognizerError as error:
                return first_failure or _fail(str(error), 1)
            code = _process(engine, image, path)
        first_failure = first_failure or code
    return first_failure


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
