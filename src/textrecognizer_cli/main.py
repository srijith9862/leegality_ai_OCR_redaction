"""Command-line interface: handles files, messages and exit codes only.

Exit codes: 0 = success, 1 = model or file-writing error, 2 = invalid input or usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from textrecognizer import (
    ImageError,
    OCREngine,
    OCRResult,
    TextRecognizerError,
    decode_png,
    encode_png,
)

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "models"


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
    """Save both files, or leave any existing results unchanged.

    Both are written to temporary files first. If one final file cannot be replaced
    (for example, because it is open in another program), any change already made to
    the other is undone. This stops the JSON and PNG from coming from different runs.
    """
    json_path, png_path = output_paths(image_path)
    contents = {
        json_path: format_json(result).encode("utf-8"),
        png_path: encode_png(result.redacted_image),
    }
    previous = {
        target: target.read_bytes() if target.exists() else None for target in contents
    }
    temporary: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for target, data in contents.items():
            descriptor, name = tempfile.mkstemp(
                dir=target.parent, prefix=f".{target.stem}-", suffix=".tmp"
            )
            temporary[target] = Path(name)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
        for target, source in temporary.items():
            os.replace(source, target)
            replaced.append(target)
    except OSError:
        for target in replaced:
            old = previous[target]
            if old is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(old)
        raise
    finally:
        for source in temporary.values():
            source.unlink(missing_ok=True)
    return json_path, png_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="textrecognizer",
        description="Read the text in a PNG and save a copy with the text removed.",
    )
    parser.add_argument("image", type=Path, help="PNG image to process")
    parser.add_argument(
        "--models",
        type=Path,
        default=DEFAULT_MODELS,
        help="folder containing the ONNX models and config.json",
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
    allow_any_filename()
    args = build_parser().parse_args(arguments)
    try:
        image = decode_png(args.image.read_bytes())
    except OSError as error:
        return _fail(f"could not read {args.image}: {error.strerror or error}", 2)
    except ImageError as error:
        return _fail(f"{args.image}: {error}", 2)

    try:
        result = OCREngine.from_pretrained(args.models).process(image)
        json_path, png_path = save_outputs(result, args.image)
    except TextRecognizerError as error:
        return _fail(str(error), 1)
    except OSError as error:
        return _fail(f"could not save the results: {error.strerror or error}", 1)

    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"Saved {json_path}")
    print(f"Saved {png_path}")
    return 0


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code
