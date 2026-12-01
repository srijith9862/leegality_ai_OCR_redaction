"""Command-line interface: handles files, messages and exit codes only.

Exit codes: 0 = success, 1 = model or file-writing error, 2 = invalid input or usage.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import sys
import tempfile
import uuid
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

    Both are written to temporary files first. Existing results are renamed, not
    copied, before they are replaced. If anything fails or is interrupted (for
    example, because a file is open in another program), the old files are renamed
    back. This stops the JSON and PNG from coming from different runs.
    """
    json_path, png_path = output_paths(image_path)
    contents = {
        json_path: format_json(result).encode("utf-8"),
        png_path: encode_png(result.redacted_image),
    }
    temporary: dict[Path, Path] = {}
    # Each target that has been started, with the backup name of its previous file.
    # None means there was no previous file. Names are recorded before any renaming,
    # so an interruption at any point can be undone.
    started: dict[Path, Path | None] = {}
    try:
        for target, data in contents.items():
            temporary[target] = _write_temporary(target, data)
        for target, source in temporary.items():
            backup = _backup_name(target) if target.exists() else None
            started[target] = backup
            if backup is not None:
                os.replace(target, backup)
            os.replace(source, target)
    except BaseException as error:  # also undo the changes after Ctrl+C
        kept = _restore(started)
        if kept:
            reason = getattr(error, "strerror", None) or str(error) or type(error).__name__
            raise OSError(
                f"{reason}. The previous results could not be put back and were kept as: "
                + ", ".join(str(path) for path in kept)
            ) from error
        raise
    finally:
        for source in temporary.values():
            source.unlink(missing_ok=True)
    for backup in started.values():
        if backup is not None:
            with contextlib.suppress(OSError):  # a leftover hidden copy is harmless
                backup.unlink(missing_ok=True)
    return json_path, png_path


def _write_temporary(target: Path, data: bytes) -> Path:
    """Write the data to a new hidden file in the target's folder."""
    descriptor, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.stem}-", suffix=".tmp"
    )
    path = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        if os.name == "posix":
            # mkstemp makes files that only the owner can read. Use the usual
            # permissions instead, or those of the file being replaced.
            mode = (
                stat.S_IMODE(target.stat().st_mode) if target.exists() else _default_mode()
            )
            os.chmod(path, mode)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _default_mode() -> int:
    """The permissions a normal new file would get, based on the user's umask."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def _backup_name(target: Path) -> Path:
    """A new hidden name in the target's folder, for keeping the previous file."""
    return target.with_name(f".{target.stem}-{uuid.uuid4().hex}.old")


def _restore(started: dict[Path, Path | None]) -> list[Path]:
    """Put the previous files back. Returns any backups that could not be restored."""
    kept: list[Path] = []
    for target, backup in started.items():
        try:
            if backup is None:
                # There was no previous file, so any file here now is from this run.
                target.unlink(missing_ok=True)
            elif backup.exists():  # otherwise, the previous file was never moved
                os.replace(backup, target)
        except OSError:
            if backup is not None:
                kept.append(backup)
    return kept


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
