"""Command-line interface: handles files, messages and exit codes only.

Exit codes: 0 = success, 1 = model or file-writing error, 2 = invalid input or usage.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import secrets
import stat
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
    """Save both files, or leave any existing results unchanged.

    Existing results must be files that can be written. Anything else, such as a
    folder or a read-only file, is refused before any change is made.

    Both files are written to temporary files first. Existing results are renamed to
    a backup name, not copied, before they are replaced. If anything fails or is
    interrupted (for example, because a file is open in another program), the old
    files are renamed back, so the JSON and PNG never come from different runs. If a
    backup cannot be put back, the error message says where each file is.
    """
    json_path, png_path = output_paths(image_path)
    for target in (json_path, png_path):
        _check_replaceable(target)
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
            backup = _backup_name(target) if os.path.lexists(target) else None
            started[target] = backup
            if backup is not None:
                os.replace(target, backup)
            os.replace(source, target)
    except BaseException as error:  # also undo the changes after Ctrl+C
        kept = _restore(started)
        if kept:
            raise OSError(_not_restored_message(error, kept)) from error
        raise
    finally:
        for source in temporary.values():
            with contextlib.suppress(OSError):
                source.unlink(missing_ok=True)
    for backup in started.values():
        if backup is None:
            continue
        try:
            backup.unlink(missing_ok=True)
        except OSError as error:
            # The backup holds the previous results, so the user should know about it.
            print(
                f"warning: could not delete the previous results kept as {backup}: "
                f"{error.strerror or error}",
                file=sys.stderr,
            )
    return json_path, png_path


def _check_replaceable(target: Path) -> None:
    """Refuse an existing output path that is not a file, or that cannot be written."""
    if not os.path.lexists(target):
        return
    if not target.is_file():  # a folder, a broken link or another special file
        raise OSError(f"{target} already exists and is not a file")
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, "the existing file is read-only", str(target))


def _write_temporary(target: Path, data: bytes) -> Path:
    """Write the data to a new file, with a name starting with a dot, beside the target."""
    path = _unused_name(target, ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    # Mode 0o666 lets the user's umask set the permissions, as for any new file.
    descriptor = os.open(path, flags, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())  # the data is on disk before any renaming
        if os.name == "posix" and os.path.lexists(target):
            # Keep the permissions of the file being replaced. Some file systems
            # do not support this, which is not a reason to fail.
            with contextlib.suppress(OSError):
                os.chmod(path, stat.S_IMODE(target.stat().st_mode))
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        raise
    return path


def _backup_name(target: Path) -> Path:
    """A new name, starting with a dot, for keeping the previous file."""
    return _unused_name(target, ".old")


def _unused_name(target: Path, suffix: str) -> Path:
    # A short random part keeps the name close to the target's length.
    while True:
        path = target.with_name(f".{target.stem}-{secrets.token_hex(4)}{suffix}")
        if not os.path.lexists(path):
            return path


def _restore(started: dict[Path, Path | None]) -> list[tuple[Path, Path]]:
    """Put the previous files back. Returns (backup, target) pairs that were not restored."""
    kept: list[tuple[Path, Path]] = []
    for target, backup in started.items():
        try:
            if backup is None:
                # There was no previous file, so any file here now is from this run.
                target.unlink(missing_ok=True)
            elif os.path.lexists(backup):  # otherwise, the previous file was never moved
                os.replace(backup, target)
        except OSError:
            if backup is not None:
                kept.append((backup, target))
    return kept


def _not_restored_message(error: BaseException, kept: list[tuple[Path, Path]]) -> str:
    reason = getattr(error, "strerror", None) or str(error) or type(error).__name__
    places = "; ".join(f"the previous {target.name} is now {backup}" for backup, target in kept)
    current = ", ".join(target.name for _, target in kept)
    return (
        f"{reason}. Some previous results could not be put back: {places}. "
        f"Any file now named {current} is from this run."
    )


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
