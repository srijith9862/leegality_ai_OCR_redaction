"""Replace a group of files together: all of them are saved, or none are changed.

Used by the CLI, which must never leave a JSON file and a redacted image from
different runs, or a previous result partly written.
"""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
import sys
from pathlib import Path


def replace_files(contents: dict[Path, bytes]) -> None:
    """Write every file, or leave any existing files unchanged.

    Existing files must be files that can be written. Anything else, such as a
    folder or a read-only file, is refused before any change is made.

    Every file is written to a temporary file first. Existing files are renamed to
    a backup name, not copied, before they are replaced. If anything fails or is
    interrupted (for example, because a file is open in another program), the old
    files are renamed back, so the files never come from different runs. If a
    backup cannot be put back, the error message says where each file is.
    """
    for target in contents:
        _check_replaceable(target)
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
