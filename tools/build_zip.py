"""Build the submission ZIP from committed files plus the required model files.

Only files in Git, the ONNX models and the selected checkpoint can be added. The build
stops if there are uncommitted changes, if a model does not match its checksum, or if it
finds something that looks private.

Run from the project root:
    python tools/build_zip.py
    python tools/build_zip.py --private-term "name@example.com"
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
TOP_FOLDER = "textrecognizer-submission"
OUTPUT = ROOT / "dist" / f"{TOP_FOLDER}.zip"

# These are not in Git because they are large and can be created again.
EXTRA_FILES = (
    "models/detector.onnx",
    "models/recogniser.onnx",
    "checkpoints/C.pt",
    "models/iiit5k_recogniser/recogniser.onnx",
    "models/iiit5k_both/detector.onnx",
)
# One folder for each mode (see src/textrecognizer/modes.py), each with a config.json.
MODE_FOLDERS = ("models", "models/iiit5k_recogniser", "models/iiit5k_both")
SKIPPED = {".gitignore", ".gitattributes"}  # only needed for Git
SKIPPED_FOLDERS = (".github/",)  # CI settings, only used on GitHub
EXECUTABLE = {"textrecognizer"}
REQUIRED = {
    "README.md",
    "requirements.txt",
    "requirements-inference.txt",
    "textrecognizer",
    "textrecognizer.cmd",
    *(f"{folder}/config.json" for folder in MODE_FOLDERS),
    "samples/invoice.png",
    "licenses/docTR-LICENSE.txt",
    *EXTRA_FILES,
}
BLOCKED_PARTS = {".git", ".venv", "__pycache__", "data", "outputs", "dist", ".claude"}
BLOCKED_SUFFIXES = {".pdf", ".parquet", ".zip", ".env", ".log", ".pyc", ".npz", ".pem", ".key"}
BLOCKED_NAMES = {"plan.md", ".pypirc", ".netrc", ".npmrc", "id_rsa", "id_ed25519"}
BINARY_SUFFIXES = {".onnx", ".pt", ".png"}
PRIVATE_PATTERNS = {
    "a Windows user folder": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+\w", re.IGNORECASE),
    "a Unix home folder": re.compile(r"/(?:home|Users)/[A-Za-z]\w*/"),
    "an email address": re.compile(r"\b[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    "a private key": re.compile("-----BEGIN [A-Z ]*" + "PRIVATE KEY-----"),
    "an access token": re.compile(r"\b(?:hf_|ghp_|github_pat_|sk-|AKIA)[A-Za-z0-9_-]{16,}"),
}
# Made-up addresses used in documentation are safe.
ALLOWED_EMAIL_DOMAINS = ("@example.com", "@example.org")


def git(*arguments: str) -> str:
    try:
        return subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except FileNotFoundError:
        raise SystemExit("Git is needed to build the ZIP, but it was not found") from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"git {' '.join(arguments)} failed: {error.stderr.strip()}") from None


def is_blocked(name: str) -> bool:
    """Files that must never be in the ZIP, even if they are in Git."""
    path = PurePosixPath(name)
    return bool(
        # training/data contains code. Only a top-level data folder is blocked.
        (set(path.parts) - {"data"}) & BLOCKED_PARTS
        or path.parts[0] == "data"
        or path.suffix.lower() in BLOCKED_SUFFIXES
        # Names such as .env have no suffix, so they are checked by name.
        or path.name.lower() in BLOCKED_NAMES
        or path.name.lower().startswith(".env")
    )


def collect_files() -> list[str]:
    if git("status", "--porcelain").strip():
        raise SystemExit("commit your changes before building the ZIP")
    tracked = set(git("ls-files", "-z").split("\0")) - {""} - SKIPPED
    tracked = {name for name in tracked if not name.startswith(SKIPPED_FOLDERS)}
    files = sorted(tracked | set(EXTRA_FILES))

    missing = sorted(name for name in REQUIRED | set(files) if not (ROOT / name).is_file())
    missing += sorted(REQUIRED - set(files))
    if missing:
        raise SystemExit(f"required files are missing: {missing}")
    blocked = [name for name in files if is_blocked(name)]
    if blocked:
        raise SystemExit(f"private or unwanted files would be included: {blocked}")
    return files


def check_models() -> None:
    """Check every mode's models, and the selected checkpoint, against config.json."""
    expected: dict[Path, str] = {}
    for folder in MODE_FOLDERS:
        config = json.loads((ROOT / folder / "config.json").read_text(encoding="utf-8"))
        for part in ("detector", "recogniser"):
            path = (ROOT / folder / config[part]["file"]).resolve()
            name = path.relative_to(ROOT.resolve()).as_posix()
            if name not in EXTRA_FILES:
                raise SystemExit(f"{folder}/config.json uses {name}, which is not included")
            expected[path] = config[part]["sha256"]
    config = json.loads((ROOT / "models/config.json").read_text(encoding="utf-8"))
    checkpoint = ROOT / "checkpoints" / config["recogniser"]["weights"]
    if checkpoint.relative_to(ROOT).as_posix() not in EXTRA_FILES:
        raise SystemExit(f"the included recogniser was not exported from {EXTRA_FILES[2]}")
    expected[checkpoint] = config["recogniser"]["weights_sha256"]
    for path, checksum in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise SystemExit(f"{path.name} does not match its checksum in config.json")


def expanded_parts(name: str, content: bytes) -> list[bytes]:
    """Compressed data inside a file, so that it can be searched too.

    PNG text chunks (zTXt, iTXt) and the entries of PyTorch checkpoints (ZIP files)
    are compressed, so a plain search would not find text inside them.
    """
    suffix = PurePosixPath(name).suffix.lower()
    parts: list[bytes] = []
    if suffix == ".png":
        position = 8
        while position + 8 <= len(content):
            length = int.from_bytes(content[position : position + 4], "big")
            kind = content[position + 4 : position + 8]
            data = content[position + 8 : position + 8 + length]
            position += 12 + length
            if kind == b"zTXt":
                keyword, _, rest = data.partition(b"\0")
                parts.append(keyword + b" " + zlib.decompress(rest[1:]))
            elif kind == b"iTXt":
                keyword, _, rest = data.partition(b"\0")
                compressed = rest[:1] == b"\1"
                text = rest[2:].split(b"\0", 2)[-1]  # after language and translated keyword
                parts.append(keyword + b" " + (zlib.decompress(text) if compressed else text))
    elif suffix == ".pt" and zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            parts += [archive.read(entry) for entry in archive.namelist()]
            parts.append("\n".join(archive.namelist()).encode())
    return parts


def find_private_content(name: str, content: bytes, terms: list[str]) -> list[str]:
    problems = []
    blobs = [content, *expanded_parts(name, content)]
    # Model files can contain paths saved during export, so check every file for these.
    lowered = b"\n".join(blob.lower() for blob in blobs)
    for term in terms:
        if term.lower().encode() in lowered or term.lower().encode("utf-16-le") in lowered:
            problems.append("a private term given for this build")
    if PurePosixPath(name).suffix.lower() in BINARY_SUFFIXES:
        if b"\\users\\" in lowered or b"/users/" in lowered or b"/home/" in lowered:
            problems.append("a user folder inside a binary file")
        return problems
    # Replace bytes that are not UTF-8, so that an unusual file is still searched.
    text = content.decode("utf-8", errors="replace")
    for description, pattern in PRIVATE_PATTERNS.items():
        for match in pattern.finditer(text):
            if description == "an email address" and match.group().lower().endswith(
                ALLOWED_EMAIL_DOMAINS
            ):
                continue
            problems.append(description)
            break
    return problems


def normalise_line_endings(name: str, content: bytes) -> bytes:
    """Use the line endings each launcher needs, whatever the working copy has."""
    unix = content.replace(b"\r\n", b"\n")
    if name in EXECUTABLE:
        # Windows line endings would stop this script from running on Linux or macOS.
        return unix
    if PurePosixPath(name).suffix.lower() == ".cmd":
        # Batch files can misbehave with Unix line endings.
        return unix.replace(b"\n", b"\r\n")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--private-term",
        action="append",
        default=[],
        help="stop if any file contains this text (can be used more than once)",
    )
    args = parser.parse_args()

    files = collect_files()
    check_models()
    contents: dict[str, bytes] = {}
    problems: list[str] = []
    for name in files:
        content = (ROOT / name).read_bytes()
        problems += [f"{name}: {p}" for p in find_private_content(name, content, args.private_term)]
        contents[name] = normalise_line_endings(name, content)
    if problems:
        raise SystemExit("possible private information found:\n  " + "\n  ".join(problems))

    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in contents.items():
            info = zipfile.ZipInfo(f"{TOP_FOLDER}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix, so the permissions below are kept
            mode = 0o755 if name in EXECUTABLE else 0o644
            info.external_attr = (0o100000 | mode) << 16
            archive.writestr(info, content)
    with zipfile.ZipFile(OUTPUT) as archive:
        if damaged := archive.testzip():
            raise SystemExit(f"the ZIP has a damaged file: {damaged}")

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"{OUTPUT.relative_to(ROOT)}: {len(files)} files, {OUTPUT.stat().st_size / 1e6:.1f} MB")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
