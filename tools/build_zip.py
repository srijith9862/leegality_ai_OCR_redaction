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
import json
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
TOP_FOLDER = "textrecognizer-submission"
OUTPUT = ROOT / "dist" / f"{TOP_FOLDER}.zip"

# These are not in Git because they are large and can be created again.
EXTRA_FILES = ("models/detector.onnx", "models/recogniser.onnx", "checkpoints/C.pt")
SKIPPED = {".gitignore", ".gitattributes"}  # only needed for Git
EXECUTABLE = {"textrecognizer"}
REQUIRED = {
    "README.md",
    "requirements.txt",
    "requirements-inference.txt",
    "textrecognizer",
    "textrecognizer.cmd",
    "models/config.json",
    "samples/invoice.png",
    "licenses/docTR-LICENSE.txt",
    *EXTRA_FILES,
}
BLOCKED_PARTS = {".git", ".venv", "__pycache__", "data", "outputs", "dist", ".claude"}
BLOCKED_SUFFIXES = {".pdf", ".parquet", ".zip", ".env", ".log", ".pyc", ".npz"}
BINARY_SUFFIXES = {".onnx", ".pt", ".png"}
PRIVATE_PATTERNS = {
    "a Windows user folder": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+\w", re.IGNORECASE),
    "a Unix home folder": re.compile(r"/(?:home|Users)/[A-Za-z]\w*/"),
    "an email address": re.compile(
        r"\b[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
    ),
    "a private key": re.compile("-----BEGIN [A-Z ]*" + "PRIVATE KEY-----"),
    "an access token": re.compile(r"\b(?:hf_|ghp_|github_pat_|sk-|AKIA)[A-Za-z0-9_-]{16,}"),
}
# Made-up addresses used in documentation are safe.
ALLOWED_EMAIL_DOMAINS = ("@example.com", "@example.org")


def git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def collect_files() -> list[str]:
    if git("status", "--porcelain").strip():
        raise SystemExit("commit your changes before building the ZIP")
    tracked = set(git("ls-files", "-z").split("\0")) - {""} - SKIPPED
    files = sorted(tracked | set(EXTRA_FILES))

    missing = sorted(name for name in REQUIRED | set(files) if not (ROOT / name).is_file())
    missing += sorted(REQUIRED - set(files))
    if missing:
        raise SystemExit(f"required files are missing: {missing}")
    blocked = [
        name
        for name in files
        # training/data contains code. Only a top-level data folder is blocked.
        if (set(PurePosixPath(name).parts) - {"data"}) & BLOCKED_PARTS
        or PurePosixPath(name).parts[0] == "data"
        or PurePosixPath(name).suffix.lower() in BLOCKED_SUFFIXES
        or PurePosixPath(name).name.upper() == "PLAN.MD"
    ]
    if blocked:
        raise SystemExit(f"private or unwanted files would be included: {blocked}")
    return files


def check_models() -> None:
    config = json.loads((ROOT / "models/config.json").read_text(encoding="utf-8"))
    for part in ("detector", "recogniser"):
        path = ROOT / "models" / config[part]["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[part]["sha256"]:
            raise SystemExit(f"{path.name} does not match its checksum in config.json")


def find_private_content(name: str, content: bytes, terms: list[str]) -> list[str]:
    problems = []
    # Model files can contain paths saved during export, so check every file for these.
    lowered = content.lower()
    for term in terms:
        if term.lower().encode() in lowered or term.lower().encode("utf-16-le") in lowered:
            problems.append("a private term given for this build")
    if PurePosixPath(name).suffix.lower() in BINARY_SUFFIXES:
        if b"\\users\\" in lowered or b"/users/" in lowered or b"/home/" in lowered:
            problems.append("a user folder inside a binary file")
        return problems
    text = content.decode("utf-8")
    for description, pattern in PRIVATE_PATTERNS.items():
        for match in pattern.finditer(text):
            if description == "an email address" and match.group().lower().endswith(
                ALLOWED_EMAIL_DOMAINS
            ):
                continue
            problems.append(description)
            break
    return problems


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
        if name in EXECUTABLE:
            # Windows line endings would stop this script from running on Linux or macOS.
            content = content.replace(b"\r\n", b"\n")
        contents[name] = content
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
