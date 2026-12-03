"""Training, evaluation and export code. The engine never imports this package."""

import sys
from pathlib import Path

# The project folder. Scripts use paths below it, so they work from any current folder.
ROOT = Path(__file__).resolve().parents[1]

# Make the engine available without installing it first.
_SRC = str(ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
