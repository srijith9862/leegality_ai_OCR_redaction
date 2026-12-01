"""Training, evaluation and export code. The engine never imports this package."""

import sys
from pathlib import Path

# Make the engine available without installing it first.
_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
