import sys

from .main import main

# The guard stops worker processes (--workers) from running the CLI again.
if __name__ == "__main__":
    sys.exit(main())
