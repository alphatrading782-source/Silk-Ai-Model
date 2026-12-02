"""Entry point for `python -m silk`."""

import sys

from silk.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
