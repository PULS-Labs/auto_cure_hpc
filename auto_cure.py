#!/usr/bin/env python3
"""Top-level CLI entry point for auto_cure_hpc (matches manuscript reference auto_cure.py)."""

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from auto_cure_hpc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
