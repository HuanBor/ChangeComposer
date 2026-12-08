#!/usr/bin/env python3
"""Run ChangeComposer directly from a checkout, without an editable install."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from changecomposer.cli import main

if __name__ == "__main__":
    main()
