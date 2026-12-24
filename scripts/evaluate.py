"""Dice/IoU of one checkpoint on complete native volumes, exactly as training validation.

Implementation: levelfield/cli/evaluate.py (also runnable as python -m levelfield.cli.evaluate).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelfield.cli.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
