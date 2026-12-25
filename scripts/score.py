"""Score all finished runs of a study: Dice, IoU, HD95, ASSD, detection, numbering, paired arms.

Implementation: levelfield/cli/score.py (also runnable as python -m levelfield.cli.score).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelfield.cli.score import main  # noqa: E402

if __name__ == "__main__":
    main()
