"""Train one arm (python scripts/train.py --config <yaml>).

Implementation: levelfield/cli/train.py (also runnable as python -m levelfield.cli.train).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelfield.cli.train import main  # noqa: E402

if __name__ == "__main__":
    main()
