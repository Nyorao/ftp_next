"""Segment a new 3D MHA/NIfTI volume with a trained checkpoint (no annotation is read).

Implementation: levelkey/cli/predict.py (also runnable as python -m levelkey.cli.predict).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelkey.cli.predict import main  # noqa: E402

if __name__ == "__main__":
    main()
