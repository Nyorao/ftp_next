"""Train A, KV-pos, NB-pos or JOINT-pos from a schema-3 YAML (python scripts/train.py --config <yaml>).

Implementation: levelkey/cli/train.py (also runnable as python -m levelkey.cli.train).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelkey.cli.train import main  # noqa: E402

if __name__ == "__main__":
    main()
