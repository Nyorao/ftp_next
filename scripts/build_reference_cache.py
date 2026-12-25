"""Build or verify the frozen-A probability cache of a reference config.

Implementation: levelkey/cli/build_cache.py (also runnable as python -m levelkey.cli.build_cache).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelkey.cli.build_cache import main  # noqa: E402

if __name__ == "__main__":
    main()
