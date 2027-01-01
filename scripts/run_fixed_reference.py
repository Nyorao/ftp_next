"""Add K0 to a historical random-reference study. New LevelKey studies already use fixed references.

    python scripts/run_fixed_reference.py --study outputs/<study> --budget 10

Copies <study>/pct<budget>/configs/JOINT-pos-TA.json (same seed, split, frozen A,
cache, steps and schedule) and only sets reference_sampling=fixed: every
training sample reads the slice that inference uses (max frozen-A canal area,
select_reference), also when that slice is the target itself. Validation
already used that slice. The run goes to pct<budget>/JOINT-pos-TA-K0 next to
JOINT-pos-TA, so scripts/score.py pairs them:

    python scripts/score.py --output-dir <study> --runs pct10/JOINT-pos-TA pct10/JOINT-pos-TA-K0

K0 minus JOINT-pos-TA measures the change of reference selection alone.
The training log's reference_self_pairs counts samples whose
reference is the target. Rerun the same command to resume from last.pt or to
print the comparison of a finished run. Log: pct<budget>/logs/JOINT-pos-TA-K0.log.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from scripts._study import (  # noqa: E402
    check_pair, log_difference, prepare_config, summary, train, verify_cache, write_comparison,
)

NAME = "JOINT-pos-TA-K0"


def prepare(args):
    directory = args.study.resolve() / f"pct{args.budget}"
    base = load_config(directory / "configs" / "JOINT-pos-TA.json")
    if base.reference_sampling == "fixed":
        raise ValueError("JOINT-pos-TA already uses fixed references. K0 is only for a random main arm.")
    if (base.reference_sampling != "random" or base.reference_sources != "case_neighbors"
            or base.pseudo_anchor != "tissue" or base.pseudo_ruler != "none" or base.disc_alignment != "none"):
        raise ValueError("The base protocol is not the LevelKey main arm JOINT-pos-TA")
    verify_cache(base.reference_teacher, base.reference_cache)
    cfg = replace(base, output_dir=str(directory / NAME), reference_sampling="fixed").validate()
    return directory, base, cfg, prepare_config(directory, cfg)


def self_reference_fraction(run):
    """Share of training samples whose case reference is the target slice."""
    pairs = samples = 0
    with (Path(run) / "metrics.jsonl").open() as metrics:
        for line in metrics:
            row = json.loads(line)
            if row.get("kind") == "train" and "reference_self_pairs" in row:
                pairs += row["reference_self_pairs"]
                samples += len(row["reference_indices"])
    return pairs / samples if samples else None


def compare(directory, base, cfg):
    check_pair(base, cfg)
    first, second = summary(base), summary(cfg)
    rows = dict(random=first, fixed=second, last_difference_pp=log_difference(first, second, "last_dice"),
                self_reference_fraction=dict(random=self_reference_fraction(base.output_dir),
                                             fixed=self_reference_fraction(cfg.output_dir)),
                note="valid, teacher1, single seed. Training-log Dice. Use score.py on last.pt for comparison.")
    write_comparison(directory, base, cfg, rows, first, second)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="long-study directory with a finished JOINT-pos-TA")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true", help="write the config and stop")
    args = parser.parse_args()
    directory, base, cfg, config = prepare(args)
    print(f"Config {config}", flush=True)
    if args.prepare_only:
        return
    train(directory, cfg, config, args.device)
    compare(directory, base, cfg)


if __name__ == "__main__":
    main()
