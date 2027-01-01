"""F1 arm on top of a finished long study: JOINT-pos with tissue-anchored pseudo labels.

    python scripts/run_pseudo_anchor.py --study outputs/<study> --budget 10

Copies the protocol of <study>/pct<budget>/configs/JOINT-pos.json (same seed,
data split, frozen A and its cache, steps and schedule) and only switches on
pseudo_anchor=tissue: an unlabeled pixel's pseudo label enters the loss only
where its tissue (background / vertebra / canal / disc) equals the frozen A's
on the same slice. --checkpoint-every N additionally keeps step_<N*k>.pt for
trajectory analysis (does not change training). The run goes to
pct<budget>/JOINT-pos-TA, next to JOINT-pos, so scripts/score.py pairs them:

    python scripts/score.py --output-dir <study> --runs pct10/JOINT-pos pct10/JOINT-pos-TA
    python tools/case_trajectory.py --study <study> --pair JOINT-pos=JOINT-pos-TA --watch SPIDER_126:2,3

Rerun the same command to resume from last.pt or to print the comparison of a
finished run. Log: pct<budget>/logs/JOINT-pos-TA.log.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess  # Retain the in-process runner hook used by existing callers.
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from scripts._study import (  # noqa: E402
    check_pair, log_difference, prepare_config, summary, train, verify_cache, write_comparison,
)


def prepare(args):
    directory = args.study.resolve() / f"pct{args.budget}"
    base = load_config(directory / "configs" / "JOINT-pos.json")
    if base.pseudo_anchor != "none" or base.pseudo_ruler != "none":
        raise ValueError("The base protocol already changes its pseudo labels")
    verify_cache(base.reference_teacher, base.reference_cache)
    every = base.checkpoint_every if args.checkpoint_every is None else args.checkpoint_every
    name = "JOINT-pos-TA"
    cfg = replace(base, output_dir=str(directory / name), pseudo_anchor="tissue",
                  checkpoint_every=every).validate()
    return directory, base, cfg, prepare_config(directory, cfg)


def compare(directory, base, cfg):
    check_pair(base, cfg)
    first, second = summary(base), summary(cfg)
    rows = dict(base=first, TA=second, last_difference_pp=log_difference(first, second, "last_dice"),
                note="valid, teacher1, single seed. Best is valid-selected (optimistic).")
    write_comparison(directory, base, cfg, rows, first, second)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="long-study directory with a finished JOINT-pos")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="keep step_<k>.pt every k steps (pct10: 1720 = 20 epochs); default: as JOINT-pos")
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
