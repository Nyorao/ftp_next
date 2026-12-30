"""B1 arms on top of the finished long study: ruler-rectified pseudo labels.

    python scripts/run_pseudo_ruler.py --study outputs/jointpos_mt_long_200e_seed42 --budget 10 --arm A
    python scripts/run_pseudo_ruler.py --study outputs/jointpos_mt_long_200e_seed42 --budget 10 --arm JOINT-pos

Each arm copies the protocol of <study>/pct<budget>/configs/<arm>.json (same
seed, data budget, steps and schedule) and only adds pseudo_ruler, with the
ruler parsed from that budget's frozen A (pct<budget>/A/last.pt) through its
cache (pct<budget>/cache). The run goes to pct<budget>/<arm>-B1[-vol][-s<sigma>],
next to the arm it is compared with, so scripts/score.py pairs them:

    python scripts/score.py --output-dir <study> --runs pct10/A pct10/A-B1

Rerun the same command to resume from last.pt or to print the comparison of a
finished run. Log: pct<budget>/logs/<run>.log.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from levelkey.utils import read_json  # noqa: E402
from scripts._study import (  # noqa: E402
    check_pair, log_difference, prepare_config, train, verify_cache, write_comparison,
)


def run_name(arm, ruler, sigma):
    name = f"{arm}-B1" + ("" if ruler == "anchor" else "-vol")
    return name + ("" if sigma == 8.0 else f"-s{sigma:g}")


def prepare(args):
    directory = args.study.resolve() / f"pct{args.budget}"
    teacher, cache = directory / "A/last.pt", directory / "cache"
    status = read_json(directory / "A/result.json")
    if status["status"] != "completed":
        raise ValueError(f"Frozen A at {teacher.parent} is not completed")
    digest = verify_cache(teacher, cache)["teacher_sha256"]
    base = load_config(directory / "configs" / f"{args.arm}.json")
    if base.pseudo_ruler != "none":
        raise ValueError("The base protocol already uses a pseudo-label ruler")
    name = run_name(args.arm, args.ruler, args.sigma)
    cfg = replace(base, output_dir=str(directory / name), pseudo_ruler=args.ruler,
                  pseudo_ruler_teacher=str(teacher), pseudo_ruler_teacher_sha256=digest,
                  pseudo_ruler_cache=str(cache), pseudo_ruler_sigma=args.sigma).validate()
    return directory, base, cfg, prepare_config(directory, cfg)


def compare(directory, base, cfg):
    check_pair(base, cfg)
    rows = {}
    for label, run_cfg in (("base", base), ("B1", cfg)):
        run = Path(run_cfg.output_dir)
        log = read_json(run / f"valid_step_{run_cfg.max_steps}.json")["teacher1"]
        overall = log["overall"]
        rows[label] = dict(run=str(run.relative_to(directory.parent)), step=run_cfg.max_steps,
                           dice=overall["dice"], dice_union_present=overall.get("dice_union_present"),
                           upsample=log.get("upsample", "nearest"))
    split = read_json(Path(cfg.output_dir) / "split.json")["pseudo_ruler"]
    used = [case for case, row in split["cases"].items() if row["used"]]
    rows["rulers"] = dict(cases_with_unlabeled_slices=split["cases_with_unlabeled_slices"],
                          cases_with_ruler=len(used))
    first, second = rows["base"], rows["B1"]
    rows["difference_pp"] = {key: log_difference(first, second, key) for key in ("dice", "dice_union_present")}
    write_comparison(directory, base, cfg, rows, first, second)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="finished long-study directory")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arm", choices=("A", "JOINT-pos"), required=True)
    parser.add_argument("--ruler", choices=("anchor", "volume"), default="anchor")
    parser.add_argument("--sigma", type=float, default=8.0,
                        help="rows on the 224 grid; pick it from the B1 precheck of anchor_diagnostics z4")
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
