"""F1 arm on top of a finished long study: JOINT-pos with tissue-anchored pseudo labels.

    python scripts/run_pseudo_anchor.py --study outputs/<study> --budget 10

Copies the protocol of <study>/pct<budget>/configs/JOINT-pos.json (same seed,
data split, frozen A and its cache, steps and schedule) and only switches on
pseudo_anchor=tissue: an unlabeled pixel's pseudo label enters the loss only
where its tissue (background / vertebra / canal / disc) equals the frozen A's
on the same slice. --checkpoint-every N additionally keeps step_<N*k>.pt for
tools/jointpos_stability.py probe (does not change training). The run goes to
pct<budget>/JOINT-pos-TA, next to JOINT-pos, so scripts/score.py pairs them:

    python scripts/score.py --output-dir <study> --runs pct10/JOINT-pos pct10/JOINT-pos-TA
    python tools/jointpos_stability.py history --run-dir <study>/pct10/JOINT-pos \\
        --run-dir <study>/pct10/JOINT-pos-TA --output-dir outputs/jointpos_stability_ta

Rerun the same command to resume from last.pt or to print the comparison of a
finished run. Log: pct<budget>/logs/JOINT-pos-TA.log.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from levelkey.utils import file_hash, write_json  # noqa: E402

WATCH = {1: "L5", 10: "canal", 9: "T9"}


def read(path):
    return json.loads(Path(path).read_text())


def prepare(args):
    directory = args.study.resolve() / f"pct{args.budget}"
    base = load_config(directory / "configs" / "JOINT-pos.json")
    if base.pseudo_anchor != "none" or base.pseudo_ruler != "none":
        raise ValueError("The base protocol already changes its pseudo labels")
    receipt = read(Path(base.reference_cache) / "receipt.json")
    if receipt["teacher_sha256"] != file_hash(base.reference_teacher):
        raise ValueError(f"{base.reference_cache} was not built from {base.reference_teacher}")
    every = base.checkpoint_every if args.checkpoint_every is None else args.checkpoint_every
    name = "JOINT-pos-TA"
    cfg = replace(base, output_dir=str(directory / name), pseudo_anchor="tissue",
                  checkpoint_every=every).validate()
    config = directory / "configs" / f"{name}.json"
    if config.exists() and read(config) != cfg.to_dict():
        raise ValueError(f"Existing protocol differs at {config}")
    write_json(config, cfg.to_dict())
    return directory, base, cfg, config


def train(directory, cfg, config, device):
    run = Path(cfg.output_dir)
    result = run / "result.json"
    if result.exists() and read(result)["status"] == "completed":
        return
    checkpoint = run / "last.pt"
    command = ["--resume", str(checkpoint)] if checkpoint.exists() else ["--config", str(config)]
    (directory / "logs").mkdir(exist_ok=True)
    log = directory / "logs" / f"{run.name}.log"
    print(f"Training {run} ({cfg.max_steps} steps), log {log}", flush=True)
    started = time.monotonic()
    with log.open("a") as stream:
        process = subprocess.run([sys.executable, "-u", "scripts/train.py", *command, "--device", device],
                                 cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    with (directory / "timings.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=run.name, seconds=time.monotonic() - started,
                              returncode=process.returncode)), file=stream)
    process.check_returncode()


def summary(run_cfg):
    """best (valid-selected, optimistic), last and the drop, from the training valid jsons."""
    run = Path(run_cfg.output_dir)
    result = read(run / "result.json")
    if result["status"] != "completed" or result["step"] != run_cfg.max_steps:
        raise ValueError(f"Incomplete run at {run}")
    rows, used = {}, set()
    for path in run.glob("valid_step_*.json"):
        block = read(path)["teacher1"]
        used.add(block.get("upsample", "nearest"))
        per_class = {row["class_id"]: row["dice"] for row in block["per_class"]}
        rows[int(path.stem.rsplit("_", 1)[1])] = dict(dice=block["overall"]["dice"],
                                                       **{name: per_class.get(c) for c, name in WATCH.items()})
    best = max(rows, key=lambda step: rows[step]["dice"])
    last = rows[run_cfg.max_steps]
    return dict(run=run.name, upsample="/".join(sorted(used)),
                best_step=best, best_dice=rows[best]["dice"], last_dice=last["dice"],
                best_minus_last_pp=100 * (rows[best]["dice"] - last["dice"]),
                last_per_class={name: last[name] for name in WATCH.values()})


def compare(directory, base, cfg):
    rows = dict(base=summary(base), TA=summary(cfg))
    rows["last_difference_pp"] = 100 * (rows["TA"]["last_dice"] - rows["base"]["last_dice"])
    rows["note"] = "valid, teacher1, single seed; best is valid-selected (optimistic), judge by last and the drop"
    if rows["base"]["upsample"] != rows["TA"]["upsample"]:
        rows["warning"] = "validation upsample differs between the compared runs (training before/after 2026-12-11); compare them with scripts/score.py, not these log numbers"
    write_json(Path(cfg.output_dir) / "comparison.json", rows)
    print(json.dumps(rows, indent=2), flush=True)
    print("Full metrics and the paired CI:\n"
          f"  python scripts/score.py --output-dir {directory.parent} --runs "
          f"{directory.name}/{Path(base.output_dir).name} {directory.name}/{Path(cfg.output_dir).name}", flush=True)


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
