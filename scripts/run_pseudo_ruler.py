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
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from levelkey.utils import file_hash, write_json  # noqa: E402


def read(path):
    return json.loads(Path(path).read_text())


def run_name(arm, ruler, sigma):
    name = f"{arm}-B1" + ("" if ruler == "anchor" else "-vol")
    return name + ("" if sigma == 8.0 else f"-s{sigma:g}")


def prepare(args):
    directory = args.study.resolve() / f"pct{args.budget}"
    teacher, cache = directory / "A/last.pt", directory / "cache"
    status = read(directory / "A/result.json")
    if status["status"] != "completed":
        raise ValueError(f"Frozen A at {teacher.parent} is not completed")
    digest = file_hash(teacher)
    receipt = read(cache / "receipt.json")
    if receipt["teacher_sha256"] != digest:
        raise ValueError(f"{cache} was not built from {teacher}")
    base = load_config(directory / "configs" / f"{args.arm}.json")
    if base.pseudo_ruler != "none":
        raise ValueError("The base protocol already uses a pseudo-label ruler")
    name = run_name(args.arm, args.ruler, args.sigma)
    cfg = replace(base, output_dir=str(directory / name), pseudo_ruler=args.ruler,
                  pseudo_ruler_teacher=str(teacher), pseudo_ruler_teacher_sha256=digest,
                  pseudo_ruler_cache=str(cache), pseudo_ruler_sigma=args.sigma).validate()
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


def compare(directory, base, cfg):
    rows = {}
    for label, run_cfg in (("base", base), ("B1", cfg)):
        run = Path(run_cfg.output_dir)
        result = read(run / "result.json")
        if result["status"] != "completed" or result["step"] != run_cfg.max_steps:
            raise ValueError(f"Incomplete run at {run}")
        log = read(run / f"valid_step_{run_cfg.max_steps}.json")["teacher1"]
        overall = log["overall"]
        rows[label] = dict(run=str(run.relative_to(directory.parent)), step=result["step"],
                           dice=overall["dice"], dice_union_present=overall.get("dice_union_present"),
                           upsample=log.get("upsample", "nearest"))
    split = read(Path(cfg.output_dir) / "split.json")["pseudo_ruler"]
    used = [case for case, row in split["cases"].items() if row["used"]]
    rows["rulers"] = dict(cases_with_unlabeled_slices=split["cases_with_unlabeled_slices"],
                          cases_with_ruler=len(used))
    rows["difference_pp"] = {key: None if rows["B1"][key] is None or rows["base"][key] is None
                             else 100 * (rows["B1"][key] - rows["base"][key])
                             for key in ("dice", "dice_union_present")}
    if rows["base"]["upsample"] != rows["B1"]["upsample"]:
        rows["warning"] = "validation upsample differs between the compared runs (training before/after 2026-12-11); compare them with scripts/score.py, not these log numbers"
    write_json(Path(cfg.output_dir) / "comparison.json", rows)
    print(json.dumps(rows, indent=2), flush=True)
    print("last.pt on valid, single seed. Full metrics and the paired CI:\n"
          f"  python scripts/score.py --output-dir {directory.parent} --runs "
          f"{directory.name}/{Path(base.output_dir).name} {directory.name}/{Path(cfg.output_dir).name}", flush=True)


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
