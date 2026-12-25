"""Train the arms of one label budget one after another on one GPU, then resume or skip on rerun.

    python scripts/run_study.py --output-dir outputs/levelfield_s42 --budget 10
    python scripts/run_study.py --output-dir outputs/levelfield_s42 --budget 10 --arms LevelField LevelField-nofield MT

Runs land in <output-dir>/pct<budget>/<arm>. Every arm uses the whole-case split
<spider>/splits/pct<budget>.json, 200 epochs and a validation every 5 epochs, i.e. the
protocol of the LevelKey long study, so its MT and JOINT-pos-TA scores can be paired with
these runs (scripts/score.py --baselines). Rerun the same command to continue.
"""
import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelfield.config import load_config  # noqa: E402
from levelfield.data.dataset import build_training_data  # noqa: E402
from levelfield.utils import read_json, write_json  # noqa: E402

ARMS = {"LevelField": "levelfield", "LevelField-nofield": "levelfield_nofield", "MT": "mt"}
EPOCHS, VALIDATE_EVERY = 200, 5


def prepare(output, budget, arm, seed):
    base = load_config(ROOT / "configs" / f"{ARMS[arm]}.yaml")
    inventory = read_json(Path(base.root_path).parent / "splits" / f"pct{budget}.json")
    directory = output / f"pct{budget}"
    cfg = replace(base, seed=seed, output_dir=str(directory / arm), labeled_cases=tuple(inventory["labeled_cases"]),
                  labelnum=len(inventory["labeled_files"]))
    _, sampler, split = build_training_data(cfg)
    for key in ("labeled_files", "unlabeled_files", "validation_cases"):
        if inventory[key] != split[key]:
            raise ValueError(f"{key} differ from splits/pct{budget}.json")
    epoch = len(sampler)
    cfg = replace(cfg, max_steps=EPOCHS * epoch, eval_every=VALIDATE_EVERY * epoch,
                  checkpoint_every=20 * epoch).validate()
    path = directory / "configs" / f"{arm}.json"
    values = cfg.to_dict()
    if path.exists() and read_json(path) != values:
        raise ValueError(f"{path} holds a different protocol; use a new --output-dir")
    write_json(path, values)
    print(f"{arm}: {len(cfg.labeled_cases)} labelled cases, {cfg.labelnum} slices, "
          f"{epoch} steps/epoch, {cfg.max_steps} steps", flush=True)
    return cfg, path


def train(cfg, config, device):
    run = Path(cfg.output_dir)
    result = run / "result.json"
    if not result.exists() or read_json(result)["status"] != "completed":
        if run.exists() and any(run.iterdir()) and not (run / "last.pt").exists():
            # Stopped before the first checkpoint: nothing to resume, keep the traces and restart.
            run.rename(run.with_name(f"{run.name}.aborted_{int(time.time())}"))
        source = ["--resume", run / "last.pt"] if (run / "last.pt").exists() else ["--config", config]
        log = run.parent / "logs" / f"{run.name}.log"
        log.parent.mkdir(exist_ok=True)
        print(f"Training {run.name}, log {log}", flush=True)
        with log.open("a") as stream:
            subprocess.run([sys.executable, "-u", ROOT / "scripts/train.py", *source, "--device", device],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    final = read_json(result)["final_validation"]
    return {name: block["overall"]["dice"] for name, block in final.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), default=10)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["LevelField", "LevelField-nofield"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true", help="check the data and write the configs")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [prepare(output, args.budget, arm, args.seed) for arm in args.arms]
        if args.prepare_only:
            return
        summary = {}
        for cfg, config in jobs:
            summary[Path(cfg.output_dir).name] = train(cfg, config, args.device)
            write_json(output / f"summary_pct{args.budget}.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
