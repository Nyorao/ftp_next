"""Train one row/column supervision arm on top of a finished long study and score it on valid.

    python scripts/run_row_column_loss.py --study <study> --arm RC

RC  the reference branches learn the row means of the E3 labels, the CRF learns the
    deviations from them (levelkey/training/row_column.py, mode split)
DS  control: same heads, weight and labels, but no division (mode joint)

Copies <study>/pct<budget>/configs/JOINT-pos-TA.json and changes only the two
row_column options, so RC - DS measures the division itself and DS - JOINT-pos-TA
plain deep supervision. Runs go to pct<budget>/JOINT-pos-TA-RC and -DS. Rerun the
same command to resume from last.pt, or to score a finished run against the
finished ones among JOINT-pos-TA, RC and DS. Log: pct<budget>/logs/<run>.log.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from levelkey.config import load_config  # noqa: E402
from levelkey.utils import file_hash, read_json, write_json  # noqa: E402
from scripts.run_column_attention import completed  # noqa: E402
from scripts.run_pseudo_anchor import train  # noqa: E402

BASE = "JOINT-pos-TA"
MODES = {"RC": "split", "DS": "joint"}
WEIGHT = 0.1


def prepare(study, budget, arm, weight=WEIGHT):
    directory = study.resolve() / f"pct{budget}"
    configs = directory / "configs"
    base = load_config(configs / f"{BASE}.json")
    if base.reference_sampling != "random" or base.pseudo_ruler != "none" or base.row_column_weight:
        raise ValueError("The base protocol is not the LevelKey main arm JOINT-pos-TA")
    if weight <= 0:
        raise ValueError("RC and DS need a positive weight")
    if read_json(Path(base.reference_cache) / "receipt.json")["teacher_sha256"] != file_hash(base.reference_teacher):
        raise ValueError(f"{base.reference_cache} was not built from {base.reference_teacher}")
    for other in MODES:
        path = configs / f"{BASE}-{other}.json"
        if path.exists() and read_json(path)["row_column_weight"] != weight:
            raise ValueError("RC and DS must share one weight")
    cfg = replace(base, output_dir=str(directory / f"{BASE}-{arm}"), row_column_weight=weight,
                  row_column_mode=MODES[arm]).validate()
    config = configs / f"{BASE}-{arm}.json"
    if config.exists() and read_json(config) != cfg.to_dict():
        raise ValueError(f"Existing protocol differs at {config}")
    write_json(config, cfg.to_dict())
    return directory, cfg, config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="long study with a finished JOINT-pos-TA")
    parser.add_argument("--budget", type=int, choices=(10, 20), default=10)
    parser.add_argument("--arm", choices=MODES, required=True)
    parser.add_argument("--weight", type=float, default=WEIGHT, help=f"shared by RC and DS, default {WEIGHT}")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true", help="write the config and stop")
    args = parser.parse_args()
    directory, cfg, config = prepare(args.study, args.budget, args.arm, args.weight)
    print(args.arm, "configuration", config, flush=True)
    if args.prepare_only:
        return
    train(directory, cfg, config, args.device)
    done = [name for name in (BASE, *(f"{BASE}-{arm}" for arm in MODES)) if completed(directory / name, cfg.max_steps)]
    subprocess.run([sys.executable, "-u", "scripts/score.py", "--output-dir", str(directory.parent),
                    "--checkpoint", "last", "--network", "teacher1", "--device", args.device,
                    "--geometry-manifest", cfg.context_geometry_manifest,
                    "--runs", *(f"{directory.name}/{name}" for name in done)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
