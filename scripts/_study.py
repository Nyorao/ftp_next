"""Shared orchestration for the long study and its K0, F1 and B1 runs."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from levelkey.config import ExperimentConfig
from levelkey.data.provenance import SPLIT_FIELDS
from levelkey.utils import file_hash, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
DIVERGENT_RESIZE = ("Training validations use different upsampling methods. "
                    "Compare last.pt with scripts/score.py using offset_linear for both arms.")


def check_config(path, cfg):
    # Older runs omit disabled options such as pseudo_ruler. Compare the same
    # effective settings as checkpoint loading, leaving the original JSON intact.
    if ExperimentConfig.from_dict(read_json(path)).validate().to_dict() != cfg.to_dict():
        raise ValueError(f"Existing protocol differs at {path}")


def prepare_config(directory, cfg):
    """Never rewrite an existing protocol or resume a different experiment under this name."""
    run = Path(cfg.output_dir)
    if run.parent.resolve() != directory.resolve():
        raise ValueError(f"Unexpected output directory: {run}")
    path = directory / "configs" / f"{run.name}.json"
    cfg.validate()
    for existing in (path, run / "config.json"):
        if existing.exists():
            check_config(existing, cfg)
    if not path.exists():
        write_json(path, cfg.to_dict())
    return path


def verify_cache(teacher, cache):
    receipt = read_json(Path(cache) / "receipt.json")
    if receipt["teacher_sha256"] != file_hash(teacher):
        raise ValueError(f"{cache} was not built from {teacher}")
    return receipt


def run_stage(directory, stage, command, device="cuda:0"):
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"{stage}.log"
    print(f"Starting {directory.name}/{stage}, log {path}", flush=True)
    started = time.monotonic()
    with path.open("a") as log:
        process = subprocess.run([sys.executable, "-u", *command, "--device", device],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    with (directory / "timings.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=stage, seconds=time.monotonic() - started,
                              returncode=process.returncode)), file=stream)
    process.check_returncode()


def check_completed(cfg):
    run = Path(cfg.output_dir)
    result = read_json(run / "result.json")
    if (result["status"] != "completed" or result["step"] != cfg.max_steps
            or not (run / "last.pt").is_file()):
        raise ValueError(f"Incomplete final checkpoint at {run}")
    check_config(run / "config.json", cfg)
    return run


def train(directory, cfg, config, device):
    run = Path(cfg.output_dir)
    result, checkpoint = run / "result.json", run / "last.pt"
    if not result.exists() or read_json(result)["status"] != "completed":
        if checkpoint.exists():
            check_config(run / "config.json", cfg)
        elif cfg.reference_condition != "none" or cfg.pseudo_ruler != "none":
            cache = Path(cfg.reference_cache or cfg.pseudo_ruler_cache)
            if not (cache / "train/manifest.json").is_file():
                raise FileNotFoundError(f"Missing training cache at {cache}. Rebuild it from the same "
                                        "frozen A with scripts/build_reference_cache.py before training.")
        args = ["--resume", checkpoint] if checkpoint.exists() else ["--config", config]
        run_stage(directory, run.name, ["scripts/train.py", *args], device)
    check_completed(cfg)


def check_pair(base, cfg):
    """Both arms must use the same seed and supervised/unsupervised and validation sets."""
    splits = [read_json(check_completed(c) / "split.json") for c in (base, cfg)]
    if (base.seed != cfg.seed or base.labelnum != cfg.labelnum
            or Path(splits[0]["root_path"]).resolve() != Path(splits[1]["root_path"]).resolve()
            or any(sorted(splits[0][k]) != sorted(splits[1][k]) for k in SPLIT_FIELDS)):
        raise ValueError(f"Cannot pair {base.output_dir} with {cfg.output_dir}: seed, data or split differs")


def summary(cfg):
    """Teacher validation trajectory for K0 and F1, including the first best step on ties."""
    run = check_completed(cfg)
    watch = {1: "L5", 10: "canal", 9: "T9"}
    rows, used = {}, set()
    for path in run.glob("valid_step_*.json"):
        block = read_json(path)["teacher1"]
        used.add(block.get("upsample", "nearest"))
        per_class = {r["class_id"]: r["dice"] for r in block["per_class"]}
        step = int(path.stem.rsplit("_", 1)[1])
        rows[step] = dict(dice=block["overall"]["dice"], **{n: per_class.get(c) for c, n in watch.items()})
    if len(used) != 1 or cfg.max_steps not in rows:
        raise ValueError(f"Missing final validation or inconsistent resize at {run}")
    best = max(sorted(rows), key=lambda step: rows[step]["dice"])
    last = rows[cfg.max_steps]
    return dict(run=run.name, upsample=used.pop(), best_step=best, best_dice=rows[best]["dice"],
                last_dice=last["dice"], best_minus_last_pp=100 * (rows[best]["dice"] - last["dice"]),
                last_per_class={name: last[name] for name in watch.values()})


def log_difference(first, second, key):
    """Only subtract scores produced by the same resize. Historical logs used nearest."""
    if first["upsample"] != second["upsample"] or first.get(key) is None or second.get(key) is None:
        return None
    return 100 * (second[key] - first[key])


def write_comparison(directory, base, cfg, rows, first, second):
    if first["upsample"] != second["upsample"]:
        rows["warning"] = DIVERGENT_RESIZE
    write_json(Path(cfg.output_dir) / "comparison.json", rows)
    print(json.dumps(rows, indent=2), flush=True)
    command = ["python", "scripts/score.py", "--output-dir", str(directory.parent),
               "--checkpoint", "last", "--network", "teacher1", "--upsample", "offset_linear",
               "--geometry-manifest", str(Path(base.context_geometry_manifest).resolve()), "--runs",
               *(f"{directory.name}/{Path(c.output_dir).name}" for c in (base, cfg))]
    print("Full metrics and the paired CI:\n  " + shlex.join(command), flush=True)
