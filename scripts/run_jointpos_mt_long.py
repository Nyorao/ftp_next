"""Run the seed-42, whole-case 10%/20% JOINT-pos vs single-slice MT study on one GPU.

    python scripts/run_jointpos_mt_long.py --output-dir outputs/jointpos_mt_long_200e_seed42_for_next

Rerun the same command to skip finished training and resume from last.pt.
--with-a200 adds the control arm A-200e: A (adaptive triplet CRF, no reference branches)
trained with the same 200-epoch schedule as MT and JOINT-pos, after the other arms. It is
the only arm that separates the triplet CRF / backbone from the reference branches over a
long run; the frozen A (6000 steps) that JOINT-pos reads is not changed.

--seed N repeats the whole study with another seed (its own frozen A, cache, MT, JOINT-pos);
labelled cases, data and schedule are unchanged. Use a new --output-dir per seed.
--budgets 10 runs only the 10% budget. Without these options the configs are unchanged.
--with-anchor adds JOINT-pos-TA right after JOINT-pos: the same protocol plus the F1 tissue
anchor (pseudo_anchor=tissue) and a checkpoint every 20 epochs, i.e. what
scripts/run_pseudo_anchor.py --checkpoint-every <20 epochs of steps> writes for that study.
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

from levelkey.config import load_config
from levelkey.data.dataset import build_training_data
from levelkey.utils import file_hash, write_json


BUDGETS = ((10, 17, 344), (20, 34, 713))
SPLIT_FIELDS = ("labeled_files", "unlabeled_files", "validation_cases")


def read(path):
    return json.loads(path.read_text())


def prepare(output, dataset_dir=None, with_a200=False, seed=42, budgets=(10, 20), with_anchor=False):
    base = ROOT / "configs/reference_joint/seed42"
    teacher_base = load_config(base / "A.yaml")
    joint_base = load_config(base / "JOINT-pos.yaml")
    if dataset_dir is None:
        root_path = Path(teacher_base.root_path)
        spider = root_path.parent
        geometry = Path(teacher_base.context_geometry_manifest).resolve()
    else:
        spider = dataset_dir / "spider"
        root_path = spider / "slice_png_order"
        geometry = spider / "spider_image_geometry_manifest.json"
    jobs = []
    for percent, cases, slices in BUDGETS:
        if percent not in budgets:
            continue
        directory = output / f"pct{percent}"
        inventory = read(spider / "splits" / f"pct{percent}.json")
        data_options = dict(root_path=str(root_path), context_geometry_manifest=str(geometry),
                            labeled_cases=inventory["labeled_cases"])
        teacher = replace(teacher_base, labelnum=slices, seed=seed,
                          output_dir=str(directory / "A"), **data_options)
        _, sampler, split = build_training_data(teacher)
        expected_cases = inventory["labeled_cases"]
        if (len(split["split_cases"]["train"]) != 168 or split["available_training_slices"] != 3732
                or len(split["validation_cases"]) != 21 or not split["case_disjoint_labeled_unlabeled"]
                or len(expected_cases) != cases or split["labeled_cases"] != expected_cases):
            raise ValueError(f"Data do not match the {cases}-case budget")
        if any(inventory[key] != split[key] for key in (*SPLIT_FIELDS, "split_cases")):
            raise ValueError(f"Dataset inventory differs from splits/pct{percent}.json")
        settings = dict(max_steps=200 * len(sampler), eval_every=5 * len(sampler), max_seconds=7 * 86400)
        mt = replace(teacher, slice_context="none", output_dir=str(directory / "MT"), **settings)
        joint = replace(joint_base, output_dir=str(directory / "JOINT-pos"), seed=seed,
                        labelnum=slices, reference_teacher=str(directory / "A/last.pt"),
                        reference_teacher_sha256="", reference_cache=str(directory / "cache"),
                        **data_options, **settings)
        a200 = replace(teacher, output_dir=str(directory / "A-200e"), **settings) if with_a200 else None
        anchor = (replace(joint, output_dir=str(directory / "JOINT-pos-TA"), pseudo_anchor="tissue",
                          checkpoint_every=20 * len(sampler)) if with_anchor else None)
        configs = directory / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        for cfg in (mt, teacher, joint, *(c for c in (a200, anchor) if c is not None)):
            path = configs / (Path(cfg.output_dir).name + ".json")
            values = cfg.validate().to_dict()
            if path.exists() and read(path) != values:
                raise ValueError(f"Existing protocol differs at {path}")
            write_json(path, values)
        print(f"{percent}%: {cases} cases, {slices} slices, {len(sampler)} steps/epoch, "
              f"{mt.max_steps} main steps", flush=True)
        jobs.append((directory, split, mt, teacher, joint, a200, anchor))
    return jobs


def run_stage(directory, stage, command):
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"{stage}.log"
    print(f"Starting {directory.name}/{stage}, log {path}", flush=True)
    started = time.monotonic()
    with path.open("a") as log:
        process = subprocess.run([sys.executable, "-u", *command, "--device", "cuda:0"],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    with (directory / "timings.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=stage, seconds=time.monotonic() - started,
                              returncode=process.returncode)), file=stream)
    process.check_returncode()


def train(directory, cfg, split):
    run = Path(cfg.output_dir)
    config = directory / "configs" / f"{run.name}.json"
    result = run / "result.json"
    if (run / "config.json").exists() and read(run / "config.json") != cfg.to_dict():
        raise ValueError(f"Saved config differs at {run}")
    if not result.exists() or read(result)["status"] != "completed":
        checkpoint = run / "last.pt"
        args = ["--resume", checkpoint] if checkpoint.exists() else ["--config", config]
        run_stage(directory, run.name, ["scripts/train.py", *args])
    saved = read(result)
    if saved["status"] != "completed" or saved["step"] != cfg.max_steps:
        raise ValueError(f"Incomplete final checkpoint at {run}")
    inventory = read(run / "split.json")
    if any(inventory[key] != split[key] for key in SPLIT_FIELDS):
        raise ValueError(f"Training inventory differs at {run}")
    return read(run / f"valid_step_{cfg.max_steps}.json")["teacher1"]["overall"]


def run_budget(directory, split, mt, teacher, joint, a200=None, anchor=None):
    mt_scores = train(directory, mt, split)
    train(directory, teacher, split)
    config = directory / "configs/JOINT-pos.json"
    receipt = Path(joint.reference_cache) / "receipt.json"
    if not receipt.exists():
        run_stage(directory, "cache", ["scripts/build_reference_cache.py", "--config", config])
    source = read(receipt)
    if (source["split_checked"] is not True or source["teacher_step"] != teacher.max_steps
            or source["teacher_sha256"] != file_hash(joint.reference_teacher)):
        raise ValueError(f"Reference cache does not match the completed teacher at {directory}")
    joint_scores = train(directory, joint, split)
    anchor_scores = train(directory, anchor, split) if anchor is not None else None
    a200_scores = train(directory, a200, split) if a200 is not None else None
    timings = [json.loads(line) for line in (directory / "timings.jsonl").read_text().splitlines()]
    row = dict(labeled_cases=len(split["labeled_cases"]), labeled_slices=mt.labelnum,
               epochs=200, steps=mt.max_steps, teacher_sha256=source["teacher_sha256"],
               extra_seconds={stage: sum(t["seconds"] for t in timings if t["stage"] == stage)
                              for stage in ("A", "cache")})
    for metric in ("dice", "dice_union_present"):
        row[metric] = dict(MT=mt_scores[metric], JOINT_pos=joint_scores[metric],
                           difference_pp=100 * (joint_scores[metric] - mt_scores[metric]))
        if a200_scores is not None:
            row[metric]["A_200e"] = a200_scores[metric]
        if anchor_scores is not None:
            row[metric]["JOINT_pos_TA"] = anchor_scores[metric]
            row[metric]["TA_minus_JOINT_pos_pp"] = 100 * (anchor_scores[metric] - joint_scores[metric])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path,
                        help="Override the dataset root from A.yaml with a directory containing spider/")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--with-a200", action="store_true",
                        help="also train the control A-200e (triplet CRF, no reference, 200-epoch schedule)")
    parser.add_argument("--seed", type=int, default=42, help="seed of every arm, frozen A included")
    parser.add_argument("--with-anchor", action="store_true",
                        help="also train JOINT-pos-TA (JOINT-pos + F1 tissue anchor) right after JOINT-pos")
    parser.add_argument("--budgets", type=int, nargs="+", choices=(10, 20), default=[10, 20])
    args = parser.parse_args()
    output = args.output_dir.resolve()
    dataset = args.dataset_dir.resolve() if args.dataset_dir is not None else None
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = prepare(output, dataset, args.with_a200, args.seed, tuple(args.budgets), args.with_anchor)
        if args.prepare_only:
            return
        summary = {}
        for job in jobs:
            summary[job[0].name] = run_budget(*job)
            write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
