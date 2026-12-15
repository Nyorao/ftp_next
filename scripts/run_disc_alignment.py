"""Run the prepared 10% study. Never launch text supervision before the ordinal gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from levelkey.config import load_config
from levelkey.evaluation.scoring import bootstrap, paired_rows
from levelkey.utils import file_hash, read_json, write_json
from tools.prepare_disc_alignment import clipping, sources
from tools.evaluate_disc_prompts import contour_hits, in_plane

FIRST = ("B", "O", "O-shuffle")
WARM = 1720


def launch(command, gpu, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with log.open("a") as stream:
        process = subprocess.Popen([sys.executable, "-u", *command, "--device", "cuda:0"],
                                   cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env)
        print(f"GPU {gpu} PID {process.pid} {command} -> {log}", flush=True)
        if process.wait():
            raise RuntimeError(f"Process {process.pid} failed, see {log}")


def train(study, arm, gpu, until):
    config = study/"configs"/f"{arm}.json"
    cfg = load_config(config)
    run = study/"pct10"/arm
    if Path(cfg.output_dir) != run or cfg.disc_alignment != ("none" if arm == "B" else arm):
        raise ValueError(f"Incorrect arm configuration: {arm}")
    if (run/"config.json").exists() and read_json(run/"config.json") != cfg.to_dict():
        raise ValueError(f"Existing configuration differs for {arm}")
    if (run/"result.json").exists():
        result = read_json(run/"result.json")
        if result["status"] == "completed" and result["step"] == cfg.max_steps:
            return
    path = run/"last.pt"
    command = ["scripts/train.py", "--config", str(config)]
    if path.exists():
        step = torch.load(path, map_location="cpu", weights_only=True)["step"]
        if until == WARM and step >= WARM:
            return
        command = ["scripts/train.py", "--resume", str(path)]
    else:
        step = 0
    if until == WARM:
        command += ["--stop-after", str(WARM-step)]
    launch(command, gpu, study/"logs"/f"{arm}.log")
    result = read_json(run/"result.json")
    if result["step"] != until or result["status"] != ("paused" if until == WARM else "completed"):
        raise RuntimeError(f"{arm} did not reach {until}")


def training_rows(run):
    with (run/"metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "train":
                yield row


def warm_signature(run):
    payload = torch.load(run/f"step_{WARM}.pt", map_location="cpu", weights_only=True)
    if payload["step"] != WARM:
        raise ValueError("Wrong warm-up step")
    digest = hashlib.sha256()
    for name, tensor in sorted(payload["model"].items()):
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    split = read_json(run/"split.json")
    split.pop("disc_alignment", None)
    digest.update(json.dumps(split, sort_keys=True).encode())
    digest.update((run/"source_hashes.json").read_bytes())
    for expected, row in enumerate(training_rows(run), 1):
        if row["step"] != expected or "disc_alignment" in row:
            raise ValueError("Incorrect warm-up log")
        digest.update(json.dumps(row["reference_names"]).encode())
        if expected == WARM:
            return digest.hexdigest()
    raise ValueError("Incomplete warm-up log")


def diagnostics(run, cfg):
    rows = list(training_rows(run))
    if [r["step"] for r in rows] != list(range(1, cfg.max_steps+1)):
        raise ValueError(f"Incomplete training log: {run}")
    report = dict(clipping=clipping(rows, cfg.grad_clip), windows=[])
    active = [r["disc_alignment"] for r in rows if "disc_alignment" in r]
    if cfg.disc_alignment != "none":
        if len(active) != cfg.max_steps-1800:
            raise ValueError("Wrong number of alignment updates")
        report["sources"] = sources(active)
    for start in range(0, len(rows), cfg.eval_every):
        part = rows[start:start+cfg.eval_every]
        window = dict(end=part[-1]["step"], clipping=clipping(part, cfg.grad_clip))
        aux = [r["disc_alignment"] for r in part if "disc_alignment" in r]
        if aux:
            window.update(sources=sources(aux), loss=np.mean([r["loss"] for r in aux]),
                          e1_grad_norm=np.mean([r["e1_grad_norm"] for r in aux]))
        report["windows"].append(window)
    return report


def contours(run, folder, score):
    audit = {r["case"]: r for r in read_json(run/"validation_audit.json") if r["split"] == "valid"}
    result = {}
    for item in score["cases"]:
        case = item["case"]
        record = audit[case]
        axis = record["slice_axis"]
        sampling = in_plane(item["spacing_zyx_mm"], axis)
        gt, pred = (np.moveaxis(sitk.GetArrayFromImage(sitk.ReadImage(str(path))), axis, 0)
                    for path in (record["reference"], folder/"predictions"/f"{case}.mha"))
        hits, total = sum(contour_hits(a, b, sampling) for a, b in zip(gt, pred, strict=True))
        result[case] = 100 * int(hits) / int(total)
    return result


def decide(scores, contour, candidate, controls):
    """All deltas are candidate minus reference, in pp for Dice and wrong rate."""
    comparisons = {}
    for ref in controls:
        rows = paired_rows("pct10", dict(arm=ref, **scores[ref]), dict(arm=candidate, **scores[candidate]))
        dice = next(r for r in rows if r["metric"] == "dice")
        if dice["cases"] != 21 or dice["excluded_cases"]:
            raise ValueError("Need 21 paired validation cases")
        delta = [contour[candidate][c] - contour[ref][c] for c in sorted(contour[ref])]
        comparisons[ref] = dict(dice_pp=dice["b_minus_a"], ci95=[dice["ci95_low"], dice["ci95_high"]],
                                contour_pp=np.mean(delta), contour_ci95=bootstrap(delta))
    base, model = scores["B"]["overall"], scores[candidate]["overall"]
    checks = dict(dice_gain=comparisons["B"]["dice_pp"] >= .30,
                  hd95=model["hd95_mm"]-base["hd95_mm"] <= .10,
                  wrong=model["pooled_conditional_wrong_level_percent"]-base["pooled_conditional_wrong_level_percent"] <= .05,
                  severe=model["catastrophic_cases"] <= base["catastrophic_cases"])
    for ref, row in comparisons.items():
        checks["beats_"+ref] = row["ci95"][0] > 0
    return dict(arm=candidate, comparisons=comparisons, checks=checks, passed=all(checks.values()))


def run_queue(study, gpus):
    receipt = read_json(study/"preflight.json")
    if file_hash(study/"targets.json") != receipt["disc_targets_sha256"]:
        raise ValueError("Study input changed after preflight")
    base = load_config(study/"configs/B.json")
    if (base.max_steps, base.checkpoint_every, base.eval_every, base.labelnum) != (17200, WARM, 430, 344):
        raise ValueError("Expected the 10% 200 epoch TA schedule")
    (study/"logs").mkdir(exist_ok=True)
    scores, contour = {}, {}
    warm = {}
    phases = [(FIRST, "O", ["B", "O-shuffle"]), (("M",), "M", ["B", "O"]),
              (("G",), "M", ["B", "O", "G"]), (("R",), "M", ["B", "O", "G", "R"])]
    for arms, candidate, controls in phases:
        for arm in arms:
            cfg = load_config(study/"configs"/f"{arm}.json")
            expected = dict(base.to_dict(), output_dir=str(study/"pct10"/arm))
            if arm != "B":
                expected.update(disc_alignment=arm, disc_targets=receipt["disc_targets"],
                                disc_targets_sha256=receipt["disc_targets_sha256"])
            if cfg.to_dict() != expected:
                raise ValueError(f"Changed protocol for {arm}")
        for until in (WARM, base.max_steps):
            for start in range(0, len(arms), len(gpus)):
                batch = arms[start:start+len(gpus)]
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    jobs = [pool.submit(train, study, arm, gpu, until) for arm, gpu in zip(batch, gpus)]
                    for job in jobs:
                        job.result()
            if until == WARM:
                warm.update({arm: warm_signature(study/"pct10"/arm) for arm in arms})
                write_json(study/"warmup.json", warm)
                if len(set(warm.values())) != 1:
                    raise RuntimeError("Backbone, EMA, sampling or sources differ before alignment")
        launch(["scripts/score.py", "--output-dir", str(study), "--checkpoint", "last",
                "--network", "teacher1", "--upsample", "offset_linear",
                "--geometry-manifest", base.context_geometry_manifest, "--runs",
                *["pct10/"+arm for arm in arms]], gpus[0], study/"logs/score.log")
        for arm in arms:
            run = study/"pct10"/arm
            folder = study/"evaluation/last_valid_offset_linear/pct10"/arm
            scores[arm] = read_json(folder/"results.json")
            contour[arm] = contours(run, folder, scores[arm])
            report = diagnostics(run, load_config(run/"config.json"))
            report.update(contour_1mm=contour[arm], overall=scores[arm]["overall"])
            write_json(study/"reports"/f"{arm}.json", report)
        decision = decide(scores, contour, candidate, controls)
        write_json(study/"reports"/f"gate_{arms[0] if len(arms)==1 else 'O'}.json", decision)
        print("Decision", decision, flush=True)
        if not decision["passed"]:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Use distinct physical GPU numbers")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    study = args.study.resolve()
    with (study/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Starting queue", time.ctime(), os.getpid(), flush=True)
        run_queue(study, args.gpus)
        print("Queue finished", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
