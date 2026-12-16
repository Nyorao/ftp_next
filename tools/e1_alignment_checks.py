"""Zero-training checks C0-C5 for the E1 disc-alignment study (B / O / O-shuffle).

Nothing here trains or updates a network. Valid and train cases only; never the test split.

    STUDY=outputs/disc_alignment_pct10_s42_20261215
    MANIFEST=data/spider_image_geometry_manifest.json
    python tools/e1_alignment_checks.py logs        --study "$STUDY"
    python tools/e1_alignment_checks.py trajectory  --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py calibration --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py boundary    --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py stages      --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py train       --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0

Arms default to B O O-shuffle under <study>/pct<budget>/; the first arm is the reference.
Every difference is "arm minus reference", case-paired; [low, high] = case bootstrap 95% interval
(levelkey.evaluation.scoring.bootstrap, 10,000 draws, seed 0). Contours use
tools/evaluate_disc_prompts.contour_hits (all disc classes merged, in-plane, both directions, 1 mm),
pooled within a case, then an equal-weight case mean. bg->disc = background voxels predicted as any
disc class / GT disc voxels (classes 11-19).

logs (C0)        Paired per-step comparison of metrics.jsonl. All arms see the same batches, so the EMA
                 teacher's pseudo-labelled disc area (predicted_pixels_per_class_s1, classes 11-19) can be
                 compared on identical images. Per window of --window steps: area ratio arm/reference,
                 supervised loss difference. Steps <= --identical-until must be identical in every field
                 compared (read check). Pre-set reading: ratio >= --threshold in >= 80% of the windows that
                 start after --ramp-end -> pseudo labels inflated; same rule for a higher supervised loss.
trajectory (C1)  Scores every step_*.pt on valid (V7). Voxel counts are checked against the run's
                 valid_step_<step>.json and, for the last step, against score.py's results.json when they
                 exist. Pre-set reading per arm: contour difference < 0 at >= 7/9 of the checkpoints after
                 --ramp-end and |last difference| > the reference arm's largest paired difference among its
                 last --late checkpoints -> stable gap; onset = first checkpoint from which the difference
                 stays <= -0.3 (early if <= --early-by, late if >= --late-from); the reference arm's own
                 late difference >= 0.5 -> the gap is not separable from trajectory noise.
calibration (C2) Multiplies the V7 background probability by w before the argmax (as boundary_bias.py)
                 and picks w per arm leave-one-case-out on the contour score (secondary: on main Dice).
                 Pre-set reading: the contour gap shrinks by >= 50% after calibration and its interval
                 covers 0 -> global calibration shift; otherwise a local localisation difference.
boundary (C4)    Band = GT disc or background pixels within --band-mm (2 mm, in-plane, native) of the GT
                 disc/background interface; score = V7 probability summed over the disc classes. Per case:
                 AUROC, AUPRC, precision at recall 0.90 / 0.95 / the reference arm's argmax recall, argmax
                 precision and recall, Brier, NLL, ECE; pooled reliability curve and probability histograms.
                 AUROC is invariant to C2's background scale, so it is discrimination after calibration.
                 Pre-set reading: AUROC lower bound > -0.005 and NLL and Brier lower bounds > 0 -> same or
                 better discrimination with worse calibration.
stages (C5)      C2 at epochs 40 60 80 120 180 200 (step = epoch x steps_per_epoch; step_<n>.pt, or last.pt
                 for the final step): per arm the in-sample best w, LOO contour, and the gap at every fixed w.
train (C3)       last.pt on the labelled training cases (+ the 224 round-trip ceiling); --include-unlabeled
                 adds the unlabelled training cases, whose hidden labels are read for this diagnosis only.
                 Pre-set reading: labelled contour difference >= -0.1 -> no gap where the supervised
                 gradient acts; a reference contour within 1 point of the ceiling -> low sensitivity.

Writes <study>/evaluation/e1_checks/<name>.md and .json (per-checkpoint caches under
e1_checks/cache/). The thresholds are those of the 2026-12-16 review and are not tuned here.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DISC_FIRST = 11
METHOD = "offset_linear"
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
SUMMARY_KEYS = ("dice", "disc_dice", "contour_1mm", "bg_as_disc_pct", "disc_precision", "disc_recall")


# ------------------------------------------------------------------ metrics ---

def confusion_of(prediction, target):
    return np.bincount(np.asarray(target, np.int64).ravel() * 20 + np.asarray(prediction, np.int64).ravel(),
                       minlength=400).reshape(20, 20)


def case_metrics(prediction, target, spacing_zyx, axis):
    """(metrics, confusion) of one native volume; main Dice = mean over GT-present classes 1-19."""
    from tools.edge_refiner import in_plane
    from tools.evaluate_disc_prompts import contour_hits
    confusion = confusion_of(prediction, target)
    gt, pred, hit = confusion.sum(1), confusion.sum(0), np.diag(confusion)
    dice = 2 * hit / np.maximum(gt + pred, 1)
    present = np.flatnonzero(gt[1:]) + 1
    discs = present[present >= DISC_FIRST]
    sampling = in_plane(spacing_zyx, axis)
    hits, total = 0, 0
    for a, b in zip(np.moveaxis(target, axis, 0), np.moveaxis(prediction, axis, 0)):
        h, t = contour_hits(a, b, sampling)
        hits, total = hits + int(h), total + int(t)
    gt_disc, pred_disc = int(confusion[DISC_FIRST:].sum()), int(confusion[:, DISC_FIRST:].sum())
    disc_tp = int(confusion[DISC_FIRST:, DISC_FIRST:].sum())
    bg_as_disc, disc_as_bg = int(confusion[0, DISC_FIRST:].sum()), int(confusion[DISC_FIRST:, 0].sum())
    metrics = {
        "dice": 100 * float(dice[present].mean()) if len(present) else None,
        "disc_dice": 100 * float(dice[discs].mean()) if len(discs) else None,
        "contour_1mm": 100 * hits / total if total else None,
        "contour_hits": hits, "contour_points": total,
        "bg_as_disc_pct": 100 * bg_as_disc / gt_disc if gt_disc else None,
        "disc_precision": 100 * disc_tp / pred_disc if pred_disc else None,
        "disc_recall": 100 * disc_tp / gt_disc if gt_disc else None,
        "gt_disc_voxels": gt_disc, "pred_disc_voxels": pred_disc,
        "bg_as_disc_voxels": bg_as_disc, "disc_as_bg_voxels": disc_as_bg,
    }
    return metrics, confusion


def check_counts(confusion, rows, label):
    """Raise unless the confusion reproduces logged per-class (gt, pred, intersection) voxel counts."""
    for row in rows:
        c = row["class_id"]
        got = (int(confusion[c].sum()), int(confusion[:, c].sum()), int(confusion[c, c]))
        want = (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"])
        if got != want:
            raise AssertionError(f"{label} class {c}: counts {got} differ from the logged {want}")


def paired(reference, other, key):
    """Case-paired difference other - reference on the cases where both values exist."""
    from levelkey.evaluation.scoring import bootstrap
    cases = sorted(c for c in reference if c in other
                   and reference[c].get(key) is not None and other[c].get(key) is not None)
    if not cases:
        return {"n": 0, "mean": None, "ci": [None, None], "higher": 0, "cases": []}
    diff = np.array([other[c][key] - reference[c][key] for c in cases])
    low, high = bootstrap(diff) if len(diff) > 1 else (float(diff[0]), float(diff[0]))
    return {"n": len(cases), "mean": float(diff.mean()), "ci": [low, high],
            "higher": int((diff > 0).sum()), "cases": cases, "values": diff.tolist()}


def case_mean(per_case, key):
    values = [row[key] for row in per_case.values() if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def fmt(value, digits=3, sign=False):
    if value is None:
        return "–"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def fmt_diff(entry, digits=3):
    if entry["mean"] is None:
        return "–"
    low, high = entry["ci"]
    return f"{entry['mean']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


# --------------------------------------------------------------- run access ---

def arm_runs(study, budget, arms):
    from levelkey.cli.score import comparison_protocol
    runs = {arm: study / f"pct{budget}" / arm for arm in arms}
    protocols = {}
    for arm, run in runs.items():
        if not (run / "config.json").is_file():
            raise FileNotFoundError(f"{run} is not a run directory")
        protocols[arm] = comparison_protocol(run)
    first = protocols[arms[0]]
    for arm, protocol in protocols.items():
        if protocol != first:
            raise ValueError(f"{arm}: seed, label budget or split differs from {arms[0]}")
    return runs


def primary_network(run, requested):
    if requested:
        return requested
    status = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
    if status.get("primary_network"):
        return status["primary_network"]
    return "student1" if json.loads((run / "config.json").read_text())["method"] == "supervised" else "teacher1"


def output_dir(study, network=None):
    name = "e1_checks" if network in (None, "teacher1") else f"e1_checks_{network}"
    path = study / "evaluation" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_report(directory, name, lines, payload):
    text = "\n".join(lines) + "\n"
    (directory / f"{name}.md").write_text(text)
    (directory / f"{name}.json").write_text(json.dumps(payload, indent=1, allow_nan=False))
    print(text)
    print(f"Written: {directory / name}.md")


def cached(path, checkpoint_sha256):
    if path.exists():
        payload = json.loads(path.read_text())
        if payload.get("checkpoint_sha256") == checkpoint_sha256:
            return payload
    return None


# ----------------------------------------------------------------- C0 logs ---

def read_train_log(run):
    """{step: entry} of kind=train lines; a repeated step keeps the last line (resume after a crash)."""
    rows, duplicates, conflicting, unparsed = {}, 0, 0, 0
    lines = (run / "metrics.jsonl").read_text().splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"{run}/metrics.jsonl: corrupt line {index + 1}")
            unparsed += 1
            continue
        if entry.get("kind") != "train":
            continue
        step = int(entry["step"])
        if step in rows:
            duplicates += 1
            conflicting += int(rows[step] != entry)
        rows[step] = entry
    return rows, {"duplicates": duplicates, "conflicting_duplicates": conflicting, "unparsed_tail": unparsed}


def log_fields(entry):
    predicted = entry["predicted_pixels_per_class_s1"]
    selected = entry["selected_pixels_per_class_s1"]
    return {"disc_pixels": int(sum(predicted[DISC_FIRST:])), "vertebra_pixels": int(sum(predicted[1:10])),
            "canal_pixels": int(predicted[10]), "selected_disc_pixels": int(sum(selected[DISC_FIRST:])),
            "supervised": float(entry["supervised_s1"]), "unsupervised": float(entry["unsupervised_s1"]),
            "foreground_coverage": float(entry["foreground_coverage_s1"])}


def window_table(reference, other, window):
    """Per window of steps: area ratios other/reference (sums over the common steps), loss differences."""
    steps = sorted(set(reference) & set(other))
    out = []
    for k, group in itertools.groupby(steps, key=lambda s: (s - 1) // window):
        group = list(group)
        ref = [log_fields(reference[s]) for s in group]
        oth = [log_fields(other[s]) for s in group]

        def ratio(key):
            denominator = sum(r[key] for r in ref)
            return sum(o[key] for o in oth) / denominator if denominator else None
        out.append({"window": k, "first_step": k * window + 1, "last_step": (k + 1) * window, "steps": len(group),
                    "disc_ratio": ratio("disc_pixels"), "vertebra_ratio": ratio("vertebra_pixels"),
                    "canal_ratio": ratio("canal_pixels"), "selected_disc_ratio": ratio("selected_disc_pixels"),
                    "supervised_diff": float(np.mean([o["supervised"] - r["supervised"] for o, r in zip(oth, ref)])),
                    "supervised_reference": float(np.mean([r["supervised"] for r in ref])),
                    "unsupervised_diff": float(np.mean([o["unsupervised"] - r["unsupervised"]
                                                        for o, r in zip(oth, ref)]))})
    return out


def persistent_onset(values, passes):
    """First index from which passes(value) holds for every later value, or None."""
    onset = None
    for index in range(len(values) - 1, -1, -1):
        if values[index] is not None and passes(values[index]):
            onset = index
        else:
            break
    return onset


def read_logs(windows, ramp_end, threshold, share=0.8):
    post = [w for w in windows if w["first_step"] > ramp_end]
    ratios = [w["disc_ratio"] for w in post]
    inflated = [r is not None and r >= threshold for r in ratios]
    higher = [w["supervised_diff"] > 0 for w in post]
    onset = persistent_onset([w["disc_ratio"] for w in windows], lambda r: r >= threshold)
    return {"post_windows": len(post),
            "inflated_share": float(np.mean(inflated)) if post else None,
            "pseudo_labels_inflated": bool(post) and float(np.mean(inflated)) >= share,
            "onset_first_step": windows[onset]["first_step"] if onset is not None else None,
            "supervised_higher_share": float(np.mean(higher)) if post else None,
            "supervised_interference": bool(post) and float(np.mean(higher)) >= share}


def prefix_mismatches(reference, other, until):
    mismatched = []
    for step in sorted(set(reference) & set(other)):
        if step > until:
            break
        if log_fields(reference[step]) != log_fields(other[step]) or reference[step]["loss"] != other[step]["loss"]:
            mismatched.append(step)
    return mismatched


def command_logs(args):
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    logs, audits = {}, {}
    for arm, run in runs.items():
        logs[arm], audits[arm] = read_train_log(run)
    reference = args.arms[0]
    result = {"reference": reference, "window": args.window, "ramp_end": args.ramp_end,
              "threshold": args.threshold, "identical_until": args.identical_until, "audit": audits, "arms": {}}
    lines = [f"# C0 paired training-log comparison (pct{args.budget}, reference {reference})", "",
             f"Window = {args.window} steps. disc ratio = EMA-teacher pseudo-label disc pixels (classes 11-19, "
             "unlabelled half, after CutMix) of the arm / reference on the same batches. Pre-set: ratio >= "
             f"{args.threshold} in >= 80% of the windows starting after step {args.ramp_end} -> inflated.", ""]
    for arm in args.arms[1:]:
        mismatched = prefix_mismatches(logs[reference], logs[arm], args.identical_until)
        windows = window_table(logs[reference], logs[arm], args.window)
        reading = read_logs(windows, args.ramp_end, args.threshold)
        result["arms"][arm] = {"prefix_mismatched_steps": mismatched, "windows": windows, "reading": reading}
        lines += [f"## {arm} vs {reference}", "",
                  f"Steps <= {args.identical_until} compared: {len(mismatched)} mismatched"
                  + (f" (first {mismatched[:5]})" if mismatched else " (identical, as expected)") + ".", "",
                  "| steps | n | disc ratio | selected disc ratio | vertebra ratio | canal ratio | "
                  "supervised Δ | supervised (ref) | unsupervised Δ |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for w in windows:
            lines.append(f"| {w['first_step']}-{w['last_step']} | {w['steps']} | {fmt(w['disc_ratio'], 4)} | "
                         f"{fmt(w['selected_disc_ratio'], 4)} | {fmt(w['vertebra_ratio'], 4)} | "
                         f"{fmt(w['canal_ratio'], 4)} | {fmt(w['supervised_diff'], 5, True)} | "
                         f"{fmt(w['supervised_reference'], 5)} | {fmt(w['unsupervised_diff'], 5, True)} |")
        onset = (f"persistent from step {reading['onset_first_step']}" if reading["onset_first_step"] is not None
                 else "no persistent onset")
        lines += ["", f"Reading: {reading['post_windows']} windows after step {args.ramp_end}; disc ratio >= "
                  f"{args.threshold} in {fmt(100 * reading['inflated_share'] if reading['inflated_share'] is not None else None, 1)}% "
                  f"-> {'INFLATED' if reading['pseudo_labels_inflated'] else 'not inflated'} ({onset}).",
                  f"Supervised loss higher than {reference} in "
                  f"{fmt(100 * reading['supervised_higher_share'] if reading['supervised_higher_share'] is not None else None, 1)}% "
                  f"of those windows -> {'INTERFERENCE on labelled images' if reading['supervised_interference'] else 'no persistent interference'}.", ""]
    for arm, audit in audits.items():
        if any(audit.values()):
            lines.append(f"Log audit {arm}: {audit}")
    write_report(output_dir(study), "c0_logs", lines, result)


# ----------------------------------------------------------- inference shared ---

def native_target(record, manifest, split="valid"):
    import SimpleITK as sitk
    image = sitk.ReadImage(record["reference"])
    target = sitk.GetArrayFromImage(image)
    if list(target.shape) != list(record["array_shape_zyx"]):
        raise ValueError(f"{record['case']}: reference changed since the audit")
    return target, split_spacing(record, manifest, image, split)


def split_spacing(record, manifest, image, split):
    """verified_spacing of score.py for any split (zyx, mm)."""
    rows = [r for r in manifest["records"] if r["case"] == record["case"] and r["split"] == split]
    if len(rows) != 1:
        raise ValueError(f"{record['case']}: need exactly one {split} record in the geometry manifest")
    geometry, row = rows[0]["verified_geometry"], rows[0]
    if list(image.GetSize()) != geometry["size_xyz"]:
        raise ValueError(f"{record['case']}: label size differs from the verified geometry")
    if not row["metadata_fields_requiring_correction"] and not np.allclose(
            image.GetSpacing(), geometry["spacing_xyz_mm"], rtol=0, atol=1e-5):
        raise ValueError(f"{record['case']}: label header spacing differs from the verified geometry")
    return tuple(reversed(geometry["spacing_xyz_mm"]))


def training_validation(run, step, network):
    """({case: class rows}, upsample method) of valid_step_<step>.json, or (None, None)."""
    from levelkey.evaluation.upsample import check_method, recorded_upsample
    path = run / f"valid_step_{step}.json"
    if not path.exists():
        return None, None
    log = json.loads(path.read_text())
    return ({c["case"]: c["classes"] for c in log[network]["cases"]},
            check_method(recorded_upsample(log, network)))


def score_checkpoint(checkpoint, run, network, device, manifest, prepared, expected=None):
    """Per-case metrics of one checkpoint on valid; prepared caches (cfg-json -> dataset, records)."""
    import torch
    from levelkey.cli.score import predict_case
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    model, cfg, payload = load_model(checkpoint, device)
    seed_everything(cfg)
    key = json.dumps(cfg.to_dict(), sort_keys=True)
    if key not in prepared:
        prepared[key] = prepare_validation(cfg, split="valid")
    dataset, records = prepared[key]
    indices = {name: index for index, name in enumerate(dataset.names)}
    recorded, logged = training_validation(run, payload["step"], network)
    methods = (METHOD,) + ((logged,) if logged and logged != METHOD else ())
    cases = {}
    model.eval()
    with torch.inference_mode():
        for record in records:
            target, spacing = native_target(record, manifest)
            volumes = predict_case(model, dataset, indices, record, device, network, cfg.eval_batch_size, methods)
            metrics, confusion = case_metrics(volumes[METHOD], target, spacing, record["slice_axis"])
            if recorded is not None:
                check_counts(confusion if logged == METHOD else confusion_of(volumes[logged], target),
                             recorded[record["case"]], f"{checkpoint.name} {record['case']} vs training log")
            if expected is not None:
                check_counts(confusion, expected[record["case"]]["classes"],
                             f"{checkpoint.name} {record['case']} vs score.py")
            cases[record["case"]] = metrics
            print(f"{run.name} {checkpoint.name} {record['case']}", flush=True)
    del model
    return payload["step"], cases, recorded is not None


def score_results(study, budget, arm, network):
    """score.py's last.pt V7 results for this arm, or None."""
    from levelkey.cli.score import evaluation_directory
    path = evaluation_directory(study, "last", METHOD, network) / f"pct{budget}" / arm / "results.json"
    return json.loads(path.read_text()) if path.exists() else None


# ----------------------------------------------------------- C1 trajectory ---

def steps_of(run):
    return sorted(int(p.stem.split("_")[1]) for p in run.glob("step_*.pt"))


def read_trajectory(steps, diffs, noise, ramp_end, early_by, late_from, share=7 / 9, gap=-0.3, noisy=0.5):
    """Pre-set reading of one arm's contour differences (aligned with steps) against the reference."""
    post = [(s, d) for s, d in zip(steps, diffs) if s > ramp_end and d is not None]
    negative = sum(d < 0 for _, d in post)
    needed = math.ceil(share * len(post)) if post else 0
    onset = persistent_onset([d for _, d in post], lambda d: d <= gap)
    onset_step = post[onset][0] if onset is not None else None
    timing = (None if onset_step is None else "early" if onset_step <= early_by
              else "late" if onset_step >= late_from else "intermediate")
    last = post[-1][1] if post else None
    return {"post_checkpoints": len(post), "negative": int(negative), "needed": needed,
            "last_difference": last, "reference_late_noise": noise,
            "stable_gap": bool(post) and negative >= needed and last is not None and noise is not None
                          and abs(last) > noise,
            "onset_step": onset_step, "timing": timing,
            "not_separable_from_noise": noise is not None and noise >= noisy}


def command_trajectory(args):
    from levelkey.utils import file_hash, resolve_device
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    device = resolve_device(args.device)
    manifest = json.loads(args.geometry_manifest.read_text())
    reference = args.arms[0]
    network = primary_network(runs[reference], args.network)
    steps = {arm: steps_of(run) for arm, run in runs.items()}
    common = sorted(set.intersection(*map(set, steps.values())))
    if args.steps:
        common = [s for s in common if s in set(args.steps)]
    if not common:
        raise ValueError(f"No common step_*.pt checkpoints: {steps}")
    out = output_dir(study, network)
    prepared, scores, checked = {}, {arm: {} for arm in args.arms}, {}
    for arm, run in runs.items():
        last_scored = score_results(study, args.budget, arm, network)
        for step in common:
            checkpoint = run / f"step_{step}.pt"
            digest = file_hash(checkpoint)
            path = out / "cache" / "trajectory" / arm / f"step_{step}.json"
            payload = cached(path, digest)
            if payload is None:
                expected = None
                if last_scored is not None and last_scored["step"] == step and last_scored["network"] == network:
                    expected = {c["case"]: c for c in last_scored["cases"]}
                got, cases, counts = score_checkpoint(checkpoint, run, network, device, manifest, prepared, expected)
                if got != step:
                    raise ValueError(f"{checkpoint} holds step {got}")
                payload = {"arm": arm, "step": step, "checkpoint_sha256": digest, "network": network,
                           "counts_match_training_validation": counts, "checked_against_score": expected is not None,
                           "cases": cases}
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload, allow_nan=False))
            scores[arm][step] = payload["cases"]
            checked[(arm, step)] = (payload["counts_match_training_validation"], payload["checked_against_score"])

    late = common[-args.late:]
    noise_pairs = {f"{a}-{b}": paired(scores[reference][a], scores[reference][b], "contour_1mm")["mean"]
                   for a, b in itertools.combinations(late, 2)}
    noise = max((abs(v) for v in noise_pairs.values() if v is not None), default=None)
    result = {"reference": reference, "network": network, "steps": common, "late_steps": late,
              "reference_late_pairs": noise_pairs, "reference_late_noise": noise,
              "checked": {f"{a}@{s}": v for (a, s), v in checked.items()},
              "means": {arm: {str(s): {k: case_mean(scores[arm][s], k) for k in SUMMARY_KEYS} for s in common}
                        for arm in args.arms},
              "differences": {}, "reading": {}}
    lines = [f"# C1 checkpoint trajectory on valid (pct{args.budget}, {network}, V7)", "",
             "Case means. contour = 1 mm disc contour match (%); bg->disc = background predicted as disc / "
             "GT disc voxels (%).", "",
             "| step | " + " | ".join(f"{arm} Dice | {arm} contour | {arm} bg->disc" for arm in args.arms) + " |",
             "|---:|" + "---:|" * (3 * len(args.arms))]
    for s in common:
        cells = []
        for arm in args.arms:
            m = result["means"][arm][str(s)]
            cells += [fmt(m["dice"]), fmt(m["contour_1mm"]), fmt(m["bg_as_disc_pct"], 2)]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    for arm in args.arms[1:]:
        diffs = {s: {k: paired(scores[reference][s], scores[arm][s], k) for k in SUMMARY_KEYS} for s in common}
        result["differences"][arm] = {str(s): {k: {x: v[x] for x in ("n", "mean", "ci", "higher")}
                                               for k, v in d.items()} for s, d in diffs.items()}
        reading = read_trajectory(common, [diffs[s]["contour_1mm"]["mean"] for s in common], noise,
                                  args.ramp_end, args.early_by, args.late_from)
        result["reading"][arm] = reading
        lines += ["", f"## {arm} - {reference}", "",
                  "| step | main Dice Δ | contour Δ | contour higher | bg->disc Δ | disc precision Δ |",
                  "|---:|---|---|---:|---|---|"]
        for s in common:
            d = diffs[s]
            lines.append(f"| {s} | {fmt_diff(d['dice'])} | {fmt_diff(d['contour_1mm'])} | "
                         f"{d['contour_1mm']['higher']}/{d['contour_1mm']['n']} | {fmt_diff(d['bg_as_disc_pct'])} | "
                         f"{fmt_diff(d['disc_precision'])} |")
        lines += ["", f"Reading: contour Δ < 0 at {reading['negative']}/{reading['post_checkpoints']} checkpoints "
                  f"after step {args.ramp_end} (needed {reading['needed']}); last Δ {fmt(reading['last_difference'], 3, True)} "
                  f"vs {reference} late noise {fmt(noise)} -> {'STABLE GAP' if reading['stable_gap'] else 'no stable gap'}. "
                  f"Onset (Δ <= -0.3 from then on): {reading['onset_step']} ({reading['timing'] or 'none'})."
                  + (" WARNING: the reference arm's own late checkpoints differ by >= 0.5 contour points; "
                     "the gap is not separable from trajectory noise." if reading["not_separable_from_noise"] else "")]
    first = common[0]
    if first <= args.identical_until:
        same = all(scores[arm][first] == scores[reference][first] for arm in args.arms)
        result["first_checkpoint_identical"] = same
        lines += ["", f"Step {first} (before the auxiliary loss): all arms identical = {same}."]
    lines += ["", f"{reference} late pairs (contour Δ): " + ", ".join(f"{k} {fmt(v, 3, True)}" for k, v in noise_pairs.items()),
              "Counts checked against training validation logs for "
              f"{sum(v[0] for v in checked.values())}/{len(checked)} checkpoints, against score.py for "
              f"{sum(v[1] for v in checked.values())}."]
    write_report(out, "c1_trajectory", lines, result)


# ---------------------------------------------------------- C2 calibration ---

def sweep_checkpoint(checkpoint, network, scales, manifest, device, prepared, expected=None):
    """{case: {w: metrics}} with the V7 background probability multiplied by w before the argmax."""
    import torch
    from levelkey.cli.score import _network_outputs
    from levelkey.data.volume import reconstruct
    from levelkey.evaluation.upsample import OffsetLinear
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    model, cfg, _ = load_model(checkpoint, device)
    seed_everything(cfg)
    key = json.dumps(cfg.to_dict(), sort_keys=True)
    if key not in prepared:
        prepared[key] = prepare_validation(cfg, split="valid")
    dataset, records = prepared[key]
    indices = {name: index for index, name in enumerate(dataset.names)}
    linear, out = OffsetLinear(), {}
    model.eval()
    with torch.inference_mode():
        for record in records:
            target, spacing = native_target(record, manifest)
            slices = {w: [] for w in scales}
            for scores, shape, logits in _network_outputs(model, dataset, indices, record, device, network,
                                                          cfg.eval_batch_size):
                probabilities = scores.float().softmax(0) if logits else scores
                maps = linear.interpolate(probabilities, shape)
                for w in scales:
                    scaled = maps.clone()
                    scaled[0] *= w
                    slices[w].append(scaled.argmax(0).cpu().numpy().astype(np.uint8).T.copy())
            layout = (record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])
            out[record["case"]] = {}
            for w in scales:
                prediction = reconstruct(slices[w], *layout)
                metrics, confusion = case_metrics(prediction, target, spacing, record["slice_axis"])
                if w == 1.0 and expected is not None:
                    check_counts(confusion, expected[record["case"]]["classes"], f"{checkpoint} {record['case']} w=1")
                out[record["case"]][w] = metrics
            print(f"{checkpoint} {record['case']}", flush=True)
    del model
    return out


def cached_sweep(out, arm, checkpoint, network, scales, manifest, device, prepared, expected=None):
    """sweep_checkpoint with a per-checkpoint cache (keyed by checkpoint hash, network and scales)."""
    from levelkey.utils import file_hash
    digest = file_hash(checkpoint)
    path = out / "cache" / "sweep" / arm / f"{checkpoint.stem}.json"
    payload = cached(path, digest)
    if payload is None or payload["network"] != network or payload["scales"] != list(scales):
        sweep = sweep_checkpoint(checkpoint, network, scales, manifest, device, prepared, expected)
        payload = {"arm": arm, "checkpoint_sha256": digest, "network": network, "scales": list(scales),
                   "checked_against_score": expected is not None,
                   "cases": {c: {str(w): m for w, m in by_w.items()} for c, by_w in sweep.items()}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, allow_nan=False))
    return {c: {float(w): m for w, m in by_w.items()} for c, by_w in payload["cases"].items()}


def leave_one_out(per_case, scales, key):
    """Each case scored with the w maximising the mean of `key` over the other cases (ties: w closest to 1)."""
    cases = sorted(per_case)
    table = np.array([[per_case[c][w][key] for w in scales] for c in cases], dtype=float)
    distance = np.abs(np.log(np.asarray(scales, float)))
    chosen, values = {}, {}
    for i, case in enumerate(cases):
        if len(cases) > 1:
            means = np.nanmean(np.delete(table, i, axis=0), axis=0)
            best = np.flatnonzero(means >= np.nanmax(means) - 1e-12)
            j = int(best[np.argmin(distance[best])])
        else:
            j = list(scales).index(1.0)
        chosen[case], values[case] = scales[j], j
    return chosen, values


def read_calibration(before, after, share=0.5):
    if before["mean"] is None or after["mean"] is None:
        return {"shrink": None, "calibration_shift": None}
    shrink = 1 - after["mean"] / before["mean"] if before["mean"] < 0 else None
    covers = after["ci"][0] <= 0 <= after["ci"][1]
    return {"shrink": shrink, "after_interval_covers_0": covers,
            "calibration_shift": shrink is not None and shrink >= share and covers}


def command_calibration(args):
    from levelkey.utils import resolve_device
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    device = resolve_device(args.device)
    manifest = json.loads(args.geometry_manifest.read_text())
    scales = tuple(sorted(set(args.scales) | {1.0}))
    reference = args.arms[0]
    network = primary_network(runs[reference], args.network)
    sweeps, selections, prepared = {}, {}, {}
    for arm, run in runs.items():
        scored = score_results(study, args.budget, arm, network) if args.checkpoint == "last" else None
        expected = {c["case"]: c for c in scored["cases"]} if scored else None
        if expected is None:
            print(f"WARNING {arm}: no score.py results, w=1 not cross-checked", flush=True)
        sweeps[arm] = cached_sweep(output_dir(study, network), arm, run / f"{args.checkpoint}.pt", network, scales,
                                   manifest, device, prepared, expected)
        selections[arm] = {key: leave_one_out(sweeps[arm], scales, key)[0] for key in ("contour_1mm", "dice")}

    def at(arm, choice):
        return {c: sweeps[arm][c][1.0 if choice is None else selections[arm][choice][c]] for c in sweeps[arm]}
    result = {"reference": reference, "network": network, "checkpoint": args.checkpoint, "scales": list(scales),
              "selection": {arm: sel for arm, sel in selections.items()},
              "means": {}, "differences": {}, "reading": {}}
    lines = [f"# C2 background-scale calibration (pct{args.budget}, {network}, {args.checkpoint}.pt, valid)", "",
             "w multiplies the V7 background probability before the argmax (w > 1 shrinks foreground). LOO = each "
             "case uses the w chosen on the other cases (primary: chosen on the contour score).", "",
             "| arm | contour w=1 | contour LOO | chosen w (cases) | bg->disc w=1 | bg->disc LOO | Dice w=1 | "
             "Dice LOO(Dice) |", "|---|---:|---:|---|---:|---:|---:|---:|"]
    for arm in args.arms:
        base, loo, loo_dice = at(arm, None), at(arm, "contour_1mm"), at(arm, "dice")
        counts = {}
        for w in selections[arm]["contour_1mm"].values():
            counts[w] = counts.get(w, 0) + 1
        result["means"][arm] = {name: {k: case_mean(v, k) for k in SUMMARY_KEYS}
                                for name, v in (("w1", base), ("loo_contour", loo), ("loo_dice", loo_dice))}
        lines.append(f"| {arm} | {fmt(case_mean(base, 'contour_1mm'))} | {fmt(case_mean(loo, 'contour_1mm'))} | "
                     + ", ".join(f"{w:g}×{n}" for w, n in sorted(counts.items()))
                     + f" | {fmt(case_mean(base, 'bg_as_disc_pct'), 2)} | {fmt(case_mean(loo, 'bg_as_disc_pct'), 2)} | "
                     f"{fmt(case_mean(base, 'dice'))} | {fmt(case_mean(loo_dice, 'dice'))} |")
    lines += ["", "| comparison | contour Δ w=1 | contour Δ after LOO | shrink | Dice Δ w=1 | Dice Δ after LOO(Dice) |",
              "|---|---|---|---:|---|---|"]
    for arm in args.arms[1:]:
        before = paired(at(reference, None), at(arm, None), "contour_1mm")
        after = paired(at(reference, "contour_1mm"), at(arm, "contour_1mm"), "contour_1mm")
        dice_before = paired(at(reference, None), at(arm, None), "dice")
        dice_after = paired(at(reference, "dice"), at(arm, "dice"), "dice")
        reading = read_calibration(before, after)
        result["differences"][arm] = {name: {x: v[x] for x in ("n", "mean", "ci", "higher")} for name, v in
                                      (("contour_w1", before), ("contour_loo", after),
                                       ("dice_w1", dice_before), ("dice_loo", dice_after))}
        result["reading"][arm] = reading
        lines.append(f"| {arm} - {reference} | {fmt_diff(before)} | {fmt_diff(after)} | "
                     f"{fmt(None if reading['shrink'] is None else 100 * reading['shrink'], 1)}% | "
                     f"{fmt_diff(dice_before)} | {fmt_diff(dice_after)} |")
    lines.append("")
    for arm, reading in result["reading"].items():
        lines.append(f"Reading {arm}: " + ("no gap at w = 1 to explain" if reading["shrink"] is None else
                     "CALIBRATION SHIFT (gap shrinks >= 50% and the interval covers 0)" if reading["calibration_shift"]
                     else "local localisation difference (calibration does not close the gap)") + ".")
    write_report(output_dir(study, network), f"c2_calibration_{args.checkpoint}", lines, result)


# ------------------------------------------------- C4 boundary probabilities ---

BAND_MM = 2.0
RELIABILITY_BINS = 10
DISTRIBUTION_BINS = 20


def boundary_band(gt_plane, sampling, band_mm=BAND_MM):
    """GT disc (classes 11-19) or background pixels within band_mm (in-plane) of the disc/background interface."""
    from scipy import ndimage as ndi
    cross = ndi.generate_binary_structure(2, 1)
    disc, background = gt_plane >= DISC_FIRST, gt_plane == 0
    interface = (disc & ndi.binary_dilation(background, cross)) | (background & ndi.binary_dilation(disc, cross))
    if not interface.any():
        return np.zeros_like(disc)
    distance = ndi.distance_transform_edt(~interface, sampling=sampling)
    return (distance <= band_mm) & (disc | background)


def roc_auc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; None without both classes."""
    from scipy.stats import rankdata
    labels = np.asarray(labels, bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def precision_recall_steps(scores, labels):
    """(precision, recall) at every distinct threshold, highest threshold first (ties grouped)."""
    order = np.argsort(-np.asarray(scores, float), kind="mergesort")
    s, y = np.asarray(scores, float)[order], np.asarray(labels, bool)[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(y)[ends]
    predicted = ends + 1
    return tp / predicted, tp / max(int(y.sum()), 1)


def average_precision(scores, labels):
    if not np.asarray(labels, bool).any():
        return None
    precision, recall = precision_recall_steps(scores, labels)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def precision_at_recall(scores, labels, target):
    """Precision at the highest threshold whose recall reaches target (None if no positives)."""
    if target is None or not np.asarray(labels, bool).any():
        return None
    precision, recall = precision_recall_steps(scores, labels)
    reached = np.flatnonzero(recall >= target - 1e-12)
    return float(precision[reached[0]]) if len(reached) else None


def probability_summary(p, y, recall_targets, argmax_disc, eps=1e-7):
    """Discrimination, calibration and distribution summaries of one set of band pixels."""
    p = np.clip(np.asarray(p, float), 0, 1)
    y = np.asarray(y, bool)
    q = np.clip(p, eps, 1 - eps)
    tp = int((argmax_disc & y).sum())
    edges = np.linspace(0, 1, RELIABILITY_BINS + 1)
    bins = np.clip(np.digitize(p, edges[1:-1]), 0, RELIABILITY_BINS - 1)
    count = np.bincount(bins, minlength=RELIABILITY_BINS)
    mean_p = np.bincount(bins, weights=p, minlength=RELIABILITY_BINS)
    observed = np.bincount(bins, weights=y.astype(float), minlength=RELIABILITY_BINS)
    distribution = {name: np.histogram(p[mask], bins=DISTRIBUTION_BINS, range=(0, 1))[0].tolist()
                    for name, mask in (("disc", y), ("background", ~y))}
    out = {"pixels": int(len(p)), "disc_pixels": int(y.sum()),
           "auroc": roc_auc(p, y), "auprc": average_precision(p, y),
           "brier": float(np.mean((p - y) ** 2)) if len(p) else None,
           "nll": float(-np.mean(np.where(y, np.log(q), np.log(1 - q)))) if len(p) else None,
           "ece": float(np.sum(np.abs(observed - mean_p)) / len(p)) if len(p) else None,
           "argmax_precision": tp / int(argmax_disc.sum()) if argmax_disc.any() else None,
           "argmax_recall": tp / int(y.sum()) if y.any() else None,
           "mean_p_disc": float(p[y].mean()) if y.any() else None,
           "mean_p_background": float(p[~y].mean()) if (~y).any() else None,
           "reliability": {"count": count.tolist(), "sum_p": mean_p.tolist(), "sum_y": observed.tolist()},
           "distribution": distribution}
    for name, target in recall_targets.items():
        out[f"precision_at_{name}"] = precision_at_recall(p, y, target)
    return out


def boundary_checkpoint(checkpoint, network, manifest, device, prepared, expected=None, band_mm=BAND_MM):
    """{case: (p_disc, y_disc, argmax_disc)} of the band pixels of one checkpoint (V7, valid)."""
    import torch
    from levelkey.cli.score import _network_outputs
    from levelkey.data.volume import reconstruct
    from levelkey.evaluation.upsample import OffsetLinear
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    from tools.edge_refiner import in_plane
    model, cfg, _ = load_model(checkpoint, device)
    seed_everything(cfg)
    key = json.dumps(cfg.to_dict(), sort_keys=True)
    if key not in prepared:
        prepared[key] = prepare_validation(cfg, split="valid")
    dataset, records = prepared[key]
    indices = {name: index for index, name in enumerate(dataset.names)}
    linear, out = OffsetLinear(), {}
    model.eval()
    with torch.inference_mode():
        for record in records:
            target, spacing = native_target(record, manifest)
            disc_p, labels = [], []
            for scores, shape, logits in _network_outputs(model, dataset, indices, record, device, network,
                                                          cfg.eval_batch_size):
                probabilities = scores.float().softmax(0) if logits else scores
                maps = linear.interpolate(probabilities, shape)
                disc_p.append(maps[DISC_FIRST:].sum(0).cpu().numpy().astype(np.float32).T.copy())
                labels.append(maps.argmax(0).cpu().numpy().astype(np.uint8).T.copy())
            layout = (record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])
            p_volume, prediction = reconstruct(disc_p, *layout), reconstruct(labels, *layout)
            if expected is not None:
                check_counts(confusion_of(prediction, target), expected[record["case"]]["classes"],
                             f"{checkpoint} {record['case']}")
            axis = record["slice_axis"]
            sampling = in_plane(spacing, axis)
            ps, ys, argmax = [], [], []
            for gt_plane, p_plane, pred_plane in zip(np.moveaxis(target, axis, 0), np.moveaxis(p_volume, axis, 0),
                                                     np.moveaxis(prediction, axis, 0)):
                band = boundary_band(gt_plane, sampling, band_mm)
                ps.append(p_plane[band])
                ys.append(gt_plane[band] >= DISC_FIRST)
                argmax.append(pred_plane[band] >= DISC_FIRST)
            out[record["case"]] = (np.concatenate(ps).astype(np.float32), np.concatenate(ys).astype(bool),
                                   np.concatenate(argmax).astype(bool))
            print(f"{checkpoint} {record['case']}", flush=True)
    del model
    return out


BOUNDARY_KEYS = ("auroc", "auprc", "precision_at_r90", "precision_at_r95", "precision_at_ref_argmax",
                 "argmax_precision", "argmax_recall", "brier", "nll", "ece", "mean_p_disc", "mean_p_background")


def read_boundary(differences, margin):
    """Pre-set: AUROC non-inferior (lower bound > -margin) and NLL and Brier worse (lower bounds > 0)."""
    auroc, nll, brier = differences["auroc"], differences["nll"], differences["brier"]
    if auroc["mean"] is None or nll["mean"] is None or brier["mean"] is None:
        return {"discrimination_not_worse": None, "calibration_worse": None, "pattern": None}
    not_worse = auroc["ci"][0] > -margin
    worse_calibration = nll["ci"][0] > 0 and brier["ci"][0] > 0
    return {"discrimination_not_worse": not_worse, "calibration_worse": worse_calibration,
            "pattern": not_worse and worse_calibration}


def command_boundary(args):
    from levelkey.utils import resolve_device
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    device = resolve_device(args.device)
    manifest = json.loads(args.geometry_manifest.read_text())
    reference = args.arms[0]
    network = primary_network(runs[reference], args.network)
    out = output_dir(study, network)
    name = args.checkpoint if args.step is None else f"step_{args.step}"
    prepared, pixels = {}, {}
    for arm, run in runs.items():
        checkpoint = resolve_checkpoint(run, args.checkpoint, args.step)
        scored = score_results(study, args.budget, arm, network) if args.step is None and args.checkpoint == "last" else None
        expected = {c["case"]: c for c in scored["cases"]} if scored else None
        pixels[arm] = boundary_checkpoint(checkpoint, network, manifest, device, prepared, expected, args.band_mm)
    cases = sorted(pixels[reference])
    targets = {c: {"r90": 0.90, "r95": 0.95, "ref_argmax": None} for c in cases}
    for c in cases:
        p, y, argmax = pixels[reference][c]
        targets[c]["ref_argmax"] = float((argmax & y).sum() / y.sum()) if y.any() else None
    per_case = {arm: {c: probability_summary(*pixels[arm][c][:2], targets[c], pixels[arm][c][2]) for c in cases}
                for arm in args.arms}
    pooled = {}
    for arm in args.arms:
        p = np.concatenate([pixels[arm][c][0] for c in cases])
        y = np.concatenate([pixels[arm][c][1] for c in cases])
        argmax = np.concatenate([pixels[arm][c][2] for c in cases])
        reference_recall = float(np.mean([t["ref_argmax"] for t in targets.values() if t["ref_argmax"] is not None]))
        pooled[arm] = probability_summary(p, y, {"r90": 0.90, "r95": 0.95, "ref_argmax": reference_recall}, argmax)
    result = {"reference": reference, "network": network, "checkpoint": name, "band_mm": args.band_mm,
              "margin": args.margin, "per_case": {arm: {c: {k: v for k, v in row.items() if k in BOUNDARY_KEYS}
                                                          for c, row in rows.items()} for arm, rows in per_case.items()},
              "pooled": pooled, "means": {}, "differences": {}, "reading": {}}
    lines = [f"# C4 boundary probabilities (pct{args.budget}, {network}, {name}, V7, valid)", "",
             f"Pixels: GT disc (11-19) or background within {args.band_mm:g} mm (in-plane, native) of the GT disc/"
             "background interface. Score = V7 probability summed over the disc classes; label = GT disc. Case "
             "means (each case's own AUROC etc.), Δ = arm - reference with case bootstrap 95% CI. precision@ref "
             f"= precision at the recall of {reference}'s argmax in the same case.", "",
             "| arm | AUROC | AUPRC | prec@R90 | prec@R95 | prec@ref | argmax prec | argmax rec | Brier | NLL | ECE | "
             "mean p (disc) | mean p (bg) |", "|---|" + "---:|" * 12]
    for arm in args.arms:
        m = {k: case_mean(per_case[arm], k) for k in BOUNDARY_KEYS}
        result["means"][arm] = m
        lines.append(f"| {arm} | " + " | ".join(fmt(m[k], 4) for k in BOUNDARY_KEYS) + " |")
    lines += ["", "| comparison | " + " | ".join(BOUNDARY_KEYS[:5]) + " | brier | nll | ece |",
              "|---|" + "---|" * 8]
    for arm in args.arms[1:]:
        d = {k: paired(per_case[reference], per_case[arm], k) for k in BOUNDARY_KEYS}
        result["differences"][arm] = {k: {x: v[x] for x in ("n", "mean", "ci", "higher")} for k, v in d.items()}
        result["reading"][arm] = read_boundary(d, args.margin)
        lines.append(f"| {arm} - {reference} | " + " | ".join(fmt_diff(d[k], 4) for k in
                     ("auroc", "auprc", "precision_at_r90", "precision_at_r95", "precision_at_ref_argmax",
                      "brier", "nll", "ece")) + " |")
    lines += ["", "## Pooled over all band pixels (descriptive)", "",
              "| arm | pixels | disc share | AUROC | AUPRC | Brier | NLL | ECE |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in args.arms:
        m = pooled[arm]
        lines.append(f"| {arm} | {m['pixels']} | {fmt(m['disc_pixels'] / max(m['pixels'], 1), 3)} | {fmt(m['auroc'], 4)} | "
                     f"{fmt(m['auprc'], 4)} | {fmt(m['brier'], 4)} | {fmt(m['nll'], 4)} | {fmt(m['ece'], 4)} |")
    lines += ["", "## Reliability (pooled; bins of p, observed disc frequency / mean p / pixels)", "",
              "| bin | " + " | ".join(args.arms) + " |", "|---|" + "---|" * len(args.arms)]
    for b in range(RELIABILITY_BINS):
        cells = []
        for arm in args.arms:
            r = pooled[arm]["reliability"]
            n = r["count"][b]
            cells.append("–" if not n else f"{r['sum_y'][b] / n:.3f} / {r['sum_p'][b] / n:.3f} / {n}")
        lines.append(f"| {b / RELIABILITY_BINS:.1f}-{(b + 1) / RELIABILITY_BINS:.1f} | " + " | ".join(cells) + " |")
    lines += ["", "## Probability distributions (pooled; share of each GT group per bin of p)", "",
              "| p | " + " | ".join(f"{arm} disc | {arm} bg" for arm in args.arms) + " |",
              "|---|" + "---:|" * (2 * len(args.arms))]
    for b in range(DISTRIBUTION_BINS):
        cells = []
        for arm in args.arms:
            for group in ("disc", "background"):
                counts = pooled[arm]["distribution"][group]
                cells.append(fmt(100 * counts[b] / max(sum(counts), 1), 2))
        lines.append(f"| {b / DISTRIBUTION_BINS:.2f}-{(b + 1) / DISTRIBUTION_BINS:.2f} | " + " | ".join(cells) + " |")
    lines.append("")
    for arm, reading in result["reading"].items():
        lines.append(f"Reading {arm}: AUROC non-inferior (lower bound > -{args.margin:g}) = "
                     f"{reading['discrimination_not_worse']}; NLL and Brier worse (both lower bounds > 0) = "
                     f"{reading['calibration_worse']} -> "
                     + ("SAME/BETTER DISCRIMINATION, WORSE CALIBRATION" if reading["pattern"] else "pattern not shown")
                     + ".")
    write_report(out, f"c4_boundary_{name}", lines, result)


# --------------------------------------------------- C5 staged calibration ---

def resolve_checkpoint(run, kind="last", step=None):
    """step_<step>.pt, or last.pt when the run's final step equals step; otherwise <kind>.pt."""
    if step is None:
        return run / f"{kind}.pt"
    path = run / f"step_{step}.pt"
    if path.exists():
        return path
    result = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
    if result.get("step") == step and (run / "last.pt").exists():
        return run / "last.pt"
    raise FileNotFoundError(f"{run}: no checkpoint for step {step}")


def command_stages(args):
    from levelkey.utils import resolve_device
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    device = resolve_device(args.device)
    manifest = json.loads(args.geometry_manifest.read_text())
    scales = tuple(sorted(set(args.scales) | {1.0}))
    reference = args.arms[0]
    network = primary_network(runs[reference], args.network)
    out = output_dir(study, network)
    per_epoch = json.loads((runs[reference] / "split.json").read_text())["steps_per_epoch"]
    stages = ([(step / per_epoch, step) for step in args.steps] if args.steps
              else [(epoch, epoch * per_epoch) for epoch in args.epochs])
    stages = [(int(e) if float(e).is_integer() else round(e, 2), s) for e, s in stages]
    prepared, sweeps = {}, {}
    for arm, run in runs.items():
        last = score_results(study, args.budget, arm, network)
        for epoch, step in stages:
            checkpoint = resolve_checkpoint(run, step=step)
            # step_<final>.pt and last.pt hold the same weights: both are checked against score.py.
            expected = ({c["case"]: c for c in last["cases"]} if last is not None and last["step"] == step else None)
            sweeps[(arm, epoch)] = cached_sweep(out, arm, checkpoint, network, scales, manifest, device, prepared,
                                                expected)
    result = {"reference": reference, "network": network, "scales": list(scales), "steps_per_epoch": per_epoch,
              "stages": [{"epoch": e, "step": s} for e, s in stages], "arms": {}, "differences": {}}
    lines = [f"# C5 staged calibration (pct{args.budget}, {network}, V7, valid)", "",
             "Per stage, each arm's background scale w: best = highest mean contour over all valid cases (in-sample, "
             "descriptive); LOO = each case uses the w chosen on the other cases. Fixed-w table: the same w for "
             "every arm. Contour = 1 mm disc contour match (%).", "",
             "| epoch | step | " + " | ".join(f"{a} best w | {a} contour w=1 | {a} contour LOO" for a in args.arms) + " |",
             "|---:|---:|" + "---|---:|---:|" * len(args.arms)]
    for epoch, step in stages:
        cells = []
        for arm in args.arms:
            sweep = sweeps[(arm, epoch)]
            means = [case_mean({c: v[w] for c, v in sweep.items()}, "contour_1mm") for w in scales]
            best = scales[int(np.nanargmax(np.array(means, dtype=float)))]
            chosen = leave_one_out(sweep, scales, "contour_1mm")[0]
            loo = {c: sweep[c][chosen[c]] for c in sweep}
            result["arms"].setdefault(arm, {})[str(epoch)] = {
                "best_w": best, "contour_by_w": dict(zip(map(str, scales), means)),
                "contour_w1": case_mean({c: v[1.0] for c, v in sweep.items()}, "contour_1mm"),
                "contour_loo": case_mean(loo, "contour_1mm"), "loo_chosen": chosen}
            r = result["arms"][arm][str(epoch)]
            cells += [f"{best:g}", fmt(r["contour_w1"]), fmt(r["contour_loo"])]
        lines.append(f"| {epoch} | {step} | " + " | ".join(cells) + " |")
    for arm in args.arms[1:]:
        lines += ["", f"## {arm} - {reference}: contour Δ by stage", "",
                  "| epoch | Δ w=1 | Δ after LOO | shrink | calibration shift | "
                  + " | ".join(f"Δ w={w:g}" for w in scales) + " |", "|---:|---|---|---:|---|" + "---|" * len(scales)]
        result["differences"][arm] = {}
        for epoch, _ in stages:
            ref, oth = sweeps[(reference, epoch)], sweeps[(arm, epoch)]
            ref_loo = {c: ref[c][w] for c, w in leave_one_out(ref, scales, "contour_1mm")[0].items()}
            oth_loo = {c: oth[c][w] for c, w in leave_one_out(oth, scales, "contour_1mm")[0].items()}
            before = paired({c: v[1.0] for c, v in ref.items()}, {c: v[1.0] for c, v in oth.items()}, "contour_1mm")
            after = paired(ref_loo, oth_loo, "contour_1mm")
            fixed = {w: paired({c: v[w] for c, v in ref.items()}, {c: v[w] for c, v in oth.items()}, "contour_1mm")
                     for w in scales}
            reading = read_calibration(before, after)
            result["differences"][arm][str(epoch)] = {
                "w1": {x: before[x] for x in ("n", "mean", "ci", "higher")},
                "loo": {x: after[x] for x in ("n", "mean", "ci", "higher")},
                "fixed": {str(w): {x: v[x] for x in ("mean", "ci")} for w, v in fixed.items()}, "reading": reading}
            lines.append(f"| {epoch} | {fmt_diff(before)} | {fmt_diff(after)} | "
                         f"{fmt(None if reading['shrink'] is None else 100 * reading['shrink'], 1)}% | "
                         f"{reading['calibration_shift']} | " + " | ".join(fmt(v["mean"], 3, True) for v in fixed.values())
                         + " |")
    lines += ["", "Reading per stage as in C2: the gap shrinks >= 50% after LOO and its interval covers 0 -> "
              "calibration shift at that stage. Fixed-w columns show whether one common w closes the gap at "
              "every stage. 'best w' is chosen on the same cases it is reported on."]
    write_report(out, "c5_stages", lines, result)


# ---------------------------------------------------------------- C3 train ---

def prepare_train(cfg, cases):
    """Train-split dataset + audited native records for the given whole cases (hidden labels allowed)."""
    from levelkey.data.dataset import SpiderSliceDataset
    from levelkey.data.volume import group_complete_slices
    from levelkey.evaluation.volumes import _audit_raw_case
    dataset = SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, augment=False, seed=cfg.seed,
                                 slice_context=cfg.slice_context)
    groups = group_complete_slices(dataset.names)
    missing = sorted(set(cases) - set(groups))
    if missing:
        raise ValueError(f"Training cases without a complete slice set: {missing[:5]}")
    volume_root = getattr(cfg, "volume_root", None) or Path(cfg.root_path).parent / "mha"
    records = [_audit_raw_case(cfg.root_path, volume_root, "train", case, groups[case]) for case in cases]
    if cfg.reference_condition != "none":
        from levelkey.data.case_context import verify_dataset_geometry
        from levelkey.data.reference_cache import ReferencePredictionCache
        from levelkey.utils import file_hash
        teacher_hash = file_hash(cfg.reference_teacher)
        if cfg.reference_teacher_sha256 and teacher_hash != cfg.reference_teacher_sha256:
            raise ValueError("Frozen reference teacher changed")
        _, dataset.reference_geometry = verify_dataset_geometry(dataset, cfg.context_geometry_manifest)
        dataset.reference_cache = ReferencePredictionCache(Path(cfg.reference_cache) / "train", dataset, teacher_hash)
    return dataset, records


def command_train(args):
    import torch
    from levelkey.cli.score import ceiling_case, predict_case
    from levelkey.training.engine import load_model
    from levelkey.utils import file_hash, resolve_device, seed_everything
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    device = resolve_device(args.device)
    manifest = json.loads(args.geometry_manifest.read_text())
    reference = args.arms[0]
    network = primary_network(runs[reference], args.network)
    split = json.loads((runs[reference] / "split.json").read_text())
    groups = {"labelled": sorted(split["labeled_cases"])}
    if args.include_unlabeled:
        groups["unlabelled"] = sorted(split["unlabeled_cases"])
    if args.max_cases:
        groups = {name: cases[:args.max_cases] for name, cases in groups.items()}
    cases = [c for group in groups.values() for c in group]
    out = output_dir(study, network)
    scores, ceiling, prepared = {}, {}, None
    ceiling_path = out / "cache" / "train" / "ceiling.json"
    if ceiling_path.exists():
        ceiling = json.loads(ceiling_path.read_text())
    for arm, run in runs.items():
        checkpoint = run / f"{args.checkpoint}.pt"
        digest = file_hash(checkpoint)
        path = out / "cache" / "train" / f"{arm}_{args.checkpoint}.json"
        payload = cached(path, digest)
        todo = cases if payload is None else [c for c in cases if c not in payload["cases"]]
        if payload is None:
            payload = {"arm": arm, "checkpoint": args.checkpoint, "checkpoint_sha256": digest,
                       "network": network, "cases": {}}
        if todo or any(c not in ceiling for c in cases):
            model, cfg, _ = load_model(checkpoint, device)
            seed_everything(cfg)
            if prepared is None:
                dataset, records = prepare_train(cfg, cases)
                prepared = (dataset, {r["case"]: r for r in records})
            dataset, records = prepared
            indices = {name: index for index, name in enumerate(dataset.names)}
            model.eval()
            with torch.inference_mode():
                for case in cases:
                    record = records[case]
                    target, spacing = native_target(record, manifest, "train")
                    if case in todo:
                        prediction = predict_case(model, dataset, indices, record, device, network,
                                                  cfg.eval_batch_size, (METHOD,))[METHOD]
                        payload["cases"][case] = case_metrics(prediction, target, spacing, record["slice_axis"])[0]
                    if case not in ceiling:
                        upper = ceiling_case(dataset, record, cfg.image_size, METHOD)
                        ceiling[case] = case_metrics(upper, target, spacing, record["slice_axis"])[0]
                    print(f"{arm} {case}", flush=True)
            del model
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, allow_nan=False))
            ceiling_path.write_text(json.dumps(ceiling, allow_nan=False))
        scores[arm] = payload["cases"]
    result = {"reference": reference, "network": network, "checkpoint": args.checkpoint,
              "groups": groups, "means": {}, "differences": {}, "reading": {}}
    lines = [f"# C3 training cases (pct{args.budget}, {network}, {args.checkpoint}.pt, V7)", "",
             "Unlabelled cases (if any) are scored against their hidden labels for this diagnosis only.", ""]
    for name, members in groups.items():
        pick = lambda values: {c: values[c] for c in members if c in values}
        lines += [f"## {name} ({len(members)} cases)", "",
                  "| arm | Dice | disc Dice | contour | bg->disc | disc precision | disc recall |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        result["means"][name] = {}
        for arm, values in list(scores.items()) + [("ceiling", ceiling)]:
            m = {k: case_mean(pick(values), k) for k in SUMMARY_KEYS}
            result["means"][name][arm] = m
            lines.append(f"| {arm} | {fmt(m['dice'])} | {fmt(m['disc_dice'])} | {fmt(m['contour_1mm'])} | "
                         f"{fmt(m['bg_as_disc_pct'], 2)} | {fmt(m['disc_precision'])} | {fmt(m['disc_recall'])} |")
        lines += ["", "| comparison | Dice Δ | contour Δ | contour higher | bg->disc Δ |", "|---|---|---|---:|---|"]
        result["differences"][name] = {}
        for arm in args.arms[1:]:
            d = {k: paired(pick(scores[reference]), pick(scores[arm]), k) for k in ("dice", "contour_1mm", "bg_as_disc_pct")}
            result["differences"][name][arm] = {k: {x: v[x] for x in ("n", "mean", "ci", "higher")} for k, v in d.items()}
            lines.append(f"| {arm} - {reference} | {fmt_diff(d['dice'])} | {fmt_diff(d['contour_1mm'])} | "
                         f"{d['contour_1mm']['higher']}/{d['contour_1mm']['n']} | {fmt_diff(d['bg_as_disc_pct'])} |")
            if name == "labelled":
                gap = d["contour_1mm"]["mean"]
                room = (None if result["means"][name]["ceiling"]["contour_1mm"] is None else
                        result["means"][name]["ceiling"]["contour_1mm"] - result["means"][name][reference]["contour_1mm"])
                result["reading"][arm] = {"no_labelled_gap": gap is not None and gap >= -0.1,
                                          "reference_room_to_ceiling": room, "low_sensitivity": room is not None and room < 1}
        lines.append("")
    for arm, reading in result["reading"].items():
        lines.append(f"Reading {arm} (labelled): " + ("contour Δ >= -0.1 -> no gap where the supervised gradient acts"
                     if reading["no_labelled_gap"] else "gap present on the labelled training cases")
                     + (f"; WARNING {reference} is within {reading['reference_room_to_ceiling']:.2f} contour points of "
                        "the ceiling (low sensitivity)" if reading["low_sensitivity"] else "") + ".")
    write_report(out, f"c3_train_{args.checkpoint}", lines, result)


# --------------------------------------------------------------------- main ---

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, inference=True):
        p.add_argument("--study", type=Path, required=True)
        p.add_argument("--budget", type=int, default=10)
        p.add_argument("--arms", nargs="+", default=["B", "O", "O-shuffle"], help="first arm = reference")
        if inference:
            p.add_argument("--network", choices=("teacher1", "student1"), help="default: the run's primary network")
            p.add_argument("--device", default="auto")
            p.add_argument("--geometry-manifest", type=Path,
                           default=ROOT / "data/spider_image_geometry_manifest.json")
    logs = sub.add_parser("logs", help="C0 paired training-log comparison")
    common(logs, inference=False)
    logs.add_argument("--window", type=int, default=430)
    logs.add_argument("--ramp-end", type=int, default=3000)
    logs.add_argument("--threshold", type=float, default=1.005)
    logs.add_argument("--identical-until", type=int, default=1800, help="last step before the auxiliary loss")
    trajectory = sub.add_parser("trajectory", help="C1 step checkpoints on valid")
    common(trajectory)
    trajectory.add_argument("--steps", type=int, nargs="+", help="default: every common step_*.pt")
    trajectory.add_argument("--ramp-end", type=int, default=3000)
    trajectory.add_argument("--early-by", type=int, default=5160)
    trajectory.add_argument("--late-from", type=int, default=10320)
    trajectory.add_argument("--late", type=int, default=3, help="reference checkpoints used for the noise proxy")
    trajectory.add_argument("--identical-until", type=int, default=1800)
    calibration = sub.add_parser("calibration", help="C2 per-arm background scale, LOO")
    common(calibration)
    calibration.add_argument("--checkpoint", choices=("last", "best"), default="last")
    calibration.add_argument("--scales", type=float, nargs="+", default=list(SCALES))
    boundary = sub.add_parser("boundary", help="C4 boundary-band probabilities: discrimination and calibration")
    common(boundary)
    boundary.add_argument("--checkpoint", choices=("last", "best"), default="last")
    boundary.add_argument("--step", type=int, help="score step_<step>.pt instead of --checkpoint")
    boundary.add_argument("--band-mm", type=float, default=BAND_MM)
    boundary.add_argument("--margin", type=float, default=0.005, help="AUROC non-inferiority margin")
    stages = sub.add_parser("stages", help="C5 C2 at several epochs, LOO and fixed w")
    common(stages)
    stages.add_argument("--epochs", type=int, nargs="+", default=[40, 60, 80, 120, 180, 200])
    stages.add_argument("--scales", type=float, nargs="+", default=list(SCALES))
    stages.add_argument("--steps", type=int, nargs="+", help="explicit steps instead of --epochs")
    train = sub.add_parser("train", help="C3 training cases")
    common(train)
    train.add_argument("--checkpoint", choices=("last", "best"), default="last")
    train.add_argument("--include-unlabeled", action="store_true",
                       help="also score the unlabelled training cases against their hidden labels (diagnosis only)")
    train.add_argument("--max-cases", type=int, help="first N cases per group (quick look)")
    args = parser.parse_args(argv)
    if len(args.arms) < 2:
        parser.error("Need a reference arm and at least one other arm")
    {"logs": command_logs, "trajectory": command_trajectory,
     "calibration": command_calibration, "boundary": command_boundary, "stages": command_stages,
     "train": command_train}[args.command](args)


if __name__ == "__main__":
    main()
