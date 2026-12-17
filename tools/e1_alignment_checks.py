"""Zero-training checks C0-C6 for the E1 disc-alignment study (B / O / O-shuffle).

Nothing here trains or updates a network. Valid and train cases only; never the test split.

    STUDY=outputs/disc_alignment_pct10_s42_20261215
    MANIFEST=data/spider_image_geometry_manifest.json
    python tools/e1_alignment_checks.py logs        --study "$STUDY"
    python tools/e1_alignment_checks.py trajectory  --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py calibration --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py boundary    --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py stages      --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py train       --study "$STUDY" --geometry-manifest "$MANIFEST" --device cuda:0
    python tools/e1_alignment_checks.py pseudo      --study "$STUDY" --device cuda:0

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
pseudo (C6)      Training pseudo labels against the hidden labels of the unlabelled slices on the training 224
                 grid (diagnosis only). Per stage (epochs 40 60 80 120 180 200) the checkpoint's model,
                 optimizer and torch RNG are restored and the run's own train_step is executed again on that
                 epoch's batches (in memory; nothing is written back). Before each step the EMA teacher's pseudo
                 labels are rebuilt as reference_step.py builds them (weak view, F1 tissue anchor, CutMix
                 routing, foreground p >= confidence, background p >= background_confidence), and every step is
                 compared with metrics.jsonl (loss, gradient norm, per-class predicted / selected counts,
                 reference slices). The final checkpoint and --frozen keep one teacher: only the first batch is
                 then exact. Counts before the filter, after confidence, after the anchor and after both, in
                 the image, the GT disc/background band and the any-class band (--band-px); wrong pixels by
                 type; wrong pixels with p >= .95 / .99; loss-weighted error; precision at the reference arm's
                 selected count (matched coverage); purity of the disc-alignment regions.
                 Pre-set reading: disc-band error of the selected pixels and wrong p >= .95 selected pixels per
                 image both higher (lower bound > 0) at epochs 60 and 80 -> more confident wrong feedback at
                 the reversal; then matched precision lower -> teacher ranking, else the threshold.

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


# ------------------------------------------------------ C6 pseudo-label errors ---

PSEUDO_SETS = ("all", "confident", "anchored", "selected")
PSEUDO_REGIONS = ("image", "disc_band", "any_band")
PSEUDO_COUNTS = ("pixels", "wrong", "bg_as_fg", "fg_as_bg", "wrong_tissue", "wrong_level", "bg_as_disc",
                 "disc_as_bg", "disc_level", "pred_disc", "gt_disc", "weight", "weighted_wrong",
                 "wrong_c95", "wrong_c99", "pred_fg")
RANK_REGIONS = ("image", "disc_band")
Z_LOW, Z_HIGH, Z_BINS = -0.5, 12.0, 2500
PURITY_FIELDS = ("pixels", "correct", "background", "other_disc")
LOG_STRICT = ("loss", "supervised_s1", "unsupervised_s1", "grad_norm_s1", "predicted_pixels_per_class_s1",
              "selected_pixels_per_class_s1", "reference_names", "reference_indices")
LOG_TEACHER = ("predicted_pixels_per_class_s1", "selected_pixels_per_class_s1", "reference_names",
               "anchor_excluded_selected_pixels_per_class")
C6_VERSION = 1
FAMILY_TABLE = (0,) + (1,) * 9 + (2,) + (3,) * 9     # = levelkey.data.tissue_anchor.FAMILY (unit-tested)


def base_dataset(dataset):
    """The SpiderSliceDataset under the reference / tissue-anchor wrappers."""
    from levelkey.data.dataset import SpiderSliceDataset
    for _ in range(8):
        if isinstance(dataset, SpiderSliceDataset):
            return dataset
        fields = vars(dataset)
        dataset = fields.get("inner", fields.get("base"))
    raise ValueError("Could not find the slice dataset under the training wrappers")


def hidden_label(base, index):
    """The label the training grid would carry for slice `index` if it were labelled: 224 nearest resize, then
    the sample's own affine (SeedSequence(seed, epoch, index), so the same geometry as its image)."""
    import torch
    import torch.nn.functional as F
    from levelkey.data.dataset import _read_transposed
    label = _read_transposed(base.root / "label" / base.names[index], torch.long)
    label = F.interpolate(label[None, None].float(), size=base.image_size, mode="nearest")[0, 0].long()
    if base.augment:
        _, label = base._geometry(torch.zeros(1, *base.image_size), label, index)
    return label


def interface_bands(gt, radius):
    """gt (N, H, W) int -> (disc_band, any_band) bool, Chebyshev radius in grid pixels.
    disc_band: GT disc pixels within `radius` of GT background and GT background within `radius` of GT disc.
    any_band: pixels whose (2r+1)^2 window holds more than one GT class."""
    import torch
    import torch.nn.functional as F
    gt = torch.as_tensor(gt)
    if radius < 1:
        raise ValueError("radius must be >= 1 pixel")
    k = 2 * radius + 1
    dilate = lambda m: F.max_pool2d(m[:, None].float(), k, 1, radius)[:, 0] > 0
    disc, bg = gt >= DISC_FIRST, gt == 0
    disc_band = (disc & dilate(bg)) | (bg & dilate(disc))
    g = gt[:, None].float()
    high = F.max_pool2d(g, k, 1, radius)[:, 0]
    low = -F.max_pool2d(-g, k, 1, radius)[:, 0]
    return disc_band, high != low


def route(values, donor, mask):
    """CutMix routing of per-pixel values (N, H, W): the mixed-in rectangle takes the donor sample's values."""
    import torch
    return torch.where(mask[:, 0] > 0, values[donor], values)


def rank_bins(neg_logp):
    """Certainty score z = -log10(-log p_max) (p_max = teacher argmax probability, float64) -> histogram bin."""
    z = -np.log10(np.clip(neg_logp, 1e-300, None))
    return np.clip(((z - Z_LOW) / (Z_HIGH - Z_LOW) * Z_BINS).astype(np.int64), 0, Z_BINS - 1)


def pseudo_statistics(label, certainty, gt, keep, bands, neg_logp, source, n, cfg):
    """Counts per source sample of the pixels that enter (or are kept out of) the pseudo-label loss.

    All arrays are after CutMix routing (N, H, W); `source` = the sample each pixel came from.
    Returns counts (n, sets, regions, quantities) and rank histogram (n, rank regions, fg, wrong, bins)."""
    label, gt, source = (np.asarray(x, np.int64) for x in (label, gt, source))
    certainty = np.asarray(certainty)
    keep = np.asarray(keep, bool)
    family = np.asarray(FAMILY_TABLE)
    fg = label != 0
    gate = np.where(fg, certainty >= cfg.confidence, certainty >= cfg.background_confidence)
    sets = (np.ones_like(fg), gate, keep, gate & keep)
    wrong = label != gt
    gt_fg = gt != 0
    weight = np.where(fg, 1.0, cfg.background_weight)
    quantities = (np.ones_like(fg), wrong, (gt == 0) & fg, gt_fg & ~fg,
                  gt_fg & fg & (family[label] != family[gt]), gt_fg & fg & (family[label] == family[gt]) & wrong,
                  (gt == 0) & (label >= DISC_FIRST), (gt >= DISC_FIRST) & (label == 0),
                  (gt >= DISC_FIRST) & (label >= DISC_FIRST) & wrong, label >= DISC_FIRST, gt >= DISC_FIRST,
                  weight, weight * wrong, wrong & (certainty >= 0.95), wrong & (certainty >= 0.99), fg)
    regions = (np.ones_like(fg),) + tuple(np.asarray(b, bool) for b in bands)
    counts = np.zeros((n, len(PSEUDO_SETS), len(PSEUDO_REGIONS), len(PSEUDO_COUNTS)))
    for s, chosen in enumerate(sets):
        for r, region in enumerate(regions):
            m = chosen & region
            for q, values in enumerate(quantities):
                counts[:, s, r, q] = np.bincount(source[m], weights=values[m].astype(float), minlength=n)[:n]
    bins = rank_bins(np.asarray(neg_logp))
    histogram = np.zeros((n, len(RANK_REGIONS), 2, 2, Z_BINS), np.int64)
    for r, region in enumerate(regions[:len(RANK_REGIONS)]):
        m = keep & region
        index = ((source[m] * 2 + fg[m]) * 2 + wrong[m]) * Z_BINS + bins[m]
        histogram[:, r] = np.bincount(index, minlength=n * 4 * Z_BINS).reshape(n, 2, 2, Z_BINS)
    return counts, histogram


def region_purity(teacher, anchor_disc, gt, min_pixels=64):
    """Disc-alignment regions (teacher class 11+k >= .80 & anchor_disc slot k, >= min_pixels): pixels whose GT is
    that disc / background / another disc, per sample. Grade availability is not applied here."""
    region = (np.asarray(teacher)[:, DISC_FIRST:DISC_FIRST + 5] >= 0.80) & np.asarray(anchor_disc, bool)
    gt = np.asarray(gt)
    out = np.zeros((len(gt), len(PURITY_FIELDS)))
    for i in range(len(gt)):
        for k in range(5):
            m = region[i, k]
            if m.sum() < min_pixels:
                continue
            g = gt[i][m]
            out[i] += (m.sum(), (g == DISC_FIRST + k).sum(), (g == 0).sum(),
                       ((g >= DISC_FIRST) & (g != DISC_FIRST + k)).sum())
    return out


def mirror_pseudo_labels(teacher_network, batch, cfg, device, step):
    """The pseudo-label path of levelkey/training/reference_step.py, without the student."""
    import torch
    from levelkey.data.tissue_anchor import anchor_keep, route_keep
    from levelkey.training.augment import aligned_cutmix
    if cfg.pseudo_ruler != "none":
        raise ValueError("C6 mirrors pseudo_ruler=none only")
    labeled = batch["is_labeled"].bool()
    unlabeled = (~labeled).to(device)
    image = batch["image"].to(device)
    reference = {k: batch["reference_" + k].to(device) for k in ("image", "probabilities", "si", "valid")}
    if cfg.reference_sources in ("neighbors", "case_neighbors"):
        for k in ("neighbor_image", "neighbor_probabilities", "neighbor_valid"):
            reference[k] = batch["reference_" + k].to(device)
    with torch.no_grad():
        logits = teacher_network(image[unlabeled], reference={k: v[unlabeled] for k, v in reference.items()})
        target = logits.softmax(1)
        neg_logp = -logits.double().log_softmax(1).max(1).values
        keep, anchor_metrics = None, {}
        if cfg.pseudo_anchor != "none":
            keep, anchor_metrics = anchor_keep(target, batch["anchor_tissue"].to(device)[unlabeled], cfg)
    seed = cfg.seed + step * 104729
    _, mixed, donor, mask = aligned_cutmix(image[unlabeled], target, seed + 17, cfg.cutmix_probability,
                                           return_routing=True)
    keep_routed = (torch.ones(mixed.shape[0], *mixed.shape[2:], dtype=torch.bool, device=device) if keep is None
                   else route_keep(keep, donor, mask))
    certainty, label = mixed.max(1)
    fg = label != 0
    selected = torch.where(fg, certainty >= cfg.confidence, certainty >= cfg.background_confidence) & keep_routed
    per_class = lambda m: [int((label[m] == c).sum()) for c in range(mixed.shape[1])]
    counts = {"predicted_pixels_per_class_s1": per_class(torch.ones_like(fg)),
              "selected_pixels_per_class_s1": per_class(selected)}
    if anchor_metrics:
        counts["anchor_excluded_selected_pixels_per_class"] = anchor_metrics["anchor_excluded_selected_pixels_per_class"]
    return dict(target=target, mixed=mixed, label=label, certainty=certainty, keep=keep_routed, donor=donor,
                mask=mask, neg_logp=route(neg_logp, donor, mask), counts=counts, mixed_step=bool(mask.any()))


def log_compare(entry, values, fields):
    if entry is None:
        return ["<no log line>"]
    return [f for f in fields if f in values and (f not in entry or entry[f] != values[f])]


def expected_split(cfg, split):
    """split.json as engine.run_experiment writes it: the disc-alignment arms add one entry after the
    DiscAlignment head is built (DiscAlignment itself reads the split without it)."""
    if cfg.disc_alignment == "none":
        return split
    return dict(split, disc_alignment=dict(arm=cfg.disc_alignment, targets_sha256=cfg.disc_targets_sha256,
                                           levels=[1, 2, 3, 4, 5], train_only=True))


def replay_epoch(run, start, per_epoch, args, device):
    """Replay the batches from checkpoint step `start` to the end of its epoch (or --batches).

    Default: the run's own train_step is executed again from the checkpoint's model, optimizer and torch RNG
    (as engine.run_experiment resumes), so each batch is pseudo-labelled by exactly the EMA teacher of that
    training step; every step is compared with metrics.jsonl. Nothing is written back to the run.
    --frozen, or a checkpoint at the final step, keeps the checkpoint teacher for all batches."""
    import torch
    from torch.utils.data import DataLoader
    from levelkey.config import ExperimentConfig
    from levelkey.data.dataset import _case_id, build_training_data
    from levelkey.data.tissue_anchor import TissueAnchorDataset
    from levelkey.models.unet import StudentTeacherSystem
    from levelkey.training.engine import make_optimizer, train_step
    from levelkey.utils import file_hash, seed_everything
    checkpoint = resolve_checkpoint(run, step=start)
    print(f"C6 {run.name} step {start}: replaying", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ExperimentConfig.from_dict(payload["config"]).validate()
    if payload["step"] != start:
        raise ValueError(f"{checkpoint}: step {payload['step']} != {start}")
    seed_everything(cfg)
    training, sampler, split = build_training_data(cfg)
    if expected_split(cfg, split) != json.loads((run / "split.json").read_text()):
        raise ValueError(f"{run}: training split differs from split.json")
    if len(sampler) != per_epoch:
        raise ValueError("steps_per_epoch differs between arms")
    base = base_dataset(training)
    index_of = {name: i for i, name in enumerate(base.names)}
    if isinstance(training, TissueAnchorDataset):
        training.disc_alignment = True        # adds anchor_disc for the purity table; other fields unchanged
    model = StudentTeacherSystem(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    replaying = not args.frozen and start < cfg.max_steps
    optimizer = alignment = None
    if replaying:
        optimizer = make_optimizer(model, cfg)
        if cfg.disc_alignment != "none":
            from levelkey.training.disc_alignment import DiscAlignment
            alignment = DiscAlignment(cfg, split, device)
            optimizer.add_param_group({"params": alignment.head.parameters()})
            alignment.head.load_state_dict(payload["disc_head"], strict=True)
            alignment.empty_steps = payload["disc_empty_steps"]
        optimizer.load_state_dict(payload["optimizer"])
        torch.set_rng_state(payload["torch_rng"].cpu())
    del payload
    log, _ = read_train_log(run)
    epoch, offset = divmod(start, per_epoch)
    training.set_epoch(epoch)
    sampler.set_epoch(epoch)
    loader = DataLoader(training, batch_sampler=sampler, num_workers=0,
                        generator=torch.Generator().manual_seed(cfg.seed + epoch))
    cases, images, counts, histograms, purity = [], {}, {}, {}, {}
    fidelity = {"mode": "replay" if replaying else "frozen", "steps": [], "first_mismatch": None,
                "mirror_mismatches": 0}
    names_trace = []
    replayed = 0
    for b, batch in enumerate(loader):
        if b < offset:
            continue
        if args.batches and replayed >= args.batches:
            break
        step = start + replayed
        labeled = batch["is_labeled"].bool()
        names = list(batch["file_name"])
        names_trace.append(names)
        gt_all = torch.stack([hidden_label(base, index_of[n]) for n in names])
        if not torch.equal(gt_all[labeled], batch["label"][labeled]):
            raise AssertionError(f"step {step + 1}: hidden-label path differs from the batch's labelled targets")
        mirror = mirror_pseudo_labels(model.teachers[0], batch, cfg, device, step)
        gt = gt_all[~labeled]
        disc_band, any_band = interface_bands(gt, args.band_px)
        cpu = lambda t: t.detach().cpu()
        donor, mask = cpu(mirror["donor"]), cpu(mirror["mask"])
        source = route(torch.arange(len(gt))[:, None, None].expand_as(gt), donor, mask)
        c, h = pseudo_statistics(cpu(mirror["label"]).numpy(), cpu(mirror["certainty"]).numpy(),
                                 route(gt, donor, mask).numpy(), cpu(mirror["keep"]).numpy(),
                                 (route(disc_band, donor, mask).numpy(), route(any_band, donor, mask).numpy()),
                                 cpu(mirror["neg_logp"]).numpy(), source.numpy(), len(gt), cfg)
        p = (region_purity(cpu(mirror["target"]).numpy(), batch["anchor_disc"][~labeled].numpy(), gt.numpy())
             if "anchor_disc" in batch and not mirror["mixed_step"] else np.zeros((len(gt), len(PURITY_FIELDS))))
        teacher_counts, mixed_step = mirror["counts"], mirror["mixed_step"]
        del mirror                                   # free the teacher outputs before the training step
        for i, name in enumerate(n for n, l in zip(names, labeled.tolist()) if not l):
            case = _case_id(name)
            if case not in counts:
                cases.append(case)
                counts[case] = np.zeros(c.shape[1:])
                histograms[case] = np.zeros(h.shape[1:], np.int64)
                purity[case] = np.zeros(len(PURITY_FIELDS))
                images[case] = 0
            counts[case] += c[i]
            histograms[case] += h[i]
            purity[case] += p[i]
            images[case] += 1
        entry = log.get(step + 1)
        record = {"step": step + 1, "mixed": mixed_step}
        if replaying:
            lr = cfg.base_lr * (1 - step / cfg.max_steps) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = lr
            metrics = train_step(model, optimizer, batch, cfg, device, step, alignment)
            mirror_bad = log_compare(metrics, teacher_counts, LOG_TEACHER)
            if mirror_bad:
                fidelity["mirror_mismatches"] += 1
                raise AssertionError(f"step {step + 1}: C6 pseudo-label mirror differs from train_step in {mirror_bad}")
            record["log_mismatch"] = log_compare(entry, metrics, LOG_STRICT + ("anchor_excluded_selected_pixels_per_class",))
        else:
            values = dict(teacher_counts, reference_names=list(batch["reference_name"]))
            record["log_mismatch"] = log_compare(entry, values, LOG_TEACHER)
            record["teacher_exact"] = replayed == 0
        if record["log_mismatch"] and fidelity["first_mismatch"] is None:
            fidelity["first_mismatch"] = record
        fidelity["steps"].append(record)
        replayed += 1
    if not replayed:
        raise ValueError(f"{run}: no batches replayed from step {start}")
    end = start + replayed
    fidelity["end_step"] = end
    fidelity["steps_matching_log"] = sum(not r["log_mismatch"] for r in fidelity["steps"])
    fidelity["first_batch_matches_log"] = not fidelity["steps"][0]["log_mismatch"]
    if replaying and (run / f"step_{end}.pt").exists():
        saved = torch.load(run / f"step_{end}.pt", map_location="cpu", weights_only=True)["model"]
        state = model.state_dict()
        fidelity["end_checkpoint_identical"] = all(torch.equal(state[k].cpu(), saved[k]) for k in saved)
        del state, saved
    import gc
    import hashlib
    del model, optimizer, alignment, batch, loader
    gc.collect()
    if device.type == "cuda":
        fidelity["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2 ** 30
        torch.cuda.empty_cache()
    print(f"C6 {run.name} step {start}: {replayed} batches, {fidelity['steps_matching_log']} == metrics.jsonl"
          + (f", peak reserved {fidelity['peak_reserved_gib']:.2f} GiB" if "peak_reserved_gib" in fidelity else ""),
          flush=True)
    trace = hashlib.sha256(json.dumps(names_trace).encode()).hexdigest()
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint), "epoch": epoch,
            "start_step": start, "batches": replayed, "names_sha256": trace, "fidelity": fidelity,
            "strict": replaying and fidelity["steps_matching_log"] == replayed,
            "cases": cases, "images": images, "counts": counts, "histograms": histograms, "purity": purity}


def cached_replay(out, arm, run, start, per_epoch, args, device):
    import torch
    from levelkey.utils import file_hash
    directory = out / "cache" / "pseudo" / arm
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"step_{start}_r{args.band_px}_b{args.batches or 0}_{'frozen' if args.frozen else 'replay'}"
    checkpoint_sha = file_hash(resolve_checkpoint(run, step=start))
    meta = cached(stem.with_suffix(".json"), checkpoint_sha)
    if meta is not None and meta.get("version") == C6_VERSION and stem.with_suffix(".npz").exists():
        arrays = np.load(stem.with_suffix(".npz"))
        cases = meta["cases"]
        meta["counts"] = dict(zip(cases, arrays["counts"]))
        meta["histograms"] = dict(zip(cases, arrays["histograms"]))
        meta["purity"] = dict(zip(cases, arrays["purity"]))
        return meta
    result = replay_epoch(run, start, per_epoch, args, device)
    cases = result["cases"]
    np.savez_compressed(stem.with_suffix(".npz"), counts=np.stack([result["counts"][c] for c in cases]),
                        histograms=np.stack([result["histograms"][c] for c in cases]),
                        purity=np.stack([result["purity"][c] for c in cases]))
    meta = {k: v for k, v in result.items() if k not in ("counts", "histograms", "purity")}
    stem.with_suffix(".json").write_text(json.dumps(dict(meta, version=C6_VERSION), indent=1))
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return result


def ratio_difference(num_a, den_a, num_b, den_b, draws=10000, seed=0):
    """(sum num_b / sum den_b) - (sum num_a / sum den_a) over the same cases; case-bootstrap 95% interval."""
    arrays = [np.asarray(x, float) for x in (num_a, den_a, num_b, den_b)]
    n = len(arrays[0])
    point = lambda na, da, nb, db: nb / db - na / da
    if n == 0 or arrays[1].sum() == 0 or arrays[3].sum() == 0:
        return {"mean": None, "ci": [None, None], "n": n}
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = point(*(x.sum() for x in arrays))
        if n < 2:
            return {"mean": float(mean), "ci": [float(mean), float(mean)], "n": n}
        idx = np.random.default_rng(seed).integers(0, n, (draws, n))
        sums = [x[idx].sum(1) for x in arrays]
        values = point(*sums)
    values = values[np.isfinite(values)]
    low, high = np.percentile(values, [2.5, 97.5]) if len(values) else (np.nan, np.nan)
    return {"mean": float(mean), "ci": [float(low), float(high)], "n": n}


def matched_counts(histogram, budget):
    """Per-case (kept, wrong) at a global certainty threshold that keeps `budget` pixels in total.

    histogram (cases, 2 [right, wrong], bins). Pixels are taken from the most certain bin down; the threshold bin
    is taken fractionally (expected value under random tie-breaking)."""
    h = np.asarray(histogram, float)
    total = h.sum((0, 1))
    above = np.cumsum(total[::-1])[::-1]          # pixels in bins >= b
    if budget <= 0 or total.sum() == 0:
        return np.zeros(len(h)), np.zeros(len(h)), 0.0
    budget = min(budget, total.sum())
    candidates = np.nonzero(above >= budget)[0]
    b = int(candidates[-1])                        # highest bin whose cumulative count reaches the budget
    strictly_above = above[b] - total[b]
    fraction = (budget - strictly_above) / total[b] if total[b] else 0.0
    kept = h[:, :, b + 1:].sum((1, 2)) + fraction * h[:, :, b].sum(1)
    wrong = h[:, 1, b + 1:].sum(1) + fraction * h[:, 1, b]
    return kept, wrong, float(fraction)


def scaled(entry, factor):
    if entry["mean"] is None:
        return dict(entry)
    return {"mean": factor * entry["mean"], "ci": [factor * v for v in entry["ci"]], "n": entry["n"]}


def pseudo_metric(counts, images, key):
    """(numerator, denominator) per case for a named C6 metric."""
    S = {s: i for i, s in enumerate(PSEUDO_SETS)}
    R = {r: i for i, r in enumerate(PSEUDO_REGIONS)}
    Q = {q: i for i, q in enumerate(PSEUDO_COUNTS)}
    c = lambda s, r, q: counts[:, S[s], R[r], Q[q]]
    table = {
        "coverage": (c("selected", "image", "pixels"), c("all", "image", "pixels")),
        "coverage_disc_band": (c("selected", "disc_band", "pixels"), c("all", "disc_band", "pixels")),
        "error_before": (c("all", "image", "wrong"), c("all", "image", "pixels")),
        "error_confident": (c("confident", "image", "wrong"), c("confident", "image", "pixels")),
        "error_selected": (c("selected", "image", "wrong"), c("selected", "image", "pixels")),
        "disc_band_error_before": (c("all", "disc_band", "wrong"), c("all", "disc_band", "pixels")),
        "disc_band_error_selected": (c("selected", "disc_band", "wrong"), c("selected", "disc_band", "pixels")),
        "any_band_error_before": (c("all", "any_band", "wrong"), c("all", "any_band", "pixels")),
        "any_band_error_selected": (c("selected", "any_band", "wrong"), c("selected", "any_band", "pixels")),
        "wrong_selected_per_image": (c("selected", "image", "wrong"), images),
        "wrong_c95_selected_per_image": (c("selected", "image", "wrong_c95"), images),
        "wrong_c99_selected_per_image": (c("selected", "image", "wrong_c99"), images),
        "bg_as_disc_selected_per_image": (c("selected", "image", "bg_as_disc"), images),
        "disc_as_bg_selected_per_image": (c("selected", "image", "disc_as_bg"), images),
        "disc_level_selected_per_image": (c("selected", "image", "disc_level"), images),
        "wrong_level_selected_per_image": (c("selected", "image", "wrong_level"), images),
        "weighted_error_selected": (c("selected", "image", "weighted_wrong"), c("selected", "image", "weight")),
        "errors_removed": (c("all", "image", "wrong") - c("selected", "image", "wrong"), c("all", "image", "wrong")),
        "removal_precision": (c("all", "image", "wrong") - c("selected", "image", "wrong"),
                              c("all", "image", "pixels") - c("selected", "image", "pixels")),
    }
    return table[key]


C6_ROWS = (("coverage", 100, "coverage %"), ("coverage_disc_band", 100, "disc-band coverage %"),
           ("error_before", 100, "error before filter %"), ("error_confident", 100, "error after confidence %"),
           ("error_selected", 100, "error after filter %"),
           ("disc_band_error_before", 100, "disc-band error before %"),
           ("disc_band_error_selected", 100, "disc-band error after %"),
           ("any_band_error_selected", 100, "any-boundary error after %"),
           ("wrong_selected_per_image", 1, "wrong selected px / image"),
           ("wrong_c95_selected_per_image", 1, "wrong selected px with p>=.95 / image"),
           ("wrong_c99_selected_per_image", 1, "wrong selected px with p>=.99 / image"),
           ("bg_as_disc_selected_per_image", 1, "selected bg->disc px / image"),
           ("disc_as_bg_selected_per_image", 1, "selected disc->bg px / image"),
           ("disc_level_selected_per_image", 1, "selected disc wrong-level px / image"),
           ("weighted_error_selected", 100, "loss-weighted error %"),
           ("errors_removed", 100, "errors removed by the filter %"),
           ("removal_precision", 100, "wrong among removed px %"))
C6_PRIMARY = ("disc_band_error_selected", "wrong_c95_selected_per_image")


def read_pseudo(differences, epochs=(60, 80)):
    """Pre-set reading for one arm: both primary differences > 0 (lower bound) at every reversal epoch present."""
    present = [e for e in epochs if str(e) in differences]
    lower = lambda e, k: differences[str(e)][k]["ci"][0]
    up = bool(present) and all(lower(e, k) is not None and lower(e, k) > 0 for e in present for k in C6_PRIMARY)
    if not up:
        return {"feedback_errors_up": False, "epochs": present, "mechanism": None}
    matched = [differences[str(e)]["matched_fg_precision_disc_band"]["ci"] for e in present]
    ranking = all(high is not None and high < 0 for _, high in matched)
    return {"feedback_errors_up": True, "epochs": present,
            "mechanism": "ranking" if ranking else "threshold"}


def command_pseudo(args):
    from levelkey.utils import resolve_device
    study = args.study.resolve()
    runs = arm_runs(study, args.budget, args.arms)
    device = resolve_device(args.device)
    reference = args.arms[0]
    out = output_dir(study)
    per_epoch = json.loads((runs[reference] / "split.json").read_text())["steps_per_epoch"]
    stages = ([(step / per_epoch, step) for step in args.steps] if args.steps
              else [(epoch, epoch * per_epoch) for epoch in args.epochs])
    stages = [(int(e) if float(e).is_integer() else round(e, 2), s) for e, s in stages]
    data = {(arm, e): cached_replay(out, arm, run, s, per_epoch, args, device)
            for e, s in stages for arm, run in runs.items()}
    result = {"reference": reference, "band_px": args.band_px, "steps_per_epoch": per_epoch, "stages": [],
              "arms": {}, "differences": {}, "reading": {}}
    lines = [f"# C6 training pseudo labels against hidden labels (pct{args.budget}, 224 grid)", "",
             "Per stage: the batches of the epoch that starts at the checkpoint, pseudo-labelled by the EMA teacher "
             "exactly as reference_step.py does (weak view, softmax, F1 tissue anchor, CutMix routing, foreground "
             f"p >= confidence / background p >= background_confidence). GT = the unlabelled slice's hidden label on "
             f"the same 224 grid and affine (diagnosis only). Bands: radius {args.band_px} grid px. Ratios pool "
             "pixels over cases; Δ = arm - reference, case-bootstrap 95% interval.", ""]
    for epoch, step in stages:
        ref = data[(reference, epoch)]
        for arm in args.arms[1:]:
            if data[(arm, epoch)]["names_sha256"] != ref["names_sha256"]:
                raise ValueError(f"{arm} epoch {epoch}: batches differ from {reference}")
        cases = ref["cases"]
        stage = {"epoch": epoch, "step": step, "batches": ref["batches"], "cases": len(cases),
                 "images": int(sum(ref["images"].values())),
                 "fidelity": {arm: {k: data[(arm, epoch)]["fidelity"].get(k) for k in
                                    ("mode", "steps_matching_log", "first_batch_matches_log", "first_mismatch",
                                     "end_checkpoint_identical")}
                              | {"strict": data[(arm, epoch)]["strict"], "batches": data[(arm, epoch)]["batches"]}
                              for arm in args.arms}}
        result["stages"].append(stage)
        stacked = {arm: (np.stack([data[(arm, epoch)]["counts"][c] for c in cases]),
                         np.array([data[(arm, epoch)]["images"][c] for c in cases], float),
                         np.stack([data[(arm, epoch)]["histograms"][c] for c in cases]),
                         np.stack([data[(arm, epoch)]["purity"][c] for c in cases])) for arm in args.arms}
        per_arm = {}
        for arm in args.arms:
            counts, images, histogram, purity = stacked[arm]
            row = {}
            for key, scale, _ in C6_ROWS:
                num, den = pseudo_metric(counts, images, key)
                row[key] = float(scale * num.sum() / den.sum()) if den.sum() else None
            row["purity"] = float(100 * purity[:, 1].sum() / purity[:, 0].sum()) if purity[:, 0].sum() else None
            row["purity_background"] = float(100 * purity[:, 2].sum() / purity[:, 0].sum()) if purity[:, 0].sum() else None
            per_arm[arm] = row
        # Matched coverage: each arm's most certain kept pixels, as many as the reference arm selected.
        matched = {}
        for r_name in RANK_REGIONS:
            for fg_flag, fg_name in ((1, "fg"), (0, "bg")):
                key = f"matched_{fg_name}_precision_{r_name}"
                budget = selected_split(stacked[reference][0], r_name)[fg_name]
                for arm in args.arms:
                    hist = stacked[arm][2][:, RANK_REGIONS.index(r_name), fg_flag]
                    kept, wrong, fraction = matched_counts(hist, budget)
                    matched.setdefault(arm, {})[key] = (kept - wrong, kept, fraction)
                    per_arm[arm][key] = float(100 * (kept - wrong).sum() / kept.sum()) if kept.sum() else None
        result["arms"][str(epoch)] = per_arm
        result.setdefault("matched_budget", {})[str(epoch)] = {
            r: selected_split(stacked[reference][0], r) for r in RANK_REGIONS}
        lines += [f"## Epoch {epoch} (step {step}; {stage['batches']} batches, {stage['images']} unlabelled images, "
                  f"{stage['cases']} cases)", "",
                  "Replay fidelity: " + "; ".join(
                      f"{arm} {f['mode']} {f['steps_matching_log']}/{f['batches']} steps == metrics.jsonl"
                      + (" (STRICT)" if f["strict"] else
                         " (final checkpoint: no later training step, no log line)"
                         if f["mode"] == "frozen" and (f["first_mismatch"] or {}).get("log_mismatch") == ["<no log line>"]
                         else f", first batch == log: {f['first_batch_matches_log']}" if f["mode"] == "frozen" else "")
                      + ("" if f.get("end_checkpoint_identical") is None else
                         f", end weights == next checkpoint: {f['end_checkpoint_identical']}")
                      for arm, f in stage["fidelity"].items()), "",
                  "| metric | " + " | ".join(args.arms) + " |", "|---|" + "---:|" * len(args.arms)]
        labels = [(k, label) for k, _, label in C6_ROWS] + [
            (f"matched_{f}_precision_{r}", f"{f} precision at {reference}'s selected count, {r} %")
            for r in RANK_REGIONS for f in ("fg", "bg")] + [
            ("purity", "aux disc-region purity %"), ("purity_background", "aux disc-region background %")]
        for key, label in labels:
            lines.append(f"| {label} | " + " | ".join(fmt(per_arm[a].get(key), 3) for a in args.arms) + " |")
        lines.append("")
        for arm in args.arms[1:]:
            diffs = {}
            ca, ia = stacked[reference][:2]
            cb, ib = stacked[arm][:2]
            for key, scale, _ in C6_ROWS:
                na, da = pseudo_metric(ca, ia, key)
                nb, db = pseudo_metric(cb, ib, key)
                d = ratio_difference(na, da, nb, db)
                diffs[key] = scaled(d, scale)
            for key in matched[reference]:
                ra, ka, _ = matched[reference][key]
                rb, kb, _ = matched[arm][key]
                d = ratio_difference(ra, ka, rb, kb)
                diffs[key] = scaled(d, 100)
            pa, pb = stacked[reference][3], stacked[arm][3]
            d = ratio_difference(pa[:, 1], pa[:, 0], pb[:, 1], pb[:, 0])
            diffs["purity"] = scaled(d, 100)
            result["differences"].setdefault(arm, {})[str(epoch)] = diffs
        lines += ["| Δ vs " + reference + " | " + " | ".join(args.arms[1:]) + " |",
                  "|---|" + "---|" * (len(args.arms) - 1)]
        for key in ("disc_band_error_selected", "wrong_c95_selected_per_image", "error_selected",
                    "disc_band_error_before", "coverage", "coverage_disc_band", "bg_as_disc_selected_per_image",
                    "disc_as_bg_selected_per_image", "matched_fg_precision_disc_band", "matched_bg_precision_disc_band",
                    "matched_fg_precision_image", "purity"):
            label = dict(labels)[key]
            lines.append(f"| {label}{' (primary)' if key in C6_PRIMARY else ''} | " + " | ".join(
                fmt_diff(result["differences"][arm][str(epoch)][key]) for arm in args.arms[1:]) + " |")
        lines.append("")
    for arm in args.arms[1:]:
        reading = read_pseudo(result["differences"][arm])
        result["reading"][arm] = reading
        text = (f"Reading {arm}: " + ("no pre-set increase of selected wrong pseudo labels at epochs "
                                      f"{reading['epochs'] or '60/80 (not run)'}" if not reading["feedback_errors_up"] else
                "selected disc-band error rate AND wrong p>=.95 pixels per image both higher at epochs "
                f"{reading['epochs']} -> more confident wrong feedback; "
                + ("the teacher's ranking is worse too (fg precision at the same count lower): a threshold or "
                   "calibration change alone cannot remove it" if reading["mechanism"] == "ranking" else
                   "at the reference's selected count the precision is not lower: the excess comes from where the "
                   "fixed threshold cuts -> calibration-aware selection is a candidate")) + ".")
        lines.append(text)
    lines += ["", "Pre-set reading (2026-12-16): primary = disc-band error rate of the selected pixels and wrong "
              "selected pixels with p >= .95 per image; both lower bounds > 0 at epochs 60 and 80 -> confident wrong "
              "feedback rises at the reversal. Matched precision then separates threshold (fixable by selection) from "
              "ranking. Other rows and stages are descriptive (no multiplicity correction)."]
    write_report(out, "c6_pseudo_labels", lines, result)


def selected_split(counts, region):
    """Reference arm's selected pixel totals in a region, split by pseudo label foreground / background."""
    S, R = PSEUDO_SETS.index("selected"), PSEUDO_REGIONS.index(region)
    Q = PSEUDO_COUNTS.index
    total = counts[:, S, R, Q("pixels")].sum()
    fg = counts[:, S, R, Q("pred_fg")].sum()
    return {"fg": float(fg), "bg": float(total - fg)}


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
    pseudo = sub.add_parser("pseudo", help="C6 training pseudo labels vs hidden labels (replayed training steps)")
    common(pseudo)
    pseudo.add_argument("--epochs", type=int, nargs="+", default=[40, 60, 80, 120, 180, 200])
    pseudo.add_argument("--steps", type=int, nargs="+", help="explicit checkpoint steps instead of --epochs")
    pseudo.add_argument("--batches", type=int, help="replay only the first N batches of each stage (default: to the "
                        "end of the epoch)")
    pseudo.add_argument("--band-px", type=int, default=2, help="boundary band radius in 224-grid pixels")
    pseudo.add_argument("--frozen", action="store_true", help="keep the checkpoint teacher for every batch (no "
                        "replayed optimizer steps; only the first batch is then exact)")
    args = parser.parse_args(argv)
    if len(args.arms) < 2:
        parser.error("Need a reference arm and at least one other arm")
    {"logs": command_logs, "trajectory": command_trajectory,
     "calibration": command_calibration, "boundary": command_boundary, "stages": command_stages,
     "train": command_train, "pseudo": command_pseudo}[args.command](args)


if __name__ == "__main__":
    main()
