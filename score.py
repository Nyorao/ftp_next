"""Native-volume evaluation of finished freqssl runs (overlap, surface, detection, numbering).

    python score.py --output-dir outputs/jointpos_mt_long_200e_seed42                    # last.pt
    python score.py --output-dir outputs/jointpos_mt_long_200e_seed42 --checkpoint best  # valid-selected

Every ``<output-dir>/**/<arm>/result.json`` with status ``completed`` is one run
(``--runs pct10/MT pct20/MT`` restricts). Each case's 2D argmax slices are
resized to the PNG grid with torch ``nearest`` and stacked into the native label
volume exactly as ``freqssl.evaluation.evaluate_volumes`` does during training;
voxel counts must equal the training ``valid_step_<step>.json`` of the same
step, so Dice/IoU are identical to the training log. Training code is only
imported, never modified (resume hashes those files).

Output in ``<output-dir>/evaluation/<checkpoint>_valid/``: ``<group>/<arm>/results.json``
(+ ``predictions/*.mha``), ``ceiling_<size>/results.json`` (GT pushed through the
same network-grid round trip: the best any perfect network output can score), and the tables
overall.csv, per_group.csv, per_class.csv, per_case.csv, paired.csv, policy.json.
A run whose results.json exists for the same checkpoint hash is not re-scored.
Valid split only; ``--checkpoint best`` was chosen on these same 21 cases.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from spider_volume import CLASS_NAMES, reconstruct, save_volume, volume_metrics  # noqa: E402

GROUPS = {"vertebrae": range(1, 10), "canal": range(10, 11), "discs": range(11, 20)}
ARM_ORDER = ("MT", "A", "KV-pos", "NB-pos", "JOINT-pos")
CATASTROPHIC_PERCENT = 5.0  # conditional wrong-level threshold used by the reference studies
LOWER_IS_BETTER = ("hd95", "assd", "asd", "wrong_level")
POLICY = {
    "classes": "foreground 1..19 only; background is never scored",
    "pair_sets": {
        "gt_present": "(case, class) with reference voxels; a missed class has Dice 0 (primary set)",
        "union_present": "reference or prediction voxels; a false-positive absent class has Dice 0",
        "detected": "reference and prediction both non-empty; the only pairs with a surface distance",
    },
    "dice_iou": "voxel counts on the native grid, identical to training validation (enforced)",
    "hd95_mm": "MedPy hd95: 95th percentile of the pooled surface distances of both directions, "
               "6-connected surfaces, verified physical spacing; detected pairs only",
    "hd95_max_directed_mm": "MONAI percentile=95: max of the two directed 95th percentiles; detected pairs only",
    "assd_mm": "MedPy assd: mean of the pooled surface distances of both directions; detected pairs only",
    "asd_pred_to_gt_mm": "MedPy asd, directed prediction->reference; the 'asd_mm' of the old score.py",
    "penalized": "hd95/assd over gt_present pairs; a missed class scores the case's field-of-view "
                 "diagonal in mm; detected pairs keep their distance",
    "overall": "case-first: mean over classes within each case, then equal-weight mean over cases "
               "(same order as training validation)",
    "per_class": "mean over cases with the class in the pair set",
    "per_group": "SPIDER-style: mean over all (case, class) pairs of the group; tissue_dice merges levels",
    "numbering": "freqssl.reference_metrics.numbering_metrics on the 20x20 confusion; pooled over cases "
                 f"for overall; catastrophic case = conditional wrong-level > {CATASTROPHIC_PERCENT}%",
    "spacing": "verified_geometry of data/spider_image_geometry_manifest.json (corrects SPIDER_126)",
    "paired": "arm_b - arm_a per case; 95% percentile bootstrap over cases (10000 draws, seed 0)",
    "resize": "network 224 grid -> PNG grid with torch 'nearest' (training protocol); see ceiling rows",
}


# ------------------------------------------------------------------ metrics ---

def _surface(mask):
    return mask ^ binary_erosion(mask)


def surface_distances(prediction, target, spacing):
    """Directed surface distances (pred->ref, ref->pred) of two non-empty masks, in mm."""
    boxes = (find_objects(prediction.astype(np.uint8))[0], find_objects(target.astype(np.uint8))[0])
    region = tuple(slice(max(0, min(b[i].start for b in boxes) - 1),
                         min(target.shape[i], max(b[i].stop for b in boxes) + 1)) for i in range(3))
    p, t = _surface(prediction[region]), _surface(target[region])
    to_ref = distance_transform_edt(~t, sampling=spacing)[p]
    to_pred = distance_transform_edt(~p, sampling=spacing)[t]
    return to_ref, to_pred


def distance_summary(to_ref, to_pred):
    pooled = np.concatenate((to_ref, to_pred))
    return {"hd95_mm": float(np.percentile(pooled, 95)),
            "hd95_max_directed_mm": float(max(np.percentile(to_ref, 95), np.percentile(to_pred, 95))),
            "assd_mm": float(pooled.mean()), "asd_pred_to_gt_mm": float(to_ref.mean())}


DISTANCES = ("hd95_mm", "hd95_max_directed_mm", "assd_mm", "asd_pred_to_gt_mm")


def case_rows(prediction, target, spacing_zyx):
    """Per-class rows: training Dice/IoU counts + surface distances + detection status."""
    spacing = tuple(float(s) for s in spacing_zyx)
    diagonal = float(np.sqrt(sum((n * s) ** 2 for n, s in zip(target.shape, spacing))))
    rows = []
    for row in volume_metrics(prediction, target, spacing, surfaces=False):
        label, g, p = row["class_id"], row["gt_voxels"], row["pred_voxels"]
        status = "detected" if g and p else "missed" if g else "false_positive" if p else "absent"
        out = {key: row[key] for key in ("class_id", "class_name", "gt_voxels", "pred_voxels",
                                         "intersection_voxels", "dice", "iou",
                                         "dice_union_present", "iou_union_present")}
        out.update(status=status, **{key: None for key in DISTANCES})
        if status == "detected":
            out.update(distance_summary(*surface_distances(prediction == label, target == label, spacing)))
        for key in ("hd95_mm", "assd_mm"):
            out[key + "_penalized"] = out[key] if g and p else (diagonal if g else None)
        out["penalty_mm"] = diagonal
        rows.append(out)
    return rows


ROW_METRICS = ("dice", "iou", "dice_union_present", "iou_union_present", *DISTANCES,
               "hd95_mm_penalized", "assd_mm_penalized")


def mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def counts(rows):
    status = [row["status"] for row in rows]
    gt = sum(s in ("detected", "missed") for s in status)
    return {"gt_present_pairs": gt, "detected_pairs": status.count("detected"),
            "missed_pairs": status.count("missed"), "false_positive_pairs": status.count("false_positive"),
            "detection_rate": status.count("detected") / gt if gt else None}


def numbering(confusion):
    from freqssl.reference_metrics import numbering_metrics
    return numbering_metrics(confusion)


def aggregate(cases):
    """cases: [{case, classes: case_rows, confusion, tissue_dice}] -> overall/per_group/per_class/per_case."""
    per_case = []
    for case in cases:
        rows, wrong = case["classes"], numbering(case["confusion"])
        discs = [r["dice"] for r in rows if r["class_id"] in GROUPS["discs"]]
        per_case.append({"case": case["case"], **{m: mean(r[m] for r in rows) for m in ROW_METRICS},
                         "disc_dice": mean(discs), **counts(rows),
                         **{f"tissue_dice_{k}": v for k, v in case["tissue_dice"].items()},
                         "wrong_level_percent": wrong["wrong_level_percent"],
                         "conditional_wrong_level_percent": wrong["conditional_wrong_level_percent"]})
    pooled = numbering(np.sum([case["confusion"] for case in cases], axis=0))
    keys = [k for k in per_case[0] if k not in ("case",) and k not in counts([])]
    overall = {k: mean(row[k] for row in per_case) for k in keys}
    overall.update(cases=len(cases), **counts([r for c in cases for r in c["classes"]]),
                   pooled_wrong_level_percent=pooled["wrong_level_percent"],
                   pooled_conditional_wrong_level_percent=pooled["conditional_wrong_level_percent"],
                   catastrophic_cases=int(sum((row["conditional_wrong_level_percent"] or 0) > CATASTROPHIC_PERCENT
                                              for row in per_case)))
    per_class = []
    for label in range(1, 20):
        rows = [c["classes"][label - 1] for c in cases]
        per_class.append({"class_id": label, "class_name": CLASS_NAMES[label],
                          **{m: mean(r[m] for r in rows) for m in ROW_METRICS}, **counts(rows)})
    per_group = []
    for name, labels in GROUPS.items():
        rows = [r for c in cases for r in c["classes"] if r["class_id"] in labels]
        per_group.append({"structure": name, **{m: mean(r[m] for r in rows) for m in ROW_METRICS},
                          "tissue_dice": mean(c["tissue_dice"][{"vertebrae": "vertebra", "canal": "canal",
                                                                "discs": "disc"}[name]] for c in cases),
                          **counts(rows)})
    return {"overall": overall, "per_group": per_group, "per_class": per_class, "per_case": per_case}


def tissue_and_confusion(prediction, target):
    from freqssl.evaluation import anatomical_diagnostics
    anatomy = anatomical_diagnostics(prediction, target)
    return anatomy["tissue_dice"], np.asarray(anatomy["confusion_gt_rows_pred_columns"], dtype=np.int64)


# ------------------------------------------------------------- inference ---

def predict_case(model, dataset, indices, record, device, network, batch_size):
    """evaluate_volumes' prediction path for one case, returning the native label volume."""
    import torch
    from torch.nn import functional as F
    from freqssl.evaluation import _context_case_slices
    if dataset.slice_context != "none":
        slices = _context_case_slices(model, dataset, indices, record, device, network, batch_size)
    else:
        slices, names = [], record["slice_names"]
        for start in range(0, len(names), batch_size):
            samples = [dataset[indices[name]] for name in names[start:start + batch_size]]
            images = torch.stack([sample["image"] for sample in samples]).to(device)
            probabilities = model.predict_proba(images, network)
            if not torch.isfinite(probabilities).all():
                raise ValueError(f"{record['case']}: non-finite probabilities")
            for prediction, sample in zip(probabilities.argmax(1).float()[:, None], samples):
                restored = F.interpolate(prediction[None], size=sample["label"].shape, mode="nearest")[0, 0]
                slices.append(restored.cpu().numpy().astype(np.uint8).T.copy())
    return reconstruct(slices, record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])


def ceiling_case(dataset, record, image_size):
    """Reference labels through the training label resize and the evaluation upsampling."""
    import torch
    from torch.nn import functional as F
    from freqssl.data import _read_transposed
    slices = []
    for name in record["slice_names"]:
        label = _read_transposed(dataset.root / "label" / name, torch.long)
        small = F.interpolate(label[None, None].float(), size=image_size, mode="nearest")
        slices.append(F.interpolate(small, size=label.shape, mode="nearest")[0, 0].numpy().astype(np.uint8).T.copy())
    return reconstruct(slices, record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])


def verified_spacing(record, manifest, target_image):
    """zyx spacing from the verified manifest; header must agree unless the manifest corrects it."""
    rows = [r for r in manifest["records"] if r["case"] == record["case"] and r["split"] == "valid"]
    if len(rows) != 1:
        raise ValueError(f"{record['case']}: need exactly one valid record in the geometry manifest")
    geometry, row = rows[0]["verified_geometry"], rows[0]
    if list(target_image.GetSize()) != geometry["size_xyz"]:
        raise ValueError(f"{record['case']}: label size differs from the verified geometry")
    if not row["metadata_fields_requiring_correction"] and not np.allclose(
            target_image.GetSpacing(), geometry["spacing_xyz_mm"], rtol=0, atol=1e-5):
        raise ValueError(f"{record['case']}: label header spacing differs from the verified geometry")
    return tuple(reversed(geometry["spacing_xyz_mm"])), geometry


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                                    default=lambda o: o.item() if isinstance(o, np.generic) else o) + "\n")
    temporary.replace(path)


def score_run(run, checkpoint_name, network, device, manifest, target_dir, save_predictions, ceiling_dir):
    import torch
    from freqssl.engine import load_model, seed_everything
    from freqssl.evaluation import prepare_validation
    checkpoint = run / f"{checkpoint_name}.pt"
    digest = file_hash(checkpoint)
    results_path = target_dir / "results.json"
    if results_path.exists():
        previous = json.loads(results_path.read_text())
        if previous["checkpoint_sha256"] != digest:
            raise FileExistsError(f"{results_path} scores a different {checkpoint.name}; move it away first")
        print(f"skip {run} (already scored)", flush=True)
        return previous
    status = json.loads((run / "result.json").read_text())
    if status["status"] != "completed":
        raise ValueError(f"{run} has not completed training")
    model, cfg, payload = load_model(checkpoint, device)
    network = network or cfg.primary_network
    step = payload["step"]
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split="valid")
    training = run / f"valid_step_{step}.json"
    recorded = None
    if training.exists():
        recorded = {c["case"]: c["classes"] for c in json.loads(training.read_text())[network]["cases"]}
        if set(recorded) != {r["case"] for r in records}:
            raise ValueError(f"{run}: validation cases differ from training validation")
    else:
        print(f"WARNING {training} missing: Dice/IoU not cross-checked", flush=True)
    steps_per_epoch = json.loads((run / "split.json").read_text())["steps_per_epoch"]
    indices = {name: index for index, name in enumerate(dataset.names)}
    ceiling = None if (ceiling_dir / "results.json").exists() else []
    cases = []
    model.eval()
    with torch.inference_mode():
        for number, record in enumerate(records, 1):
            image = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(image)
            if list(target.shape) != list(record["array_shape_zyx"]):
                raise ValueError(f"{record['case']}: reference changed since the audit")
            spacing, geometry = verified_spacing(record, manifest, image)
            prediction = predict_case(model, dataset, indices, record, device, network, cfg.eval_batch_size)
            rows = case_rows(prediction, target, spacing)
            if recorded is not None:
                for row, expected in zip(rows, recorded[record["case"]], strict=True):
                    for key in ("class_id", "gt_voxels", "pred_voxels", "intersection_voxels"):
                        if row[key] != expected[key]:
                            raise ValueError(f"{record['case']} class {row['class_id']} {key} differs from "
                                             f"{training.name}: this is not the training prediction")
            tissue, confusion = tissue_and_confusion(prediction, target)
            cases.append({"case": record["case"], "slices": record["slice_count"],
                          "spacing_zyx_mm": list(spacing), "classes": rows,
                          "tissue_dice": tissue, "confusion": confusion})
            if save_predictions:
                reference = sitk.GetImageFromArray(prediction.astype(np.uint8))
                reference.SetSpacing(geometry["spacing_xyz_mm"])
                reference.SetOrigin(geometry["origin_xyz"])
                reference.SetDirection(geometry["direction"])
                (target_dir / "predictions").mkdir(parents=True, exist_ok=True)
                save_volume(target_dir / "predictions" / f"{record['case']}.mha", prediction, reference)
            if ceiling is not None:
                upper = ceiling_case(dataset, record, cfg.image_size)
                tissue_c, confusion_c = tissue_and_confusion(upper, target)
                ceiling.append({"case": record["case"], "classes": case_rows(upper, target, spacing),
                                "tissue_dice": tissue_c, "confusion": confusion_c})
            print(f"{run.name} {record['case']} {number}/{len(records)}", flush=True)
    if ceiling is not None:
        write_json(ceiling_dir / "results.json", {
            "image_size": cfg.image_size, "split": "valid", "policy": POLICY,
            "meaning": "reference labels -> torch nearest to the network grid -> nearest back; "
                       "the score of a perfect network-grid prediction under this protocol",
            **aggregate(ceiling), "cases": [{**c, "confusion": c["confusion"].tolist()} for c in ceiling]})
    result = {"run": str(run), "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
              "checkpoint_kind": checkpoint_name, "step": step, "epoch": step / steps_per_epoch,
              "max_steps": cfg.max_steps, "network": network, "split": "valid",
              "valid_selected": checkpoint_name == "best", "image_size": cfg.image_size,
              "slice_context": cfg.slice_context, "reference_condition": cfg.reference_condition,
              "counts_match_training_validation": recorded is not None, "policy": POLICY,
              **aggregate(cases), "cases": [{**c, "confusion": c["confusion"].tolist()} for c in cases]}
    write_json(results_path, result)
    del model
    return result


# ------------------------------------------------------------------ tables ---

def bootstrap(differences, draws=10000, seed=0):
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


PAIRED = ("dice", "iou", "hd95_mm", "assd_mm", "hd95_mm_penalized", "assd_mm_penalized",
          "dice_union_present", "disc_dice", "conditional_wrong_level_percent")


def paired_rows(group, first, second):
    a = {row["case"]: row for row in first["per_case"]}
    b = {row["case"]: row for row in second["per_case"]}
    rows = []
    for metric in PAIRED:
        pairs = [(a[c][metric], b[c][metric]) for c in sorted(a)
                 if a[c][metric] is not None and b[c][metric] is not None]
        if not pairs:
            continue
        diff = [y - x for x, y in pairs]
        low, high = bootstrap(diff)
        better = -1 if any(word in metric for word in LOWER_IS_BETTER) else 1
        scale = 100 if metric in ("dice", "iou", "dice_union_present", "disc_dice") else 1
        rows.append({"group": group, "arm_a": first["arm"], "arm_b": second["arm"], "metric": metric,
                     "unit": "pp" if scale == 100 else ("mm" if "mm" in metric else "%"), "cases": len(diff),
                     "mean_a": scale * float(np.mean([x for x, _ in pairs])),
                     "mean_b": scale * float(np.mean([y for _, y in pairs])),
                     "b_minus_a": scale * float(np.mean(diff)), "ci95_low": scale * low, "ci95_high": scale * high,
                     "cases_b_better": int(sum(better * d > 0 for d in diff)),
                     "cases_b_worse": int(sum(better * d < 0 for d in diff))})
    return rows


def table_row(identity, row):
    out = dict(identity)
    for key, value in row.items():
        if key in identity:
            continue
        if key in ("dice", "iou", "dice_union_present", "iou_union_present", "disc_dice", "detection_rate",
                   "tissue_dice") or key.startswith("tissue_dice_"):
            out[key + "_pct"] = None if value is None else 100 * value
        else:
            out[key] = value
    return out


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(evaluation, scored):
    tables = {name: [] for name in ("overall", "per_group", "per_class", "per_case", "paired")}
    ceiling = sorted(evaluation.glob("ceiling_*/results.json"))
    entries = [("-", path.parent.name, json.loads(path.read_text()), {}) for path in ceiling]
    entries += [(group, arm, result, {"step": result["step"], "epoch": result["epoch"],
                                      "checkpoint": result["checkpoint_kind"], "network": result["network"]})
                for (group, arm), result in scored.items()]
    for group, arm, result, extra in entries:
        identity = {"group": group, "arm": arm, **extra}
        tables["overall"].append(table_row(identity, result["overall"]))
        for level in ("per_group", "per_class", "per_case"):
            tables[level].extend(table_row(identity, row) for row in result[level])
    for group in sorted({g for g, _ in scored}):
        arms = sorted((arm for g, arm in scored if g == group),
                      key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER), a))
        for i, first in enumerate(arms):
            for second in arms[i + 1:]:
                tables["paired"].extend(paired_rows(group, {"arm": first, **scored[(group, first)]},
                                                    {"arm": second, **scored[(group, second)]}))
    for name, rows in tables.items():
        write_csv(evaluation / f"{name}.csv", rows)
    write_json(evaluation / "policy.json", POLICY)


def print_overall(scored, evaluation):
    def fmt(value, scale=1):
        return "   -  " if value is None else f"{scale * value:6.2f}"
    print(f"\n{'group/arm':24s} {'Dice':>6s} {'IoU':>6s} {'HD95':>6s} {'ASSD':>6s} "
          f"{'HD95p':>6s} {'det%':>6s} miss fp  wrongLv%")
    rows = [(f"{path.parent.name}", json.loads(path.read_text())["overall"])
            for path in sorted(evaluation.glob("ceiling_*/results.json"))]
    rows += [(f"{g}/{a}", r["overall"]) for (g, a), r in sorted(scored.items())]
    for name, o in rows:
        print(f"{name:24s} {fmt(o['dice'], 100)} {fmt(o['iou'], 100)} {fmt(o['hd95_mm'])} {fmt(o['assd_mm'])} "
              f"{fmt(o['hd95_mm_penalized'])} {fmt(o['detection_rate'], 100)} {o['missed_pairs']:4d} "
              f"{o['false_positive_pairs']:3d}  {fmt(o['pooled_conditional_wrong_level_percent'])}")


def find_runs(output_dir, selected):
    if selected:
        runs = [output_dir / name for name in selected]
    else:
        runs = sorted(path.parent for path in output_dir.rglob("result.json")
                      if "evaluation" not in path.relative_to(output_dir).parts)
    for run in runs:
        if not (run / "result.json").is_file():
            raise FileNotFoundError(f"{run} has no result.json")
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="study directory with the runs")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--runs", nargs="+", help="run directories relative to --output-dir (default: all)")
    parser.add_argument("--network", choices=("teacher1", "student1"), help="default: the run's primary network")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--no-predictions", action="store_true", help="do not save predicted .mha volumes")
    args = parser.parse_args(argv)
    import torch
    device = (torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto"
              else torch.device(args.device))
    output_dir = args.output_dir.resolve()
    evaluation = output_dir / "evaluation" / f"{args.checkpoint}_valid"
    manifest = json.loads(args.geometry_manifest.read_text())
    scored = {}
    for run in find_runs(output_dir, args.runs):
        relative = run.relative_to(output_dir)
        group = str(relative.parent) if str(relative.parent) != "." else "-"
        arm = run.name
        if (group, arm) in scored:
            raise ValueError(f"Duplicate run {group}/{arm}")
        image_size = json.loads((run / "config.json").read_text())["image_size"]
        scored[(group, arm)] = score_run(run, args.checkpoint, args.network, device, manifest,
                                         evaluation / relative, not args.no_predictions,
                                         evaluation / f"ceiling_{image_size}")
    # Tables cover every run scored so far for this checkpoint, not only this invocation's --runs.
    for path in sorted(evaluation.rglob("results.json")):
        relative = path.parent.relative_to(evaluation)
        if not relative.parts[0].startswith("ceiling_"):
            group = str(relative.parent) if str(relative.parent) != "." else "-"
            scored.setdefault((group, relative.name), json.loads(path.read_text()))
    summarize(evaluation, scored)
    print_overall(scored, evaluation)
    if args.checkpoint == "best":
        print("\nNOTE: best.pt was selected on these validation cases; report it as optimistic.")
    print(f"\nTables: {evaluation}")


if __name__ == "__main__":
    main()
