"""Score finished runs on native validation (or test) volumes (overlap, surface, detection, numbering).

    python scripts/score.py --output-dir outputs/jointpos_mt_long_200e_seed42                    # last.pt
    python scripts/score.py --output-dir outputs/jointpos_mt_long_200e_seed42 --checkpoint best  # valid-selected

Every ``<output-dir>/**/<arm>/result.json`` with status ``completed`` is one run
(``--runs pct10/MT pct20/MT`` restricts). Each slice's network-grid scores go to the
PNG grid with ``--upsample`` (levelkey/evaluation/upsample.py) and are stacked into the
native label volume exactly as ``levelkey.evaluation.volumes.evaluate_volumes`` does:

- ``offset_linear`` (default; LevelKey protocol since 2026-12-11): softmax, linear interpolation
  with a constant offset, argmax (nnU-Net v2 convention; tools/evaluate_upsampling.py V7).
  Results go to ``<checkpoint>_valid_offset_linear/``.
- ``nearest``: argmax, torch nearest (protocol of runs trained before 2026-12-11).
  Results go to ``<checkpoint>_valid/``.

Voxel counts must equal the training ``valid_step_<step>.json`` of the same step under the
resize that log used (its ``upsample`` key; logs without one used ``nearest``), so the check
holds for old and new runs whichever ``--upsample`` is scored. Metric definitions live in
``levelkey/evaluation/scoring.py`` (POLICY); neither this file nor scoring.py is in a run's
source snapshot, so they can change while a training run is in progress.

Output in ``<output-dir>/evaluation/<checkpoint>_valid[_offset_linear]/``: ``<group>/<arm>/results.json``
(+ ``predictions/*.mha``), ``ceiling_<size>/results.json`` (GT pushed through the
same network-grid round trip: the best any perfect network output can score), and the tables
overall.csv, per_group.csv, per_class.csv, per_case.csv, paired.csv, policy.json.
Student scores use a separate directory with suffix _student1. Cache hits also require
matching network, validation geometry, scoring protocol and requested prediction files.
``--checkpoint best`` was chosen on these same 21 valid cases.

``--split test`` scores the independent test cases with identical metrics, into
``<checkpoint>_test[_offset_linear]/``. Use it only on explicit request and with a design already
fixed on valid. Without a cache/test folder the reference probabilities come from the run's own
frozen A in memory, one case at a time, and are never written to the training cache.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from levelkey.data.provenance import SPLIT_FIELDS
from levelkey.data.volume import reconstruct, save_volume
from levelkey.evaluation.scoring import (
    aggregate, case_rows, paired_rows, policy, tissue_and_confusion,
)
from levelkey.evaluation.upsample import (
    DEFAULT_UPSAMPLE, UPSAMPLE_METHODS, OffsetLinear, check_method, recorded_upsample, slice_labels,
)
from levelkey.utils import file_hash, read_json, resolve_device, write_json

ROOT = Path(__file__).resolve().parents[2]
ARM_ORDER = ("MT", "A", "A-200e", "KV-pos", "NB-pos", "JOINT-pos", "JOINT-pos-TA")
SCORE_VERSION = 1


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def comparison_protocol(run):
    cfg, split = read_json(run / "config.json"), read_json(run / "split.json")
    return {"seed": cfg["seed"], "labelnum": cfg["labelnum"],
            "root_path": str(Path(split["root_path"]).resolve()),
            "split_sha256": _digest({key: sorted(split[key]) for key in SPLIT_FIELDS})}


def reference_sampling(config):
    """Only case-reference arms have a sampling rule. Old configs omit random."""
    if config.get("reference_condition", "none") != "none" and config.get("reference_sources") != "neighbors":
        return config.get("reference_sampling", "random")
    return None


def check_case_inventory(run, split, cases, per_case=None):
    inventory = read_json(run / "split.json")
    expected = inventory["validation_cases"] if split == "valid" else inventory["split_cases"][split]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError(f"{run}: invalid {split} case list in split.json")
    for rows in (cases, per_case):
        if rows is not None and sorted(row["case"] for row in rows) != sorted(expected):
            raise ValueError(f"{run}: {split} cases differ from the run's split.json")


def scoring_metadata(manifest, split="valid"):
    # Ignore unrelated train/test rows and absolute paths after a dataset remount.
    rows = [{key: row.get(key) for key in ("case", "verified_geometry", "converted_image_array_sha256",
                                           "metadata_fields_requiring_correction")}
            for row in manifest["records"] if row["split"] == split]
    key = "validation_geometry_sha256" if split == "valid" else f"{split}_geometry_sha256"
    return {"score_version": SCORE_VERSION, key: _digest(sorted(rows, key=lambda r: r["case"]))}


def check_scoring_metadata(path, result, manifest, upsample, split="valid"):
    if result.get("split") != split or result.get("upsample", "nearest") != upsample:
        raise ValueError(f"{path}: incompatible split or upsampling method")
    metadata = scoring_metadata(manifest, split)
    if "score_version" in result:
        if any(result.get(key) != value for key, value in metadata.items()):
            raise ValueError(f"{path}: scoring version or {'validation' if split == 'valid' else split} geometry changed")
    else:
        # Historical runs and refiners did not record a geometry digest.
        valid = {r["case"]: r["verified_geometry"] for r in manifest["records"] if r["split"] == split}
        for case in result["cases"]:
            geometry = valid.get(case["case"])
            if geometry is None or ("spacing_zyx_mm" in case and
                    case["spacing_zyx_mm"] != geometry["spacing_xyz_mm"][::-1]):
                raise ValueError(f"{path}: legacy geometry mismatch for {case['case']}")
    # The text describing resize changed at the V7 transition. Old results without
    # an upsample field were nearest. Extra keys describe derived arms such as +edge.
    for key, value in policy(upsample).items():
        if key == "resize" and "score_version" not in result:
            continue
        if result["policy"].get(key) != value:
            raise ValueError(f"{path}: scoring policy changed ({key})")


def evaluation_directory(study, checkpoint, upsample, network, split="valid"):
    suffix = "" if upsample == "nearest" else f"_{upsample}"
    directory = study / "evaluation" / f"{checkpoint}_{split}{suffix}"
    if network == "student1":
        return directory.with_name(directory.name + "_student1")
    # Preserve any legacy student scores that occupied the unsuffixed directory.
    if any(read_json(p).get("network") == "student1" for p in directory.rglob("results.json")):
        return directory.with_name(directory.name + "_teacher1")
    return directory


def _predictions_complete(directory, result):
    for case in result["cases"]:
        path = directory / "predictions" / f"{case['case']}.mha"
        if not path.is_file() or not path.stat().st_size:
            return False
        if "prediction_sha256" in case and file_hash(path) != case["prediction_sha256"]:
            return False
    return True


# ------------------------------------------------------------- inference ---

class OnlineReference:
    """The frozen A of a run as an in-memory reference cache that holds one case (test split only)."""

    def __init__(self, dataset, indices, device, batch_size):
        from levelkey.inference.reference import load_frozen_source
        self.source, _ = load_frozen_source(dataset.test_source[0], device, dataset.test_source[1])
        self.dataset, self.indices, self.device, self.batch_size = dataset, indices, device, batch_size
        self.selected, self.probabilities = {}, {}

    def load(self, record):
        from levelkey.data.reference_cache import probability_statistics, select_reference
        from levelkey.inference.reference import source_probabilities
        names = record["slice_names"]
        values = source_probabilities(self.source, len(names), lambda i: self.dataset.read_image(self.indices[names[i]]),
                                      self.device, self.batch_size)
        self.probabilities = dict(zip(names, values, strict=True))
        self.selected = {record["case"]: select_reference([probability_statistics(v) for v in values])}

    def read(self, name):
        return self.probabilities[name]


def _network_outputs(model, dataset, indices, record, device, network, batch_size):
    """Yield (scores [C,h,w], transposed native shape, scores_are_logits) per slice, in order.

    Same inputs and scores as evaluate_volumes (levelkey/evaluation/volumes.py), which takes
    the argmax of exactly these scores (logits for context models, probabilities otherwise)."""
    import torch
    names = record["slice_names"]
    if dataset.slice_context != "none":
        from PIL import Image
        from levelkey.inference.context_cache import iter_cached_logits
        backbones = {"teacher1": model.teachers[0], "student1": model.students[0]}
        if network not in backbones:
            raise ValueError(f"Unknown network: {network}")
        backbone = backbones[network]

        def read(index):
            return dataset.read_image(indices[names[index]])
        if getattr(backbone, "reference_condition", "none") != "none":
            from levelkey.inference.reference import iter_reference_logits
            cache = dataset.reference_cache
            iterator = iter_reference_logits(backbone, len(names), read, lambda i: cache.read(names[i]),
                                             device, batch_size, reference_index=cache.selected[record["case"]],
                                             read_detail=lambda i: dataset.read_image(indices[names[i]], scale=2))
        else:
            iterator = iter_cached_logits(backbone, len(names), read, device, batch_size)
        for start, logits in iterator:
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite context logits")
            for offset, value in enumerate(logits):
                with Image.open(dataset.root / "image" / names[start + offset]) as image:
                    shape = image.size
                yield value, shape, True
    else:
        for start in range(0, len(names), batch_size):
            samples = [dataset[indices[name]] for name in names[start:start + batch_size]]
            images = torch.stack([sample["image"] for sample in samples]).to(device)
            probabilities = model.predict_proba(images, network)
            if not torch.isfinite(probabilities).all():
                raise ValueError(f"{record['case']}: non-finite probabilities")
            for value, sample in zip(probabilities, samples):
                yield value, tuple(sample["label"].shape), False


def predict_case(model, dataset, indices, record, device, network, batch_size, methods=(DEFAULT_UPSAMPLE,)):
    """evaluate_volumes' prediction for one case -> {method: native volume} for each upsample method."""
    methods = tuple(dict.fromkeys(check_method(m) for m in methods))
    layout = (record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])
    slices, linear = {m: [] for m in methods}, OffsetLinear()
    for scores, shape, logits in _network_outputs(model, dataset, indices, record, device, network, batch_size):
        for method in methods:
            slices[method].append(slice_labels(scores, shape, method, logits, linear).T.copy())
    for method, values in slices.items():
        if len(values) != len(record["slice_names"]):
            raise ValueError(f"{record['case']}: {len(values)} predictions for {len(record['slice_names'])} slices")
    return {method: reconstruct(values, *layout) for method, values in slices.items()}


def ceiling_case(dataset, record, image_size, upsample=DEFAULT_UPSAMPLE):
    """Reference labels through the training label resize and the evaluation upsampling."""
    import torch
    from torch.nn import functional as F
    from levelkey.data.dataset import _read_transposed
    slices, linear = [], OffsetLinear()
    for name in record["slice_names"]:
        label = _read_transposed(dataset.root / "label" / name, torch.long)
        small = F.interpolate(label[None, None].float(), size=image_size, mode="nearest")
        if upsample == "offset_linear":
            up = linear.labels(small[0, 0].numpy().astype(np.int64), tuple(label.shape))
        else:
            up = F.interpolate(small, size=label.shape, mode="nearest")[0, 0].numpy().astype(np.uint8)
        slices.append(up.T.copy())
    return reconstruct(slices, record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])


def verified_spacing(record, manifest, target_image):
    """zyx spacing from the verified manifest; header must agree unless the manifest corrects it."""
    split = record.get("split", "valid")
    rows = [r for r in manifest["records"] if r["case"] == record["case"] and r["split"] == split]
    if len(rows) != 1:
        raise ValueError(f"{record['case']}: need exactly one {split} record in the geometry manifest")
    geometry, row = rows[0]["verified_geometry"], rows[0]
    if list(target_image.GetSize()) != geometry["size_xyz"]:
        raise ValueError(f"{record['case']}: label size differs from the verified geometry")
    spacing = np.asarray(geometry["spacing_xyz_mm"], dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError(f"{record['case']}: invalid verified spacing")
    # A known correction in one field does not exempt the other fields.
    for field, value in (("spacing_xyz_mm", target_image.GetSpacing()), ("origin_xyz", target_image.GetOrigin()),
                         ("direction", target_image.GetDirection())):
        if (field in geometry and field not in row["metadata_fields_requiring_correction"]
                and not np.allclose(value, geometry[field], rtol=0, atol=1e-5)):
            raise ValueError(f"{record['case']}: label header {field} differs from the verified geometry")
    return tuple(reversed(geometry["spacing_xyz_mm"])), geometry


def score_run(run, checkpoint_name, network, device, manifest, target_dir, save_predictions, ceiling_dir,
              upsample=DEFAULT_UPSAMPLE, split="valid"):
    import torch
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    from levelkey.evaluation.volumes import prepare_validation
    checkpoint = run / f"{checkpoint_name}.pt"
    digest = file_hash(checkpoint)
    results_path = target_dir / "results.json"
    status = read_json(run / "result.json")
    if status["status"] != "completed":
        raise ValueError(f"{run} has not completed training")
    network = network or status.get("primary_network") or (
        "student1" if read_json(run / "config.json")["method"] == "supervised" else "teacher1")
    protocol = comparison_protocol(run)
    ceiling_path = ceiling_dir / "results.json"
    sampling = reference_sampling(read_json(run / "config.json"))
    if ceiling_path.exists():
        upper = read_json(ceiling_path)
        check_scoring_metadata(ceiling_path, upper, manifest, upsample, split)
        check_case_inventory(run, split, upper["cases"], upper["per_case"])
    if results_path.exists():
        previous = read_json(results_path)
        if (previous["checkpoint_sha256"] != digest or previous["checkpoint_kind"] != checkpoint_name
                or previous["network"] != network or previous.get("comparison_protocol", protocol) != protocol):
            raise FileExistsError(f"{results_path} scores a different checkpoint, network or data split")
        check_scoring_metadata(results_path, previous, manifest, upsample, split)
        check_case_inventory(run, split, previous["cases"], previous["per_case"])
        if previous.get("reference_sampling", sampling) != sampling:
            raise ValueError(f"{results_path}: cached reference sampling differs from the run")
        missing = save_predictions and not _predictions_complete(target_dir, previous)
        if not missing and ceiling_path.exists():
            print(f"skip {run} (already scored)", flush=True)
            return dict(previous, comparison_protocol=protocol, upsample=upsample, reference_sampling=sampling)
    model, cfg, payload = load_model(checkpoint, device)
    step = payload["step"]
    if reference_sampling(payload["config"]) != sampling:
        raise ValueError(f"{run}: reference sampling differs from the checkpoint")
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split=split)
    check_case_inventory(run, split, records)
    training = run / f"valid_step_{step}.json"
    recorded, logged = None, None
    if split != "valid":
        print(f"{split} split: training kept no counts to cross-check", flush=True)
    elif training.exists():
        log = json.loads(training.read_text())
        recorded = {c["case"]: c["classes"] for c in log[network]["cases"]}
        logged = check_method(recorded_upsample(log, network))
        if set(recorded) != {r["case"] for r in records}:
            raise ValueError(f"{run}: validation cases differ from training validation")
    else:
        print(f"WARNING {training} missing: Dice/IoU not cross-checked", flush=True)
    steps_per_epoch = json.loads((run / "split.json").read_text())["steps_per_epoch"]
    indices = {name: index for index, name in enumerate(dataset.names)}
    online = None
    if hasattr(dataset, "test_source"):
        online = dataset.reference_cache = OnlineReference(dataset, indices, device, cfg.eval_batch_size)
    ceiling = None if ceiling_path.exists() else []
    cases = []
    model.eval()
    with torch.inference_mode():
        for number, record in enumerate(records, 1):
            image = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(image)
            if list(target.shape) != list(record["array_shape_zyx"]):
                raise ValueError(f"{record['case']}: reference changed since the audit")
            spacing, geometry = verified_spacing(record, manifest, image)
            if online is not None:
                online.load(record)
            volumes = predict_case(model, dataset, indices, record, device, network, cfg.eval_batch_size,
                                   (upsample,) + ((logged,) if logged else ()))
            prediction = volumes[upsample]
            rows = case_rows(prediction, target, spacing)
            if recorded is not None:
                for row, expected in zip(rows if logged == upsample else case_rows(volumes[logged], target, spacing),
                                         recorded[record["case"]], strict=True):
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
                prediction_path = target_dir / "predictions" / f"{record['case']}.mha"
                save_volume(prediction_path, prediction, reference)
                cases[-1]["prediction_sha256"] = file_hash(prediction_path)
            if ceiling is not None:
                upper = ceiling_case(dataset, record, cfg.image_size, upsample)
                tissue_c, confusion_c = tissue_and_confusion(upper, target)
                ceiling.append({"case": record["case"], "classes": case_rows(upper, target, spacing),
                                "tissue_dice": tissue_c, "confusion": confusion_c})
            print(f"{run.name} {record['case']} {number}/{len(records)}", flush=True)
    if ceiling is not None:
        write_json(ceiling_path, {
            **scoring_metadata(manifest, split),
            "image_size": cfg.image_size, "split": split, "upsample": upsample, "policy": policy(upsample),
            "meaning": "reference labels -> torch nearest to the network grid -> back with "
                       f"{upsample}; the score of a perfect network-grid prediction under this protocol",
            **aggregate(ceiling), "cases": [{**c, "confusion": c["confusion"].tolist()} for c in ceiling]})
    result = {**scoring_metadata(manifest, split), "comparison_protocol": protocol,
              "run": str(run), "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
              "checkpoint_kind": checkpoint_name, "step": step, "epoch": step / steps_per_epoch,
              "max_steps": cfg.max_steps, "network": network, "split": split,
              "valid_selected": checkpoint_name == "best", "image_size": cfg.image_size,
              "slice_context": cfg.slice_context, "reference_condition": cfg.reference_condition,
              "reference_sampling": sampling,
              "counts_match_training_validation": recorded is not None,
              "training_validation_upsample": logged, "upsample": upsample,
              "policy": policy(upsample),
              **aggregate(cases), "cases": [{**c, "confusion": c["confusion"].tolist()} for c in cases]}
    write_json(results_path, result)
    del model
    return result


# ------------------------------------------------------------------ tables ---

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


def summarize(evaluation, scored, upsample=DEFAULT_UPSAMPLE):
    tables = {name: [] for name in ("overall", "per_group", "per_class", "per_case", "paired")}
    ceiling = sorted(evaluation.glob("ceiling_*/results.json"))
    entries = [("-", path.parent.name, json.loads(path.read_text()), {}) for path in ceiling]
    entries += [(group, arm, result, {"step": result["step"], "epoch": result["epoch"],
                                      "checkpoint": result["checkpoint_kind"], "network": result["network"],
                                      "reference_sampling": result.get("reference_sampling")})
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
    if not tables["paired"]:
        # A study can lose all pairs when arms are archived. Never expose an old comparison.
        (evaluation / "paired.csv").unlink(missing_ok=True)
    write_json(evaluation / "policy.json", policy(upsample))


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
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in selected):
            raise ValueError("--runs requires paths relative to the study directory")
        runs = [output_dir / name for name in selected]
    else:
        runs = sorted(path.parent for path in output_dir.rglob("result.json")
                      if "evaluation" not in path.relative_to(output_dir).parts
                      and read_json(path).get("status") == "completed")
    for run in runs:
        if not (run / "result.json").is_file():
            raise FileNotFoundError(f"{run} has no result.json")
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="study directory with the runs")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--split", choices=("valid", "test"), default="valid",
                        help="test only on explicit request, for a design already fixed on valid")
    parser.add_argument("--runs", nargs="+", help="run directories relative to --output-dir (default: all)")
    parser.add_argument("--network", choices=("teacher1", "student1"), help="default: the run's primary network")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--no-predictions", action="store_true", help="do not save predicted .mha volumes")
    parser.add_argument("--upsample", choices=UPSAMPLE_METHODS, default=DEFAULT_UPSAMPLE,
                        help="network grid -> native grid (default offset_linear -> <checkpoint>_valid_offset_linear/; "
                             "nearest -> <checkpoint>_valid/)")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    output_dir = args.output_dir.resolve()
    runs = find_runs(output_dir, args.runs)
    if not runs:
        parser.error("No runs found")
    by_network = {}
    for run in runs:
        primary = "student1" if read_json(run / "config.json")["method"] == "supervised" else "teacher1"
        by_network.setdefault(args.network or primary, []).append(run)
    manifest = read_json(args.geometry_manifest)
    for network, selected in by_network.items():
        _score_network(args, output_dir, selected, network, device, manifest)


def _score_network(args, output_dir, runs, network, device, manifest):
    evaluation = evaluation_directory(output_dir, args.checkpoint, args.upsample, network, args.split)
    scored = {}
    for run in runs:
        relative = run.relative_to(output_dir)
        group = str(relative.parent) if str(relative.parent) != "." else "-"
        arm = run.name
        if (group, arm) in scored:
            raise ValueError(f"Duplicate run {group}/{arm}")
        image_size = json.loads((run / "config.json").read_text())["image_size"]
        scored[(group, arm)] = score_run(run, args.checkpoint, network, device, manifest,
                                         evaluation / relative, not args.no_predictions,
                                         evaluation / f"ceiling_{image_size}", args.upsample, args.split)
    # Tables cover every run scored so far for this checkpoint, not only this invocation's --runs.
    for path in sorted(evaluation.rglob("results.json")):
        relative = path.parent.relative_to(evaluation)
        group = str(relative.parent) if str(relative.parent) != "." else "-"
        if (group, relative.name) in scored:
            continue
        result = read_json(path)
        check_scoring_metadata(path, result, manifest, args.upsample, args.split)
        if relative.parts[0].startswith("ceiling_"):
            continue
        if result["network"] != network or result["checkpoint_kind"] != args.checkpoint:
            raise ValueError(f"{path}: incompatible network or checkpoint")
        # A derived arm (e.g. +edge) shares its base run's config and split.
        run = output_dir / relative.parent / Path(result["run"]).name
        if not run.is_dir():
            run = Path(result["run"])
        protocol = comparison_protocol(run)
        sampling = reference_sampling(read_json(run / "config.json"))
        check_case_inventory(run, args.split, result["cases"], result["per_case"])
        if (result.get("comparison_protocol", protocol) != protocol
                or result.get("reference_sampling", sampling) != sampling
                or file_hash(run / f"{args.checkpoint}.pt") != result["checkpoint_sha256"]):
            raise ValueError(f"{path}: cached checkpoint or protocol changed")
        scored[(group, relative.name)] = dict(result, comparison_protocol=protocol, upsample=args.upsample,
                                              reference_sampling=sampling)
    summarize(evaluation, scored, args.upsample)
    print_overall(scored, evaluation)
    if args.checkpoint == "best":
        print("\nNOTE: best.pt was selected on " + ("these validation cases; report it as optimistic."
                                                   if args.split == "valid" else "the validation cases."))
    print(f"\nTables: {evaluation}")


if __name__ == "__main__":
    main()
