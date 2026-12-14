"""Is the ~1 px over-segmentation a calibration offset? Background-scale sweep after V7 upsampling.

    python tools/boundary_bias.py --study "$STUDY" --budget 10 --arms MT A JOINT-pos-TA \
        --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" --device cuda:0

Zero training, valid only. Each arm's checkpoint gives the same logits as
``scripts/score.py --upsample offset_linear``; after the linear-offset upsampling the
background probability is multiplied by a scale w before the argmax (w > 1 shrinks every
foreground structure at its border with background, w < 1 grows it). w = 1 must reproduce
score.py's offset_linear counts exactly (asserted when that results.json exists).

One scalar is chosen by leave-one-case-out on the valid cases: every case is scored with
the w that maximises the mean Dice of the other cases, so the reported gain is not tuned
on the case it is measured on. Pre-set reading:
  * LOO gain >= 1 Dice point with CI > 0: the dilation is mostly a calibration offset;
    fix it in training (loss / calibration), cheap.
  * gain < 1 point: the boundary errors are local; resolution (384 input or a
    native-resolution boundary head) is the next lever.
Also reports, at w = 1, how far an uncertain-point refiner (PointRend-style: re-predict only
the voxels whose top-two V7 probability margin is below m) could go: share of voxels touched,
share of wrong voxels inside them, and the Dice if those voxels were set to the GT (oracle).
Pre-set: oracle gain >= 2 points at m = 0.5 while touching <= 5% of voxels -> a native-resolution
point refiner has room; < 50% of wrong voxels covered at m = 0.5 -> the errors are confident and
need de-biasing, not uncertain-point refinement.
Writes <study>/evaluation/<checkpoint>_valid_offset_linear/pctXX/boundary_bias.md (+ .json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAMILY = np.array([0] + [1] * 9 + [2] + [3] * 9)
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
MARGINS = (0.1, 0.2, 0.3, 0.5)


def uncertainty_coverage(prediction, target, margin, margins=MARGINS):
    """Per margin m: voxels with top-two margin < m, wrong voxels among them, oracle confusion."""
    wrong = prediction != target
    out = {}
    for m in margins:
        uncertain = margin < m
        oracle = np.where(uncertain, target, prediction)
        out[m] = {"voxels": int(target.size), "touched": int(uncertain.sum()), "wrong": int(wrong.sum()),
                  "covered": int((wrong & uncertain).sum()),
                  "confusion": np.bincount(target.ravel() * 20 + oracle.ravel(), minlength=400).reshape(20, 20)}
    return out


def case_scores(confusion):
    """Main Dice (GT-present classes), tissue Dice and pred/GT foreground ratio from a 20x20 confusion."""
    gt, pred, hit = confusion.sum(1), confusion.sum(0), np.diag(confusion)
    present = np.flatnonzero(gt[1:]) + 1
    dice = float(np.mean(2 * hit[present] / (gt[present] + pred[present])))
    tissue = {}
    for value, name in ((1, "vertebra"), (2, "canal"), (3, "disc")):
        rows, cols = FAMILY == value, FAMILY == value
        g, p = confusion[rows].sum(), confusion[:, cols].sum()
        tissue[name] = float(2 * confusion[np.ix_(rows, cols)].sum() / (g + p)) if g else None
    return {"dice": 100 * dice, **{f"tissue_{k}": None if v is None else 100 * v for k, v in tissue.items()},
            "fg_ratio": float(pred[1:].sum() / gt[1:].sum())}


def sweep_arm(run, checkpoint, network, scales, manifest, device, expected=None):
    """({case: {scale: confusion[20,20]}}, network, {case: uncertainty coverage at w = 1}) for one run."""
    import SimpleITK as sitk
    import torch
    from levelkey.cli.score import _network_outputs, verified_spacing
    from levelkey.data.volume import reconstruct
    from levelkey.evaluation.scoring import OffsetLinear
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    model, cfg, _ = load_model(run / f"{checkpoint}.pt", device)
    network = network or cfg.primary_network
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split="valid")
    indices = {name: index for index, name in enumerate(dataset.names)}
    linear, out, coverage = OffsetLinear(), {}, {}
    model.eval()
    with torch.inference_mode():
        for record in records:
            image = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(image).astype(np.int64)
            verified_spacing(record, manifest, image)
            slices = {w: [] for w in scales}
            margins = []
            for scores, shape, logits in _network_outputs(model, dataset, indices, record, device, network,
                                                          cfg.eval_batch_size):
                probabilities = scores.float().softmax(0) if logits else scores
                maps = linear.interpolate(probabilities, shape)
                top = maps.topk(2, dim=0).values
                margins.append((top[0] - top[1]).cpu().numpy().astype(np.float32).T.copy())
                for w in scales:
                    scaled = maps.clone()
                    scaled[0] *= w
                    slices[w].append(scaled.argmax(0).cpu().numpy().astype(np.uint8).T.copy())
            layout = (record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"])
            out[record["case"]] = {}
            for w in scales:
                prediction = reconstruct(slices[w], *layout).astype(np.int64)
                out[record["case"]][w] = np.bincount(target.ravel() * 20 + prediction.ravel(),
                                                     minlength=400).reshape(20, 20)
                if w == 1.0:
                    coverage[record["case"]] = uncertainty_coverage(prediction, target,
                                                                    reconstruct(margins, *layout))
            if expected is not None:
                confusion = out[record["case"]][1.0]
                for row in expected[record["case"]]["classes"]:
                    c = row["class_id"]
                    got = (int(confusion[c].sum()), int(confusion[:, c].sum()), int(confusion[c, c]))
                    want = (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"])
                    if got != want:
                        raise AssertionError(f"{run.name} {record['case']} class {c}: w=1 counts {got} differ "
                                             f"from score.py offset_linear {want}")
            print(f"{run.name} {record['case']}", flush=True)
    del model
    return out, network, coverage


def leave_one_out(per_case, scales):
    cases = sorted(per_case)
    table = np.array([[per_case[c][w]["dice"] for w in scales] for c in cases])
    chosen, loo = [], []
    for i in range(len(cases)):
        # With a single case there is nothing to choose on: keep w = 1.
        j = (int(np.argmax(np.delete(table, i, axis=0).mean(0))) if len(cases) > 1
             else list(scales).index(1.0))
        chosen.append(scales[j])
        loo.append(table[i, j])
    return cases, table, chosen, np.array(loo)


def report(results, scales, budget):
    from levelkey.evaluation.scoring import bootstrap
    one = scales.index(1.0)
    lines = [f"# Background-scale sweep after V7 upsampling (pct{budget}, valid)", "",
             "w multiplies the upsampled background probability before the argmax; w > 1 shrinks "
             "foreground at its border with background. LOO = each case scored with the w chosen on the "
             "other cases.", "",
             "| arm | Dice w=1 | LOO Dice | LOO Δ [95% CI] | chosen w (cases) | best fixed w | Dice at best w |",
             "|---|---:|---:|---|---|---:|---:|"]
    for arm, data in results.items():
        cases, table, chosen, loo = leave_one_out(data["per_case"], scales)
        diff = loo - table[:, one]
        low, high = bootstrap(diff)
        best = int(np.argmax(table.mean(0)))
        counts = {w: chosen.count(w) for w in sorted(set(chosen))}
        lines.append(f"| {arm} | {table[:, one].mean():.2f} | {loo.mean():.2f} | {diff.mean():+.2f} "
                     f"[{low:+.2f}, {high:+.2f}] | " + ", ".join(f"{w:g}×{n}" for w, n in counts.items())
                     + f" | {scales[best]:g} | {table[:, best].mean():.2f} |")
        data["loo"] = {"cases": cases, "chosen": chosen, "loo_dice": loo.tolist(),
                       "delta": float(diff.mean()), "ci": [low, high]}
    for arm, data in results.items():
        lines += ["", f"## {arm}: mean over cases per w", "",
                  "| w | Dice | vertebra | canal | disc | pred/GT foreground |", "|---:|---:|---:|---:|---:|---:|"]
        for w in scales:
            rows = [data["per_case"][c][w] for c in sorted(data["per_case"])]
            mean = {}
            for key in rows[0]:
                values = [r[key] for r in rows if r[key] is not None]
                mean[key] = f"{np.mean(values):.{3 if key == 'fg_ratio' else 2}f}" if values else "–"
            lines.append(f"| {w:g} | {mean['dice']} | {mean['tissue_vertebra']} | {mean['tissue_canal']} "
                         f"| {mean['tissue_disc']} | {mean['fg_ratio']} |")
    lines += ["", "## Uncertainty coverage at w = 1 (upper bound of an uncertain-point refiner)", "",
              "touched = voxels with top-two V7 probability margin < m; covered = wrong voxels among them; "
              "oracle = Dice if every touched voxel took its GT label (means over cases).", "",
              "| arm | m | touched % | covered % of wrong | oracle Dice | oracle Δ |", "|---|---:|---:|---:|---:|---:|"]
    for arm, data in results.items():
        base = np.mean([data["per_case"][c][1.0]["dice"] for c in sorted(data["per_case"])])
        for m, rows in data.get("coverage_summary", {}).items():
            lines.append(f"| {arm} | {m:g} | {rows['touched_pct']:.2f} | {rows['covered_pct']:.1f} | "
                         f"{rows['oracle_dice']:.2f} | {rows['oracle_dice'] - base:+.2f} |")
    lines += ["", "Reading (pre-set): LOO gain >= 1 point with CI > 0 -> calibration offset, fix in training; "
              "< 1 point -> local boundary errors, resolution is the next lever. Oracle gain >= 2 points at "
              "m = 0.5 with <= 5% of voxels touched -> a native-resolution point refiner has room; < 50% of "
              "wrong voxels covered at m = 0.5 -> the errors are confident, de-bias first."]
    return lines


def summarize_coverage(coverage):
    """Means over cases per margin, plus per-case oracle Dice."""
    summary = {}
    for m in MARGINS:
        rows = [coverage[c][m] for c in sorted(coverage)]
        summary[m] = {"touched_pct": float(np.mean([100 * r["touched"] / r["voxels"] for r in rows])),
                      "covered_pct": float(np.mean([100 * r["covered"] / max(r["wrong"], 1) for r in rows])),
                      "oracle_dice": float(np.mean([case_scores(r["confusion"])["dice"] for r in rows]))}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--network", choices=("teacher1", "student1"))
    parser.add_argument("--scales", type=float, nargs="+", default=list(SCALES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    args = parser.parse_args(argv)
    from levelkey.cli.score import evaluation_directory
    from levelkey.utils import resolve_device
    scales = sorted(set(args.scales) | {1.0})
    device = resolve_device(args.device)
    manifest = json.loads(args.geometry_manifest.read_text())
    study = args.study.resolve()
    evaluation = evaluation_directory(study, args.checkpoint, "offset_linear", args.network) / f"pct{args.budget}"
    results = {}
    for arm in args.arms:
        run = study / f"pct{args.budget}" / arm
        scored = evaluation / arm / "results.json"
        expected = ({c["case"]: c for c in json.loads(scored.read_text())["cases"]} if scored.exists() else None)
        if expected is None:
            print(f"WARNING {scored} missing: w=1 not cross-checked against score.py", flush=True)
        confusions, network, coverage = sweep_arm(run, args.checkpoint, args.network, scales, manifest, device,
                                                  expected)
        results[arm] = {"network": network, "checked_against_score": expected is not None,
                        "per_case": {case: {w: case_scores(cm) for w, cm in by_scale.items()}
                                     for case, by_scale in confusions.items()},
                        "coverage_summary": summarize_coverage(coverage)}
    lines = report(results, scales, args.budget)
    evaluation.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (evaluation / "boundary_bias.md").write_text(text)
    (evaluation / "boundary_bias.json").write_text(json.dumps(
        {"scales": scales, "arms": {arm: {**d, "per_case": {c: {str(w): v for w, v in s.items()}
                                                              for c, s in d["per_case"].items()}}
                                    for arm, d in results.items()}}))
    print(text)
    print(f"Written: {evaluation / 'boundary_bias.md'}")


if __name__ == "__main__":
    main()
