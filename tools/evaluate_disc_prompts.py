"""Paired valid-only evaluation of local disc prompts on saved V7 edge-cc volumes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import disc_prompts as dp
from tools.edge_refiner import in_plane, normalise
from tools.train_disc_prompts import attributes, protocol, load_volume
from levelkey.evaluation.numbering import numbering_metrics
from levelkey.evaluation.scoring import bootstrap, distance_summary, surface_distances
from levelkey.utils import file_hash, read_json, write_json


def contour_hits(gt, prediction, sampling):
    """Symmetric in-plane 1 mm contour match. Count both directions, including unmatched slices."""
    contours = []
    for plane in (gt, prediction):
        disc = plane >= 11
        contours.append(np.argwhere(disc & ~ndi.binary_erosion(disc, dp.CROSS)) * sampling)
    a, b = contours
    hits = 0
    if len(a) and len(b):
        hits = sum(int((cKDTree(x).query(y)[0] <= 1.0).sum()) for x, y in ((a, b), (b, a)))
    return np.array([hits, len(a) + len(b)])


def measurements(gt, pred, spacing, matrix, axis, base):
    """Only disc classes change. Use score.py's unchanged surfaces for other classes."""
    g, p, h = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    dice = 200 * h / np.maximum(g + p, 1)
    fg = np.arange(20) > 0
    hd, assd = [], []
    gt_boxes, pred_boxes = ndi.find_objects(gt, max_label=19), ndi.find_objects(pred, max_label=19)
    for c in np.flatnonzero(fg & (g > 0) & (p > 0)):
        if c < 11:
            row = base["classes"][c-1]
        else:
            box = tuple(slice(min(a.start, b.start), max(a.stop, b.stop))
                        for a, b in zip(gt_boxes[c-1], pred_boxes[c-1]))
            row = distance_summary(*surface_distances(pred[box] == c, gt[box] == c, spacing))
        hd.append(row["hd95_mm"])
        assd.append(row["assd_mm"])
    sampling = in_plane(spacing, axis)
    hits, total = sum(contour_hits(a, b, sampling)
                      for a, b in zip(np.moveaxis(gt, axis, 0), np.moveaxis(pred, axis, 0)))
    wrong = numbering_metrics(matrix)
    return dict(dice=float(dice[fg & (g > 0)].mean()), union=float(dice[fg & (g+p > 0)].mean()),
                disc_dice=float(dice[(np.arange(20) >= 11) & (g > 0)].mean()),
                bg_as_disc=int(matrix[0, 11:].sum()), disc_as_bg=int(matrix[11:, 0].sum()),
                contour_1mm=100 * int(hits) / int(total), hd95=float(np.mean(hd)), assd=float(np.mean(assd)),
                wrong=int(wrong["wrong"]), covered=int(wrong["tissue_correct"]),
                severe=int((wrong["conditional_wrong_level_percent"] or 0) > 5))


def predict(image, base, spacing, axis, models, banks, codes, shuffled, threshold):
    outputs = {name: base.copy() for name in models}
    if "text" in models:
        outputs["shuffled"] = base.copy()
    planes = {key: np.moveaxis(value, axis, 0) for key, value in outputs.items()}
    for i, (img, labels) in enumerate(zip(np.moveaxis(image, axis, 0), np.moveaxis(base, axis, 0))):
        sample = dp.points(normalise(img), labels, in_plane(spacing, axis))
        if sample is None:
            continue
        indices, level, features = sample
        x = torch.from_numpy(features)
        for name, volume in planes.items():
            key = "text" if name == "shuffled" else name
            prompt = (shuffled if name == "shuffled" else codes)[level.astype(int)-11]
            logits = models[key](x, banks[key][prompt]).numpy()
            volume[i] = dp.correct(labels, indices, level, logits, threshold)
    return outputs


@torch.inference_mode()
def evaluate_case(case, record, base_row, geometry, root, folder, models, payload, slots, shuffled, output):
    path = folder / "predictions" / f"{case}.mha"
    mha = sitk.ReadImage(str(path))
    if (list(mha.GetSize()) != geometry["size_xyz"] or
            not np.allclose(mha.GetSpacing(), geometry["spacing_xyz_mm"], atol=1e-5, rtol=0) or
            not np.allclose(mha.GetDirection(), geometry["direction"], atol=1e-5, rtol=0) or
            not np.allclose(mha.GetOrigin(), geometry["origin_xyz"], atol=1e-5, rtol=0)):
        raise ValueError(f"{case}: incompatible prediction geometry")
    base = sitk.GetArrayFromImage(mha)
    spacing, axis = tuple(reversed(mha.GetSpacing())), record["slice_axis"]
    image = load_volume(root/"image", case)
    if base.shape != image.shape or base.max() > 19:
        raise ValueError(f"{case}: invalid prediction")
    outputs = predict(image, base, spacing, axis, models, payload["banks"], slots, shuffled,
                      payload["receipt"]["threshold"])
    # Read validation labels only after every variant has produced its mask.
    gt = load_volume(root/"label", case)
    matrix = np.bincount(gt.ravel().astype(np.int32)*20 + base.ravel(), minlength=400).reshape(20, 20)
    if not np.array_equal(matrix, base_row["confusion"]):
        raise ValueError(f"{case}: prediction differs from edge-cc score")
    stats = {}
    for name, pred in dict(edge_cc=base, **outputs).items():
        mask = pred != base
        updated = matrix.copy()
        np.add.at(updated, (gt[mask], base[mask]), -1)
        np.add.at(updated, (gt[mask], pred[mask]), 1)
        stats[name] = measurements(gt, pred, spacing, updated, axis, base_row)
        stats[name]["edits"] = int(mask.sum())
        if name in ("text", "visual"):
            np.savez_compressed(output / f"{case}_{name}.npz", flat_index=np.flatnonzero(mask),
                                new_label=pred[mask], base_sha256=file_hash(path))
    print(case, "visual edits", stats["visual"]["edits"], flush=True)
    return stats


METRICS = ("contour_1mm", "dice", "disc_dice", "union", "hd95", "assd")


def summarize(rows):
    variants = list(next(iter(rows.values())))

    def values(variant, key):
        return np.array([row[variant][key] for row in rows.values()])

    def compare(name, ref):
        paired = {}
        for k in METRICS:
            diff = values(name, k) - values(ref, k)
            paired[k] = dict(delta=float(diff.mean()), ci95=bootstrap(diff),
                             positive=int((diff > 0).sum()), negative=int((diff < 0).sum()))
        return paired

    summary = {}
    for name in variants:
        avg = {k: float(values(name, k).mean()) for k in METRICS}
        counts = {k: int(values(name, k).sum()) for k in ("edits", "bg_as_disc", "disc_as_bg", "severe")}
        summary[name] = dict(**avg, **counts,
                             pooled_wrong_pct=100 * int(values(name, "wrong").sum()) / int(values(name, "covered").sum()))
    text_minus = {ref: compare("text", ref) for ref in variants if ref != "text"} if "text" in variants else {}
    return summary, text_minus, compare("visual", "edge_cc")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gradings", type=Path)
    parser.add_argument("--visual-only", action="store_true", help="Evaluate without reading any grading data")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    payload = torch.load(args.model, map_location="cpu", weights_only=True)
    if payload["format"] != "disc_prompts_v1":
        raise ValueError("Unsupported prompt head")
    info = payload["receipt"]
    run = Path(info["run"])
    cfg, split, manifest = protocol(run)
    folder = run.parents[1]/"evaluation/last_valid_offset_linear"/run.parent.name/(run.name + "+edge-cc")
    base = read_json(folder/"results.json")
    if (file_hash(run/"split.json") != info["split_sha256"] or base["network"] != "teacher1"
            or base["level_rule"] != "component" or base["split"] != "valid" or base["upsample"] != "offset_linear"
            or base["checkpoint_sha256"] != file_hash(run/"last.pt")
            or sorted(base["refiner"]["labelled_cases"]) != info["cases"]):
        raise ValueError("Frozen arm, refiner, or training split mismatch")
    cases = sorted(split["validation_cases"])
    expected = {c["case"]: c for c in base["cases"]}
    audit = {r["case"]: r for r in read_json(run/"validation_audit.json") if r["split"] == "valid"}
    if sorted(expected) != cases or sorted(audit) != cases or set(cases) & set(info["cases"]):
        raise ValueError("Inconsistent validation split")
    geometry = {r["case"]: r["verified_geometry"] for r in manifest["records"] if r["split"] == "valid"}
    if args.visual_only:
        slots, missing = np.zeros((len(cases), 9), dtype=np.int64), None
    else:
        slots, _, missing = attributes(manifest, cases, "valid", args.gradings, info["seed"]+1, payload["donors"])
    # Derange entire reports across patients, keeping the same relative level lookup.
    order = np.random.default_rng(info["seed"]).permutation(len(cases))
    shuffled = np.empty_like(slots)
    shuffled[order] = slots[np.roll(order, 1)]
    models = {}
    for name, weights in payload["heads"].items():
        if args.visual_only and name != "visual":
            continue
        model = dp.DiscHead(info["feature_count"])
        model.load_state_dict(weights, strict=True)
        models[name] = model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(cfg["root_path"]).parent/"mha/valid"
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {case: pool.submit(evaluate_case, case, audit[case], expected[case], geometry[case], root,
                                  folder, models, payload, slots[i], shuffled[i], args.output)
                for i, case in enumerate(cases)}
        rows = {case: job.result() for case, job in jobs.items()}
    summary, paired, visual_minus_edge_cc = summarize(rows)
    for k, field, scale in [("dice", "dice", 100), ("hd95", "hd95_mm", 1), ("assd", "assd_mm", 1)]:
        if not np.isclose(summary["edge_cc"][k], base["overall"][field] * scale, atol=1e-6, rtol=0):
            raise ValueError(f"Baseline {k} mismatch")
    write_json(args.output/"results.json", dict(base=str(folder), model_sha256=file_hash(args.model),
               imputed_slots=missing, cases=rows, summary=summary, text_minus=paired,
               visual_minus_edge_cc=visual_minus_edge_cc))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
