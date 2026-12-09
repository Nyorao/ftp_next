"""Per-class volume metrics for scoring finished runs: overlap, surface distance, detection,
numbering, their aggregation over cases, and paired comparisons between arms.

Dice/IoU come from ``levelkey.data.volume.volume_metrics`` (the training validation counts);
the policy below is written into every results.json.
"""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects

from levelkey.data.volume import CLASS_NAMES, volume_metrics

GROUPS = {"vertebrae": range(1, 10), "canal": range(10, 11), "discs": range(11, 20)}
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
    "numbering": "levelkey.evaluation.numbering.numbering_metrics on the 20x20 confusion; pooled over cases "
                 f"for overall; catastrophic case = conditional wrong-level > {CATASTROPHIC_PERCENT}%",
    "spacing": "verified_geometry of data/spider_image_geometry_manifest.json (corrects SPIDER_126)",
    "paired": "arm_b - arm_a per case; 95% percentile bootstrap over cases (10000 draws, seed 0)",
    "resize": "network 224 grid -> PNG grid with torch 'nearest' (training protocol); see ceiling rows",
}
UPSAMPLE = {
    "nearest": POLICY["resize"],
    "offset_linear": "softmax on the network grid, separable linear interpolation to the PNG grid with one "
                     "constant offset (the mean shift of the training labels' floor-nearest sampling), "
                     "argmax; inference only, same checkpoint (tools/evaluate_upsampling.py V7); "
                     "ceiling rows push the GT through the same path",
}


def policy(upsample="nearest"):
    return {**POLICY, "resize": UPSAMPLE[upsample]}


# ------------------------------------------------------------- upsampling ---

def floor_index(n_in, n_out):
    """torch.nn.functional.interpolate(mode='nearest') source indices (float32, as torch)."""
    scale = np.float32(n_in) / np.float32(n_out)
    return np.minimum(np.floor(np.arange(n_out, dtype=np.float32) * scale).astype(np.int64), n_in - 1)


def offset_linear_matrix(n_native, n_small):
    """(n_native, n_small) linear interpolation with one constant offset (tools/resolution_ceiling.py V7).

    Small pixel j was sampled at floor(j * s), s = n_native / n_small, i.e. on average at
    j * s - delta with delta = mean(j * s - floor(j * s)). Native pixel i therefore reads small
    coordinate (i + delta) / s, clipped to [0, n_small - 1]."""
    scale = n_native / n_small
    j = np.arange(n_small)
    delta = float(np.mean(j * scale - floor_index(n_native, n_small)))
    c = np.clip((np.arange(n_native) + delta) / scale, 0.0, n_small - 1.0)
    j0 = np.minimum(np.floor(c).astype(np.int64), n_small - 1)
    j1 = np.minimum(j0 + 1, n_small - 1)
    t = c - j0
    w = np.zeros((n_native, n_small))
    np.add.at(w, (np.arange(n_native), j0), 1.0 - t)
    np.add.at(w, (np.arange(n_native), j1), t)
    return w


class OffsetLinear:
    """Probabilities [C, h, w] on the network grid (transposed layout) -> labels at ``shape``."""
    def __init__(self):
        self.cache = {}

    def matrix(self, n_native, n_small, device):
        key = (n_native, n_small, str(device))
        if key not in self.cache:
            import torch
            self.cache[key] = torch.as_tensor(offset_linear_matrix(n_native, n_small),
                                              dtype=torch.float32, device=device)
        return self.cache[key]

    def interpolate(self, probabilities, shape):
        """Class maps [C, *shape] before the argmax."""
        import torch
        rows = self.matrix(shape[0], probabilities.shape[-2], probabilities.device)
        cols = self.matrix(shape[1], probabilities.shape[-1], probabilities.device)
        return torch.einsum("ij,cjk,lk->cil", rows, probabilities.float(), cols)

    def __call__(self, probabilities, shape):
        return self.interpolate(probabilities, shape).argmax(0)

    def labels(self, small, shape):
        """Ceiling path: one-hot labels on the network grid, float64 argmax (ties -> lower class),
        exactly as tools/resolution_ceiling.py V7."""
        rows = offset_linear_matrix(shape[0], small.shape[0])
        cols = offset_linear_matrix(shape[1], small.shape[1])
        best = np.full(shape, -1.0)
        out = np.zeros(shape, dtype=np.uint8)
        for c in np.unique(small):
            up = rows @ (small == c).astype(np.float64) @ cols.T
            better = up > best
            best[better] = up[better]
            out[better] = c
        return out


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
    from levelkey.evaluation.numbering import numbering_metrics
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
    from levelkey.evaluation.volumes import anatomical_diagnostics
    anatomy = anatomical_diagnostics(prediction, target)
    return anatomy["tissue_dice"], np.asarray(anatomy["confusion_gt_rows_pred_columns"], dtype=np.int64)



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
