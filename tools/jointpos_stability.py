"""Why does JOINT-pos fall apart late in a 200-epoch run? Zero-training diagnostics on finished runs.

Nothing here trains, resumes or changes a run; outputs go to --output-dir only.

  history  CPU, seconds. Reads every <run>/valid_step_*.json and <run>/metrics.jsonl (any arm:
           MT, A, JOINT-pos). Per evaluation: overall and per-class Dice of teacher1 and student1,
           tissue Dice, wrong-level rate, pred/GT volume of every class, and for the watched
           classes where their voxels went (GT -> predicted label) and where their predictions
           came from (predicted <- GT). Per class: best epoch, last value, the epoch from which
           it stayed >= --drop pp below its best. Training dynamics per --window epochs:
           supervised and pseudo-label loss, coverage, gradient norm (and share of clipped
           steps), reference gates, CRF gamma, and the pseudo-label class share on the
           unlabelled half of each batch (what the EMA teacher taught, no GT needed).
  inputs   CPU, minutes. The frozen-A probabilities that JOINT-pos reads as V, against GT, on
           (a) the run's labelled training cases, (b) --unlabeled-cases K unlabelled training
           cases, (c) valid: A's Dice, confidence and entropy. A labelled >> unlabelled gap means
           the reference branches see near-GT V exactly where GT also supervises the output.
           Also checks that every train/valid case orders its labels the same way along SI
           (a flipped or odd case hurts position-keyed branches specifically).
  probe    GPU or CPU, minutes. Checkpoints (best.pt, last.pt) on the same three groups, with
           interventions on the reference inputs: no_case / no_nb (one branch off), no_ref (both
           off: CRF path only), V_onehot (A's argmax as one-hot: sharp, like A on its own
           training labels), V_T2 (A at temperature 2: softer), V_gt (GT one-hot; oracle probe,
           never for selection). Also branch residual / feature norm ratio, pred/GT and false
           positives by distance from the GT max-canal slice, and the precision of confident
           pseudo labels (thresholds of the run) on the unlabelled cases.

Usage (S = outputs/<study>, e.g. outputs/jointpos_mt_long_200e_seed42_newsplit):
  python tools/jointpos_stability.py history --run-dir S/pct10/MT --run-dir S/pct10/JOINT-pos \
      --output-dir outputs/jointpos_stability
  python tools/jointpos_stability.py inputs --run-dir S/pct10/JOINT-pos --output-dir outputs/jointpos_stability
  python tools/jointpos_stability.py probe --run JOINT_best=S/pct10/JOINT-pos/best.pt \
      --run JOINT_last=S/pct10/JOINT-pos/last.pt --run MT_last=S/pct10/MT/last.pt \
      --output-dir outputs/jointpos_stability
Each command writes <output-dir>/<command>/report.md (+ results.json). Send back the report.md
files. probe checks its valid baseline against the run's valid_step_<step>.json (same predicted
voxel count per class) unless --no-verify.

Groups (b) open the labels of K unlabelled training cases, and the SI check opens the labels of
all train/valid cases. This is for diagnosis only: nothing is trained or selected on them, and
the test split is never read.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

NAMES = ("bg", "L5", "L4", "L3", "L2", "L1", "T12", "T11", "T10", "T9", "canal",
         "L5/S1", "L4/L5", "L3/L4", "L2/L3", "L1/L2", "T12/L1", "T11/T12", "T10/T11", "T9/T10")
VERTEBRA = tuple(range(1, 10))
DISC = tuple(range(11, 20))
CANAL = 10
FOREGROUND = tuple(range(1, 20))
DEFAULT_WATCH = (1, 10, 9)
LATERAL_BINS = ((0, 0), (1, 2), (3, 5), (6, 10 ** 6))
VARIANTS = ("base", "no_case", "no_nb", "no_ref", "V_onehot", "V_T2", "V_gt")
SCALARS = ("loss", "supervised_s1", "unsupervised_s1", "unsupervised_weight", "coverage_s1",
           "foreground_coverage_s1", "background_coverage_s1", "predicted_foreground_fraction_s1",
           "grad_norm_s1", "lr",
           # F1 tissue anchor (pseudo_anchor=tissue); absent in other runs.
           "anchor_excluded_fraction", "anchor_excluded_selected_fraction",
           "anchor_foreground_on_a_background_selected_fraction",
           "anchor_background_on_a_foreground_selected_fraction")


# ----------------------------------------------------------------- helpers ---

def _plain(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=_plain))


def read_json(path):
    return json.loads(Path(path).read_text())


def fmt(value, digits=1, scale=1.0):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{scale * value:.{digits}f}"


def bin_text(lo, hi):
    return f"{lo} slices" if lo == hi else (f">= {lo} slices" if hi > 10 ** 5 else f"{lo}-{hi} slices")


def epoch_text(value):
    return "—" if value is None else f"{value:g}"


def ratio(a, b):
    return float(a) / float(b) if b else None


def mean_defined(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else None


def case_of(name):
    return name.rsplit("_", 2)[0]


def slice_index(name):
    return int(name.rsplit("_", 2)[1])


def group_by_case(names):
    groups = defaultdict(list)
    for name in names:
        groups[case_of(name)].append(name)
    return {case: sorted(values, key=slice_index) for case, values in sorted(groups.items())}


def read_png(path):
    with Image.open(path) as image:
        return np.asarray(image).astype(np.int64)          # PNG layout: rows = SI


def to_grid(png, size):
    """The training label resize: transpose (dataset convention), then torch legacy nearest."""
    import torch
    from torch.nn import functional as F
    value = torch.from_numpy(np.ascontiguousarray(png.T)).float()[None, None]
    return F.interpolate(value, size=size, mode="nearest")[0, 0].to(torch.uint8).numpy()


def to_native(label224, png_shape):
    """evaluate_volumes' resize: nearest from the network grid to the PNG grid, PNG layout."""
    import torch
    from torch.nn import functional as F
    value = torch.as_tensor(label224).float()[None, None]
    size = (png_shape[1], png_shape[0])                      # PIL size == transposed tensor shape
    return F.interpolate(value, size=size, mode="nearest")[0, 0].numpy().astype(np.uint8).T


def confusion(gt, pred):
    return np.bincount(gt.astype(np.int64).ravel() * 20 + pred.astype(np.int64).ravel(),
                       minlength=400).reshape(20, 20)


def dice_from_confusion(cm):
    """Per class Dice (None where GT absent), as volume_metrics; case Dice = mean over GT-present fg."""
    gt, pred = cm.sum(1), cm.sum(0)
    per_class = {}
    for c in FOREGROUND:
        per_class[c] = (2 * cm[c, c] / (gt[c] + pred[c])) if gt[c] else None
    return per_class, mean_defined(per_class.values())


def destinations(cm, c, top=4, axis="gt"):
    """GT row c -> predicted labels (axis gt) or predicted column c <- GT labels (axis pred), % shares."""
    row = cm[c] if axis == "gt" else cm[:, c]
    total = row.sum()
    if not total:
        return []
    order = np.argsort(-row)
    return [(int(k), 100.0 * row[k] / total) for k in order[:top] if row[k]]


def dest_text(pairs):
    return ", ".join(f"{NAMES[k]} {v:.0f}%" for k, v in pairs) or "—"


def parse_classes(text):
    return tuple(int(v) for v in text.split(",") if v.strip())


def pick_evenly(items, k):
    items = list(items)
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return items
    picks = np.unique(np.linspace(0, len(items) - 1, k).round().astype(int))
    return [items[i] for i in picks]


def run_label(run_dir):
    run_dir = Path(run_dir).resolve()
    return f"{run_dir.parent.name}/{run_dir.name}"


def steps_per_epoch(run_dir):
    for name in ("manifest.json", "split.json"):
        path = Path(run_dir) / name
        if path.exists():
            value = read_json(path).get("steps_per_epoch")
            if value:
                return int(value)
    raise FileNotFoundError(f"{run_dir}: steps_per_epoch not found in manifest.json or split.json")


# ----------------------------------------------------------------- history ---

def eval_snapshot(network_block):
    """Summaries of one network at one evaluation, from the training valid_step json."""
    cases = network_block["cases"]
    cm = sum(np.asarray(case["anatomy"]["confusion_gt_rows_pred_columns"], dtype=np.int64) for case in cases)
    gt, pred = cm.sum(1), cm.sum(0)
    per_class = {row["class_id"]: row["dice"] for row in network_block["per_class"]}
    tissue = {t: mean_defined(case["anatomy"]["tissue_dice"].get(t) for case in cases)
              for t in ("vertebra", "canal", "disc")}
    numbered = sum(case["anatomy"]["numbered_gt_pixels"] for case in cases)
    wrong = sum(case["anatomy"]["same_tissue_wrong_level_pixels"] for case in cases)
    overall = network_block["overall"]
    return dict(dice=overall["dice"], union=overall.get("dice_union_present"), per_class=per_class,
                tissue=tissue, wrong_level=ratio(wrong, numbered),
                pred_over_gt={c: ratio(pred[c], gt[c]) for c in FOREGROUND},
                missed=overall.get("missed_gt_class_case_pairs"), fp_absent=overall.get("fp_absent_gt_class_case_pairs"),
                confusion=cm)


def onset(series, best_index, threshold):
    """First evaluation after the best from which the class stays >= threshold below its best."""
    best = series[best_index][1]
    start = None
    for i in range(best_index + 1, len(series)):
        value = series[i][1]
        if value is not None and value < best - threshold:
            if start is None:
                start = i
        else:
            start = None
    return None if start is None else series[start][0]


def read_training_log(path, window, grad_clip):
    bins = defaultdict(lambda: dict(n=0, sums=defaultdict(float), counts=defaultdict(int), maxima={},
                                    lists=defaultdict(list), pred=np.zeros(20, np.int64),
                                    selected=np.zeros(20, np.int64), anchored=np.zeros(20, np.int64),
                                    clipped=0))
    nonfinite = 0
    with Path(path).open() as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                nonfinite += 1
                continue
            if row.get("kind") != "train":
                continue
            index = int(max(0.0, row["epoch"] - 1e-9) // window)
            b = bins[index]
            b["n"] += 1
            for key in SCALARS:
                value = row.get(key)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    b["sums"][key] += value
                    b["counts"][key] += 1
                    b["maxima"][key] = max(b["maxima"].get(key, -math.inf), value)
            if row.get("grad_norm_s1", 0) > grad_clip:
                b["clipped"] += 1
            for key in ("reference_gates", "reference_neighbor_gates", "context_gamma"):
                if isinstance(row.get(key), list):
                    b["lists"][key].append(row[key])
            if "predicted_pixels_per_class_s1" in row:
                b["pred"] += np.asarray(row["predicted_pixels_per_class_s1"], dtype=np.int64)
                b["selected"] += np.asarray(row["selected_pixels_per_class_s1"], dtype=np.int64)
            if "anchor_excluded_selected_pixels_per_class" in row:
                b["anchored"] += np.asarray(row["anchor_excluded_selected_pixels_per_class"], dtype=np.int64)
    out = []
    for index in sorted(bins):
        b = bins[index]
        row = dict(epochs=[index * window, (index + 1) * window], steps=b["n"],
                   clipped_share=b["clipped"] / b["n"] if b["n"] else None)
        for key in SCALARS:
            row[key] = b["sums"][key] / b["counts"][key] if b["counts"][key] else None
        row["grad_norm_max"] = b["maxima"].get("grad_norm_s1")
        for key, values in b["lists"].items():
            row[key] = np.asarray(values, dtype=np.float64).mean(0).tolist()
        total = b["pred"].sum()
        row["pseudo_share"] = (b["pred"] / total).tolist() if total else None
        row["pseudo_accepted"] = [ratio(s, p) for s, p in zip(b["selected"], b["pred"])] if total else None
        # Share of the teacher's class-c pixels that the tissue anchor removed after the confidence gate.
        row["anchor_removed"] = ([ratio(a, p) for a, p in zip(b["anchored"], b["pred"])]
                                 if total and b["anchored"].any() else None)
        out.append(row)
    return out, nonfinite


def history_run(run_dir, args):
    run_dir = Path(run_dir)
    spe = steps_per_epoch(run_dir)
    config = read_json(run_dir / "config.json")
    files = sorted(run_dir.glob("valid_step_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if not files:
        raise FileNotFoundError(f"{run_dir}: no valid_step_*.json")
    evaluations = {}
    for path in files:
        step = int(path.stem.rsplit("_", 1)[1])
        data = read_json(path)
        evaluations[step] = {network: eval_snapshot(block) for network, block in data.items()
                             if isinstance(block, dict) and "cases" in block}
    networks = sorted({n for snap in evaluations.values() for n in snap})
    steps = sorted(evaluations)
    primary = "student1" if config.get("method") == "supervised" else "teacher1"
    series = {n: [(s / spe, evaluations[s][n]["dice"]) for s in steps if n in evaluations[s]] for n in networks}
    best_index = int(np.argmax([v if v is not None else -1 for _, v in series[primary]]))
    best_step, last_step = steps[best_index], steps[-1]
    classes = {}
    for c in FOREGROUND:
        values = [(s / spe, evaluations[s][primary]["per_class"].get(c)) for s in steps]
        defined = [v for _, v in values if v is not None]
        if not defined:
            continue
        bi = int(np.argmax([v if v is not None else -1 for _, v in values]))
        classes[c] = dict(best_epoch=values[bi][0], best=values[bi][1], last=values[-1][1],
                          at_overall_best=values[best_index][1],
                          onset_epoch=onset(values, bi, args.drop / 100.0),
                          student_last=evaluations[last_step].get("student1", {}).get("per_class", {}).get(c))
    log_path = run_dir / "metrics.jsonl"
    dynamics, bad_lines = (read_training_log(log_path, args.window, float(config.get("grad_clip", 12.0)))
                           if log_path.exists() else ([], 0))
    return dict(run_dir=str(run_dir), steps_per_epoch=spe, primary=primary, networks=networks,
                best_step=best_step, last_step=last_step, evaluations=evaluations, series=series,
                classes=classes, dynamics=dynamics, unparsable_log_lines=bad_lines,
                arm=dict(slice_context=config.get("slice_context"),
                         reference_sources=config.get("reference_sources") if config.get("reference_condition") != "none"
                         else None, base_lr=config.get("base_lr"), ema_decay=config.get("ema_decay"),
                         max_steps=config.get("max_steps")))


def run_history(args, out):
    out = out / "history"
    runs = {run_label(d): history_run(d, args) for d in args.run_dir}
    lines = ["# JOINT-pos stability: history (training logs only, no model)", "",
             f"Watched classes: GT voxels -> predicted label and predicted <- GT voxels, pooled over valid cases. "
             f"Onset = first evaluation from which the class stays >= {args.drop:g} pp below its own best. "
             f"Pseudo-label share = share of all pixels of the unlabelled half that the EMA teacher labelled as "
             f"that class (after CutMix), per {args.window:g}-epoch window.", ""]
    for label, r in runs.items():
        watch = list(args.classes)
        drops = sorted(((v["best"] - (v["last"] or 0.0), c) for c, v in r["classes"].items()), reverse=True)
        watch += [c for _, c in drops[:args.top_drops] if c not in watch]
        r["watch"] = watch
        p, spe = r["primary"], r["steps_per_epoch"]
        best, last = r["evaluations"][r["best_step"]][p], r["evaluations"][r["last_step"]][p]
        lines += [f"## {label}", "",
                  f"arm {r['arm']}; {spe} steps/epoch; primary {p}; best {p} Dice {fmt(best['dice'], 2, 100)} "
                  f"at epoch {r['best_step'] / spe:g}; last {fmt(last['dice'], 2, 100)} at epoch {r['last_step'] / spe:g}"
                  + (f"; {r['unparsable_log_lines']} unparsable log lines" if r["unparsable_log_lines"] else ""), "",
                  "### Valid curve (Dice %, pred/GT volume ratio in brackets)", "",
                  "| epoch | " + " | ".join(f"{n} Dice" for n in r["networks"]) + " | wrong-level % | canal tissue | "
                  + " | ".join(f"{NAMES[c]}" for c in watch) + " | missed / FP pairs |",
                  "|---:|" + "---:|" * len(r["networks"]) + "---:|---:|" + "---|" * len(watch) + "---|"]
        for step in sorted(r["evaluations"]):
            snap = r["evaluations"][step]
            s = snap[p]
            lines.append(f"| {step / spe:g} | " + " | ".join(fmt(snap[n]["dice"], 2, 100) if n in snap else "—"
                                                          for n in r["networks"])
                         + f" | {fmt(s['wrong_level'], 2, 100)} | {fmt(s['tissue']['canal'], 1, 100)} | "
                         + " | ".join(f"{fmt(s['per_class'].get(c), 1, 100)} ({fmt(s['pred_over_gt'][c], 2)})" for c in watch)
                         + f" | {s['missed']} / {s['fp_absent']} |")
        lines += ["", "### Per class (primary network)", "",
                  "| class | best % (epoch) | at overall best | last % | student last | onset epoch | pred/GT best -> last |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for c, v in r["classes"].items():
            lines.append(f"| {c} {NAMES[c]} | {fmt(v['best'], 1, 100)} ({v['best_epoch']:g}) | {fmt(v['at_overall_best'], 1, 100)} | "
                         f"{fmt(v['last'], 1, 100)} | {fmt(v['student_last'], 1, 100)} | "
                         f"{epoch_text(v['onset_epoch'])} | "
                         f"{fmt(best['pred_over_gt'][c], 2)} -> {fmt(last['pred_over_gt'][c], 2)} |")
        lines += ["", "### Where the watched classes went (pooled valid voxels)", "",
                  "| class | epoch | GT -> predicted | predicted <- GT |", "|---|---:|---|---|"]
        for c in watch:
            for tag, step in (("best", r["best_step"]), ("last", r["last_step"])):
                cm = r["evaluations"][step][p]["confusion"]
                lines.append(f"| {NAMES[c]} | {tag} {step / spe:g} | {dest_text(destinations(cm, c))} | "
                             f"{dest_text(destinations(cm, c, axis='pred'))} |")
        if r["dynamics"]:
            gate_keys = [k for k in ("reference_gates", "reference_neighbor_gates", "context_gamma")
                         if any(k in d for d in r["dynamics"])]
            lines += ["", f"### Training dynamics per {args.window:g} epochs (means; pseudo share in % of unlabelled pixels)", "",
                      "| epochs | lr | sup loss | pseudo CE | u-weight | coverage | fg coverage | grad norm mean / max | clipped % | "
                      + "".join(f"{k} | " for k in gate_keys) + " | ".join(f"pseudo {NAMES[c]} (accepted %)" for c in watch) + " |",
                      "|---|---:|---:|---:|---:|---:|---:|---|---:|" + "---|" * len(gate_keys) + "---|" * len(watch)]
            for d in r["dynamics"]:
                shares = d["pseudo_share"]
                lines.append(
                    f"| {d['epochs'][0]:g}-{d['epochs'][1]:g} | {fmt(d['lr'], 6)} | {fmt(d['supervised_s1'], 4)} | "
                    f"{fmt(d['unsupervised_s1'], 4)} | {fmt(d['unsupervised_weight'], 2)} | {fmt(d['coverage_s1'], 3)} | "
                    f"{fmt(d['foreground_coverage_s1'], 3)} | {fmt(d['grad_norm_s1'], 2)} / {fmt(d['grad_norm_max'], 2)} | "
                    f"{fmt(d['clipped_share'], 1, 100)} | "
                    + "".join((", ".join(f"{v:.3f}" for v in d[k]) if k in d else "—") + " | " for k in gate_keys)
                    + " | ".join(("—" if shares is None else f"{100 * shares[c]:.3f} ({fmt(d['pseudo_accepted'][c], 0, 100)})")
                                 for c in watch) + " |")
            if any(d.get("anchor_excluded_fraction") is not None for d in r["dynamics"]):
                lines += ["", "### Tissue anchor (F1): pixels where the EMA teacher's tissue differs from frozen A "
                          "(% of unlabelled pixels; gated = would have passed the confidence gate)", "",
                          "| epochs | differs | differs, gated | teacher fg on A bg, gated | teacher bg on A fg, gated | "
                          + " | ".join(f"removed {NAMES[c]} % of its pseudo pixels" for c in watch) + " |",
                          "|---|---:|---:|---:|---:|" + "---:|" * len(watch)]
                for d in r["dynamics"]:
                    removed = d.get("anchor_removed")
                    lines.append(
                        f"| {d['epochs'][0]:g}-{d['epochs'][1]:g} | {fmt(d['anchor_excluded_fraction'], 2, 100)} | "
                        f"{fmt(d['anchor_excluded_selected_fraction'], 2, 100)} | "
                        f"{fmt(d['anchor_foreground_on_a_background_selected_fraction'], 2, 100)} | "
                        f"{fmt(d['anchor_background_on_a_foreground_selected_fraction'], 2, 100)} | "
                        + " | ".join("—" if removed is None else fmt(removed[c], 1, 100) for c in watch) + " |")
        lines.append("")
    if len(runs) > 1:
        lines += ["## Side by side (primary network, valid Dice %)", "",
                  "| epoch | " + " | ".join(runs) + " |", "|---:|" + "---:|" * len(runs)]
        epochs = sorted({round(e, 6) for r in runs.values() for e, _ in r["series"][r["primary"]]})
        lookup = {label: {round(e, 6): v for e, v in r["series"][r["primary"]]} for label, r in runs.items()}
        for e in epochs:
            lines.append(f"| {e:g} | " + " | ".join(fmt(lookup[label].get(e), 2, 100) for label in runs) + " |")
        lines.append("")
    serial = {label: {k: v for k, v in r.items() if k != "evaluations"} for label, r in runs.items()}
    for label, r in runs.items():
        serial[label]["evaluations"] = {str(step): {n: {k: v for k, v in s.items()} for n, s in snap.items()}
                                        for step, snap in r["evaluations"].items()}
    write_json(out / "results.json", serial)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"


# ------------------------------------------------------------------ inputs ---

def load_run(run_dir):
    from levelkey.config import load_config
    run_dir = Path(run_dir)
    return load_config(run_dir / "config.json"), read_json(run_dir / "split.json")


def train_groups(split, k):
    labeled = group_by_case(split["labeled_files"])
    unlabeled = group_by_case(split["unlabeled_files"])
    chosen = pick_evenly(sorted(unlabeled), k)
    return {"labeled": labeled, "unlabeled": {c: unlabeled[c] for c in chosen}}


def caches(cfg, split):
    """Train dataset over the run's training pool, valid dataset, and their frozen-A caches."""
    from levelkey.data.dataset import SpiderSliceDataset, _slice_names
    from levelkey.utils import file_hash
    names = split["labeled_files"] + split["unlabeled_files"]
    train = SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, names=names, augment=False,
                               seed=cfg.seed, slice_context=cfg.slice_context)
    valid = SpiderSliceDataset(cfg.root_path, "valid", cfg.image_size, names=_slice_names(cfg.root_path, "valid"),
                               augment=False, seed=cfg.seed, slice_context=cfg.slice_context)
    found = {"train": None, "valid": None}
    if cfg.reference_condition != "none":
        from levelkey.data.reference_cache import ReferencePredictionCache
        digest = file_hash(cfg.reference_teacher)
        for split_name, dataset in (("train", train), ("valid", valid)):
            found[split_name] = ReferencePredictionCache(Path(cfg.reference_cache) / split_name, dataset, digest,
                                                         verify_images=False)
    return {"train": train, "valid": valid}, found


def si_order(cases_labels):
    """Mean PNG row of each class per case; direction of vertebra/disc order along SI."""
    rows = {}
    for case, labels in cases_labels.items():
        centroid = {}
        for c in FOREGROUND:
            hits = [np.nonzero(label == c)[0] for label in labels]
            count = sum(len(h) for h in hits)
            if count:
                centroid[c] = float(sum(h.sum() for h in hits) / count)
        pairs = [(centroid[c], centroid[c + 1]) for c in (*VERTEBRA[:-1], *DISC[:-1])
                 if c in centroid and c + 1 in centroid]
        down = sum(a > b for a, b in pairs)          # lower level number at a larger PNG row (more caudal)
        # SPIDER numbering (levelkey/data/volume.py): disc 11 = L5/S1 lies below vertebra 1 = L5,
        # so the disc between vertebrae c and c + 1 is 11 + c (e.g. L4/L5 = 12 between L5 and L4).
        sandwich = [(c, 11 + c) for c in VERTEBRA[:-1] if c in centroid and c + 1 in centroid and 11 + c in centroid]
        between = sum(min(centroid[c], centroid[c + 1]) < centroid[d] < max(centroid[c], centroid[c + 1])
                      for c, d in sandwich)
        rows[case] = dict(pairs=len(pairs), caudal_at_larger_row=down, discs_between=between,
                          disc_checks=len(sandwich), classes=sorted(centroid),
                          canal=CANAL in centroid, top_vertebra=max([c for c in VERTEBRA if c in centroid], default=None))
    return rows


def run_inputs(args, out):
    import torch
    out = out / "inputs"
    cfg, split = load_run(args.run_dir[0])
    if cfg.reference_condition == "none":
        raise ValueError("inputs needs a reference run (JOINT-pos / KV-pos / NB-pos) with a frozen-A cache")
    datasets, found = caches(cfg, split)
    size = tuple(datasets["train"].image_size)
    groups = train_groups(split, args.unlabeled_cases)
    groups["valid"] = group_by_case(datasets["valid"].names)
    results, labels_by_split = {}, {"train": {}, "valid": {}}
    for group, cases in groups.items():
        where = "valid" if group == "valid" else "train"
        cache, root = found[where], datasets[where].root
        stats = defaultdict(float)
        cms, case_rows = [], []
        p_true = defaultdict(lambda: [0.0, 0])
        for case, names in cases.items():
            cm = np.zeros((20, 20), np.int64)
            pngs = [read_png(root / "label" / n) for n in names]
            labels_by_split[where][case] = pngs
            for name, png in zip(names, pngs):
                p = cache.read(name)                                   # (20, H, W) float, renormalised
                gt = torch.from_numpy(to_grid(png, size).astype(np.int64))
                top, arg = p.max(0)
                cm += confusion(gt.numpy(), arg.numpy())
                region = (gt > 0) | (arg > 0)
                entropy = -(p * p.clamp_min(1e-12).log()).sum(0)
                stats["region"] += float(region.sum())
                stats["maxprob"] += float(top[region].sum())
                stats["sharp"] += float((top[region] >= 0.99).sum())
                stats["unsure"] += float((top[region] < 0.8).sum())
                stats["entropy"] += float(entropy[region].sum())
                for c in FOREGROUND:
                    mask = gt == c
                    if mask.any():
                        p_true[c][0] += float(p[c][mask].sum())
                        p_true[c][1] += int(mask.sum())
            per_class, case_dice = dice_from_confusion(cm)
            cms.append(cm)
            case_rows.append(dict(case=case, dice=case_dice, per_class=per_class))
        region = stats["region"] or 1.0
        results[group] = dict(
            cases=len(cases), slices=sum(len(v) for v in cases.values()),
            dice=mean_defined(r["dice"] for r in case_rows),
            per_class={c: mean_defined(r["per_class"][c] for r in case_rows) for c in FOREGROUND},
            mean_maxprob=stats["maxprob"] / region, sharp_share=stats["sharp"] / region,
            unsure_share=stats["unsure"] / region, mean_entropy=stats["entropy"] / region,
            p_true={c: (v[0] / v[1] if v[1] else None) for c, v in p_true.items()},
            per_case=case_rows)
        print(f"inputs {group}: {len(cases)} cases", flush=True)
    # SI order of the labels of every train / valid case (all slices).
    order = {}
    for where, dataset in datasets.items():
        all_cases = group_by_case(dataset.names)
        for case, names in all_cases.items():
            if case not in labels_by_split[where]:
                labels_by_split[where][case] = [read_png(dataset.root / "label" / n) for n in names]
        order[where] = si_order(labels_by_split[where])
    lines = ["# JOINT-pos stability: inputs (frozen-A V vs GT, no model run)", "",
             f"Run `{args.run_dir[0]}`; cache `{cfg.reference_cache}`; network grid {size[0]}x{size[1]} (training label "
             "resize). Region = pixels where GT or A's argmax is foreground. p(true) = A's mean probability of the GT "
             "class on that class's GT pixels.", "",
             "| group | cases | slices | A Dice % | mean max-prob | max-prob >= 0.99 % | max-prob < 0.8 % | entropy | "
             + " | ".join(f"{NAMES[c]} Dice / p(true)" for c in args.classes) + " |",
             "|---|---:|---:|---:|---:|---:|---:|---:|" + "---|" * len(args.classes)]
    for group, r in results.items():
        lines.append(f"| {group} | {r['cases']} | {r['slices']} | {fmt(r['dice'], 2, 100)} | {fmt(r['mean_maxprob'], 3)} | "
                     f"{fmt(r['sharp_share'], 1, 100)} | {fmt(r['unsure_share'], 1, 100)} | {fmt(r['mean_entropy'], 3)} | "
                     + " | ".join(f"{fmt(r['per_class'][c], 1, 100)} / {fmt(r['p_true'].get(c), 3)}" for c in args.classes) + " |")
    lines += ["", "### A Dice per class (%)", "", "| class | " + " | ".join(results) + " |",
              "|---|" + "---:|" * len(results)]
    for c in FOREGROUND:
        lines.append(f"| {c} {NAMES[c]} | " + " | ".join(fmt(results[g]["per_class"][c], 1, 100) for g in results) + " |")
    lines += ["", "### SI order of labels (all slices of every train / valid case)", ""]
    for where, rows in order.items():
        majority = sum(r["caudal_at_larger_row"] for r in rows.values()) * 2 >= sum(r["pairs"] for r in rows.values())
        odd = {case: r for case, r in rows.items()
               if r["pairs"] and ((r["caudal_at_larger_row"] != r["pairs"]) if majority else r["caudal_at_larger_row"])
               or r["discs_between"] != r["disc_checks"]}
        no_canal = sorted(case for case, r in rows.items() if not r["canal"])
        lines.append(f"- {where}: {len(rows)} cases; majority: lower level number at "
                     f"{'larger' if majority else 'smaller'} PNG row; {len(odd)} cases break the order"
                     + (": " + "; ".join(f"{c} ({r['caudal_at_larger_row']}/{r['pairs']} pairs, discs between "
                                          f"{r['discs_between']}/{r['disc_checks']})" for c, r in sorted(odd.items())) if odd else "")
                     + (f"; no canal label: {', '.join(no_canal)}" if no_canal else ""))
    lines.append("")
    write_json(out / "results.json", dict(groups=results, si_order=order, run_dir=str(args.run_dir[0])))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"


# ------------------------------------------------------------------- probe ---

def parse_run(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--run must be LABEL=CHECKPOINT, got {text!r}")
    label, path = text.split("=", 1)
    return label, Path(path)


@contextmanager
def branches(backbone, case=True, neighbors=True):
    saved = (backbone.uses_case_reference, backbone.uses_neighbor_reference)
    backbone.uses_case_reference = saved[0] and case
    backbone.uses_neighbor_reference = saved[1] and neighbors
    try:
        yield
    finally:
        backbone.uses_case_reference, backbone.uses_neighbor_reference = saved


class ResidualMeter:
    """||branch residual|| / ||CRF feature it is added to||, over samples with a valid query."""

    def __init__(self, backbone):
        self.sums = defaultdict(lambda: np.zeros(2))
        self.handles = []
        for kind in ("reference_adapters", "neighbor_adapters"):
            for level, module in enumerate(getattr(backbone, kind, [])):
                self.handles.append(module.register_forward_hook(self._hook(f"{kind.split('_')[0]}@{level}")))
        self.active = False

    def _hook(self, name):
        def hook(module, inputs, output):
            if not self.active:
                return
            feature, qvalid = inputs[0], inputs[5]
            keep = qvalid.flatten(1).amax(1) > .999
            if keep.any():
                self.sums[name] += np.array([float(output[keep].double().square().sum()),
                                             float(feature[keep].double().square().sum())])
        return hook

    def result(self):
        return {name: math.sqrt(v[0] / v[1]) if v[1] else None for name, v in sorted(self.sums.items())}

    def close(self):
        for handle in self.handles:
            handle.remove()


def case_logits(backbone, cfg, read_image, read_probability, count, reference_index, device, batch_size):
    import torch
    outputs = []
    if cfg.reference_condition != "none":
        from levelkey.inference.reference import iter_reference_logits
        iterator = iter_reference_logits(backbone, count, read_image, read_probability, device, batch_size,
                                         reference_index=reference_index)
    elif cfg.slice_context != "none":
        from levelkey.inference.context_cache import iter_cached_logits
        iterator = iter_cached_logits(backbone, count, read_image, device, batch_size)
    else:
        def plain():
            for start in range(0, count, batch_size):
                images = torch.stack([read_image(i) for i in range(start, min(count, start + batch_size))]).to(device)
                yield start, backbone(images)
        iterator = plain()
    for _, logits in iterator:
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits")
        outputs.append(logits.float().cpu())
    return torch.cat(outputs)


def v_transform(kind, gt224):
    import torch
    from torch.nn import functional as F
    if kind == "V_onehot":
        return lambda p, i: F.one_hot(p.argmax(0), 20).permute(2, 0, 1).float()
    if kind == "V_T2":
        return lambda p, i: (lambda q: q / q.sum(0, keepdim=True))(p.clamp_min(1e-12).sqrt())
    if kind == "V_gt":
        return lambda p, i: F.one_hot(torch.from_numpy(gt224[i].astype(np.int64)), 20).permute(2, 0, 1).float()
    return lambda p, i: p


class GroupStats:
    def __init__(self):
        self.cases = []
        self.cm = np.zeros((20, 20), np.int64)
        self.lateral = np.zeros((len(LATERAL_BINS), 3, 20), np.int64)     # gt, pred, tp
        self.pseudo = np.zeros((4, 20), np.int64)                         # selected, correct, gt, confident wrong
        self.maxprob = [0.0, 0]

    def add(self, case, slices_cm, logits, gt224, cfg, pseudo):
        cm = sum(slices_cm)
        self.cm += cm
        per_class, dice = dice_from_confusion(cm)
        self.cases.append(dict(case=case, dice=dice, per_class=per_class,
                               pred=cm.sum(0).tolist(), gt=cm.sum(1).tolist()))
        canal = [s[CANAL].sum() for s in slices_cm]
        anchor = int(np.argmax(canal)) if max(canal) else len(slices_cm) // 2
        for s, scm in enumerate(slices_cm):
            offset = abs(s - anchor)
            b = next(i for i, (lo, hi) in enumerate(LATERAL_BINS) if lo <= offset <= hi)
            self.lateral[b, 0] += scm.sum(1)
            self.lateral[b, 1] += scm.sum(0)
            self.lateral[b, 2] += np.diag(scm)
        if pseudo:
            prob = logits.softmax(1)
            top, arg = prob.max(1)
            arg, top = arg.numpy(), top.numpy()
            selected = np.where(arg > 0, top >= cfg.confidence, top >= cfg.background_confidence)
            for c in range(20):
                mine = arg == c
                truth = gt224 == c
                self.pseudo[0, c] += int((mine & selected).sum())
                self.pseudo[1, c] += int((mine & selected & truth).sum())
                self.pseudo[2, c] += int(truth.sum())
                self.pseudo[3, c] += int((truth & selected & ~mine).sum())
            self.maxprob[0] += float(top.sum())
            self.maxprob[1] += top.size

    def summary(self, with_cases=False):
        gt, pred = self.cm.sum(1), self.cm.sum(0)
        out = dict(cases=len(self.cases), dice=mean_defined(r["dice"] for r in self.cases),
                   per_class={c: mean_defined(r["per_class"][c] for r in self.cases) for c in FOREGROUND},
                   pred_over_gt={c: ratio(pred[c], gt[c]) for c in FOREGROUND},
                   lateral=[dict(bin=list(b), gt=self.lateral[i, 0].tolist(), pred=self.lateral[i, 1].tolist(),
                                 tp=self.lateral[i, 2].tolist()) for i, b in enumerate(LATERAL_BINS)],
                   confusion=self.cm.tolist())
        if self.pseudo[2].sum():
            out["pseudo"] = dict(selected=self.pseudo[0].tolist(), correct=self.pseudo[1].tolist(),
                                 gt=self.pseudo[2].tolist(), confident_wrong=self.pseudo[3].tolist(),
                                 mean_maxprob=self.maxprob[0] / max(1, self.maxprob[1]))
        if with_cases:
            out["per_case"] = self.cases
        return out


def probe_checkpoint(label, checkpoint, args, device):
    import torch
    from levelkey.training.engine import load_model
    from levelkey.utils import file_hash, seed_everything
    from levelkey.evaluation.upsample import recorded_upsample
    model, cfg, payload = load_model(checkpoint, device)
    model.eval()
    seed_everything(cfg)
    network = args.network or cfg.primary_network
    backbone = {"teacher1": model.teachers[0], "student1": model.students[0]}[network]
    run_dir = Path(checkpoint).parent
    split = read_json(run_dir / "split.json")
    spe = steps_per_epoch(run_dir)
    datasets, found = caches(cfg, split)
    size = tuple(datasets["train"].image_size)
    groups = train_groups(split, args.unlabeled_cases)
    groups["valid"] = group_by_case(datasets["valid"].names)
    groups = {g: v for g, v in groups.items() if g in args.groups}
    reference = cfg.reference_condition != "none"
    variants = [v for v in args.variants if v == "base" or reference]
    if reference:
        # With one branch, "<that branch> off" is no_ref; keep only no_ref then.
        if not backbone.uses_neighbor_reference:
            variants = [v for v in variants if v not in ("no_nb", "no_case")]
        if not backbone.uses_case_reference:
            variants = [v for v in variants if v not in ("no_case", "no_nb")]
    recorded = None
    record_path = run_dir / f"valid_step_{payload['step']}.json"
    if not args.no_verify and "valid" in groups:
        if not record_path.exists():
            raise FileNotFoundError(f"{record_path} missing; rerun with --no-verify to skip the baseline check")
        log = read_json(record_path)
        if recorded_upsample(log, network) != "nearest":
            raise ValueError(f"{record_path.name} was validated with {recorded_upsample(log, network)}; this tool's "
                             "baseline uses nearest (pre-2026-12-11 protocol): rerun with --no-verify")
        recorded = {c["case"]: c["classes"] for c in log[network]["cases"]}
    stats = {g: {v: GroupStats() for v in variants} for g in groups}
    meter = ResidualMeter(backbone) if reference else None
    residuals = {}
    indices = {where: {name: i for i, name in enumerate(d.names)} for where, d in datasets.items()}
    try:
        with torch.inference_mode():
            for group, cases in groups.items():
                where = "valid" if group == "valid" else "train"
                dataset, cache, index = datasets[where], found[where], indices[where]
                for case, names in cases.items():
                    pngs = [read_png(dataset.root / "label" / n) for n in names]
                    gt224 = np.stack([to_grid(p, size) for p in pngs])
                    for variant in variants:
                        transform = v_transform(variant, gt224)
                        read_probability = (lambda i, t=transform: t(cache.read(names[i]), i)) if reference else None
                        flags = dict(case=variant not in ("no_case", "no_ref"), neighbors=variant not in ("no_nb", "no_ref"))
                        if meter is not None:
                            meter.active = variant == "base"
                        context = branches(backbone, **flags) if reference else _null()
                        with context:
                            logits = case_logits(backbone, cfg, lambda i: dataset.read_image(index[names[i]]),
                                                 read_probability, len(names),
                                                 cache.selected[case] if reference else None, device, args.batch_size)
                        pred224 = logits.argmax(1).numpy()
                        slices_cm = [confusion(png, to_native(p, png.shape)) for p, png in zip(pred224, pngs)]
                        if variant == "base" and group == "valid" and recorded is not None:
                            counts = sum(slices_cm).sum(0)
                            expected = {r["class_id"]: r["pred_voxels"] for r in recorded[case]}
                            if any(int(counts[c]) != expected[c] for c in FOREGROUND):
                                raise ValueError(f"{case}: baseline differs from {record_path.name}; "
                                                 "not the training prediction (use --no-verify to override)")
                        pseudo = variant == "base" and (group != "valid" or args.pseudo_on_valid)
                        stats[group][variant].add(case, slices_cm, logits, gt224, cfg, pseudo=pseudo)
                        del logits
                    print(f"probe {label} {group} {case}", flush=True)
                if meter is not None:
                    residuals[group] = meter.result()
                    meter.sums.clear()
    finally:
        if meter is not None:
            meter.close()
    gates = {}
    if reference:
        gates = {"case": [float(m.gate.tanh()) for m in backbone.reference_adapters],
                 "neighbour": [float(m.gate.tanh()) for m in backbone.neighbor_adapters]}
    if cfg.slice_context != "none":
        gates["crf_gamma"] = [float(m.gamma) for m in backbone.context_fusion]
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint), step=payload["step"],
                epoch=payload["step"] / spe, network=network, variants=variants,
                groups={g: {v: s.summary(with_cases=v == "base") for v, s in per.items()} for g, per in stats.items()},
                residual_ratio=residuals, gates=gates, baseline_verified=recorded is not None,
                confidence=[cfg.confidence, cfg.background_confidence],
                unlabeled_cases=sorted(groups.get("unlabeled", {})))


@contextmanager
def _null():
    yield


def run_probe(args, out):
    from levelkey.utils import resolve_device
    out = out / "probe"
    device = resolve_device(args.device)
    results = {}
    watch = list(args.classes)
    lines = ["# JOINT-pos stability: probe (inference only)", "",
             "Dice = foreground GT-present classes per case, then case mean, on native PNG volumes (same as "
             "evaluate_volumes; valid baseline checked against valid_step_<step>.json). labeled = the run's "
             "labelled training cases (seen with GT for the whole run; A saw them too); unlabeled = K unlabelled "
             "training cases (seen only through pseudo labels); valid. V_gt feeds GT as V: an oracle probe, "
             "never a result.", ""]
    for label, checkpoint in args.run:
        r = probe_checkpoint(label, checkpoint, args, device)
        results[label] = r
        groups = list(r["groups"])
        lines += [f"## {label}: `{checkpoint}` (step {r['step']}, epoch {r['epoch']:g}, {r['network']}, baseline "
                  f"{'verified' if r['baseline_verified'] else 'NOT verified'})", ""]
        if r["gates"]:
            lines += ["gates tanh(g): " + "; ".join(f"{k} " + ", ".join(f"{v:.3f}" for v in vals)
                                                   for k, vals in r["gates"].items()), ""]
        lines += ["### Dice % by group and intervention (Δ vs base in brackets)", "",
                  "| variant | " + " | ".join(groups) + " | " + " | ".join(f"valid {NAMES[c]} (pred/GT)" for c in watch) + " |",
                  "|---|" + "---:|" * len(groups) + "---|" * len(watch)]
        for v in r["variants"]:
            cells = []
            for g in groups:
                d, base = r["groups"][g][v]["dice"], r["groups"][g]["base"]["dice"]
                cells.append(fmt(d, 2, 100) + ("" if v == "base" or d is None or base is None else f" ({100 * (d - base):+.2f})"))
            valid = r["groups"].get("valid", {}).get(v)
            extra = [f"{fmt(valid['per_class'][c], 1, 100)} ({fmt(valid['pred_over_gt'][c], 2)})" if valid else "—" for c in watch]
            lines.append(f"| {v} | " + " | ".join(cells) + " | " + " | ".join(extra) + " |")
        lines += ["", "### Per class, base (Dice %, pred/GT)", "", "| class | " + " | ".join(groups) + " |",
                  "|---|" + "---|" * len(groups)]
        for c in FOREGROUND:
            lines.append(f"| {c} {NAMES[c]} | " + " | ".join(
                f"{fmt(r['groups'][g]['base']['per_class'][c], 1, 100)} ({fmt(r['groups'][g]['base']['pred_over_gt'][c], 2)})"
                for g in groups) + " |")
        lines += ["", "### Where the watched classes went (base, pooled voxels)", "",
                  "| group | class | GT -> predicted | predicted <- GT |", "|---|---|---|---|"]
        for g in groups:
            cm = np.asarray(r["groups"][g]["base"]["confusion"])
            for c in watch:
                lines.append(f"| {g} | {NAMES[c]} | {dest_text(destinations(cm, c))} | {dest_text(destinations(cm, c, axis='pred'))} |")
        lines += ["", "### By distance from the GT max-canal slice (base; pred/GT, share of the class's false positives)", "",
                  "| group | class | " + " | ".join(bin_text(lo, hi) for lo, hi in LATERAL_BINS) + " |",
                  "|---|---|" + "---|" * len(LATERAL_BINS)]
        for g in groups:
            lat = r["groups"][g]["base"]["lateral"]
            for c in watch:
                fp = [b["pred"][c] - b["tp"][c] for b in lat]
                total = sum(fp)
                lines.append(f"| {g} | {NAMES[c]} | " + " | ".join(
                    f"{fmt(ratio(b['pred'][c], b['gt'][c]), 2)}, FP {fmt(ratio(f, total), 0, 100)}%" for b, f in zip(lat, fp)) + " |")
        if r["residual_ratio"]:
            names = sorted({k for v in r["residual_ratio"].values() for k in v})
            lines += ["", "### Branch residual / CRF feature norm (base)", "", "| group | " + " | ".join(names) + " |",
                      "|---|" + "---:|" * len(names)]
            for g, v in r["residual_ratio"].items():
                lines.append(f"| {g} | " + " | ".join(fmt(v.get(n), 3) for n in names) + " |")
        pseudo_groups = [g for g in groups if "pseudo" in r["groups"][g]["base"]]
        if pseudo_groups:
            lines += ["", f"### Confident pseudo labels of this network (thresholds fg {r['confidence'][0]}, bg "
                          f"{r['confidence'][1]}; network grid, no augmentation, A's reference slice)", "",
                      "| group | mean max-prob | class | precision % | recall % | GT px confidently wrong % |",
                      "|---|---:|---|---:|---:|---:|"]
            for g in pseudo_groups:
                p = r["groups"][g]["base"]["pseudo"]
                for c in (0, *watch):
                    lines.append(f"| {g} | {fmt(p['mean_maxprob'], 3)} | {NAMES[c]} | {fmt(ratio(p['correct'][c], p['selected'][c]), 1, 100)} | "
                                 f"{fmt(ratio(p['correct'][c], p['gt'][c]), 1, 100)} | {fmt(ratio(p['confident_wrong'][c], p['gt'][c]), 1, 100)} |")
        lines.append("")
    if len(results) > 1:
        lines += ["## Checkpoints side by side (base Dice %)", "", "| checkpoint | epoch | " +
                  " | ".join(sorted({g for r in results.values() for g in r["groups"]})) + " |",
                  "|---|---:|" + "---:|" * len({g for r in results.values() for g in r["groups"]})]
        for label, r in results.items():
            lines.append(f"| {label} | {r['epoch']:g} | " + " | ".join(
                fmt(r["groups"][g]["base"]["dice"], 2, 100) if g in r["groups"] else "—"
                for g in sorted({g for x in results.values() for g in x["groups"]})) + " |")
        lines.append("")
    write_json(out / "results.json", results)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"


# -------------------------------------------------------------------- main ---

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("history", "inputs", "probe"))
    parser.add_argument("--run-dir", action="append", type=Path, default=[], help="history/inputs: a run directory")
    parser.add_argument("--run", action="append", type=parse_run, default=[], help="probe: LABEL=CHECKPOINT")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes", type=parse_classes, default=DEFAULT_WATCH, help="watched classes, e.g. 1,10,9")
    parser.add_argument("--top-drops", type=int, default=3, help="history: also watch the N classes that fell most")
    parser.add_argument("--drop", type=float, default=5.0, help="history: onset threshold in Dice pp")
    parser.add_argument("--window", type=float, default=10.0, help="history: epochs per training-dynamics row")
    parser.add_argument("--unlabeled-cases", type=int, default=21, help="inputs/probe: unlabelled training cases")
    parser.add_argument("--groups", type=lambda s: s.split(","), default=["labeled", "unlabeled", "valid"])
    parser.add_argument("--variants", type=lambda s: s.split(","), default=list(VARIANTS))
    parser.add_argument("--network", choices=("teacher1", "student1"), default=None)
    parser.add_argument("--pseudo-on-valid", action="store_true", help="probe: pseudo-label precision on valid too")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)
    if args.command in ("history", "inputs") and not args.run_dir:
        parser.error(f"{args.command} needs --run-dir")
    if args.command == "probe" and not args.run:
        parser.error("probe needs --run")
    unknown = set(args.variants) - set(VARIANTS)
    if unknown or "base" not in args.variants:
        parser.error(f"--variants must include base and come from {VARIANTS}")
    if set(args.groups) - {"labeled", "unlabeled", "valid"}:
        parser.error("--groups must come from labeled,unlabeled,valid")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"history": run_history, "inputs": run_inputs, "probe": run_probe}[args.command](args, args.output_dir)
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
