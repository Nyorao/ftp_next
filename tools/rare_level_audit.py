"""Zero-training audit of the rarest level classes: T9 (9) and T9/T10 (19), with the
cranial levels 7/8 and 17/18 for comparison. Nothing here trains or changes a run.

  labels   label inventory, CPU, no model. For valid and for each run's labelled set
           (split.json): cases / slices / native voxels / 224-pixels per class after the
           training resize (legacy nearest); per case the most cranial labelled level, its
           distance to the image edge and how far the canal label reaches above it (both in
           level pitches, i.e. vertebra + disc heights), which flags visible but unlabelled
           vertebrae; and the exact class pixels the labelled half of the training batches
           showed over the run's steps after the seeded affine augmentation (same sampler
           and SeedSequence(seed, epoch, index) as training); and the share of each class's voxels
           within +-0/1/2 slices of the anchor ("middle") slice (GT max-canal rule, geometric
           middle, frozen A's choice with --anchor-cache). --open-unlabeled / --open-test
           also count the hidden labels of those pools (counts only; nothing is trained).
  history  CPU, reads every <run>/valid_step_*.json (teacher1 and student1) and, when
           present, score.py's evaluation/*_valid/<group>/<arm>/results.json and
           ceiling_*/results.json: was 9/19 ever predicted on valid, where did the GT-9/19
           voxels go (confusion rows), false positives of 9/19 in cases without them, and a
           per-case error pattern (missed -> background, duplicate top level, chain shift), and
           Dice by position below each case's own top labelled level (top, top-1, ...; n = all cases).
  probe    inference (GPU or CPU) on a checkpoint. Valid cases with GT 9/19 (and, with
           --train-cases, the run's labelled training cases with 9/19, i.e. training fit):
           probability, rank and missing log-probability margin of the true class. All valid
           cases: decoding variants scored like evaluate_volumes -- a bias b on log p(9),
           log p(19) (exploratory: choose b on training data, never on valid), tissue-first
           decoding (tissue by summed probabilities, level within the tissue), and a top-level
           split (a separate cranial 3D component of the highest predicted level of a tissue
           becomes level+1: ordinal extrapolation, no learned class-9 appearance needed).

Usage (outputs/<study> = outputs/jointpos_mt_long_200e_seed42):
  python tools/rare_level_audit.py labels  --run-dir outputs/<study>/pct10/MT --run-dir outputs/<study>/pct20/MT \
      --run-dir outputs/<study>/pct10/A --output-dir outputs/rare_level_audit
  python tools/rare_level_audit.py history --run-dir outputs/<study>/pct10/MT --run-dir outputs/<study>/pct10/JOINT-pos \
      --run-dir outputs/<study>/pct20/MT --run-dir outputs/<study>/pct20/JOINT-pos --output-dir outputs/rare_level_audit
  python tools/rare_level_audit.py probe --run MT10=outputs/<study>/pct10/MT/best.pt \
      --run JOINT10=outputs/<study>/pct10/JOINT-pos/best.pt --train-cases --output-dir outputs/rare_level_audit
Each command writes <output-dir>/<command>/report.md (+ results.json, csv). Send back the
report.md files. labels and history need no GPU; probe checks its baseline against the
run's valid_step_<step>.json (same voxel counts) unless --no-verify.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

RARE = (9, 19)
WATCH = (7, 8, 9, 17, 18, 19)
VERTEBRA = tuple(range(1, 10))
DISC = tuple(range(11, 20))
CANAL = 10
NUMBERED = VERTEBRA + DISC
NAMES = ("bg", "L5", "L4", "L3", "L2", "L1", "T12", "T11", "T10", "T9", "canal",
         "L5/S1", "L4/L5", "L3/L4", "L2/L3", "L1/L2", "T12/L1", "T11/T12", "T10/T11", "T9/T10")
BIASES = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
SPLIT_MIN_FRACTION = 0.2   # a cranial component must have >= 20% of the largest one's voxels
SPLIT_MIN_PITCH = 0.5      # ... and lie >= 0.5 level pitch above it along SI


# ----------------------------------------------------------------- helpers ---

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=_plain))


def _plain(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=1):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{value:.{digits}f}"


def case_of(name):
    return name.rsplit("_", 2)[0]


def slice_index(name):
    return int(name.rsplit("_", 2)[1])


def group_by_case(names):
    groups = defaultdict(list)
    for name in names:
        groups[case_of(name)].append(name)
    return {case: sorted(values, key=slice_index) for case, values in sorted(groups.items())}


def load_run_dir(run_dir):
    from levelkey.config import load_config
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.json")
    split = json.loads((run_dir / "split.json").read_text())
    return cfg, split


def read_png(path):
    with Image.open(path) as image:
        return np.asarray(image).astype(np.int64)          # PNG layout: rows = SI


def to_grid(png, size):
    """The training label resize: transpose (dataset convention), then torch legacy nearest."""
    import torch
    from torch.nn import functional as F
    value = torch.from_numpy(np.ascontiguousarray(png.T)).float()[None, None]
    return F.interpolate(value, size=size, mode="nearest")[0, 0].to(torch.uint8).numpy()  # (cols, rows)


def bootstrap(values, draws=10000, seed=0):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return (None, None, None)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------------ labels ---

def cranial_geometry(row_hist):
    """row_hist (20, rows) pixel counts summed over a case's slices, PNG layout (rows = SI)."""
    rows = np.arange(row_hist.shape[1])
    present = [c for c in range(20) if row_hist[c].sum() > 0]
    vertebrae = [c for c in VERTEBRA if c in present]
    out = dict(top_vertebra=max(vertebrae) if vertebrae else None,
               top_disc=max([c for c in DISC if c in present], default=None))
    if len(vertebrae) < 2:
        return out
    centroid = {c: float((row_hist[c] * rows).sum() / row_hist[c].sum()) for c in present}
    low, high = min(vertebrae), max(vertebrae)
    cranial_low = centroid[high] < centroid[low]          # cranial structures have smaller rows
    pitch = abs(centroid[low] - centroid[high]) / (high - low)
    numbered_rows = rows[row_hist[list(NUMBERED)].sum(0) > 0]
    top = numbered_rows.min() if cranial_low else numbered_rows.max()
    margin = top if cranial_low else len(rows) - 1 - top
    out.update(pitch_px=pitch, cranial_margin_px=int(margin), cranial_margin_pitch=margin / pitch,
               cranial_at_low_rows=bool(cranial_low))
    canal_rows = rows[row_hist[CANAL] > 0]
    if len(canal_rows):
        canal_top = canal_rows.min() if cranial_low else canal_rows.max()
        out["canal_above_top_level_pitch"] = (top - canal_top if cranial_low else canal_top - top) / pitch
    return out


def case_inventory(root, split, names, size, anchor_cache=None):
    from levelkey.data.reference_cache import select_reference
    per_slice, stats = [], []
    native = np.zeros(20, np.int64)
    grid = np.zeros(20, np.int64)
    slices_native = np.zeros(20, np.int64)
    slices_grid = np.zeros(20, np.int64)
    row_hist = None
    labels224 = {}
    for name in names:
        png = read_png(Path(root) / split / "label" / name)
        if png.min() < 0 or png.max() >= 20:
            raise ValueError(f"{name}: labels outside 0..19")
        counts = np.bincount(png.ravel(), minlength=20)
        per_slice.append(counts)
        native += counts
        slices_native += counts > 0
        small = to_grid(png, size)
        counts224 = np.bincount(small.ravel(), minlength=20)
        stats.append(dict(canal_area=int(counts224[CANAL]), foreground_area=int(counts224[1:].sum())))
        grid += counts224
        slices_grid += counts224 > 0
        labels224[name] = small
        hist = np.stack([(png == c).sum(1) for c in range(20)])
        row_hist = hist if row_hist is None else row_hist + hist
    # Anchor ("middle") slices: the deployed rule (max canal area, levelkey/data/reference_cache.py)
    # applied to GT, the geometric middle, and frozen A's choice when its cache manifest is given.
    anchors = {"gt_canal": select_reference(stats), "middle": (len(names) - 1) // 2}
    if anchor_cache is not None:
        anchors["A_canal"] = select_reference([anchor_cache[n] for n in names])
    info = dict(native=native, grid=grid, slices_native=slices_native, slices_grid=slices_grid,
                slices=len(names), anchors=anchors, per_slice=np.stack(per_slice), **cranial_geometry(row_hist))
    return info, labels224


ANCHOR_CLASSES = (2, 6, 7, 8, 9, 10, 17, 18, 19)


def anchor_concentration(cases, radii=(0, 1, 2)):
    """Share of each class's native voxels within +-r slices of each anchor, per case then averaged."""
    out = {}
    kinds = sorted({k for i in cases.values() for k in i["anchors"]})
    for kind in kinds:
        for r in radii:
            for c in ANCHOR_CLASSES:
                shares = []
                for i in cases.values():
                    if kind not in i["anchors"]:
                        continue
                    column = i["per_slice"][:, c]
                    if column.sum() == 0:
                        continue
                    a = i["anchors"][kind]
                    near = column[max(0, a - r):a + r + 1].sum()
                    shares.append(near / column.sum())
                out[(kind, r, c)] = (float(np.mean(shares)) if shares else None, len(shares))
    return kinds, out


def pool_summary(cases):
    """Per class: cases present (native / after resize), slices, voxels."""
    rows = []
    for c in range(1, 20):
        rows.append(dict(class_id=c, name=NAMES[c],
                         cases=sum(int(i["native"][c] > 0) for i in cases.values()),
                         cases_224=sum(int(i["grid"][c] > 0) for i in cases.values()),
                         slices=int(sum(i["slices_native"][c] for i in cases.values())),
                         slices_224=int(sum(i["slices_grid"][c] for i in cases.values())),
                         voxels=int(sum(i["native"][c] for i in cases.values())),
                         pixels_224=int(sum(i["grid"][c] for i in cases.values()))))
    return rows


def exposure(cfg, split, labels224):
    """Exact class pixels in the labelled batch halves over the run (sampler + seeded affine)."""
    import torch
    from levelkey.data.dataset import SpiderSliceDataset, TwoStreamBatchSampler
    labeled, unlabeled = split["labeled_files"], split["unlabeled_files"]
    names = labeled + unlabeled
    dataset = SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, names=names,
                                 labeled_names=labeled, augment=True, seed=cfg.seed)
    sampler = TwoStreamBatchSampler(range(len(labeled)), range(len(labeled), len(names)),
                                    cfg.batch_size, cfg.labeled_bs, cfg.seed)
    if len(sampler) != split["steps_per_epoch"]:
        raise ValueError("Sampler does not reproduce the run's steps_per_epoch")
    dummy = torch.zeros(1, *dataset.image_size)
    plain, augmented = np.zeros(20, np.int64), np.zeros(20, np.int64)
    rare_slices = {}
    step, epoch = 0, 0
    while step < cfg.max_steps:
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        for batch in sampler:
            for index in batch[:cfg.labeled_bs]:
                small = labels224[labeled[index]]
                counts = np.bincount(small.ravel(), minlength=20)
                plain += counts
                _, moved = dataset._geometry(dummy, torch.from_numpy(small.astype(np.int64)), index)
                after = np.bincount(moved.numpy().ravel(), minlength=20)
                augmented += after
                if counts[list(RARE)].any():
                    row = rare_slices.setdefault(labeled[index], dict(seen=0, **{f"kept_{c}": 0 for c in RARE},
                                                                       **{f"pixels_{c}": int(counts[c]) for c in RARE}))
                    row["seen"] += 1
                    for c in RARE:
                        row[f"kept_{c}"] += int(after[c] > 0)
            step += 1
            if step >= cfg.max_steps:
                break
        epoch += 1
    return dict(steps=step, epochs=epoch, plain=plain, augmented=augmented, rare_slices=rare_slices)


def run_labels(args, out):
    out = out / "labels"
    runs = [(Path(d), *load_run_dir(d)) for d in args.run_dir]
    cfg0 = runs[0][1]
    root, size = cfg0.root_path, (cfg0.image_size, cfg0.image_size)
    for _, cfg, _ in runs:
        if cfg.root_path != root or cfg.image_size != size[0]:
            raise ValueError("All --run-dir must share root_path and image_size")
    train_names = sorted(p.name for p in (Path(root) / "train" / "image").glob("*.png"))
    pools = {"valid": group_by_case(sorted(p.name for p in (Path(root) / "valid" / "image").glob("*.png")))}
    if args.open_test:
        pools["test"] = group_by_case(sorted(p.name for p in (Path(root) / "test" / "image").glob("*.png")))
    labeled_union = set()
    for _, _, split in runs:
        labeled_union |= set(split["labeled_files"])
    train_cases = group_by_case(train_names)
    labelled_cases = {case_of(n) for n in labeled_union}
    pools["train_labelled_union"] = {c: v for c, v in train_cases.items() if c in labelled_cases}
    if args.open_unlabeled:
        pools["train_unlabelled_rest"] = {c: v for c, v in train_cases.items() if c not in labelled_cases}
    inventories, grids = {}, {}
    for pool, cases in pools.items():
        split_dir = "train" if pool.startswith("train") else pool
        inventories[pool] = {}
        cache = None
        if args.anchor_cache is not None:
            manifest = args.anchor_cache / split_dir / "manifest.json"
            cache = json.loads(manifest.read_text())["slices"] if manifest.exists() else None
        for case, names in cases.items():
            info, small = case_inventory(root, split_dir, names, size, cache)
            inventories[pool][case] = info
            if pool == "train_labelled_union":
                grids.update(small)
        print(f"labels: {pool} {len(cases)} cases", flush=True)
    concentration = {p: anchor_concentration(c) for p, c in inventories.items()}
    results = {"pools": {p: pool_summary(c) for p, c in inventories.items()},
               "cases": {p: {c: {k: v for k, v in i.items() if k != "per_slice"} for c, i in cases.items()}
                         for p, cases in inventories.items()},
               "anchor_concentration": {p: {f"{k}|{r}|{c}": v for (k, r, c), v in conc[1].items()}
                                        for p, conc in concentration.items()},
               "runs": {}}
    lines = ["# Rare level audit: labels", "",
             f"Data root `{root}`, network grid {size[0]}. Native = PNG pixels; @grid = after the training "
             "label resize to the network grid (torch legacy nearest). Opened: valid, the labelled training cases"
             + (", the unlabelled training cases (counts only)" if args.open_unlabeled else "")
             + (", test (counts only)" if args.open_test else "") + ".", ""]
    for _, cfg, split in runs:
        name = f"{Path(cfg.output_dir).parent.name}/{Path(cfg.output_dir).name}"
        labelled = {c: inventories["train_labelled_union"][c] for c in split["labeled_cases"]}
        exp = exposure(cfg, split, grids) if not args.no_exposure else None
        results["runs"][name] = dict(labeled_cases=split["labeled_cases"], pool=pool_summary(labelled),
                                     exposure=exp)
        print(f"labels: exposure {name} done", flush=True)
    # ---- report
    def pool_table(rows, title):
        lines.extend([f"### {title}", "", "| class | cases | cases@grid | slices | slices@grid | voxels | px@grid |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for r in rows:
            if r["class_id"] in (1, 2, 6, 7, 8, 9, 10, 16, 17, 18, 19):
                lines.append(f"| {r['class_id']} {r['name']} | {r['cases']} | {r['cases_224']} | {r['slices']} | "
                             f"{r['slices_224']} | {fmt(r['voxels'])} | {fmt(r['pixels_224'])} |")
        lines.append("")
    lines += ["## 1. Where classes 9 and 19 exist", ""]
    for name, run in results["runs"].items():
        pool_table(run["pool"], f"labelled set of {name} ({len(run['labeled_cases'])} cases)")
    for pool in inventories:
        if pool != "train_labelled_union":
            pool_table(results["pools"][pool], f"{pool} ({len(inventories[pool])} cases)")
    lines += ["## 2. Cases with 9 or 19, and the cranial margin", "",
              "margin = rows between the most cranial labelled vertebra/disc pixel and the image edge, in level "
              "pitches (one vertebra + one disc). canal_above = how far the canal label reaches above that "
              "structure, in pitches: > 1 with a margin > 1 means a visible level may be unlabelled (check the image).", "",
              "| pool | case | top vertebra | top disc | 9 vox (@grid) | 19 vox (@grid) | margin (pitch) | canal_above (pitch) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pool, cases in inventories.items():
        for case, i in cases.items():
            if i["native"][list(RARE)].any() or (i.get("cranial_margin_pitch") or 0) > 1.0:
                lines.append(f"| {pool} | {case} | {i['top_vertebra']} | {i['top_disc']} | "
                             f"{fmt(i['native'][9])} ({fmt(i['grid'][9])}) | {fmt(i['native'][19])} ({fmt(i['grid'][19])}) | "
                             f"{fmt(i.get('cranial_margin_pitch'), 2)} | {fmt(i.get('canal_above_top_level_pitch'), 2)} |")
    lines += ["", "Distribution of the most cranial labelled vertebra per case:", ""]
    for pool, cases in inventories.items():
        counts = defaultdict(int)
        for i in cases.values():
            counts[i["top_vertebra"]] += 1
        lines.append(f"- {pool}: " + ", ".join(f"top={k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: (kv[0] is None, kv[0]))))
    lines += ["", "## 3. What the labelled batches actually showed (exact replay of sampler + affine)", ""]
    for name, run in results["runs"].items():
        exp = run["exposure"]
        if exp is None:
            continue
        lines += [f"### {name}: {exp['steps']} steps, {exp['epochs']} epochs", "",
                  "| class | pixels shown, no augmentation | after affine | kept % | share of L4 (after affine) |",
                  "|---|---:|---:|---:|---:|"]
        for c in (2, 7, 8, 9, 17, 18, 19):
            p, a = exp["plain"][c], exp["augmented"][c]
            lines.append(f"| {c} {NAMES[c]} | {fmt(p)} | {fmt(a)} | {fmt(100 * a / p if p else None)} | "
                         f"{fmt(100 * a / exp['augmented'][2] if exp['augmented'][2] else None, 3)}% |")
        lines += ["", "Slices with 9/19 on the grid: times drawn, times the class survived the affine:", ""]
        for slice_name, row in sorted(exp["rare_slices"].items()):
            lines.append(f"- {slice_name}: drawn {row['seen']}, 9 kept {row['kept_9']} ({row['pixels_9']} px), "
                         f"19 kept {row['kept_19']} ({row['pixels_19']} px)")
        if not exp["rare_slices"]:
            lines.append("- none: classes 9 and 19 never appeared in a labelled batch")
        lines.append("")
    lines += ["## 4. Are the rare classes concentrated on the anchor (\"middle\") slice?", "",
              "Share of each class's native voxels lying within +-r sagittal slices of the anchor, averaged over the "
              "cases that contain the class (n). gt_canal = the deployed max-canal rule applied to GT at the network "
              "grid; middle = slice (n-1)//2; A_canal = frozen A's choice (only with --anchor-cache). If 9/19 are no "
              "more concentrated than L4 (2), the anchor carries no rare-class-specific location information.", ""]
    for pool, (kinds, conc) in concentration.items():
        lines += [f"### {pool}", "", "| class | " + " | ".join(f"{k} ±{r}" for k in kinds for r in (0, 1, 2)) + " |",
                  "|---|" + "---:|" * (3 * len(kinds))]
        for c in ANCHOR_CLASSES:
            cells = []
            for k in kinds:
                for r in (0, 1, 2):
                    m, n = conc[(k, r, c)]
                    cells.append("—" if m is None else f"{100 * m:.0f}% ({n})")
            lines.append(f"| {c} {NAMES[c]} | " + " | ".join(cells) + " |")
        counts = [i["slices"] for i in inventories[pool].values()]
        lines += ["", f"Slices per case: median {np.median(counts):.0f}, range {min(counts)}-{max(counts)}.", ""]
    write_json(out / "results.json", results)
    rows = []
    for pool, cases in inventories.items():
        for case, i in cases.items():
            rows.append(dict(pool=pool, case=case, slices=i["slices"], top_vertebra=i["top_vertebra"],
                             top_disc=i["top_disc"], **{f"vox_{c}": int(i["native"][c]) for c in WATCH},
                             **{f"px224_{c}": int(i["grid"][c]) for c in WATCH},
                             cranial_margin_pitch=i.get("cranial_margin_pitch"),
                             canal_above_top_level_pitch=i.get("canal_above_top_level_pitch")))
    write_csv(out / "cases.csv", rows)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"


# ----------------------------------------------------------------- history ---

def dominant(row, top=3):
    total = row.sum()
    if not total:
        return []
    order = np.argsort(-row, kind="stable")[:top]
    return [(int(k), float(100 * row[k] / total)) for k in order if row[k] > 0]


def pattern(cm, c):
    """Per case: where GT-c went, read with the level below it (c-1)."""
    if cm[c].sum() == 0:
        return None
    to = int(np.argmax(cm[c]))
    tissue = VERTEBRA if c in VERTEBRA else DISC
    below = c - 1 if c - 1 in tissue else None
    below_to = int(np.argmax(cm[below])) if below is not None and cm[below].sum() else None
    if to == c:
        return "correct"
    if to == 0:
        return "missed->background"
    if to not in tissue:
        return f"other tissue ({NAMES[to]})"
    if below is not None and to == below and below_to == below:
        return "duplicate top level (c and c-1 both -> c-1)"
    if below is not None and to == below and below_to is not None and below_to < below:
        return "chain shift (c->c-1, c-1->c-2)"
    return f"wrong level ({NAMES[to]})"


def summarise_cases(cases):
    """cases: [{case, classes:[rows], confusion or anatomy.confusion}] -> rare-class summary."""
    out = {}
    total = np.zeros((20, 20), np.int64)
    per_case = []
    for case in cases:
        cm = np.asarray(case.get("confusion") or case["anatomy"]["confusion_gt_rows_pred_columns"], np.int64)
        total += cm
        rows = {r["class_id"]: r for r in case["classes"]}
        entry = dict(case=case["case"])
        for c in WATCH:
            g, p = int(cm[c].sum()), int(cm[:, c].sum())
            entry[f"gt_{c}"], entry[f"pred_{c}"] = g, p
            entry[f"dice_{c}"] = rows[c]["dice"] if g else None
        for c in RARE:
            entry[f"pattern_{c}"] = pattern(cm, c)
        per_case.append(entry)
    edge = {"vertebra": defaultdict(list), "disc": defaultdict(list)}
    for case in cases:
        rows = {r["class_id"]: r for r in case["classes"]}
        for tissue, ids in (("vertebra", VERTEBRA), ("disc", DISC)):
            present = [c for c in ids if rows[c]["gt_voxels"]]
            for c in present:                       # 0 = the case's own most cranial labelled level
                edge[tissue][max(present) - c].append(rows[c]["dice"])
    out["edge"] = {t: {k: (float(np.mean(v)), len(v)) for k, v in sorted(d.items())} for t, d in edge.items()}
    for c in WATCH:
        gt_cases = [e for e in per_case if e[f"gt_{c}"]]
        out[c] = dict(gt_cases=len(gt_cases), pred_cases=sum(e[f"pred_{c}"] > 0 for e in per_case),
                      fp_cases=sum(e[f"pred_{c}"] > 0 and not e[f"gt_{c}"] for e in per_case),
                      pred_voxels=int(total[:, c].sum()), gt_voxels=int(total[c].sum()),
                      dice=float(np.mean([e[f"dice_{c}"] for e in gt_cases])) if gt_cases else None,
                      goes_to=dominant(total[c]))
    return out, per_case


def run_history(args, out):
    out = out / "history"
    results, lines = {}, ["# Rare level audit: validation history", "",
                          "Source: every valid_step_*.json the runs wrote (native 3D confusion of all valid cases), "
                          "plus score.py results/ceiling when present. GT-c 'goes to' = share of GT-c voxels by "
                          "predicted class.", ""]
    for run_dir in map(Path, args.run_dir):
        cfg, _ = load_run_dir(run_dir)
        label = f"{run_dir.parent.name}/{run_dir.name}"
        files = sorted(run_dir.glob("valid_step_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if not files:
            raise FileNotFoundError(f"{run_dir}: no valid_step_*.json")
        trajectory, by_step = [], {}
        for path in files:
            step = int(path.stem.rsplit("_", 1)[1])
            data = json.loads(path.read_text())
            for network in ("teacher1", "student1"):
                if network not in data:
                    continue
                summary, per_case = summarise_cases(data[network]["cases"])
                by_step[(network, step)] = (summary, per_case, data[network]["overall"]["dice"])
                trajectory.append(dict(run=label, network=network, step=step,
                                       overall_dice=data[network]["overall"]["dice"],
                                       **{f"pred_vox_{c}": summary[c]["pred_voxels"] for c in WATCH},
                                       **{f"pred_cases_{c}": summary[c]["pred_cases"] for c in WATCH},
                                       **{f"dice_{c}": summary[c]["dice"] for c in WATCH}))
        primary = cfg.primary_network
        steps = sorted({s for (n, s) in by_step if n == primary})
        best_step = max(steps, key=lambda s: (by_step[(primary, s)][2], -s))
        last_step = steps[-1]
        run_result = dict(best_step=best_step, last_step=last_step, trajectory=trajectory, snapshots={})
        lines += [f"## {label} (primary {primary}; best valid step {best_step}, last {last_step})", ""]
        for network in ("teacher1", "student1"):
            rows = [t for t in trajectory if t["network"] == network]
            if not rows:
                continue
            ever = {c: [t["step"] for t in rows if t[f"pred_vox_{c}"] > 0] for c in RARE}
            lines.append(f"- {network}: class 9 predicted anywhere on valid at {len(ever[9])}/{len(rows)} "
                         f"evaluations (max {max(t['pred_vox_9'] for t in rows):,} voxels); class 19 at "
                         f"{len(ever[19])}/{len(rows)} (max {max(t['pred_vox_19'] for t in rows):,})")
        lines.append("")
        for tag, step in (("best", best_step), ("last", last_step)):
            summary, per_case, dice = by_step[(primary, step)]
            run_result["snapshots"][tag] = dict(step=step, summary=summary, cases=per_case)
            lines += [f"**{tag} step {step}** (overall Dice {100 * dice:.2f})", "",
                      "| GT class | GT cases | Dice % | pred cases | FP cases | GT voxels go to |",
                      "|---|---:|---:|---:|---:|---|"]
            for c in WATCH:
                s = summary[c]
                goes = ", ".join(f"{NAMES[k]} {v:.0f}%" for k, v in s["goes_to"])
                lines.append(f"| {c} {NAMES[c]} | {s['gt_cases']} | {fmt(None if s['dice'] is None else 100 * s['dice'])} | "
                             f"{s['pred_cases']} | {s['fp_cases']} | {goes or '—'} |")
            lines.append("")
            for tissue in ("vertebra", "disc"):
                lines.append(f"- {tissue} Dice % by position below each case's own top labelled level (n cases): "
                             + ", ".join(f"top-{k}: {100 * m:.1f} ({n})" if k else f"top: {100 * m:.1f} ({n})"
                                         for k, (m, n) in list(summary["edge"][tissue].items())[:5]))
            for e in per_case:
                if e["gt_9"] or e["gt_19"]:
                    lines.append(f"- {e['case']}: GT voxels 7/8/9 = {e['gt_7']:,}/{e['gt_8']:,}/{e['gt_9']:,}, "
                                 f"17/18/19 = {e['gt_17']:,}/{e['gt_18']:,}/{e['gt_19']:,}; pattern 9: {e['pattern_9']}; "
                                 f"pattern 19: {e['pattern_19']}")
            lines.append("")
        # score.py outputs, if any
        study = run_dir.parent.parent
        for results_path in sorted(study.glob(f"evaluation/*_valid/{run_dir.parent.name}/{run_dir.name}/results.json")):
            data = json.loads(results_path.read_text())
            summary, per_case = summarise_cases(data["cases"])
            run_result["snapshots"][results_path.parts[-4]] = dict(step=data.get("step"), summary=summary, cases=per_case)
            lines.append(f"- score.py {results_path.parts[-4]} (step {data.get('step')}), vertebra Dice by position "
                         "below the case's top level: " + ", ".join(f"top-{k} {100 * m:.1f} ({n})" for k, (m, n)
                                                                   in list(summary["edge"]["vertebra"].items())[:4]))
            lines.append(f"- score.py {results_path.parts[-4]} (step {data.get('step')}): "
                         + "; ".join(f"{c}: Dice {fmt(None if summary[c]['dice'] is None else 100 * summary[c]['dice'])}, "
                                     f"goes to " + ", ".join(f"{NAMES[k]} {v:.0f}%" for k, v in summary[c]['goes_to'])
                                     for c in RARE))
        lines.append("")
        results[label] = run_result
    ceilings = {}
    for run_dir in map(Path, args.run_dir):
        for path in sorted(run_dir.parent.parent.glob("evaluation/*_valid/ceiling_*/results.json")):
            ceilings[str(path)] = path
    for key, path in ceilings.items():
        data = json.loads(path.read_text())
        summary, per_case = summarise_cases(data["cases"])
        results[f"ceiling:{key}"] = dict(summary=summary, cases=per_case)
        lines.append(f"- Ceiling ({path.parts[-2]}, GT through the network-grid round trip): "
                     + "; ".join(f"{NAMES[c]} Dice {fmt(None if summary[c]['dice'] is None else 100 * summary[c]['dice'])} "
                                 f"over {summary[c]['gt_cases']} case(s)" for c in WATCH))
    write_json(out / "results.json", results)
    write_csv(out / "trajectory.csv", [t for r in results.values() if "trajectory" in r for t in r["trajectory"]])
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"


# ------------------------------------------------------------------- probe ---

def parse_run(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--run must be LABEL=CHECKPOINT, got {text!r}")
    label, path = text.split("=", 1)
    return label, Path(path)


def case_logprobs(backbone, cfg, read_image, read_probability, count, reference_index, device, batch_size):
    """(n, 20, H, W) log-probabilities, the same network path as evaluate_volumes."""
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
        outputs.append(logits.float().log_softmax(1).cpu())
    return torch.cat(outputs)


def native_slices(labels224, shapes_wh):
    """evaluate_volumes' resize: nearest from the network grid to the PNG grid, PNG layout."""
    import torch
    from torch.nn import functional as F
    out = []
    for label, shape in zip(labels224, shapes_wh):
        value = torch.as_tensor(label).float()[None, None]
        out.append(F.interpolate(value, size=shape, mode="nearest")[0, 0].numpy().astype(np.uint8).T.copy())
    return out


def tissue_first(logp):
    """Tissue = argmax of summed probabilities (bg, vertebra, canal, disc); level within it."""
    import torch
    p = logp.exp()
    tissue = torch.stack([p[:, 0], p[:, 1:10].sum(1), p[:, 10], p[:, 11:20].sum(1)], 1).argmax(1)
    vertebra = p[:, 1:10].argmax(1) + 1
    disc = p[:, 11:20].argmax(1) + 11
    out = torch.zeros_like(tissue)
    out[tissue == 1] = vertebra[tissue == 1]
    out[tissue == 2] = CANAL
    out[tissue == 3] = disc[tissue == 3]
    return out


def split_top_level(volume, si_axis):
    """Ordinal extrapolation by one level, per tissue, on a native 3D label volume (label-free).

    The highest predicted level L of a tissue (L < 9) is split into 6-connected 3D
    components; components with >= SPLIT_MIN_FRACTION of the largest one's voxels whose
    SI centroid lies >= SPLIT_MIN_PITCH level pitches cranial to the most caudal such
    component become L + 1. The SI direction and pitch come from the prediction itself.
    """
    from scipy import ndimage as ndi
    out = volume.copy()
    changed = {}
    for tissue in (VERTEBRA, DISC):
        present = [c for c in tissue if (volume == c).any()]
        if len(present) < 2 or max(present) == tissue[-1]:
            continue
        top, low = max(present), min(present)
        coord = {c: float(np.nonzero(volume == c)[si_axis].mean()) for c in (top, low)}
        sign = 1.0 if coord[top] > coord[low] else -1.0
        pitch = abs(coord[top] - coord[low]) / (top - low)
        lab, n = ndi.label(volume == top)
        if n < 2:
            continue
        index = np.arange(1, n + 1)
        sizes = ndi.sum(np.ones(volume.shape), lab, index)
        centres = np.array([c[si_axis] for c in ndi.center_of_mass(np.ones(volume.shape), lab, index)])
        big = [k for k in range(n) if sizes[k] >= SPLIT_MIN_FRACTION * sizes.max()]
        base = min(big, key=lambda k: sign * centres[k])
        moved = [k for k in big if sign * (centres[k] - centres[base]) >= SPLIT_MIN_PITCH * pitch]
        for k in moved:
            out[lab == index[k]] = top + 1
        if moved:
            changed[top] = int(sum(sizes[k] for k in moved))
    return out, changed


def rare_stats(logp, gt224, classes=WATCH):
    """Inside GT-c pixels of the network grid: p(c), rank of c, margin log p, argmax spread."""
    import torch
    out = {}
    pred = logp.argmax(1)
    for c in classes:
        mask = torch.as_tensor(gt224 == c)
        if not mask.any():
            continue
        values = logp.permute(0, 2, 3, 1)[mask]                   # (pixels, 20)
        own = values[:, c]
        others = values.clone()
        others[:, c] = -float("inf")
        margin = (others.max(1).values - own).numpy()
        rank = (values > own[:, None]).sum(1).numpy()
        tissue = VERTEBRA if c in VERTEBRA else DISC
        tissue_mass = values[:, list(tissue)].exp().sum(1).numpy()
        counts = np.bincount(pred[mask].numpy(), minlength=20)
        out[c] = dict(pixels=int(mask.sum()), mean_p=float(own.exp().mean()), max_p=float(own.exp().max()),
                      top1=float((rank == 0).mean()), top2=float((rank <= 1).mean()), top3=float((rank <= 2).mean()),
                      median_rank=float(np.median(rank)), margin_q=[float(np.percentile(margin, q)) for q in (25, 50, 75, 90)],
                      tissue_mass=float(tissue_mass.mean()), argmax=dominant(counts))
    return out


def score_variant(rows_by_case):
    """volume_metrics rows per case -> case-mean Dice (primary), union Dice, watch classes."""
    per_case, watch = [], defaultdict(list)
    detect = {c: [0, 0, 0] for c in RARE}  # detected, gt cases, fp cases
    for case, rows in rows_by_case.items():
        dice = [r["dice"] for r in rows if r["dice"] is not None]
        union = [r["dice_union_present"] for r in rows if r["dice_union_present"] is not None]
        per_case.append(dict(case=case, dice=100 * float(np.mean(dice)), union=100 * float(np.mean(union))))
        for r in rows:
            c = r["class_id"]
            if c in WATCH and r["dice"] is not None:
                watch[c].append(100 * r["dice"])
            if c in RARE:
                detect[c][0] += int(r["gt_voxels"] > 0 and r["pred_voxels"] > 0)
                detect[c][1] += int(r["gt_voxels"] > 0)
                detect[c][2] += int(r["gt_voxels"] == 0 and r["pred_voxels"] > 0)
    return dict(per_case=per_case, dice=float(np.mean([r["dice"] for r in per_case])),
                union=float(np.mean([r["union"] for r in per_case])),
                watch={c: (float(np.mean(v)) if v else None, len(v)) for c, v in watch.items()},
                detect=detect)


def probe_run(label, checkpoint, args, device):
    import SimpleITK as sitk
    import torch
    from levelkey.data.volume import reconstruct, volume_metrics
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import file_hash, seed_everything
    from levelkey.evaluation.upsample import recorded_upsample
    model, cfg, payload = load_model(checkpoint, device)
    model.eval()
    seed_everything(cfg)
    network = cfg.primary_network
    backbone = {"teacher1": model.teachers[0], "student1": model.students[0]}[network]
    dataset, records = prepare_validation(cfg, split="valid")
    indices = {name: i for i, name in enumerate(dataset.names)}
    cache = getattr(dataset, "reference_cache", None)
    size = tuple(dataset.image_size)
    result = dict(checkpoint=str(checkpoint), step=payload["step"], network=network, valid={}, train={})
    variants = defaultdict(dict)            # variant -> case -> volume_metrics rows (volumes are not kept)
    changes = defaultdict(dict)
    recorded = None
    training_json = Path(checkpoint).parent / f"valid_step_{payload['step']}.json"
    if not args.no_verify:
        if not training_json.exists():
            raise FileNotFoundError(f"{training_json} missing; rerun with --no-verify to skip the baseline check")
        log = json.loads(training_json.read_text())
        if recorded_upsample(log, network) != "nearest":
            raise ValueError(f"{training_json.name} was validated with {recorded_upsample(log, network)}; this tool's "
                             "baseline uses nearest (pre-2026-12-11 protocol): rerun with --no-verify")
        recorded = {c["case"]: c["classes"] for c in log[network]["cases"]}
    with torch.inference_mode():
        for record in records:
            case, names = record["case"], record["slice_names"]
            logp = case_logprobs(backbone, cfg, lambda i: dataset.read_image(indices[names[i]]),
                                 (lambda i: cache.read(names[i])) if cache is not None else None,
                                 len(names), cache.selected[case] if cache is not None else None,
                                 device, cfg.eval_batch_size)
            pngs = [read_png(dataset.root / "label" / n) for n in names]
            shapes = [(p.shape[1], p.shape[0]) for p in pngs]          # PIL size == transposed tensor shape
            gt224 = np.stack([to_grid(p, size) for p in pngs])
            target = sitk.GetArrayFromImage(sitk.ReadImage(record["reference"]))

            def keep(name, prediction, target=target):
                variants[name][case] = volume_metrics(prediction, target, (1.0, 1.0, 1.0), surfaces=False)
            axis, flip, shape = record["slice_axis"], record["undo_vertical_flip"], record["array_shape_zyx"]
            si_axis = [a for a in range(3) if a != axis][0]              # PNG rows of the stacked volume

            def volume(labels224):
                return reconstruct(native_slices(labels224.numpy(), shapes), axis, flip, shape)

            if (gt224 == 9).any() or (gt224 == 19).any():
                result["valid"][case] = rare_stats(logp, gt224)
            base = volume(logp.argmax(1))
            if recorded is not None:
                counts = np.bincount(base.ravel(), minlength=20)
                expected = {r["class_id"]: r["pred_voxels"] for r in recorded[case]}
                if any(int(counts[c]) != expected[c] for c in range(1, 20)):
                    raise ValueError(f"{case}: baseline differs from {training_json.name}; not the training prediction")
            keep("base", base)
            for b in args.biases:
                if b == 0:
                    continue
                shifted = logp.clone()
                shifted[:, list(RARE)] += b
                keep(f"bias{b:g}", volume(shifted.argmax(1)))
            tf = volume(tissue_first(logp))
            keep("tissue_first", tf)
            for name, source in (("split", base), ("tissue_first+split", tf)):
                split, changes[name][case] = split_top_level(source, si_axis)
                keep(name, split)
            del logp, base, tf, split
            print(f"probe {label} {case}", flush=True)
        if args.train_cases:
            result["train"] = probe_train(cfg, backbone, device, checkpoint)
    scored = {name: score_variant(rows) for name, rows in variants.items()}
    base_cases = {r["case"]: r for r in scored["base"]["per_case"]}
    for name, s in scored.items():
        s["delta_dice"] = bootstrap([r["dice"] - base_cases[r["case"]]["dice"] for r in s["per_case"]])
        s["delta_union"] = bootstrap([r["union"] - base_cases[r["case"]]["union"] for r in s["per_case"]])
    result["variants"] = scored
    result["split_changes"] = {k: v for k, v in changes.items()}
    result["baseline_verified"] = recorded is not None
    result["checkpoint_sha256"] = file_hash(checkpoint)
    return result


def probe_train(cfg, backbone, device, checkpoint):
    """Training fit: the run's labelled cases with 9/19 at 224, same inference path."""
    from levelkey.data.dataset import SpiderSliceDataset
    from levelkey.utils import file_hash
    split = json.loads((Path(checkpoint).parent / "split.json").read_text())
    names = split["labeled_files"] + split["unlabeled_files"]
    dataset = SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, names=names, augment=False,
                                 seed=cfg.seed, slice_context=cfg.slice_context)
    cache = None
    if cfg.reference_condition != "none":
        from levelkey.data.reference_cache import ReferencePredictionCache
        cache = ReferencePredictionCache(Path(cfg.reference_cache) / "train", dataset, file_hash(cfg.reference_teacher),
                                         verify_images=False)
    indices = {name: i for i, name in enumerate(names)}
    size = tuple(dataset.image_size)
    out = {}
    for case, case_names in group_by_case(split["labeled_files"]).items():
        gt224 = np.stack([to_grid(read_png(dataset.root / "label" / n), size) for n in case_names])
        if not ((gt224 == 9).any() or (gt224 == 19).any()):
            continue
        all_names = group_by_case(names)[case]
        if all_names != case_names:
            raise ValueError(f"{case} straddles the label budget")
        logp = case_logprobs(backbone, cfg, lambda i: dataset.read_image(indices[case_names[i]]),
                             (lambda i: cache.read(case_names[i])) if cache is not None else None,
                             len(case_names), cache.selected[case] if cache is not None else None,
                             device, cfg.eval_batch_size)
        out[case] = rare_stats(logp, gt224)
        print(f"probe train {case}", flush=True)
    return out


def run_probe(args, out):
    from levelkey.utils import resolve_device
    out = out / "probe"
    device = resolve_device(args.device)
    results = {}
    lines = ["# Rare level audit: probe", "",
             "Network-grid statistics use the training label resize (legacy nearest); variants are scored on "
             "native 3D volumes exactly like evaluate_volumes (Dice per GT-present class, case mean). "
             "Bias rows are exploratory: a b chosen here is tuned on valid.", ""]
    for label, checkpoint in args.run:
        r = probe_run(label, checkpoint, args, device)
        results[label] = r
        lines += [f"## {label}: `{checkpoint}` (step {r['step']}, {r['network']}, baseline "
                  f"{'verified' if r['baseline_verified'] else 'NOT verified'})", ""]
        for where in ("valid", "train"):
            if not r[where]:
                if where == "train" and args.train_cases:
                    lines += ["- training fit: no labelled training case of this run contains 9 or 19 at 224", ""]
                continue
            lines += [f"### {where} cases with 9/19 (network grid)", "",
                      "| case | class | px | mean p | top1 % | top3 % | median rank | margin q50 / q90 | tissue mass | argmax |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
            for case, stats in r[where].items():
                for c, s in stats.items():
                    lines.append(f"| {case} | {c} {NAMES[c]} | {s['pixels']:,} | {s['mean_p']:.3f} | {100 * s['top1']:.1f} | "
                                 f"{100 * s['top3']:.1f} | {s['median_rank']:.0f} | {s['margin_q'][1]:.2f} / {s['margin_q'][3]:.2f} | "
                                 f"{s['tissue_mass']:.2f} | " + ", ".join(f"{NAMES[k]} {v:.0f}%" for k, v in s["argmax"]) + " |")
            lines.append("")
        lines += ["### decoding variants on all valid cases", "",
                  "| variant | Dice % | Δ [95% CI] | union Dice % | Δ union [95% CI] | T10 | T9 | T10/T11 | T9/T10 | 9 det/GT, FP | 19 det/GT, FP |",
                  "|---|---:|---|---:|---|---:|---:|---:|---:|---|---|"]
        for name, s in r["variants"].items():
            d, u = s["delta_dice"], s["delta_union"]
            w = s["watch"]
            lines.append(f"| {name} | {s['dice']:.2f} | {fmt(d[0], 3)} [{fmt(d[1], 3)}, {fmt(d[2], 3)}] | {s['union']:.2f} | "
                         f"{fmt(u[0], 3)} [{fmt(u[1], 3)}, {fmt(u[2], 3)}] | {fmt(w.get(8, (None,))[0])} | {fmt(w.get(9, (None,))[0])} | "
                         f"{fmt(w.get(18, (None,))[0])} | {fmt(w.get(19, (None,))[0])} | "
                         f"{s['detect'][9][0]}/{s['detect'][9][1]}, {s['detect'][9][2]} | {s['detect'][19][0]}/{s['detect'][19][1]}, {s['detect'][19][2]} |")
        moved = {k: {c: v for c, v in cases.items() if v} for k, cases in r["split_changes"].items()}
        lines += ["", "Top-level split fired in: " + "; ".join(f"{k}: {sorted(v) or 'none'}" for k, v in moved.items()), ""]
    write_json(out / "results.json", results)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("labels", "history", "probe"))
    parser.add_argument("--run-dir", action="append", default=[], help="labels/history: a run directory")
    parser.add_argument("--run", action="append", type=parse_run, default=[], help="probe: LABEL=CHECKPOINT")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--open-unlabeled", action="store_true", help="labels: count the unlabelled training labels")
    parser.add_argument("--open-test", action="store_true", help="labels: count the test labels")
    parser.add_argument("--no-exposure", action="store_true", help="labels: skip the augmentation replay")
    parser.add_argument("--anchor-cache", type=Path, default=None,
                        help="labels: a frozen-A reference cache root (<study>/pctXX/cache) to add A's anchor choice")
    parser.add_argument("--train-cases", action="store_true", help="probe: also the run's labelled cases with 9/19")
    parser.add_argument("--biases", type=lambda s: [float(v) for v in s.split(",")], default=list(BIASES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)
    if args.command in ("labels", "history") and not args.run_dir:
        parser.error(f"{args.command} needs --run-dir")
    if args.command == "probe" and not args.run:
        parser.error("probe needs --run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"labels": run_labels, "history": run_history, "probe": run_probe}[args.command](args, args.output_dir)
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
