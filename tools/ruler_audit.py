"""Is the B1 level ruler right? Rulers vs ground truth on cases whose labels may be read.

    python tools/ruler_audit.py --study outputs/jointpos_mt_long_200e_seed42_for_next_20261207 --budget 10

Zero training, CPU. Uses the budget's frozen-A cache and, as ground truth, the
valid cases and the labelled training cases of that budget (never the unlabelled
ones). Each ruler interval (one anterior vertebral body or disc of A's anchor
slice) is compared with the GT level that occupies the same SI rows of the same
tissue on the anterior column of the same slice. Error = ruler level - GT level:
+1 means one level too cranial (e.g. L1 called T12), -1 one level too caudal.

Rulers compared:
  A      A's own majority label per interval (what the ruler starts from)
  fit    pseudo_ruler=anchor as trained (monotone DP fit to A's labels)
  count  the same intervals numbered purely by order from the caudal end
         (lowest vertebra = L5, lowest disc = L5/S1), A's level labels ignored
  volume pseudo_ruler=volume (row majority over all slices)
Prints and writes <study>/pct<budget>/ruler_audit.md.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelkey.config import load_config  # noqa: E402
from levelkey.data.dataset import SpiderSliceDataset, _slice_names  # noqa: E402
from levelkey.data.level_ruler import (  # noqa: E402
    DISC, TISSUES, VERTEBRA, _groups, anterior_mask, consensus_ruler, fit_ruler, min_pixels,
)
from levelkey.data.reference_cache import ReferencePredictionCache  # noqa: E402
from levelkey.utils import file_hash  # noqa: E402

SHORT = {**{c: n for c, n in zip(VERTEBRA, ("L5", "L4", "L3", "L2", "L1", "T12", "T11", "T10", "T9"))},
         **{c: n for c, n in zip(DISC, ("L5/S1", "L4/L5", "L3/L4", "L2/L3", "L1/L2", "T12/L1",
                                         "T11/T12", "T10/T11", "T9/T10"))}}
METHODS = ("A", "fit", "count", "volume")


def count_ruler(labels, scale):
    """Anterior groups of A's anchor (as in fit_ruler) numbered from the caudal end."""
    ruler, fit = fit_ruler(labels, scale)
    anterior = anterior_mask(labels)
    entries = []
    for tissue, classes in TISSUES:
        comps = _groups(labels, classes, anterior, min_pixels(scale))
        if len(comps) > len(classes):
            comps = sorted(sorted(comps, key=lambda c: -c["size"])[:len(classes)], key=lambda c: c["centroid"])
        ordered = comps if fit["direction"] > 0 else comps[::-1]       # caudal first
        for comp, cls in zip(ordered, classes):
            entries.append(dict(tissue=tissue, cls=cls, lo=comp["lo"], hi=comp["hi"]))
    return dict(entries=entries, anterior=anterior)


def majority(labels, front, classes, lo, hi):
    """Majority class of one tissue on the anterior column of rows lo..hi (None if absent)."""
    band = labels[lo:hi + 1][front[lo:hi + 1]]
    band = band[np.isin(band, classes)]
    return None if not band.size else int(np.bincount(band, minlength=20).argmax())


def audit_case(a_labels, gt_labels, a_stack, scale):
    """Errors (ruler - GT, in levels) of every interval of each ruler on the anchor slice."""
    rulers = {"fit": fit_ruler(a_labels, scale)[0], "count": count_ruler(a_labels, scale),
              "volume": consensus_ruler(a_stack)}
    front = rulers["fit"]["anterior"]
    if front is None:
        return None
    out = {}
    for name in METHODS:
        source = rulers["fit"] if name == "A" else rulers[name]
        errors = []
        for e in source["entries"]:
            classes = VERTEBRA if e["tissue"] == "vertebra" else DISC
            truth = majority(gt_labels, front, classes, e["lo"], e["hi"])
            level = majority(a_labels, front, classes, e["lo"], e["hi"]) if name == "A" else e["cls"]
            if truth is not None and level is not None:
                errors.append((level - truth, SHORT[truth], SHORT[level]))
        out[name] = errors
    return out


def bucket(d):
    return "0" if d == 0 else ("+1" if d == 1 else ("-1" if d == -1 else "other"))


def resized(label, size):
    return F.interpolate(label[None, None].float(), size=size, mode="nearest")[0, 0].long().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    args = parser.parse_args()
    directory = args.study.resolve() / f"pct{args.budget}"
    cfg = load_config(directory / "configs/A.json")
    teacher = file_hash(directory / "A/last.pt")
    split = json.loads((directory / "A/split.json").read_text())
    size = (cfg.image_size, cfg.image_size)
    scale = cfg.image_size / 224
    names = _slice_names(cfg.root_path, "train")[:cfg.max_samples]
    pools = {
        "valid": SpiderSliceDataset(cfg.root_path, "valid", cfg.image_size),
        "labelled train": SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, names=names,
                                             labeled_names=split["labeled_files"]),
    }
    caches = {"valid": ReferencePredictionCache(directory / "cache/valid", pools["valid"], teacher, verify_images=False),
              "labelled train": ReferencePredictionCache(directory / "cache/train", pools["labelled train"], teacher,
                                                         verify_images=False)}
    labelled = set(split["labeled_cases"])
    lines = [f"# Ruler audit, pct{args.budget} (frozen A anchor slice vs GT)", "",
             "Error = ruler level − GT level on the same SI rows of the anterior column; "
             "+1 = one level too cranial (L1 called T12).", ""]
    for pool, dataset in pools.items():
        cache = caches[pool]
        index = {name: i for i, name in enumerate(dataset.names)}
        totals = {m: Counter() for m in METHODS}
        wrong_cases = {m: 0 for m in METHODS}
        rows = []
        for case in sorted(cache.groups):
            if pool == "labelled train" and case not in labelled:
                continue
            case_names = cache.groups[case]
            anchor = cache.selected[case]
            a_stack = [cache.read(n).argmax(0).numpy().T for n in case_names]
            label = dataset[index[case_names[anchor]]]["label"]
            gt = (label.numpy() if tuple(label.shape) == size else resized(label, size)).T
            result = audit_case(a_stack[anchor], gt, a_stack, scale)
            if result is None:
                rows.append(f"| {case} | no canal in A's anchor | | | |")
                continue
            cells = []
            for m in METHODS:
                errs = result[m]
                totals[m].update(bucket(d) for d, _, _ in errs)
                bad = [f"{g}→{p}" for d, g, p in errs if d]
                wrong_cases[m] += bool(bad)
                cells.append(", ".join(bad) if bad else "ok")
            if any(c != "ok" for c in cells):
                rows.append(f"| {case} | " + " | ".join(cells) + " |")
        cases = sum(1 for c in cache.groups if pool == "valid" or c in labelled)
        lines += [f"## {pool} ({cases} cases)", "",
                  "| ruler | intervals | correct % | +1 (too cranial) % | −1 (too caudal) % | other % | cases with a wrong interval |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            n = sum(totals[m].values())
            pct = lambda k: f"{100 * totals[m][k] / n:.1f}" if n else "–"
            lines.append(f"| {m} | {n} | {pct('0')} | {pct('+1')} | {pct('-1')} | {pct('other')} | {wrong_cases[m]} |")
        lines += ["", "Cases where any ruler is wrong (GT→ruler per wrong interval):", "",
                  "| case | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS), *rows, ""]
    text = "\n".join(lines)
    (directory / "ruler_audit.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
