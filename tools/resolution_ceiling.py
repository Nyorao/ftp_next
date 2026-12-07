"""Zero-training resolution ceiling of the 2D pipeline, from ground truth only.

Question: if a network reproduced the training labels perfectly at the network
grid (224x224 now), how much 3D Dice would the current evaluation still lose
just from resizing? And how much of that would cheap conversion changes recover?

It reads only label PNGs of one split (default ``valid``; ``test`` is refused),
never images, checkpoints or outputs. Labels are read like ``levelkey/data/dataset.py``
(PIL -> numpy -> transpose). Each slice goes through four conversions per grid:

  V1 floor_nearest   repo pipeline. torch 'nearest' down (data.py, train labels)
                     and torch 'nearest' up (evaluation.py). torch's legacy
                     nearest uses src = floor(dst * in / out), which also shifts
                     the round trip by about 1.5 native pixels on average.
  V2 nearest_logit   same training labels, but one-hot probabilities are
                     bilinearly upsampled (align_corners=False) before argmax:
                     an inference-only change ("logit-space upsampling").
  V3 nearest_exact   src = floor((dst + 0.5) * in / out) both ways, i.e. torch
                     'nearest-exact'. Needs retraining with these labels.
  V4 area_bilinear   exact box-average one-hot down, bilinear up, argmax: what a
                     perfect soft prediction at that grid could give.
  V5 aligned_nearest same training labels as V1; upsampling picks, for each
                     native pixel, the small-grid pixel whose *sampling position*
                     floor(j * in / out) is nearest. Inference-only; removes the
                     systematic shift of V1 without retraining.
  V6 aligned_logit   same, but linear interpolation between the sampling
                     positions of one-hot probabilities, then argmax.
                     Inference-only.
  V7 offset_logit    linear interpolation with one constant correction: native
                     pixel i reads small-grid coordinate (i + delta) * out / in,
                     delta = mean offset of the floor sampling positions (about
                     half a native pixel). Inference-only;
                     a translation-equivariant network can only learn a constant
                     offset, so on real networks V7 may beat V6.

Per case it stacks the slices and computes 3D Dice per GT-present class, the
repo's main Dice (mean over GT-present classes, then over cases) and each
tissue group's share of the Dice loss (same decomposition as the 2026-12-01
history doc: discs were 11.60 of A's 19.84pp loss). PNG labels are used as the
native reference; the repo's evaluation compares against the native .mha after
reconstruction, which D5 found to be lossless, so Dice should agree.

Usage (CPU, a few minutes on 21 cases):
  python tools/resolution_ceiling.py --root "$SPIDER_PNG_ROOT" \
      --split valid --sizes 224 320 384 \
      --output-dir outputs/resolution_ceiling_20261202
Send back report.md (per_class.csv / per_case.csv optional).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

NAME = re.compile(r"^(SPIDER_\d+)_(\d+)_(\d+)\.png$")
CLASSES = 20
GROUPS = {"vertebrae": range(1, 10), "canal": range(10, 11), "discs": range(11, 20)}
VARIANTS = ("V1_floor_nearest", "V2_nearest_logit", "V3_nearest_exact", "V4_area_bilinear",
            "V5_aligned_nearest", "V6_aligned_logit", "V7_offset_logit")
CLASS_NAMES = (
    "background", "L5 vertebra", "L4 vertebra", "L3 vertebra", "L2 vertebra",
    "L1 vertebra", "T12 vertebra", "T11 vertebra", "T10 vertebra", "T9 vertebra",
    "spinal canal", "L5/S1 disc", "L4/L5 disc", "L3/L4 disc", "L2/L3 disc",
    "L1/L2 disc", "T12/L1 disc", "T11/T12 disc", "T10/T11 disc", "T9/T10 disc",
)


def _torch_scale(n_in, n_out):
    # torch computes the scale and the source coordinate in float32; float64
    # differs at a few exact-integer points when upsampling (e.g. 224 -> 384).
    return np.float32(n_in) / np.float32(n_out)


def floor_index(n_in, n_out):
    """torch.nn.functional.interpolate(mode='nearest') source indices."""
    dst = np.arange(n_out, dtype=np.float32)
    return np.minimum(np.floor(dst * _torch_scale(n_in, n_out)).astype(np.int64), n_in - 1)


def exact_index(n_in, n_out):
    """torch 'nearest-exact' source indices."""
    dst = np.arange(n_out, dtype=np.float32) + np.float32(0.5)
    return np.minimum(np.floor(dst * _torch_scale(n_in, n_out)).astype(np.int64), n_in - 1)


def aligned_nearest_index(n_native, n_small):
    """For each native index, the small index whose floor-nearest sampling
    position (floor(j * n_native / n_small)) is closest; ties go to the lower j."""
    positions = floor_index(n_native, n_small).astype(np.float64)
    native = np.arange(n_native, dtype=np.float64)
    right = np.clip(np.searchsorted(positions, native, side="left"), 0, n_small - 1)
    left = np.clip(right - 1, 0, n_small - 1)
    choose_left = np.abs(native - positions[left]) <= np.abs(positions[right] - native)
    return np.where(choose_left, left, right).astype(np.int64)


def aligned_linear_matrix(n_native, n_small):
    """(n_native, n_small) linear interpolation through the floor-nearest
    sampling positions; constant beyond the first/last position."""
    positions = floor_index(n_native, n_small).astype(np.float64)
    native = np.arange(n_native, dtype=np.float64)
    j0 = np.clip(np.searchsorted(positions, native, side="right") - 1, 0, n_small - 1)
    j1 = np.minimum(j0 + 1, n_small - 1)
    gap = positions[j1] - positions[j0]
    t = np.where(gap > 0, np.clip((native - positions[j0]) / np.where(gap > 0, gap, 1.0), 0.0, 1.0), 0.0)
    w = np.zeros((n_native, n_small))
    np.add.at(w, (np.arange(n_native), j0), 1.0 - t)
    np.add.at(w, (np.arange(n_native), j1), t)
    return w


def offset_linear_matrix(n_native, n_small):
    """(n_native, n_small) linear interpolation with one constant offset.

    Small pixel j was sampled at floor(j * s), s = n_native / n_small, i.e. on
    average at j * s - delta with delta = mean(j * s - floor(j * s)) (about 0.5
    for a non-integer s, 0 for an integer s). Native pixel i therefore reads
    small coordinate (i + delta) / s, clipped to [0, n_small - 1]."""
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


def area_matrix(n_in, n_out):
    """Exact box-average resampling matrix (n_out, n_in); rows sum to 1."""
    scale = n_in / n_out
    lo = np.arange(n_out)[:, None] * scale
    hi = lo + scale
    src = np.arange(n_in)[None, :]
    overlap = np.clip(np.minimum(hi, src + 1) - np.maximum(lo, src), 0.0, None)
    return overlap / scale


def bilinear_matrix(n_in, n_out):
    """torch bilinear (align_corners=False) as a matrix (n_out, n_in)."""
    scale = n_in / n_out
    x = np.clip((np.arange(n_out) + 0.5) * scale - 0.5, 0.0, None)
    i0 = np.minimum(np.floor(x).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    t = x - i0
    w = np.zeros((n_out, n_in))
    np.add.at(w, (np.arange(n_out), i0), 1.0 - t)
    np.add.at(w, (np.arange(n_out), i1), t)
    return w


def soft_argmax(label_small, rows, cols, classes, down=None):
    """Upsample per-class maps with matrices and take argmax.

    ``down`` maps (rows_small, cols_small) one-hot to soft maps first; None means
    the small labels are used as one-hot directly.
    """
    best = np.full((rows[0].shape[0], cols[0].shape[0]), -1.0)
    out = np.zeros(best.shape, dtype=np.uint8)
    for c in classes:
        hot = (label_small == c).astype(np.float64)
        if down is not None:
            hot = down[0] @ hot @ down[1].T
        up = rows[0] @ hot @ cols[0].T
        better = up > best
        best[better] = up[better]
        out[better] = c
    return out


class Mats:
    def __init__(self):
        self.cache = {}

    def get(self, kind, n_in, n_out):
        key = (kind, n_in, n_out)
        if key not in self.cache:
            fn = {"floor": floor_index, "exact": exact_index, "area": area_matrix,
                  "bilinear": bilinear_matrix, "aligned_nearest": aligned_nearest_index,
                  "aligned_linear": aligned_linear_matrix, "offset_linear": offset_linear_matrix}[kind]
            self.cache[key] = fn(n_in, n_out)
        return self.cache[key]


def convert(label, size, mats):
    """Return {variant: restored label at native shape} for one slice."""
    h, w = label.shape
    present = [int(c) for c in np.unique(label)]
    fr, fc = mats.get("floor", h, size), mats.get("floor", w, size)
    small = label[np.ix_(fr, fc)]
    out = {"V1_floor_nearest": small[np.ix_(mats.get("floor", size, h), mats.get("floor", size, w))]}
    bil = (mats.get("bilinear", size, h),), (mats.get("bilinear", size, w),)
    small_present = [int(c) for c in np.unique(small)]
    out["V2_nearest_logit"] = soft_argmax(small, bil[0], bil[1], small_present)
    er, ec = mats.get("exact", h, size), mats.get("exact", w, size)
    out["V3_nearest_exact"] = label[np.ix_(er, ec)][np.ix_(mats.get("exact", size, h),
                                                          mats.get("exact", size, w))]
    area = (mats.get("area", h, size), mats.get("area", w, size))
    out["V4_area_bilinear"] = soft_argmax(label, bil[0], bil[1], present, down=area)
    # aligned_* take (native length, small length), unlike the resizers above.
    out["V5_aligned_nearest"] = small[np.ix_(mats.get("aligned_nearest", h, size),
                                             mats.get("aligned_nearest", w, size))]
    lin = (mats.get("aligned_linear", h, size),), (mats.get("aligned_linear", w, size),)
    out["V6_aligned_logit"] = soft_argmax(small, lin[0], lin[1], small_present)
    off = (mats.get("offset_linear", h, size),), (mats.get("offset_linear", w, size),)
    out["V7_offset_logit"] = soft_argmax(small, off[0], off[1], small_present)
    return out


def read_label(path):
    with Image.open(path) as image:
        array = np.array(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D label PNG: {path}")
    array = array.T.astype(np.int64)
    if array.min() < 0 or array.max() >= CLASSES:
        raise ValueError(f"Labels must be 0..19: {path}")
    return array.astype(np.uint8)


def group_cases(label_dir):
    cases = defaultdict(list)
    for path in sorted(label_dir.glob("*.png")):
        match = NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected file name: {path.name}")
        cases[match.group(1)].append((int(match.group(2)), int(match.group(3)), path))
    out = {}
    for case, rows in cases.items():
        rows.sort()
        counts = {count for _, count, _ in rows}
        if len(counts) != 1 or [i for i, _, _ in rows] != list(range(counts.pop())):
            raise ValueError(f"Incomplete or inconsistent slices for {case}")
        out[case] = [path for _, _, path in rows]
    return out


def score_case(paths, sizes, mats):
    """Per (size, variant): {class: (intersection, pred, gt)} over the stacked volume."""
    stats = {(s, v): np.zeros((CLASSES, 3), dtype=np.int64) for s in sizes for v in VARIANTS}
    shapes = set()
    for path in paths:
        label = read_label(path)
        shapes.add(label.shape)
        gt_counts = np.bincount(label.ravel(), minlength=CLASSES)
        for size in sizes:
            for variant, pred in convert(label, size, mats).items():
                st = stats[(size, variant)]
                st[:, 1] += np.bincount(pred.ravel(), minlength=CLASSES)
                st[:, 2] += gt_counts
                st[:, 0] += np.bincount(label.ravel()[pred.ravel() == label.ravel()], minlength=CLASSES)
    return stats, shapes


def summarise(per_case):
    """per_case: {case: stats}. Returns rows for csv and aggregates."""
    case_rows, class_acc, agg = [], defaultdict(list), defaultdict(lambda: defaultdict(list))
    for case, stats in per_case.items():
        for (size, variant), st in stats.items():
            present = [c for c in range(1, CLASSES) if st[c, 2] > 0]
            spurious = [c for c in range(1, CLASSES) if st[c, 2] == 0 and st[c, 1] > 0]
            dice = {c: 200.0 * st[c, 0] / (st[c, 1] + st[c, 2]) for c in present}
            main = float(np.mean([dice[c] for c in present]))
            union = float(np.sum([dice[c] for c in present]) / (len(present) + len(spurious)))
            loss = {g: sum(100.0 - dice[c] for c in present if c in r) / len(present)
                    for g, r in GROUPS.items()}
            case_rows.append({"case": case, "size": size, "variant": variant, "main_dice": f"{main:.4f}",
                              "union_dice": f"{union:.4f}", "gt_classes": len(present),
                              "vanished_classes": sum(1 for c in present if st[c, 1] == 0),
                              **{f"loss_{g}": f"{v:.4f}" for g, v in loss.items()}})
            for c in present:
                class_acc[(size, variant, c)].append(dice[c])
            agg[(size, variant)]["main"].append(main)
            agg[(size, variant)]["union"].append(union)
            for g, v in loss.items():
                agg[(size, variant)][g].append(v)
    return case_rows, class_acc, agg


def write_report(out, root_split, n_cases, shapes, sizes, class_acc, agg):
    lines = ["# 分辨率上限（只用 GT，零训练）", "",
             f"数据：`{root_split}` 的标签 PNG，{n_cases} 例；切片形状（转置后）出现过：{sorted(shapes)[:8]}"
             + (" 等" if len(shapes) > 8 else ""), "",
             "V1 = 现有管线（torch nearest 缩小 + nearest 放大）；V2 = 训练不变、推理时把 one-hot/概率双线性放大再 argmax；"
             "V3 = 两端都用 nearest-exact；V4 = 面积平均缩小 + 双线性放大（完美软预测）；"
             "V5/V6 = 训练不变、推理时按训练标签的采样位置对齐后再 nearest / 线性放大；V7 = 线性放大加一个常数偏移校正（采样位置的平均偏移）。", "",
             "## 主 Dice 上限（病例内对 GT 存在类平均，再对病例平均）", "",
             "| 网格 | 变体 | 主 Dice % | union % | Dice 损失 pp | 其中椎体 | 椎管 | 椎间盘 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for size in sizes:
        for v in VARIANTS:
            a = agg[(size, v)]
            m = float(np.mean(a["main"]))
            lines.append(f"| {size} | {v} | {m:.2f} | {np.mean(a['union']):.2f} | {100 - m:.2f} | "
                         f"{np.mean(a['vertebrae']):.2f} | {np.mean(a['canal']):.2f} | {np.mean(a['discs']):.2f} |")
    lines += ["", "## 逐类上限（只在 GT 有该类的病例上平均）", "",
              "| 类 | " + " | ".join(f"{s} {v.split('_')[0]}" for s in sizes for v in VARIANTS) + " |",
              "|---|" + "---:|" * (len(sizes) * len(VARIANTS))]
    for c in range(1, CLASSES):
        cells = []
        for s in sizes:
            for v in VARIANTS:
                vals = class_acc.get((s, v, c), [])
                cells.append(f"{np.mean(vals):.2f} (n={len(vals)})" if vals else "—")
        lines.append(f"| {CLASS_NAMES[c]} | " + " | ".join(cells) + " |")
    lines += ["", "## 怎么读", "",
              "- 对照历史文档：A 的主 Dice 损失约 19.84pp，其中椎间盘 11.60pp。V1 在 224 上的损失就是**现有管线即使预测完美也会丢掉的部分**。",
              "- V2、V5、V6、V7 − V1 是只改推理能拿回的上限；V3/V4 − V1 需要改训练标签的生成方式；384 − 224 是提高输入分辨率的上限。",
              "- 这里是上限，不是预测：真实网络在 V2/V3 下未必拿到全部差值，需要在 JOINT/A 检查点上配对推理确认。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=os.environ.get("SPIDER_PNG_ROOT"),
                        help="slice_png_order root (default: $SPIDER_PNG_ROOT)")
    parser.add_argument("--split", default="valid", choices=("valid", "train"))
    parser.add_argument("--labelnum", type=int, default=None,
                        help="train only: use the first N sorted slice names (labeled budget)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[224, 320, 384])
    parser.add_argument("--cases", type=int, default=None, help="optional: first N cases (smoke run)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if not args.root:
        parser.error("--root or SPIDER_PNG_ROOT is required")
    if args.split == "train" and args.labelnum is None:
        parser.error("--split train needs --labelnum so unlabeled masks are never opened")
    if any(s < 16 for s in args.sizes):
        parser.error("sizes must be >= 16")
    label_dir = Path(args.root) / args.split / "label"
    cases = group_cases(label_dir) if args.split == "valid" else None
    if args.split == "train":
        names = sorted(p.name for p in (Path(args.root) / "train" / "image").glob("*.png"))[:args.labelnum]
        allowed = set(names)
        grouped = defaultdict(list)
        for name in names:
            grouped[NAME.fullmatch(name).group(1)].append(name)
        cases = {}
        for case, rows in grouped.items():
            full = group_cases_subset(label_dir, case)
            if all(p.name in allowed for p in full):
                cases[case] = full
    items = sorted(cases.items())[:args.cases] if args.cases else sorted(cases.items())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mats, per_case, shapes = Mats(), {}, set()
    for case, paths in items:
        stats, case_shapes = score_case(paths, args.sizes, mats)
        per_case[case] = stats
        shapes |= case_shapes
        print(f"{case}: {len(paths)} slices", flush=True)
    case_rows, class_acc, agg = summarise(per_case)
    with open(out / "per_case.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)
    with open(out / "per_class.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["size", "variant", "class_id", "class_name", "mean_dice", "n_cases"])
        for (s, v, c), vals in sorted(class_acc.items()):
            writer.writerow([s, v, c, CLASS_NAMES[c], f"{np.mean(vals):.4f}", len(vals)])
    write_report(out, f"{args.root}/{args.split}", len(per_case), shapes, args.sizes, class_acc, agg)
    print(f"wrote {out / 'report.md'}")


def group_cases_subset(label_dir, case):
    """All label paths of one case, only used after the labeled-budget check."""
    rows = []
    for path in label_dir.glob(f"{case}_*.png"):
        match = NAME.fullmatch(path.name)
        if match and match.group(1) == case:
            rows.append((int(match.group(2)), path))
    return [p for _, p in sorted(rows)]


if __name__ == "__main__":
    main()
