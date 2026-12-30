"""Relative order first, one number per case last: can the predicted tissue alone be counted right? No training, CPU.

    python tools/level_order.py --study 43=<study43> --study 44=<study44> --output-dir <out>

SPIDER numbers vertebrae and discs from the most caudal one upwards (arXiv 2306.12217), so a level is a
position in a chain. Here every level number of a prediction is thrown away. What stays is the tissue
(vertebra / disc / canal). For the WHOLE case, not per slice:

  1. discs = pieces of disc tissue in front of the canal, joined over all slices: pieces that share half
     their SI extent, or whose heights differ by less than half a usual gap, are one disc. Small ones are
     dropped, and so is a piece much taller than the others (two discs joined on that slice)
  2. going up, the next disc is round(gap / local gap) steps further, so a missed disc leaves a hole and
     does not shift everything above it. A vertebra gets its place from the discs around it
  3. the case now has ONE unknown, the number of the lowest disc:
       end    the lowest disc is number 1, or 2 if a vertebra lies below it (no predicted number is used)
       vote   the start under which most predicted numbers of all slices agree  <- main rule
       best   the start that suits the labels best: judges the order alone, not usable in practice

The closed counting route (removed in 8fd7c13) counted every slice by itself, started from the numbers of
that slice's four lowest structures, and let the slices vote afterwards.

Judged per labelled structure and slice where the arm has the tissue. Posterior arches cannot be placed by
rows, so a structure without pixels in front of the canal keeps the arm's own number.

Rules fixed on 2026-12-30, before any real result. Go on to a training design only if all of them hold:
  audit   on the LABELS of the labelled training cases, start "end": right >= 98% on average and >= 90% in
          every case; >= 95% on average after one inner disc is deleted from the whole case
  valid   main arm, start "vote", in every seed: right on >= 50% of the arm's mistakes, wrong on <= 0.5% of
          what it had right, no case loses more than 10 points, and more is fixed than broken without the
          case that has most mistakes
The geometry constants below are not to be tuned on the valid cases. Test data is never opened.
Writes order.{md,json}.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.data.level_ruler import anterior_mask  # noqa: E402
from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import (FAMILY, MIN_PIXELS, NUMBERED, fmt, hardest, iter_valid_cases,  # noqa: E402
                                     named_level, percent, read_json, scored_arms)

TALL = 1.8            # a piece this many times taller (SI) than the usual one is not one disc
SMALL = 0.2           # a disc below this share of the usual disc volume is not a disc
OVERLAP = 0.5         # pieces that share this much of the shorter SI extent are one disc
SAME = 0.5            # discs whose heights differ by less than this share of the usual gap are fragments of one disc
BELOW = 0.3           # vertebra tissue below the lowest disc, as a share of the usual vertebra: a disc is missing there
STARTS = {"vote": "全部切片投票定起点（主规则）", "end": "最低的椎间盘记为 1（不用任何编号）", "best": "起点取真值最合适的（只看顺序）"}
AUDIT_MEAN, AUDIT_CASE, AUDIT_MISSING = 98.0, 90.0, 95.0
MIN_FIXED, MAX_BROKEN, MAX_LOSS = 50.0, 0.5, 10.0
VERTEBRA, DISC, CANAL = 1, 3, 2       # families
UNNUMBERED = np.array([0, 1, 10, 11])  # one class per family, for the anterior mask


def upright(volume, record):
    """Native volume -> [slice, SI, AP] with row 0 cranial, and the voxel size (slice, SI, AP) in mm."""
    axis = record["slice_axis"]
    planes = np.moveaxis(volume, axis, 0)
    spacing = np.asarray(record["geometry"]["spacing_xyz_mm"][::-1], float)
    return (planes[:, ::-1] if record["undo_vertical_flip"] else planes).astype(np.int64), \
        np.concatenate((spacing[[axis]], np.delete(spacing, axis)))


def weighted_median(values, weights):
    order = np.argsort(values)
    total = np.cumsum(np.asarray(weights, float)[order])
    return float(np.asarray(values)[order][np.searchsorted(total, total[-1] / 2)])


def local_gaps(gaps):
    """The length of one step at every gap, from up to two gaps on each side (without neighbours: the gap itself).

    The nearest gap of a side counts, and the two sides are averaged, because steps shrink from lumbar to
    thoracic. A value much longer than the other one must miss a disc itself and is not used."""
    def short(near, other):
        return other if near > 1.5 * other else near
    out = []
    for i, gap in enumerate(gaps):
        sides = sorted(short(side[0], side[-1]) for side in (gaps[max(0, i - 2):i][::-1], gaps[i + 1:i + 3]) if side)
        out.append(gap if not sides else sides[0] if sides[-1] > 1.5 * sides[0] else float(np.mean(sides)))
    return out


class Chain:
    """Places along the spine. points[k] is the centre (SI, AP, mm) of disc number k + 1 before the start is set."""

    def __init__(self, points, below):
        self.points, self.below = np.asarray(points, float), bool(below)
        lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.along = np.concatenate(([0.0], np.cumsum(lengths)))
        self.gap = float(np.median(lengths))

    def positions(self, pixels):
        """mm along the chain (0 = lowest disc, growing cranially, open at both ends) of [n, 2] points in mm."""
        a, d = self.points[:-1], np.diff(self.points, axis=0)
        length = np.linalg.norm(d, axis=1)
        t = ((pixels[:, None] - a) * d).sum(-1) / length ** 2
        low, high = np.zeros(len(a)), np.ones(len(a))
        low[0], high[-1] = -np.inf, np.inf
        t = np.clip(t, low, high)
        segment = (((a + t[..., None] * d) - pixels[:, None]) ** 2).sum(-1).argmin(1)
        pick = np.arange(len(pixels)), segment
        return self.along[segment] + t[pick] * length[segment]

    def place(self, pixels, family):
        """Number before the start is set: disc k is 1 + its index, vertebra k lies above disc k."""
        s = float(np.median(self.positions(pixels)))
        top = self.along[-1]
        if s < 0:
            steps = s / self.gap
        elif s > top:
            steps = len(self.along) - 1 + (s - top) / self.gap
        else:
            steps = float(np.interp(s, self.along, np.arange(len(self.along))))
        return 1 + int(np.floor(steps) if family == VERTEBRA else np.round(steps))


def build_chain(volume, spacing):
    """(Chain or None, anterior mask) from tissue only: every number is dropped first."""
    family = FAMILY[volume]
    front = anterior_mask(UNNUMBERED[family])
    if front is None:
        return None, None
    disc, pieces = (family == DISC) & front, []
    for plane in disc:
        parts, _ = ndimage.label(plane, structure=np.ones((3, 3), bool))
        for k, box in enumerate(ndimage.find_objects(parts), 1):
            rows, cols = np.nonzero(parts[box] == k)
            if len(rows) >= MIN_PIXELS:
                centre = np.array([rows.mean() + box[0].start, cols.mean() + box[1].start]) * spacing[1:]
                pieces.append([len(rows), centre, box[0].start, box[0].stop])
    if pieces:                                                   # two discs joined on one slice tell nothing
        tall = TALL * weighted_median([p[3] - p[2] for p in pieces], [p[0] for p in pieces])
        pieces = [p for p in pieces if p[3] - p[2] <= tall]
    discs = []
    for size, centre, top, bottom in sorted(pieces, key=lambda p: -p[0]):       # one disc over the slices
        for d in discs:
            if min(bottom, d[3]) - max(top, d[2]) >= OVERLAP * min(bottom - top, d[3] - d[2]):
                d[1] = (d[0] * d[1] + size * centre) / (d[0] + size)
                d[0] += size
                break
        else:
            discs.append([size, centre, top, bottom])            # rows of its largest piece
    if discs:                                                    # weighted: many specks must not set the scale
        usual = weighted_median([d[0] for d in discs], [d[0] for d in discs])
        discs = sorted((d for d in discs if d[0] >= SMALL * usual), key=lambda d: -d[1][0])
    while len(discs) > 2:
        gaps = [float(a[1][0] - b[1][0]) for a, b in zip(discs, discs[1:])]      # height only: halves lie side by side
        i = int(np.argmin(gaps))
        if gaps[i] >= SAME * np.median(gaps):
            break
        (n, p, *_), (m, q, *_) = discs[i], discs.pop(i + 1)
        discs[i] = [n + m, (n * p + m * q) / (n + m), 0, 0]
    if len(discs) < 2:
        return None, front
    centres = [d[1] for d in discs]
    gaps = [float(np.linalg.norm(b - a)) for a, b in zip(centres, centres[1:])]
    points = [centres[0]]
    for a, b, gap, usual in zip(centres, centres[1:], gaps, local_gaps(gaps)):
        steps = max(1, int(np.round(gap / usual)))
        points += [a + (b - a) * k / steps for k in range(1, steps + 1)]
    chain = Chain(points, False)
    # Vertebra tissue in front of the canal, counted per place in the chain.
    _, rows, cols = np.nonzero((family == VERTEBRA) & front)
    if len(rows):
        s = chain.positions(np.stack((rows, cols), 1)[::7] * spacing[1:])
        inner = np.histogram(s, chain.along)[0]
        chain.below = bool((s < 0).sum() >= BELOW * np.median(inner)) and inner.any()
    return chain, front


def regions(volume, mask):
    """(slice, class, SI rows, AP columns) of every class with at least MIN_PIXELS pixels inside the mask."""
    for i, plane in enumerate(volume):
        rows, cols = np.nonzero(NUMBERED[plane] & mask)
        values = plane[rows, cols]
        for c in np.unique(values):
            own = values == c
            if own.sum() >= MIN_PIXELS:
                yield i, int(c), rows[own], cols[own]


def number_of(value):
    return value if value < 10 else value - 10


def voted_start(chain, front, volume, spacing):
    """The start under which most predicted numbers of the whole case agree; a tie goes to the lowest-disc rule."""
    votes = {}
    for _, c, rows, cols in regions(volume, front):
        shift = number_of(c) - chain.place(np.stack((rows, cols), 1) * spacing[1:], FAMILY[c])
        votes[shift] = votes.get(shift, 0) + len(rows)
    first = int(chain.below)
    return max(votes, key=lambda k: (votes[k], -abs(k - first))) if votes else first


def order_items(volume, target, spacing):
    """One row per labelled structure and slice with the right tissue: the arm's number and the counted ones."""
    chain, front = build_chain(volume, spacing)
    items = []
    for i, (pred, gt) in enumerate(zip(volume, target)):
        for c in np.unique(gt[NUMBERED[gt]]):
            c, family = int(c), int(FAMILY[c])
            region = gt == c
            if region.sum() < MIN_PIXELS:
                continue
            own = named_level(np.bincount(pred[region], minlength=20), family)
            if not own:
                continue
            place = None
            if chain is not None:
                rows, cols = np.nonzero(region & front & (FAMILY[pred] == family))
                if len(rows) >= MIN_PIXELS:
                    place = chain.place(np.stack((rows, cols), 1) * spacing[1:], family)
            items.append(dict(slice=i, level=c, own=own, place=place))
    placed = [x for x in items if x["place"] is not None]
    starts = {}
    if placed:
        shifts = [number_of(x["level"]) - x["place"] for x in placed]
        values, counts = np.unique(shifts, return_counts=True)
        starts = {"vote": voted_start(chain, front, volume, spacing), "end": int(chain.below),
                  "best": int(values[counts.argmax()])}
    for x in items:
        for name in STARTS:
            offset = 10 if x["level"] > 10 else 0
            x[name] = x["own"] if x["place"] is None else x["place"] + starts[name] + offset
    return items, starts


def summary(by_case):
    """Pooled over the cases; by_case = {case: items}."""
    items = [x for rows in by_case.values() for x in rows]
    wrong = [x for x in items if x["own"] != x["level"]]
    right = [x for x in items if x["own"] == x["level"]]
    share = lambda rows, key: percent(sum(x[key] == x["level"] for x in rows), len(rows))
    out = {"items": len(items), "wrong": len(wrong), "own": share(items, "own"),
           "unplaced": percent(sum(x["place"] is None for x in items), len(items))}
    for name in STARTS:
        change = {c: share(rows, name) - share(rows, "own") for c, rows in by_case.items() if rows}
        worst = min(sorted(change), key=change.get) if change else None
        broken = sum(x[name] != x["level"] for x in right)
        out[name] = {"correct": share(items, name), "fixed": sum(x[name] == x["level"] for x in wrong), "broken": broken,
                     "fixed_percent": share(wrong, name), "broken_percent": percent(broken, len(right)),
                     "worst_case": worst, "worst_change": change.get(worst)}
    return out


def disc_deleted(labels):
    """The labels without the middle one of their inner discs (background instead)."""
    discs = [c for c in range(11, 20) if (labels == c).any()]
    return np.where(labels == discs[len(discs) // 2], 0, labels) if len(discs) >= 4 else None


def audit_case(labels, spacing):
    """Share of structures counted right on labels, start "end": as they are, and with one disc deleted."""
    out = {}
    for name, volume in (("clean", labels), ("missing", disc_deleted(labels))):
        if volume is None:
            continue
        items = [x for x in order_items(volume, labels, spacing)[0] if x["place"] is not None]
        for key in ("end", "best"):
            out[f"{name}_{key}"] = percent(sum(x[key] == x["level"] for x in items), len(items))
    return out


def run_audit(png, cases):
    import SimpleITK as sitk
    from levelkey.data.volume import geometry, layout_from_reference
    out = {}
    for case in sorted(cases):
        image = sitk.ReadImage(str(png.parent / "mha/train/label" / f"{case}.mha"))
        labels = sitk.GetArrayFromImage(image)
        axis, flip = layout_from_reference(labels, min(labels.shape))
        record = {"slice_axis": axis, "undo_vertical_flip": flip, "geometry": geometry(image)}
        out[case] = audit_case(*upright(labels, record))
        print(f"audit {case}", flush=True)
    return out


def audit_verdict(audit):
    known = lambda key: [row[key] for row in audit.values() if row.get(key) is not None]
    clean, missing = known("clean_end"), known("missing_end")
    if len(clean) < len(audit) or not missing:
        return False
    return bool(np.mean(clean) >= AUDIT_MEAN and min(clean) >= AUDIT_CASE and np.mean(missing) >= AUDIT_MISSING)


def valid_verdict(by_seed, without_hardest):
    """The main arm's pooled rows of every seed, all cases and without the hardest one."""
    rows = [row["vote"] for row in by_seed.values()]
    rest = [row["vote"] for row in without_hardest.values()]
    below = lambda value, limit: value is not None and value <= limit
    return {f"改对至少 {MIN_FIXED:.0f}% 的编号错误": all(r["fixed_percent"] is not None and r["fixed_percent"] >= MIN_FIXED for r in rows),
            f"改错不超过原来正确的 {MAX_BROKEN}%": all(below(r["broken_percent"], MAX_BROKEN) for r in rows),
            f"没有病例下降超过 {MAX_LOSS:.0f} 个百分点": all(r["worst_change"] is not None and r["worst_change"] >= -MAX_LOSS for r in rows),
            "去掉错误最多的病例后，改对仍多于改错": all(r["fixed"] > r["broken"] for r in rest)}


def run(args, studies):
    arms = list(dict.fromkeys([*args.arms, args.main]))
    scored, notes, png = scored_arms(args, studies, arms)
    missing = [str(s) for s in studies if s not in scored[args.main]]
    if missing:
        raise FileNotFoundError(f"No scores of {args.main} for seed {', '.join(missing)}. " + " ".join(notes))
    first = next(iter(studies.values())) / args.group / args.main
    audit = run_audit(png, read_json(first / "split.json")["labeled_cases"])
    items = {arm: {seed: {} for seed in by_seed} for arm, by_seed in scored.items() if by_seed}
    starts, labels = {}, {}
    for case, record, target, predictions in iter_valid_cases(scored, png):
        gt, spacing = upright(target, record)
        labels[case], _ = order_items(gt, gt, spacing)
        for (arm, seed), prediction in predictions.items():
            items[arm][seed][case], starts[f"{arm}:{seed}:{case}"] = order_items(upright(prediction, record)[0], gt, spacing)
    pooled = {arm: {seed: summary(rows) for seed, rows in by_seed.items()} for arm, by_seed in items.items()}
    rest = {}
    for seed, rows in items[args.main].items():
        skip = hardest({c: {"wrong": sum(x["own"] != x["level"] for x in own)} for c, own in rows.items()}, "wrong")
        rest[seed] = {"case": skip, **summary({c: own for c, own in rows.items() if c != skip})}
    checks = {"规则审查（标注训练病例的真值）": audit_verdict(audit), **valid_verdict(pooled[args.main], rest)}
    result = {"checkpoint": args.checkpoint, "group": args.group, "notes": notes, "audit": audit, "labels": summary(labels),
              "arms": pooled, "without_hardest": rest, "starts": starts, "items": items,
              "verdict": {"passed": all(checks.values()), "checks": checks}}
    return result, report(result, args)


def report(result, args):
    lines = [f"# 先排顺序、最后整例编号（{args.group}，{args.checkpoint}.pt，不训练）", "",
             "丢掉预测里的全部编号，只用组织把整例排成一条链，最后给整例定一个起点。每行统计“一个真值结构在一张切片上”，"
             "只算组织判对的。椎管前方没有像素的结构（后弓）保留原编号。", ""]
    lines += [f"- 缺失：{note}" for note in result["notes"]] + ([""] if result["notes"] else [])
    lines += ["## 规则审查：标注训练病例的真值，起点用最低的椎间盘", "",
              "| 病例 | 数对 % | 只看顺序 % | 删掉一个椎间盘后数对 % | 只看顺序 % |", "| --- |" + " ---: |" * 4]
    keys = ("clean_end", "clean_best", "missing_end", "missing_best")
    lines += [f"| {c} | " + " | ".join(fmt(row.get(k), 1) for k in keys) + " |" for c, row in result["audit"].items()]
    mean = lambda key: [row[key] for row in result["audit"].values() if row.get(key) is not None]
    lines.append("| 平均 | " + " | ".join(fmt(float(np.mean(mean(k))) if mean(k) else None, 1) for k in keys) + " |")
    lines += ["", "## 验证集", "", "| 方法 | 种子 | 起点 | 原编号正确 % | 新编号正确 % | 改对 / 原错误 | 改对 % | 改错 | 改错 % | "
              "下降最多的病例 | 变化 | 保留原编号 % |", "| --- | --- | --- |" + " ---: |" * 6 + " --- | ---: | ---: |"]

    def rows(name, seed, row):
        for key, label in STARTS.items():
            v = row[key]
            lines.append(f"| {name} | {seed} | {label} | {fmt(row['own'], 1)} | {fmt(v['correct'], 1)} | {v['fixed']} / {row['wrong']} | "
                         f"{fmt(v['fixed_percent'], 1)} | {v['broken']} | {fmt(v['broken_percent'], 2)} | {v['worst_case'] or '–'} | "
                         f"{fmt(v['worst_change'], 1, True)} | {fmt(row['unplaced'], 1)} |")
    rows("真值", "–", result["labels"])
    for arm, by_seed in result["arms"].items():
        for seed, row in by_seed.items():
            rows(arm, seed, row)
    for seed, row in result["without_hardest"].items():
        rows(f"{args.main} 去掉 {row['case']}", seed, row)
    lines += ["", "## 起点或顺序有问题的病例", "", "“起点差”是所用起点与真值最合适起点相差几节；“顺序正确”用最合适的起点计算。", "",
              "| 方法 | 种子 | 病例 | 投票起点差 | 最低盘起点差 | 顺序正确 % | 原编号正确 % | 投票后正确 % |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, by_seed in result["items"].items():
        for seed, cases in by_seed.items():
            for case, own in cases.items():
                start = result["starts"][f"{arm}:{seed}:{case}"]
                right = {k: percent(sum(x[k] == x["level"] for x in own), len(own)) for k in ("best", "own", "vote")}
                if not start:
                    lines.append(f"| {arm} | {seed} | {case} | 排不出链 | – | – | {fmt(right['own'], 1)} | – |")
                elif start["vote"] != start["best"] or start["end"] != start["best"] or right["best"] < 99:
                    lines.append(f"| {arm} | {seed} | {case} | {start['vote'] - start['best']:+d} | {start['end'] - start['best']:+d} | "
                                 + " | ".join(fmt(right[k], 1) for k in ("best", "own", "vote")) + " |")
    lines += ["", f"## 判定（{args.main}，投票起点，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    lines += ["", "**结论：" + ("可以开始设计“组织加相对位置”的训练。" if result["verdict"]["passed"] else "不进入训练设计。") + "** "
              "真值只用来判断对错，不参与排序和投票。这里只检验编号，不给出 Dice。"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--arms", nargs="*", default=["MT"], help="further arms")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result, lines = run(args, studies_by_seed(parser, args.study))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "order.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "order.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()
