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

Two controls number the same structures of the whole case in other ways (added on 2026-12-30, before any
real result; the rule above and its thresholds did not change):
       each   every structure takes the number most of its own pixels over all slices carry. This makes a
              structure agree across slices but may give two structures one number
       joint  the best numbering of the whole chain at once: numbers rise strictly from disc to disc, so none
              repeats; agreeing pixels count as in "vote", in units of an average structure; a step that differs
              from the geometric one costs SKIP units per number. SKIP -> infinity is "vote"
The joint rule is sequence decoding (Meng 2110.12177, VERIDAH 2601.14066), a control and not a novelty.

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
  joint   replaces "vote" as the numbering rule only if it meets the four valid rules itself and, in every
          seed, its fixed minus broken is above that of "vote" and not below that of "each", and it shifts no
          more cases than "each". If "vote" passes and joint does not beat it, the simpler rule stays
  MT      gets the same treatment. The arm still matters after numbering only if main arm + rule is right more
          often than MT + the same rule in every seed (reported for "vote" and "joint")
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
NO_PLACE = -99
SKIP = 1.0            # joint rule: price of one number more or less than the geometric step
SHIFTED = 3           # a case is shifted if this many structures are off by the same number
WHOLE = 0.8           # a piece with this share of its pixels in one place belongs there as a whole
CONTROLS = {"each": "对照：每个结构各自投票", "joint": "对照：整例联合分配，不许重号"}
STARTS = {"vote": "全部切片投票定起点（主规则）", "end": "最低的椎间盘记为 1（不用任何编号）", "best": "起点取真值最合适的（只看顺序）"}
RULES = {**STARTS, **CONTROLS}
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

    def __init__(self, points, below, steps=None):
        self.points, self.below = np.asarray(points, float), bool(below)
        self.steps = list(steps or [1] * (len(self.points) - 1))        # places between the discs really found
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

    def places(self, s, family):
        """Numbers before the start is set: disc k is 1 + its index, vertebra k lies above disc k."""
        s, top = np.asarray(s, float), self.along[-1]
        steps = np.interp(s, self.along, np.arange(len(self.along)))
        steps = np.where(s < 0, s / self.gap, np.where(s > top, len(self.along) - 1 + (s - top) / self.gap, steps))
        return 1 + (np.floor(steps) if family == VERTEBRA else np.round(steps)).astype(int)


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
    points, counted = [centres[0]], []
    for a, b, gap, usual in zip(centres, centres[1:], gaps, local_gaps(gaps)):
        steps = max(1, int(np.round(gap / usual)))
        counted.append(steps)
        points += [a + (b - a) * k / steps for k in range(1, steps + 1)]
    chain = Chain(points, False, counted)
    # Vertebra tissue in front of the canal, counted per place in the chain.
    _, rows, cols = np.nonzero((family == VERTEBRA) & front)
    if len(rows):
        s = chain.positions(np.stack((rows, cols), 1)[::7] * spacing[1:])
        inner = np.histogram(s, chain.along)[0]
        chain.below = bool((s < 0).sum() >= BELOW * np.median(inner)) and inner.any()
    return chain, front


def number_of(value):
    return value if value < 10 else value - 10


class Evidence:
    """Every numbered pixel in front of the canal, over all slices: mm along the chain and predicted number."""

    def __init__(self, chain, front, volume, spacing):
        self.chain, self.s, self.number = chain, {}, {}
        family = FAMILY[volume]
        for tissue in (VERTEBRA, DISC):
            i, rows, cols = np.nonzero((family == tissue) & front)
            # Neighbouring pixels say the same: two of three are left out in each direction.
            keep = (rows % 3 == 0) & (cols % 3 == 0)
            i, rows, cols = i[keep], rows[keep], cols[keep]
            self.s[tissue] = chain.positions(np.stack((rows, cols), 1) * spacing[1:]) if len(rows) else np.zeros(0)
            values = volume[i, rows, cols]
            self.number[tissue] = values - (values > 10) * 10

    def tables(self):
        """{(tissue, place): pixels per number 0..9} of the places that hold a real structure."""
        out = {}
        for tissue, s in self.s.items():
            places = self.chain.places(s, tissue)
            sizes = {int(p): int((places == p).sum()) for p in np.unique(places)}
            usual = weighted_median(list(sizes.values()), list(sizes.values())) if sizes else 0
            for p, size in sizes.items():
                if size >= SMALL * usual:
                    out[tissue, p] = np.bincount(self.number[tissue][places == p], minlength=10)
        return out


def voted_start(chain, tables):
    """The start under which most predicted numbers of the whole case agree; a tie goes to the lowest-disc rule."""
    first = int(chain.below)
    votes = {k: sum(int(row[p + k]) for (_, p), row in tables.items() if 1 <= p + k <= 9) for k in range(-9, 10)}
    return max(votes, key=lambda k: (votes[k], -abs(k - first)))


def voted_each(tables):
    """{(tissue, place): number most of its pixels carry}."""
    return {key: int(row.argmax()) for key, row in tables.items()}


class Joint:
    """Best strictly rising numbers of the discs found, see the module docstring."""

    def __init__(self, evidence, tables):
        chain = self.chain = evidence.chain
        self.index = np.concatenate(([0], np.cumsum(chain.steps)))              # discs found among the chain's points
        unit = sum(int(row.sum()) for row in tables.values()) / max(len(tables), 1)
        agree = lambda row, n: float(row[n]) / unit if row is not None and 1 <= n <= 9 else 0.0
        numbers, last = range(-3, 14), len(self.index) - 1
        disc = lambda i, n: agree(tables.get((DISC, int(self.index[i]) + 1)), n)
        ends = [(p - 1, row) for (t, p), row in tables.items() if t == VERTEBRA and p < 1], \
            [(p - int(self.index[-1]) - 1, row) for (t, p), row in tables.items() if t == VERTEBRA and p > self.index[-1]]
        end = lambda side, n: sum(agree(row, n + k) for k, row in ends[side])
        best = {n: disc(0, n) + end(0, n) - 1e-6 * abs(n - 1 - chain.below) for n in numbers}
        back = []
        for i, geometric in enumerate(chain.steps):
            low, high = chain.along[self.index[i]], chain.along[self.index[i + 1]]
            inside = (evidence.s[VERTEBRA] >= low) & (evidence.s[VERTEBRA] < high)
            t, own = (evidence.s[VERTEBRA][inside] - low) / (high - low), evidence.number[VERTEBRA][inside]
            step_score = {}
            for step in range(1, geometric + 3):                                # vertebrae between two discs found
                part = np.minimum((t * step).astype(int), step - 1)
                rows = [np.bincount(own[part == k], minlength=10) for k in range(step)]
                step_score[step] = lambda n, rows=rows, step=step: \
                    sum(agree(row, n + k) for k, row in enumerate(rows)) - SKIP * abs(step - geometric)
            score, source = {}, {}
            for n in numbers:
                options = [(best[n - step] + value(n - step), -abs(step - geometric), step)
                           for step, value in step_score.items() if n - step in best]
                if options:
                    top = max(options)
                    score[n], source[n] = top[0] + disc(i + 1, n) + (end(1, n) if i + 1 == last else 0), top[2]
            best = score
            back.append(source)
        n = max(best, key=lambda k: best[k])
        found = [n]
        for source in reversed(back):
            n -= source[n]
            found.append(n)
        self.numbers = found[::-1]

    def number(self, s, family):
        chain, along = self.chain, self.chain.along[self.index]
        if s < 0:
            steps = self.numbers[0] + s / chain.gap
        elif s > along[-1]:
            steps = self.numbers[-1] + (s - along[-1]) / chain.gap
        else:
            steps = float(np.interp(s, along, self.numbers))
        return int(np.floor(steps + 1e-9) if family == VERTEBRA else np.round(steps))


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
            item = dict(slice=i, level=c, own=own, place=None)
            if chain is not None:
                rows, cols = np.nonzero(region & front & (FAMILY[pred] == family))
                if len(rows) >= MIN_PIXELS:
                    item["s"] = float(np.median(chain.positions(np.stack((rows, cols), 1) * spacing[1:])))
                    item["place"] = int(chain.places(item["s"], family))
            items.append(item)
    placed = [x for x in items if x["place"] is not None]
    if not placed:
        return [dict(x, **{name: x["own"] for name in RULES}) for x in items], {}
    evidence = Evidence(chain, front, volume, spacing)
    tables = evidence.tables()
    shifts = [number_of(x["level"]) - x["place"] for x in placed]
    values, counts = np.unique(shifts, return_counts=True)
    starts = {"vote": voted_start(chain, tables), "end": int(chain.below), "best": int(values[counts.argmax()])}
    each, joint = voted_each(tables), Joint(evidence, tables)
    for x in items:
        family, offset = int(FAMILY[x["level"]]), 10 if x["level"] > 10 else 0
        for name in RULES:
            if x["place"] is None:
                x[name] = x["own"]
            elif name in starts:
                x[name] = x["place"] + starts[name] + offset
            elif name == "joint":
                x[name] = joint.number(x["s"], family) + offset
            else:
                x[name] = each[family, x["place"]] + offset if (family, x["place"]) in each else x["own"]
    return items, starts


def place_map(volume, spacing):
    """(place of every numbered pixel in front of the canal, NO_PLACE elsewhere; chain or None; evidence tables).

    A piece of tissue on one slice goes to one place, unless it spans several (a disc between two bodies was
    missed); then each pixel gets its own."""
    out = np.full(volume.shape, NO_PLACE, np.int64)
    chain, front = build_chain(volume, spacing)
    if chain is None:
        return out, None, {}
    for tissue in (VERTEBRA, DISC):
        region = (FAMILY[volume] == tissue) & front
        if not region.any():
            continue
        planes, rows, cols = np.nonzero(region)
        places = chain.places(chain.positions(np.stack((rows, cols), 1) * spacing[1:]), tissue)
        flat = np.zeros((3, 3, 3), bool)
        flat[1] = True                                                          # pieces within one slice
        piece = ndimage.label(region, structure=flat)[0][planes, rows, cols]
        order = np.argsort(piece, kind="stable")
        for own in np.split(order, np.flatnonzero(np.diff(piece[order])) + 1):
            values, counts = np.unique(places[own], return_counts=True)
            if counts.max() >= WHOLE * len(own):
                places[own] = values[counts.argmax()]
        out[region] = places
    return out, chain, Evidence(chain, front, volume, spacing).tables()


def with_numbers(volume, places, numbers):
    """The volume with these numbers where a pixel has a place. Tissue never changes; a number outside 1..9 keeps
    the predicted class, and so do pixels without a place (behind the canal line, or no chain)."""
    known = (places != NO_PLACE) & (numbers >= 1) & (numbers <= 9)
    return np.where(known, numbers + 10 * (FAMILY[volume] == DISC), volume)


def each_numbers(volume, places, tables):
    """Per pixel, the majority number of its own structure (0 without evidence)."""
    out = np.zeros(volume.shape, np.int64)
    for (tissue, place), number in voted_each(tables).items():
        out[(places == place) & (FAMILY[volume] == tissue)] = number
    return out


def three_levels(by_case, key):
    """The three kinds of consistency for one numbering: over slices, no repeats, no common shift."""
    mixed, repeated, shifted, wrong = [], [], [], []
    for case, items in by_case.items():
        numbers = {}
        for x in items:
            numbers.setdefault(x["level"], []).append(x[key])
        several = [v for v in numbers.values() if len(v) >= 2]
        if several:
            mixed.append(100 * float(np.mean([len(set(v)) > 1 for v in several])))
        if items:
            wrong.append(100 * float(np.mean([x[key] != x["level"] for x in items])))
        main = {c: max(sorted(set(v)), key=v.count) for c, v in numbers.items()}
        if len(set(main.values())) < len(main):
            repeated.append(case)
        moves = [n - c for c, n in main.items() if n != c]
        if moves and max(moves.count(m) for m in moves) >= SHIFTED:
            shifted.append(case)
    mean = lambda values: float(np.mean(values)) if values else None
    return {"mixed": mean(mixed), "wrong": mean(wrong), "repeated": repeated, "shifted": shifted}


def summary(by_case):
    """Pooled over the cases; by_case = {case: items}."""
    items = [x for rows in by_case.values() for x in rows]
    wrong = [x for x in items if x["own"] != x["level"]]
    right = [x for x in items if x["own"] == x["level"]]
    share = lambda rows, key: percent(sum(x[key] == x["level"] for x in rows), len(rows))
    out = {"items": len(items), "wrong": len(wrong), "own": share(items, "own"),
           "unplaced": percent(sum(x["place"] is None for x in items), len(items))}
    for name in RULES:
        change = {c: share(rows, name) - share(rows, "own") for c, rows in by_case.items() if rows}
        worst = min(sorted(change), key=change.get) if change else None
        broken = sum(x[name] != x["level"] for x in right)
        out[name] = {"correct": share(items, name), "fixed": sum(x[name] == x["level"] for x in wrong), "broken": broken,
                     "fixed_percent": share(wrong, name), "broken_percent": percent(broken, len(right)),
                     "worst_case": worst, "worst_change": change.get(worst)}
    out["levels"] = {key: three_levels(by_case, key) for key in ("own", *RULES)}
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


def valid_verdict(by_seed, without_hardest, rule="vote"):
    """The main arm's pooled rows of every seed, all cases and without the hardest one."""
    rows = [row[rule] for row in by_seed.values()]
    rest = [row[rule] for row in without_hardest.values()]
    below = lambda value, limit: value is not None and value <= limit
    return {f"改对至少 {MIN_FIXED:.0f}% 的编号错误": all(r["fixed_percent"] is not None and r["fixed_percent"] >= MIN_FIXED for r in rows),
            f"改错不超过原来正确的 {MAX_BROKEN}%": all(below(r["broken_percent"], MAX_BROKEN) for r in rows),
            f"没有病例下降超过 {MAX_LOSS:.0f} 个百分点": all(r["worst_change"] is not None and r["worst_change"] >= -MAX_LOSS for r in rows),
            "去掉错误最多的病例后，改对仍多于改错": all(r["fixed"] > r["broken"] for r in rest)}


def joint_verdict(by_seed, without_hardest):
    """Should the joint rule replace the single start?"""
    net = lambda row, rule: row[rule]["fixed"] - row[rule]["broken"]
    rows = by_seed.values()
    return {**valid_verdict(by_seed, without_hardest, "joint"),
            "净改对多于单一起点": all(net(r, "joint") > net(r, "vote") for r in rows),
            "净改对不少于每个结构各自投票": all(net(r, "joint") >= net(r, "each") for r in rows),
            "整体偏移的病例不多于每个结构各自投票": all(len(r["levels"]["joint"]["shifted"]) <= len(r["levels"]["each"]["shifted"])
                                       for r in rows)}


def arm_verdict(main, other):
    """{rule: main arm + rule right more often than the other arm + the same rule in every common seed}."""
    seeds = sorted(set(main) & set(other))
    return {rule: {s: main[s][rule]["correct"] - other[s][rule]["correct"] for s in seeds
                   if None not in (main[s][rule]["correct"], other[s][rule]["correct"])} for rule in ("vote", "joint")}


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
    checks = joint_verdict(pooled[args.main], rest)
    result["joint"] = {"passed": all(checks.values()), "checks": checks}
    result["against"] = {arm: arm_verdict(pooled[args.main], rows) for arm, rows in pooled.items() if arm != args.main}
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
    lines += ["", "## 验证集", "", "| 方法 | 种子 | 编号方式 | 原编号正确 % | 新编号正确 % | 改对 / 原错误 | 改对 % | 改错 | 改错 % | "
              "下降最多的病例 | 变化 | 保留原编号 % |", "| --- | --- | --- |" + " ---: |" * 6 + " --- | ---: | ---: |"]

    def rows(name, seed, row):
        for key, label in RULES.items():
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
    lines += ["", "## 三个层次的一致性", "",
              "“混号”是同一真值结构在不同切片上编号不同，“错号”按结构 × 切片计，两者都先算每例再平均。“重号”是同一例有两个真值结构"
              f"的多数编号相同。“整体偏移”是同一例至少 {SHIFTED} 个结构偏了同样的节数。", "",
              "| 方法 | 种子 | 编号方式 | 混号 % | 错号 % | 重号病例 | 整体偏移病例 |", "| --- | --- | --- | ---: | ---: | --- | --- |"]
    listed = lambda cases: f"{len(cases)}" + (f"（{'、'.join(c.removeprefix('SPIDER_') for c in cases)}）" if cases else "")
    for arm, by_seed in result["arms"].items():
        for seed, row in by_seed.items():
            for key, label in {"own": "原编号", **RULES}.items():
                v = row["levels"][key]
                lines.append(f"| {arm} | {seed} | {label} | {fmt(v['mixed'])} | {fmt(v['wrong'])} | {listed(v['repeated'])} | "
                             f"{listed(v['shifted'])} |")
    lines += ["", "## 起点或顺序有问题的病例", "", "“起点差”是所用起点与真值最合适起点相差几节；“顺序正确”用最合适的起点计算。", "",
              "| 方法 | 种子 | 病例 | 投票起点差 | 最低盘起点差 | 顺序正确 % | 原编号正确 % | 投票后正确 % | 联合分配后正确 % |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, by_seed in result["items"].items():
        for seed, cases in by_seed.items():
            for case, own in cases.items():
                start = result["starts"][f"{arm}:{seed}:{case}"]
                right = {k: percent(sum(x[k] == x["level"] for x in own), len(own)) for k in ("best", "own", "vote", "joint")}
                if not start:
                    lines.append(f"| {arm} | {seed} | {case} | 排不出链 | – | – | {fmt(right['own'], 1)} | – | – |")
                elif start["vote"] != start["best"] or start["end"] != start["best"] or right["best"] < 99:
                    lines.append(f"| {arm} | {seed} | {case} | {start['vote'] - start['best']:+d} | {start['end'] - start['best']:+d} | "
                                 + " | ".join(fmt(right[k], 1) for k in ("best", "own", "vote", "joint")) + " |")
    lines += ["", f"## 判定（{args.main}，投票起点，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    lines += ["", "**结论：" + ("整例编号规则通过。" if result["verdict"]["passed"] else "整例编号规则未通过。") + "** "
              "主规则的起点由模型原来的编号投票得到，所以通过不等于可以不学编号；不用编号的结果看“最低的椎间盘记为 1”。"
              "真值只用来判断对错，不参与排序和投票。这里只检验编号，不给出 Dice。"]
    lines += ["", f"## 联合分配能否代替单一起点（{args.main}，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["joint"]["checks"].items()]
    lines += ["", "**结论：" + ("编号改用整例联合分配。" if result["joint"]["passed"] else "不改用整例联合分配。") + "**"]
    if result["against"]:
        lines += ["", f"## 编号之后 {args.main} 是否仍好于对照", "", "| 对照 | 编号方式 | 编号正确率之差（百分点） | 每个种子都更高 |",
                  "| --- | --- | --- | --- |"]
        for arm, rules in result["against"].items():
            for rule, by_seed in rules.items():
                lines.append(f"| {arm} | {RULES[rule]} | " + "，".join(f"{s}: {v:+.2f}" for s, v in by_seed.items()) +
                             f" | {'是' if by_seed and all(v > 0 for v in by_seed.values()) else '否'} |")
        lines += ["", "两种方法判对组织的结构不完全相同，所以这里是各自范围内的正确率。"]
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
