"""Pure parts of the grade table: measure discs on images, match them to a patient's gradings, propose a level.

Used by scripts/build_grade_cache.py (which never opens a hidden label) and, read only, by
tools/audit_grade_level.py. Plan: docs/grade_level_supervision_plan_20261231.md, section 2. Volumes are
[slice, SI, AP] with row 0 cranial. Chain, single-slice measures and regression are those of level_order.py,
level_grades.py and level_grades_robust.py; new here are the slices chosen per disc and the soft proposal.
"""
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from tools.grading_gates import column, number
from tools.level_consistency import FAMILY, MIN_PIXELS, derangement
from tools.level_grades import FINDINGS, FOLDS, MEASURES, PFIRRMANN, SHUFFLES, disc_measures, start_scores
from tools.level_grades_robust import SPLITS, ClippedReader
from tools.level_order import DISC, place_map, voted_start

ALONG, BACK, CROSS, RUN, MIN_SLICES = 25.0, 40.0, 6.0, 5, 2         # mm, mm, mm, slices, slices
OFFSETS = (-2, -1, 0, 1, 2)
COMPONENTS, MIN_COMMON = 8, 2
MEASURE_UNITS = (
    ("height", "mm"), ("length", "mm"), ("height / length", "1"), ("disc mean", "canal p75"), ("disc sd", "canal p75"),
    ("disc p90", "canal p75"), ("disc p10", "canal p75"), ("disc - bodies", "canal p75"), ("strip above - body", "canal p75"),
    ("strip below - body", "canal p75"), ("strip above sd", "canal p75"), ("strip below sd", "canal p75"),
    ("body above", "canal p75"), ("body below", "canal p75"), ("body above - below", "canal p75"),
    ("canal front above - below", "mm"), ("canal front beside - here", "mm"), ("canal width", "mm"),
    ("disc rear - canal front", "mm"))
assert len(MEASURE_UNITS) == MEASURES


# ------------------------------------------------------------------ image ---

def canal_piece(canal, along, back):
    """The largest 8-connected canal piece of one slice inside the disc's window that crosses the disc's height."""
    window = canal & (np.abs(along) <= ALONG) & (back >= 0) & (back <= BACK)
    parts, count = ndimage.label(window, structure=np.ones((3, 3), bool))
    crossing = np.setdiff1d(np.unique(parts[window & (np.abs(along) <= CROSS)]), 0) if count else []
    if not len(crossing):
        return np.zeros_like(canal)
    sizes = np.bincount(parts.ravel())
    return parts == max(crossing.tolist(), key=lambda k: (sizes[k], -k))


def best_run(scores):
    """The first run of RUN neighbouring slices (all if fewer) with the largest summed score."""
    width = min(RUN, len(scores))
    first = int(np.argmax(np.convolve(scores, np.ones(width), "valid")))
    return range(first, first + width)


def measure_disc(image, disc, canal, centre, up, spacing):
    """(MEASURES values, record) of one disc. disc and canal are whole-case masks, up points to the next disc."""
    record = {"slices": [], "scores": [], "available": 0, "missing": [name for name, _ in MEASURE_UNITS], "reason": None}
    empty = np.full(MEASURES, np.nan)
    rows, cols = np.indices(image.shape[1:])
    si, ap = rows * spacing[1] - centre[0], cols * spacing[2] - centre[1]
    along = si * up[0] + ap * up[1]
    near = canal & (np.abs(along) <= ALONG)
    if not disc.any() or not near.any():
        return empty, dict(record, reason="no disc tissue" if not disc.any() else "no canal beside the disc")
    side = np.median(np.nonzero(near)[2]) - np.median(np.nonzero(disc)[2])
    direction = np.array([-up[1], up[0]])
    if side == 0 or direction[1] == 0:
        return empty, dict(record, reason="the side of the canal is undefined")
    direction = direction * np.sign(direction[1] * side)
    back = si * direction[0] + ap * direction[1]
    pieces, scores = [], np.zeros(len(image), int)
    for i in range(len(image)):
        piece = canal_piece(canal[i], along, back)
        pieces.append(piece)
        if disc[i].sum() >= MIN_PIXELS and piece.sum() >= MIN_PIXELS:
            scores[i] = len(np.unique(np.round(along[piece]).astype(int)))      # covered whole millimetres
    record.update(scores=scores.tolist(), available=int((scores > 0).sum()))
    used = [i for i in best_run(scores) if scores[i] > 0]
    found = [(i, disc_measures(image[i].astype(float), disc[i], pieces[i], centre, up, spacing)) for i in used]
    found = [(i, values) for i, values in found if values is not None]
    if not found:
        return empty, dict(record, reason="no slice shows disc and canal")
    stack = np.stack([values for _, values in found])
    enough = np.isfinite(stack).sum(0) >= MIN_SLICES
    out = empty.copy()
    out[enough] = np.nanmedian(stack[:, enough], 0)
    record.update(slices=[i for i, _ in found], missing=[n for (n, _), ok in zip(MEASURE_UNITS, enough) if not ok],
                  reason=None if enough.any() else f"fewer than {MIN_SLICES} usable slices")
    return out, record


def measure_case(image, label, spacing):
    """Everything the matching needs from one case; the predicted numbers enter `start` and `votes` only.

    {places, start, votes {start: (n + 1) / (N + 1)}, measures [disc, 2 * MEASURES], discs [record]}, or
    {places, start: None, reason}."""
    label = label.astype(np.int64)
    places, chain, tables = place_map(label, spacing)
    if chain is None:
        return {"places": places, "start": None, "reason": "no chain of at least two discs in front of a canal"}
    if not np.isfinite(chain.points).all() or not tables:
        return {"places": places, "start": None, "reason": "degenerate chain"}
    disc, canal, count = FAMILY[label] == DISC, label == 10, len(chain.points)
    values, records = [], []
    for k, centre in enumerate(chain.points):
        up = chain.points[min(k + 1, count - 1)] - chain.points[max(k - 1, 0)]
        length = np.linalg.norm(up)
        if length == 0:
            values.append(np.full(MEASURES, np.nan))
            records.append({"slices": [], "scores": [], "available": 0, "missing": [n for n, _ in MEASURE_UNITS],
                            "reason": "neighbouring disc centres coincide"})
            continue
        row, record = measure_disc(image, disc & (places == k + 1), canal, centre, up / length, spacing)
        values.append(row)
        records.append(record)
    out = np.stack(values)
    seen, usual = np.isfinite(out).any(0), np.zeros(MEASURES)
    usual[seen] = np.nanmedian(out[:, seen], 0)
    start, total = voted_start(chain, tables), sum(int(row.sum()) for row in tables.values())
    agree = {s: sum(int(row[p + s]) for (_, p), row in tables.items() if 1 <= p + s <= 9) for s in range(start - 1, start + 2)}
    return {"places": places, "start": start, "votes": {s: (n + 1) / (total + 1) for s, n in agree.items()},
            "measures": np.hstack((out, out - usual)), "discs": records, "reason": None}


def unusual_measures(measured, limit=3.0, most=50):
    """Measures far from the middle of all discs (robust deviations). A record only; the reader clips by itself."""
    rows = [(c, k + 1, row[:MEASURES]) for c, x in measured.items() for k, row in enumerate(x)]
    if not rows:
        return {"count": 0, "largest": []}
    values = np.stack([r for *_, r in rows])
    seen = np.isfinite(values).any(0)
    middle, spread = np.zeros(MEASURES), np.ones(MEASURES)
    middle[seen] = np.nanmedian(values[:, seen], 0)
    spread[seen] = np.maximum(1.4826 * np.nanmedian(np.abs(values[:, seen] - middle[seen]), 0), 1e-9)
    far = np.nan_to_num(np.abs(values - middle) / spread)
    found = sorted(((float(far[i, j]), rows[i][0], rows[i][1], MEASURE_UNITS[j][0], float(values[i, j]))
                    for i, j in np.argwhere(far > limit)), reverse=True)
    return {"count": len(found), "largest": [dict(zip(("deviations", "case", "disc_place", "measure", "value"), f)) for f in found[:most]]}


# --------------------------------------------------------------- gradings ---

def graded_rows(path, patients):
    """({case: {level 1..9: 8 values}}, audit). Complete, valid rows only; nothing is filled in or repaired."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    header = list(rows[0]) if rows else []
    patient, disc = column(header, "patient"), column(header, "ivd")
    missing = [c for c in FINDINGS if c not in header]
    if not rows or patient is None or disc is None or missing:
        raise ValueError(f"{path}: needs Patient, IVD label and the eight gradings; missing {missing}")
    if len(set(patients.values())) != len(patients):
        raise ValueError("Two training cases share a patient")
    cases, dropped, found = {p: c for c, p in patients.items()}, Counter(), {}
    for row in rows:
        pid, raw = number(row[patient]), number(row[disc])
        if pid is None or raw is None or raw != int(raw):
            dropped["unreadable patient or level"] += 1
            continue
        case = cases.get(str(int(pid)))
        if case is None:
            continue
        level = int(raw) - 200 if raw > 200 else int(raw)
        if not 1 <= level <= 9:
            dropped["level outside 1..9"] += 1
            continue
        values = [number(row[c]) for c in FINDINGS]
        problem = None
        if any(v is None or not np.isfinite(v) for v in values):
            problem = "incomplete"
        elif any(v not in ((1, 2, 3, 4, 5) if j == PFIRRMANN else (0, 1, 2, 3) if j == 0 else (0, 1)) for j, v in enumerate(values)):
            problem = "value outside its scale"
        found.setdefault((case, level), []).append((problem, None if problem else (float(values[0] > 0), *values[1:])))
    out, details = {case: {} for case in patients}, []
    for (case, level), entries in sorted(found.items()):
        problems = {p for p, _ in entries if p}
        reason = "conflicting duplicate rows" if len(set(entries)) > 1 else next(iter(problems), None)
        if reason:
            dropped[reason] += 1
            details.append({"case": case, "level": level, "reason": reason})
        else:
            out[case][level] = np.array(entries[0][1], float)
    return out, {"rows": len(rows), "used": sum(map(len, out.values())), "dropped": dict(dropped), "dropped_rows": details,
                 "cases_without_rows": sorted(c for c, rows in out.items() if not rows)}


ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V"}
TEMPLATE_VERSION = "grade-text-1"


def _sentences(names, present):
    listed = lambda words, joint: words[0] if len(words) == 1 else f"{words[0]} {joint} {words[1]}"
    yes, no = [n for n, p in zip(names, present) if p], [n for n, p in zip(names, present) if not p]
    out = []
    if yes:
        words = listed(yes, "and")
        singular = len(yes) == 1 and not yes[0].endswith("changes")
        out.append(f"{words[0].upper()}{words[1:]} {'is' if singular else 'are'} present.")
    if no:
        out.append(f"No {listed(no, 'or')}.")
    return out


def medical_text(row):
    """One English sentence set per graded disc. No patient, level, order or slice is named."""
    modic, upper, lower, slip, hernia, narrow, bulge, grade = (int(v) for v in row)
    plates = (["Upper and lower endplate changes are present."] if upper and lower else
              ["No upper or lower endplate changes."] if not upper and not lower else
              ["Upper endplate changes are present.", "No lower endplate changes."] if upper else
              ["Lower endplate changes are present.", "No upper endplate changes."])
    return " ".join([f"Pfirrmann grade {ROMAN[grade]}.", *_sentences(("Modic changes", "spondylolisthesis"), (modic, slip)),
                     *_sentences(("disc space narrowing", "bulging"), (narrow, bulge)),
                     "Disc herniation is present." if hernia else "No disc herniation.", *plates])


def neutral_text(row):
    """The same facts in the same order with codes instead of medical words."""
    modic, upper, lower, slip, hernia, narrow, bulge, grade = (int(v) for v in row)
    return " ".join(f"Item {name} value {value}." for name, value in zip("ABCDEFGH", (grade, modic, slip, narrow, bulge, hernia, upper, lower)))


# --------------------------------------------------------------- matching ---

class Projection:
    """PCA to COMPONENTS numbers, fitted on the training discs of one fold. Missing rank is filled with zeros,
    which the reader drops as constant columns."""

    def __init__(self, y):
        self.mean = y.mean(0)
        _, s, axes = np.linalg.svd(y - self.mean, full_matrices=False)
        self.rank = int((s > max(y.shape) * np.finfo(y.dtype).eps * (s[0] if len(s) else 0)).sum())
        keep = min(self.rank, COMPONENTS)
        self.axes = np.zeros((COMPONENTS, y.shape[1]))
        self.axes[:keep] = axes[:keep]
        total = float((s ** 2).sum())
        self.explained = float((s[:keep] ** 2).sum()) / total if total else 0.0

    def __call__(self, y):
        return (y - self.mean) @ self.axes.T


def cross_scores(measures, starts, tables, project=False):
    """Scores of every case from readers fitted on other cases: SPLITS fixed splits into FOLDS folds by case.

    measures {case: [disc, 2 * MEASURES]}, starts {case: voted start}, tables {case: {level: vector}}. Returns
    arrays over (split, [draw,] case, OFFSETS): own, usual, other, levels (controls as in level_grades_robust.py)
    and mismatch (the gradings of another case of the same held-out fold, for the shuffled training arms)."""
    cases = sorted(c for c in measures if tables.get(c))
    rng = np.random.default_rng(0)
    donors = [derangement(cases, rng) for _ in range(SHUFFLES)] if len(cases) > 1 else []
    orders = [{c: rng.permutation(sorted(tables[c])).tolist() for c in cases} for _ in range(SHUFFLES)]
    shape = (len(cases), len(OFFSETS))
    out = {"own": np.zeros((SPLITS, *shape)), "usual": np.zeros((SPLITS, *shape)), "mismatch": np.zeros((SPLITS, *shape)),
           "other": np.zeros((SPLITS, SHUFFLES, *shape)), "levels": np.zeros((SPLITS, SHUFFLES, *shape))}
    folds, partners, fits, place = [], [], [], {c: i for i, c in enumerate(cases)}
    if len(cases) < 2 * FOLDS:
        raise ValueError(f"Only {len(cases)} cases have measured discs and gradings; {2 * FOLDS} are needed")
    for split in range(SPLITS):
        fold = {c: i % FOLDS for i, c in enumerate(np.random.default_rng(split).permutation(cases).tolist())}
        folds.append(fold)
        partner = {}
        for f in range(FOLDS):
            partner.update(derangement([c for c in cases if fold[c] == f], np.random.default_rng([split, f, 20261231])))
        partners.append(partner)
        for f in range(FOLDS):
            train = [(c, k, k + 1 + starts[c]) for c in cases if fold[c] != f for k in range(len(measures[c]))]
            train = [(c, k, n) for c, k, n in train if n in tables[c] and np.isfinite(measures[c][k]).any()]
            if len(train) < 2:
                raise ValueError("Too few graded and measured discs to fit a reader")
            y, numbers = np.stack([tables[c][n] for c, _, n in train]), np.array([n for *_, n in train])
            fit = {"split": split, "fold": f, "discs": len(train)}
            view = lambda rows: rows
            if project:
                view = Projection(y)
                fit.update(rank=view.rank, explained=view.explained)
            y = view(y)
            reader = ClippedReader(np.stack([measures[c][k] for c, k, _ in train]), y)
            fits.append(fit)
            common = {n: np.nanmean(y[numbers == n], 0) for n in np.unique(numbers).tolist()}
            for case in (c for c in cases if fold[c] == f):
                row, levels = place[case], sorted(tables[case])
                own = dict(zip(levels, view(np.stack([tables[case][n] for n in levels]))))
                seen = {}                                       # donors are projected once per fold

                def text(name):
                    if name not in seen:
                        names = sorted(tables[name])
                        seen[name] = dict(zip(names, view(np.stack([tables[name][n] for n in names]))))
                    return seen[name]
                variants = [(("own",), own), (("usual",), {n: common[n] for n in levels if n in common}),
                            (("mismatch",), text(partner[case])),
                            *((("other", i), text(d[case])) for i, d in enumerate(donors)),
                            *((("levels", i), dict(zip(levels, (own[n] for n in o[case])))) for i, o in enumerate(orders))]
                stacked = np.stack([v[n] for _, v in variants for n in sorted(v)])
                scores, first = reader.scores(measures[case], stacked), 0
                for key, v in variants:
                    names = sorted(v)
                    summed = start_scores(scores[:, first:first + len(names)], names, starts[case])
                    first += len(names)
                    out[key[0]][(split, *key[1:], row)] = [summed[starts[case] + d] for d in OFFSETS]
    return {"cases": cases, "scores": out, "folds": folds, "partners": partners, "fits": fits}


def propose(start, votes, scores, measured, levels):
    """The soft proposal of one case. scores [split, OFFSETS]; measured [disc] bool; levels: one set per split."""
    prior = np.array([np.log(votes[start + d]) for d in (-1, 0, 1)])
    joint = prior + scores[:, [OFFSETS.index(d) for d in (-1, 0, 1)]]
    mean = joint.mean(0)
    only = lambda row: int(row.argmax()) - 1 if (row == row.max()).sum() == 1 else None
    best, picks = only(mean), [only(row) for row in joint]
    known = np.flatnonzero(measured) + 1
    out = {"start": start, "joint": mean.tolist(), "picks": picks, "offset": best or 0, "support": None, "alpha": 0.0, "discs": [],
           "matched": {str(start + d): float(np.mean([sum(int(p) + start + d in s for p in known) for s in levels])) for d in (-1, 0, 1)}}
    if not best:
        return dict(out, reason="tie" if best is None else "voted start kept")
    out["support"] = picks.count(best) / len(picks)
    # Own gradings: the same discs in every split. A mismatched table changes with the split: half must agree.
    both = np.mean([[int(p) + start in s and int(p) + start + best in s for p in known] for s in levels], 0) if len(known) else []
    out["discs"] = [int(p) for p, share in zip(known, both) if share >= .5]
    if len(out["discs"]) < MIN_COMMON:
        return dict(out, reason="fewer than two discs comparable at both starts")
    if out["support"] <= .5:
        return dict(out, reason="splits do not support it")
    return dict(out, alpha=out["support"] - .5, reason=None)


def proposal_maps(label, places, proposal):
    """(base, alt, alpha) [slice, SI, AP] of one case; zero wherever nothing is proposed.

    Only places with a disc graded and measured at both starts (the disc and the body above it), and only
    pixels whose predicted class is the voted one: a change by the vote alone is not credited to the gradings."""
    base, alt, alpha = (np.zeros(label.shape, t) for t in (np.uint8, np.uint8, np.float32))
    if proposal["alpha"] > 0:
        numbers = places + proposal["start"]
        moved = numbers + proposal["offset"]
        ten = 10 * (FAMILY[label] == DISC)
        use = (np.isin(places, proposal["discs"]) & np.isin(FAMILY[label], (1, 3)) & (label == numbers + ten)
               & (numbers >= 1) & (numbers <= 9) & (moved >= 1) & (moved <= 9))
        base[use], alt[use], alpha[use] = label[use], (moved + ten)[use], proposal["alpha"]
    return base, alt, alpha
