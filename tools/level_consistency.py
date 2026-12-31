"""Does a case get one level number per structure on all its slices, and would a level list help? No training.

    python tools/level_consistency.py slices --study 43=<study43> --study 44=<study44> --output-dir <out>
    python tools/level_consistency.py list   --study 43=<study43> --study 44=<study44> --output-dir <out> --device cuda:0

    python tools/level_consistency.py evidence --study 43=<study43> --study 44=<study44> --output-dir <out>

Rules and thresholds below were fixed on 2026-12-30, before any real result of the command they belong to.

slices (CPU; reads the volumes saved by scripts/score.py and the valid labels)
    For every pair of neighbouring slices, at every pixel that carries the same vertebra or disc in the
    labels of both slices and that the arm gives the right tissue on both:
        right         both slices have the true level
        same wrong    both slices have one and the same wrong level
        different     the two slices have different levels             <- main number, lower is better
    "Neighbour disagreement" needs no labels: same tissue predicted on both slices, other level. It is not
    zero in the labels either (oblique posterior elements), so the labels' own value is printed beside it.
    "Mixed structures": labelled vertebrae / discs whose majority level changes between slices. A slice
    counts with at least 20 native pixels of right tissue, a structure with at least two such slices.
    Values are per case, averaged over the seeds, then over the cases.
    Support for the claim "LevelKey makes a case consistent", main arm - MT:
        different: 95% case interval below 0, below 0 in every seed, still below 0 without the case that
        contributes most; and the mean of same wrong does not rise.
    The comparison with A is descriptive only: in the long studies A stops at 6000 steps while the main arm
    trains 200 epochs with the F1 anchor, so a gain over A is not the effect of the reference branches alone.

list (one inference pass over the unlabelled training cases)
    The graded disc levels of radiological_gradings.csv act as the case's list of visible levels. Pseudo
    labels are the arm's EMA teacher on the unaugmented slices with the training gate (confidence, and the
    F1 tissue anchor where the arm has it). A disc pixel is removed when its level is not listed; a vertebra
    pixel when neither its own disc nor the disc above or below is listed (so one level above the top disc
    stays). Hidden labels of the unlabelled cases only judge the removed pixels.
    Go on to training only if, in every seed, at least 0.5% of the accepted foreground is removed and at
    least 90% of the removed pixels are wrong, and at least 16 of 17 labelled cases have a list equal to
    their labelled discs. "Shuffled" gives each case another case's list (10 draws).
    Limits: final teacher only, no augmentation; training sees earlier, weaker teachers.

evidence (CPU, saved volumes; is there case-level information the main arm does not use?)
    1. Distance: compare a slice with the slices k = 1..6 away at the same place. Which share of the wrong
       levels does a disagreement find, and which share of the flagged pixels is really wrong?
    2. Whole case: read frozen A in the SI rows of a structure, on the one reference slice or on all slices.
       Does the whole case name the level right where the main arm is wrong?
    3. Segments: three consecutive groups of slices name the level separately. Does their common answer find
       the main arm's mistakes?
    Each passes only if every seed does: 1 and 3 find >= 50% of the mistakes with >= 70% precision (1 at one
    and the same k, the best of six, so slightly optimistic); 2 is right on >= 10 points more of the main arm's
    mistakes than the reference slice alone, and not less often right overall.
    Labels choose the rows and judge the answer, so all of these are upper bounds of a trained module.

Writes slices.{md,json} / list.{md,json} / evidence.{md,json}. Test data is never opened.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.data.tissue_anchor import FAMILY as FAMILY_OF_CLASS  # noqa: E402
from levelkey.evaluation.scoring import bootstrap  # noqa: E402
from tools._studies import check_scores, studies_by_seed, study_argument, teacher_scores  # noqa: E402

FAMILY = np.asarray(FAMILY_OF_CLASS)
NUMBERED = (FAMILY == 1) | (FAMILY == 3)
VERTEBRAE, DISCS = range(1, 10), range(11, 20)
MIN_PIXELS = 20
MIN_REMOVED, MIN_WRONG, LIST_MATCH, SHUFFLES = 0.5, 90.0, 16 / 17, 10
STEPS = (1, 2, 3, 4, 5, 6)
MIN_FOUND, MIN_PRECISION, MIN_GAIN = 50.0, 70.0, 10.0
SLICE_METRICS = {"different": "编号不同 %", "same_wrong": "同样错 %", "disagreement": "相邻不一致 %（不看真值）",
                 "mixed": "编号混杂的结构 %"}


def read_json(path):
    return json.loads(Path(path).read_text())


def percent(part, whole):
    return 100 * part / whole if whole else None


def fmt(value, digits=2, sign=False):
    return "–" if value is None else f"{value:{'+' if sign else ''}.{digits}f}"


# ------------------------------------------------------------------ slices ---

def pair_counts(first, second, gt_first, gt_second):
    """Pixel counts for one pair of neighbouring slices."""
    fa, fb = FAMILY[first], FAMILY[second]
    overlap = NUMBERED[first] & (fa == fb)
    stable = (gt_first == gt_second) & NUMBERED[gt_first] & (fa == FAMILY[gt_first]) & (fb == FAMILY[gt_first])
    same = first == second
    return dict(overlap=int(overlap.sum()), overlap_different=int((overlap & ~same).sum()),
                stable=int(stable.sum()), different=int((stable & ~same).sum()),
                same_wrong=int((stable & same & (first != gt_first)).sum()))


def structure_levels(prediction, target, min_pixels=MIN_PIXELS):
    """{GT class: majority predicted class on each usable slice}; arrays are [slice, ...]."""
    out = {}
    for c in np.flatnonzero(NUMBERED):
        votes = []
        for pred, gt in zip(prediction, target):
            values = pred[(gt == c) & (FAMILY[pred] == FAMILY[c])]
            if len(values) >= min_pixels:
                votes.append(int(np.bincount(values, minlength=20).argmax()))
        if len(votes) >= 2:
            out[int(c)] = votes
    return out


def case_consistency(prediction, target, axis):
    """All slice statistics of one case from native volumes."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and label shapes differ")
    pred, gt = (np.moveaxis(v, axis, 0).astype(np.int64) for v in (prediction, target))
    total = dict.fromkeys(("overlap", "overlap_different", "stable", "different", "same_wrong"), 0)
    for i in range(len(pred) - 1):
        for key, value in pair_counts(pred[i], pred[i + 1], gt[i], gt[i + 1]).items():
            total[key] += value
    levels = structure_levels(pred, gt)
    mixed = [c for c, votes in levels.items() if len(set(votes)) > 1]
    wrong = [c for c, votes in levels.items() if len(set(votes)) == 1 and votes[0] != c]
    return {"counts": total, "structures": len(levels), "mixed_structures": mixed, "wrong_structures": wrong,
            "different": percent(total["different"], total["stable"]),
            "same_wrong": percent(total["same_wrong"], total["stable"]),
            "disagreement": percent(total["overlap_different"], total["overlap"]),
            "mixed": percent(len(mixed), len(levels))}


def seed_mean(by_seed, case, metric):
    """Mean over the seeds; None if any seed has no value (the case is then left out)."""
    values = [rows[case][metric] for rows in by_seed.values()]
    return None if any(v is None for v in values) else float(np.mean(values))


def compare(base, other, metric):
    """other - base, seeds averaged inside each case first."""
    seeds = sorted(set(base) & set(other))
    if not seeds:
        return None
    base, other = ({s: rows[s] for s in seeds} for rows in (base, other))
    cases = [c for c in sorted(next(iter(base.values())))
             if None not in (seed_mean(base, c, metric), seed_mean(other, c, metric))]
    if not cases:
        return None
    diff = np.array([seed_mean(other, c, metric) - seed_mean(base, c, metric) for c in cases])
    low, high = bootstrap(diff)
    delta = float(diff.mean())
    # The case that pushes the mean most in its own direction.
    leading = int(np.argmin(diff) if delta < 0 else np.argmax(diff))
    rest = np.delete(diff, leading)
    return {"delta": delta, "ci": [low, high], "seeds": seeds, "cases": len(cases),
            "per_seed": {s: float(np.mean([other[s][c][metric] - base[s][c][metric] for c in cases])) for s in seeds},
            "lower": int((diff < -1e-9).sum()), "higher": int((diff > 1e-9).sum()),
            "leading_case": cases[leading], "without_leading": float(rest.mean()) if len(rest) else None}


def consistency_verdict(different, same_wrong):
    checks = {"病例区间整体低于 0": different["ci"][1] < 0,
              "每个种子都低于 0": all(v < 0 for v in different["per_seed"].values()),
              "去掉影响最大的病例后仍低于 0": different["without_leading"] is not None
                                              and different["without_leading"] < 0,
              "“同样错”的均值没有上升": same_wrong["delta"] <= 0}
    return all(checks.values()), checks


def check_prediction(case, prediction, target, classes):
    """The saved volume must be the one score.py scored."""
    counts = [np.bincount(v.ravel(), minlength=20) for v in (target, prediction, target[prediction == target])]
    for row in classes:
        got = tuple(int(c[row["class_id"]]) for c in counts)
        if got != (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"]):
            raise ValueError(f"{case} class {row['class_id']}: the saved prediction is not the scored one")


def scored_arms(args, studies, arms):
    """{arm: {seed: (score folder, {case: class rows})}}, notes on missing scores, and the dataset root."""
    scored, roots, notes = {arm: {} for arm in arms}, set(), []
    for seed, study in studies.items():
        for arm in arms:
            folder = teacher_scores(study, args.checkpoint) / args.group / arm
            if not (folder / "results.json").is_file():
                notes.append(f"seed {seed} 没有 {arm} 的评分：{folder}")
                continue
            result = read_json(folder / "results.json")
            rule = check_scores(folder / "results.json", result, seed, args.checkpoint, "valid",
                                study / args.group / arm)
            if arm == args.main and rule != "fixed":
                raise ValueError(f"seed {seed}: {arm} is not a fixed-reference run (reference_sampling={rule}). "
                                 "Studies from before 2026-12-29 call it JOINT-pos-TA-K0")
            scored[arm][seed] = folder, {row["case"]: row["classes"] for row in result["cases"]}
            roots.add(read_json(study / args.group / arm / "config.json")["root_path"])
    if len({str(Path(r).resolve()) for r in roots}) > 1:
        raise ValueError(f"The runs use different datasets: {sorted(roots)}")
    return scored, notes, Path(roots.pop()) if roots else None


def iter_valid_cases(scored, png):
    """(case, geometry record, labels, {(arm, seed): prediction}); every saved volume is checked against its scores."""
    import SimpleITK as sitk
    from levelkey.data.volume import group_complete_slices
    from levelkey.evaluation.volumes import _audit_raw_case
    groups = group_complete_slices(sorted(p.name for p in (png / "valid/image").glob("*.png")))
    for arm, by_seed in scored.items():
        for seed, (_, cases) in by_seed.items():
            if set(cases) != set(groups):
                raise ValueError(f"seed {seed} {arm}: scored cases differ from the valid split")
    for case, names in groups.items():
        record = _audit_raw_case(png, png.parent / "mha", "valid", case, names)
        target = sitk.GetArrayFromImage(sitk.ReadImage(record["reference"]))
        predictions = {}
        for arm, by_seed in scored.items():
            for seed, (folder, classes) in by_seed.items():
                prediction = sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "predictions" / f"{case}.mha")))
                check_prediction(case, prediction, target, classes[case])
                predictions[arm, seed] = prediction
        yield case, record, target, predictions
        print(case, flush=True)


def run_slices(args, studies):
    arms = list(dict.fromkeys([args.base, *args.arms, args.main]))
    scored, notes, png = scored_arms(args, studies, arms)
    for arm in (args.base, args.main):
        if not scored[arm]:
            raise FileNotFoundError(f"{arm}: no scores in any study. " + " ".join(notes))
    values = {arm: {seed: {} for seed in by_seed} for arm, by_seed in scored.items() if by_seed}
    labels = {}
    for case, record, target, predictions in iter_valid_cases(scored, png):
        axis = record["slice_axis"]
        labels[case] = case_consistency(target, target, axis)
        for (arm, seed), prediction in predictions.items():
            values[arm][seed][case] = case_consistency(prediction, target, axis)
    result = {"checkpoint": args.checkpoint, "group": args.group, "notes": notes, "labels": labels, "arms": values,
              "comparisons": {base: {m: compare(values[base], values[args.main], m) for m in SLICE_METRICS}
                              for base in values if base != args.main}}
    main = result["comparisons"][args.base]
    if any(main[m] is None for m in ("different", "same_wrong")):
        raise ValueError("The two arms share no seed with usable cases")
    passed, checks = consistency_verdict(main["different"], main["same_wrong"])
    result["verdict"] = {"supported": passed, "checks": checks}
    return result, slices_report(result, args)


def slices_report(result, args):
    lines = [f"# 病例级节段一致性（{args.group}，{args.checkpoint}.pt）", "",
             "只看相邻两片真值是同一结构、且两片组织都判对的像素。数值先在病例内对种子取平均，再对病例取平均。", ""]
    lines += [f"- 缺失：{note}" for note in result["notes"]] + ([""] if result["notes"] else [])
    lines += ["| 方法 | 种子 | " + " | ".join(SLICE_METRICS.values()) + " |", "| --- | --- |" + " ---: |" * len(SLICE_METRICS)]

    def mean(rows, metric):
        known = [row[metric] for row in rows.values() if row[metric] is not None]
        return float(np.mean(known)) if known else None
    lines.append("| 真值 | – | " + " | ".join(fmt(mean(result["labels"], m)) for m in SLICE_METRICS) + " |")
    for arm, by_seed in result["arms"].items():
        for seed, rows in by_seed.items():
            lines.append(f"| {arm} | {seed} | " + " | ".join(fmt(mean(rows, m)) for m in SLICE_METRICS) + " |")
    lines += ["", f"## {args.main} 减去对照（负数表示更好）", "",
              "| 对照 | 指标 | 平均差 | 95% 病例区间 | 各种子 | 降低 / 升高病例 | 影响最大的病例 | 去掉它之后 |",
              "| --- | --- | ---: | --- | --- | ---: | --- | ---: |"]
    for base, metrics in result["comparisons"].items():
        for metric, row in metrics.items():
            if row is None:
                continue
            seeds = "，".join(f"{s}: {v:+.2f}" for s, v in row["per_seed"].items())
            lines.append(f"| {base} | {SLICE_METRICS[metric]} | {row['delta']:+.2f} | [{row['ci'][0]:+.2f}, {row['ci'][1]:+.2f}] "
                         f"| {seeds} | {row['lower']} / {row['higher']} | {row['leading_case']} | "
                         f"{fmt(row['without_leading'], sign=True)} |")
    verdict = result["verdict"]
    lines += ["", f"## 判定（对照 {args.base}）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in verdict["checks"].items()]
    lines += ["", "**结论：" + ("初步支持“LevelKey 让整例编号更一致”。" if verdict["supported"]
                            else "现有结果不支持“LevelKey 让整例编号更一致”。") + "** "
              f"共 {len(result['comparisons'][args.base]['different']['seeds'])} 个种子，病例区间不包含训练随机性。", "",
              "## 编号混杂或整体判错的病例", "", "| 病例 | 方法 | 种子 | 编号不同 % | 同样错 % | 混杂结构 | 整体判错结构 |",
              "| --- | --- | --- | ---: | ---: | --- | --- |"]
    from levelkey.data.volume import CLASS_NAMES
    names = lambda ids: "、".join(CLASS_NAMES[c].split()[0] + ("椎体" if c < 10 else "椎间盘") for c in ids) or "–"
    for case in result["labels"]:
        for arm, by_seed in result["arms"].items():
            for seed, rows in by_seed.items():
                row = rows[case]
                if row["mixed_structures"] or row["wrong_structures"]:
                    lines.append(f"| {case} | {arm} | {seed} | {fmt(row['different'])} | {fmt(row['same_wrong'])} | "
                                 f"{names(row['mixed_structures'])} | {names(row['wrong_structures'])} |")
    return lines


# ---------------------------------------------------------------- evidence ---

def distance_counts(volume, target, step):
    """Pixel counts of comparing slice i with i-step and i+step at the same place. Arrays are [slice, SI, AP].

    A centre pixel counts when its label is a vertebra or disc and the arm has the right tissue. It is flagged
    when either partner has the same tissue and another level there (label-free rule)."""
    counts = dict.fromkeys(("pixels", "wrong", "flagged", "flagged_wrong"), 0)
    for i in range(len(volume)):
        spot = np.nonzero(NUMBERED[target[i]])          # only labelled vertebra and disc pixels matter
        centre, gt = volume[i][spot], target[i][spot]
        use = FAMILY[centre] == FAMILY[gt]
        flag = np.zeros_like(use)
        for j in (i - step, i + step):
            if 0 <= j < len(volume):
                partner = volume[j][spot]
                flag |= (FAMILY[partner] == FAMILY[centre]) & (partner != centre)
        flag, wrong = flag & use, use & (centre != gt)
        counts["wrong"] += int(wrong.sum())
        counts["flagged"] += int(flag.sum())
        counts["flagged_wrong"] += int((flag & wrong).sum())
        counts["pixels"] += int(use.sum())
    return counts


def reference_slice(volume):
    """The arm's case reference rule (largest predicted canal area), here on the native grid."""
    from levelkey.data.reference_cache import select_reference
    return select_reference([{"canal_area": int((v == 10).sum())} for v in volume])


def row_profiles(volume):
    """[slice, SI row, class] pixel counts: all that keys made of the SI position can tell apart."""
    slices, rows = volume.shape[:2]
    keys = np.arange(slices * rows).reshape(slices, rows, 1) * 20 + volume
    return np.bincount(keys.ravel(), minlength=slices * rows * 20).reshape(slices, rows, 20)


def named_level(histogram, family):
    """Majority level of one tissue in a class histogram; 0 = fewer than MIN_PIXELS pixels of evidence."""
    votes = np.where((FAMILY == family) & NUMBERED, histogram, 0)
    return int(votes.argmax()) if votes.sum() >= MIN_PIXELS else 0


def thirds(volume):
    """Slices with vertebra or disc pixels, split into three consecutive groups."""
    used = [i for i, v in enumerate(volume) if NUMBERED[v].sum() >= MIN_PIXELS]
    return [g for g in np.array_split(used, 3) if len(g)]


def evidence_items(main, source, target):
    """One row per labelled structure and slice: the level given by the main arm and by each kind of evidence.

    source = frozen A on every slice. Evidence is read as the case branch can read it: A's pixels of the same
    tissue in the SI rows the structure takes up on the target slice."""
    profile, truth = row_profiles(source), row_profiles(target)
    r, groups = reference_slice(source), thirds(source)
    whole, whole_truth = profile.sum(0), truth.sum(0)
    parts = [profile[g].sum(0) for g in groups]
    items = []
    for i, (pred, gt) in enumerate(zip(main, target)):
        for c in np.flatnonzero(NUMBERED):
            c, family = int(c), FAMILY[c]
            region = gt == c
            if region.sum() < MIN_PIXELS:
                continue
            own = np.bincount(pred[region], minlength=20)
            level = named_level(own, family)
            if not level:
                continue        # the arm missed the tissue: not a numbering question
            rows = truth[i, :, c]
            read = lambda table: named_level(rows @ table, family)
            votes = [v for v in map(read, parts) if v]
            items.append(dict(slice=i, level=c, main=level, reference=read(profile[r]), whole=read(whole),
                              label_reference=read(truth[r]), label_whole=read(whole_truth),
                              segments=votes[0] if len(votes) >= 2 and len(set(votes)) == 1 else 0))
    return items


EVIDENCE = {"reference": "单张参考片", "whole": "整例全部切片", "segments": "三段一致的结果",
            "label_reference": "参考片换成真值（几何上限）", "label_whole": "全部切片换成真值（几何上限）"}


def evidence_summary(items):
    wrong = [x for x in items if x["main"] != x["level"]]
    right = [x for x in items if x["main"] == x["level"]]
    out = {"items": len(items), "wrong": len(wrong)}
    for key in EVIDENCE:
        flagged = [x for x in items if x[key] and x[key] != x["main"]]
        out[key] = {"correct": percent(sum(x[key] == x["level"] for x in items), len(items)),
                    "correct_when_main_wrong": percent(sum(x[key] == x["level"] for x in wrong), len(wrong)),
                    "wrong_when_main_right": percent(sum(x[key] not in (0, x["level"]) for x in right), len(right)),
                    "found": percent(sum(x[key] not in (0, x["main"]) for x in wrong), len(wrong)),
                    "precision": percent(sum(x["main"] != x["level"] for x in flagged), len(flagged)),
                    "silent": percent(sum(not x[key] for x in items), len(items))}
    return out


def hardest(by_case, key):
    return max(sorted(by_case), key=lambda c: by_case[c][key])


def evidence_verdict(distance, evidence):
    """distance[seed][step], evidence[seed]: the main arm's pooled numbers. Fixed before any real result."""
    ok = lambda row: None not in (row["found"], row["precision"]) and (
        row["found"] >= MIN_FOUND and row["precision"] >= MIN_PRECISION)
    steps = [k for k in STEPS if all(ok(rows[k]) for rows in distance.values())]

    def adds(row):
        one, many = row["reference"], row["whole"]
        gain = [many["correct_when_main_wrong"], one["correct_when_main_wrong"]]
        return None not in gain and gain[0] - gain[1] >= MIN_GAIN and many["correct"] >= one["correct"]
    return {"distance": {"passed": bool(steps), "steps": steps},
            "whole": {"passed": all(adds(row) for row in evidence.values())},
            "segments": {"passed": all(ok(row["segments"]) for row in evidence.values())}}


def run_evidence(args, studies):
    arms = list(dict.fromkeys([*args.arms, args.source, args.main]))
    scored, notes, png = scored_arms(args, studies, arms)
    missing = [f"seed {s} {arm}" for arm in (args.source, args.main) for s in studies if s not in scored[arm]]
    if missing:
        raise FileNotFoundError(f"No scores for {', '.join(missing)}. " + " ".join(notes))
    pixels = {arm: {seed: {} for seed in by_seed} for arm, by_seed in scored.items() if by_seed}
    items, labels = {seed: {} for seed in studies}, {}
    front = lambda volume, axis: np.moveaxis(volume, axis, 0).astype(np.int64)
    for case, record, target, predictions in iter_valid_cases(scored, png):
        axis = record["slice_axis"]
        gt = front(target, axis)
        predictions = {key: front(v, axis) for key, v in predictions.items()}
        labels[case] = {k: distance_counts(gt, gt, k) for k in STEPS}
        for (arm, seed), volume in predictions.items():
            pixels[arm][seed][case] = {k: distance_counts(volume, gt, k) for k in STEPS}
        for seed in studies:
            items[seed][case] = evidence_items(predictions[args.main, seed], predictions[args.source, seed], gt)

    def pooled(by_case, step, skip=None):
        total = {k: sum(rows[step][k] for c, rows in by_case.items() if c != skip)
                 for k in ("wrong", "flagged", "flagged_wrong", "pixels")}
        return dict(total, found=percent(total["flagged_wrong"], total["wrong"]),
                    precision=percent(total["flagged_wrong"], total["flagged"]),
                    flagged_percent=percent(total["flagged"], total["pixels"]))
    result = {"checkpoint": args.checkpoint, "group": args.group, "notes": notes, "source": args.source,
              "labels": {k: pooled(labels, k)["flagged_percent"] for k in STEPS}, "distance": {}, "evidence": {},
              "without_hardest": {}, "items": items}
    for arm, by_seed in pixels.items():
        result["distance"][arm] = {seed: {k: pooled(rows, k) for k in STEPS} for seed, rows in by_seed.items()}
    for seed, by_case in items.items():
        counts = {c: {"wrong": sum(x["main"] != x["level"] for x in rows)} for c, rows in by_case.items()}
        skip = hardest(counts, "wrong")
        flat = lambda omit=None: [x for c, rows in by_case.items() if c != omit for x in rows]
        result["evidence"][seed] = evidence_summary(flat())
        result["without_hardest"][seed] = {"case": skip, **evidence_summary(flat(skip))}
    result["verdict"] = evidence_verdict(result["distance"][args.main], result["evidence"])
    return result, evidence_report(result, args)


def evidence_report(result, args):
    lines = [f"# 整例信息够不够（{args.group}，{args.checkpoint}.pt，不训练）", "",
             "用真值只为判断对错。编号错误指组织判对、节段判错。各病例合并计数，所以错误多的病例影响更大。", ""]
    lines += [f"- 缺失：{note}" for note in result["notes"]] + ([""] if result["notes"] else [])
    lines += ["## 隔多远的切片能发现错误", "",
              "把一片与前后各隔 k 片的同一位置比较，任一片组织相同而编号不同，就标出这个像素。", "",
              "| 方法 | 种子 | 间隔 k | 标出 % | 发现的编号错误 % | 标出中真错 % |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| 真值 | – | {k} | {fmt(v)} | – | – |" for k, v in result["labels"].items()]
    for arm, by_seed in result["distance"].items():
        for seed, rows in by_seed.items():
            lines += [f"| {arm} | {seed} | {k} | {fmt(v['flagged_percent'])} | {fmt(v['found'], 1)} | "
                      f"{fmt(v['precision'], 1)} |" for k, v in rows.items()]
    lines += ["", f"## 整例汇总与分段互检（证据来自 {result['source']}）", "",
              f"每行统计“一个真值结构在一张切片上”的编号。证据按行读取，与现有参考分支能读到的内容相同。"
              f"“三段”把有结构的切片从一侧到另一侧分成三组，至少两组有证据且全部一致才给出编号。", "",
              f"| 种子 | 范围 | 证据 | 编号正确 % | {args.main} 判错时它判对 % | {args.main} 判对时它判错 % | "
              "发现错误 % | 标出中真错 % | 给不出编号 % |", "| --- | --- | --- |" + " ---: |" * 6]
    for seed in result["evidence"]:
        rest = result["without_hardest"][seed]
        for name, row in ((f"全部（{result['evidence'][seed]['wrong']}/{result['evidence'][seed]['items']} 判错）",
                           result["evidence"][seed]), (f"去掉 {rest['case']}（{rest['wrong']}/{rest['items']}）", rest)):
            for key, label in EVIDENCE.items():
                v = row[key]
                lines.append(f"| {seed} | {name} | {label} | " + " | ".join(fmt(v[k], 1) for k in (
                    "correct", "correct_when_main_wrong", "wrong_when_main_right", "found", "precision", "silent")) + " |")
    v = result["verdict"]
    say = lambda ok: "通过" if ok else "未通过"
    lines += ["", "## 判定（门槛在看结果前写定，每个种子都要满足）", "",
              f"- 跨片比较：{say(v['distance']['passed'])}。同一个间隔下发现至少 {MIN_FOUND:.0f}% 的错误，且标出的至少 "
              f"{MIN_PRECISION:.0f}% 真错。满足的间隔：{v['distance']['steps'] or '无'}。",
              f"- 整例汇总：{say(v['whole']['passed'])}。{args.main} 判错时，全部切片比单张参考片多判对至少 "
              f"{MIN_GAIN:.0f} 个百分点，且总正确率不更低。",
              f"- 分段互检：{say(v['segments']['passed'])}。发现至少 {MIN_FOUND:.0f}% 的错误，且标出的至少 "
              f"{MIN_PRECISION:.0f}% 真错。", "",
              "通过只说明信息存在，不说明网络训练后会用它。参考片在原始分辨率上重新选取，可能与训练缓存选的差一片。"]
    return lines


# -------------------------------------------------------------------- list ---

def allowed_classes(discs):
    """bool[20] of a list of disc levels 1..9 (1 = L5/S1). Disc k lies below vertebra k."""
    discs = set(discs)
    allowed = np.ones(20, dtype=bool)
    for k in range(1, 10):
        allowed[10 + k] = k in discs
        allowed[k] = bool(discs & {k - 1, k, k + 1})
    return allowed


def removal(confusion, allowed):
    """What a list removes from one case's accepted pseudo labels (confusion [GT, pseudo label])."""
    confusion = np.asarray(confusion)
    hit, columns = np.diag(confusion), confusion.sum(0)
    out = ~allowed
    return dict(accepted=int(columns[1:].sum()), wrong=int((columns - hit)[1:].sum()),
                removed=int(columns[out].sum()), removed_wrong=int((columns - hit)[out].sum()))


def add_up(rows):
    total = {k: sum(row[k] for row in rows) for k in ("accepted", "wrong", "removed", "removed_wrong")}
    return dict(total, removed_percent=percent(total["removed"], total["accepted"]),
                removed_wrong_percent=percent(total["removed_wrong"], total["removed"]),
                share_of_wrong_percent=percent(total["removed_wrong"], total["wrong"]),
                cases_touched=sum(row["removed"] >= MIN_PIXELS for row in rows))


def derangement(cases, rng):
    while True:
        order = rng.permutation(len(cases))
        if (order != np.arange(len(cases))).all():
            return {cases[i]: cases[j] for i, j in enumerate(order)}


def list_effect(confusions, lists, shuffles=SHUFFLES, seed=0):
    """Pooled effect of every case's own list and the mean of shuffled lists."""
    cases = sorted(confusions)
    own = {c: removal(confusions[c], allowed_classes(lists[c])) for c in cases}
    result = {"own": add_up(own.values()), "per_case": own, "shuffled": None}
    if len(cases) > 1:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(shuffles):
            donor = derangement(cases, rng)
            draws.append(add_up([removal(confusions[c], allowed_classes(lists[donor[c]])) for c in cases]))
        result["shuffled"] = {k: None if any(d[k] is None for d in draws) else float(np.mean([d[k] for d in draws]))
                              for k in ("removed_percent", "removed_wrong_percent")}
    return result


def graded_lists(manifest_path, gradings, cases):
    """{case: sorted disc levels 1..9} for training cases only."""
    from tools.grading_gates import find_gradings, read_gradings
    manifest = read_json(manifest_path)
    patients = {r["case"]: str(int(r["patient_id"])) for r in manifest["records"] if r["split"] == "train"}
    missing = sorted(set(cases) - set(patients))
    if missing:
        raise ValueError(f"No train record in the geometry manifest for {missing[:5]}")
    wanted = {c: patients[c] for c in cases}
    if len(set(wanted.values())) != len(wanted):
        raise ValueError("Two training cases share a patient id")
    path = find_gradings(gradings, manifest)
    table, _, _ = read_gradings(path, set(wanted.values()))
    return {c: sorted(k for k in table.get(p, {}) if 1 <= k <= 9) for c, p in wanted.items()}, str(path)


def labelled_discs(png_root, names):
    from PIL import Image
    found = set()
    for name in names:
        with Image.open(Path(png_root) / "train/label" / name) as image:
            found |= set(np.unique(np.array(image)).tolist())
    return sorted(int(c) - 10 for c in found if c in DISCS)


def accepted_pseudo_labels(probabilities, tissue, cfg):
    """(class, accepted) of one slice as in training: the confidence gate, then the F1 tissue anchor."""
    import torch
    from levelkey.data.tissue_anchor import anchor_keep
    certainty, label = probabilities.max(0)
    accepted = torch.where(label != 0, certainty >= cfg.confidence, certainty >= cfg.background_confidence)
    if tissue is not None:
        accepted &= anchor_keep(probabilities[None], tissue[None], cfg)[0][0]
    return label, accepted


def train_cache(config):
    """The unpacked probability cache a run's training slices need; None for arms without a reference."""
    if config.get("reference_condition", "none") == "none":
        return None
    cache = Path(config["reference_cache"]) / "train"
    if not (cache / "manifest.json").is_file():
        raise FileNotFoundError(f"{cache} is missing. Unpack train.tar.zst first "
                                "(docs/comparison_experiments.md, section 恢复 10% 训练缓存)")
    return cache


def pseudo_confusions(run, checkpoint, device, limit=None, per_case=None):
    """{case: [20, 20] GT x accepted pseudo label} for the unlabelled training cases of one run.

    per_case(case, gt, label, accepted, certainty), if given, gets every case as [slice, row, column] arrays."""
    import torch
    from levelkey.cli.score import _network_outputs
    from levelkey.data.dataset import SpiderSliceDataset
    from levelkey.data.tissue_anchor import tissue_probabilities
    from levelkey.data.volume import group_complete_slices
    from levelkey.training.engine import load_model
    from levelkey.utils import file_hash, seed_everything
    from tools.e1_alignment_checks import hidden_label
    model, cfg, _ = load_model(run / f"{checkpoint}.pt", device)
    if cfg.detail_outlet or cfg.pseudo_ruler != "none" or cfg.pseudo_anchor not in ("none", "tissue"):
        raise ValueError(f"{run}: this check covers plain and tissue-anchored pseudo labels only")
    seed_everything(cfg)
    split = read_json(run / "split.json")
    if not split["case_disjoint_labeled_unlabeled"]:
        raise ValueError(f"{run}: labelled and unlabelled cases overlap")
    dataset = SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, augment=False, seed=cfg.seed,
                                 slice_context=cfg.slice_context)
    if cfg.reference_condition != "none":
        from levelkey.data.case_context import verify_dataset_geometry
        from levelkey.data.reference_cache import ReferencePredictionCache
        cache = train_cache(vars(cfg))
        verify_dataset_geometry(dataset, cfg.context_geometry_manifest)
        dataset.reference_cache = ReferencePredictionCache(cache, dataset, file_hash(cfg.reference_teacher))
    groups, index = group_complete_slices(dataset.names), {n: i for i, n in enumerate(dataset.names)}
    out = {}
    model.eval()
    with torch.inference_mode():
        for case in sorted(split["unlabeled_cases"])[:limit]:
            names, total, planes = groups[case], np.zeros((20, 20), dtype=np.int64), []
            outputs = _network_outputs(model, dataset, index, {"case": case, "slice_names": names}, device,
                                       "teacher1", cfg.eval_batch_size)
            for name, (scores, _, logits) in zip(names, outputs, strict=True):
                probabilities = (scores.float().softmax(0) if logits else scores.float()).cpu()
                tissue = (tissue_probabilities(dataset.reference_cache.read(name)).argmax(0)
                          if cfg.pseudo_anchor == "tissue" else None)
                label, accepted = accepted_pseudo_labels(probabilities, tissue, cfg)
                gt = hidden_label(dataset, index[name])
                total += np.bincount((gt[accepted] * 20 + label[accepted]).numpy(), minlength=400).reshape(20, 20)
                if per_case is not None:
                    planes.append((gt.numpy(), label.numpy(), accepted.numpy(), probabilities.max(0)[0].numpy()))
            out[case] = total
            if per_case is not None:
                per_case(case, *(np.stack(x) for x in zip(*planes)))
            print(f"{run.name} {case}", flush=True)
    return out, split, cfg


def list_verdict(matched, labelled, effects):
    checks = {f"标注病例的清单与真值一致：{matched}/{labelled}": labelled > 0 and matched >= LIST_MATCH * labelled}
    for seed, effect in effects.items():
        own = effect["own"]
        checks[f"seed {seed} 剔除 {fmt(own['removed_percent'])}%（至少 {MIN_REMOVED}%）"] = (
            own["removed_percent"] is not None and own["removed_percent"] >= MIN_REMOVED)
        checks[f"seed {seed} 剔除像素中判错的占 {fmt(own['removed_wrong_percent'], 1)}%（至少 {MIN_WRONG:.0f}%）"] = (
            own["removed_wrong_percent"] is not None and own["removed_wrong_percent"] >= MIN_WRONG)
    return all(checks.values()), checks


def run_list(args, studies):
    from levelkey.data.volume import group_complete_slices
    from levelkey.utils import resolve_device
    device = resolve_device(args.device)
    for arm in args.arms:  # before any inference: a missing cache of the last seed must not cost the first one
        for study in studies.values():
            train_cache(read_json(study / args.group / arm / "config.json"))
    effects, confusions, first = {arm: {} for arm in args.arms}, {}, None
    for arm in args.arms:
        for seed, study in studies.items():
            run = study / args.group / arm
            config = read_json(run / "config.json")
            if str(config["seed"]) != seed:
                raise ValueError(f"{run}: trained with seed {config['seed']}, given as {seed}")
            if arm == args.main and config.get("reference_sampling", "random") != "fixed":
                raise ValueError(f"{run}: not a fixed-reference run. Studies from before 2026-12-29 call it "
                                 "JOINT-pos-TA-K0")
            if first is None:
                split = read_json(run / "split.json")
                first = {k: sorted(split[k]) for k in ("labeled_cases", "unlabeled_cases")}
                png = Path(config["root_path"])
                manifest = args.geometry_manifest or config["context_geometry_manifest"]
                lists, source = graded_lists(manifest, args.gradings, first["labeled_cases"] + first["unlabeled_cases"])
            values, split, _ = pseudo_confusions(run, args.checkpoint, device, args.limit)
            if any(sorted(split[k]) != first[k] for k in first):
                raise ValueError(f"{run}: other labelled or unlabelled cases")
            effects[arm][seed] = list_effect(values, lists)
            confusions[f"{arm}:{seed}"] = {c: v.tolist() for c, v in values.items()}
    groups = group_complete_slices(sorted(p.name for p in (png / "train/image").glob("*.png")))
    linkage = {}
    for kind in ("labeled_cases", "unlabeled_cases"):
        truth = {c: labelled_discs(png, groups[c]) for c in first[kind]}
        linkage[kind] = {"cases": len(truth), "equal": sum(lists[c] == truth[c] for c in truth),
                         "different": {c: {"list": lists[c], "labels": truth[c]} for c in truth if lists[c] != truth[c]}}
    passed, checks = list_verdict(linkage["labeled_cases"]["equal"], linkage["labeled_cases"]["cases"], effects[args.main])
    result = {"checkpoint": args.checkpoint, "group": args.group, "gradings": source, "limit": args.limit,
              "linkage": linkage, "lists": lists, "effects": effects, "confusions": confusions,
              "verdict": {"train": passed and args.limit is None, "checks": checks}}
    return result, list_report(result, args)


def list_report(result, args):
    lines = [f"# 文本节段清单能剔除多少错误伪标签（{args.group}，{args.checkpoint}.pt 的 EMA 教师）", "",
             "只统计无标注训练病例中已被训练规则采用的前景像素。隐藏真值只用来判断剔除得对不对。", ""]
    if args.limit is not None:
        lines += [f"**只跑了前 {args.limit} 个病例，不能用来判定。**", ""]
    lines += ["| 病例 | 例数 | 清单与真值椎间盘一致 |", "| --- | ---: | ---: |"]
    for kind, name in (("labeled_cases", "有标注"), ("unlabeled_cases", "无标注（仅诊断）")):
        row = result["linkage"][kind]
        lines.append(f"| {name} | {row['cases']} | {row['equal']} |")
    lines += ["", "| 方法 | 种子 | 采用的前景像素 | 其中判错 % | 清单剔除 % | 剔除中判错 % | 占全部判错像素 % | 涉及病例 | "
              "打乱清单：剔除 % | 打乱清单：剔除中判错 % |", "| --- | --- |" + " ---: |" * 8]
    for arm, by_seed in result["effects"].items():
        for seed, effect in by_seed.items():
            own, other = effect["own"], effect["shuffled"] or {}
            lines.append(f"| {arm} | {seed} | {own['accepted']} | {fmt(percent(own['wrong'], own['accepted']))} | "
                         f"{fmt(own['removed_percent'], 3)} | {fmt(own['removed_wrong_percent'], 1)} | "
                         f"{fmt(own['share_of_wrong_percent'], 1)} | {own['cases_touched']} | "
                         f"{fmt(other.get('removed_percent'), 3)} | {fmt(other.get('removed_wrong_percent'), 1)} |")
    verdict = result["verdict"]
    lines += ["", f"## 判定（{args.main}）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in verdict["checks"].items()]
    lines += ["", "**结论：" + ("可以进入训练对照。" if verdict["train"] else "不进入训练。") + "** "
              "这里用的是最终教师，也没有做空间增强；训练早期的教师更弱。", "",
              f"## 剔除最多的病例（{args.main}）", "", "| 种子 | 病例 | 清单（1 = L5/S1） | 剔除像素 | 其中判错 | 占该种子全部剔除 % |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for seed, effect in result["effects"][args.main].items():
        rows = sorted(effect["per_case"].items(), key=lambda item: -item[1]["removed"])[:8]
        for case, row in rows:
            if row["removed"]:
                lines.append(f"| {seed} | {case} | {result['lists'][case]} | {row['removed']} | {row['removed_wrong']} | "
                             f"{fmt(percent(row['removed'], effect['own']['removed']), 1)} |")
    different = result["linkage"]["labeled_cases"]["different"]
    if different:
        lines += ["", "清单与真值不一致的有标注病例：", ""]
        lines += [f"- {c}：清单 {v['list']}，真值 {v['labels']}" for c, v in different.items()]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("slices", "evidence", "list"):
        p = commands.add_parser(name)
        p.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
        p.add_argument("--group", default="pct10")
        p.add_argument("--checkpoint", choices=("last", "best"), default="last")
        p.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
        p.add_argument("--output-dir", type=Path, required=True)
        if name == "slices":
            p.add_argument("--base", default="MT")
            p.add_argument("--arms", nargs="*", default=["A"], help="further arms to compare with --main")
        elif name == "evidence":
            p.add_argument("--source", default="A", help="arm whose predictions the reference branches read")
            p.add_argument("--arms", nargs="*", default=["MT"], help="further arms for the distance table")
        else:
            p.add_argument("--arms", nargs="*", default=[], help="further arms, e.g. MT")
            p.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
            p.add_argument("--geometry-manifest", type=Path, help="default: the manifest in the run's config")
            p.add_argument("--limit", type=int, help="first N unlabelled cases only, to try the command")
            p.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    studies = studies_by_seed(parser, args.study)
    if args.command == "list":
        args.arms = list(dict.fromkeys([args.main, *args.arms]))
    run = {"slices": run_slices, "evidence": run_evidence, "list": run_list}[args.command]
    result, lines = run(args, studies)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{args.command}.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / f"{args.command}.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()
