"""Zero-training check of the case field on predictions that already exist (CPU, a few minutes).

    python tools/field_check.py --evaluation <study>/evaluation/last_valid_offset_linear \
        --arms pct10/MT pct10/JOINT-pos-TA --output outputs/field_check_s42

Reads the predicted volumes that score.py saved (<evaluation>/<arm>/predictions/*.mha), keeps
every predicted tissue voxel, re-numbers each slice from the other slices of the same case and
scores the result. The prior of the field comes from the labelled training slices of --labeled-split
(the same prior for every training seed).
Rows per arm:

  base         the saved prediction
  field        the case field (tools/case_field.py; what LevelField does at inference)
  field_seen   field, but a structure may not be given a level that no other slice of the case
               predicts anywhere (its own most frequent level stays allowed); it then gets the
               best level left. EXPLORATORY ON SEED 42, see below
  majority     control for the curve: the field's rule with the same structures, override
               strength and uncertainty; only the expected chain position differs. It is the most
               frequent level of that tissue at the structure's pixels in the other slices,
               instead of the fitted curve. Without any such vote the slice keeps its level.
  vote         weak control, kept for comparison with earlier reports: changes a level only if
               the other slices are almost unanimous, so it says nothing about the curve
  count        field, but the votes are renumbered first by counting the anterior structures of
               each slice from the caudal end (tools/case_count.py): no level twice, none left
               out; the start is read from the network's numbers of the four lowest structures.
               Equals field wherever counting confirms the network
  count_end    the same with the start fixed: the lowest structure is L5/S1 or L5
  field_gt     upper bound: the other slices vote with their reference labels (not deployable)

--votes pct10/A lets the other slices vote with the saved predictions of that arm; the
corrected prediction, its structures and its own level stay those of --arms. This stands in for
training LevelKey with the case probabilities cached from its frozen A, with one difference:
saved predictions are hard labels at native resolution (used as 0.98 sure), the cache holds
soft probabilities on the network grid. Without --votes every arm votes for itself. Only
field_gt never uses --votes. Compare arms and seeds only under the same vote source.

If field is not better than base, the inference half of the module has no value for that arm.

Is the curve needed? Read field - majority, paired main Dice over cases (rule fixed on
2026-12-25, before majority was run on real predictions; field itself was already known):

  curve supported       95% CI above 0, and without the case that favours it most still
                        above 0 with a mean of at least 0.10 points
  rests on one case     95% CI above 0, but not the rest: repeat on another seed first
  curve not needed      mean <= 0: a majority vote does the same
  not shown             anything else: do not claim the curve

field_seen was added on 2026-12-28, after the seed 42 result (field above majority on main Dice,
below it on union Dice) had been seen, and was designed on these 21 cases. Its seed 42 numbers
are exploratory. Seeds 43 and 44 use the same 21 validation cases: they test training
randomness, not whether anything holds for other patients. The rule above is unchanged and
does not judge field_seen.

Does counting help? Rule fixed on 2026-12-29, before count was run on real predictions, for
JOINT-pos-TA voting for itself. In each of the seeds 42, 43 and 44:

  1. mean main Dice of count above field
  2. mean union Dice of count not below base
  3. at most one case more than 1 point of main Dice below base

All three seeds pass all three: counting is worth a training experiment. Anything else: it is
not. count_end is descriptive and cannot replace count. Counting was designed after the errors of
seeds 42 and 44 on these 21 cases had been seen, so a pass is exploratory until it holds on
patients not used so far. An earlier audit (tools/ruler_audit.py) already counted on the frozen
A's anchor slice; new here is counting LevelKey's own predictions in every slice.

Further tables: paired differences on main and union Dice; relabels that field_seen blocks;
levels predicted although the reference of the case lacks them (main Dice ignores them, union
Dice scores them 0; one can be a wrong number, a false structure, or a correctly named
structure the reference leaves unlabelled); levels corrected or broken. The reference is read
only for scoring and for field_gt. Valid split only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.data.dataset import SpiderSliceDataset, _case_id, _slice_names  # noqa: E402
from levelkey.data.volume import CLASS_NAMES, layout_from_reference, reconstruct, volume_metrics  # noqa: E402
from levelkey.evaluation.numbering import numbering_metrics  # noqa: E402
from levelkey.evaluation.scoring import CATASTROPHIC_PERCENT, bootstrap, mean, tissue_and_confusion  # noqa: E402
from levelkey.paths import expand  # noqa: E402
from levelkey.utils import write_json  # noqa: E402
from tools.case_count import count_audit, count_case  # noqa: E402
from tools.case_field import (  # noqa: E402
    CHAIN_CLASS, CHAIN_LENGTH, DISC, VERTEBRA, CaseField, chain_mass, decide, fit_field_prior,
)

SIZE = 224
PNG_ROOT = "${SPIDER_PNG_ROOT:-/data/zhp/dataset_spine_for_next/spider/slice_png_order}"
PRIOR_SEED = 42       # augmentation draws of the prior; the same for every training seed
MODES = ("base", "field", "field_seen", "majority", "vote", "count", "count_end", "field_gt")
PAIRS = (("field", "majority"), ("field_seen", "majority"), ("field_seen", "field"),
         ("count", "field"), ("count", "base"), ("count_end", "count"))
STARTS = (("count", "network"), ("count_end", "end"))
LARGEST_LOSS = 1.0    # Dice points
SHOWN = 0.02          # share of a level's reference voxels that must change to be listed
SMALLEST_GAIN = 0.10  # Dice points


def to_slices(volume, axis, flip):
    """Native volume -> [slices, AP, SI], row 0 cranial, as the network sees them."""
    planes = np.moveaxis(volume, axis, 0)
    return np.ascontiguousarray((planes[:, ::-1] if flip else planes).transpose(0, 2, 1))


def log_one_hot(labels, sure=0.98):
    hot = F.one_hot(torch.from_numpy(labels.astype(np.int64)), 20).movedim(-1, 1).float()
    return (hot * sure + (1 - sure) / 20).log()


def votes_of(field, labels):
    small = F.interpolate(torch.from_numpy(labels.astype(np.float32))[:, None], size=(SIZE, SIZE), mode="nearest")
    hot = F.one_hot(small[:, 0].long(), 20).movedim(-1, 1).float()
    return field.pool(chain_mass(hot))


def renumber(field, labels, votes, rule="field", source=None):
    """New labels for every slice from the votes of the other slices; tissue is unchanged.

    source: the labels [slices, AP, SI] that votes was made from, if not labels themselves."""
    source = labels if source is None else source
    count, output = len(labels), labels.copy()
    for i in range(count):
        others = torch.tensor([j for j in range(count) if j != i], dtype=torch.long)
        if not len(others):
            continue
        posterior = field.infer(votes[others][None], (others - i)[None])
        scores = log_one_hot(labels[i:i + 1])
        if rule == "field":
            result = decide(field.number(scores, posterior)[0].exp(), True).numpy()
        elif rule == "vote":
            result = same_pixel_vote(field, labels, i, posterior, source)
        else:
            seen_only = rule == "field_seen"
            result = same_strength(field, labels, i, posterior, scores,
                                   curve_position if seen_only else majority_position, seen_only, source)
        output[i] = result
    return output


def chain_index():
    index = np.full(20, -1)
    index[list(CHAIN_CLASS)] = np.arange(CHAIN_LENGTH)
    return index


def majority_position(inside, parity, others, mean_field):
    """Most frequent chain position of this tissue in the other slices at the same pixels."""
    cast = others[:, inside]
    cast = cast[(cast >= 0) & (cast % 2 == parity)]
    return float(np.bincount(cast).argmax()) if len(cast) else None


def curve_position(inside, parity, others, mean_field):
    """What CaseField.number uses; tests check that same_strength then reproduces it exactly."""
    return float(mean_field[inside].mean(dtype=np.float64))


def same_strength(field, labels, i, posterior, scores, position_of, seen_only=False, source=None):
    """CaseField.number for one slice with the expected chain position given by position_of.

    seen_only: a structure keeps its own most frequent level or takes one that the other
    slices predict somewhere."""
    result = labels[i].copy()
    if float(posterior["mass"][0]) < 1:
        return result
    outlier = float(posterior["outlier"][0])
    tissue = np.zeros(labels[i].shape, np.int64)
    tissue[(labels[i] >= 1) & (labels[i] <= 9)], tissue[labels[i] >= 11] = VERTEBRA, DISC
    mean_field, variance = (v[0].numpy() for v in field.coordinate(posterior, *labels[i].shape))
    chain = chain_mass(scores.exp())[0].numpy().astype(np.float64)
    others = np.delete(chain_index()[labels if source is None else source], i, 0)
    seen = np.isin(np.arange(CHAIN_LENGTH), others)
    for value, parity in ((VERTEBRA, 1), (DISC, 0)):
        core, count = field.structures(tissue, mean_field)[value]
        for part in range(1, count + 1):
            inside = core == part
            position = position_of(inside, parity, others, mean_field) if inside.any() else None
            if position is None:
                continue
            own = chain[parity::2][:, inside]
            own = (own / own.sum(0)).mean(1)
            spread = np.array([variance[inside].mean(dtype=np.float64)])
            positions = np.arange(parity, CHAIN_LENGTH, 2, dtype=np.float64)
            score = field.evidence(positions, np.array([position]), spread)[0]
            score = score + np.log((1 - outlier) * own + outlier / 9)
            if seen_only:
                allowed = seen[parity::2].copy()
                allowed[own.argmax()] = True
                score = np.where(allowed, score, -np.inf)
            result[inside] = CHAIN_CLASS[2 * int(score.argmax()) + parity]
    return result


def same_pixel_vote(field, labels, i, posterior, source):
    chain_of = chain_index()
    outlier, result = float(posterior["outlier"][0]), labels[i].copy()
    tissue = np.zeros(labels[i].shape, np.int64)
    tissue[(labels[i] >= 1) & (labels[i] <= 9)], tissue[labels[i] >= 11] = VERTEBRA, DISC
    mean_field, _ = field.coordinate(posterior, *labels[i].shape)
    parts = field.structures(tissue, mean_field[0].numpy())
    others = np.delete(chain_of[source], i, 0)
    for value, parity in ((VERTEBRA, 1), (DISC, 0)):
        core, count = parts[value]
        for part in range(1, count + 1):
            inside = core == part
            if not inside.any():
                continue
            own = np.bincount(chain_of[labels[i]][inside], minlength=CHAIN_LENGTH)[parity::2]
            cast = others[:, inside]
            cast = cast[(cast >= 0) & (cast % 2 == parity)]
            if not len(cast):
                continue
            share = np.bincount(cast, minlength=CHAIN_LENGTH)[parity::2] / len(cast)
            score = (np.log((1 - outlier) * share + outlier / 9)
                     + np.log((1 - outlier) * own / own.sum() + outlier / 9))
            result[inside] = CHAIN_CLASS[2 * int(score.argmax()) + parity]
    return result


def level_changes(before, after, truth):
    """Per reference level: slices the network misnumbers, and voxels corrected or broken."""
    chain_of, rows = chain_index(), []
    for value in CHAIN_CLASS:
        inside = truth == value
        total = int(inside.sum())
        if not total:
            continue
        seen, wrong, confused = 0, 0, np.zeros(20, np.int64)
        for plane, region in zip(before, inside):
            found = plane[region]
            found = found[(chain_of[found] >= 0) & (chain_of[found] % 2 == chain_of[value] % 2)]
            if len(found):
                level = int(np.bincount(found).argmax())
                seen, wrong = seen + 1, wrong + (level != value)
                confused[level] += level != value
        rows.append(dict(level=CLASS_NAMES[value], slices=seen, wrong_slices=wrong,
                         mostly_as=CLASS_NAMES[int(confused.argmax())] if wrong else None,
                         corrected=float((inside & (before != value) & (after == value)).sum() / total),
                         broken=float((inside & (before == value) & (after != value)).sum() / total)))
    return rows


def absent_levels(labels, base, truth):
    """Classes predicted in a case whose reference does not contain them."""
    rows = []
    for value in sorted(set(np.unique(labels)) - set(np.unique(truth)) - {0}):
        inside = labels == value
        rows.append(dict(level=CLASS_NAMES[int(value)], voxels=int(inside.sum()),
                         slices=int(inside.any((1, 2)).sum()), in_base=bool((base == value).any())))
    return rows


def blocked_relabels(free, limited, truth):
    """What field_seen prevented: one entry per slice and level that field gave there.

    correct = most of those voxels carry that level in the reference; absent = the reference of
    the case lacks the level; the rest would have been wrong numbers or lie on background."""
    rows, known = [], set(np.unique(truth))
    for index in range(len(free)):
        differs = free[index] != limited[index]
        for value in np.unique(free[index][differs]):
            region = differs & (free[index] == value)
            hit = float((truth[index][region] == value).mean())
            rows.append(dict(slice=index, level=CLASS_NAMES[int(value)], voxels=int(region.sum()),
                             kind="correct" if hit > 0.5 else "absent" if value not in known else "wrong"))
    return rows


def run_case(task):
    torch.set_num_threads(1)
    state, reference_path, predictions, voter = task
    field = CaseField()
    field.load_state_dict(state)
    image = sitk.ReadImage(str(reference_path))
    target = sitk.GetArrayFromImage(image)
    any_prediction = next(iter(predictions.values()))
    count = min(target.shape)
    axis, flip = layout_from_reference(target, count)
    reference = to_slices(target, axis, flip)
    truth = votes_of(field, reference)
    spacing = np.delete(image.GetSpacing()[::-1], axis)                  # (SI, AP) in mm
    on_reference = {mode: count_audit(count_case(reference, spacing, start)[1], reference) for mode, start in STARTS}
    rows = []
    def load(path):
        volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        if volume.shape != target.shape:
            raise ValueError(f"{path}: shape differs from the reference")
        return to_slices(volume, axis, flip)

    shared = load(voter) if voter else None
    for arm, path in predictions.items():
        labels = load(path)
        source = labels if shared is None else shared
        votes = votes_of(field, source)
        results = {"base": labels}
        results.update((rule, renumber(field, labels, votes, rule, source))
                       for rule in ("field", "field_seen", "majority", "vote"))
        counting = {}
        for mode, start in STARTS:
            counted, found = count_case(source, spacing, start)
            counting[mode] = count_audit(found, reference)
            results[mode] = renumber(field, labels, votes_of(field, counted), "field", counted)
        results["field_gt"] = renumber(field, labels, truth)
        for mode, value in results.items():
            restored = reconstruct([plane.T for plane in value], axis, flip, target.shape)
            classes = volume_metrics(restored, target, (1.0, 1.0, 1.0), surfaces=False)
            tissue, confusion = tissue_and_confusion(restored, target)
            rows.append(dict(case=Path(any_prediction).stem, arm=arm, mode=mode,
                             dice=mean(r["dice"] for r in classes),
                             dice_union_present=mean(r["dice_union_present"] for r in classes),
                             wrong_level=numbering_metrics(confusion)["conditional_wrong_level_percent"],
                             tissue=tissue, levels=level_changes(labels, value, reference),
                             reference_classes=len(set(np.unique(reference)) - {0}),
                             absent_levels=absent_levels(value, labels, reference),
                             changed=float((value != labels).sum() / max(1, (labels > 0).sum()))))
            if mode in counting:
                rows[-1].update(counting=counting[mode], counting_reference=on_reference[mode])
            if mode == "field_seen":
                rows[-1]["blocked"] = blocked_relabels(results["field"], value, reference)
    return rows


def summarize(rows, arms):
    lines = ["| arm | mode | Dice | Δ vs base [95% CI] | better/worse | union Dice | wrong level % | cases > 5% | relabelled % |",
             "|---|---|---:|---|---|---:|---:|---:|---:|"]
    table = []
    for arm in arms:
        base = {r["case"]: r for r in rows if r["arm"] == arm and r["mode"] == "base"}
        for mode in MODES:
            own = {r["case"]: r for r in rows if r["arm"] == arm and r["mode"] == mode}
            delta = [100 * (own[c]["dice"] - base[c]["dice"]) for c in sorted(own)]
            low, high = bootstrap(delta)
            item = dict(arm=arm, mode=mode, cases=len(own), dice=100 * mean(r["dice"] for r in own.values()),
                        delta=float(np.mean(delta)), ci95=[low, high],
                        better=sum(d > 0 for d in delta), worse=sum(d < 0 for d in delta),
                        dice_union_present=100 * mean(r["dice_union_present"] for r in own.values()),
                        wrong_level=mean(r["wrong_level"] for r in own.values()),
                        catastrophic=sum((r["wrong_level"] or 0) > CATASTROPHIC_PERCENT for r in own.values()),
                        relabelled=100 * mean(r["changed"] for r in own.values()))
            table.append(item)
            lines.append(f"| {arm} | {mode} | {item['dice']:.2f} | {item['delta']:+.2f} [{low:+.2f}, {high:+.2f}] | "
                         f"{item['better']}/{item['worse']} | {item['dice_union_present']:.2f} | "
                         f"{item['wrong_level']:.3f} | {item['catastrophic']} | {item['relabelled']:.2f} |")
    return table, "\n".join(lines)


def judge_curve(rows, arm):
    """The rule of the module docstring: paired field - majority on main Dice."""
    dice = {mode: {r["case"]: 100 * r["dice"] for r in rows if r["arm"] == arm and r["mode"] == mode}
            for mode in ("field", "majority")}
    cases = sorted(dice["field"])
    delta = np.array([dice["field"][c] - dice["majority"][c] for c in cases])
    low, high = bootstrap(delta)
    best = int(delta.argmax())
    rest = np.delete(delta, best)
    rest_low, rest_high = bootstrap(rest) if len(rest) else (float("nan"),) * 2
    if delta.mean() <= 0:
        verdict = "curve not needed"
    elif low > 0:
        verdict = "curve supported" if rest_low > 0 and rest.mean() >= SMALLEST_GAIN else "rests on one case"
    else:
        verdict = "not shown"
    return dict(arm=arm, delta=float(delta.mean()), ci95=[low, high], best_case=cases[best],
                without_best=float(rest.mean()) if len(rest) else None, without_best_ci95=[rest_low, rest_high],
                verdict=verdict)


def curve_table(items):
    lines = ["## Is the curve needed? field - majority, main Dice", "",
             "| arm | Δ [95% CI] | without its best case [95% CI] | verdict |", "|---|---|---|---|"]
    for item in items:
        rest = ("n/a" if item["without_best"] is None else
                "{:+.2f} [{:+.2f}, {:+.2f}] (without {})".format(
                    item["without_best"], *item["without_best_ci95"], item["best_case"]))
        lines.append("| {} | {:+.2f} [{:+.2f}, {:+.2f}] | {} | {} |".format(
            item["arm"], item["delta"], *item["ci95"], rest, item["verdict"]))
    return "\n".join(lines)


def judge_count(rows, arm):
    """The counting rule of the module docstring for one arm and one seed."""
    of = {(r["mode"], r["case"]): r for r in rows if r["arm"] == arm}
    cases = sorted({case for _, case in of})
    gap = lambda a, b, key: np.array([100 * (of[a, c][key] - of[b, c][key]) for c in cases])
    against_field, union = gap("count", "field", "dice").mean(), gap("count", "base", "dice_union_present").mean()
    losses = [c for c, d in zip(cases, gap("count", "base", "dice")) if d < -LARGEST_LOSS]
    return dict(arm=arm, count_minus_field=float(against_field), union_minus_base=float(union), losses=losses,
                passed=bool(against_field > 0 and union >= 0 and len(losses) <= 1))


def count_table(items, rows, arms):
    lines = ["## Does counting help? (rule for JOINT-pos-TA; needed on seeds 42, 43 and 44)", "",
             "| arm | count - field, Dice | count - base, union Dice | cases losing more than 1 point | this seed |",
             "|---|---:|---:|---|---|"]
    lines += ["| {} | {:+.3f} | {:+.3f} | {} | {} |".format(
        i["arm"], i["count_minus_field"], i["union_minus_base"], ", ".join(i["losses"]) or "-",
        "pass" if i["passed"] else "fail") for i in items]
    lines += ["", "Dice per case, and structures (one per slice) numbered right. The two reference columns count on the",
              "reference itself: below 100% the counting rule, not the network, is at fault.", "",
              "| case | arm | base | field | count | count_end | field_gt | right: network | right: count | right: count_end "
              "| reference: count | reference: count_end |", "|---|---|" + "---:|" * 10]
    share = lambda part, key: f"{100 * part[key] / part['structures']:.1f}" if part["structures"] else "n/a"
    for arm in arms:
        of = {(r["mode"], r["case"]): r for r in rows if r["arm"] == arm}
        cases = sorted({case for _, case in of}, key=lambda c: of["base", c]["dice"])
        for case in cases:
            a, b = of["count", case], of["count_end", case]
            dice = [f"{100 * of[m, case]['dice']:.1f}" for m in ("base", "field", "count", "count_end", "field_gt")]
            right = [share(a["counting"], "own"), share(a["counting"], "counted"), share(b["counting"], "counted"),
                     share(a["counting_reference"], "counted"), share(b["counting_reference"], "counted")]
            lines.append(f"| {case} | {arm} | " + " | ".join(dice + right) + " |")
    return "\n".join(lines)


def paired_differences(rows, arms):
    items = []
    for arm in arms:
        own = {(r["mode"], r["case"]): r for r in rows if r["arm"] == arm}
        cases = sorted({case for _, case in own})
        for first, second in PAIRS:
            for metric in ("dice", "dice_union_present"):
                delta = [100 * (own[first, c][metric] - own[second, c][metric]) for c in cases]
                items.append(dict(arm=arm, first=first, second=second, metric=metric, delta=float(np.mean(delta)),
                                  ci95=list(bootstrap(delta)), better=sum(d > 0 for d in delta),
                                  worse=sum(d < 0 for d in delta)))
    return items


def paired_table(items):
    lines = ["## Paired differences over cases", "", "| arm | difference | metric | Δ [95% CI] | better/worse |",
             "|---|---|---|---|---|"]
    for item in items:
        metric = "union Dice" if item["metric"] == "dice_union_present" else "Dice"
        lines.append("| {} | {} - {} | {} | {:+.3f} [{:+.3f}, {:+.3f}] | {}/{} |".format(
            item["arm"], item["first"], item["second"], metric, item["delta"], *item["ci95"],
            item["better"], item["worse"]))
    return "\n".join(lines)


def blocked_table(rows, arms):
    lines = ["## Relabels blocked by field_seen (one per slice and level)", "",
             "| arm | blocked | correct | level absent from the reference | wrong | correct ones |", "|---|---:|---:|---:|---:|---|"]
    for arm in arms:
        found = [(r["case"], b) for r in rows if r["arm"] == arm and r["mode"] == "field_seen" for b in r["blocked"]]
        count = {kind: sum(b["kind"] == kind for _, b in found) for kind in ("correct", "absent", "wrong")}
        names = sorted({f"{case} {b['level']}" for case, b in found if b["kind"] == "correct"})
        lines.append(f"| {arm} | {len(found)} | {count['correct']} | {count['absent']} | {count['wrong']} | "
                     f"{', '.join(names) or '-'} |")
    return "\n".join(lines)


def absent_table(rows, arms):
    lines = ["## Predicted levels that the reference of the case lacks", "",
             "Voxels in slices per mode; - = not predicted.", "",
             "| case | arm | level | " + " | ".join(MODES) + " |", "|---|---|---|" + "---:|" * len(MODES)]
    cells = {(r["case"], r["arm"], a["level"], r["mode"]): f"{a['voxels']} in {a['slices']}"
             for r in rows for a in r["absent_levels"]}
    for case, arm, level in sorted({key[:3] for key in cells}, key=lambda k: (arms.index(k[1]), k[0], k[2])):
        lines.append(f"| {case} | {arm} | {level} | "
                     + " | ".join(cells.get((case, arm, level, mode), "-") for mode in MODES) + " |")
    totals = [str(sum(key[1] == arm and key[3] == mode for key in cells)) for arm in arms for mode in MODES]
    for index, arm in enumerate(arms):
        lines.append(f"| all | {arm} | number of levels | "
                     + " | ".join(totals[index * len(MODES):(index + 1) * len(MODES)]) + " |")
    return "\n".join(lines)


def level_table(rows):
    lines = [f"## Levels corrected or broken (at least {100 * SHOWN:.0f}% of the level's reference voxels)", "",
             "wrong slices = slices in which the saved prediction gives this level another number.", "",
             "| case | arm | level | wrong slices | mostly as | mode | corrected % | broken % |",
             "|---|---|---|---:|---|---|---:|---:|"]
    for row in rows:
        if row["mode"] not in ("field", "field_seen", "majority", "count"):
            continue
        for item in row["levels"]:
            if max(item["corrected"], item["broken"]) >= SHOWN:
                lines.append(f"| {row['case']} | {row['arm']} | {item['level']} | {item['wrong_slices']}/{item['slices']} | "
                             f"{item['mostly_as'] or '-'} | {row['mode']} | {100 * item['corrected']:.1f} | "
                             f"{100 * item['broken']:.1f} |")
    return "\n".join(lines)


def labelled_slices(root, split):
    """The labelled training slices of one budget, augmented as in training."""
    inventory = json.loads(Path(split).read_text())
    cases = set(inventory["labeled_cases"])
    names = [name for name in _slice_names(root, "train") if _case_id(name) in cases]
    if not names or sorted(names) != sorted(inventory["labeled_files"]):
        raise ValueError(f"{split} does not match the training slices in {root}")
    return SpiderSliceDataset(root, "train", SIZE, names=names, augment=True, seed=PRIOR_SEED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--votes", metavar="ARM", help="arm whose saved predictions vote for all --arms (default: each its own)")
    parser.add_argument("--root-path", type=Path, help="slice_png_order folder (default: SPIDER_PNG_ROOT, else the config default)")
    parser.add_argument("--labeled-split", type=Path, help="label budget (default: <root-path>/../splits/pct10.json)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if (args.output / "report.md").exists():
        parser.error(f"{args.output} already holds a report")
    root = args.root_path or Path(expand(PNG_ROOT))
    split = args.labeled_split or root.parent / "splits/pct10.json"
    field, dataset = CaseField(), labelled_slices(root, split)
    prior = fit_field_prior(field, dataset, range(len(dataset)))
    if not prior["fitted"]:
        raise RuntimeError("Too few labelled slices to fit the field prior")
    found = {arm: {p.stem: p for p in (args.evaluation / arm / "predictions").glob("*.mha")} for arm in args.arms}
    voters = {p.stem: p for p in (args.evaluation / args.votes / "predictions").glob("*.mha")} if args.votes else {}
    cases = sorted(found[args.arms[0]])
    if not cases or any(sorted(paths) != cases for paths in found.values()):
        raise FileNotFoundError("Every arm needs saved predictions of the same cases (score.py without --no-predictions)")
    if args.votes and sorted(voters) != cases:
        raise FileNotFoundError(f"{args.votes} needs saved predictions of the same cases (score.py without --no-predictions)")
    labels = root.parent / "mha" / "valid" / "label"
    state = {key: value.clone() for key, value in field.state_dict().items()}
    tasks = [(state, labels / f"{case}.mha", {arm: found[arm][case] for arm in args.arms}, voters.get(case)) for case in cases]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for part in pool.map(run_case, tasks):
            rows += part
            print(part[0]["case"], *(f"{r['arm']}:{r['mode']}={100 * r['dice']:.2f}" for r in part), flush=True)
    table, text = summarize(rows, args.arms)
    curve = [judge_curve(rows, arm) for arm in args.arms]
    paired = paired_differences(rows, args.arms)
    counting = [judge_count(rows, arm) for arm in args.arms]
    text = "\n\n".join((text, count_table(counting, rows, args.arms), curve_table(curve), paired_table(paired), blocked_table(rows, args.arms),
                        absent_table(rows, args.arms), level_table(rows)))
    header = (f"# Case field on saved predictions\n\nPrior: {prior['slices']} fits of {prior['cases']} labelled cases; "
              f"given its tissue, a slice's own fitted curve gives the true level for {100 * prior['polynomial_level_agreement']:.2f}% "
              "of its labelled pixels.\n\n"
              f"Votes of the other slices: {f'saved labels of {args.votes}' if args.votes else 'saved labels of the corrected arm itself'}.\n\n"
              "field_seen was designed after the seed 42 result on these cases: exploratory on seed 42. "
              "Seeds 43 and 44 share the same validation cases.\n\n")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "rows.json", dict(prior=prior, summary=table, curve=curve, counting=counting, paired=paired, rows=rows,
                                               votes=args.votes, evaluation=str(args.evaluation.resolve())))
    (args.output / "report.md").write_text(header + text + "\n")
    print("\n" + header + text)


if __name__ == "__main__":
    main()
