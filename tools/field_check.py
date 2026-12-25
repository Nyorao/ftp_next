"""Zero-training check of the case field on predictions that already exist (CPU, a few minutes).

    python tools/field_check.py --evaluation <study>/evaluation/last_valid_offset_linear \
        --arms pct10/MT pct10/JOINT-pos-TA --output outputs/field_check_s42

Reads the predicted volumes that score.py saved (<evaluation>/<arm>/predictions/*.mha), keeps
every predicted tissue voxel, re-numbers each slice from the other slices of the same case and
scores the result. The prior of the field comes from the labelled training slices of --config.
Rows per arm:

  base         the saved prediction
  field        the case field (what LevelField does at inference)
  majority     control for the curve: the field's rule with the same structures, override
               strength and uncertainty; only the expected chain position differs. It is the most
               frequent level of that tissue at the structure's pixels in the other slices,
               instead of the fitted curve. Without any such vote the slice keeps its level.
  vote         weak control, kept for comparison with earlier reports: changes a level only if
               the other slices are almost unanimous, so it says nothing about the curve
  field_gt     upper bound: the other slices vote with their reference labels (not deployable)

If field is not better than base, the inference half of the module has no value for that arm.

Is the curve needed? Read field - majority, paired main Dice over cases (rule fixed on
2026-12-25, before majority was run on real predictions; field itself was already known):

  curve supported       95% CI above 0, and without the case that favours it most still
                        above 0 with a mean of at least 0.10 points
  rests on one case     95% CI above 0, but not the rest: repeat on another seed first
  curve not needed      mean <= 0: a majority vote does the same
  not shown             anything else: do not claim the curve

The second table lists, per case, the levels that were corrected or broken. The reference is
read only for scoring and for field_gt. Valid split only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelfield.anatomy import CHAIN_CLASS, CHAIN_LENGTH, DISC, VERTEBRA, chain_mass  # noqa: E402
from levelfield.config import load_config  # noqa: E402
from levelfield.data.dataset import build_training_data  # noqa: E402
from levelfield.data.volume import CLASS_NAMES, layout_from_reference, reconstruct, volume_metrics  # noqa: E402
from levelfield.evaluation.upsample import decide  # noqa: E402
from levelfield.evaluation.numbering import numbering_metrics  # noqa: E402
from levelfield.evaluation.scoring import CATASTROPHIC_PERCENT, bootstrap, mean, tissue_and_confusion  # noqa: E402
from levelfield.models.field import CaseField  # noqa: E402
from levelfield.training.engine import fit_field_prior  # noqa: E402
from levelfield.utils import write_json  # noqa: E402

SIZE = 224
MODES = ("base", "field", "majority", "vote", "field_gt")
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


def renumber(field, labels, votes, rule="field"):
    """New labels for every slice from the votes of the other slices; tissue is unchanged."""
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
            result = same_pixel_vote(field, labels, i, posterior)
        else:
            result = same_strength(field, labels, i, posterior, scores, majority_position)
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


def same_strength(field, labels, i, posterior, scores, position_of):
    """CaseField.number for one slice with the expected chain position given by position_of."""
    result = labels[i].copy()
    if float(posterior["mass"][0]) < 1:
        return result
    outlier = float(posterior["outlier"][0])
    tissue = np.zeros(labels[i].shape, np.int64)
    tissue[(labels[i] >= 1) & (labels[i] <= 9)], tissue[labels[i] >= 11] = VERTEBRA, DISC
    mean_field, variance = (v[0].numpy() for v in field.coordinate(posterior, *labels[i].shape))
    chain = chain_mass(scores.exp())[0].numpy().astype(np.float64)
    others = np.delete(chain_index()[labels], i, 0)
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
            result[inside] = CHAIN_CLASS[2 * int(score.argmax()) + parity]
    return result


def same_pixel_vote(field, labels, i, posterior):
    chain_of = chain_index()
    outlier, result = float(posterior["outlier"][0]), labels[i].copy()
    tissue = np.zeros(labels[i].shape, np.int64)
    tissue[(labels[i] >= 1) & (labels[i] <= 9)], tissue[labels[i] >= 11] = VERTEBRA, DISC
    mean_field, _ = field.coordinate(posterior, *labels[i].shape)
    parts = field.structures(tissue, mean_field[0].numpy())
    others = np.delete(chain_of[labels], i, 0)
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


def run_case(task):
    torch.set_num_threads(1)
    state, reference_path, predictions = task
    field = CaseField()
    field.load_state_dict(state)
    target = sitk.GetArrayFromImage(sitk.ReadImage(str(reference_path)))
    any_prediction = next(iter(predictions.values()))
    count = min(target.shape)
    axis, flip = layout_from_reference(target, count)
    reference = to_slices(target, axis, flip)
    truth = votes_of(field, reference)
    rows = []
    for arm, path in predictions.items():
        volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        if volume.shape != target.shape:
            raise ValueError(f"{path}: shape differs from the reference")
        labels = to_slices(volume, axis, flip)
        votes = votes_of(field, labels)
        results = {"base": labels, "field": renumber(field, labels, votes),
                   "majority": renumber(field, labels, votes, "majority"),
                   "vote": renumber(field, labels, votes, "vote"),
                   "field_gt": renumber(field, labels, truth)}
        for mode, value in results.items():
            restored = reconstruct([plane.T for plane in value], axis, flip, target.shape)
            classes = volume_metrics(restored, target, (1.0, 1.0, 1.0), surfaces=False)
            tissue, confusion = tissue_and_confusion(restored, target)
            rows.append(dict(case=Path(any_prediction).stem, arm=arm, mode=mode,
                             dice=mean(r["dice"] for r in classes),
                             dice_union_present=mean(r["dice_union_present"] for r in classes),
                             wrong_level=numbering_metrics(confusion)["conditional_wrong_level_percent"],
                             tissue=tissue, levels=level_changes(labels, value, reference),
                             changed=float((value != labels).sum() / max(1, (labels > 0).sum()))))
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


def level_table(rows):
    lines = [f"## Levels corrected or broken (at least {100 * SHOWN:.0f}% of the level's reference voxels)", "",
             "wrong slices = slices in which the saved prediction gives this level another number.", "",
             "| case | arm | level | wrong slices | mostly as | mode | corrected % | broken % |",
             "|---|---|---|---:|---|---|---:|---:|"]
    for row in rows:
        if row["mode"] not in ("field", "majority"):
            continue
        for item in row["levels"]:
            if max(item["corrected"], item["broken"]) >= SHOWN:
                lines.append(f"| {row['case']} | {row['arm']} | {item['level']} | {item['wrong_slices']}/{item['slices']} | "
                             f"{item['mostly_as'] or '-'} | {row['mode']} | {100 * item['corrected']:.1f} | "
                             f"{100 * item['broken']:.1f} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/levelfield.yaml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if (args.output / "report.md").exists():
        parser.error(f"{args.output} already holds a report")
    cfg = load_config(args.config)
    field = CaseField()
    dataset, _, _ = build_training_data(cfg)
    prior = fit_field_prior(field, dataset, range(cfg.labelnum))
    if not prior["fitted"]:
        raise RuntimeError("Too few labelled slices to fit the field prior")
    found = {arm: {p.stem: p for p in (args.evaluation / arm / "predictions").glob("*.mha")} for arm in args.arms}
    cases = sorted(found[args.arms[0]])
    if not cases or any(sorted(paths) != cases for paths in found.values()):
        raise FileNotFoundError("Every arm needs saved predictions of the same cases (score.py without --no-predictions)")
    labels = Path(cfg.root_path).parent / "mha" / "valid" / "label"
    state = {key: value.clone() for key, value in field.state_dict().items()}
    tasks = [(state, labels / f"{case}.mha", {arm: found[arm][case] for arm in args.arms}) for case in cases]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for part in pool.map(run_case, tasks):
            rows += part
            print(part[0]["case"], *(f"{r['arm']}:{r['mode']}={100 * r['dice']:.2f}" for r in part), flush=True)
    table, text = summarize(rows, args.arms)
    curve = [judge_curve(rows, arm) for arm in args.arms]
    text = "\n\n".join((text, curve_table(curve), level_table(rows)))
    header = (f"# Case field on saved predictions\n\nPrior: {prior['slices']} fits of {prior['cases']} labelled cases; "
              f"given its tissue, a slice's own fitted curve gives the true level for {100 * prior['polynomial_level_agreement']:.2f}% "
              "of its labelled pixels.\n\n")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "rows.json", dict(prior=prior, summary=table, curve=curve, rows=rows,
                                               evaluation=str(args.evaluation.resolve())))
    (args.output / "report.md").write_text(header + text + "\n")
    print("\n" + header + text)


if __name__ == "__main__":
    main()
