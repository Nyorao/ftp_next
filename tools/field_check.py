"""Zero-training check of the case field on predictions that already exist (CPU, a few minutes).

    python tools/field_check.py --evaluation <study>/evaluation/last_valid_offset_linear \
        --arms pct10/MT pct10/JOINT-pos-TA --output outputs/field_check_s42

Reads the predicted volumes that score.py saved (<evaluation>/<arm>/predictions/*.mha), keeps
every predicted tissue voxel, re-numbers each slice from the other slices of the same case and
scores the result. The prior of the field comes from the labelled training slices of --config.
Rows per arm:

  base         the saved prediction
  field        the case field (what LevelField does at inference)
  vote         control: same structures and same robust rule, but the other slices vote by
               their label at the same pixel instead of through a fitted curve
  field_gt     upper bound: the other slices vote with their reference labels (not deployable)

If field is not better than base, the inference half of the module has no value for that arm.
If vote matches field, the curve is unnecessary. The reference is read only for scoring and
for field_gt. Valid split only.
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
from levelfield.data.volume import layout_from_reference, reconstruct, volume_metrics  # noqa: E402
from levelfield.evaluation.upsample import decide  # noqa: E402
from levelfield.evaluation.numbering import numbering_metrics  # noqa: E402
from levelfield.evaluation.scoring import CATASTROPHIC_PERCENT, bootstrap, mean, tissue_and_confusion  # noqa: E402
from levelfield.models.field import CaseField  # noqa: E402
from levelfield.training.engine import fit_field_prior  # noqa: E402
from levelfield.utils import write_json  # noqa: E402

SIZE = 224
MODES = ("base", "field", "vote", "field_gt")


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


def renumber(field, labels, votes, use_vote=False):
    """New labels for every slice from the votes of the other slices; tissue is unchanged."""
    count, output = len(labels), labels.copy()
    for i in range(count):
        others = torch.tensor([j for j in range(count) if j != i], dtype=torch.long)
        if not len(others):
            continue
        posterior = field.infer(votes[others][None], (others - i)[None])
        scores = log_one_hot(labels[i:i + 1])
        if not use_vote:
            result = decide(field.number(scores, posterior)[0].exp(), True).numpy()
        else:
            result = same_pixel_vote(field, labels, i, posterior)
        output[i] = result
    return output


def same_pixel_vote(field, labels, i, posterior):
    chain_of = np.full(20, -1)
    chain_of[list(CHAIN_CLASS)] = np.arange(CHAIN_LENGTH)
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


def run_case(task):
    torch.set_num_threads(1)
    state, reference_path, predictions = task
    field = CaseField()
    field.load_state_dict(state)
    target = sitk.GetArrayFromImage(sitk.ReadImage(str(reference_path)))
    any_prediction = next(iter(predictions.values()))
    count = min(target.shape)
    axis, flip = layout_from_reference(target, count)
    truth = votes_of(field, to_slices(target, axis, flip))
    rows = []
    for arm, path in predictions.items():
        volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        if volume.shape != target.shape:
            raise ValueError(f"{path}: shape differs from the reference")
        labels = to_slices(volume, axis, flip)
        votes = votes_of(field, labels)
        results = {"base": labels, "field": renumber(field, labels, votes),
                   "vote": renumber(field, labels, votes, use_vote=True),
                   "field_gt": renumber(field, labels, truth)}
        for mode, value in results.items():
            restored = reconstruct([plane.T for plane in value], axis, flip, target.shape)
            classes = volume_metrics(restored, target, (1.0, 1.0, 1.0), surfaces=False)
            tissue, confusion = tissue_and_confusion(restored, target)
            rows.append(dict(case=Path(any_prediction).stem, arm=arm, mode=mode,
                             dice=mean(r["dice"] for r in classes),
                             dice_union_present=mean(r["dice_union_present"] for r in classes),
                             wrong_level=numbering_metrics(confusion)["conditional_wrong_level_percent"],
                             tissue=tissue, changed=float((value != labels).sum() / max(1, (labels > 0).sum()))))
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
    header = (f"# Case field on saved predictions\n\nPrior: {prior['slices']} fits of {prior['cases']} labelled cases; "
              f"given its tissue, a slice's own fitted curve gives the true level for {100 * prior['polynomial_level_agreement']:.2f}% "
              "of its labelled pixels.\n\n")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "rows.json", dict(prior=prior, summary=table, rows=rows,
                                               evaluation=str(args.evaluation.resolve())))
    (args.output / "report.md").write_text(header + text + "\n")
    print("\n" + header + text)


if __name__ == "__main__":
    main()
