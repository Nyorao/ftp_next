"""Does a seed's result follow its frozen A or what the student learned? Inference only, no training.

    python tools/cross_source.py --study 42=<study42> --study 43=<study43> --study 44=<study44> \
        --group pct10 --output-dir outputs/cross_source_pct10 \
        --geometry-manifest <spider>/spider_image_geometry_manifest.json

Every seed of JOINT-pos-TA has its own frozen A, and A enters twice: during training (reference
values, tissue anchor) and again at inference (probabilities of the reference slice and of
slices i-1/i+1, choice of the reference slice). This tool runs each trained student with the
valid cache of every seed's A. Student s with A of seed s is the published result and must
match its saved prediction and intersection counts by case and class. The extra source "mean" averages the probabilities
of all the A's and selects the reference slice from the average; it costs one forward pass per
A at deployment and makes seeds share a teacher, so it is an upper-bound check, not an arm.

report.md:

1. Dice, IoU, union Dice, HD95, ASSD and wrong level for every student (row) x source (column).
2. Two-way split of the 3x3 table without "mean": the share of the sum of squares that belongs
   to the source, to the student and to their interaction (own A versus foreign A included).
   Rule fixed before the first run (2026-12-29), for Dice and HD95 separately: a share of at
   least 50 % names the driver; otherwise "mixed". Pure noise gives 25 / 25 / 50 on average.
3. The same tables for single cases (--cases, default the four that carried the seed spread).
4. Change against the student's own A, paired over cases with a bootstrap 95 % CI.

Reading: "student" contains everything learned, including what the student took over from its own
A during training. A dominant student share therefore does not clear A; it only says that swapping
A at deployment cannot repair the seed. Valid split only. Finished cells in --output-dir are
reused when checkpoint, cache and geometry are unchanged.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools._studies import teacher_scores  # noqa: E402
from levelkey.cli.score import comparison_protocol, predict_case, scoring_metadata, verified_spacing  # noqa: E402
from levelkey.evaluation.scoring import aggregate, bootstrap, case_rows, tissue_and_confusion  # noqa: E402
from levelkey.evaluation.upsample import DEFAULT_UPSAMPLE  # noqa: E402
from levelkey.utils import file_hash, read_json, resolve_device, write_json  # noqa: E402

METRICS = {"dice": ("Dice %", 100), "iou": ("IoU %", 100),
           "dice_union_present": ("union Dice %", 100), "hd95_mm": ("HD95 mm", 1),
           "assd_mm": ("ASSD mm", 1), "conditional_wrong_level_percent": ("wrong level %", 1)}
RULE_METRICS, DRIVER_SHARE = ("dice", "hd95_mm"), 50
CASES = ("SPIDER_126", "SPIDER_170", "SPIDER_179", "SPIDER_186")
MEAN = "mean"


class MeanSource:
    """Average of several frozen-A caches with the interface that inference reads."""

    def __init__(self, caches):
        from levelkey.data.reference_cache import probability_statistics, select_reference
        self.caches = list(caches)
        self.manifest_hash = "+".join(c.manifest_hash for c in self.caches)
        self.selected = {case: select_reference([probability_statistics(self.read(name)) for name in names])
                         for case, names in self.caches[0].groups.items()}

    def read(self, name):
        return sum(cache.read(name) for cache in self.caches) / len(self.caches)


def load_sources(runs, dataset):
    """{seed: valid cache of that seed's frozen A}, each checked against its own teacher file."""
    from levelkey.data.reference_cache import ReferencePredictionCache
    sources = {}
    for seed, run in runs.items():
        cfg = read_json(run / "config.json")
        # Image hashes are checked once: all caches must list the same images.
        sources[seed] = ReferencePredictionCache(Path(cfg["reference_cache"]) / "valid", dataset,
                                                 file_hash(cfg["reference_teacher"]), verify_images=not sources)
    images = [{n: row["image_sha256"] for n, row in c.manifest["slices"].items()} for c in sources.values()]
    if any(other != images[0] for other in images[1:]):
        raise ValueError("The frozen-A caches were built from different images")
    if len({c.manifest["teacher_sha256"] for c in sources.values()}) != len(sources):
        raise ValueError("Two seeds use the same frozen A")
    sources[MEAN] = MeanSource(list(sources.values()))
    return sources


def check_protocol(runs):
    keys = ("labelnum", "root_path", "image_size", "reference_sources", "pseudo_anchor")
    configs = {seed: read_json(run / "config.json") for seed, run in runs.items()}
    for seed, cfg in configs.items():
        if str(cfg["seed"]) != seed:
            raise ValueError(f"{runs[seed]} was trained with seed {cfg['seed']}, given as {seed}")
        if cfg.get("reference_condition", "none") == "none":
            raise ValueError(f"{runs[seed]} reads no frozen A")
        cfg.setdefault("reference_sampling", "random")  # historical configs omit random
    if len({comparison_protocol(run)["split_sha256"] for run in runs.values()}) != 1:
        raise ValueError("Training or validation split differs between the seeds")
    first = next(iter(configs.values()))
    for key in (*keys, "labeled_cases", "reference_sampling"):
        if any(cfg.get(key) != first.get(key) for cfg in configs.values()):
            raise ValueError(f"{key} differs between the seeds")


def score_cell(model, dataset, records, source, manifest, device, batch_size):
    import SimpleITK as sitk
    import torch
    dataset.reference_cache = source
    indices = {name: i for i, name in enumerate(dataset.names)}
    cases = []
    with torch.inference_mode():
        for record in records:
            image = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(image)
            spacing, _ = verified_spacing(record, manifest, image)
            prediction = predict_case(model, dataset, indices, record, device, "teacher1", batch_size)[DEFAULT_UPSAMPLE]
            tissue, confusion = tissue_and_confusion(prediction, target)
            cases.append(dict(case=record["case"], classes=case_rows(prediction, target, spacing),
                              tissue_dice=tissue, confusion=confusion))
    return dict(aggregate(cases), selected={r["case"]: int(source.selected[r["case"]]) for r in records},
                counts={c["case"]: [[r["pred_voxels"], r["intersection_voxels"]] for r in c["classes"]] for c in cases})


def check_own(cell, saved_path, digest):
    """The student with its own A must give the saved score.py result; returns whether it was compared."""
    if not saved_path.is_file():
        return False
    saved = read_json(saved_path)
    if saved["checkpoint_sha256"] != digest:
        raise ValueError(f"{saved_path} scores another checkpoint")
    if saved["network"] != "teacher1" or saved["split"] != "valid" or saved["upsample"] != DEFAULT_UPSAMPLE:
        raise ValueError(f"{saved_path} uses a different score protocol")
    if sorted(c["case"] for c in saved["cases"]) != sorted(cell["counts"]):
        raise ValueError(f"{saved_path}: scored cases differ")
    for case in saved["cases"]:
        if [[r["pred_voxels"], r["intersection_voxels"]] for r in case["classes"]] != cell["counts"][case["case"]]:
            raise ValueError(f"{case['case']}: own-A prediction differs from {saved_path}")
    return True


def compute(runs, args):
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    device, manifest = resolve_device(args.device), read_json(args.geometry_manifest)
    cells, notes, sources, dataset, records = {}, [], None, None, None
    for student, run in runs.items():
        if args.only_student is not None and student != args.only_student:
            continue
        checkpoint = run / f"{args.checkpoint}.pt"
        digest = file_hash(checkpoint)
        model, cfg, _ = load_model(checkpoint, device)
        seed_everything(cfg)
        model.eval()
        if dataset is None:
            dataset, records = prepare_validation(cfg, split="valid")
            sources = load_sources(runs, dataset)
        if cfg.reference_teacher_sha256 != sources[student].manifest["teacher_sha256"]:
            raise ValueError(f"{checkpoint} and its own frozen A cache disagree")
        for name, source in sources.items():
            path = args.output_dir / "cells" / f"student{student}_A{name}.json"
            identity = dict(checkpoint_sha256=digest, source=source.manifest_hash, **scoring_metadata(manifest))
            cell = read_json(path) if path.is_file() else None
            if cell is None or cell["identity"] != identity:
                cell = dict(score_cell(model, dataset, records, source, manifest, device, cfg.eval_batch_size),
                            identity=identity)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, cell)
            if name == student:
                saved = teacher_scores(run.parents[1], args.checkpoint) / args.group / args.arm / "results.json"
                notes.append(f"student {student} with its own A: " + ("identical to its saved scores"
                             if check_own(cell, saved, digest) else "NOT compared, no saved scores"))
            cells[student, name] = cell
            print(f"student {student}, A of {name}: Dice {100 * cell['overall']['dice']:.2f}", flush=True)
        del model
    return cells, notes


# ------------------------------------------------------------------ report ---

def split_squares(matrix):
    """Shares (%) of source (columns), student (rows) and interaction; None when nothing varies."""
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all():
        return None
    grand = matrix.mean()
    row, column = matrix.mean(1) - grand, matrix.mean(0) - grand
    total = ((matrix - grand) ** 2).sum()
    if total < 1e-12:
        return None
    source = len(row) * (column ** 2).sum()
    student = len(column) * (row ** 2).sum()
    return dict(source=100 * source / total, student=100 * student / total,
                interaction=100 * (total - source - student) / total)


def driver(shares):
    if shares is None:
        return "-"
    if shares["source"] >= DRIVER_SHARE:
        return "frozen A at inference"
    return "what the student learned" if shares["student"] >= DRIVER_SHARE else "mixed"


def value_of(cell, metric, case=None):
    row = cell["overall"] if case is None else next(r for r in cell["per_case"] if r["case"] == case)
    return np.nan if row[metric] is None else METRICS[metric][1] * row[metric]


def number(value, sign=False):
    return "-" if not np.isfinite(value) else f"{value:{'+' if sign else ''}.2f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def matrix_tables(cells, seeds, metrics, case=None):
    rows, splits = [], []
    for metric in metrics:
        values = {key: value_of(cell, metric, case) for key, cell in cells.items()}
        rows += [[METRICS[metric][0], s, *(number(values[s, a]) + (" (own)" if a == s else "") for a in (*seeds, MEAN))]
                 for s in seeds]
        shares = split_squares([[values[s, a] for a in seeds] for s in seeds])
        own = [values[s, s] for s in seeds]
        shared = [values[s, MEAN] for s in seeds]
        splits.append([METRICS[metric][0], *(["-"] * 3 if shares is None else [f"{shares[k]:.0f}%" for k in shares]),
                       driver(shares) if metric in RULE_METRICS else "-",
                       number(np.std(own, ddof=1)), number(np.std(shared, ddof=1))])
    return (table(["metric", "student", *(f"A of {s}" for s in seeds), "mean of A"], rows)
            + table(["metric", "source", "student", "interaction", "driver", "SD, own A", "SD, mean of A"], splits))


def paired(cells, seeds):
    rows = []
    for metric in RULE_METRICS:
        for student in seeds:
            for source in (*seeds, MEAN):
                if source == student:
                    continue
                pairs = [(value_of(cells[student, source], metric, r["case"]),
                          value_of(cells[student, student], metric, r["case"]))
                         for r in cells[student, student]["per_case"]]
                delta = np.array([a - b for a, b in pairs if np.isfinite(a) and np.isfinite(b)])
                low, high = bootstrap(delta)
                rows.append([METRICS[metric][0], student, source, f"{delta.mean():+.2f} [{low:+.2f}, {high:+.2f}]",
                             f"{(delta > 0).sum()}/{(delta < 0).sum()}", str(len(delta))])
    return table(["metric", "student", "A replaced by", "change [95% CI]", "up/down", "cases"], rows)


def report(cells, seeds, notes, cases):
    lines = ["# Student x frozen A", "", *(f"- {n}" for n in notes),
             "- reference slice chosen by A, cases that differ from the first seed: "
             + ", ".join(f"{a}: {sum(cells[seeds[0], a]['selected'][c] != v for c, v in cells[seeds[0], seeds[0]]['selected'].items())}"
                         for a in (*seeds[1:], MEAN)), "",
             "## All cases", "", *matrix_tables(cells, seeds, METRICS)]
    known = {r["case"] for r in cells[seeds[0], seeds[0]]["per_case"]}
    for case in cases:
        if case in known:
            lines += [f"## {case}", "", *matrix_tables(cells, seeds, RULE_METRICS, case)]
    return "\n".join([*lines, "## Change against the student's own A", "", *paired(cells, seeds)])


def main(argv=None):
    from tools._studies import studies_by_seed, study_argument
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIRECTORY")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--arm", default="JOINT-pos-TA")
    parser.add_argument("--only-student", help="Compute one row. Rerun without this flag to combine cached rows.")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--geometry-manifest", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    studies = studies_by_seed(parser, args.study)
    if len(studies) < 2:
        parser.error("give at least two different seeds")
    if args.only_student is not None and args.only_student not in studies:
        parser.error("--only-student must be one of the supplied study seeds")
    runs = {seed: study / args.group / args.arm for seed, study in studies.items()}
    for run in runs.values():
        if not (run / "result.json").is_file() or read_json(run / "result.json")["status"] != "completed":
            parser.error(f"{run} has not completed training")
    check_protocol(runs)
    cells, notes = compute(runs, args)
    if args.only_student is not None:
        print(*notes, sep="\n")
        return
    protocol = (f"{args.group} / {args.arm} / {args.checkpoint}.pt / teacher1 / valid / {DEFAULT_UPSAMPLE}. "
                "Student denotes the downstream training seed. Only the inference cache changes within a row.")
    text = report(cells, list(runs), [protocol, *notes], args.cases)
    (args.output_dir / "report.md").write_text(text)
    print("\n" + text)
    print(f"Files: {args.output_dir}")


if __name__ == "__main__":
    main()
