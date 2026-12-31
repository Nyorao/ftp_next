"""Build the sealed grade table of one seed: image measures, matching scores, soft level proposals.

    python scripts/build_grade_cache.py --run <study43>/pct10/JOINT-pos-TA-K0 --output-dir <out>/seed43 --device cuda:0
    python scripts/build_grade_cache.py --run ... --output-dir <out>/seed43 --representations T G --hub <hf hub>   # later, CPU

Stage 1 (<out>/image, once per seed, GPU): the EMA teacher of the snapshot (step_8600.pt, the middle of 17,200
steps) labels every slice of the unlabelled training cases without augmentation; every disc is measured on its own
best five neighbouring slices of the original PNG. Stage 2 (one folder per table, CPU): the measures are matched to
the patients' gradings in 20 fixed splits by case, and neighbouring levels are proposed.

    S  the eight graded numbers        T  the same facts as an English sentence, frozen BiomedCLIP text tower
    G  the same facts as neutral codes, same tower     S-shuffle, T-shuffle  built with S and T: gradings of another case

Reads training images, their verified geometry, the gradings and the frozen predictions, and nothing else. Hidden
labels, valid and test files, alarm limits and earlier grade*.json / robust*.json are never opened; spacing comes
from the image manifest, not from a label header. Every folder is written once, closed with a manifest that names
the hash of each file, and made read-only. Judging is a separate program: tools/audit_grade_level.py.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import ExperimentConfig  # noqa: E402
from levelkey.data.grade_level import VERSION, check_maps  # noqa: E402
from levelkey.utils import file_hash, read_json, resolve_device, seed_everything, write_json  # noqa: E402
from tools import grade_level as gl  # noqa: E402

CODE = ("scripts/build_grade_cache.py", "tools/grade_level.py", "tools/level_order.py", "tools/level_grades.py",
        "tools/level_grades_robust.py", "tools/level_consistency.py", "tools/grading_gates.py", "tools/disc_prompts.py",
        "levelkey/data/level_ruler.py", "levelkey/data/tissue_anchor.py", "levelkey/data/grade_level.py")
RULES = {"splits": gl.SPLITS, "folds": gl.FOLDS, "window_along_mm": gl.ALONG, "window_back_mm": gl.BACK, "crossing_mm": gl.CROSS,
         "neighbouring_slices": gl.RUN, "slices_per_measure": gl.MIN_SLICES, "pca": gl.COMPONENTS, "common_discs": gl.MIN_COMMON,
         "joint": "log((votes + 1) / (all + 1)) + summed log-likelihood ratio", "alpha": "max(0, support - 0.5)"}


def seal(folder, manifest):
    """Record every file's hash, close the folder and make its files read-only."""
    files = {p.relative_to(folder).as_posix(): file_hash(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    write_json(folder / "manifest.json", {**manifest, "files": files, "complete": True})
    for path in folder.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    return file_hash(folder / "manifest.json")


def opened(folder):
    """Manifest of a sealed folder after checking every file in it."""
    manifest = read_json(folder / "manifest.json")
    if manifest.get("complete") is not True:
        raise ValueError(f"{folder} is not complete")
    for name, digest in manifest["files"].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f"{folder / name} changed after it was sealed")
    return manifest


def check_run(run, checkpoint, split_file=None):
    """(config, split, payload step) of a fixed-reference LevelKey run whose files match the declared budget."""
    import torch
    payload = torch.load(run / checkpoint, map_location="cpu", weights_only=True)
    cfg = ExperimentConfig.from_dict(payload["config"]).validate()
    if ExperimentConfig.from_dict(read_json(run / "config.json")).validate().to_dict() != cfg.to_dict():
        raise ValueError(f"{checkpoint} was not trained with {run / 'config.json'}")
    if (cfg.reference_sources != "case_neighbors" or cfg.reference_sampling != "fixed" or cfg.pseudo_anchor != "tissue"
            or cfg.pseudo_ruler != "none" or cfg.disc_alignment != "none" or cfg.detail_outlet or cfg.grade_level != "none"):
        raise ValueError(f"{run} is not the plain fixed-reference LevelKey arm (JOINT-pos-TA-K0 in the older studies)")
    split = read_json(run / "split.json")
    declared = read_json(split_file or Path(cfg.root_path).parent / "splits" / f"{run.parent.name}.json")
    if not split["case_disjoint_labeled_unlabeled"] or any(
            split[key] != declared[key] for key in ("labeled_cases", "labeled_files", "unlabeled_files")):
        raise ValueError(f"{run}: labelled or unlabelled files differ from the declared budget")
    return cfg, split, int(payload["step"])


def snapshot_labels(run, checkpoint, device, cases):
    """Yield (case, class [slice, AP, SI], accepted): the snapshot teacher as training gates it, no augmentation."""
    import torch
    from levelkey.data.case_context import verify_dataset_geometry
    from levelkey.data.dataset import SpiderSliceDataset
    from levelkey.data.reference_cache import ReferencePredictionCache
    from levelkey.data.tissue_anchor import tissue_probabilities
    from levelkey.data.volume import group_complete_slices
    from levelkey.inference.reference import iter_reference_logits
    from levelkey.training.engine import load_model
    from tools.level_consistency import accepted_pseudo_labels, train_cache
    model, cfg, _ = load_model(run / checkpoint, device)
    seed_everything(cfg)
    dataset = SpiderSliceDataset(cfg.root_path, "train", cfg.image_size, augment=False, seed=cfg.seed, slice_context=cfg.slice_context)
    verify_dataset_geometry(dataset, cfg.context_geometry_manifest)                 # slice order, axes and image bytes
    cache = ReferencePredictionCache(train_cache(vars(cfg)), dataset, cfg.reference_teacher_sha256)
    groups, index = group_complete_slices(dataset.names), {n: i for i, n in enumerate(dataset.names)}
    teacher = model.teachers[0].eval()
    with torch.inference_mode():
        for case in cases:
            names, labels, accepted = groups[case], [], []
            for start, logits in iter_reference_logits(teacher, len(names), lambda i: dataset.read_image(index[names[i]]),
                                                       lambda i: cache.read(names[i]), device, cfg.eval_batch_size,
                                                       reference_index=cache.selected[case]):
                for offset, value in enumerate(logits):
                    tissue = tissue_probabilities(cache.read(names[start + offset])).argmax(0)
                    label, use = accepted_pseudo_labels(value.float().softmax(0).cpu(), tissue, cfg)
                    labels.append(label.numpy())
                    accepted.append(use.numpy())
            yield case, np.stack(labels).astype(np.uint8), np.stack(accepted)
            print(f"seed {cfg.seed} {case}: predicted", flush=True)


def grid_spacing(record, size):
    """mm per (slice, SI, AP) of the training grid, from the verified IMAGE geometry."""
    from levelkey.data.geometry import sagittal_plan
    plan = sagittal_plan(record["verified_geometry"])
    (_, ap, si), spacing = plan["canonical_shape"], plan["canonical_spacing_mm"]
    return np.array([spacing[0], spacing[2] * si / size, spacing[1] * ap / size])


def build_image_stage(args, folder):
    from tools.level_grades import grid_images
    from tools.level_pseudo import ACCEPTED, upright_grid
    cfg, split, step = check_run(args.run, args.checkpoint, args.split_file)
    cases = sorted(split["unlabeled_cases"])
    geometry = read_json(cfg.context_geometry_manifest)
    records = {r["case"]: r for r in geometry["records"] if r["split"] == "train"}
    (folder / "labels").mkdir(parents=True)
    spacing = {c: grid_spacing(records[c], cfg.image_size) for c in cases}
    for case, label, accepted in snapshot_labels(args.run, args.checkpoint, resolve_device(args.device), cases):
        np.savez_compressed(folder / "labels" / f"{case}.npz", labels=upright_grid(label + ACCEPTED * accepted.astype(np.uint8)))
    table, measures = {}, {}
    for case, image in grid_images(vars(cfg), cases):
        with np.load(folder / "labels" / f"{case}.npz") as saved:
            row = gl.measure_case(image, (saved["labels"] % ACCEPTED).astype(np.int64), spacing[case])
        row.pop("places")
        if row["start"] is not None:
            measures[case] = row.pop("measures")
            row["votes"] = {str(s): v for s, v in row["votes"].items()}
        table[case] = dict(row, spacing_mm=spacing[case].tolist())
        print(f"seed {cfg.seed} {case}: measured", flush=True)
    np.savez_compressed(folder / "measures.npz", **measures)
    write_json(folder / "cases.json", table)
    return seal(folder, dict(
        version=VERSION, seed=cfg.seed, image_size=[cfg.image_size, cfg.image_size], axes="slice,SI,AP (row 0 cranial)",
        unlabeled_files=split["unlabeled_files"], cases=cases, run=str(args.run), root_path=cfg.root_path,
        snapshot=dict(file=args.checkpoint, step=step, sha256=file_hash(args.run / args.checkpoint)),
        reference_teacher_sha256=file_hash(cfg.reference_teacher), geometry_manifest=str(cfg.context_geometry_manifest),
        geometry_manifest_sha256=file_hash(cfg.context_geometry_manifest), rules=RULES,
        measures=[dict(name=n, unit=u) for n, u in gl.MEASURE_UNITS], unusual=gl.unusual_measures(measures),
        # A file header that names another spacing than the verified one; tools that read headers got these cases wrong.
        header_spacing_wrong=[c for c in cases if "spacing_xyz_mm" in records[c]["metadata_fields_requiring_correction"]],
        hidden_labels_read=0, code={name: file_hash(ROOT / name) for name in CODE}))


def representation(name, rows, hub):
    """({case: {level: vector}}, receipt) for S, T or G. The numbers and the text cover the same discs."""
    if name == "S":
        return rows, {"kind": "eight graded numbers", "fields": list(gl.FINDINGS)}
    from tools.disc_prompts import encode_sentences
    write = gl.medical_text if name == "T" else gl.neutral_text
    texts = {c: {level: write(row) for level, row in table.items()} for c, table in rows.items()}
    unique = sorted({t for table in texts.values() for t in table.values()})
    vectors, receipt = encode_sentences(hub, unique)
    if receipt["truncated"]:
        raise ValueError("The text tower would cut some sentences")
    code = dict(zip(unique, vectors.numpy().astype(np.float64)))
    return ({c: {level: code[t] for level, t in table.items()} for c, table in texts.items()},
            {"kind": "medical sentence" if name == "T" else "neutral codes", "template": gl.TEMPLATE_VERSION, "example": unique[0],
             "distinct_texts": len(unique), "generated_from": "the eight graded numbers; not a clinical report", **receipt})


def write_table(folder, common, image, matched, scores, levels, places_of):
    """One sealed cache: scores.npz, proposals.json and the maps of slices that have a proposal."""
    from levelkey.data.volume import group_complete_slices
    (folder / "maps").mkdir(parents=True)
    table, measures = image["table"], image["measures"]
    place = {c: i for i, c in enumerate(matched["cases"])}
    np.savez_compressed(folder / "scores.npz", **scores)
    slices, proposals, size = dict.fromkeys(common["unlabeled_files"]), {}, tuple(common["image_size"])
    own = scores["mismatch"] if "shuffle" in common["representation"] else scores["own"]
    for case, names in group_complete_slices(common["unlabeled_files"]).items():
        row = table[case]
        if case not in place:
            proposals[case] = dict(start=row["start"], alpha=0.0, offset=0, discs=[], pixels=0,
                                   reason=row["reason"] or "no complete grading row or no measured disc")
            continue
        p = gl.propose(row["start"], {int(s): v for s, v in row["votes"].items()}, own[:, place[case]],
                       np.isfinite(measures[case]).any(1), levels(case))
        pixels = 0
        if p["alpha"] > 0:
            label = image["labels"](case)
            maps = gl.proposal_maps(label, places_of(case, label), p)
            for i, name in enumerate(names):
                base, alt, alpha = (np.ascontiguousarray(m[i].T) for m in maps)     # back to the network's [AP, SI]
                if alpha.any():
                    check_maps(name, base, alt, alpha, size)
                    np.savez_compressed(folder / "maps" / f"{name}.npz", base=base, alt=alt, alpha=alpha)
                    slices[name] = file_hash(folder / "maps" / f"{name}.npz")
                    pixels += int((alpha > 0).sum())
            if not pixels:
                p["reason"] = "no pixel carries the voted level there"
        proposals[case] = dict(p, pixels=pixels)
    write_json(folder / "proposals.json", dict(cases=matched["cases"], offsets=gl.OFFSETS, proposals=proposals,
                                               folds=matched["folds"], partners=matched["partners"], fits=matched["fits"]))
    digest = seal(folder, dict(common, slices=slices))
    active = {c: p for c, p in proposals.items() if p["pixels"]}
    return dict(manifest_sha256=digest, active_cases=len(active), active_pixels=sum(p["pixels"] for p in active.values()),
                active={c: dict(offset=p["offset"], support=p["support"], alpha=p["alpha"], pixels=p["pixels"]) for c, p in active.items()},
                inactive=dict(Counter(p["reason"] for p in proposals.values() if not p["pixels"])))


def build_tables(args, names):
    from tools.grading_gates import find_gradings
    from tools.level_order import place_map
    from tools.level_pseudo import ACCEPTED
    folder = args.output_dir / "image"
    manifest = opened(folder)
    if manifest["code"] != {name: file_hash(ROOT / name) for name in CODE}:
        raise ValueError("The code changed since the image stage. Build the seed again in a new folder")
    with np.load(folder / "measures.npz") as saved:
        measures = {c: saved[c] for c in saved.files}
    table = read_json(folder / "cases.json")

    def labels(case):
        with np.load(folder / "labels" / f"{case}.npz") as saved:
            return (saved["labels"] % ACCEPTED).astype(np.int64)
    geometry = read_json(manifest["geometry_manifest"])
    patients = {r["case"]: str(int(r["patient_id"])) for r in geometry["records"] if r["split"] == "train"}
    path = find_gradings(args.gradings, geometry)
    rows, audit = gl.graded_rows(path, {c: patients[c] for c in manifest["cases"]})
    starts = {c: table[c]["start"] for c in measures}
    usable = {c: x for c, x in measures.items() if np.isfinite(x).any()}
    summary = {}
    for name in names:
        vectors, receipt = representation(name, rows, args.hub)
        matched = gl.cross_scores(usable, starts, vectors, project=name != "S")
        for shuffled in ((False, True) if name != "G" else (False,)):
            kind = f"{name}-shuffle" if shuffled else name
            common = {key: manifest[key] for key in ("version", "seed", "image_size", "unlabeled_files", "snapshot",
                                                     "reference_teacher_sha256", "geometry_manifest_sha256", "rules", "code")}
            common.update(representation=kind, axes="AP,SI", encoding=receipt, image_stage_sha256=file_hash(folder / "manifest.json"),
                          gradings=dict(path=str(path), sha256=file_hash(path), **audit), hidden_labels_read=0,
                          donors="one derangement inside every held-out fold, the same for S and T" if shuffled else None)
            keep = ("mismatch",) if shuffled else ("own", "usual", "other", "levels")
            levels = lambda case: [set(rows[p[case]]) if shuffled else set(rows[case]) for p in matched["partners"]]
            summary[kind] = write_table(args.output_dir / kind, common, dict(table=table, measures=measures, labels=labels), matched,
                                        {k: matched["scores"][k] for k in keep}, levels,
                                        lambda case, label: place_map(label, np.array(table[case]["spacing_mm"]))[0])
            print(f"seed {manifest['seed']} {kind}: {summary[kind]['active_cases']} cases, {summary[kind]['active_pixels']} pixels", flush=True)
    return summary, audit


def report(seed, summary, audit):
    lines = [f"# 分级候选表，种子 {seed}", "", "只由影像、几何清单、训练分级和中点教师预测得到，没有读取隐藏标签，因此这里没有对错。", "",
             f"可用的分级行 {audit['used']}。未使用：{json.dumps(audit['dropped'], ensure_ascii=False) or '无'}。"
             f"没有可用分级的病例 {len(audit['cases_without_rows'])} 例。", "",
             "| 表 | 有候选的病例 | 候选像素 | 病例（方向，稳定性，权重） | manifest SHA256 |", "| --- | ---: | ---: | --- | --- |"]
    for kind, row in summary.items():
        cases = "、".join(f"{c.split('_')[-1]}（{p['offset']:+d}，{p['support']:.2f}，{p['alpha']:.2f}）" for c, p in row["active"].items())
        lines.append(f"| {kind} | {row['active_cases']} | {row['active_pixels']} | {cases or '无'} | `{row['manifest_sha256']}` |")
    lines += ["", "没有候选的原因（病例数）：", ""] + [f"- {kind}：{json.dumps(row['inactive'], ensure_ascii=False)}" for kind, row in summary.items()]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="<study>/pct10/JOINT-pos-TA-K0")
    parser.add_argument("--checkpoint", default="step_8600.pt")
    parser.add_argument("--output-dir", type=Path, required=True, help="one folder per seed")
    parser.add_argument("--representations", nargs="+", choices=("S", "T", "G"), default=["S"])
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
    parser.add_argument("--split-file", type=Path, help="default: splits/<group>.json beside the PNG folder")
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub", help="local text tower, for T and G only")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    args.run, args.output_dir = args.run.resolve(), args.output_dir.resolve()
    for name in args.representations:
        if (args.output_dir / name).exists():
            raise FileExistsError(f"{args.output_dir / name} exists. A sealed table is never rewritten; use a new --output-dir")
    folder = args.output_dir / "image"
    if (folder / "manifest.json").is_file():
        manifest = opened(folder)
        if manifest["run"] != str(args.run) or manifest["snapshot"] != dict(manifest["snapshot"], file=args.checkpoint, sha256=file_hash(args.run / args.checkpoint)):
            raise ValueError(f"{folder} was built from another run or snapshot")
    elif folder.exists():
        raise FileExistsError(f"{folder} is incomplete. Look at it, move it away and start again")
    else:
        build_image_stage(args, folder)
    summary, audit = build_tables(args, args.representations)
    lines = report(read_json(folder / "manifest.json")["seed"], summary, audit)
    name = "tables_" + "_".join(args.representations)
    write_json(args.output_dir / f"{name}.json", dict(tables=summary, gradings=audit))
    (args.output_dir / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


if __name__ == "__main__":
    main()
