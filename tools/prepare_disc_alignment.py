"""Prepare train-only E1 targets and replay three frozen TA snapshots, without updates."""
import argparse
import csv
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from levelkey.config import ExperimentConfig
from levelkey.data.dataset import build_training_data
from levelkey.data.provenance import SPLIT_FIELDS
from levelkey.inference.predictor import load_single_network
from levelkey.training.augment import aligned_cutmix
from levelkey.training.disc_alignment import disc_regions, load_targets
from levelkey.utils import file_hash, read_json, seed_everything, write_json
from tools.grading_gates import find_gradings, number


def grade_tables(split, manifest, path):
    groups = [sorted(split[k]) for k in ("labeled_cases", "unlabeled_cases")]
    cases = set(groups[0] + groups[1])
    ids = {int(r["patient_id"]): r["case"] for r in manifest["records"]
           if r["split"] == "train" and r["case"] in cases}
    if set(ids.values()) != cases or not split["case_disjoint_labeled_unlabeled"]:
        raise ValueError("Expected disjoint train cases with unique patient mappings")
    values = {c: [set() for _ in range(5)] for c in cases}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            case = ids.get(number(row["Patient"]))
            if case is None:
                continue
            level = number(row["IVD label"])
            if level in range(201, 206):
                level -= 200
            if level in range(1, 6):
                values[case][int(level)-1].add(number(row["Pfirrman grade"]))
    grades = {c: [int(next(iter(g))) if len(g) == 1 and next(iter(g)) in range(1, 6) else 0
                  for g in values[c]] for c in sorted(cases)}
    shuffled = {c: row.copy() for c, row in grades.items()}
    rng = np.random.default_rng(42)
    audit = []
    for group, pool in zip(("labeled", "unlabeled"), groups):
        for j in range(5):
            valid = [c for c in pool if grades[c][j]]
            if len(valid) < 2:
                raise ValueError(f"Cannot derange {group} level {j+1}")
            # One random cycle, no patient maps to itself. Repeated grades can coincide.
            order = rng.permutation(valid).tolist()
            for c, donor in zip(order, order[1:] + order[:1]):
                shuffled[c][j] = grades[donor][j]
            audit.append(dict(group=group, level=j+1, usable=len(valid), missing=len(pool)-len(valid),
                              changed=sum(grades[c][j] != shuffled[c][j] for c in valid)))
    return grades, shuffled, audit


def prototype(x):
    x = x.astype(np.float64) - x.astype(np.float64).mean(0)
    x /= np.sqrt(np.square(x).sum(1).mean())
    eig, u = np.linalg.eigh(x @ x.T)
    p = (u * np.sqrt(eig.clip(0))) @ u.T
    if not np.isfinite(p).all() or not np.allclose(pdist(p), pdist(x), atol=1e-10, rtol=0):
        raise ValueError("Prototype distances changed")
    return p.tolist()


def prototypes(folder):
    info = read_json(folder / "templates.json")
    words = ["one", "two", "three", "four", "five"]
    expected = {
        "word": [f"Sagittal T2 MRI of an intervertebral disc with Pfirrmann grade {g}." for g in words],
        "generic_words": [f"The item is rated grade {g}." for g in words],
    }
    if any(info["prompts"][k] != v for k, v in expected.items()):
        raise ValueError("Unexpected prompt text or grade order")
    random = np.random.default_rng(42).standard_normal((5, 512))
    random /= np.linalg.norm(random, axis=1, keepdims=True)
    with np.load(folder / "vectors.npz") as vectors:
        banks = dict(O=prototype(np.arange(1, 6)[:, None]), M=prototype(vectors["word"]),
                     G=prototype(vectors["generic_words"]), R=prototype(random))
    distances = {k: pdist(x) for k, x in banks.items()}
    comparisons = {}
    for a, b in combinations(banks, 2):
        x, y = distances[a], distances[b]
        comparisons[a + "_" + b] = dict(pearson=np.corrcoef(x, y)[0, 1],
            spearman=spearmanr(x.round(10), y.round(10))[0], rms=np.sqrt(np.mean((x-y)**2)),
            max_abs=np.max(np.abs(x-y)))
    return banks, dict(distances={k: squareform(v).tolist() for k, v in distances.items()},
                       comparisons=comparisons, prompts=expected, encoder_revision=info["revision"],
                       vectors_sha256=file_hash(folder / "vectors.npz"))


def clipping(rows, limit):
    x = np.array([r["grad_norm_s1"] for r in rows])
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing or invalid gradient norms")
    return dict(steps=len(x), limit=limit, clipped=int((x > limit).sum()), rate=float((x > limit).mean()),
                p95=np.quantile(x, .95), maximum=x.max())


def sources(rows):
    result = dict(batches=len(rows), mixed=sum(r["mixed"] for r in rows))
    counts = []
    for group in ("labeled", "unlabeled"):
        cases = [c for r in rows for c in r[group]["cases"]]
        counts.append([len(r[group]["cases"]) for r in rows])
        result[group] = dict(cases=len(set(cases)), slices=len(cases),
                             discs=sum(r[group]["discs"] for r in rows),
                             grades=np.sum([r[group]["grades"] for r in rows], axis=0).tolist())
    total = np.sum(counts, axis=0)
    result["empty"] = int((total == 0).sum())
    result["labeled_weight_share"] = float(np.mean(np.array(counts[0])[total > 0] / total[total > 0])) if total.any() else None
    return result


@torch.inference_mode()
def replay(run, cfg, device, original):
    dataset, sampler, split = build_training_data(cfg)
    if any(original[k] != split[k] for k in SPLIT_FIELDS):
        raise ValueError("Training or validation inventory differs from the source run")
    grades, _ = load_targets(cfg, split)
    results, all_rows = {}, []
    for epoch in (40, 100, 180):
        start = epoch * len(sampler)
        path = run / f"step_{start}.pt"
        model, saved, receipt = load_single_network(path, device, "teacher1")
        if (receipt["checkpoint_step"] != start or saved.seed != cfg.seed
                or model.backbone.reference_teacher_sha256 != split["reference_conditioning"]["teacher_sha256"]):
            raise ValueError("Unexpected replay checkpoint")
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        rows = []
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)
        for i, batch in enumerate(loader):
            unlabeled = ~batch["is_labeled"]
            x = batch["image"][unlabeled].to(device)
            ref = {k: batch["reference_"+k][unlabeled].to(device) for k in
                   ("image", "probabilities", "si", "valid", "neighbor_image", "neighbor_probabilities", "neighbor_valid")}
            teacher = model.backbone(x, reference=ref).softmax(1)
            seed = cfg.seed + (start+i) * 104729
            _, _, _, mix = aligned_cutmix(x, teacher, seed+17, cfg.cutmix_probability, return_routing=True)
            _, _, _, stats = disc_regions(batch, teacher, bool(mix.any()), grades)
            rows.append(stats)
        results[str(epoch+1)] = dict(checkpoint_sha256=file_hash(path), **sources(rows))
        print("Replay epoch", epoch+1, results[str(epoch+1)], flush=True)
        all_rows.extend(rows)
    return dict(epochs=results, total=sources(all_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--gradings", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run, study = args.run.resolve(), args.study.resolve()
    cfg = ExperimentConfig.from_dict(read_json(run/"config.json")).validate()
    split = read_json(run/"split.json")
    if cfg.disc_alignment != "none" or read_json(run/"result.json")["status"] != "completed":
        raise ValueError("Start from a completed TA baseline")
    seed_everything(cfg)
    geometry = read_json(cfg.context_geometry_manifest)
    grades, shuffled, audit = grade_tables(split, geometry, find_gradings(args.gradings, geometry))
    banks, distances = prototypes(args.vectors)
    with (run/"metrics.jsonl").open() as stream:
        rows = [r for r in map(json.loads, stream) if r["kind"] == "train"]
    if [r["step"] for r in rows] != list(range(1, cfg.max_steps+1)):
        raise ValueError("Historical gradient log incomplete")
    clips = {name: clipping(rows[a:b], cfg.grad_clip) for name, a, b in
             (("all", 0, None), ("off", 0, 1800), ("ramp", 1800, 3000), ("full", 3000, None))}
    study.mkdir(parents=True, exist_ok=False)
    table = study/"targets.json"
    write_json(table, dict(version=1, grades=grades, shuffled=shuffled, prototypes=banks,
                          labeled_cases=sorted(split["labeled_cases"]), unlabeled_cases=sorted(split["unlabeled_cases"])))
    print("Shuffle", audit, "clipping", clips, flush=True)
    pinned = dict(disc_targets=str(table), disc_targets_sha256=file_hash(table))
    aux = replace(cfg, disc_alignment="O", **pinned).validate()
    source = replay(run, aux, torch.device(args.device), split)
    for arm in ("B", "O", "O-shuffle", "M", "G", "R"):
        output = study/"pct10"/arm
        options = {} if arm == "B" else dict(disc_alignment=arm, **pinned)
        new = replace(cfg, output_dir=str(output), **options).validate()
        write_json(study/"configs"/f"{arm}.json", new.to_dict())
    write_json(study/"preflight.json", dict(source_run=str(run), matrices=distances, shuffle=audit,
                                           clipping=clips, replay=source, **pinned))
    print("Completed preflight", source["total"], flush=True)


if __name__ == "__main__":
    main()
