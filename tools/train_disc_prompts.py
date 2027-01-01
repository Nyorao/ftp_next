"""Train matched CPU boundary heads using only the labeled cases of a for_next study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import disc_prompts as dp
from tools.edge_refiner import in_plane, normalise
from tools.grading_gates import find_gradings, read_gradings
from levelkey.data.volume import parse_name
from levelkey.utils import file_hash, read_json, write_json


def protocol(run):
    config = read_json(run / "config.json")
    split = read_json(run / "split.json")
    if not split["case_disjoint_labeled_unlabeled"] or not config.get("labeled_cases"):
        raise ValueError("This experiment requires whole-case supervision")
    if set(split["labeled_cases"]) != set(config["labeled_cases"]):
        raise ValueError("Run config and training inventory differ")
    manifest = read_json(config["context_geometry_manifest"])
    return config, split, manifest


def attributes(manifest, cases, split, path, seed, donors=None):
    """Fixed nine slots per case. Impute missing reports from training only, without a missingness flag."""
    ids = {r["case"]: str(r["patient_id"]) for r in manifest["records"]
           if r["split"] == split and r["case"] in cases}
    if set(ids) != set(cases):
        raise ValueError("Missing patient mapping")
    reports, _, _ = read_gradings(find_gradings(path, manifest), set(ids.values()))
    slots = np.full((len(cases), 9), -1, dtype=np.int64)
    for i, case in enumerate(cases):
        for level, row in reports.get(ids[case], {}).items():
            values = tuple(row[k] for k in dp.FIELDS)
            if 1 <= level <= 9 and values in dp.ATTRIBUTES:
                slots[i, level-1] = dp.ATTRIBUTES.index(values)
    missing = int((slots < 0).sum())
    if missing == slots.size:
        raise ValueError("No usable grades")
    if donors is None:
        if split != "train":
            raise ValueError("Imputation requires training grades")
        donors = [v[v >= 0].tolist() or slots[slots >= 0].tolist() for v in slots.T]
    rng = np.random.default_rng(seed)
    for j, values in enumerate(donors):
        unknown = slots[:, j] < 0
        slots[unknown, j] = rng.choice(values, int(unknown.sum()))
    return slots, donors, missing


def load_volume(folder, case):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(folder / f"{case}.mha")))


def training_points(root, row, files, prompts, repeats, seed):
    case = row["case"]
    geometry = row["verified_geometry"]
    axis = row["sagittal_plan"]["transpose_zyx_to_slice_ap_si"][0]
    count = geometry["size_xyz"][2-axis]
    indices = [(i, n) for c, i, n in files if c == case]
    if sorted(indices) != [(i, count) for i in range(count)]:
        raise ValueError(f"{case}: partial label budget")
    spacing = in_plane(geometry["spacing_xyz_mm"][::-1], axis)
    labels = load_volume(root / "label", case)
    image = load_volume(root / "image", case)
    if labels.shape != image.shape or list(labels.shape[::-1]) != geometry["size_xyz"]:
        raise ValueError(f"{case}: geometry mismatch")
    rng = np.random.default_rng(seed)
    result = []
    for gt, plane in zip(np.moveaxis(labels, axis, 0), np.moveaxis(image, axis, 0)):
        if not (gt >= 11).any():
            continue
        norm = normalise(plane)
        for _ in range(repeats):
            noisy = dp.jitter(gt, spacing, rng)
            sample = dp.points(norm, noisy, spacing)
            if sample is None:
                continue
            indices, level, features = sample
            # Binary tissue task. Do not train a level classifier.
            result.append((features, prompts[level.astype(int) - 11], (gt[indices] >= 11).astype(np.float32)))
    print(case, "training points", sum(len(x) for x, _, _ in result), flush=True)
    return result


def fit(features, codes, labels, bank, steps, seed):
    torch.manual_seed(seed)
    model = dp.DiscHead(features.size(1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        indices = torch.randint(len(labels), (1024,), generator=generator)
        logits = model(features[indices], bank[codes[indices]])
        loss = F.binary_cross_entropy_with_logits(logits, labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == steps:
            print(f"step={step}/{steps} loss={loss.item():.5f}", flush=True)
    return model.state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hub", type=Path, default=Path.home()/".cache/huggingface/hub")
    parser.add_argument("--gradings", type=Path)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    run = args.run.resolve()
    cfg, split, manifest = protocol(run)
    cases = sorted(split["labeled_cases"])
    slots, donors, missing = attributes(manifest, cases, "train", args.gradings, args.seed)
    vectors, info = dp.encode_prompts(args.hub)
    banks = dp.banks(vectors, args.seed)
    rows = {r["case"]: r for r in manifest["records"] if r["split"] == "train"}
    root = Path(cfg["root_path"]).parent / "mha/train"
    files = list(map(parse_name, split["labeled_files"]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(training_points, root, rows[c], files, slots[i], args.repeats, args.seed+i)
                for i, c in enumerate(cases)]
        samples = [sample for job in jobs for sample in job.result()]
    features, codes, labels = [torch.from_numpy(np.concatenate(column)) for column in zip(*samples)]
    del samples, jobs
    receipt = dict(run=str(run), split_sha256=file_hash(run/"split.json"), seed=args.seed,
                   cases=cases, slices=len(files), points=len(labels), imputed_slots=missing,
                   steps=args.steps, repeats=args.repeats, encoder=info, feature_count=features.size(1),
                   train_only=True, threshold=0.75)
    write_json(args.output/"training.json", receipt)
    heads = {}
    for name, bank in banks.items():
        print("training", name, features.shape, flush=True)
        heads[name] = fit(features, codes, labels, bank, args.steps, args.seed)
    torch.save(dict(format="disc_prompts_v1", heads=heads, banks=banks, donors=donors, receipt=receipt),
               args.output/"heads.pt")
    print("completed", args.output, flush=True)


if __name__ == "__main__":
    main()
