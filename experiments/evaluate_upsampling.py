"""Paired, inference-only comparison of how 224-grid predictions are upsampled.

Same checkpoint, same logits, same native-volume metrics as
``freqssl/evaluation.py``; only the step from network-grid probabilities to
native slices changes. No training, valid split only (test is refused).

Variants (see experiments/resolution_ceiling.py for the GT-only ceilings):
  V1_floor_nearest    argmax, torch 'nearest' up: the repo's evaluation. With
                      --verify (default) it must equal evaluate_volumes exactly.
  V2_nearest_logit    softmax, bilinear (align_corners=False) up, argmax.
  V5_aligned_nearest  argmax, then each native pixel takes the network pixel whose
                      training-label sampling position floor(j*in/out) is nearest.
  V6_aligned_logit    softmax, linear interpolation through those positions, argmax.
  V7_offset_logit     softmax, linear interpolation with one constant offset
                      correction (mean offset of those sampling positions).

Usage (one or more checkpoints; ARM:SEED=PATH, step-6000 last.pt as before):
  python experiments/evaluate_upsampling.py \
    --run A:42=outputs/case_reference_20261112/screen/A/last.pt \
    --run A:43=outputs/case_reference_followup_20261116/training/seed43/A/last.pt \
    --run A:44=outputs/case_reference_followup_20261116/training/seed44/A/last.pt \
    --run JOINT:42=outputs/reference_joint_20261127/training/seed42/JOINT-pos/last.pt \
    --run JOINT:43=outputs/reference_joint_20261127/training/seed43/JOINT-pos/last.pt \
    --run JOINT:44=outputs/reference_joint_20261127/training/seed44/JOINT-pos/last.pt \
    --output-dir outputs/upsampling_paired_20261202
Send back report.md (results.json and per_case.csv are optional).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image
from torch.nn import functional as F

from freqssl.engine import load_model, seed_everything, write_json
from freqssl.evaluation import anatomical_diagnostics, evaluate_volumes, prepare_validation
from freqssl.context_cache import iter_cached_logits
from freqssl.reference_metrics import numbering_metrics
from spider_volume import aggregate_cases, reconstruct, volume_metrics
from resolution_ceiling import aligned_linear_matrix, aligned_nearest_index, offset_linear_matrix

VARIANTS = ("V1_floor_nearest", "V2_nearest_logit", "V5_aligned_nearest",
            "V6_aligned_logit", "V7_offset_logit")
DISCS = range(11, 20)
CATASTROPHIC_PERCENT = 5.0  # conditional wrong-level, as pre-registered for the reference studies


def parse_run(text):
    try:
        key, path = text.split("=", 1)
        arm, seed = key.split(":", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--run must be ARM:SEED=PATH, got {text!r}")
    if not arm or not seed or not path:
        raise argparse.ArgumentTypeError(f"--run must be ARM:SEED=PATH, got {text!r}")
    return arm, seed, Path(path)


def case_logits(model, dataset, indices, record, device, network, batch_size):
    """Copy of freqssl.evaluation._context_case_slices that keeps the logits.

    Returns [(logits[C,h,w] float32 cpu, (rows, cols) of the transposed PNG)].
    """
    if network in ("teacher1", "teachers_mean"):
        backbone = model.teachers[0]
    elif network in ("student1", "students_mean"):
        backbone = model.students[0]
    else:
        raise ValueError(f"Unavailable single-network context prediction: {network}")
    names = record["slice_names"]

    def read(index):
        return dataset.read_image(indices[names[index]])

    options = ({"read_position": lambda i: dataset.positions[names[i]]}
               if dataset.context_position == "relative" else {})
    if getattr(backbone, "reference_condition", "none") != "none":
        from freqssl.reference_inference import iter_reference_logits
        cache = dataset.reference_cache
        iterator = iter_reference_logits(backbone, len(names), read, lambda i: cache.read(names[i]),
                                         device, batch_size, reference_index=cache.selected[record["case"]])
    else:
        iterator = iter_cached_logits(backbone, len(names), read, device, batch_size, **options)
    out = []
    for start, logits in iterator:
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite context logits")
        for offset, value in enumerate(logits):
            with Image.open(dataset.root / "image" / names[start + offset]) as image:
                shape = image.size  # (W, H) == shape of the transposed tensors
            out.append((value.float().cpu(), shape))
    if len(out) != len(names):
        raise ValueError(f"{record['case']}: {len(out)} logits for {len(names)} slices")
    return out


class Upsampler:
    def __init__(self, device):
        self.device, self.cache = device, {}

    def matrix(self, kind, n_native, n_small):
        key = (kind, n_native, n_small)
        if key not in self.cache:
            fn = {"aligned_linear": aligned_linear_matrix, "offset_linear": offset_linear_matrix}[kind]
            self.cache[key] = torch.as_tensor(fn(n_native, n_small), dtype=torch.float32, device=self.device)
        return self.cache[key]

    def index(self, n_native, n_small):
        key = ("aligned_nearest", n_native, n_small)
        if key not in self.cache:
            self.cache[key] = torch.as_tensor(aligned_nearest_index(n_native, n_small), device=self.device)
        return self.cache[key]

    def separable(self, kind, probabilities, shape):
        rows = self.matrix(kind, shape[0], probabilities.shape[-2])
        cols = self.matrix(kind, shape[1], probabilities.shape[-1])
        return torch.einsum("ij,cjk,lk->cil", rows, probabilities, cols)

    def __call__(self, logits, shape):
        """Return {variant: uint8 native slice in PNG layout (H, W)}."""
        logits = logits.to(self.device)
        labels = logits.argmax(0).float()[None, None]
        out = {}
        # V1 replicates freqssl/evaluation.py line by line.
        out["V1_floor_nearest"] = F.interpolate(labels, size=shape, mode="nearest")[0, 0]
        probabilities = logits.softmax(0)
        out["V2_nearest_logit"] = F.interpolate(probabilities[None], size=shape, mode="bilinear",
                                                align_corners=False)[0].argmax(0)
        rows, cols = self.index(shape[0], logits.shape[-2]), self.index(shape[1], logits.shape[-1])
        out["V5_aligned_nearest"] = labels[0, 0][rows][:, cols]
        out["V6_aligned_logit"] = self.separable("aligned_linear", probabilities, shape).argmax(0)
        out["V7_offset_logit"] = self.separable("offset_linear", probabilities, shape).argmax(0)
        return {k: v.cpu().numpy().astype(np.uint8).T.copy() for k, v in out.items()}


def disc_mean(case_rows):
    values = [row["dice"] for case in case_rows for row in case["classes"]
              if row["class_id"] in DISCS and row["dice"] is not None]
    return 100.0 * float(np.mean(values)) if values else None


def evaluate_run(path, network, root_path, device, verify):
    model, cfg, payload = load_model(path, device)
    if root_path:
        cfg.root_path = root_path
    seed_everything(cfg)
    if cfg.slice_context == "none":
        raise ValueError("Only context (three-slice) checkpoints are supported")
    network = network or cfg.primary_network
    dataset, records = prepare_validation(cfg, split="valid")
    indices = {name: index for index, name in enumerate(dataset.names)}
    upsample = Upsampler(device)
    cases = {v: [] for v in VARIANTS}
    model.eval()
    with torch.inference_mode():
        for record in records:
            slices = {v: [] for v in VARIANTS}
            for logits, shape in case_logits(model, dataset, indices, record, device, network,
                                             cfg.eval_batch_size):
                for variant, value in upsample(logits, shape).items():
                    slices[variant].append(value)
            reference = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(reference)
            spacing = tuple(reversed(reference.GetSpacing()))
            for variant in VARIANTS:
                prediction = reconstruct(slices[variant], record["slice_axis"],
                                         record["undo_vertical_flip"], record["array_shape_zyx"])
                cases[variant].append({"case": record["case"],
                                       "classes": volume_metrics(prediction, target, spacing, surfaces=False),
                                       "anatomy": anatomical_diagnostics(prediction, target)})
            print(f"  {record['case']}", flush=True)
    verified = None
    if verify:
        official = evaluate_volumes(model, dataset, records, device, networks=[network],
                                    batch_size=cfg.eval_batch_size)[network]
        mine = aggregate_cases(cases["V1_floor_nearest"])
        if official["per_case"] != mine["per_case"]:
            raise AssertionError("V1 does not reproduce evaluate_volumes; do not trust this run")
        verified = True
    result = {"checkpoint": str(Path(path).resolve()), "step": payload["step"], "network": network,
              "image_size": cfg.image_size, "verified_v1_equals_evaluate_volumes": verified, "variants": {}}
    for variant in VARIANTS:
        agg = aggregate_cases(cases[variant])
        per_case = []
        for row, case in zip(agg["per_case"], cases[variant]):
            wrong = numbering_metrics(case["anatomy"]["confusion_gt_rows_pred_columns"])
            per_case.append({"case": row["case"], "dice": 100.0 * row["dice"],
                             "dice_union_present": 100.0 * row["dice_union_present"],
                             "disc_dice": disc_mean([case]),
                             "conditional_wrong_level_percent": wrong["conditional_wrong_level_percent"]})
        result["variants"][variant] = {
            "dice": 100.0 * agg["overall"]["dice"],
            "dice_union_present": 100.0 * agg["overall"]["dice_union_present"],
            "disc_dice": disc_mean(cases[variant]),
            "catastrophic_cases": sum(1 for r in per_case if (r["conditional_wrong_level_percent"] or 0)
                                      > CATASTROPHIC_PERCENT),
            "per_class": [{"class_id": r["class_id"], "class_name": r["class_name"],
                           "dice": None if r["dice"] is None else 100.0 * r["dice"]} for r in agg["per_class"]],
            "per_case": per_case}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def bootstrap(values, draws=10000, seed=0):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def write_report(out, runs):
    arms = defaultdict(dict)
    for (arm, seed), result in runs.items():
        arms[arm][seed] = result
    lines = ["# 放大方式的配对推理比较（valid，零训练）", "",
             "同一检查点、同一 logits，只改“网络网格 → 原生切片”这一步。V1 = 现有评估"
             "（已与 evaluate_volumes 逐例核对）。区间 = 先在病例内平均各种子的差值，再按病例 bootstrap"
             "（10000 次），不含训练间方差；但这里比较的是同一检查点，本来就没有训练噪声。", "",
             "## 每个检查点", "",
             "| 组 | 种子 | 变体 | 主 Dice % | union % | 椎间盘 Dice % | 灾难性错号例数 |",
             "|---|---|---|---:|---:|---:|---:|"]
    for arm in sorted(arms):
        for seed in sorted(arms[arm]):
            for variant in VARIANTS:
                v = arms[arm][seed]["variants"][variant]
                disc = "—" if v["disc_dice"] is None else f"{v['disc_dice']:.2f}"
                lines.append(f"| {arm} | {seed} | {variant} | {v['dice']:.3f} | {v['dice_union_present']:.3f} | "
                             f"{disc} | {v['catastrophic_cases']} |")
    lines += ["", "## 相对 V1 的配对差值（按组汇总种子）", "",
              "| 组 | 变体 | 主 Dice Δpp [95% CI] | 逐种子 | union Δpp [95% CI] | 椎间盘 Δpp |",
              "|---|---|---|---|---|---:|"]
    for arm in sorted(arms):
        seeds = sorted(arms[arm])
        for variant in VARIANTS[1:]:
            cells = {}
            for metric in ("dice", "dice_union_present", "disc_dice"):
                per_case = defaultdict(list)
                for seed in seeds:
                    base = {r["case"]: r[metric] for r in arms[arm][seed]["variants"]["V1_floor_nearest"]["per_case"]}
                    for r in arms[arm][seed]["variants"][variant]["per_case"]:
                        if r[metric] is not None and base[r["case"]] is not None:
                            per_case[r["case"]].append(r[metric] - base[r["case"]])
                cells[metric] = (bootstrap([np.mean(v) for v in per_case.values()]) if per_case
                                 else (float("nan"),) * 3)
            per_seed = " / ".join(f"{arms[arm][s]['variants'][variant]['dice'] - arms[arm][s]['variants']['V1_floor_nearest']['dice']:+.2f}"
                                  for s in seeds)
            d, u, disc = cells["dice"], cells["dice_union_present"], cells["disc_dice"]
            lines.append(f"| {arm} | {variant} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {per_seed} | "
                         f"{u[0]:+.3f} [{u[1]:+.3f}, {u[2]:+.3f}] | "
                         f"{'—' if np.isnan(disc[0]) else f'{disc[0]:+.2f}'} |")
    if len(arms) > 1:
        lines += ["", "## 组间差是否随放大方式改变", "",
                  "| 变体 | " + " | ".join(f"{a} 主 Dice %" for a in sorted(arms)) + " |",
                  "|---|" + "---:|" * len(arms)]
        for variant in VARIANTS:
            means = [np.mean([arms[a][s]["variants"][variant]["dice"] for s in arms[a]]) for a in sorted(arms)]
            lines.append(f"| {variant} | " + " | ".join(f"{m:.3f}" for m in means) + " |")
    lines += ["", "## 怎么读", "",
              "- 某个变体在所有组、所有种子上都为正，且区间不跨 0，就可以作为新的评估管线；它对所有组同样适用，不是方法贡献。",
              "- 拿回的量与 `resolution_ceiling.py` 中同名变体的上限比较，可以看出网络离“完美复现训练标签”还有多远。",
              "- 灾难性错号 = 条件错号率 > 5% 的病例数，与参考片实验同一口径；放大方式不应改变它，若改变要单独看。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=parse_run, action="append", required=True, help="ARM:SEED=checkpoint")
    parser.add_argument("--network", default=None, help="default: the checkpoint's primary network")
    parser.add_argument("--root-path", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-verify", action="store_true", help="skip the V1 == evaluate_volumes check")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    keys = [(arm, seed) for arm, seed, _ in args.run]
    if len(set(keys)) != len(keys):
        parser.error("duplicate ARM:SEED")
    device = (torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise FileExistsError(out / "results.json")
    runs = {}
    for arm, seed, path in args.run:
        print(f"{arm} seed {seed}: {path}", flush=True)
        runs[(arm, seed)] = evaluate_run(path, args.network, args.root_path, device, not args.no_verify)
    write_json(out / "results.json", {f"{arm}:{seed}": value for (arm, seed), value in runs.items()})
    with open(out / "per_case.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "seed", "variant", "case", "dice", "dice_union_present", "disc_dice",
                         "conditional_wrong_level_percent"])
        for (arm, seed), result in runs.items():
            for variant, value in result["variants"].items():
                for r in value["per_case"]:
                    writer.writerow([arm, seed, variant, r["case"], r["dice"], r["dice_union_present"],
                                     r["disc_dice"], r["conditional_wrong_level_percent"]])
    write_report(out, runs)
    print(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
