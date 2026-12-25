"""Can the current teacher tell how much of a pixel a tissue covers? Zero training, valid only.

    python tools/area_fraction_check.py --checkpoint "$STUDY/pct10/JOINT-pos-TA/last.pt" \
        --output-dir outputs/area_fraction_check_pct10_s42 --device cuda:0

On the 224 grid the correct answer at the rim of a thin disc is a fraction, not 0 or 1. The
"area pseudo label" idea turns teacher decisions on a finer grid into a lower and an upper bound
of that fraction. This check asks, before any training code exists, whether (1) mixed pixels are
lost by today's thresholds, (2) the plain teacher probability already is a good fraction, (3) a
finer grid interpolated from it adds anything, and (4) if not, how much error the best simple estimate
leaves, i.e. whether a teacher that sees a larger image could still be worth training.

Truth       Native valid labels averaged over the footprint of each network pixel, per tissue
            (background, vertebra, canal, disc). Training labels were sampled with torch
            ``nearest`` (floor), so a network pixel describes the place it was sampled from; the
            footprint is centred there (the constant offset of offset_linear), not on the image
            pixel.
Estimates   hard         argmax tissue as 0/1
            probability  teacher tissue probability read directly as the fraction (plain control)
            calibrated   probability ** g, renormalised; g chosen without the scored case
            esl          classes up to cumulative probability 0.95, renormalised (ESL, ICCV 2023)
            fine2, fine4 probabilities interpolated to a 2x / 4x grid, argmax there, averaged back
Bounds      A fine cell counts as certain under today's thresholds (foreground 0.80, background
            0.95), applied to tissue probabilities. Lower bound = share of cells certain to be the
            tissue, upper bound = lower bound + share of uncertain cells.
Error       Half the summed absolute difference over the four tissues (0 = exact, 1 = all wrong),
            averaged within a case, then over cases. Intervals resample cases (10,000 draws).
Pixels      band   within one pixel of a predicted tissue change: chosen without the labels and
                   without favouring any estimate; used for the decision
            mixed  two tissues hold >= 0.90 of the probability, each >= 0.05, and certain pixels
                   of both lie within two pixels: what the training rule would pick
            disc   the part of the band that touches a predicted disc

CRITERIA and decide() were written before any real result; do not edit them after seeing one.
On synthetic discs with blurred teachers (3) never held: interpolation adds no new information, so
expect it to fail. (4) only measures room; it is no evidence that a larger input would use it.

Limits. Numbering is ignored (tissues only). A teacher that really sees a larger image is not
tested. The teacher learned hard labels, so one
trained on area labels may behave differently. The tissue anchor is not applied when counting
discarded pixels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_upsampling import bootstrap, case_logits
from levelkey.data.dataset import _read_transposed
from levelkey.evaluation.upsample import floor_index
from levelkey.evaluation.volumes import prepare_validation
from levelkey.training.engine import load_model
from levelkey.utils import file_hash, resolve_device, seed_everything, write_json

CRITERIA = {
    "mixed_precision_min": 0.70,      # flagged pixels whose true largest tissue share is <= 0.95
    "discarded_mixed_min": 0.05,      # flagged but rejected pixels / accepted foreground pixels
    "soft_gain_min": 0.20,            # error reduction of the plain probability against hard
    "fine_gain_min": 0.10,            # error reduction of fine2 against the best simple estimate
    "remaining_error_min": 0.50,      # error of the best simple estimate / error of hard
    "bound_coverage_min": 0.90,       # truth within the 2x bounds, tolerance 0.05
    "bound_width_max": 0.50,          # mean width of the 2x bounds
}
TISSUES = ("background", "vertebra", "canal", "disc")
TISSUE = torch.tensor([0] + [1] * 9 + [2] + [3] * 9)
GAMMAS = (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0)
SIMPLE = ("hard", "probability", "calibrated", "esl")
ESTIMATES = SIMPLE + ("fine2", "fine4")
POPULATIONS = ("band", "mixed", "disc")
FACTORS = (2, 4)
MIXED = 0.05
ESL_MASS = 0.95


# ------------------------------------------------------------------ geometry ---

def footprint_matrix(n_native, n_small):
    """(n_small, n_native) box averages of the native pixels under each network pixel.

    Network pixel j was labelled from native index floor(j * s), on average j * s - delta, whose
    centre is at j * s - delta + 0.5. Its footprint is the box of width s around that point, cut at
    the image border."""
    scale = n_native / n_small
    j = np.arange(n_small)
    delta = float(np.mean(j * scale - floor_index(n_native, n_small)))
    left = (j * scale - delta + 0.5 - scale / 2)[:, None]
    i = np.arange(n_native)
    weights = np.clip(np.minimum(left + scale, i + 1) - np.maximum(left, i), 0.0, None)
    return weights / weights.sum(1, keepdims=True)


def refine_matrix(n_small, factor):
    """(factor * n_small, n_small) linear interpolation at the subpixel centres of each pixel."""
    offsets = (np.arange(factor) + 0.5) / factor - 0.5
    c = np.clip((np.arange(n_small)[:, None] + offsets).reshape(-1), 0.0, n_small - 1.0)
    j0 = np.minimum(np.floor(c).astype(np.int64), n_small - 1)
    j1 = np.minimum(j0 + 1, n_small - 1)
    weights = np.zeros((len(c), n_small))
    np.add.at(weights, (np.arange(len(c)), j0), 1.0 - (c - j0))
    np.add.at(weights, (np.arange(len(c)), j1), c - j0)
    return weights


class Grids:
    """Cached float32 matrices on the CPU."""
    def __init__(self):
        self.cache = {}

    def get(self, build, *key):
        full = (build.__name__, *key)
        if full not in self.cache:
            self.cache[full] = torch.as_tensor(build(*key), dtype=torch.float32)
        return self.cache[full]

    def apply(self, build, values, rows, cols):
        """values [C, H, W] resampled with one matrix per axis; rows and cols are their arguments."""
        return torch.einsum("ij,cjk,lk->cil", self.get(build, *rows), values, self.get(build, *cols))


# ----------------------------------------------------------------- estimates ---

def to_tissue(values):
    """Sum a [20, H, W] class map into [4, H, W]."""
    out = values.new_zeros((4, *values.shape[1:]))
    return out.index_add_(0, TISSUE, values)


def one_hot(labels, count=4):
    return F.one_hot(labels.long(), count).permute(2, 0, 1).float()


def pool(values, factor):
    return F.avg_pool2d(values[None], factor)[0]


def esl(probabilities, mass=ESL_MASS):
    """Smallest set of top classes whose cumulative probability reaches ``mass``, renormalised."""
    values, order = probabilities.sort(dim=0, descending=True)
    keep = values.cumsum(0) - values < mass
    kept = torch.zeros_like(probabilities).scatter_(0, order, values * keep)
    return kept / kept.sum(0, keepdim=True)


def certain(values, confidence, background_confidence):
    """Accepted pixels of today's rule; index 0 is background."""
    top, label = values.max(0)
    return torch.where(label == 0, top >= background_confidence, top >= confidence), label


def dilate(mask, radius):
    return F.max_pool2d(mask.float()[None], 2 * radius + 1, stride=1, padding=radius)[0] > 0


def slice_measures(probabilities, native, grids, confidence, background_confidence):
    """All estimates, masks and counts of one slice.

    ``probabilities`` [20, h, w] on the network grid and ``native`` labels, both transposed."""
    shape = probabilities.shape[1:]
    tissue = to_tissue(probabilities)
    native = one_hot(TISSUE[native.long()])
    truth = grids.apply(footprint_matrix, native, (native.shape[1], shape[0]), (native.shape[2], shape[1]))
    label = tissue.argmax(0)
    estimates = {"hard": one_hot(label), "probability": tissue, "esl": to_tissue(esl(probabilities))}
    for gamma in GAMMAS:
        powered = tissue.clamp_min(1e-12) ** gamma
        estimates[f"gamma{gamma}"] = powered / powered.sum(0, keepdim=True)
    bounds = {}
    for factor in FACTORS:
        fine = grids.apply(refine_matrix, tissue, (shape[0], factor), (shape[1], factor))
        accepted, fine_label = certain(fine, confidence, background_confidence)
        estimates[f"fine{factor}"] = pool(one_hot(fine_label), factor)
        lower = pool(one_hot(fine_label) * accepted, factor)
        width = 1.0 - lower.sum(0)
        inside = ((truth >= lower - 0.05) & (truth <= lower + width + 0.05)).all(0)
        bounds[factor] = (inside, width)
    errors = {name: 0.5 * (value - truth).abs().sum(0) for name, value in estimates.items()}

    present = dilate(one_hot(label), 1)
    band = present.sum(0) > 1
    core, core_label = certain(tissue, confidence, background_confidence)
    near = dilate(one_hot(core_label) * core, 2)
    top, order = tissue.topk(2, dim=0)
    mixed = ((top.sum(0) >= 0.90) & (top[1] >= MIXED)
             & near.gather(0, order[:1])[0] & near.gather(0, order[1:])[0])
    masks = {"band": band, "mixed": mixed, "disc": band & present[3]}
    accepted, class_label = certain(probabilities, confidence, background_confidence)
    truly_mixed = truth.max(0).values <= 1.0 - MIXED
    counts = {"flagged": mixed.sum(), "flagged_true": (mixed & truly_mixed).sum(),
              "flagged_discarded": (mixed & ~accepted).sum(),
              "accepted_foreground": (accepted & (class_label != 0)).sum(),
              "truly_mixed": truly_mixed.sum(), "truly_mixed_discarded": (truly_mixed & ~accepted).sum()}
    return errors, bounds, masks, {name: int(value) for name, value in counts.items()}


class CaseTotals:
    def __init__(self, case):
        self.case, self.sums, self.pixels, self.counts = case, {}, {p: 0 for p in POPULATIONS}, {}

    def add(self, errors, bounds, masks, counts):
        columns = dict(errors)
        for factor, (inside, width) in bounds.items():
            columns[f"coverage{factor}"], columns[f"width{factor}"] = inside.float(), width
        names = list(columns)
        stacked = torch.stack([columns[name] for name in names]).double()
        for population, mask in masks.items():
            self.pixels[population] += int(mask.sum())
            for name, value in zip(names, stacked[:, mask].sum(1).tolist()):
                key = (population, name)
                self.sums[key] = self.sums.get(key, 0.0) + value
        for name, value in counts.items():
            self.counts[name] = self.counts.get(name, 0) + value

    def row(self):
        means = {population: {name: value / self.pixels[population]
                              for (p, name), value in self.sums.items() if p == population}
                 for population in POPULATIONS if self.pixels[population]}
        return {"case": self.case, "pixels": self.pixels, "counts": self.counts, "means": means}


# ------------------------------------------------------------------ decision ---

def calibrate(rows, population):
    """Add the leave-one-case-out calibrated error to each row; return the chosen powers."""
    table = np.array([[row["means"][population][f"gamma{g}"] for g in GAMMAS] for row in rows])
    chosen = {}
    for k, row in enumerate(rows):
        others = np.delete(table, k, axis=0)
        best = int(np.argmin((others if len(others) else table).mean(0)))
        row["means"][population]["calibrated"] = float(table[k, best])
        chosen[row["case"]] = GAMMAS[best]
    return chosen


def compare(rows, population, name, base):
    a = np.array([row["means"][population][name] for row in rows])
    b = np.array([row["means"][population][base] for row in rows])
    difference, low, high = bootstrap(a - b)
    return {"name": name, "base": base, "gain": float(1.0 - a.mean() / b.mean()) if b.mean() else 0.0,
            "difference": difference, "low": low, "high": high, "better_cases": int((a < b).sum())}


def summarise(rows):
    """Case means per population, and the numbers the criteria use."""
    summary = {"populations": {}, "calibration": {}}
    for population in POPULATIONS:
        used = [row for row in rows if population in row["means"]]
        if not used:
            continue
        summary["calibration"][population] = calibrate(used, population)
        names = [*ESTIMATES, *(f"{kind}{factor}" for factor in FACTORS for kind in ("coverage", "width"))]
        means = {name: float(np.mean([row["means"][population][name] for row in used])) for name in names}
        best = min(SIMPLE, key=means.get)
        summary["populations"][population] = {
            "cases": len(used), "pixels": sum(row["pixels"][population] for row in used), "means": means,
            "best_simple": best,
            "comparisons": [compare(used, population, "probability", "hard"),
                            compare(used, population, "fine2", best),
                            compare(used, population, "fine4", best)],
            "remaining": means[best] / means["hard"] if means["hard"] else 0.0}
    total = {name: sum(row["counts"][name] for row in rows) for name in rows[0]["counts"]}
    ratio = lambda a, b: total[a] / total[b] if total[b] else 0.0
    summary["counts"] = total
    summary["mixed_precision"] = ratio("flagged_true", "flagged")
    summary["discarded_mixed"] = ratio("flagged_discarded", "accepted_foreground")
    summary["truly_mixed_discarded"] = ratio("truly_mixed_discarded", "truly_mixed")
    return summary


def decide(summary):
    """Apply CRITERIA to the band pixels. Returns the passed checks and one of four outcomes."""
    band = summary["populations"]["band"]
    soft, fine = band["comparisons"][:2]
    checks = {
        "problem": summary["mixed_precision"] >= CRITERIA["mixed_precision_min"]
        and summary["discarded_mixed"] >= CRITERIA["discarded_mixed_min"],
        "soft": soft["gain"] >= CRITERIA["soft_gain_min"] and soft["high"] < 0,
        "fine": fine["gain"] >= CRITERIA["fine_gain_min"] and fine["high"] < 0
        and band["means"]["coverage2"] >= CRITERIA["bound_coverage_min"]
        and band["means"]["width2"] <= CRITERIA["bound_width_max"],
        "room": band["remaining"] >= CRITERIA["remaining_error_min"]}
    outcome = "stop"
    if checks["problem"]:
        outcome = next((name for name, check in (("bounds", "fine"), ("highres", "room"), ("soft", "soft"))
                        if checks[check]), "stop")
    return checks, outcome


OUTCOMES = {
    "bounds": "继续：插值得到的 2 倍网格已经比最好的简单估计更准。下一步先训练只换面积标签的实验臂，再比较上下限伪标签和 ESL 式软标签。",
    "highres": "创新点未定：插值得到的细网格没有用，但最好的简单估计也还留下一半以上的误差。教师直接看更高分辨率的图像能否补上，零训练检查回答不了，需要训练。",
    "soft": "创新点不成立：教师概率已经够用，剩下的误差不到硬标签的一半。可以把普通软标签当作工程改进来试，不写成创新。",
    "stop": "停止面积伪标签：混合像素不够多或判不准，或者没有一种估计明显更准。有标注病例上改用面积标签是另一个问题，不受此结论影响。",
}
LABELS = {"hard": "硬标签", "probability": "教师概率直接当占比", "calibrated": "教师概率，校准后",
          "esl": "ESL 式软标签", "fine2": "2 倍网格汇总", "fine4": "4 倍网格汇总"}
PLACES = {"band": "边界带（用于判定）", "mixed": "规则选出的混合像素", "disc": "边界带中靠近椎间盘的部分"}


def report(result):
    summary, checks = result["summary"], result["checks"]
    band = summary["populations"]["band"]
    soft, fine = band["comparisons"][:2]
    word = lambda passed: "通过" if passed else "未通过"
    change = lambda c: f"{'低' if c['gain'] >= 0 else '高'} {abs(c['gain']):.1%}"
    interval = lambda c: f"{c['difference']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}]"
    lines = ["# 面积伪标签零训练检查", "", f"**{OUTCOMES[result['outcome']]}**", "",
             f"检查点 `{result['checkpoint']}`，第 {result['step']} 步，{result['network']}，"
             f"{len(result['cases'])} 例 valid。标准在看到结果前写定。", "",
             "## 判定", "", "| 问题 | 标准 | 结果 | 判定 |", "|---|---|---|---|",
             f"| 混合像素判得准吗，丢得多吗 | 判准比例 ≥ {CRITERIA['mixed_precision_min']:.0%}，且被丢弃数 ≥ "
             f"已接受前景的 {CRITERIA['discarded_mixed_min']:.0%} | {summary['mixed_precision']:.1%}，"
             f"{summary['discarded_mixed']:.1%} | {word(checks['problem'])} |",
             f"| 教师概率直接当占比，比硬标签准吗 | 误差低 ≥ {CRITERIA['soft_gain_min']:.0%}，差值区间上界 < 0 | "
             f"{change(soft)}，{interval(soft)} | {word(checks['soft'])} |",
             f"| 2 倍网格比最好的简单估计（{LABELS[fine['base']]}）准吗 | 误差低 ≥ {CRITERIA['fine_gain_min']:.0%}，"
             f"差值区间上界 < 0；真值落在上下限内 ≥ {CRITERIA['bound_coverage_min']:.0%}，平均宽度 ≤ "
             f"{CRITERIA['bound_width_max']:.2f} | {change(fine)}，{interval(fine)}；"
             f"{band['means']['coverage2']:.1%}，{band['means']['width2']:.2f} | {word(checks['fine'])} |",
             f"| 最好的简单估计还留下多少误差 | 剩余误差 ≥ 硬标签的 {CRITERIA['remaining_error_min']:.0%} | "
             f"{band['remaining']:.1%} | {word(checks['room'])} |", "",
             "第一项不过就停。第一项通过后，依次看第三、第四、第二项，由最先通过的一项决定结论。", "",
             "## 占比误差", "", "误差为四种组织占比绝对差之和的一半，0 为完全正确。先在病例内平均，再对病例平均。", "",
             "| 估计方法 | " + " | ".join(PLACES[p] for p in summary["populations"]) + " |",
             "|---|" + "---:|" * len(summary["populations"])]
    for name in ESTIMATES:
        lines.append(f"| {LABELS[name]} | " + " | ".join(
            f"{value['means'][name]:.4f}" for value in summary["populations"].values()) + " |")
    lines += ["", "## 上下限", "", "| 网格 | 像素 | 真值在范围内 | 平均宽度 |", "|---|---|---:|---:|"]
    for factor in FACTORS:
        for population, value in summary["populations"].items():
            lines.append(f"| {factor} 倍 | {PLACES[population]} | {value['means'][f'coverage{factor}']:.1%} | "
                         f"{value['means'][f'width{factor}']:.2f} |")
    lines += ["", "## 局限", "",
              f"- 真实的混合像素中，现有阈值丢掉 {summary['truly_mixed_discarded']:.1%}（没有计入组织锚定）。",
              "- 只看四种组织的占比，不看编号对错。",
              "- 细网格由 224 网格的概率插值得到。教师直接看更高分辨率图像的做法没有测到，第四项只说明还有没有空间。",
              "- 教师用硬标签训练。换成面积标签训练后，结果可能不同。", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------- run ---

@torch.inference_mode()
def run(checkpoint, device, network=None, root_path=None):
    model, cfg, payload = load_model(checkpoint, device)
    if root_path:
        cfg.root_path = root_path
    seed_everything(cfg)
    if cfg.slice_context == "none":
        raise ValueError("Only three-slice checkpoints (A, JOINT-pos, JOINT-pos-TA) are supported")
    network = network or cfg.primary_network
    dataset, records = prepare_validation(cfg, split="valid")
    indices = {name: index for index, name in enumerate(dataset.names)}
    model.eval()
    grids, rows = Grids(), []  # case_logits returns CPU tensors; the readouts stay there
    for record in records:
        totals = CaseTotals(record["case"])
        slices = case_logits(model, dataset, indices, record, device, network, cfg.eval_batch_size)
        for name, (logits, shape) in zip(record["slice_names"], slices):
            native = _read_transposed(dataset.root / "label" / name, torch.long)
            if tuple(native.shape) != tuple(shape):
                raise ValueError(f"Image/label shape mismatch for {name}")
            totals.add(*slice_measures(logits.softmax(0), native, grids,
                                       cfg.confidence, cfg.background_confidence))
        rows.append(totals.row())
        print(f"  {record['case']}", flush=True)
    summary = summarise(rows)
    if "band" not in summary["populations"]:
        raise ValueError("The teacher predicts no tissue boundary on any valid case")
    checks, outcome = decide(summary)
    return {"checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": file_hash(checkpoint),
            "step": payload["step"], "network": network, "split": "valid",
            "confidence": cfg.confidence, "background_confidence": cfg.background_confidence,
            "criteria": CRITERIA, "checks": checks, "outcome": outcome, "summary": summary, "cases": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--network", choices=("teacher1", "student1"))
    parser.add_argument("--root-path")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if (out / "results.json").exists():
        raise FileExistsError(out / "results.json")
    result = run(args.checkpoint, resolve_device(args.device), args.network, args.root_path)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "results.json", result)
    (out / "report.md").write_text(report(result), encoding="utf-8")
    print(f"wrote {out / 'report.md'}")
    return result


if __name__ == "__main__":
    main()
