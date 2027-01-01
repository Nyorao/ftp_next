"""Is the outlet's gain its own edge correction, or extra training of the main network? No training.

    python tools/outlet_bypass.py --study outputs/detail_outlet_6k_seed43 --device cuda:0

Run after scripts/run_detail_outlet.py has written report.md. Scores the outlet arm's checkpoints
once more with the outlet taken out (the same weights, the main network's own 224 output, teacher1,
V7, native 3D) and puts three results side by side:

    K0          the matched control                                   (already scored)
    bypassed    weights of the outlet arm, outlet removed             (this script)
    outlet      weights of the outlet arm as trained                  (already scored)

    outlet - K0 = (outlet - bypassed)  the correction itself, edges only
                + (bypassed - K0)      what the added 448 losses did to the main network

Limits: the main network was trained together with the outlet, so the first part is what the outlet
adds to this network, not what it would add to K0. One seed, 21 cases, case bootstrap.

Rule fixed on 2027-01-01, before any result (last.pt, seed 43, Dice):
  outlet - bypassed at least +0.5 with its case interval above 0   the correction works: seed 44 is worth running
  anything else                                                    the gain is not the outlet's: stop the outlet
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.evaluation.scoring import aggregate, case_rows, paired_rows, tissue_and_confusion  # noqa: E402
from levelkey.utils import file_hash, read_json, resolve_device, write_json  # noqa: E402
from tools.outlet_gap import CONTROL, OUTLET, WATCH, parts  # noqa: E402

UPSAMPLE, NETWORK, MARGIN = "offset_linear", "teacher1", 0.5
METRICS = ("dice", "disc_dice", "hd95_mm", "assd_mm", "conditional_wrong_level_percent")
BYPASSED = "bypassed"


def scored(study, group, checkpoint, arm):
    path = study / "evaluation" / f"{checkpoint}_valid_{UPSAMPLE}" / group / arm / "results.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: wait until run_detail_outlet.py has written report.md")
    return read_json(path)


def bypass(run, full, checkpoint, device, out):
    """The run's checkpoint without its outlet, in the layout of score.py's results.json."""
    import SimpleITK as sitk
    import torch
    from levelkey.cli.score import predict_case, verified_spacing
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    path = run / f"{checkpoint}.pt"
    digest = file_hash(path)
    if full["checkpoint_sha256"] != digest:
        raise ValueError(f"{path} is not the checkpoint that score.py scored")
    if out.exists() and read_json(out)["checkpoint_sha256"] == digest:
        return read_json(out)
    model, cfg, _ = load_model(path, device)
    seed_everything(cfg)
    backbone = model.teachers[0]
    if backbone.detail_outlet is None:
        raise ValueError(f"{run} has no outlet")
    manifest = read_json(cfg.context_geometry_manifest)
    dataset, records = prepare_validation(cfg)
    indices = {name: index for index, name in enumerate(dataset.names)}
    predict = lambda record: predict_case(model, dataset, indices, record, device, NETWORK, cfg.eval_batch_size)[UPSAMPLE]
    stored = {case["case"]: case for case in full["cases"]}
    model.eval()
    cases, outlet = [], backbone.detail_outlet
    with torch.inference_mode():
        for number, record in enumerate(records, 1):
            image = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(image)
            spacing, _ = verified_spacing(record, manifest, image)
            if number == 1:      # the same code with the outlet must give the scored prediction back
                confusion = tissue_and_confusion(predict(record), target)[1]
                if not np.array_equal(confusion, stored[record["case"]]["confusion"]):
                    raise ValueError(f"{record['case']}: this machine does not reproduce score.py's prediction")
            backbone.detail_outlet = None
            try:
                prediction = predict(record)
            finally:
                backbone.detail_outlet = outlet
            tissue, confusion = tissue_and_confusion(prediction, target)
            cases.append(dict(case=record["case"], classes=case_rows(prediction, target, spacing),
                              tissue_dice=tissue, confusion=np.asarray(confusion)))
            print(f"{checkpoint} {record['case']} {number}/{len(records)}", flush=True)
    keys = ("comparison_protocol", "network", "checkpoint_kind", "split", "upsample", "checkpoint_sha256", "step")
    result = {**{key: full[key] for key in keys}, **aggregate(cases),
              "cases": [{**case, "confusion": case["confusion"].tolist()} for case in cases]}
    write_json(out, result)
    return read_json(out)


def table(arms):
    """arms: {name: result}. Differences are second - first."""
    pairs = (("总差值", CONTROL, OUTLET), ("小出口自身", BYPASSED, OUTLET), ("主干变化", CONTROL, BYPASSED))
    rows = {name: {row["metric"]: row for row in paired_rows("outlet", dict(arms[a], arm=a), dict(arms[b], arm=b))}
            for name, a, b in pairs}
    lines = ["| 指标 | K0 | 关掉小出口 | 开着小出口 | 总差值 | 小出口自身（开 − 关） | 主干变化（关 − K0） |",
             "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    for metric in METRICS:
        total, own, trunk = (rows[name][metric] for name, *_ in pairs)
        if not all(r["cases"] for r in (total, own, trunk)):      # undefined in every case
            lines.append(f"| {metric} ({own['unit']}) |" + " - |" * 6)
            continue
        cells = [f"{r['b_minus_a']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]，{r['cases_b_better']} / "
                 f"{r['cases_b_worse']}" for r in (total, own, trunk)]
        lines.append(f"| {metric} ({own['unit']}) | {total['mean_a']:.2f} | {own['mean_a']:.2f} | {own['mean_b']:.2f} | "
                     + " | ".join(cells) + " |")
    return lines, rows["小出口自身"]["dice"]


def case_table(arms):
    """Dice split into tissue and level parts (tools/outlet_gap.py), watched cases and mean."""
    values = {name: {c["case"]: parts(np.asarray(c["confusion"], np.int64)) for c in result["cases"]}
              for name, result in arms.items()}
    lines = ["| 病例 | K0 Dice | 开着小出口 Dice | 小出口自身：组织 / 节段 | 主干变化：组织 / 节段 |",
             "| --- | ---: | ---: | --- | --- |"]
    change = {k: (values[OUTLET][k] - values[BYPASSED][k], values[BYPASSED][k] - values[CONTROL][k])
              for k in values[CONTROL]}
    listed = sorted(set(WATCH) & set(change) | {k for k, v in change.items() if abs(v[0][0] + v[1][0]) >= 3})
    for case in listed:
        own, trunk = change[case]
        lines.append(f"| {case} | {values[CONTROL][case][0]:.2f} | {values[OUTLET][case][0]:.2f} | "
                     f"{own[1]:+.2f} / {own[2]:+.2f} | {trunk[1]:+.2f} / {trunk[2]:+.2f} |")
    own, trunk = (np.mean([v[i] for v in change.values()], 0) for i in (0, 1))
    first, last = (np.mean([v[0] for v in values[name].values()]) for name in (CONTROL, OUTLET))
    lines.append(f"| 全部 {len(change)} 例平均 | {first:.2f} | {last:.2f} | {own[1]:+.2f} / {own[2]:+.2f} | "
                 f"{trunk[1]:+.2f} / {trunk[2]:+.2f} |")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    study, group, device = args.study.resolve(), f"pct{args.budget}", resolve_device(args.device)
    lines = ["# 小出口的收益来自哪里：同一份权重，开着和关掉小出口", "",
             "验证集，教师网络，整卷 3D。总差值 = 小出口自身 + 主干变化。括号内是病例 bootstrap 95% 区间，后面是变好 / 变差病例数。",
             "小出口不能改一个像素的节段，但补回来的边缘像素沿用原有节段：本来就编错号的结构上，它自身的节段部分也会小幅变化。", ""]
    for checkpoint in ("last", "best"):
        arms = {arm: scored(study, group, checkpoint, arm) for arm in (CONTROL, OUTLET)}
        arms[BYPASSED] = bypass(study / group / OUTLET, arms[OUTLET], checkpoint, device,
                                study / "evaluation" / "outlet_bypass" / f"{group}_{checkpoint}.json")
        rows, own = table(arms)
        lines += [f"## {checkpoint}.pt", ""] + rows + [""] + case_table(arms) + [""]
        if checkpoint == "last":
            works = own["b_minus_a"] >= MARGIN and own["ci95_low"] > 0
            lines += [f"**按预设规则：** 小出口自身 {own['b_minus_a']:+.2f} [{own['ci95_low']:+.2f}, {own['ci95_high']:+.2f}]，"
                      + ("达到 +0.5 且区间大于 0，值得再跑 seed 44。" if works
                         else "没有达到“+0.5 且区间大于 0”，停止小出口。"), ""]
    path = study / "outlet_bypass.md"
    path.write_text("\n".join(lines))
    print(path.read_text())
    print(f"written: {path}")


if __name__ == "__main__":
    main()
