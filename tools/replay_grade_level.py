"""Would the grade table do anything in training? One epoch of real batches after the snapshot, no update.

    python tools/replay_grade_level.py --table <out>/seed43 --arm S --device cuda:0 --output <audit>/replay_S_seed43.json

Runs the production training step (levelkey/training/reference_step.py) on the 86 batches that follow the snapshot,
with the real affine, CutMix, confidence gate and tissue anchor, but with an optimizer and an EMA that do nothing.
Batches in which a soft target acts are run again without the module, so the gradient difference is exact (same
random streams, no clipping). The model's hash is compared at the end. Hidden labels are not opened. Needs the
unpacked training cache of the study.
"""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from levelkey.config import GRADE_ARMS  # noqa: E402
from levelkey.data.dataset import build_training_data  # noqa: E402
from levelkey.data.grade_level import SOURCE  # noqa: E402
from levelkey.training.engine import load_model, state_hash  # noqa: E402
from levelkey.training.reference_step import train_reference_step  # noqa: E402
from levelkey.utils import file_hash, read_json, resolve_device, seed_everything, write_json  # noqa: E402

COUNTS = ("proposed", "teacher_already_alt", "teacher_elsewhere", "not_anchored", "usable", "rejected_by_gate", "active",
          "active_up", "active_down", "active_from_donor")


class NoUpdate:
    """Clears gradients like an optimizer and leaves the weights alone."""

    def __init__(self, model):
        self.model = model

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        pass


def replay(table, arm, device, batches=None):
    image, folder = read_json(table / "image/manifest.json"), table / SOURCE[arm]
    checkpoint = Path(image["run"]) / image["snapshot"]["file"]
    if file_hash(checkpoint) != image["snapshot"]["sha256"]:
        raise ValueError(f"{checkpoint} changed since the table was built")
    model, saved, payload = load_model(checkpoint, device)
    first = payload["step"]
    del payload
    cfg = replace(saved, grade_level=arm, grade_cache=str(folder), grade_cache_sha256=file_hash(folder / "manifest.json"),
                  grade_start_step=first, grad_clip=1e30).validate()
    seed_everything(cfg)
    training, sampler, _ = build_training_data(cfg)
    before, probe = state_hash(model), NoUpdate(model)
    model.update_teachers = lambda: None
    parameters = list(model.students[0].parameters())
    gradient = lambda: [None if p.grad is None else p.grad.detach().clone() for p in parameters]
    norm = lambda values: float(torch.stack([v.double().square().sum() for v in values if v is not None]).sum().sqrt())
    epoch, offset = divmod(first, len(sampler))
    training.set_epoch(epoch)
    sampler.set_epoch(epoch)
    loader = DataLoader(training, batch_sampler=sampler, num_workers=cfg.num_workers, generator=torch.Generator().manual_seed(cfg.seed + epoch))
    total, cases, rows, seen = Counter(), Counter(), [], set()
    for index, batch in enumerate(loader):
        if index < offset or (batches is not None and len(rows) >= batches):
            continue
        step = epoch * len(sampler) + index
        metrics = train_reference_step(model, probe, batch, cfg, device, step)
        grade = metrics["grade"]
        row = dict(step=step + 1, accepted_foreground=metrics["selected_foreground_pixels_s1"], alpha_weight_share=grade["alpha_weight_share"],
                   unsupervised_weight=metrics["unsupervised_weight"], **{k: grade[k] for k in COUNTS})
        if grade["active"]:
            on = gradient()
            train_reference_step(model, probe, batch, replace(cfg, grade_level="none", grade_cache="", grade_cache_sha256="", grade_start_step=0), device, step)
            off = gradient()
            row["gradient_change"] = norm([None if a is None else a - b for a, b in zip(on, off)]) / max(norm(off), 1e-30)
        rows.append(row)
        total.update({k: row[k] for k in (*COUNTS, "accepted_foreground")})
        cases.update(grade["active_pixels_per_case"])
        seen |= {n for n, known in zip(batch["file_name"], batch["is_labeled"].tolist()) if not known}
    if state_hash(model) != before:
        raise RuntimeError("The replay changed the model")
    slices = training.cache.manifest["slices"]
    changes = [r["gradient_change"] for r in rows if "gradient_change" in r]
    return dict(seed=cfg.seed, arm=arm, grade_cache_sha256=cfg.grade_cache_sha256, first_step=first + 1, batches=len(rows),
                unlabeled_slices=len(seen), slices_with_proposal=sum(slices[n] is not None for n in seen), totals=dict(total),
                active_pixels=total["active"], active_batches=len(changes), active_cases=dict(cases),
                mean_alpha_weight_share=sum(r["alpha_weight_share"] for r in rows) / max(1, len(rows)),
                mean_gradient_change=sum(changes) / len(changes) if changes else 0.0, max_gradient_change=max(changes, default=0.0),
                model_unchanged=True, rows=rows)


def report(r):
    t = r["totals"]
    lines = [f"# 真实批次回放，种子 {r['seed']}，{r['arm']}", "", "只做前向和梯度，没有更新学生、EMA 或优化器。", "",
             f"- {r['batches']} 批，{r['unlabeled_slices']} 张无标注切片，其中 {r['slices_with_proposal']} 张有候选。",
             f"- 原接收的前景像素 {t.get('accepted_foreground', 0)}，建议像素 {t.get('proposed', 0)}，实际激活 {t.get('active', 0)}，"
             f"在 {r['active_batches']} 批、{len(r['active_cases'])} 例中。",
             f"- 方向：加一节 {t.get('active_up', 0)}，减一节 {t.get('active_down', 0)}。来自 CutMix 供体 {t.get('active_from_donor', 0)}。",
             f"- 没有激活的原因（像素）：教师已选候选号 {t.get('teacher_already_alt', 0)}，教师为其他类别 {t.get('teacher_elsewhere', 0)}，"
             f"冻结 A 的组织不符或无效 {t.get('not_anchored', 0)}；CutMix 之后被原置信度门控拒绝 {t.get('rejected_by_gate', 0)}。",
             f"- Σwα / Σw 每批平均 {r['mean_alpha_weight_share']:.5f}。激活批次的梯度变化占原梯度范数平均 {r['mean_gradient_change']:.4f}，最大 {r['max_gradient_change']:.4f}。"]
    if not t.get("active"):
        lines += ["", "**没有任何像素激活，不能算成功。原因见上面的计数。**"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True, help="<out>/seed43 of build_grade_cache.py")
    parser.add_argument("--arm", choices=GRADE_ARMS, default="S")
    parser.add_argument("--batches", type=int, help="fewer than one epoch, to try the command")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True, help="replay_*.json, outside the table folder")
    args = parser.parse_args(argv)
    if args.table.resolve() in args.output.resolve().parents:
        raise ValueError("The replay must not write into the table folder")
    result = replay(args.table.resolve(), args.arm, resolve_device(args.device), args.batches)
    write_json(args.output, result)
    args.output.with_suffix(".md").write_text("\n".join(report(result)) + "\n")
    print("\n".join(report(result)))
    return result


if __name__ == "__main__":
    main()
