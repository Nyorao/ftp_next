"""Row/column supervision of the E3 residuals (JOINT-pos-TA-RC and its control -DS)."""
from argparse import Namespace
from dataclasses import replace
import json

import pytest
import torch
from torch.nn import functional as F

from levelkey.config import ExperimentConfig, load_config
from levelkey.training.row_column import RowColumnSupervision, row_mean, row_membership
from test_smoke import CONFIG_DIR, prepare_assets, shrink, start_and_resume, workspace  # noqa: F401

MAIN = CONFIG_DIR / "reference_joint/seed42/JOINT-pos-TA.yaml"
ROWS = 8


def supervision(mode):
    torch.manual_seed(0)
    cfg = Namespace(row_column_mode=mode, row_column_weight=.1, num_classes=20, base_channels=2, max_channels=16)
    return RowColumnSupervision(cfg, "cpu")


def upright(batch):
    si = ((torch.arange(ROWS) + .5) / ROWS).expand(batch, 1, ROWS, ROWS).clone()
    return si, torch.ones(batch, 1, ROWS, ROWS)


def example(batch=2):
    torch.manual_seed(1)
    si, valid = upright(batch)
    labels = torch.randint(20, (batch, 8 * ROWS, 8 * ROWS))
    tap = dict(position=torch.randn(batch, 16, ROWS, ROWS), context=torch.randn(batch, 16, ROWS, ROWS), si=si, valid=valid)
    return tap, labels, torch.tensor([True] * batch)


def test_rows_follow_the_unaugmented_si_coordinate_and_skip_padding():
    si, valid = upright(1)
    values = torch.randn(1, ROWS * ROWS, 3)
    expected = values.unflatten(1, (ROWS, ROWS)).mean(1, keepdim=True).expand(-1, ROWS, -1, -1).flatten(1, 2)
    assert torch.allclose(row_mean(values, row_membership(si, valid)), expected, atol=1e-6)
    # A rotated slice keeps its rows: the same permutation of cells and coordinates.
    order = torch.randperm(ROWS * ROWS)
    moved = row_mean(values[:, order], row_membership(si.flatten(2)[..., order].reshape_as(si), valid))
    assert torch.allclose(moved, expected[:, order], atol=1e-6)
    valid[:, :, 0] = .5
    inner = row_mean(values, row_membership(si, valid)).unflatten(1, (ROWS, ROWS))
    assert not inner[:, 0].any()
    assert torch.allclose(inner[:, 1:], values.unflatten(1, (ROWS, ROWS))[:, 1:].mean(1, keepdim=True), atol=1e-6)


def test_split_is_the_sum_of_a_row_and_a_column_loss():
    """Computed again without the module: row means from one branch, deviations from the other."""
    tap, labels, labeled = example()
    module = supervision("split")
    loss, stats = module.loss(tap, labels, labeled)
    grid = lambda x: x.permute(0, 2, 3, 1)                                    # [B, AP, SI, C]
    target = grid(F.avg_pool2d(F.one_hot(labels, 20).permute(0, 3, 1, 2).float(), 8))
    row = target.mean(1) - module.heads["position"](grid(tap["position"]).mean(1))
    context = grid(tap["context"])
    column = (target - target.mean(1, keepdim=True)) - module.heads["context"](context - context.mean(1, keepdim=True))
    row, column = row.square().sum(-1).mean(), column.square().sum(-1).mean()
    assert loss.item() == pytest.approx((row + column).item(), rel=1e-5)
    assert stats["row_error"] == pytest.approx(row.item(), rel=1e-5)
    assert stats["column_error"] == pytest.approx(column.item(), rel=1e-5)


def test_split_ignores_what_the_other_branch_should_own_but_joint_does_not():
    tap, labels, labeled = example()
    deviation = torch.randn(2, 16, ROWS, ROWS)
    deviation = deviation - deviation.mean(2, keepdim=True)
    changes = dict(position=deviation, context=torch.randn(2, 16, 1, ROWS))   # AP is axis 2
    for mode, same in (("split", True), ("joint", False)):
        module = supervision(mode)
        before = module.loss(tap, labels, labeled)[0]
        for name, change in changes.items():
            after = module.loss({**tap, name: tap[name] + change}, labels, labeled)[0]
            assert torch.isclose(before, after, rtol=1e-5).item() is same


def test_modes_agree_when_the_branches_already_divide_the_work():
    tap, labels, labeled = example()
    tap["position"] = tap["position"].mean(2, keepdim=True).expand(-1, -1, ROWS, -1)
    tap["context"] = tap["context"] - tap["context"].mean(2, keepdim=True)
    losses = [supervision(mode).loss(tap, labels, labeled) for mode in ("split", "joint")]
    assert torch.isclose(losses[0][0], losses[1][0], rtol=1e-5)
    assert losses[0][1]["position_row_share"] == pytest.approx(1, abs=1e-5)
    assert losses[0][1]["context_row_share"] == pytest.approx(0, abs=1e-5)


def test_unlabeled_targets_never_enter():
    tap, labels, _ = example()
    labeled = torch.tensor([True, False])
    module = supervision("split")
    before = module.loss(tap, labels, labeled)[0]
    labels[1] = 0
    tap = {name: value.clone() for name, value in tap.items()}
    tap["position"][1] += 5
    assert module.loss(tap, labels, labeled)[0] == before


def test_off_keeps_old_configs_byte_identical():
    cfg = load_config(MAIN)
    assert not {"row_column_weight", "row_column_mode"} & set(cfg.to_dict())
    on = replace(cfg, row_column_weight=.1, row_column_mode="joint").validate()
    assert ExperimentConfig.from_dict(on.to_dict()).validate() == on
    for change in (dict(row_column_weight=-1.), dict(row_column_mode="swap"), dict(pseudo_anchor="none")):
        with pytest.raises(ValueError):
            replace(on, **change).validate()


@pytest.mark.parametrize("mode", ["split", "joint"])
def test_train_py_starts_and_resumes(mode, workspace, monkeypatch):  # noqa: F811
    tmp, data = workspace
    cfg = prepare_assets(shrink(load_config(MAIN), data, tmp / "run"), tmp)
    start_and_resume(replace(cfg, row_column_weight=.1, row_column_mode=mode).validate(), tmp, monkeypatch)
    rows = [json.loads(line) for line in (tmp / "run/metrics.jsonl").read_text().splitlines()]
    logged = [row["row_column"] for row in rows if row["kind"] == "train"]
    assert len(logged) == 2 and all(row["mode"] == mode for row in logged)
    for row in logged:
        assert row["loss"] == pytest.approx(row["row_error"] + row["column_error"], rel=1e-4)
    saved = torch.load(tmp / "run/last.pt", map_location="cpu", weights_only=True)
    assert set(saved["row_column_heads"]) == {"position.weight", "position.bias", "context.weight"}
    assert not any("heads" in name for name in saved["model"])      # inference model unchanged


def test_driver_changes_only_the_new_options(tmp_path):
    from levelkey.utils import file_hash, write_json
    from scripts import run_row_column_loss as driver
    teacher, cache, configs = tmp_path / "A.pt", tmp_path / "cache", tmp_path / "pct10/configs"
    teacher.write_bytes(b"frozen A")
    cache.mkdir()
    configs.mkdir(parents=True)
    write_json(cache / "receipt.json", dict(teacher_sha256=file_hash(teacher)))
    base = replace(load_config(MAIN), reference_teacher=str(teacher), reference_cache=str(cache),
                   output_dir=str(tmp_path / "pct10/JOINT-pos-TA")).validate().to_dict()
    write_json(configs / "JOINT-pos-TA.json", base)
    values = {arm: driver.prepare(tmp_path, 10, arm)[1].to_dict() for arm in ("RC", "DS")}
    for arm, saved in values.items():
        assert {k for k in saved if saved[k] != base.get(k)} == {"output_dir", "row_column_weight", "row_column_mode"}
        assert saved["output_dir"].endswith(f"pct10/JOINT-pos-TA-{arm}")
    assert {k for k in base if values["RC"][k] != values["DS"][k]} == {"output_dir"}
    with pytest.raises(ValueError, match="share one weight"):
        driver.prepare(tmp_path, 10, "RC", .2)
