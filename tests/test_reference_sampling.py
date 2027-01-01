"""reference_sampling=fixed (row-semantics K0): training reads the inference reference slice."""
from dataclasses import replace
import json

import pytest

from levelkey.config import ExperimentConfig, load_config
from test_smoke import CONFIG_DIR, prepare_assets, shrink, start_and_resume, workspace  # noqa: F401

MAIN = CONFIG_DIR / "reference_joint/seed42/JOINT-pos-TA.yaml"


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("arm", ["JOINT-pos-TA", "JOINT-pos", "KV-pos"])
def test_case_protocols_are_fixed_and_old_configs_stay_random(seed, arm):
    fixed = load_config(MAIN.parents[1] / f"seed{seed}/{arm}.yaml")
    assert fixed.to_dict()["reference_sampling"] == "fixed"
    assert ExperimentConfig.from_dict(fixed.to_dict()).validate() == fixed
    old = fixed.to_dict()
    old.pop("reference_sampling")
    random = ExperimentConfig.from_dict(old).validate()
    assert random.reference_sampling == "random" and random.to_dict() == old
    assert ExperimentConfig.from_dict(dict(old, reference_sampling="random")) == random


@pytest.mark.parametrize("change", [dict(reference_sampling="middle"),
                                    dict(reference_sources="neighbors"),
                                    dict(reference_condition="none", reference_sources="case",
                                         reference_teacher="", reference_cache="", pseudo_anchor="none")])
def test_fixed_needs_a_case_reference(change):
    cfg = replace(load_config(MAIN), **{"reference_sampling": "fixed", **change})
    with pytest.raises(ValueError):
        cfg.validate()


def logged_references(output):
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    return [row for row in rows if row["kind"] == "train"]


def test_fixed_training_reads_the_selected_slice(workspace, monkeypatch):  # noqa: F811
    from levelkey.data.reference_cache import group_names, select_reference
    tmp, data = workspace
    cfg = prepare_assets(shrink(load_config(MAIN), data, tmp / "run"), tmp)
    start_and_resume(cfg, tmp, monkeypatch)
    manifest = json.loads((tmp / "cache/train/manifest.json").read_text())
    groups = group_names(list(manifest["slices"]))
    selected = {case: names[select_reference([manifest["slices"][n] for n in names])]
                for case, names in groups.items()}
    rows = logged_references(tmp / "run")
    assert rows
    for row in rows:
        for name in row["reference_names"]:
            case = name.rsplit("_", 2)[0]
            assert name == selected[case]
    self_pairs = sum(row["reference_self_pairs"] for row in rows)
    assert 0 <= self_pairs <= sum(len(row["reference_names"]) for row in rows)
    assert json.loads((tmp / "run/manifest.json").read_text())["reference_sampling"] == "fixed"


def test_driver_copies_the_main_arm_and_only_fixes_the_reference(tmp_path):
    from argparse import Namespace
    from levelkey.utils import file_hash, write_json
    from scripts import run_fixed_reference as driver
    teacher = tmp_path / "A/last.pt"
    teacher.parent.mkdir()
    teacher.write_bytes(b"frozen A")
    cache = tmp_path / "cache"
    cache.mkdir()
    write_json(cache / "receipt.json", dict(teacher_sha256=file_hash(teacher)))
    base = replace(load_config(MAIN), reference_sampling="random", reference_teacher=str(teacher), reference_cache=str(cache),
                   output_dir=str(tmp_path / "pct10/JOINT-pos-TA")).validate()
    (tmp_path / "pct10/configs").mkdir(parents=True)
    write_json(tmp_path / "pct10/configs/JOINT-pos-TA.json", base.to_dict())
    _, loaded, cfg, config = driver.prepare(Namespace(study=tmp_path, budget=10))
    changed = {k for k, v in cfg.to_dict().items() if loaded.to_dict().get(k) != v}
    assert changed == {"reference_sampling", "output_dir"}
    assert cfg.output_dir.endswith("pct10/JOINT-pos-TA-K0") and config.is_file()
    driver.prepare(Namespace(study=tmp_path, budget=10))  # rerun with the same protocol
    write_json(tmp_path / "pct10/configs/JOINT-pos-TA.json", replace(base, reference_sampling="fixed").to_dict())
    with pytest.raises(ValueError, match="already uses fixed"):
        driver.prepare(Namespace(study=tmp_path, budget=10))
    write_json(tmp_path / "pct10/configs/JOINT-pos-TA.json", replace(base, pseudo_anchor="none").to_dict())
    with pytest.raises(ValueError, match="main arm"):
        driver.prepare(Namespace(study=tmp_path, budget=10))
