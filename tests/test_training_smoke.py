"""Smoke tests: every shipped v3 training config can start training and resume.

Each case shrinks a real config from ``configs/v3`` (32x32 images, 4 base
channels, 2 steps) onto a tiny synthetic SPIDER-like fixture, then runs the real
entry point exactly as on the cluster:

    python train.py --config <cfg> --stop-after 1      # start, pause after step 1
    python train.py --resume <output>/last.pt          # resume to step 2 + valid 3D

Reference-conditioned arms first train a 1-step frozen A and build its
probability cache with ``experiments/build_reference_cache.py``; text arms get
synthetic text banks of the right format. Geometry verification is replaced by
a fixture that reads no manifest.

What this does NOT cover: CUDA (determinism, memory), real SPIDER data, real
BiomedCLIP banks, the legacy FTP v2 path (schema_version != 3), and any
statement about segmentation quality.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/v3"
ALL_CONFIGS = sorted(CONFIG_DIR.rglob("*.yaml"))
# Seeds 43/44 of the reference study differ from seed 42 only in seed, paths and
# teacher hash, so training seed 42 covers their code path; all seeds still load.
TRAIN_CONFIGS = [p for p in ALL_CONFIGS if not any(s in p.parts for s in ("seed43", "seed44"))]


def _id(path):
    return str(path.relative_to(CONFIG_DIR).with_suffix(""))


# ---------------------------------------------------------------- fixtures ---

def make_spider_fixture(root):
    """Two train cases (4 slices), one valid case (2), one test case (2)."""
    png, mha = root / "slice_png_order", root / "mha"
    for split, cases, count in (("train", (1, 2), 4), ("valid", (3,), 2), ("test", (4,), 2)):
        for folder in ("image", "label"):
            (png / split / folder).mkdir(parents=True)
            (mha / split / folder).mkdir(parents=True)
        for case in cases:
            labels = np.zeros((40, 48, count), dtype=np.uint8)
            labels[27:35, 15:32] = 1
            labels[5:13, 15:32] = 3
            pixels = np.broadcast_to(np.arange(40, dtype=np.uint8)[:, None, None] * 3,
                                     labels.shape).copy() + labels * 20
            for folder, array in (("image", pixels), ("label", labels)):
                sitk.WriteImage(sitk.GetImageFromArray(array), str(mha / split / folder / f"SPIDER_{case:03d}.mha"))
                for index in range(count):
                    stored = array[:, :, index].astype(np.uint16) if folder == "label" else array[:, :, index]
                    Image.fromarray(stored).save(png / split / folder / f"SPIDER_{case:03d}_{index}_{count}.png")
    return png


def fake_geometry(dataset, path):
    """Stand-in for verify_dataset_geometry: positions from slice order only."""
    from freqssl.case_context import relative_position
    from spider_volume import group_complete_slices
    groups = group_complete_slices(dataset.names)
    positions = {}
    for names in groups.values():
        positions.update({name: relative_position(i, len(names), True) for i, name in enumerate(names)})
    return positions, {"annotation_files_read": 0, "test_fixture": True,
                       "cases": {case: {"spacing_mm": 4.0} for case in groups}}


def write_text_bank(directory, source, layout):
    """Synthetic bank in the format the layout loads (not pretrained vectors)."""
    from freqssl.internal_text import TISSUES
    from freqssl.prompt_supervision import NEUTRAL_PROMPTS, TEXT_PROMPTS
    prompts = list(TEXT_PROMPTS if source == "text" else NEUTRAL_PROMPTS)
    rng = torch.Generator().manual_seed(81 if source == "text" else 82)
    path = Path(directory) / f"{source}_{layout}.pt"
    if layout == "e4":
        payload = dict(format_version=1, source=source, tissues=list(TISSUES), prompts=prompts,
                       embeddings=F.normalize(torch.randn(4, 512, generator=rng), dim=-1))
    else:
        payload = dict(format_version=2, source=source, prompts=prompts,
                       hidden_tokens=torch.randn(12, 4, 32, 768, generator=rng),
                       token_mask=torch.arange(32)[None].expand(4, -1) < torch.tensor([9, 10, 11, 12])[:, None],
                       anchors=F.normalize(torch.randn(4, 512, generator=rng), dim=-1))
    payload["provenance"] = {"source": "synthetic smoke-test fixture, not pretrained"}
    torch.save(payload, path)
    return path


def shrink(cfg, data, output):
    """Keep the method/model switches of a shipped config; make it tiny."""
    return replace(cfg, root_path=str(data), output_dir=str(output),
                   image_size=32, base_channels=4, max_channels=32,
                   labelnum=4, max_samples=8, batch_size=4, labeled_bs=2, num_workers=0,
                   max_steps=2, eval_every=2, log_every=1, checkpoint_every=0,
                   warmup_steps=0, ramp_steps=0, confidence=0.0, background_confidence=0.0,
                   cpu_threads=2, eval_batch_size=2, max_seconds=600.0)


def write_config(cfg, path):
    # JSON is valid YAML; load_config reads it like a shipped file.
    path.write_text(json.dumps(cfg.to_dict()))
    return path


def run_train_py(monkeypatch, *args):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py", *map(str, args)])
    train.main()


def prepare_assets(cfg, tmp):
    """Give a shrunk config the external inputs its arm needs."""
    from freqssl.engine import run_experiment
    if cfg.internal_text != "none":
        cfg = replace(cfg, text_bank=str(write_text_bank(tmp, cfg.internal_text, cfg.text_fusion_layout)))
    if cfg.reference_condition != "none":
        from experiments.build_reference_cache import main as build_cache, source_base
        cfg = replace(cfg, reference_teacher=str(tmp / "A/last.pt"), reference_teacher_sha256="",
                      reference_cache=str(tmp / "cache"), context_geometry_manifest="/fixture/geometry.json")
        # Frozen A of the same seed and data protocol, trained one step by the real engine.
        run_experiment(replace(source_base(cfg), output_dir=str(tmp / "A"), max_steps=1, eval_every=1), "cpu")
        build_cache(["--config", str(write_config(cfg, tmp / "for_cache.yaml")), "--device", "cpu"])
    return cfg.validate()


def assert_started_and_resumed(output):
    final = json.loads((output / "result.json").read_text())
    assert final["status"] == "completed" and final["step"] == 2
    assert (output / "valid_step_2.json").is_file()
    lines = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    train_steps = [row["step"] for row in lines if row["kind"] == "train"]
    assert train_steps == [1, 2]
    assert all(np.isfinite(row["loss"]) for row in lines if row["kind"] == "train")
    checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 2


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.chdir(tmp_path)
    data = make_spider_fixture(tmp_path / "data")
    with mock.patch("freqssl.case_context.verify_dataset_geometry", side_effect=fake_geometry):
        yield tmp_path, data
    torch.set_num_threads(previous)


def start_and_resume(cfg, tmp, monkeypatch):
    output = Path(cfg.output_dir)
    config = write_config(cfg, tmp / "run.yaml")
    run_train_py(monkeypatch, "--config", config, "--device", "cpu", "--stop-after", 1)
    paused = json.loads((output / "result.json").read_text())
    assert paused["status"] == "paused" and paused["step"] == 1
    run_train_py(monkeypatch, "--resume", output / "last.pt", "--device", "cpu")
    assert_started_and_resumed(output)


# ------------------------------------------------------------------- tests ---

@pytest.mark.parametrize("path", ALL_CONFIGS, ids=_id)
def test_shipped_config_loads_with_cluster_data_root(path, monkeypatch):
    """On the cluster SPIDER_PNG_ROOT points at the data; every config must follow it."""
    from freqssl.config import load_config
    monkeypatch.setenv("SPIDER_PNG_ROOT", "/cluster/spider/slice_png_order")
    cfg = load_config(path)  # expands ${...} placeholders and runs validate()
    assert cfg.root_path == "/cluster/spider/slice_png_order"
    assert "${" not in json.dumps(cfg.to_dict())


@pytest.mark.parametrize("path", TRAIN_CONFIGS, ids=_id)
def test_train_py_starts_and_resumes(path, workspace, monkeypatch):
    from freqssl.config import load_config
    tmp, data = workspace
    cfg = prepare_assets(shrink(load_config(path), data, tmp / "run"), tmp)
    start_and_resume(cfg, tmp, monkeypatch)


def test_n7_dual_text_arm_starts_and_resumes(workspace, monkeypatch):
    """N7 has no YAML: experiments/run_dual_text.py builds it from N0."""
    from experiments.run_dual_text import arm_config
    from freqssl.config import load_config
    tmp, data = workspace
    base = shrink(load_config(CONFIG_DIR / "context_efficiency_reference.yaml"), data, tmp / "run")
    bank = write_text_bank(tmp, "text", "encoder_multi")
    cfg = arm_config(base, "N7", bank, tmp / "run")
    start_and_resume(cfg, tmp, monkeypatch)


def test_smoke_test_flag_runs_eight_steps(workspace, monkeypatch):
    """`train.py --smoke-test` is the documented pre-flight before formal runs."""
    from freqssl.config import load_config
    tmp, data = workspace
    cfg = shrink(load_config(CONFIG_DIR / "mean_teacher.yaml"), data, tmp / "unused")
    config = write_config(cfg, tmp / "run.yaml")
    run_train_py(monkeypatch, "--config", config, "--device", "cpu", "--smoke-test", "--output-dir", tmp / "smoke")
    result = json.loads((tmp / "smoke/result.json").read_text())
    assert result["status"] == "completed" and result["step"] == 8
