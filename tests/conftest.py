"""Synthetic SPIDER-like data shared by the CPU tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import pytest  # noqa: E402
import torch  # noqa: E402

from phantom import write_dataset  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """4 train, 2 valid, 1 test case of 5 slices, plus a split file like splits/pct10.json."""
    from levelfield.utils import write_json
    root = tmp_path_factory.mktemp("spider")
    png = write_dataset(root, train=4, valid=2, test=1, size=64, slices=5)
    names = sorted(p.name for p in (png / "train/image").glob("*.png"))
    write_json(root / "splits/pct10.json", dict(
        labeled_cases=["SPIDER_001", "SPIDER_002"], labeled_files=names[:10], unlabeled_files=names[10:],
        validation_cases=["SPIDER_005", "SPIDER_006"]))
    return png


@pytest.fixture
def tiny(dataset, tmp_path):
    """tiny(config_name, **changes): a shipped config shrunk onto the synthetic data."""
    from dataclasses import replace
    from levelfield.config import load_config

    def build(name, monkeypatch, **changes):
        monkeypatch.setenv("SPIDER_PNG_ROOT", str(dataset))
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        values = dict(output_dir=str(tmp_path / name), max_samples=20, image_size=64, base_channels=4,
                      max_channels=16, max_steps=3, eval_every=3, warmup_steps=0, ramp_steps=0,
                      confidence=0.0, background_confidence=0.0, cpu_threads=2, log_every=1)
        return replace(cfg, **{**values, **changes}).validate()
    return build
