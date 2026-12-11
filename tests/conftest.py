"""Synthetic SPIDER data shared by the CPU regression suites."""

from pathlib import Path
import sys

# Make the repository importable for a bare `pytest` as well as `python -m pytest`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from PIL import Image


@pytest.fixture
def spider_data(tmp_path):
    """Two train cases (4 slices each), one valid case (2), one test case (2)."""
    png = tmp_path / "data" / "slice_png_order"
    mha = png.parent / "mha"
    for split, cases, count in (("train", (1, 2), 4), ("valid", (3,), 2), ("test", (4,), 2)):
        for folder in ("image", "label"):
            (png / split / folder).mkdir(parents=True)
            (mha / split / folder).mkdir(parents=True)
        for case in cases:
            labels = np.zeros((40, 48, count), dtype=np.uint8)
            labels[27:35, 15:32] = 1
            labels[5:13, 15:32] = 3
            rows = np.arange(40, dtype=np.uint8)[:, None, None] * 3
            pixels = rows + labels * 20
            for folder, array in (("image", pixels), ("label", labels)):
                volume_path = mha / split / folder / f"SPIDER_{case:03d}.mha"
                sitk.WriteImage(sitk.GetImageFromArray(array), str(volume_path))
                for index in range(count):
                    stored = array[:, :, index]
                    if folder == "label":
                        stored = stored.astype(np.uint16)
                    Image.fromarray(stored).save(png / split / folder / f"SPIDER_{case:03d}_{index}_{count}.png")
    return png


@pytest.fixture
def two_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
