"""B1: ruler-rectified pseudo labels (levelkey/data/level_ruler.py).

Synthetic SPIDER-like volumes with vertebral bodies, discs, a canal and
spinous processes (posterior arch of level k behind the canal at the rows of
level k-1, as in SPIDER labels). Covers the ruler fit, the rectification
formula, the geometry of the per-sample ruler fields, and A / JOINT-pos
training with pseudo_ruler through scripts/train.py (start, pause, resume)
on a frozen-A cache whose train probabilities are replaced by labels.

Not covered: CUDA, real SPIDER data, any statement about segmentation quality.
"""
from dataclasses import replace
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from levelkey.data import level_ruler as lr

ROWS, COLS, SLICES = 96, 56, 11
SPACING_XYZ = (3.5, 0.7, 0.7)
CONFIGS = Path(__file__).resolve().parents[1] / "configs/reference_joint/seed42"


def make_case(levels=6, offset=0, canal_peak=5):
    """(rows = SI, cols = AP, slices); class 1 = most caudal vertebra.

    SPIDER numbering: disc 11 + c lies below vertebra c (11 = L5/S1 under L5), so the
    disc above vertebra 1 + k is 12 + k. No L5/S1 disc is drawn.
    """
    labels = np.zeros((ROWS, COLS, SLICES), dtype=np.uint8)
    for s in range(1, SLICES - 1):
        bottom = ROWS - 8 - offset
        for k in range(levels):
            v_hi = bottom - 11 * k
            labels[v_hi - 7:v_hi + 1, 8:28, s] = 1 + k
            labels[v_hi - 10:v_hi - 7, 9:27, s] = 12 + k
        if abs(s - canal_peak) <= 3:
            for k in range(levels):
                v_hi = bottom - 11 * k
                labels[v_hi + 1:v_hi + 9, 40:51, s] = 1 + k
        width = max(0, 6 - 2 * abs(s - canal_peak))
        if width:
            labels[bottom - 11 * levels:bottom + 1, 30:30 + width, s] = 10
    return labels


def shift_levels(labels, step):
    out = labels.astype(np.int64).copy()
    for lo, hi in ((1, 9), (11, 19)):
        mask = (out >= lo) & (out <= hi)
        out[mask] = np.clip(out[mask] + step, lo, hi)
    return out


@pytest.fixture
def spine_data(tmp_path):
    import SimpleITK as sitk
    from PIL import Image
    png, mha = tmp_path / "data/slice_png_order", tmp_path / "data/mha"
    plan = {"train": [(1, {}), (2, dict(offset=4)), (3, dict(levels=5)), (4, dict(offset=8))],
            "valid": [(5, {}), (6, dict(levels=5, offset=6))], "test": [(8, {})]}
    for split, cases in plan.items():
        for folder in ("image", "label"):
            (png / split / folder).mkdir(parents=True)
            (mha / split / folder).mkdir(parents=True)
        for case, kwargs in cases:
            labels = make_case(**kwargs)
            pixels = (np.arange(ROWS)[:, None, None] // 2 + labels.astype(np.int64) * 9).clip(0, 255).astype(np.uint8)
            for folder, array in (("image", pixels), ("label", labels)):
                volume = sitk.GetImageFromArray(array)
                volume.SetSpacing(SPACING_XYZ)
                sitk.WriteImage(volume, str(mha / split / folder / f"SPIDER_{case:03d}.mha"))
                for index in range(SLICES):
                    stored = array[:, :, index]
                    Image.fromarray(stored.astype(np.uint16) if folder == "label" else stored).save(
                        png / split / folder / f"SPIDER_{case:03d}_{index}_{SLICES}.png")
    return png


# ------------------------------------------------------------------ ruler ---

def test_fit_ruler_uses_the_anterior_column():
    clean = make_case()[:, :, 5].astype(np.int64)
    ruler, fit = lr.fit_ruler(clean)
    assert fit["changed_fraction"] == 0 and fit["skipped_levels"] == 0 and fit["canal_found"]
    assert sorted(e["cls"] for e in ruler["entries"]) == [1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16, 17]
    assert ruler["anterior"][:, 15].all() and not ruler["anterior"][:, 45].any()
    # One mislabelled body: the monotone fit gives it back its level.
    swapped = clean.copy()
    swapped[clean == 3] = 5
    ruler2, fit2 = lr.fit_ruler(swapped)
    assert fit2["changed_fraction"] > 0
    assert sorted(e["cls"] for e in ruler2["entries"]) == [1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16, 17]
    stack = [make_case()[:, :, s].astype(np.int64) for s in range(SLICES)]
    volume = lr.consensus_ruler(stack)
    assert {e["cls"] for e in volume["entries"]} == {1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16, 17}


def test_log_weights_cover_only_the_span():
    entries = [dict(tissue="vertebra", cls=c, lo=lo, hi=lo + 7) for c, lo in ((1, 60), (2, 49), (3, 38))]
    table = lr.ruler_log_weights(entries, 96, sigma=4.0)
    weights = np.exp(table)
    inside = np.arange(38, 68)
    assert np.allclose(weights[list(lr.VERTEBRA)][:, inside].sum(0), 1.0)
    assert (table[:, :38] == 0).all() and (table[:, 68:] == 0).all(), "outside the span: neutral"
    assert (table[[0, 10] + list(lr.DISC)] == 0).all(), "background, canal, absent tissue: neutral"
    assert (table[4, inside] == lr.LOG_FLOOR).all(), "a level absent from the ruler is excluded in the span"
    assert table[list(lr.VERTEBRA)][:, 52].argmax() == 1  # row 52 lies in level 2's interval


def test_rectify_keeps_tissue_mass_and_inactive_pixels():
    generator = torch.Generator().manual_seed(0)
    p = torch.rand(3, 20, 8, 12, generator=generator).softmax(1)
    log_weights = -5 * torch.rand(3, 20, 8, 12, generator=generator)
    active = torch.rand(3, 1, 8, 12, generator=generator) > 0.5
    q = lr.rectify_probabilities(p, log_weights, active)
    for classes in (lr.VERTEBRA, lr.DISC):
        assert torch.allclose(q[:, list(classes)].sum(1), p[:, list(classes)].sum(1), atol=1e-6)
    assert torch.equal(q[:, [0, 10]], p[:, [0, 10]])
    assert torch.equal(q.masked_select(~active.expand_as(q)), p.masked_select(~active.expand_as(p)))
    assert torch.allclose(lr.rectify_probabilities(p, torch.zeros_like(log_weights), active), p, atol=1e-6)
    # A power on r only rescales sigma: the per-pixel normaliser cancels in the softmax.
    entries = [dict(tissue="vertebra", cls=c, lo=lo, hi=lo + 2) for c, lo in ((1, 1), (2, 5), (3, 9))]
    wide = torch.from_numpy(lr.ruler_log_weights(entries, 12, sigma=4.0)).float()
    narrow = torch.from_numpy(lr.ruler_log_weights(entries, 12, sigma=2.0)).float()
    all_on = torch.ones_like(active)
    assert torch.allclose(lr.rectify_probabilities(p, 4 * wide[None, :, None, :], all_on),
                          lr.rectify_probabilities(p, narrow[None, :, None, :], all_on), atol=1e-5)
    changed = (q.argmax(1) != p.argmax(1)) & active[:, 0]
    assert changed.any()


def test_soft_rectify_moves_a_shifted_slice_toward_the_anchor_ruler():
    clean = make_case()[:, :, 5].astype(np.int64)
    ruler, _ = lr.fit_ruler(clean)
    shifted = shift_levels(clean, 1)
    p = torch.full((1, 20, *clean.shape), 0.01, dtype=torch.float64)
    p[0].scatter_(0, torch.from_numpy(shifted)[None], 0.6)
    p[0].scatter_(0, torch.from_numpy(clean)[None], 0.4, reduce="add")
    p /= p.sum(1, keepdim=True)
    table = torch.from_numpy(lr.ruler_log_weights(ruler["entries"], ROWS, sigma=2.0))[None, :, :, None]
    active = torch.from_numpy(ruler["anterior"])[None, None]
    q = lr.rectify_probabilities(p, table, active)[0].argmax(0).numpy()
    numbered = np.isin(clean, (*lr.VERTEBRA, *lr.DISC))
    front = numbered & ruler["anterior"]
    assert (p[0].argmax(0).numpy() != clean)[front].all()
    assert (q == clean)[front].mean() > 0.9
    assert (q == shifted)[numbered & ~ruler["anterior"]].all(), "posterior pixels keep the teacher"


# ------------------------------------------------------- dataset geometry ---

class FakeCache:
    """Ruler source from labels: probabilities 0.98 on the label class."""

    def __init__(self, dataset):
        from levelkey.data.reference_cache import group_names
        self.groups = group_names(dataset.names)
        self.dataset = dataset
        self.selected = {case: SLICES // 2 for case in self.groups}

    def read(self, name):
        label = self.dataset[self.dataset.names.index(name)]["label"]
        value = torch.full((20, *label.shape), 0.02 / 19)
        return value.scatter_(0, label[None], 0.98)


def test_ruler_fields_follow_the_target_affine(spine_data):
    from levelkey.data.dataset import SpiderSliceDataset
    names = sorted(p.name for p in (spine_data / "train/image").glob("*.png"))
    plain = SpiderSliceDataset(spine_data, "train", 64, names=names)                    # labels, no augmentation
    augmented = SpiderSliceDataset(spine_data, "train", 64, names=names, labeled_names=names[:SLICES],
                                   augment=True, seed=3)
    rulers, audit = lr.build_rulers(FakeCache(plain), {"SPIDER_002", "SPIDER_003"}, "anchor", 64, 8.0)
    assert set(rulers) == {"SPIDER_002", "SPIDER_003"} and all(a["used"] for a in audit.values())
    wrapped = lr.RulerTrainingDataset(augmented, rulers)
    wrapped.set_epoch(2)
    moved = checked = 0
    for index in range(len(names)):
        sample = wrapped[index]
        reference = augmented[index]
        for key, value in reference.items():
            assert (torch.equal(value, sample[key]) if torch.is_tensor(value) else value == sample[key]), key
        case = names[index][:10]
        assert sample["ruler_use"] == (case in rulers and not sample["is_labeled"])
        if not sample["ruler_use"]:
            assert not sample["ruler_valid"].any()
            continue
        # The same affine applied to the label: every warped pixel of a class must map
        # back to an SI row that the class occupies before augmentation.
        raw = plain[index]["label"]
        _, warped = augmented._geometry(torch.zeros(1, 64, 64), raw, index)
        identity = torch.arange(64.0).expand(64, 64)
        for c in range(1, 20):
            if not (warped == c).any():
                continue
            rows = identity[raw == c]
            source = sample["ruler_si"][0][warped == c]
            inside = (source >= rows.min() - 1) & (source <= rows.max() + 1)
            assert inside.float().mean() >= 0.98, (names[index], c)
            checked += 1
        moved += not torch.equal(sample["ruler_si"][0], identity)
        front = sample["ruler_front"][0][sample["ruler_valid"][0] > 1e-3]
        assert ((front > -1e-5) & (front < 1 + 1e-5)).all()
    assert moved and checked > 100, "the fixture must exercise affines on labelled structures"


# ----------------------------------------------------------------- training ---

def doctor_train_cache(cache_root, data, image_size):
    """Replace the 1-step A's train probabilities by label-derived ones (canal present)."""
    from levelkey.data.dataset import _read_transposed
    from levelkey.data.reference_cache import canonical_probabilities, probability_statistics
    from levelkey.utils import file_hash
    root = cache_root / "train"
    manifest = json.loads((root / "manifest.json").read_text())
    for name in manifest["slices"]:
        label = _read_transposed(data / "train/label" / name, torch.long)
        label = F.interpolate(label[None, None].float(), size=(image_size, image_size), mode="nearest")[0, 0].long()
        stored = torch.full((20, image_size, image_size), 0.02 / 19).scatter_(0, label[None], 0.98).half()
        path = root / "probabilities" / (name + ".npy")
        np.save(path, stored.numpy(), allow_pickle=False)
        manifest["slices"][name].update(probability_statistics(canonical_probabilities(stored)),
                                        probability_sha256=file_hash(path))
    (root / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("arm", ["A", "JOINT-pos"])
@pytest.mark.parametrize("ruler", ["anchor", "volume"])
def test_train_py_with_pseudo_ruler(arm, ruler, spine_data, tmp_path, monkeypatch, two_cpu_threads):
    from test_smoke import fake_geometry, prepare_assets, shrink, start_and_resume
    from levelkey.config import load_config
    monkeypatch.chdir(tmp_path)
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=fake_geometry):
        joint = replace(shrink(load_config(CONFIGS / "JOINT-pos.yaml"), spine_data, tmp_path / "joint"),
                        image_size=64, max_samples=4 * SLICES, labelnum=SLICES)
        joint = prepare_assets(joint, tmp_path)          # 1-step frozen A + its cache
        doctor_train_cache(Path(joint.reference_cache), spine_data, 64)
        base = joint if arm == "JOINT-pos" else replace(
            shrink(load_config(CONFIGS / "A.yaml"), spine_data, tmp_path / "unused"),
            image_size=64, max_samples=4 * SLICES, labelnum=SLICES)
        cfg = replace(base, output_dir=str(tmp_path / f"{arm}-B1"), pseudo_ruler=ruler,
                      pseudo_ruler_teacher=joint.reference_teacher, pseudo_ruler_cache=joint.reference_cache,
                      confidence=0.0, background_confidence=0.0).validate()
        start_and_resume(cfg, tmp_path, monkeypatch)
    output = Path(cfg.output_dir)
    split = json.loads((output / "split.json").read_text())["pseudo_ruler"]
    assert split["ruler"] == ruler and split["cases_with_ruler"] == 3 == split["cases_with_unlabeled_slices"]
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    train = [row for row in rows if row["kind"] == "train"]
    assert all(row["ruler_samples"] == 2 for row in train), "both unlabeled samples carry a ruler"
    assert all(0 < row["ruler_covered_fraction"] < 0.5 for row in train)
    assert any(row["ruler_changed_fraction"] > 0 for row in train), "a random teacher must be renumbered"


def test_config_rejects_half_set_ruler():
    from levelkey.config import load_config
    cfg = load_config(CONFIGS / "A.yaml")
    with pytest.raises(ValueError):
        replace(cfg, pseudo_ruler="anchor").validate()
    with pytest.raises(ValueError):
        replace(cfg, pseudo_ruler_cache="x").validate()
    with pytest.raises(ValueError):
        replace(cfg, pseudo_ruler="row").validate()
    assert replace(cfg, pseudo_ruler="anchor", pseudo_ruler_teacher="t", pseudo_ruler_cache="c").validate()
