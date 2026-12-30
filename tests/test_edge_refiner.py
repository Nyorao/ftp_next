"""tools/edge_refiner.py: perturbation, 224-grid emulation, identity at initialisation, relabelling."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import edge_refiner as er  # noqa: E402


def square(size=80, low=20, high=60, value=1):
    tissue = np.zeros((size, size), dtype=np.uint8)
    tissue[low:high, low:high] = value
    return tissue


def test_perturbation_without_shift_or_noise_is_the_identity():
    tissue = square()
    tissue[30:40, 62:70] = 2
    rng = np.random.default_rng(0)
    assert np.array_equal(er.perturb(tissue, 0.5, rng, 0.0, 0.0, 8.0, shift=0.0), tissue)
    assert np.array_equal(er.perturb(tissue, 0.5, rng, 0.0, 0.0, 8.0), tissue)


def test_uniform_shift_moves_axis_aligned_edges_by_the_shift_in_mm():
    tissue = square()                                   # 40 x 40 px at 0.5 mm
    rng = np.random.default_rng(0)
    grown = er.perturb(tissue, 0.5, rng, 0.0, 0.0, 8.0, shift=1.0)
    assert (grown[40, 18:62] == 1).all() and grown[40, 17] == 0 and grown[40, 62] == 0   # +2 px per side
    shrunk = er.perturb(tissue, 0.5, rng, 0.0, 0.0, 8.0, shift=-1.0)
    assert (shrunk[40, 22:58] == 1).all() and shrunk[40, 21] == 0 and shrunk[40, 58] == 0
    # Euclidean growth: area = side^2 + 4 * side * r + pi r^2 with r = 2 px.
    assert abs(int((grown == 1).sum()) - (1600 + 4 * 40 * 2 + np.pi * 4)) < 8


def test_components_get_their_own_offsets():
    tissue = np.zeros((60, 120), dtype=np.uint8)
    tissue[20:40, 10:40] = 1
    tissue[20:40, 70:100] = 1
    areas = []
    for seed in range(20):
        out = er.perturb(tissue, 0.5, np.random.default_rng(seed), 1.5, 0.0, 8.0)
        areas.append(((out[:, :55] == 1).sum(), (out[:, 55:] == 1).sum()))
    left, right = np.array(areas).T
    assert not np.array_equal(left, right)


def test_emulated_maps_are_distributions_that_keep_interiors():
    tissue = square(96, 20, 76)
    tissue[40:56, 76:90] = 3
    maps = er.emulate_coarse(tissue, (2.5, 2.5), np.random.default_rng(0), 0.6, (0.7, 2.5))
    assert maps.shape == (4, 96, 96)
    assert torch.allclose(maps.sum(0), torch.ones(96, 96), atol=1e-5)
    argmax = maps.argmax(0).numpy()
    interior = er.edge_band(tissue, (0.5, 0.5), 4.0)
    assert np.array_equal(argmax[~interior], tissue[~interior])


def test_untrained_refiner_returns_the_arm_labels_exactly():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    logits = torch.from_numpy(rng.normal(size=(20, 9, 11)).astype(np.float32)) * 3
    logits[0] += 2
    probabilities = logits.softmax(0)
    maps = torch.nn.functional.interpolate(probabilities[None], size=(37, 45), mode="bilinear",
                                           align_corners=False)[0]
    labels = maps.argmax(0).numpy().astype(np.uint8)
    model = er.EdgeRefiner(3, 8).eval()
    payload = {"settings": {**er.SETTINGS, "grid_mm": 0.5, "band_mm": 50.0}}
    images = [rng.normal(size=(37, 45)) for _ in range(3)]
    with torch.inference_mode():
        out = er.refine_slice(model, payload, labels, er.tissue_maps(maps), images, (0.7, 0.4), "cpu")
    assert np.array_equal(out, labels)
    assert np.array_equal(er.tissue_maps(maps).argmax(0).numpy(), er.FAMILY[labels])


def test_relabel_takes_levels_from_the_nearest_same_tissue_and_never_creates_a_tissue():
    labels = np.zeros((30, 40), dtype=np.uint8)
    labels[5:12, 5:30] = 2          # L4 vertebra
    labels[12:15, 5:30] = 12        # L4/L5 disc
    labels[15:22, 5:30] = 1         # L5 vertebra
    refined = er.FAMILY[labels].copy()
    refined[22, 5:30] = 1           # grow the lower vertebra by one row
    refined[4, 5:30] = 1            # grow the upper vertebra by one row
    refined[25, 33] = 2             # canal pixel: label 10
    refined[0, 0] = 3               # disc pixel far away: nearest disc level
    band = np.ones_like(labels, dtype=bool)
    band[0, 0] = False              # outside the band: never changes
    out = er.relabel(labels, refined, band, (1.0, 1.0))
    assert (out[22, 5:30] == 1).all() and (out[4, 5:30] == 2).all()
    assert out[25, 33] == 10 and out[0, 0] == 0
    no_disc = labels.copy()
    no_disc[no_disc == 12] = 0
    refined = er.FAMILY[no_disc].copy()
    refined[12, 10] = 3
    assert er.relabel(no_disc, refined, np.ones_like(band), (1.0, 1.0))[12, 10] == 0


def test_component_rule_keeps_new_vertebra_with_the_vertebra_it_touches():
    # Arm: L4 rows 5-9, a dilated L4/L5 disc rows 10-15, L5 from row 16 (its top edge is too low).
    labels = np.zeros((30, 40), dtype=np.uint8)
    labels[5:10, 5:30] = 2
    labels[10:16, 5:30] = 12
    labels[16:24, 5:30] = 1
    refined = er.FAMILY[labels].copy()
    refined[11:16, 5:30] = 1        # the refiner gives rows 11-15 back to vertebra (row 10 stays disc)
    band = np.ones_like(labels, dtype=bool)
    nearest = er.relabel(labels, refined, band, (1.0, 1.0), "nearest")
    component = er.relabel(labels, refined, band, (1.0, 1.0), "component")
    assert (nearest[11:13, 5:30] == 2).all()        # nearest: across the disc space, wrong level
    assert (component[11:16, 5:30] == 1).all()      # component: the vertebra it is connected to
    assert np.array_equal(nearest[labels != 12], labels[labels != 12])


def test_component_rule_leaves_unconnected_new_tissue_to_the_arm():
    labels = np.zeros((30, 40), dtype=np.uint8)
    labels[5:12, 5:20] = 2
    refined = er.FAMILY[labels].copy()
    refined[20:23, 30:33] = 1       # isolated vertebra blob in background
    band = np.ones_like(labels, dtype=bool)
    assert (er.relabel(labels, refined, band, (1.0, 1.0), "nearest")[20:23, 30:33] == 2).all()
    assert (er.relabel(labels, refined, band, (1.0, 1.0), "component")[20:23, 30:33] == 0).all()
    with pytest.raises(ValueError):
        er.relabel(labels, refined, band, (1.0, 1.0), "geodesic")


def test_moved_voxels_and_new_components():
    target = np.zeros((2, 10, 10), dtype=np.int64)
    target[:, 2:5, 2:5] = 2
    target[:, 6:9, 2:5] = 3
    base = target.copy()
    base[0, 2, 2] = 0                       # wrong before
    prediction = base.copy()
    prediction[0, 2, 2] = 2                 # wrong -> right
    prediction[0, 6, 2] = 2                 # right -> wrong level (vertebra 3 labelled 2)
    prediction[1, 0, 8] = 12                # right -> wrong tissue, a new disc piece
    prediction[1, 9, 9] = 3                 # right -> wrong tissue, a new piece of class 3 (touches none)
    moves = dict(zip(er.MOVES, er.moved_voxels(base, prediction, target)))
    assert moves == {"right->wrong level": 1, "right->wrong tissue": 2, "wrong->right": 1,
                     "wrong->wrong level": 0, "wrong->wrong tissue": 0}
    count, voxels, right = er.new_components(base, prediction, target, axis=0)
    # slice 0: (6,2) labelled 2 sits across row 5 from the class-2 block -> a new wrong-level piece;
    # slice 1: two new pieces. None equals the reference.
    assert (count, voxels, right) == (3, 3, 0)
    prediction[0, 5, 2] = 2                 # now 8-connected to the class-2 block through row 5
    assert er.new_components(base, prediction, target, axis=0)[0] == 2


def test_removed_components_are_arm_pieces_gone_whole():
    target = np.zeros((1, 12, 12), dtype=np.int64)
    target[0, 2:5, 2:5] = 2
    target[0, 7:10, 2:5] = 3
    base = target.copy()
    prediction = base.copy()
    prediction[0, 2:5, 2:5] = 0          # the class-2 piece is deleted whole (9 correct voxels)
    prediction[0, 7, 2:5] = 0            # the class-3 piece only shrinks
    assert list(er.new_components(prediction, base, target, axis=0)) == [1, 9, 9]


def test_ceiling_maps_match_score_ceiling_labels():
    from torch.nn import functional as F
    from levelkey.evaluation.upsample import OffsetLinear
    rng = np.random.default_rng(3)
    label = np.zeros((90, 70), dtype=np.int64)
    for _ in range(10):
        r, c = rng.integers(0, 80), rng.integers(0, 60)
        label[r:r + rng.integers(3, 12), c:c + rng.integers(3, 12)] = rng.integers(1, 20)
    maps, labels = er.ceiling_maps(label, 32)
    small = F.interpolate(torch.as_tensor(label)[None, None].float(), size=32, mode="nearest")[0, 0]
    assert np.array_equal(labels, OffsetLinear().labels(small.numpy().astype(np.int64), label.shape))
    assert np.allclose(maps.sum(0), 1.0)


def test_training_sample_shapes_and_band():
    rng = np.random.default_rng(0)
    tissue = square(200, 60, 140)
    tissue[95:105, 60:140] = 3
    images = rng.normal(size=(1, 200, 200)).astype(np.float16)
    item = {"images": images, "tissue": tissue, "network_px": (2.5, 2.5),
            "edges": np.argwhere(er.label_edges(tissue)).astype(np.int32)}
    settings = {**er.SETTINGS, "patch": 64, "margin": 16}
    image, coarse, target, band, cranial = er.make_sample(item, settings, rng)
    assert cranial in (-1, 1)
    assert image.shape == (1, 64, 64) and coarse.shape == (4, 64, 64)
    assert target.shape == band.shape == (64, 64) and band.dtype == torch.bool
    assert torch.allclose(coarse.sum(0), torch.ones(64, 64), atol=1e-5)
    logits = er.refined_logits(er.EdgeRefiner(1, 8), image[None].float(), coarse[None])
    assert torch.equal(logits.argmax(1)[0], coarse.argmax(0))   # zero head: input decision


def test_network_shape_follows_the_transposed_png_resize():
    assert er.network_shape(224) == (224, 224)
    assert er.network_shape((160, 224)) == (224, 160)
