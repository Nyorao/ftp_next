"""Pure-function checks of tools/probe_disc_boundary_directions.py (no towers, no data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_dirs", ROOT / "tools/probe_disc_boundary_directions.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

SPACING = (0.5, 0.7)                     # (SI, AP) mm, anisotropic on purpose


def box(shape=(80, 90), rows=(30, 50), cols=(25, 65), label=11):
    labels = np.zeros(shape, np.int64)
    labels[rows[0]:rows[1], cols[0]:cols[1]] = label
    return labels


def test_interface_edges_pairs_disc_and_background():
    labels = box()
    labels[20:30, 25:65] = 1                 # vertebra above: disc/vertebra edges are not candidates
    disc, bg, level = tool.interface_edges(labels)
    assert (labels[disc[:, 0], disc[:, 1]] == 11).all() and (labels[bg[:, 0], bg[:, 1]] == 0).all()
    assert (np.abs(disc - bg).sum(1) == 1).all() and (level == 11).all()
    # 20 bottom + 2 x 20 side edges; the top row touches the vertebra
    assert len(disc) == 40 + 2 * 20


def test_normals_point_outward_and_checks():
    labels = box()
    image = np.where(labels == 11, 0.9, 0.2)
    c = tool.slice_candidates(labels, tool.normalise01(image), SPACING, 12.0)
    ok = c["reason"] == ""
    assert ok.sum() > 0.5 * c["count"]
    disc, bg, _ = tool.interface_edges(labels)
    edge = (bg - disc).astype(float)
    straight = ok & (np.abs(edge[:, 0]) == 1) & (disc[:, 1] > 30) & (disc[:, 1] < 60)
    assert np.allclose(c["n"][straight], edge[straight], atol=1e-3)   # flat parts: normal = edge direction
    assert np.allclose(c["p"], (disc + bg) / 2 * np.asarray(SPACING))
    # corner pixels are kept only if the +-1 mm checks pass
    assert set(c["reason"][~ok]) <= {"inside_not_same_disc", "outside_not_background", "fov_outside_image",
                                      "normal_against_edge"}


def test_fov_exclusion_near_border():
    labels = box(rows=(2, 20), cols=(30, 60))
    image = np.where(labels == 11, 0.9, 0.2)
    c = tool.slice_candidates(labels, tool.normalise01(image), SPACING, 24.0)
    assert (c["reason"] == "fov_outside_image").any()
    assert "constant_slice" in tool.slice_candidates(box(), None, SPACING, 6.0)["reason"].tolist()


def test_sampling_round_robin_deterministic():
    cands = [((11, 0), i) for i in range(5)] + [((12, 0), i) for i in range(5, 7)] + [((11, 1), 7)]
    a = tool.sample_anchors(cands, tool.case_rng("z1", 3), 4)
    b = tool.sample_anchors(cands, tool.case_rng("z1", 3), 4)
    assert a == b and len(set(a)) == 4
    groups = {k for k, i in cands if i in a}
    assert groups == {(11, 0), (12, 0), (11, 1)}            # every group served before any repeats
    assert tool.sample_anchors(cands, tool.case_rng("z1", 3), 100).__len__() == 8


def test_match_gt_recovers_known_shift():
    gt = box()
    for k in (0, 1, 2):
        source = ndi.binary_dilation(gt == 11, iterations=k) * 11 if k else gt.copy()
        c = tool.slice_candidates(source.astype(np.int64), None, SPACING, 6.0)
        segs = tool.interface_segments(gt, SPACING)
        disc, bg, _ = tool.interface_edges(source.astype(np.int64))
        bottom = np.flatnonzero((bg[:, 0] - disc[:, 0] == 1) & (disc[:, 1] == 45))
        assert len(bottom) == 1
        i = bottom[0]
        target, category, renumbered = tool.match_gt(gt, segs, c["p"][i], c["n"][i], 11, SPACING)
        assert category == "ok" and not renumbered
        assert target == pytest.approx(-k * SPACING[0], abs=1e-9)   # B grew k rows -> shrink k * 0.5 mm


def test_match_gt_categories():
    gt = box()
    segs = tool.interface_segments(gt, SPACING)
    p = np.array([50 * SPACING[0] + 3.5, 45 * SPACING[1]])     # 3.5 mm below the GT bottom edge
    assert tool.match_gt(gt, segs, p, np.array([1.0, 0.0]), 11, SPACING)[1] == "no_crossing"
    p = np.array([(50 - 0.5) * SPACING[0] + 1.0, 45 * SPACING[1]])  # 1 mm outside, normal pointing inward
    assert tool.match_gt(gt, segs, p, np.array([-1.0, 0.0]), 11, SPACING)[1] == "reverse"
    blocked = gt.copy()
    blocked[51, :] = 1                                                # vertebra row between B and GT
    segs_b = tool.interface_segments(blocked, SPACING)
    p = np.array([52 * SPACING[0], 45 * SPACING[1]])                 # B edge below the vertebra row
    assert tool.match_gt(blocked, segs_b, p, np.array([1.0, 0.0]), 11, SPACING)[1] == "crosses_vertebra_or_canal"
    thin = np.zeros((80, 90), np.int64)
    thin[30:32, 20:70] = 11
    thin[33:35, 20:70] = 12
    segs_t = tool.interface_segments(thin, SPACING)
    p = np.array([31.5 * SPACING[0], 45 * SPACING[1]])
    assert tool.match_gt(thin, segs_t, p, np.array([1.0, 0.0]), 11, SPACING)[1] == "multiple_crossings"
    t, cat, _ = tool.match_gt(thin, segs_t, np.array([31 * SPACING[0], 19.5 * SPACING[1]]),
                              np.array([1.0, 0.0]), 11, SPACING)
    assert cat == "collinear"


def test_distance_to_interface_matches_dense_sampling():
    gt = box()
    gt[10:15, 10:20] = 12
    segs = tool.interface_segments(gt, SPACING)
    rng = np.random.default_rng(0)
    points = rng.uniform([0, 0], [80 * SPACING[0], 90 * SPACING[1]], (200, 2))
    exact = tool.distance_to_interface(segs, points, limit=100)
    dense = []
    for (y, a, b) in segs[0]:
        x = np.linspace(a, b, 200)
        dense.append(np.stack([np.full_like(x, y), x], 1))
    for (x0, a, b) in segs[1]:
        y = np.linspace(a, b, 200)
        dense.append(np.stack([y, np.full_like(y, x0)], 1))
    dense = np.concatenate(dense)
    brute = np.sqrt(((points[:, None] - dense[None]) ** 2).sum(-1)).min(1)
    assert np.allclose(exact, brute, atol=0.005)
    assert (tool.distance_to_interface(segs, points) <= tool.TRUNCATE_MM).all()


def test_patches_are_bilinear_samples_at_pixel_centres():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    plane = ndi.gaussian_filter(rng.random((120, 100)), 2)
    centres = np.array([[30.0, 35.0], [25.3, 31.7]])
    patches = tool.render_patches(plane, centres, 12.0, SPACING, torch.device("cpu"))[:, 0].double().numpy()
    u = ((np.arange(tool.PATCH) + 0.5) / tool.PATCH - 0.5) * 12.0
    for patch, c in zip(patches, centres):
        rows, cols = np.meshgrid((c[0] + u) / SPACING[0], (c[1] + u) / SPACING[1], indexing="ij")
        expect = ndi.map_coordinates(plane, [rows, cols], order=1)
        assert np.abs(patch - expect).max() < 1e-5
    # row 0 of the patch is cranial (smaller SI), column 0 anterior (smaller AP)
    ramp = np.add.outer(np.arange(120.0), np.zeros(100))
    p = tool.render_patches(ramp, centres[:1], 12.0, SPACING, torch.device("cpu"))[0, 0].numpy()
    assert p[0, 0] < p[-1, 0] and abs(p[0, 0] - p[0, -1]) < 1e-4


def fake_text(dim=16, seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((len(tool.sentences()), dim))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    text, diag = tool.text_directions(vectors, tool.sentences())
    return text, diag


def test_text_directions_orthogonality_and_mean():
    text, diag = fake_text()
    for t in tool.TEMPLATES:
        assert abs(text[f"d3@{t}"] @ text[f"d2@{t}"]) < 1e-12
        assert np.linalg.norm(text[f"d1@{t}"]) == pytest.approx(1)
    assert np.linalg.norm(text["d1@mean"]) == pytest.approx(1)
    assert diag["templates"]["main"]["usable"]["T1"]
    degenerate = np.tile(np.eye(16)[0], (len(tool.sentences()), 1))
    t2, d2 = tool.text_directions(degenerate, tool.sentences())
    assert not d2["templates"]["main"]["usable"]["T1"] and np.isnan(t2["d1@main"]).all()


def test_method_scores_identities_and_indep_formula():
    text, _ = fake_text()
    rng = np.random.default_rng(2)
    emb = rng.standard_normal((5, 7, 16))
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    intensity = rng.random((5, 7))
    scores, order, direction, norm, checks = tool.method_scores(emb.astype(np.float32), intensity, text, 85.0)
    assert checks["identity_max_abs"] < 1e-9 and checks["swap_max_abs"] < 1e-9
    assert set(tool.TEMPLATE_METHODS + tool.MAIN_ONLY) <= set(scores)
    # candidate s = -1 uses centres -2 (minus) and 0 (plus)
    e = emb.astype(np.float32).astype(np.float64)
    m_in, m_out = text["m_in@main"], text["m_out@main"]
    tau = 85.0
    logits_minus = tau * np.stack([e[:, 1] @ m_in, e[:, 1] @ m_out], 1)
    logits_plus = tau * np.stack([e[:, 3] @ m_in, e[:, 3] @ m_out], 1)
    lp = lambda z, k: z[:, k] - np.logaddexp(z[:, 0], z[:, 1])
    assert np.allclose(scores["indep_T0"][:, 1], lp(logits_minus, 0) + lp(logits_plus, 1))
    d = (e[:, 1] - e[:, 3])
    assert np.allclose(scores["T1"][:, 1], (d / np.linalg.norm(d, axis=1, keepdims=True)) @ text["d1@main"])
    assert np.allclose(scores["visual"][:, 1], np.linalg.norm(d, axis=1))
    assert np.allclose(scores["gradient"][:, 1], np.abs(intensity[:, 1] - intensity[:, 3]))
    assert np.allclose(scores["single_T0"][:, 1], -np.abs(e[:, 2] @ text["a@main"]))
    assert np.allclose(order["T1"], (e[:, 2] - e[:, 4]) @ text["a@main"])


def test_choose_and_z1_metrics():
    S = np.array([[0, 1, 3, 1, 0], [1, 1, 1, 1, 1], [5, 1, 0, 1, 5], [0, 0, 1, 2, 0.]])
    shift, tie = tool.choose(S)
    assert shift.tolist() == [0, 0, 0, 1] and tie.tolist() == [False, True, True, False]
    m = tool.z1_metrics(S)
    assert m["A1"].tolist() == [1, 0.5, 0, 0.5]
    assert m["five"].tolist() == [1, 0.2, 0, 0]
    assert m["A1_in"][3] == 1 and m["A1_out"][3] == 0


def test_evaluate_shift_and_bootstrap():
    target = np.array([-1.2, 0.3, 0.9])
    near = np.tile(np.array([1.0, 0.5, 0.2, 0.6, 1.1]), (3, 1))
    m = tool.evaluate_shift(np.array([-1, 0, 1]), target, near)
    assert np.allclose(m["G"], [1.2 - 0.2, 0.0, 0.9 - 0.1])
    assert np.allclose(m["cover_delta"], [0.2 - 0.5, 0, 0.2 - 0.6])
    boot = tool.Bootstrap(["a", "b", "c"])
    e = boot.interval({"a": 1.0, "b": np.nan, "c": 3.0})
    assert e["mean"] == 2.0 and e["n"] == 2 and e["excluded"] == ["b"] and e["lo"] <= 2 <= e["hi"]
    pe = boot.paired({"a": 2.0, "b": 1.0, "c": 0.0}, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert pe["improved"] == 1 and pe["worse"] == 1 and pe["mean"] == 0
