"""Is there anything left for a relation query and an edit selector to win? Zero training, valid only.

    python tools/interface_ledger.py --study 42=<study42> --study 43=<study43> --study 44=<study44> \
        --budget 10 --arm JOINT-pos-TA-K0 --refined JOINT-pos-TA-K0+edge-k0-cc --checkpoint best \
        --geometry-manifest "$GEO" --output-dir outputs/interface_ledger_k0

CPU only, no checkpoint. Reads the native valid labels and the predictions saved by scripts/score.py
(<study>/evaluation/<ckpt>_valid_offset_linear/pctXX/<arm>/) and by tools/edge_refiner.py evaluate
(the --refined arm; without it only check 1 runs). Every volume must reproduce its results.json.

Check 1, ledger. The boundary points of "GT background predicted as disc", exactly those of
boundary_sources.py (S2, background->disc), minus the same points of the ceiling (GT through the
224 round trip), split by where the pixel lies in the GT slice:
  strip      background between the disc and a vertebra or the canal: the nearest pixels of the two
             structures lie on opposite sides (angle >= 120 degrees) and their two distances add up to
             at most the gap width. Distances run between pixel centres, so a gap of n pixels
             measures n + 1 pixel spacings. The only place where both sides of a relation exist.
  anterior, posterior, endplate side
             the rest, by the direction from the nearest disc pixel. Posterior is the direction from
             the disc centre to the nearest canal pixel, averaged over the slices of the case that
             hold both; discs without one use the case mean.
Also reported: the same share of all background pixels within the band around discs (what a place
would get if errors were spread evenly) and what the GT disc outline touches (vertebra, canal or
background), i.e. whether SPIDER leaves unlabelled strips at all.

Check 2, headroom. Every pixel the refiner changed is taken or refused with the GT in hand:
  perfect    takes the edits that become right, and foreground -> background edits of pixels wrong
             before and after. Each of these raises main Dice or leaves it; every edit that breaks
             a right pixel is refused. Upper bound for any selector up to edits between two wrong
             foreground classes, which are refused and counted.
  piece      takes or refuses whole connected changed pieces (per slice, 8-connected) by the sign
             of their first-order Dice change. Closer to what a selector could do.
  relation   perfect only where two different structures are both near (their distances, 0 inside
             a structure, add up to at most the gap width); the refiner unchanged elsewhere. Upper
             bound for a selector whose only knowledge is a relation between two structures.
  no_disc_growth   refuses all background -> disc edits. Needs no GT: a baseline.

Supplement, added 2026-12-29 after check 1 had been read on K0 (it decides nothing). Check 1 showed that
the GT disc outline touches a vertebra along 0.6% of its length, so the relation "background separates
disc and vertebra" holds almost everywhere and needs no query. The report therefore adds how much of
the predicted disc outline touches a vertebra, and a rule without GT, text or training: predicted disc
pixels that share an edge with a predicted vertebra pixel become background (one native pixel, disc
side only). A relation query has to beat this rule.

CRITERIA and decide() were written before any real result; do not edit them after seeing one.
Limits: the places come from the GT, a real query would have to find them. The 21 valid cases were
used for earlier choices (and for best.pt). Passing shows room, not that a query can use it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import boundary_sources as bs  # noqa: E402
import error_decomposition as ed  # noqa: E402

CRITERIA = {
    "gap_mm": 4.0,                    # widest strip; twice the 2 mm boundary band
    "strip_share_min": 1 / 3,         # strip share of the own background->disc points
    "selection_headroom_min": 0.5,    # perfect - refined, main Dice points
    "relation_headroom_min": 0.3,     # relation - refined; the gain step 3 of the plan asks for
}
GAPS_MM = (3.0, 4.0, 6.0)             # reported; only CRITERIA["gap_mm"] decides
BAND_MM = 2.0                         # as boundary_sources.py
FAMILY = ed.FAMILY
DISC = 3
OPPOSITE = -0.5                       # cosine of 120 degrees
PLACES = ("strip_vertebra", "strip_canal", "anterior", "posterior", "endplate_side", "unknown")
PLACE_NAMES = {"strip_vertebra": "窄带：椎间盘与椎骨之间", "strip_canal": "窄带：椎间盘与椎管之间",
               "anterior": "椎间盘前缘", "posterior": "椎间盘后缘（非窄带）",
               "endplate_side": "上下侧（非窄带）", "unknown": "方向不明"}
SELECTORS = ("perfect", "piece", "relation", "no_disc_growth")
SELECTOR_NAMES = {"perfect": "完美选择（逐像素）", "piece": "完美选择（逐块）",
                  "relation": "只在两结构相邻处完美选择", "no_disc_growth": "拒绝全部“背景改成椎间盘”"}
EIGHT = np.ones((3, 3), dtype=bool)


# ------------------------------------------------------------------ geometry ---

def tissue_fields(tissue, sampling):
    """{tissue: (distance in mm [H, W], vector to the nearest pixel in mm [2, H, W], its index)}."""
    grid = np.indices(tissue.shape)
    scale = np.asarray(sampling, dtype=float)[:, None, None]
    fields = {}
    for t in (1, 2, 3):
        mask = tissue == t
        if mask.any():
            distance, nearest = ndi.distance_transform_edt(~mask, sampling=sampling, return_indices=True)
            fields[t] = (distance, (nearest - grid) * scale, nearest)
    return fields


def strips(tissue, fields, own, gap_mm):
    """Which other tissue faces ``own`` across a background strip of at most gap_mm (0 = none)."""
    out = np.zeros(tissue.shape, dtype=np.int64)
    if own not in fields:
        return out
    best = np.full(tissue.shape, np.inf)
    d_own, v_own, _ = fields[own]
    for other, (d, v, _) in fields.items():
        if other == own:
            continue
        cosine = (v_own * v).sum(0) / np.maximum(d_own * d, 1e-9)
        width = d_own + d
        hit = (tissue == 0) & (width <= gap_mm + 1e-6) & (cosine <= OPPOSITE + 1e-9) & (width < best)
        out[hit] = other
        best[hit] = width[hit]
    return out


def two_structures(shape, fields, gap_mm):
    """Pixels whose distances to two different tissues (0 inside) add up to at most gap_mm."""
    if len(fields) < 2:
        return np.zeros(shape, dtype=bool)
    nearest = np.sort(np.stack([f[0] for f in fields.values()]), axis=0)
    return nearest[0] + nearest[1] <= gap_mm + 1e-6


def posterior_directions(target, axis, sampling):
    """Unit in-plane vector disc -> canal per disc class of a case, and the case mean under key 0."""
    sums = {}
    scale = np.asarray(sampling, dtype=float)
    for index in range(target.shape[axis]):
        labels = np.take(target, index, axis=axis)
        canal = np.argwhere(labels == 10) * scale
        if not len(canal):
            continue
        for c in np.unique(labels[FAMILY[labels] == DISC]):
            centre = np.argwhere(labels == c).mean(0) * scale
            offset = canal[np.argmin(((canal - centre) ** 2).sum(1))] - centre
            length = np.hypot(*offset)
            if length > 0:
                for key in (int(c), 0):
                    sums[key] = sums.get(key, 0) + offset / length
    return {key: v / np.hypot(*v) for key, v in sums.items() if np.hypot(*v) > 1e-6}


def places(labels, tissue, fields, directions, gap_mm):
    """Index into PLACES of every background pixel, seen from its nearest disc; -1 elsewhere."""
    out = np.full(labels.shape, -1, dtype=np.int64)
    if DISC not in fields:
        return out
    background = tissue == 0
    distance, vector, nearest = fields[DISC]
    classes = labels[nearest[0], nearest[1]]
    posterior = np.zeros((2, *labels.shape))
    for c in np.unique(classes):
        direction = directions.get(int(c), directions.get(0))
        if direction is not None:
            posterior[:, classes == c] = direction[:, None]
    cosine = -(vector * posterior).sum(0) / np.maximum(distance, 1e-9)   # vector points to the disc
    known = (posterior != 0).any(0)
    out[background] = PLACES.index("endplate_side")
    out[background & (cosine >= 0.5)] = PLACES.index("posterior")
    out[background & (cosine <= -0.5)] = PLACES.index("anterior")
    out[background & ~known] = PLACES.index("unknown")
    facing = strips(tissue, fields, DISC, gap_mm)
    out[facing == 1] = PLACES.index("strip_vertebra")
    out[facing == 2] = PLACES.index("strip_canal")
    return out


# ------------------------------------------------------------------- check 1 ---

def ledger(volumes, target, axis, spacing, gaps=GAPS_MM, band_mm=BAND_MM):
    """Points of one case per source and place, and the GT geometry.

    Returns ({source: {"place": [gap, place], "strip": [gap, tissue], "into": [tissue]}}, geometry)."""
    sampling = tuple(float(s) for i, s in enumerate(spacing) if i != axis)
    directions = posterior_directions(target, axis, sampling)
    weights = {s: bs.case_weights(p, target) for s, p in volumes.items()}
    out = {s: {"place": np.zeros((len(gaps), len(PLACES))), "strip": np.zeros((len(gaps), 4)),
               "into": np.zeros(4)} for s in volumes}
    geometry = {"near": np.zeros((len(gaps), len(PLACES))), "outline": np.zeros(4)}
    for index in range(target.shape[axis]):
        gt = np.take(target, index, axis=axis)
        tissue = FAMILY[gt]
        if not tissue.any():
            continue   # every error of such a slice is a spurious structure, not a boundary error
        fields = tissue_fields(tissue, sampling)
        place = [places(gt, tissue, fields, directions, gap) for gap in gaps]
        strip = [{t: strips(tissue, fields, t, gap) > 0 for t in (1, 2, 3)} for gap in gaps]
        if DISC in fields:
            near = (tissue == 0) & (fields[DISC][0] <= band_mm)
            for g in range(len(gaps)):
                geometry["near"][g] += np.bincount(place[g][near], minlength=len(PLACES))
            for t in (0, 1, 2):
                geometry["outline"][t] += bs.pair_perimeter_mm(tissue, DISC, t, sampling)
        distance = bs.edge_distance_mm(gt, sampling)
        for source, prediction in volumes.items():
            pred = np.take(prediction, index, axis=axis)
            wrong, _, _, spurious, close = bs.classify(gt, pred, distance, band_mm)
            loss = wrong & (tissue == 0) & ~spurious & close
            predicted = FAMILY[pred]
            points = weights[source][pred]
            for t in (1, 2, 3):
                mask = loss & (predicted == t)
                if not mask.any():
                    continue
                out[source]["into"][t] += points[mask].sum()
                for g in range(len(gaps)):
                    out[source]["strip"][g, t] += points[mask & strip[g][t]].sum()
                    if t == DISC:
                        # no GT disc in this slice -> the predicted disc is spurious -> not in mask
                        np.add.at(out[source]["place"][g], place[g][mask], points[mask])
    return out, geometry


# ------------------------------------------------------------------- check 2 ---

def select(base, refined, target, weight, axis, spacing, gap_mm):
    """{selector: volume} and edit counts [became right, became wrong, wrong -> background, wrong -> other]."""
    sampling = tuple(float(s) for i, s in enumerate(spacing) if i != axis)
    changed = refined != base
    right, was_right = changed & (refined == target), changed & (base == target)
    removed = changed & ~right & ~was_right & (refined == 0)
    take = {"perfect": right | removed, "no_disc_growth": changed & ~((base == 0) & (FAMILY[refined] == DISC)),
            "piece": np.zeros_like(changed), "relation": changed.copy()}
    for index in range(target.shape[axis]):
        def cut(volume):
            return np.take(volume, index, axis=axis)
        moved = cut(changed)
        if not moved.any():
            continue
        gt, b, r = cut(target), cut(base), cut(refined)
        # First-order points of accepting an edit: a voxel moves out of class b into class r.
        gain = (np.where(r == gt, weight[r], -weight[r]) - np.where(b == gt, weight[b], -weight[b]))
        pieces, count = ndi.label(moved, structure=EIGHT)
        total = np.bincount(pieces.ravel(), weights=np.where(moved, gain, 0).ravel(), minlength=count + 1)
        location = [slice(None)] * 3
        location[axis] = index
        location = tuple(location)
        take["piece"][location] = moved & (total[pieces] > 0)
        zone = two_structures(gt.shape, tissue_fields(FAMILY[gt], sampling), gap_mm)
        take["relation"][location] = np.where(zone, cut(take["perfect"]), moved)
    counts = np.array([right.sum(), was_right.sum(), removed.sum(),
                       (changed & ~right & ~was_right & ~removed).sum()], dtype=np.int64)
    return {name: np.where(take[name], refined, base) for name in SELECTORS}, counts


# -------------------------------------------------------------- supplement ---

def open_gap(volume, axis):
    """Predicted disc pixels that share an in-plane edge with a predicted vertebra pixel -> background."""
    tissue = np.moveaxis(FAMILY[volume], axis, 0)
    vertebra = tissue == 1
    beside = np.zeros_like(vertebra)
    beside[:, 1:] |= vertebra[:, :-1]
    beside[:, :-1] |= vertebra[:, 1:]
    beside[:, :, 1:] |= vertebra[:, :, :-1]
    beside[:, :, :-1] |= vertebra[:, :, 1:]
    out = volume.copy()
    out[np.moveaxis((tissue == DISC) & beside, 0, axis)] = 0
    return out


def disc_outline(volume, axis, spacing):
    """Length (mm) of the disc outline against background, vertebra and canal."""
    sampling = tuple(float(s) for i, s in enumerate(spacing) if i != axis)
    tissue = FAMILY[volume]
    return np.array([sum(bs.pair_perimeter_mm(np.take(tissue, k, axis=axis), DISC, t, sampling)
                         for k in range(volume.shape[axis])) for t in (0, 1, 2)])


# ------------------------------------------------------------------ decision ---

def bootstrap_ratio(top, bottom, draws=10000, seed=0):
    """Case bootstrap CI of sum(top) / sum(bottom); None if the denominator can reach zero."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(top), (draws, len(top)))
    below = np.asarray(bottom)[pick].sum(1)
    if (below <= 0).any():
        return None
    ratio = np.asarray(top)[pick].sum(1) / below
    return float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))


def verdict(mean, by_seed, minimum):
    """stop: the mean misses the minimum; go: the mean and every seed reach it; else unclear."""
    if mean is None or any(v is None for v in by_seed):
        return "unclear"
    if mean < minimum:
        return "stop"
    return "go" if all(v >= minimum for v in by_seed) else "unclear"


def decide(strip_share, selection=None, relation=None):
    """Each argument: (mean over seeds, [value per seed]). Missing checks are not decided."""
    out = {"strip": verdict(*strip_share, CRITERIA["strip_share_min"])}
    if selection is not None:
        out["selection"] = verdict(*selection, CRITERIA["selection_headroom_min"])
        out["relation"] = verdict(*relation, CRITERIA["relation_headroom_min"])
    return out


# ---------------------------------------------------------------- study I/O ---

def evaluation_root(study, checkpoint):
    directory = study / "evaluation" / f"{checkpoint}_valid_offset_linear"
    renamed = directory.with_name(directory.name + "_teacher1")   # as score.py
    return renamed if renamed.is_dir() else directory


def load_scores(study, budget, arm, checkpoint, seed):
    folder = evaluation_root(study, checkpoint) / f"pct{budget}" / arm
    if not (folder / "results.json").is_file():
        raise FileNotFoundError(f"seed {seed}: {folder / 'results.json'} missing: run scripts/score.py "
                                "(or tools/edge_refiner.py evaluate for a refined arm) with this --checkpoint")
    if not (folder / "predictions").is_dir():
        raise FileNotFoundError(f"seed {seed}: {folder / 'predictions'} missing (score.py --no-predictions?)")
    result = ed.read_json(folder / "results.json")
    if (result["checkpoint_kind"] != checkpoint or result.get("upsample") != "offset_linear"
            or result["network"] != "teacher1" or result.get("split", "valid") != "valid"):
        raise ValueError(f"{folder}: other checkpoint, split, network or upsampling method")
    recorded = result.get("comparison_protocol", {}).get("seed")
    if recorded is not None and str(recorded) != seed:
        raise ValueError(f"{folder}: trained with seed {recorded}, given as {seed}")
    return folder, result


def run(studies, budget, arm, refined, checkpoint, geometry_manifest):
    from levelkey.cli.score import ceiling_case, verified_spacing
    from levelkey.evaluation.volumes import _audit_raw_case
    scored, configs = {}, {}
    for seed, study in studies.items():
        scored[seed] = {"base": load_scores(study, budget, arm, checkpoint, seed)}
        if refined:
            scored[seed]["refined"] = load_scores(study, budget, refined, checkpoint, seed)
            hashes = {result.get("checkpoint_sha256") for _, result in scored[seed].values()}
            if len(hashes) != 1:
                raise ValueError(f"seed {seed}: {refined} was not made from the scored checkpoint of {arm}")
        configs[seed] = ed.study_config(study, budget, [arm])
    if len({(str(Path(c["root_path"]).resolve()), str(c["image_size"])) for c in configs.values()}) != 1:
        raise ValueError("The studies differ in data root or image size")
    config = next(iter(configs.values()))
    png_root = Path(config["root_path"])
    volume_root = Path(config.get("volume_root") or png_root.parent / "mha")
    groups = ed.native_slices(png_root, "valid")
    manifest = ed.read_json(geometry_manifest)
    for seed, arms in scored.items():
        for _, result in arms.values():
            if {c["case"] for c in result["cases"]} != set(groups):
                raise ValueError(f"seed {seed}: scored cases differ from the valid slices")
    ceilings = [evaluation_root(study, checkpoint) / f"ceiling_{config['image_size']}" / "results.json"
                for study in studies.values()]
    ceiling_rows = next(({c["case"]: c["classes"] for c in ed.read_json(p)["cases"]} for p in ceilings if p.is_file()), None)
    if ceiling_rows is None:
        print("WARNING no ceiling results.json: the ceiling is not cross-checked against score.py", flush=True)
    cases = {}
    for case, names in groups.items():
        record = _audit_raw_case(png_root, volume_root, "valid", case, names)
        label = sitk.ReadImage(record["reference"])
        target = sitk.GetArrayFromImage(label).astype(np.int64)
        spacing, _ = verified_spacing(record, manifest, label)
        axis = record["slice_axis"]
        volumes = {"ceiling": ceiling_case(SimpleNamespace(root=png_root / "valid"), record,
                                           config["image_size"], "offset_linear").astype(np.int64)}
        if ceiling_rows is not None:
            ed.check_counts(case, volumes["ceiling"], target, ceiling_rows[case])
        entry = {"seeds": {}}
        for seed, arms in scored.items():
            loaded = {}
            for kind, (folder, result) in arms.items():
                loaded[kind] = sitk.GetArrayFromImage(
                    sitk.ReadImage(str(folder / "predictions" / f"{case}.mha"))).astype(np.int64)
                if loaded[kind].shape != target.shape:
                    raise ValueError(f"{folder} {case}: prediction and label shapes differ")
                rows = next(c for c in result["cases"] if c["case"] == case)["classes"]
                ed.check_counts(case, loaded[kind], target, rows)
            volumes[seed] = loaded["base"]
            row = entry["seeds"][seed] = {"dice": {"base": bs.main_dice(loaded["base"], target)}}
            row["outline"] = {kind: disc_outline(volume, axis, spacing) for kind, volume in loaded.items()}
            for kind, volume in loaded.items():
                row["dice"][f"{kind}_gap"] = bs.main_dice(open_gap(volume, axis), target)
            if refined:
                chosen, counts = select(loaded["base"], loaded["refined"], target,
                                        bs.case_weights(loaded["base"], target), axis, spacing, CRITERIA["gap_mm"])
                row["dice"]["refined"] = bs.main_dice(loaded["refined"], target)
                row["dice"].update({name: bs.main_dice(v, target) for name, v in chosen.items()})
                row["edits"] = counts
        entry["ceiling_outline"] = disc_outline(volumes["ceiling"], axis, spacing)
        entry["points"], entry["geometry"] = ledger(volumes, target, axis, spacing)
        cases[case] = entry
        print(f"{case}: {len(names)} slices", flush=True)
    for seed, arms in scored.items():
        for kind, (folder, result) in arms.items():
            mean = float(np.mean([c["seeds"][seed]["dice"][kind] for c in cases.values()]))
            if not np.isclose(mean, 100 * result["overall"]["dice"], atol=1e-6):
                raise AssertionError(f"{folder}: Dice {mean:.6f} != results.json {100 * result['overall']['dice']:.6f}")
    return cases


# ------------------------------------------------------------------- report ---

def own_points(cases, seeds, key):
    """[seed, case, ...] arm - ceiling."""
    return np.array([[c["points"][s][key] - c["points"]["ceiling"][key] for c in cases.values()] for s in seeds])


def summarise(cases, seeds, has_refined):
    from levelkey.evaluation.scoring import bootstrap
    primary = GAPS_MM.index(CRITERIA["gap_mm"])
    place = own_points(cases, seeds, "place")            # seed, case, gap, place
    strip = place[..., :2].sum(-1)                        # seed, case, gap
    total = place[:, :, primary].sum(-1)                  # seed, case (same for every gap)
    share = []
    for g in range(len(GAPS_MM)):
        by_seed = [float(a / b) if b > 0 else None for a, b in zip(strip[..., g].sum(1), total.sum(1))]
        mean = float(strip[..., g].sum() / total.sum()) if total.sum() > 0 else None
        share.append({"gap_mm": GAPS_MM[g], "mean": mean, "by_seed": by_seed,
                      "ci": bootstrap_ratio(strip[..., g].mean(0), total.mean(0))})
    near = sum(c["geometry"]["near"] for c in cases.values())
    out = {"place": place.mean(1), "total": total.mean(1), "share": share, "near": near / np.maximum(near.sum(1, keepdims=True), 1),
           "outline": sum(c["geometry"]["outline"] for c in cases.values()),
           "into": own_points(cases, seeds, "into").mean(1), "strip_any": own_points(cases, seeds, "strip").mean(1),
           "place_case": place.mean(0)[:, primary]}
    kinds = ("base", "refined") if has_refined else ("base",)

    def touching(lengths):
        total = np.sum(lengths, axis=0)
        return float(total[1] / max(total.sum(), 1e-9))
    out["touch"] = {"ceiling": touching([c["ceiling_outline"] for c in cases.values()]),
                    **{k: [touching([c["seeds"][s]["outline"][k] for c in cases.values()]) for s in seeds] for k in kinds}}
    out["gap_rule"] = {}
    for kind in kinds:
        diff = np.array([[c["seeds"][s]["dice"][f"{kind}_gap"] - c["seeds"][s]["dice"][kind] for c in cases.values()]
                         for s in seeds])
        per_case = diff.mean(0)
        out["gap_rule"][kind] = {"mean": float(diff.mean()), "by_seed": diff.mean(1).tolist(),
                                 "better": int((per_case > 0).sum()), "worse": int((per_case < 0).sum()),
                                 "ci": bootstrap(per_case) if len(per_case) > 1 else None}
    selection = relation = None
    if has_refined:
        dice = {k: np.array([[c["seeds"][s]["dice"][k] for c in cases.values()] for s in seeds])
                for k in ("base", "refined", *SELECTORS)}
        out["dice"] = {k: v.mean(1) for k, v in dice.items()}
        out["headroom"] = {}
        for name in ("base", *SELECTORS):
            diff = dice[name] - dice["refined"]
            per_case = diff.mean(0)
            out["headroom"][name] = {"mean": float(diff.mean()), "by_seed": diff.mean(1).tolist(),
                                     "ci": bootstrap(per_case) if len(per_case) > 1 else None}
        out["edits"] = np.array([sum(c["seeds"][s]["edits"] for c in cases.values()) for s in seeds])
        selection, relation = ((out["headroom"][k]["mean"], out["headroom"][k]["by_seed"]) for k in ("perfect", "relation"))
    out["decision"] = decide((share[primary]["mean"], share[primary]["by_seed"]), selection, relation)
    return out


def number(value, digits=2, sign=False):
    return "–" if value is None else f"{value:{'+' if sign else ''}.{digits}f}"


def percent(value):
    return "–" if value is None else f"{100 * value:.1f}%"


def interval(ci, form):
    return "" if ci is None else f" [{form(ci[0])}, {form(ci[1])}]"


WORDS = {"strip": {"stop": "停止双向关系查询：窄背景带的损失不到三分之一。",
                   "go": "窄背景带的损失达到三分之一，关系查询有对象，可以进入下一步。"},
         "selection": {"stop": "停止选择这一步：完美选择也多不出 0.5 点。",
                       "go": "选择还有空间，可以进入下一步。"},
         "relation": {"stop": "停止用关系做选择：即使在两结构相邻处选得全对，也达不到第 3 步要求的 0.3 点。",
                      "go": "两结构相邻处的空间够第 3 步的 0.3 点。这是上限，不是预期收益。"}}
UNCLEAR = "未定：平均值过线，但不是每个种子都过线，或分母不为正。不能当作通过。"


def report(s, seeds, arm, refined, checkpoint, cases):
    primary = GAPS_MM.index(CRITERIA["gap_mm"])
    head = " | ".join(f"seed {x}" for x in seeds)
    lines = [f"# 界面分账与选择空间：{arm}（{checkpoint}.pt，{len(cases)} 例验证病例）", "",
             "单位为主 Dice 点。“自身损失”= 模型减去 224 往返上限。区间按病例重抽样，先对种子取平均。", "", "## 结论", ""]
    for key in s["decision"]:
        lines.append(f"- {WORDS[key].get(s['decision'][key], UNCLEAR)}")
    if not refined:
        lines.append("- 检查 2 未运行：没有给出 --refined。")
    lines += ["", f"## 检查 1：“背景判成椎间盘”的边界损失在哪里（窄带宽度上限 {CRITERIA['gap_mm']:g} mm）", "",
              f"| 位置 | {head} | 平均 | 占比 | 若误差均匀分布的占比 |", "|---|" + "---:|" * (len(seeds) + 3)]
    mean_total = s["total"].mean()
    for i, name in enumerate(PLACES):
        row = s["place"][:, primary, i]
        lines.append(f"| {PLACE_NAMES[name]} | " + " | ".join(number(v, sign=True) for v in row)
                     + f" | {number(row.mean(), sign=True)} | {percent(row.mean() / mean_total if mean_total > 0 else None)} | "
                     f"{percent(s['near'][primary, i])} |")
    lines.append("| 合计 | " + " | ".join(number(v, sign=True) for v in s["total"])
                 + f" | {number(mean_total, sign=True)} | | |")
    lines += ["", "窄带占比随宽度上限的变化（只有 " + f"{CRITERIA['gap_mm']:g} mm 用于判定）：", "",
              f"| 宽度上限 | {head} | 平均 [95% 区间] |", "|---|" + "---:|" * (len(seeds) + 1)]
    for row in s["share"]:
        lines.append(f"| {row['gap_mm']:g} mm | " + " | ".join(percent(v) for v in row["by_seed"])
                     + f" | {percent(row['mean'])}{interval(row['ci'], percent)} |")
    minimum = CRITERIA["strip_share_min"]
    sides = {row["mean"] >= minimum for row in s["share"] if row["mean"] is not None}
    if len(sides) > 1:
        lines += ["", "注意：结论随宽度上限改变，窄带的定义本身会影响判定。"]
    outline = s["outline"] / max(s["outline"].sum(), 1e-9)
    lines += ["", f"真值里椎间盘轮廓的长度：{percent(outline[1])} 直接接椎骨，{percent(outline[2])} 直接接椎管，"
              f"{percent(outline[0])} 接背景。", "",
              "其他组织的“背景判成前景”（全部 / 其中窄带）：" + "；".join(
                  f"{name} {number(s['into'][:, t].mean(), sign=True)} / {number(s['strip_any'][:, primary, t].mean(), sign=True)}"
                  for t, name in ((1, "椎骨"), (2, "椎管"), (3, "椎间盘"))) + "。"]
    if refined:
        lines += ["", f"## 检查 2：在 {refined} 上选择改动还有多少空间", "",
                  f"| 做法 | {head} | 平均 Dice | 相对细化 [95% 区间] |", "|---|" + "---:|" * (len(seeds) + 2)]
        for name, label in (("base", "不细化"), ("refined", "全部接受（现有细化）"), *SELECTOR_NAMES.items()):
            row = s["dice"][name]
            gap = s["headroom"].get(name)
            change = "–" if gap is None else number(gap["mean"], sign=True) + interval(gap["ci"], lambda v: number(v, sign=True))
            lines.append(f"| {label} | " + " | ".join(number(v) for v in row) + f" | {number(row.mean())} | {change} |")
        lines += ["", "除“拒绝全部”一行外，选择都用了真值，是上限。“两结构相邻处”的距离规则比窄带宽松，"
                  "包括终板和角落。", "",
                  "| 种子 | 改对 | 改错 | 错像素改成背景 | 错像素改成另一类（不接受） |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {seed} | " + " | ".join(str(int(v)) for v in row) + " |" for seed, row in zip(seeds, s["edits"])]
    names = {"base": "不细化", "refined": "现有细化"}
    order = "seed " + " / ".join(seeds)
    lines += ["", "## 补充：不用文本的“留缝”规则（看过检查 1 后才加，不参与判定）", "",
              "预测里与椎骨共边的椎间盘像素一律改成背景，不用真值，不训练。关系查询必须胜过它。", "",
              f"椎间盘轮廓直接接椎骨的比例：真值 {percent(outline[1])}，224 往返上限 {percent(s['touch']['ceiling'])}。", "",
              f"| 输入 | 接椎骨的比例（{order}） | 规则带来的 Dice 变化（{order}） | 平均 [95% 区间] | 变好/变差病例 |",
              "|---|---|---|---|---|"]
    for kind, rule in s["gap_rule"].items():
        lines.append(f"| {names[kind]} | " + " / ".join(percent(v) for v in s["touch"][kind]) + " | "
                     + " / ".join(number(v, sign=True) for v in rule["by_seed"])
                     + f" | {number(rule['mean'], sign=True)}{interval(rule['ci'], lambda v: number(v, sign=True))} | "
                     f"{rule['better']}/{rule['worse']} |")
    lines += ["", "## 每例", "", "| 病例 | 窄带损失 | “背景判成椎间盘”合计 |"
              + (" 完美选择相对细化 | 相邻处选择相对细化 |" if refined else ""),
              "|---|---:|---:|" + ("---:|---:|" if refined else "")]
    for i, (case, entry) in enumerate(cases.items()):
        row = s["place_case"][i]
        line = f"| {case} | {number(row[:2].sum(), sign=True)} | {number(row.sum(), sign=True)} |"
        if refined:
            for name in ("perfect", "relation"):
                gain = np.mean([v["dice"][name] - v["dice"]["refined"] for v in entry["seeds"].values()])
                line += f" {number(float(gain), sign=True)} |"
        lines.append(line)
    lines += ["", "## 读数限制", "",
              "- 位置来自真值，真正的查询要自己找到这些位置。通过只说明有空间，不说明关系查询能用上。",
              "- 这批验证病例已多次用于选择" + ("，best.pt 也由它们选出。" if checkpoint == "best" else "。")]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- CLI ---

def study_argument(value):
    seed, separator, directory = value.partition("=")
    if not separator or not seed or not directory:
        raise argparse.ArgumentTypeError("use SEED=DIRECTORY")
    return seed, Path(directory).resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIRECTORY")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arm", default="JOINT-pos-TA-K0")
    parser.add_argument("--refined", help="arm written by edge_refiner.py evaluate; omit to run check 1 only")
    parser.add_argument("--checkpoint", choices=("last", "best"), required=True)
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    studies = dict(args.study)
    if len(studies) != len(args.study) or len(set(studies.values())) != len(studies):
        parser.error("every seed needs its own --study directory")
    cases = run(studies, args.budget, args.arm, args.refined, args.checkpoint, args.geometry_manifest)
    summary = summarise(cases, list(studies), bool(args.refined))
    text = report(summary, list(studies), args.arm, args.refined, args.checkpoint, cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.md").write_text(text)
    (args.output_dir / "ledger.json").write_text(json.dumps(bs.to_json(
        {"criteria": CRITERIA, "places": PLACES, "gaps_mm": GAPS_MM, "arm": args.arm, "refined": args.refined,
         "checkpoint": args.checkpoint, "summary": summary, "cases": cases})))
    print(text)
    print(f"Files: {args.output_dir}")


if __name__ == "__main__":
    main()
