"""Zero-training gates for a teacher-written volume summary (which levels a case has) under LevelKey.

    python tools/teacher_summary_gates.py --study "$STUDY" --budget 10 --device cuda:0
    python tools/teacher_summary_gates.py --study "$STUDY" --budget 10 --summary-only   # CPU, no checkpoint

The 12-03 teacher-text design writes, per case, which vertebra/disc levels frozen A sees in
the whole volume (F1 level range, F2 absent levels). In LevelKey (JOINT-pos-TA) the student
already reads A's 20-class softmax on the case reference slice (max A canal area, keys = SI
position) and on slices i-1/i+1, so the level set of the midline slice is already an input.
This tool asks, before any module code, whether a whole-volume summary carries anything
LevelKey lacks and whether that information could pay for a module at all.

Summary part (frozen-A cache + label PNGs; no checkpoint, no GPU):
  * A-vol   level set of A's argmax over the volume: a level is present when it covers
            >= --min-pixels pixels (224 grid) on >= --min-slices slices (pre-set 20 / 2).
  * A-anchor level set of A's argmax on the evaluation reference slice alone (what the
            LevelKey case branch reads), >= --min-pixels pixels.
  * A-avail per target slice i: A-anchor plus A's levels on slices i-1 and i+1 (>= --min-pixels),
            i.e. the level information LevelKey's case and neighbour branches already receive.
  * GT      the same rule on the labels pushed to the 224 grid with torch-nearest indices
            (accuracy), and "any voxel" on the native labels (the main-Dice class set).
  Per group (valid, labelled train, unlabelled train): exact level-set match, top vertebra /
  top disc match and the sign of the error, A-vol == A-anchor. Other thresholds are listed
  as a sweep and never chosen on these numbers.

Model part (per arm, checkpoint logits, same path as scripts/score.py --upsample):
  The arm's softmax, upsampled as in score.py, then a masked argmax that may only pick
  background, canal and the levels a summary allows. Variants:
    base             no mask; must reproduce score.py's results.json counts (asserted)
    gt_vol           GT volume level set (oracle for F1/F2)
    a_vol            A-vol summary as a hard constraint (post-processing control C-post)
    a_anchor         A-anchor summary (the case branch alone)
    a_avail          per slice, A-avail (everything LevelKey already reads from A)
    pop              one level set for every case: levels in >= 50% of labelled train cases
    shuffle          A-vol summary of another valid case (K derangements, mean)
    gt_slice_tissue  per slice, only tissues present on that GT slice (bound for F3-type
                     "where is this slice" information)
    gt_slice         per slice, only classes present on that GT slice (bound for F4)
  Paired case-level differences vs base with a 95% bootstrap CI (scoring.bootstrap).

Pre-set reading (primary arm, default JOINT-pos-TA; main Dice, case-first, last.pt):
  G-a ceiling     gt_vol - base >= +0.3 with CI > 0. Fail: a volume level set cannot pay
                  for a module; stop F1/F2.
  G-b teacher     a_vol - base >= +0.3 with CI > 0. Pass: the gain is available as
                  post-processing and any module must beat a_vol.
  G-c redundancy  a_vol - a_avail >= +0.3 with CI > 0. Fail: the whole-volume summary adds
                  nothing to what LevelKey already reads from A (anchor + neighbours).
  G-d case info   a_vol - pop >= +0.3 and a_vol - shuffle >= +0.3, both CI > 0.
  G-e train shift exact-set rate of A-vol on labelled minus unlabelled train cases >= 15
                  points: A memorised its labelled cases; teacher text on them is GT in
                  disguise (needs text noise / cross-fitted teacher). A design constraint,
                  not a stop rule.
  Slice bounds    gt_slice_tissue / gt_slice - base < +0.5: slice-position (F3) / slice
                  level-set (F4) text has no target.
A text module is worth training only if G-a, G-c and G-d pass.

Whole-column shift (from the base confusions, no extra inference): two predictions whose level
numbers differ by one everywhere are both plausible orderings, so only a reliable numbering
reference can pick one. Per case, every predicted vertebra/disc level k is relabelled k - d
(d in -2..2, same d for both tissues; a level that would leave 1..9 keeps its label) and d* is
the d with the best main Dice. d* > 0 = the prediction sits d levels too cranial. GT picks d*,
so the gain is the ceiling of ANY global numbering reference (text, ruler or landmark).
  S-a shift ceiling   oracle gain of the primary arm's shift cases (d* != 0 and gain >= 1 point,
                      other cases count 0, so that picking the best of five offsets on noise is not
                      counted), averaged over all cases: >= +0.3 main Dice. Fail: whole-column
                      shifts are not a target on this arm; a numbering reference has nothing to fix.
                      Shifts of only part of the column are not counted (they stay in wrong level %).
  S-b teacher shares  for every primary-arm case with d* != 0 and gain >= 1 point, A's own d* on
                      the same case (A arm scored with --arms A). A case where A has the same d*
                      cannot be fixed by anything A writes (text included); a case where A has
                      d* = 0 means the reference already reached LevelKey and was not used.

Reads valid label PNGs and the train label PNGs (labelled vs unlabelled accuracy is an
analysis, nothing is tuned on it); never opens test data. Writes
<study>/evaluation/<checkpoint>_valid[_offset_linear]/pctXX/teacher_summary_gates.{md,json}
(--summary-only: teacher_summary_only.{md,json}, so a full report is never overwritten).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import error_decomposition as ed  # noqa: E402
from levelkey.data.reference_cache import group_names, select_reference  # noqa: E402
from levelkey.data.volume import CLASS_NAMES, group_complete_slices  # noqa: E402
from levelkey.evaluation.numbering import numbering_metrics  # noqa: E402
from levelkey.evaluation.scoring import bootstrap, floor_index  # noqa: E402

FAMILY = ed.FAMILY
VERTEBRAE = tuple(range(1, 10))
DISCS = tuple(range(11, 20))
LEVELS = VERTEBRAE + DISCS
ALWAYS = (0, 10)
RULES = ((1, 1), (20, 2), (50, 2), (100, 3))
VOLUME_VARIANTS = ("gt_vol", "a_vol", "a_anchor", "pop")
SLICE_VARIANTS = ("gt_slice_tissue", "gt_slice")
TEACHER_SLICE_VARIANTS = ("a_avail",)
MARGIN = 0.3
SLICE_MARGIN = 0.5
SHIFT_POINTS = 15.0


# --------------------------------------------------------------- summaries ---

def presence(counts, min_pixels, min_slices):
    """counts [slices, 20] pixel counts -> bool[20]; background and canal are always allowed."""
    counts = np.atleast_2d(np.asarray(counts))
    present = (counts >= min_pixels).sum(0) >= min_slices
    present[list(ALWAYS)] = True
    return present


def summary(present):
    """Level set, top vertebra (1..9, 0 = none) and top disc (1..9 = class - 10, 0 = none)."""
    vertebrae = [c for c in VERTEBRAE if present[c]]
    discs = [c - 10 for c in DISCS if present[c]]
    return {"levels": [c for c in LEVELS if present[c]],
            "top_vertebra": max(vertebrae, default=0), "top_disc": max(discs, default=0)}


def compare(guess, truth):
    """Agreement of two summaries: exact set, top-level differences (guess - truth)."""
    return {"exact": guess["levels"] == truth["levels"],
            "top_vertebra_error": guess["top_vertebra"] - truth["top_vertebra"],
            "top_disc_error": guess["top_disc"] - truth["top_disc"],
            "extra": sorted(set(guess["levels"]) - set(truth["levels"])),
            "missing": sorted(set(truth["levels"]) - set(guess["levels"]))}


def label_counts(path, size):
    """Native and 224-grid (torch-nearest indices) class counts of one label PNG."""
    with Image.open(path) as image:
        label = np.array(image).astype(np.int64)
    if label.ndim != 2 or label.min() < 0 or label.max() > 19:
        raise ValueError(f"unexpected label PNG {path}")
    small = label[np.ix_(floor_index(label.shape[0], size), floor_index(label.shape[1], size))]
    return np.bincount(label.ravel(), minlength=20), np.bincount(small.ravel(), minlength=20)


def cache_counts(split_dir, names, manifest, tolerance=2):
    """Per-slice argmax counts of the frozen-A cache.

    The argmax is taken exactly as build_prediction_cache computed the manifest statistics
    (canonical_probabilities on CPU), and canal / foreground areas are checked against the
    manifest: more than ``tolerance`` pixels off means the wrong cache or a changed file."""
    import torch
    from levelkey.data.reference_cache import canonical_probabilities
    rows = []
    for name in names:
        value = np.load(Path(split_dir) / "probabilities" / f"{name}.npy", allow_pickle=False)
        if value.dtype != np.float16 or value.ndim != 3 or value.shape[0] != 20:
            raise ValueError(f"invalid cached probabilities: {name}")
        labels = canonical_probabilities(torch.from_numpy(value)).argmax(0)
        counts = np.bincount(labels.ravel().numpy(), minlength=20)
        stats = manifest["slices"][name]
        off = max(abs(int(counts[10]) - stats["canal_area"]), abs(int(counts[1:].sum()) - stats["foreground_area"]))
        if off > tolerance:
            raise ValueError(f"{name}: cache argmax differs from the manifest statistics by {off} pixels")
        rows.append(counts)
    return np.stack(rows)


def case_summaries(groups, png_root, split, cache_dir, size, rule, sweep=RULES):
    """Per case: GT (rule on 224 / any native voxel), A-vol, A-anchor and the threshold sweep."""
    manifest = ed.read_json(Path(cache_dir) / split / "manifest.json")
    cached = group_names(sorted(manifest["slices"]))
    out = {}
    for case, names in groups.items():
        if cached.get(case) != names:
            raise ValueError(f"{split} {case}: cache slice list differs from the PNG slices")
        a_counts = cache_counts(Path(cache_dir) / split, names, manifest)
        native, small = zip(*(label_counts(Path(png_root) / split / "label" / n, size) for n in names))
        native, small = np.stack(native), np.stack(small)
        anchor = select_reference([manifest["slices"][n] for n in names])
        gt_any = presence(native, 1, 1)
        per_slice = [summary(presence(row, rule[0], 1))["levels"] for row in a_counts]
        avail = [sorted(set(per_slice[anchor]).union(*(per_slice[j] for j in (i - 1, i + 1)
                                                         if 0 <= j < len(names))))
                 for i in range(len(names))]
        entry = {"slices": len(names), "names": list(names), "anchor": anchor,
                 "gt_classes": [int(c) for c in np.flatnonzero(native.sum(0)[1:]) + 1],
                 "gt_any": summary(gt_any), "gt": summary(presence(small, *rule)),
                 "a_avail": avail,
                 "a_vol": summary(presence(a_counts, *rule)),
                 "a_anchor": summary(presence(a_counts[anchor], rule[0], 1)),
                 "sweep": {}}
        for pixels, slices in sweep:
            gt = summary(presence(small, pixels, slices))
            entry["sweep"][f"{pixels}px/{slices}sl"] = {
                "a_vol": compare(summary(presence(a_counts, pixels, slices)), gt),
                "a_anchor": compare(summary(presence(a_counts[anchor], pixels, 1)), gt)}
        out[case] = entry
    return out


def accuracy_rows(entries):
    """Summary accuracy of A-vol and A-anchor vs GT (same rule) over a group of cases."""
    rows = {}
    for source in ("a_vol", "a_anchor"):
        result = [compare(e[source], e["gt"]) for e in entries]
        n = len(result)
        rows[source] = {
            "cases": n,
            "exact_percent": 100 * np.mean([r["exact"] for r in result]) if n else None,
            "top_vertebra_exact_percent": 100 * np.mean([r["top_vertebra_error"] == 0 for r in result]) if n else None,
            "top_disc_exact_percent": 100 * np.mean([r["top_disc_error"] == 0 for r in result]) if n else None,
            "top_too_high": int(sum(r["top_vertebra_error"] > 0 or r["top_disc_error"] > 0 for r in result)),
            "top_too_low": int(sum(r["top_vertebra_error"] < 0 or r["top_disc_error"] < 0 for r in result))}
    same = [e["a_vol"]["levels"] == e["a_anchor"]["levels"] for e in entries]
    rows["a_vol_equals_a_anchor_percent"] = 100 * float(np.mean(same)) if same else None
    return rows


def population_set(entries, fraction=0.5):
    """Levels present (any voxel) in >= fraction of the given (labelled) cases."""
    if not entries:
        raise ValueError("population prior needs labelled cases")
    present = np.zeros(20)
    for e in entries:
        present[e["gt_any"]["levels"]] += 1
    allowed = present >= fraction * len(entries)
    allowed[list(ALWAYS)] = True
    return allowed


def allowed_mask(levels):
    allowed = np.zeros(20, dtype=bool)
    allowed[list(ALWAYS)] = True
    allowed[list(levels)] = True
    return allowed


def derangements(cases, count, seed=0):
    """count permutations of the case list without fixed points (case -> donor case)."""
    out, rng, n = [], np.random.default_rng(seed), len(cases)
    if n < 2:
        return out
    while len(out) < count:
        order = rng.permutation(n)
        if np.all(order != np.arange(n)):
            out.append({cases[i]: cases[j] for i, j in enumerate(order)})
    return out


def slice_allowed(gt_slice, tissue_only):
    present = np.bincount(np.asarray(gt_slice).ravel(), minlength=20) > 0
    if tissue_only:
        families = np.unique(FAMILY[present])
        present = np.isin(FAMILY, families)
    present = present.copy()
    present[0] = True
    return present


# ------------------------------------------------------------------ model ---

def masked_argmax(maps, allowed):
    """Argmax over the allowed classes only (maps [C, ...] torch tensor, allowed bool[20])."""
    import torch
    if allowed.all():
        return maps.argmax(0)
    blocked = torch.as_tensor(~allowed, device=maps.device)
    return maps.masked_fill(blocked.view(-1, *([1] * (maps.ndim - 1))), float("-inf")).argmax(0)


def slice_maps(scores, logits, shape, upsample, linear):
    """Class maps the argmax is taken over, along score.py's path: native-grid probabilities after
    the linear-offset upsampling, or the network-grid scores for nearest."""
    if upsample == "offset_linear":
        probabilities = scores.float().softmax(0) if logits else scores
        return linear.interpolate(probabilities, shape)
    return scores


def slice_labels(maps, shape, allowed, upsample):
    """One slice's labels (native PNG layout) under a class mask."""
    from torch.nn import functional as F
    labels = masked_argmax(maps, allowed)
    if upsample != "offset_linear":
        labels = F.interpolate(labels.float()[None, None], size=shape, mode="nearest")[0, 0]
    return labels.cpu().numpy().astype(np.int64).T


def confusion(gt, prediction):
    return np.bincount(gt.ravel() * 20 + prediction.ravel(), minlength=400).reshape(20, 20)


def confusion_metrics(cm):
    """Main Dice (GT-present classes), union-present Dice, wrong level, FP / missed pairs."""
    gt, pred, hit = cm.sum(1), cm.sum(0), np.diag(cm)
    classes = np.arange(1, 20)
    denominator = gt + pred
    dice = np.divide(2 * hit, denominator, out=np.zeros(20), where=denominator > 0)
    present = classes[gt[classes] > 0]
    union = classes[denominator[classes] > 0]
    return {"dice": 100 * float(dice[present].mean()) if len(present) else None,
            "dice_union_present": 100 * float(dice[union].mean()) if len(union) else None,
            "wrong_level_percent": numbering_metrics(cm)["wrong_level_percent"],
            "fp_pairs": [int(c) for c in classes if gt[c] == 0 and pred[c] > 0],
            "missed_pairs": [int(c) for c in classes if gt[c] > 0 and pred[c] == 0]}


def check_base(case, cm, expected):
    for row in expected:
        c = row["class_id"]
        got = (int(cm[c].sum()), int(cm[:, c].sum()), int(cm[c, c]))
        want = (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"])
        if got != want:
            raise AssertionError(f"{case} class {c}: base counts {got} differ from score.py {want}")


def score_arm(run, checkpoint, network, upsample, device, volume_masks, shuffles, expected=None,
              slice_masks=None):
    """{case: {variant: confusion[20, 20]}} for one run; shuffle_k variants use donors' A-vol masks;
    slice_masks = {case: {"names": [...], variant: [bool[20] per slice]}} (teacher per-slice masks)."""
    import torch
    from levelkey.cli.score import _network_outputs
    from levelkey.evaluation.scoring import OffsetLinear
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import seed_everything
    model, cfg, _ = load_model(run / f"{checkpoint}.pt", device)
    network = network or cfg.primary_network
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split="valid")
    indices = {name: index for index, name in enumerate(dataset.names)}
    labels_root = Path(cfg.root_path) / "valid" / "label"
    linear, out = OffsetLinear(), {}
    model.eval()
    with torch.inference_mode():
        for record in records:
            case = record["case"]
            masks = {"base": np.ones(20, dtype=bool), **volume_masks[case]}
            for k, donors in enumerate(shuffles):
                masks[f"shuffle_{k}"] = volume_masks[donors[case]]["a_vol"]
            teacher = (slice_masks or {}).get(case, {})
            if teacher and teacher["names"] != list(record["slice_names"]):
                raise ValueError(f"{case}: cache slice order differs from the evaluation slices")
            teacher_variants = [v for v in teacher if v != "names"]
            cms = {name: np.zeros((20, 20), dtype=np.int64)
                   for name in (*masks, *teacher_variants, *SLICE_VARIANTS)}
            count = 0
            for scores, shape, logits in _network_outputs(model, dataset, indices, record, device, network,
                                                          cfg.eval_batch_size):
                with Image.open(labels_root / record["slice_names"][count]) as image:
                    gt = np.array(image).astype(np.int64)
                count += 1
                per_slice = {"gt_slice_tissue": slice_allowed(gt, True), "gt_slice": slice_allowed(gt, False),
                             **{v: teacher[v][count - 1] for v in teacher_variants}}
                maps = slice_maps(scores, logits, shape, upsample, linear)
                for name, allowed in {**masks, **per_slice}.items():
                    prediction = slice_labels(maps, shape, allowed, upsample)
                    if prediction.shape != gt.shape:
                        raise ValueError(f"{case}: prediction {prediction.shape} vs label {gt.shape}")
                    cms[name] += confusion(gt, prediction)
            if count != len(record["slice_names"]):
                raise ValueError(f"{case}: {count} slices scored, {len(record['slice_names'])} expected")
            if expected is not None:
                check_base(case, cms["base"], expected[case]["classes"])
            out[case] = cms
            print(f"{run.name} {case}", flush=True)
    del model
    return out, network


# ----------------------------------------------------------------- report ---

def paired(per_case, first, second, metric="dice"):
    cases = sorted(per_case)
    diff = np.array([per_case[c][second][metric] - per_case[c][first][metric] for c in cases])
    low, high = bootstrap(diff)
    return {"delta": float(diff.mean()), "ci": [low, high],
            "better": int((diff > 1e-9).sum()), "worse": int((diff < -1e-9).sum())}


def shuffle_mean(per_case, k_count):
    """Per case, the mean metrics over the shuffle variants (as one pseudo-variant)."""
    for entry in per_case.values():
        rows = [entry[f"shuffle_{k}"] for k in range(k_count)]
        entry["shuffle"] = {m: float(np.mean([r[m] for r in rows]))
                            for m in ("dice", "dice_union_present", "wrong_level_percent")}
        entry["shuffle"].update(fp_pairs=[], missed_pairs=[])


def gate(delta, margin=MARGIN):
    return delta["delta"] >= margin and delta["ci"][0] > 0


def fmt(value, digits=2):
    return "–" if value is None else f"{value:.{digits}f}"


def summary_lines(groups, rule):
    lines = [f"## Summary accuracy (rule: >= {rule[0]} px on >= {rule[1]} slices, 224 grid)", "",
             "GT = the same rule on the labels pushed to the 224 grid. top too high/low = cases whose top "
             "vertebra or top disc is above/below the GT one.", "",
             "| group | source | cases | exact set % | top vertebra % | top disc % | top too high | top too low |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group, rows in groups.items():
        for source in ("a_vol", "a_anchor"):
            r = rows[source]
            lines.append(f"| {group} | {source} | {r['cases']} | {fmt(r['exact_percent'], 1)} | "
                         f"{fmt(r['top_vertebra_exact_percent'], 1)} | {fmt(r['top_disc_exact_percent'], 1)} | "
                         f"{r['top_too_high']} | {r['top_too_low']} |")
    lines += ["", "A-vol level set == A-anchor level set: "
              + ", ".join(f"{g} {fmt(r['a_vol_equals_a_anchor_percent'], 1)}%" for g, r in groups.items()), ""]
    return lines


def sweep_lines(valid):
    keys = list(next(iter(valid.values()))["sweep"])
    lines = ["## Threshold sweep on valid (reported, never selected)", "",
             "| rule | A-vol exact % | A-anchor exact % | A-vol top vertebra % | A-anchor top vertebra % |",
             "|---|---:|---:|---:|---:|"]
    for key in keys:
        rows = {s: [e["sweep"][key][s] for e in valid.values()] for s in ("a_vol", "a_anchor")}
        lines.append(f"| {key} | " + " | ".join(
            fmt(100 * np.mean([r["exact"] for r in rows[s]]), 1) for s in ("a_vol", "a_anchor")) + " | "
            + " | ".join(fmt(100 * np.mean([r["top_vertebra_error"] == 0 for r in rows[s]]), 1)
                         for s in ("a_vol", "a_anchor")) + " |")
    return lines + [""]


def differing_lines(valid):
    lines = ["## Valid cases where A-vol and A-anchor differ", "",
             "| case | GT levels (rule) | A-vol extra / missing vs GT | A-anchor extra / missing vs GT |",
             "|---|---|---|---|"]
    rows = 0
    for case, e in valid.items():
        if e["a_vol"]["levels"] == e["a_anchor"]["levels"]:
            continue
        rows += 1
        cv, ca = compare(e["a_vol"], e["gt"]), compare(e["a_anchor"], e["gt"])
        lines.append(f"| {case} | {names(e['gt']['levels'])} | +{names(cv['extra'])} / -{names(cv['missing'])} | "
                     f"+{names(ca['extra'])} / -{names(ca['missing'])} |")
    if not rows:
        lines.append("| (none) | | | |")
    return lines + [""]


def names(classes):
    return "{" + ", ".join(CLASS_NAMES[c].replace(" vertebra", "").replace(" disc", "") for c in classes) + "}"


def arm_lines(arm, per_case, k_count):
    variants = ("base", *VOLUME_VARIANTS, *TEACHER_SLICE_VARIANTS, "shuffle", *SLICE_VARIANTS)
    lines = [f"## {arm}: masked argmax under each summary", "",
             "Δ = variant - base, case-paired, 95% bootstrap CI over cases. shuffle = mean of "
             f"{k_count} derangements of the A-vol summaries.", "",
             "| variant | Dice | Δ Dice [95% CI] | union Dice | Δ union [95% CI] | wrong level % | FP pairs | missed pairs |",
             "|---|---:|---|---:|---|---:|---:|---:|"]
    cases = sorted(per_case)
    for v in variants:
        if v == "shuffle" and not k_count:
            continue
        mean = {m: np.mean([per_case[c][v][m] for c in cases]) for m in ("dice", "dice_union_present")}
        wrong = np.mean([per_case[c][v]["wrong_level_percent"] or 0 for c in cases])
        if v == "base":
            d = u = "–"
        else:
            dd, du = paired(per_case, "base", v), paired(per_case, "base", v, "dice_union_present")
            d = f"{dd['delta']:+.2f} [{dd['ci'][0]:+.2f}, {dd['ci'][1]:+.2f}]"
            u = f"{du['delta']:+.2f} [{du['ci'][0]:+.2f}, {du['ci'][1]:+.2f}]"
        fp = "–" if v == "shuffle" else sum(len(per_case[c][v]["fp_pairs"]) for c in cases)
        missed = "–" if v == "shuffle" else sum(len(per_case[c][v]["missed_pairs"]) for c in cases)
        lines.append(f"| {v} | {mean['dice']:.2f} | {d} | {mean['dice_union_present']:.2f} | {u} | "
                     f"{wrong:.2f} | {fp} | {missed} |")
    return lines + [""]


def pair_lines(arm, per_case, valid):
    lines = [f"## {arm}: presence errors of base and what each summary says", "",
             "FP pair = class predicted but absent from GT; missed pair = GT class not predicted. "
             "'allows' = the class is in that summary's level set.", "",
             "| case | class | kind | in GT | A-vol allows | A-anchor allows | fixed by gt_vol | fixed by a_vol |",
             "|---|---|---|---|---|---|---|---|"]
    rows = 0
    for case in sorted(per_case):
        base, e = per_case[case]["base"], valid[case]
        for kind, classes in (("FP", base["fp_pairs"]), ("missed", base["missed_pairs"])):
            for c in classes:
                rows += 1
                fixed = {v: c not in per_case[case][v]["fp_pairs" if kind == "FP" else "missed_pairs"]
                         for v in ("gt_vol", "a_vol")}
                allows = {s: c in ALWAYS or c in e[s]["levels"] for s in ("a_vol", "a_anchor")}
                lines.append(f"| {case} | {CLASS_NAMES[c]} | {kind} | {c in e['gt_classes']} | "
                             f"{allows['a_vol']} | {allows['a_anchor']} | "
                             f"{fixed['gt_vol']} | {fixed['a_vol']} |")
    if not rows:
        lines.append("| (none) | | | | | | | |")
    return lines + [""]


def changed_lines(arm, per_case):
    variants = ("gt_vol", "a_vol", "a_anchor", "a_avail", "pop")
    lines = [f"## {arm}: cases whose main Dice moves under a teacher or GT level set", "",
             "| case | base | " + " | ".join(variants) + " |", "|---|---:|" + "---:|" * len(variants)]
    rows = 0
    for case in sorted(per_case):
        base = per_case[case]["base"]["dice"]
        values = [per_case[case][v]["dice"] for v in variants]
        if all(abs(v - base) < 0.005 for v in values):
            continue
        rows += 1
        lines.append(f"| {case} | {base:.2f} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    if not rows:
        lines.append("| (none) | | " + " | " * len(variants))
    return lines + [""]


def shift_confusion(cm, d):
    """Relabel predicted vertebra / disc level k -> k - d (columns), within 1..9 of each tissue."""
    out = np.zeros_like(cm)
    for column in range(20):
        target = column
        for first in (1, 11):
            if first <= column <= first + 8 and first <= column - d <= first + 8:
                target = column - d
        out[:, target] += cm[:, column]
    return out


def shift_oracle(cm, shifts=(-2, -1, 0, 1, 2)):
    """Best global level offset d* of one case and the main Dice / wrong level it would give."""
    rows = {d: confusion_metrics(shift_confusion(cm, d)) for d in shifts}
    best = max(shifts, key=lambda d: (rows[d]["dice"], -abs(d)))
    return {"d": int(best), "dice": rows[0]["dice"], "dice_best": rows[best]["dice"],
            "gain": rows[best]["dice"] - rows[0]["dice"],
            "wrong_level": rows[0]["wrong_level_percent"], "wrong_level_best": rows[best]["wrong_level_percent"]}


def shift_section(base_cms, primary, min_gain=1.0):
    """Shift oracle per case and arm, the S-a ceiling and the S-b split by A's own offset."""
    per_arm = {arm: {case: shift_oracle(cm) for case, cm in cms.items()} for arm, cms in base_cms.items()}
    rows = per_arm[primary]
    shifted = sorted(c for c, r in rows.items() if r["d"] != 0 and r["gain"] >= min_gain)
    raw = np.array([r["gain"] for r in rows.values()])
    gains = np.array([r["gain"] if c in shifted else 0.0 for c, r in rows.items()])
    low, high = bootstrap(gains) if len(gains) else (0.0, 0.0)
    teacher = per_arm.get("A")
    split = {"same": [], "a_correct": [], "other": [], "unknown": []}
    for case in shifted:
        if teacher is None or case not in teacher:
            split["unknown"].append(case)
        elif teacher[case]["d"] == rows[case]["d"]:
            split["same"].append(case)
        elif teacher[case]["d"] == 0:
            split["a_correct"].append(case)
        else:
            split["other"].append(case)
    points = {k: float(sum(rows[c]["gain"] for c in v) / max(len(rows), 1)) for k, v in split.items()}
    return {"per_arm": per_arm, "ceiling": float(gains.mean()) if len(gains) else 0.0, "ci": [low, high],
            "ceiling_all_cases": float(raw.mean()) if len(raw) else 0.0, "min_gain": min_gain,
            "pass": bool(len(gains) and gains.mean() >= MARGIN), "shifted_cases": shifted,
            "teacher_split": split, "teacher_split_points": points}


def shift_lines(shift, primary):
    lines = ["## Whole-column shift (oracle offset per case)", "",
             f"S-a ceiling on {primary}: {shift['ceiling']:+.2f} main Dice [{shift['ci'][0]:+.2f}, "
             f"{shift['ci'][1]:+.2f}] -> {'pass' if shift['pass'] else 'fail'} (pre-set >= +{MARGIN}; only cases "
             f"with d* != 0 and gain >= {shift['min_gain']:g} point). Best offset on every case, noise included: "
             f"{shift['ceiling_all_cases']:+.2f}.", ""]
    arms = list(shift["per_arm"])
    lines += ["| case | " + " | ".join(f"{a} d* | {a} gain | {a} wrong % (d*)" for a in arms) + " |",
              "|---|" + "---:|---:|---|" * len(arms)]
    for case in sorted(shift["per_arm"][primary]):
        cells = []
        for a in arms:
            r = shift["per_arm"][a].get(case)
            cells.append("– | – | –" if r is None else
                         f"{r['d']:+d} | {r['gain']:.2f} | {fmt(r['wrong_level'])} -> {fmt(r['wrong_level_best'])}")
        if any(shift["per_arm"][a].get(case, {}).get("d", 0) != 0 for a in arms):
            lines.append(f"| {case} | " + " | ".join(cells) + " |")
    s, pts = shift["teacher_split"], shift["teacher_split_points"]
    lines += ["", "Rows: cases where any arm has d* != 0. d* > 0: predicted levels sit d* levels too cranial.", "",
              f"S-b, {primary} cases with d* != 0 and gain >= 1 point ({len(shift['shifted_cases'])}):", "",
              f"- A has the same d* (no A-derived reference can fix): {', '.join(s['same']) or 'none'} "
              f"({pts['same']:.2f} main-Dice points of the ceiling)",
              f"- A has d* = 0 (reference already in LevelKey's inputs, unused): {', '.join(s['a_correct']) or 'none'} "
              f"({pts['a_correct']:.2f} points)",
              f"- A shifted differently: {', '.join(s['other']) or 'none'} ({pts['other']:.2f} points)"]
    if s["unknown"]:
        lines.append(f"- A not scored: {', '.join(s['unknown'])} (add --arms A)")
    return lines + [""]


def gate_results(per_case, accuracy, k_count):
    g = {"G-a ceiling (gt_vol - base)": paired(per_case, "base", "gt_vol"),
         "G-b teacher (a_vol - base)": paired(per_case, "base", "a_vol"),
         "G-c redundancy (a_vol - a_avail)": paired(per_case, "a_avail", "a_vol"),
         "G-d case info (a_vol - pop)": paired(per_case, "pop", "a_vol")}
    if k_count:
        g["G-d case info (a_vol - shuffle)"] = paired(per_case, "shuffle", "a_vol")
    out = {name: {**d, "pass": gate(d)} for name, d in g.items()}
    for v in SLICE_VARIANTS:
        d = paired(per_case, "base", v)
        out[f"slice bound ({v} - base)"] = {**d, "pass": gate(d, SLICE_MARGIN)}
    lab, unl = accuracy.get("train labelled"), accuracy.get("train unlabelled")
    if lab and unl and lab["a_vol"]["cases"] and unl["a_vol"]["cases"]:
        gap = lab["a_vol"]["exact_percent"] - unl["a_vol"]["exact_percent"]
        out["G-e train shift (labelled - unlabelled exact %)"] = {"delta": gap, "flag": gap >= SHIFT_POINTS}
    return out


def gate_lines(gates):
    lines = ["## Gates (pre-set, see the module docstring)", "",
             "| gate | Δ | 95% CI | better / worse cases | result |", "|---|---:|---|---|---|"]
    for name, d in gates.items():
        if "ci" in d:
            lines.append(f"| {name} | {d['delta']:+.2f} | [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] | "
                         f"{d['better']} / {d['worse']} | {'pass' if d['pass'] else 'fail'} |")
        else:
            lines.append(f"| {name} | {d['delta']:+.1f} pts | – | – | "
                         f"{'flag: labelled text is GT in disguise' if d['flag'] else 'ok'} |")
    core = [d["pass"] for n, d in gates.items() if n.startswith(("G-a", "G-c", "G-d"))]
    verdict = ("train a text module (G-a, G-c, G-d pass); it must beat a_vol post-processing"
               if core and all(core) else "do not train a teacher-summary text module")
    return lines + ["", f"Verdict: {verdict}.", ""]


# ------------------------------------------------------------------- main ---

def run(args):
    study = args.study.resolve()
    root = study / "evaluation" / (f"{args.checkpoint}_valid"
                                   + ("" if args.upsample == "nearest" else f"_{args.upsample}"))
    evaluation = root / f"pct{args.budget}"
    primary = args.primary
    arms = list(dict.fromkeys([primary, *(args.arms or [])]))
    run_dir = study / f"pct{args.budget}" / primary
    config = ed.read_json(run_dir / "config.json")
    split = ed.read_json(run_dir / "split.json")
    png_root, size = Path(config["root_path"]), int(config["image_size"])
    cache = ed.find_cache(study, args.budget, arms, args.cache)
    rule = (args.min_pixels, args.min_slices)

    valid = case_summaries(ed.native_slices(png_root, "valid"), png_root, "valid", cache, size, rule)
    print(f"valid summaries: {len(valid)} cases", flush=True)
    train_groups = ed.native_slices(png_root, "train")
    labelled_cases = set(split["labeled_cases"]) - set(split.get("labeled_unlabeled_shared_cases", []))
    unlabelled_cases = set(split["unlabeled_cases"]) - set(split.get("labeled_unlabeled_shared_cases", []))
    wanted = labelled_cases if args.no_train else labelled_cases | unlabelled_cases
    train = case_summaries({c: n for c, n in train_groups.items() if c in wanted}, png_root, "train", cache,
                           size, rule, sweep=())
    print(f"train summaries: {len(train)} cases", flush=True)
    accuracy = {"valid": accuracy_rows(list(valid.values())),
                "train labelled": accuracy_rows([train[c] for c in sorted(labelled_cases)])}
    if not args.no_train:
        accuracy["train unlabelled"] = accuracy_rows([train[c] for c in sorted(unlabelled_cases)])
    pop = population_set([train[c] for c in sorted(labelled_cases)])

    lines = [f"# Teacher-summary gates (pct{args.budget}, {args.checkpoint}.pt, upsample = {args.upsample})", "",
             f"cache: {cache}", f"population prior (levels in >= 50% of {len(labelled_cases)} labelled cases): "
             + names([c for c in LEVELS if pop[c]]), ""]
    lines += summary_lines(accuracy, rule) + sweep_lines(valid) + differing_lines(valid)
    result = {"rule": rule, "cache": str(cache), "accuracy": accuracy, "population": np.flatnonzero(pop).tolist(),
              "valid": valid, "train": train, "arms": {}}

    if not args.summary_only:
        from levelkey.utils import resolve_device
        device = resolve_device(args.device)
        masks = {case: {"gt_vol": allowed_mask(e["gt_any"]["levels"]), "a_vol": allowed_mask(e["a_vol"]["levels"]),
                        "a_anchor": allowed_mask(e["a_anchor"]["levels"]), "pop": pop}
                 for case, e in valid.items()}
        slice_masks = {case: {"names": e["names"], "a_avail": [allowed_mask(levels) for levels in e["a_avail"]]}
                       for case, e in valid.items()}
        shuffles = derangements(sorted(valid), args.shuffles)
        base_cms = {}
        for arm in arms:
            scored = evaluation / arm / "results.json"
            expected = {c["case"]: c for c in ed.read_json(scored)["cases"]} if scored.exists() else None
            if expected is None:
                print(f"WARNING {scored} missing: base not cross-checked against score.py", flush=True)
            cms, network = score_arm(study / f"pct{args.budget}" / arm, args.checkpoint, args.network,
                                     args.upsample, device, masks, shuffles, expected, slice_masks)
            per_case = {case: {v: confusion_metrics(cm) for v, cm in by_variant.items()}
                        for case, by_variant in cms.items()}
            shuffle_mean(per_case, len(shuffles))
            base_cms[arm] = {case: by_variant["base"] for case, by_variant in cms.items()}
            result["arms"][arm] = {"network": network, "checked_against_score": expected is not None,
                                   "per_case": per_case}
            lines += (arm_lines(arm, per_case, len(shuffles)) + changed_lines(arm, per_case)
                      + pair_lines(arm, per_case, valid))
        gates = gate_results(result["arms"][primary]["per_case"], accuracy, len(shuffles))
        result["gates"] = gates
        shift = shift_section(base_cms, primary)
        result["shift"] = shift
        lines += gate_lines(gates) + shift_lines(shift, primary)
    return evaluation, lines, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--primary", default="JOINT-pos-TA", help="arm the gates are read on")
    parser.add_argument("--arms", nargs="*", default=["A"], help="extra arms scored the same way")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--network", choices=("teacher1", "student1"))
    parser.add_argument("--upsample", choices=("nearest", "offset_linear"), default="offset_linear")
    parser.add_argument("--min-pixels", type=int, default=20, help="pre-set: pixels per slice on the 224 grid")
    parser.add_argument("--min-slices", type=int, default=2, help="pre-set: slices a level must appear on")
    parser.add_argument("--shuffles", type=int, default=10)
    parser.add_argument("--cache", help="frozen-A cache dir (default: an arm's reference_cache, else pctXX/cache)")
    parser.add_argument("--summary-only", action="store_true", help="skip checkpoints (CPU, cache + labels only)")
    parser.add_argument("--no-train", action="store_true",
                        help="skip the unlabelled train cache (about 3k slices); labelled cases are still read")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    evaluation, lines, result = run(args)
    evaluation.mkdir(parents=True, exist_ok=True)
    stem = "teacher_summary_only" if args.summary_only else "teacher_summary_gates"
    text = "\n".join(lines) + "\n"
    (evaluation / f"{stem}.md").write_text(text)
    (evaluation / f"{stem}.json").write_text(json.dumps(result, default=_json_default))
    print(text)
    print(f"Written: {evaluation / f'{stem}.md'}")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    main()
