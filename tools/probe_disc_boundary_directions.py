"""Q21 zero-training probe: can frozen BiomedCLIP place the disc boundary along its normal?

Protocol: docs/disc_boundary_directions_plan_20261217.md. Frozen towers, vector arithmetic and paired
statistics only; nothing is fitted (no projection, probe, temperature, threshold or weight). Never reads the
151 unlabelled cases' hidden labels, gradings, or the test split.

    STUDY=outputs/disc_alignment_pct10_s42_20261215
    OUT=outputs/disc_boundary_directions_pct10_s42_20261217
    PROBE=tools/probe_disc_boundary_directions.py
    "$PYTHON" "$PROBE" text    --hub "$HUB" --out "$OUT"
    "$PYTHON" "$PROBE" gt      --study "$STUDY" --spider "$SPIDER_DIR" --hub "$HUB" --out "$OUT" --device cuda:0
    "$PYTHON" "$PROBE" predict --study "$STUDY" --spider "$SPIDER_DIR" --hub "$HUB" --out "$OUT" --device cuda:0
    "$PYTHON" "$PROBE" score   --study "$STUDY" --spider "$SPIDER_DIR" --out "$OUT"

text     Z0. Encodes the fixed sentences and writes prompts.json, text.npz, protocol.json (directions T0-T3,
         tissue-name control, norms, cosines, cross-template cosine matrices).
gt       Z1. The 17 labelled training cases of <study>/pct<budget>/<arm>/split.json. Anchors on the GT
         disc/background interface; GT defines the anchors and normals; the score functions see only T2
         patches and the fixed text. Writes anchors/z1, embeddings/z1, z1_scores.
predict  Z2, before any valid GT is opened. Anchors from the saved raw V7 B prediction and T2 only. Every
         method's five candidate scores and its chosen shift are saved and hashed (valid_predictions/,
         prediction_hashes.json). This command never opens a label file.
score    Verifies the locked predictions, then opens the valid GT (the only command that does), checks the
         B confusion matrices against score.py's results.json, and writes per_case.csv, paired.csv,
         coverage.csv, report.md, summary.json.

Geometry: verified_geometry / sagittal_plan of the geometry manifest; image, mask and prediction are
canonicalised to [slice, AP, SI]; each slice is handled as [SI, AP] with spacing [s_SI, s_AP]; every
coordinate, smoothing width, shift and distance is in in-plane millimetres on the native grid.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.data.geometry import canonicalize, sagittal_plan  # noqa: E402
from levelkey.utils import file_hash, read_json, write_json  # noqa: E402

# ------------------------------------------------------------------ protocol ---
CLIP = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
CLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BERT_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
TIMM_MODEL = "vit_base_patch16_224"

SEED = 42
SHIFTS = (-2, -1, 0, 1, 2)                   # candidate boundary shifts s (mm); negative = shrink
OFFSETS = (-3, -2, -1, 0, 1, 2, 3)          # the seven patch centres relative to the anchor (mm)
HALF = 1.0                                   # h: patch centres at q(s) -/+ h n
FOVS = (12.0, 6.0, 24.0)                     # first = primary field of view (mm)
PRIMARY_FOV = 12.0
PATCH = 224
MAX_ANCHORS = 256
SIGMA_NORMAL = 0.75                          # mm, smoothing of the signed distance before the gradient
SIGMA_INTENSITY = 0.5                        # mm, smoothing of the T2 gradient control
CHECK_MM = 1.0                               # source label checks at p -/+ 1 mm n
JUNCTION_MM = 3.0                            # multi-junction flag window along the normal
TIE = 1e-7
DEGENERATE = 1e-6
RANDOM_DIRECTIONS = 999
BOOTSTRAP = 10000
TRUNCATE_MM = 3.0
MATCH_MM = 2.0                               # Z2: GT crossing searched in [-2, +2] mm
MERGE_MM = 1e-5
GROUP_MM = 0.5                               # shrink / keep / expand cut of s*
DISCS = range(11, 20)
BLOCKING = range(1, 11)                      # vertebrae 1-9, canal 10

SIDES = ("inside", "outside")
TISSUES = {"medical": "intervertebral disc", "generic": "object"}
TEMPLATES = {
    "main": "The center of this sagittal T2 MRI patch lies just {side} the {tissue} margin.",
    "para1": "On sagittal T2 MRI, the center of the image is just {side} the boundary of the {tissue}.",
    "para2": "A sagittal T2 MRI patch centered immediately {side} the outline of the {tissue}.",
}
TISSUE_NAME = ("A sagittal T2 MRI patch of intervertebral disc tissue.",
               "A sagittal T2 MRI patch of tissue adjacent to the intervertebral disc.")

# Methods scored on every template; the main template additionally has the controls below.
TEMPLATE_METHODS = ("single_T0", "indep_T0", "T1", "T2", "T3", "indep_generic", "raw_T1")
MAIN_ONLY = ("tissue", "reverse_T1", "visual", "gradient")
MEAN_METHODS = ("T1", "T2", "T3")
POLICIES = {"stay": 0, "shrink": -1, "expand": 1}
# (method, reference) pairs of the pre-set decision, all T1 minus control.
CONTROLS = ("indep_T0", "T2", "visual", "gradient", "shrink", "stay", "expand", "single_T0", "raw_T1", "T3",
            "tissue", "indep_generic", "reverse_T1")


def protocol_constants():
    return dict(seed=SEED, shifts_mm=list(SHIFTS), centre_offsets_mm=list(OFFSETS), h_mm=HALF, fovs_mm=list(FOVS),
                primary_fov_mm=PRIMARY_FOV, patch_px=PATCH, max_anchors_per_case=MAX_ANCHORS,
                sigma_normal_mm=SIGMA_NORMAL, sigma_intensity_mm=SIGMA_INTENSITY, check_mm=CHECK_MM,
                junction_window_mm=JUNCTION_MM, tie_tolerance=TIE, degenerate_norm=DEGENERATE,
                random_directions=RANDOM_DIRECTIONS, bootstrap_draws=BOOTSTRAP, truncate_mm=TRUNCATE_MM,
                match_window_mm=MATCH_MM, merge_mm=MERGE_MM, group_cut_mm=GROUP_MM, disc_labels=[11, 19],
                templates=TEMPLATES, tissues=TISSUES, tissue_name_prompts=list(TISSUE_NAME),
                primary=dict(fov_mm=PRIMARY_FOV, template="main", h_mm=HALF, method="T1"),
                intensity="slice percentile 1/99 clip -> [0,1]; RGB copy; open_clip preprocess mean/std",
                sampling="bilinear at pixel centres, axis-aligned [SI rows (cranial up), AP columns (anterior "
                         "left)], no rotation, no centre mark")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def unit(x, eps=DEGENERATE):
    x = np.asarray(x, dtype=np.float64)
    norm = float(np.linalg.norm(x))
    return (x / norm, norm) if norm >= eps else (np.full_like(x, np.nan), norm)


def win(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.abs(x) <= TIE, 0.5, (x > 0).astype(np.float64))


# ------------------------------------------------------------------- towers ---

def snapshot(hub, name):
    root = Path(hub) / ("models--" + name.replace("/", "--"))
    return root / "snapshots" / (root / "refs/main").read_text().strip()


def check_revisions(hub, any_revision):
    found = dict(clip=snapshot(hub, CLIP).name, tokenizer=snapshot(hub, BERT).name)
    if not any_revision and (found["clip"] != CLIP_REVISION or found["tokenizer"] != BERT_REVISION):
        raise ValueError(f"Hub revisions {found} differ from the plan ({CLIP_REVISION}, {BERT_REVISION}); "
                         "pass --any-revision only for a synthetic check")
    return found


class ImageTower:
    """BiomedCLIP visual tower without open_clip: timm trunk (CLS after the final norm) + bias-free 768->512."""

    def __init__(self, hub, device):
        import timm
        import torch
        clip = snapshot(hub, CLIP)
        config = read_json(clip / "open_clip_config.json")
        vision = config["model_cfg"]["vision_cfg"]
        if vision.get("timm_pool", "") not in ("", "token") or vision.get("timm_proj", "linear") != "linear":
            raise ValueError(f"Unsupported BiomedCLIP vision config {vision}")
        if int(vision.get("image_size", PATCH)) != PATCH:
            raise ValueError("Vision tower input size is not 224")
        checkpoint = clip / "open_clip_pytorch_model.bin"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "visual.head.proj.bias" in state:
            raise ValueError("Unexpected projection bias")
        self.name = vision["timm_model_name"]
        trunk = timm.create_model(self.name, pretrained=False, num_classes=0, global_pool="token")
        weights = {k.removeprefix("visual.trunk."): v for k, v in state.items() if k.startswith("visual.trunk.")}
        trunk.load_state_dict(weights, strict=True)
        self.device = torch.device(device)
        self.trunk = trunk.eval().requires_grad_(False).to(self.device)
        self.proj = state["visual.head.proj.weight"].float().to(self.device)
        preprocess = config.get("preprocess_cfg", {})
        self.mean = torch.tensor(preprocess["mean"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(preprocess["std"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.info = dict(timm_model=self.name, timm_version=timm.__version__, torch_version=torch.__version__,
                         weights_sha256=file_hash(checkpoint), revision=clip.name, precision="fp32",
                         tf32=False, mean=preprocess["mean"], std=preprocess["std"],
                         output_dim=int(self.proj.shape[0]),
                         pooling="timm global_pool=token (CLS after final norm), visual.head.proj.weight, no bias")

    def __call__(self, gray):
        """gray [B,1,224,224] in [0,1] -> unit vectors [B,D] (float32, on CPU)."""
        from torch.nn import functional as F
        x = (gray.expand(-1, 3, -1, -1) - self.mean) / self.std
        features = self.trunk(x)
        return F.normalize(features.float() @ self.proj.T, dim=-1).cpu()


# ---------------------------------------------------------------------- Z0 ---

def sentences():
    rows = []
    for template, text in TEMPLATES.items():
        for group, tissue in TISSUES.items():
            for side in SIDES:
                rows.append(dict(template=template, group=group, side=side,
                                 text=text.format(side=side, tissue=tissue)))
    rows += [dict(template="tissue_name", group="medical", side=side, text=text)
             for side, text in zip(SIDES, TISSUE_NAME)]
    return rows


def text_directions(vectors, rows):
    """Directions from unit sentence vectors. Returns {name: vector} and the Z0 diagnostics."""
    def get(template, group, side):
        return next(v for v, r in zip(vectors, rows)
                    if r["template"] == template and r["group"] == group and r["side"] == side)

    out, diag = {}, {"templates": {}}
    for template in TEMPLATES:
        m_in, m_out = get(template, "medical", "inside"), get(template, "medical", "outside")
        g_in, g_out = get(template, "generic", "inside"), get(template, "generic", "outside")
        a, g = m_in - m_out, g_in - g_out
        d1, n1 = unit(a)
        d2, n2 = unit(g)
        r = a - (a @ d2) * d2 if np.isfinite(d2).all() else np.full_like(a, np.nan)
        d3, n3 = unit(r) if np.isfinite(r).all() else (np.full_like(a, np.nan), float("nan"))
        out.update({f"a@{template}": a, f"g@{template}": g, f"m_in@{template}": m_in, f"m_out@{template}": m_out,
                    f"d1@{template}": d1, f"d2@{template}": d2, f"d3@{template}": d3, f"r@{template}": r})
        diag["templates"][template] = dict(
            norms=dict(m_in=float(np.linalg.norm(m_in)), m_out=float(np.linalg.norm(m_out)),
                       g_in=float(np.linalg.norm(g_in)), g_out=float(np.linalg.norm(g_out))),
            cos_m_in_m_out=float(m_in @ m_out), cos_g_in_g_out=float(g_in @ g_out),
            norm_a=n1, norm_g=n2, norm_r=n3, d1_dot_d2=float(d1 @ d2),
            r_over_a=float(n3 / n1) if n1 > 0 else None, d3_dot_d2=float(d3 @ d2),
            usable=dict(T1=bool(n1 >= DEGENERATE), T2=bool(n2 >= DEGENERATE), T3=bool(n3 >= DEGENERATE)))
    t_in, t_out = get("tissue_name", "medical", "inside"), get("tissue_name", "medical", "outside")
    out["tissue"], norm_t = unit(t_in - t_out)
    out["t_diff"] = t_in - t_out
    diag["tissue_name"] = dict(norm=norm_t, cos=float(t_in @ t_out), dot_d1_main=float(out["tissue"] @ out["d1@main"]))
    for key in ("d1", "d2", "d3"):
        stack = np.stack([out[f"{key}@{t}"] for t in TEMPLATES])
        diag[f"cross_template_cos_{key}"] = np.round(stack @ stack.T, 6).tolist()
        mean, norm = unit(np.nansum(stack, 0)) if np.isfinite(stack).all() else (np.full(stack.shape[1], np.nan), 0.0)
        out[f"{key}@mean"] = mean
        diag[f"mean_{key}_norm_of_sum"] = norm
    diag["sign_flips_vs_main"] = {key: [t for t in TEMPLATES if float(out[f"{key}@{t}"] @ out[f"{key}@main"]) < 0]
                                  for key in ("d1", "d2", "d3")}
    return out, diag


def command_text(args):
    from tools.disc_prompts import encode_sentences
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    revisions = check_revisions(args.hub, args.any_revision)
    rows = sentences()
    vectors, info = encode_sentences(args.hub, [r["text"] for r in rows])
    vectors = vectors.double().numpy()
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Text vectors are not unit length")
    directions, diag = text_directions(vectors, rows)
    for t in TEMPLATES:
        d2, d3 = directions[f"d2@{t}"], directions[f"d3@{t}"]
        if np.isfinite(d3).all() and abs(float(d3 @ d2)) > 1e-6:
            raise AssertionError(f"T3 is not orthogonal to T2 ({t})")
    np.savez(out / "text.npz", vectors=vectors, **{k.replace("@", "__"): v for k, v in directions.items()})
    write_json(out / "prompts.json", dict(sentences=rows, text_tower=dict(info, **revisions), z0=diag))
    protocol = dict(constants=protocol_constants(), text_sha256=file_hash(out / "text.npz"),
                    logit_scale=info["logit_scale"], revisions=revisions,
                    software=dict(python=platform.python_version()))
    protocol["protocol_sha256"] = digest(protocol)
    write_json(out / "protocol.json", protocol)
    print(json.dumps(diag, indent=1))
    print(f"Written: {out / 'protocol.json'}")


def load_text(out):
    protocol = read_json(out / "protocol.json")
    if file_hash(out / "text.npz") != protocol["text_sha256"]:
        raise ValueError("text.npz changed after protocol.json was written")
    if protocol["constants"] != json.loads(json.dumps(protocol_constants())):
        raise ValueError("Protocol constants of this script differ from protocol.json; use a new --out")
    with np.load(out / "text.npz") as data:
        text = {k.replace("__", "@"): data[k].astype(np.float64) for k in data.files}
    return protocol, text


# ----------------------------------------------------------- study inputs ---

def plane_spacing(plan):
    spacing = plan["canonical_spacing_mm"]
    return float(spacing[2]), float(spacing[1])


def planes(volume):
    """canonical [slice, AP, SI] -> per-slice [SI, AP]."""
    return np.ascontiguousarray(np.transpose(volume, (0, 2, 1)))


def study_inputs(args):
    """Run, base evaluation, split checks, manifest. Reads no image or label voxels."""
    study, spider = args.study, args.spider
    run = study / f"pct{args.budget}" / args.arm
    base = study / "evaluation" / "last_valid_offset_linear" / f"pct{args.budget}" / args.arm
    split, config = read_json(run / "split.json"), read_json(run / "config.json")
    inventory = read_json(spider / "splits" / f"pct{args.budget}.json")
    for key in ("labeled_cases", "labeled_files", "validation_cases"):
        if sorted(split[key]) != sorted(inventory[key]):
            raise ValueError(f"split.json {key} differs from splits/pct{args.budget}.json")
    if not split["case_disjoint_labeled_unlabeled"]:
        raise ValueError("Labelled and unlabelled cases overlap")
    if Path(split["root_path"]).resolve() != (spider / "slice_png_order").resolve():
        raise ValueError(f"Run data root {split['root_path']} is not {spider / 'slice_png_order'}")
    manifest_path = Path(args.geometry_manifest or spider / "spider_image_geometry_manifest.json")
    manifest = read_json(manifest_path)
    if config.get("context_geometry_manifest") and Path(config["context_geometry_manifest"]).resolve() != manifest_path.resolve():
        other = read_json(config["context_geometry_manifest"])
        if digest(other["records"]) != digest(manifest["records"]):
            raise ValueError("Run geometry manifest differs from the one given")
    records = {(r["split"], r["case"]): r for r in manifest["records"]}
    labelled, valid = sorted(split["labeled_cases"]), sorted(split["validation_cases"])
    patients = {r["patient_id"] for (s, c), r in records.items()
                if (s == "train" and c in labelled) or (s == "valid" and c in valid)}
    if len(patients) != len(labelled) + len(valid):
        raise ValueError("Labelled training and valid cases share patients")
    from levelkey.data.volume import parse_name
    files = {}
    for name in split["labeled_files"]:
        case, index, count = parse_name(name)
        files.setdefault(case, set()).add((index, count))
    for case in labelled:
        count = records[("train", case)]["sagittal_plan"]["canonical_shape"][0]
        if files.get(case) != {(i, count) for i in range(count)}:
            raise ValueError(f"{case}: not every slice is labelled")
    return dict(run=run, base=base, split=split, manifest=manifest, manifest_path=manifest_path,
                records=records, labelled=labelled, valid=valid, mha=spider / "mha",
                labelled_slices=sum(len(v) for v in files.values()))


def check_base(inputs, expected_step=17200):
    """score.py results of the raw B arm: last.pt, teacher1, V7, valid, same cases, prediction hashes."""
    run, base = inputs["run"], inputs["base"]
    result = read_json(base / "results.json")
    expected = dict(checkpoint_kind="last", network="teacher1", upsample="offset_linear", split="valid")
    wrong = {k: result.get(k) for k, v in expected.items() if result.get(k) != v}
    if wrong:
        raise ValueError(f"{base}/results.json is not the raw B V7 valid score: {wrong}")
    if result["checkpoint_sha256"] != file_hash(run / "last.pt"):
        raise ValueError("results.json does not score this run's last.pt")
    if sorted(c["case"] for c in result["cases"]) != inputs["valid"]:
        raise ValueError("results.json cases differ from split.json validation_cases")
    status = read_json(run / "result.json")
    if status.get("status") != "completed" or status.get("step") != result.get("step"):
        raise ValueError("Run not completed at the scored step")
    if expected_step and result.get("step") != expected_step:
        raise ValueError(f"results.json scores step {result.get('step')}, expected {expected_step}")
    for case in result["cases"]:
        path = base / "predictions" / f"{case['case']}.mha"
        if file_hash(path) != case.get("prediction_sha256"):
            raise ValueError(f"{path}: prediction hash differs from results.json")
    return result


def read_canonical(path, record, kind, check_hash=False, max_label=19):
    import SimpleITK as sitk
    image = sitk.ReadImage(str(path))
    geometry = record["verified_geometry"]
    if list(image.GetSize()) != geometry["size_xyz"]:
        raise ValueError(f"{path}: size differs from the verified geometry")
    if kind == "prediction" and any(not np.allclose(a, b, atol=1e-5, rtol=0) for a, b in (
            (image.GetSpacing(), geometry["spacing_xyz_mm"]), (image.GetOrigin(), geometry["origin_xyz"]),
            (image.GetDirection(), geometry["direction"]))):
        raise ValueError(f"{path}: prediction geometry differs from the verified geometry")
    array = sitk.GetArrayFromImage(image)
    if check_hash and hashlib.sha256(array.tobytes()).hexdigest() != record["converted_image_array_sha256"]:
        raise ValueError(f"{path}: voxel hash differs from the geometry manifest")
    if kind != "image" and (array.min() < 0 or array.max() > max_label):
        raise ValueError(f"{path}: labels outside 0..{max_label}")
    plan = sagittal_plan(geometry)
    stored = record.get("sagittal_plan")
    if stored and json.loads(json.dumps(plan)) != stored:
        raise ValueError(f"{path}: stored sagittal_plan differs from the recomputed one")
    return canonicalize(array, plan), plan


# ---------------------------------------------------------------- anchors ---

def normalise01(plane):
    plane = np.asarray(plane, dtype=np.float64)
    low, high = np.percentile(plane, (1, 99))
    if not high > low:
        return None
    return np.clip((plane - low) / (high - low), 0, 1)


def nearest_label(labels, points, spacing):
    """Nearest-neighbour label at physical points [...,2] (SI, AP mm); -1 outside the slice."""
    idx = np.rint(points / np.asarray(spacing)).astype(np.int64)
    inside = (idx[..., 0] >= 0) & (idx[..., 0] < labels.shape[0]) & (idx[..., 1] >= 0) & (idx[..., 1] < labels.shape[1])
    out = np.full(points.shape[:-1], -1, dtype=np.int64)
    out[inside] = labels[idx[..., 0][inside], idx[..., 1][inside]]
    return out


def interface_edges(labels):
    """Disc(11-19)/background(0) 4-neighbour pairs: disc pixel [N,2], bg pixel [N,2], disc label [N]."""
    disc = (labels >= 11) & (labels <= 19)
    bg = labels == 0
    pairs = []
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        first, second = tuple(a), tuple(b)
        for d_side, b_side, sign in ((first, second, 1), (second, first, -1)):
            hit = disc[d_side] & bg[b_side]
            i, j = np.nonzero(hit)
            d = np.stack([i, j], 1)
            if sign == -1:
                d[:, axis] += 1
            g = d.copy()
            g[:, axis] += sign
            pairs.append((d, g))
    disc_px = np.concatenate([p[0] for p in pairs]) if pairs else np.zeros((0, 2), int)
    bg_px = np.concatenate([p[1] for p in pairs]) if pairs else np.zeros((0, 2), int)
    return disc_px, bg_px, labels[disc_px[:, 0], disc_px[:, 1]] if len(disc_px) else np.zeros(0, int)


def junction_count(labels, p, n, spacing, window=JUNCTION_MM, step=0.05):
    """Disc<->background transitions of the nearest-neighbour profile within +-window along the normal."""
    t = np.arange(-window, window + step / 2, step)
    values = nearest_label(labels, p[:, None, :] + t[None, :, None] * n[:, None, :], spacing)
    state = np.where((values >= 11) & (values <= 19), 1, np.where(values == 0, 0, -1))
    changes = ((state[:, 1:] != state[:, :-1]) & (state[:, 1:] >= 0) & (state[:, :-1] >= 0))
    return changes.sum(1)


def slice_candidates(labels, image01, spacing, max_fov):
    """All interface candidates of one slice with their normals and exclusion reasons."""
    disc_px, bg_px, level = interface_edges(labels)
    count = len(disc_px)
    result = dict(count=count, level=level, reason=np.full(count, "", dtype=object))
    if not count:
        return result
    s = np.asarray(spacing, dtype=np.float64)
    p = (disc_px + bg_px) / 2 * s
    disc = (labels >= 11) & (labels <= 19)
    signed = ndi.distance_transform_edt(~disc, sampling=s) - ndi.distance_transform_edt(disc, sampling=s)
    smooth = ndi.gaussian_filter(signed, sigma=SIGMA_NORMAL / s, mode="nearest")
    g_si, g_ap = np.gradient(smooth, s[0], s[1])
    coords = (p / s).T
    grad = np.stack([ndi.map_coordinates(g, coords, order=1, mode="nearest") for g in (g_si, g_ap)], 1)
    norm = np.linalg.norm(grad, axis=1)
    n = np.where(norm[:, None] > DEGENERATE, grad / np.maximum(norm, DEGENERATE)[:, None], np.nan)
    reason = result["reason"]
    reason[norm <= DEGENERATE] = "degenerate_gradient"
    edge = (bg_px - disc_px).astype(np.float64)
    ok = reason == ""
    reason[ok & ~(np.einsum("ij,ij->i", np.nan_to_num(n), edge) > 0)] = "normal_against_edge"
    ok = reason == ""
    inner = nearest_label(labels, p - CHECK_MM * np.nan_to_num(n), spacing)
    outer = nearest_label(labels, p + CHECK_MM * np.nan_to_num(n), spacing)
    reason[ok & (inner != level)] = "inside_not_same_disc"
    ok = reason == ""
    reason[ok & (outer != 0)] = "outside_not_background"
    ok = reason == ""
    extent = max_fov / 2 - max_fov / (2 * PATCH)
    centres = p[:, None, :] + np.asarray(OFFSETS, float)[None, :, None] * np.nan_to_num(n)[:, None, :]
    upper = (np.asarray(labels.shape) - 1) * s
    inside = ((centres - extent >= 0) & (centres + extent <= upper)).all((1, 2))
    reason[ok & ~inside] = "fov_outside_image"
    if image01 is None:
        reason[reason == ""] = "constant_slice"
    result.update(p=p, n=n, junctions=junction_count(labels, p, np.nan_to_num(n), spacing))
    return result


def sample_anchors(candidates, rng, limit=MAX_ANCHORS):
    """Round-robin over (disc label, slice) groups, each shuffled; group order shuffled."""
    groups = {}
    for key, index in candidates:
        groups.setdefault(key, []).append(index)
    keys = sorted(groups)
    order = [keys[i] for i in rng.permutation(len(keys))]
    queues = {k: [groups[k][i] for i in rng.permutation(len(groups[k]))] for k in order}
    chosen = []
    while len(chosen) < limit and any(queues.values()):
        for k in order:
            if queues[k] and len(chosen) < limit:
                chosen.append(queues[k].pop(0))
    return chosen


def case_rng(stage, index):
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(0 if stage == "z1" else 1, index)))


def build_anchors(source, image, spacing, stage, index, max_fov=max(FOVS)):
    """source/image: per-slice [SI, AP] arrays. Returns anchor arrays and the accounting."""
    cands, rows, reasons, per_group = [], [], {}, {}
    normalised = []
    for k, (labels, img) in enumerate(zip(source, image)):
        image01 = normalise01(img)
        normalised.append(image01)
        if not ((labels >= 11) & (labels <= 19)).any():
            continue
        c = slice_candidates(labels, image01, spacing, max_fov)
        for i in range(c["count"]):
            key = (int(c["level"][i]), k)
            per_group.setdefault(key, [0, 0])[0] += 1
            if c["reason"][i]:
                reasons[c["reason"][i]] = reasons.get(c["reason"][i], 0) + 1
                continue
            per_group[key][1] += 1
            cands.append((key, len(rows)))
            rows.append((k, int(c["level"][i]), c["p"][i], c["n"][i], int(c["junctions"][i])))
    chosen = sample_anchors(cands, case_rng(stage, index), MAX_ANCHORS)
    picked = [rows[i] for i in chosen]
    anchors = dict(slice=np.array([r[0] for r in picked], dtype=np.int64),
                   level=np.array([r[1] for r in picked], dtype=np.int64),
                   p=np.array([r[2] for r in picked], dtype=np.float64).reshape(-1, 2),
                   n=np.array([r[3] for r in picked], dtype=np.float64).reshape(-1, 2),
                   junctions=np.array([r[4] for r in picked], dtype=np.int64))
    accounting = dict(candidates=int(sum(v[0] for v in per_group.values())), usable=len(rows), sampled=len(picked),
                      exclusions=reasons, groups=len(per_group),
                      empty_groups=int(sum(1 for v in per_group.values() if v[1] == 0)),
                      constant_slices=int(sum(x is None for x in normalised)))
    return anchors, accounting, normalised


# --------------------------------------------------------------- patches ---

def centre_points(anchors):
    off = np.asarray(OFFSETS, dtype=np.float64)
    return anchors["p"][:, None, :] + off[None, :, None] * anchors["n"][:, None, :]


def patch_grid(centres, fov, shape, spacing):
    """centres [B,2] mm -> grid_sample grid [B,224,224,2] (x = AP, y = SI; align_corners=True)."""
    u = ((np.arange(PATCH) + 0.5) / PATCH - 0.5) * fov
    rows = (centres[:, 0:1] + u[None]) / spacing[0]
    cols = (centres[:, 1:2] + u[None]) / spacing[1]
    ny = 2 * rows / (shape[0] - 1) - 1
    nx = 2 * cols / (shape[1] - 1) - 1
    grid = np.empty((len(centres), PATCH, PATCH, 2), dtype=np.float32)
    grid[..., 0] = nx[:, None, :]
    grid[..., 1] = ny[:, :, None]
    return grid


def render_patches(plane01, centres, fov, spacing, device):
    import torch
    from torch.nn import functional as F
    source = torch.as_tensor(plane01, dtype=torch.float32, device=device)[None, None]
    grid = torch.as_tensor(patch_grid(centres, fov, plane01.shape, spacing), device=device)
    return F.grid_sample(source.expand(len(centres), -1, -1, -1), grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


def smoothed_intensity(plane01, points, spacing):
    s = np.asarray(spacing)
    smooth = ndi.gaussian_filter(plane01, sigma=SIGMA_INTENSITY / s, mode="nearest")
    return ndi.map_coordinates(smooth, (points.reshape(-1, 2) / s).T, order=1, mode="nearest").reshape(points.shape[:-1])


def embed_case(tower, normalised, anchors, spacing, fov, batch):
    import torch
    count = len(anchors["slice"])
    centres = centre_points(anchors)
    dim = tower.proj.shape[0] if tower is not None else 0
    emb = np.zeros((count, len(OFFSETS), dim), dtype=np.float32)
    intensity = np.zeros((count, len(OFFSETS)), dtype=np.float64)
    for k in np.unique(anchors["slice"]):
        rows = np.flatnonzero(anchors["slice"] == k)
        plane = normalised[k]
        intensity[rows] = smoothed_intensity(plane, centres[rows], spacing)
        flat = centres[rows].reshape(-1, 2)
        out = []
        with torch.inference_mode():
            for start in range(0, len(flat), batch):
                patches = render_patches(plane, flat[start:start + batch], fov, spacing, tower.device)
                out.append(tower(patches))
        emb[rows] = torch.cat(out).numpy().reshape(len(rows), len(OFFSETS), -1)
    return emb, intensity


# ----------------------------------------------------------------- scores ---

def method_vectors(text):
    """{method name: (kind, vector)} with template suffixes; '@main' methods carry no suffix."""
    out = {}
    for t in TEMPLATES:
        sfx = "" if t == "main" else f"@{t}"
        out["single_T0" + sfx] = ("single", text[f"a@{t}"])
        out["indep_T0" + sfx] = ("indep", text[f"a@{t}"])
        out["indep_generic" + sfx] = ("indep", text[f"g@{t}"])
        out["T1" + sfx] = ("direction", text[f"d1@{t}"])
        out["T2" + sfx] = ("direction", text[f"d2@{t}"])
        out["T3" + sfx] = ("direction", text[f"d3@{t}"])
        out["raw_T1" + sfx] = ("raw", text[f"d1@{t}"])
    for key, name in (("d1", "T1"), ("d2", "T2"), ("d3", "T3")):
        out[f"{name}@mean"] = ("direction", text[f"{key}@mean"])
    out["tissue"] = ("direction", text["tissue"])
    out["reverse_T1"] = ("direction", -text["d1@main"])
    out["visual"] = ("visual", None)
    out["gradient"] = ("gradient", None)
    return out


def pair_views(emb):
    """emb [A,7,D] -> minus, plus, centre [A,5,D] for the candidate shifts -2..+2."""
    e = emb.astype(np.float64)
    j = np.arange(len(SHIFTS))
    return e[:, j], e[:, j + 2], e[:, j + 1]


def method_scores(emb, intensity, text, tau):
    """{method: S [A,5]} (larger = better) plus diagnostics."""
    minus, plus, centre = pair_views(emb)
    delta = minus - plus
    norm = np.linalg.norm(delta, axis=-1)
    small = norm < DEGENERATE
    direction = np.where(small[..., None], 0.0, delta / np.maximum(norm, DEGENERATE)[..., None])
    if not np.isfinite(text["d1@main"]).all():
        raise ValueError("The primary direction T1 (main template) is degenerate; see prompts.json z0")
    scores = {}
    for name, (kind, vec) in method_vectors(text).items():
        if kind in ("direction", "raw", "single", "indep") and not np.isfinite(vec).all():
            continue
        if kind == "direction":
            scores[name] = direction @ vec
        elif kind == "raw":
            scores[name] = delta @ vec
        elif kind == "single":
            scores[name] = -np.abs(centre @ vec)
        elif kind == "indep":
            scores[name] = (-np.logaddexp(0, -tau * (minus @ vec))) + (-np.logaddexp(0, tau * (plus @ vec)))
        elif kind == "visual":
            scores[name] = norm
        elif kind == "gradient":
            j = np.arange(len(SHIFTS))
            scores[name] = np.abs(intensity[:, j] - intensity[:, j + 2])
    a = text["a@main"]
    identity = delta @ a - ((minus @ text["m_in@main"] + plus @ text["m_out@main"])
                            - (minus @ text["m_out@main"] + plus @ text["m_in@main"]))
    swapped = np.where(small, 0.0, ((plus - minus) / np.maximum(norm, DEGENERATE)[..., None]) @ text["d1@main"])
    checks = dict(identity_max_abs=float(np.abs(identity).max()) if identity.size else 0.0,
                  swap_max_abs=float(np.abs(swapped + scores["T1"]).max()) if identity.size else 0.0,
                  reverse_max_abs=float(np.abs(scores["reverse_T1"] + scores["T1"]).max()) if identity.size else 0.0,
                  unit_norm_max_dev=float(np.abs(np.linalg.norm(emb.astype(np.float64), axis=-1) - 1).max())
                  if emb.size else 0.0,
                  degenerate_pairs=int(small.sum()))
    if checks["identity_max_abs"] > 1e-9 or checks["swap_max_abs"] > 1e-9 or checks["reverse_max_abs"] > 1e-9:
        raise AssertionError(f"Score identities failed: {checks}")
    if checks["unit_norm_max_dev"] > 1e-4:
        raise AssertionError(f"Image vectors are not unit length: {checks}")
    order = {"T1": delta[:, 2] @ a, "T2": delta[:, 2] @ text["g@main"], "T3": delta[:, 2] @ text["r@main"],
             "tissue": delta[:, 2] @ text["t_diff"]}
    return scores, order, direction, norm, checks


def random_directions(dim):
    rng = np.random.default_rng(SEED)
    r = rng.standard_normal((RANDOM_DIRECTIONS, dim))
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def choose(scores):
    """argmax with the tie rule of the plan: several maxima within TIE -> shift 0. Returns (shift, tie)."""
    top = scores.max(-1, keepdims=True)
    ties = (np.abs(scores - top) <= TIE).sum(-1) > 1
    shift = np.asarray(SHIFTS)[scores.argmax(-1)]
    return np.where(ties, 0, shift), ties


def z1_metrics(S):
    """Per-anchor A1 (in, out), A2, five-way score from S [A,5]."""
    inward, outward = win(S[:, 2] - S[:, 1]), win(S[:, 2] - S[:, 3])
    a2 = (win(S[:, 2] - S[:, 0]) + win(S[:, 2] - S[:, 4])) / 2
    top = S.max(1, keepdims=True)
    tied = np.abs(S - top) <= TIE
    five = np.where(tied[:, 2], 1.0 / tied.sum(1), 0.0)
    return dict(A1=(inward + outward) / 2, A1_in=inward, A1_out=outward, A2=a2, five=five)


# -------------------------------------------------------------- GT matching ---

def interface_segments(labels, spacing):
    """GT disc/background shared edges as axis-aligned segments (mm).

    Returns h: [N,3] (SI, AP0, AP1) between vertical neighbours, v: [M,3] (AP, SI0, SI1)."""
    s_si, s_ap = spacing
    disc_px, bg_px, _ = interface_edges(labels)
    if not len(disc_px):
        return np.zeros((0, 3)), np.zeros((0, 3))
    mid = (disc_px + bg_px) / 2
    vertical = disc_px[:, 1] == bg_px[:, 1]
    h = np.stack([mid[vertical, 0] * s_si, (mid[vertical, 1] - 0.5) * s_ap, (mid[vertical, 1] + 0.5) * s_ap], 1)
    v = np.stack([mid[~vertical, 1] * s_ap, (mid[~vertical, 0] - 0.5) * s_si, (mid[~vertical, 0] + 0.5) * s_si], 1)
    return h, v


def crossings(segments, p, n, window=MATCH_MM, eps=1e-9):
    """Parameters t in [-window, window] where p + t n meets a segment; plus a collinear flag."""
    h, v = segments
    ts, collinear = [], False
    for segs, along, across in ((h, 0, 1), (v, 1, 0)):
        if not len(segs):
            continue
        if abs(n[along]) < 1e-12:
            on = np.abs(segs[:, 0] - p[along]) < MERGE_MM
            lo, hi = sorted((p[across] - window * n[across], p[across] + window * n[across]))
            collinear |= bool((on & (segs[:, 2] >= lo) & (segs[:, 1] <= hi)).any())
            continue
        t = (segs[:, 0] - p[along]) / n[along]
        x = p[across] + t * n[across]
        hit = (np.abs(t) <= window + eps) & (x >= segs[:, 1] - eps) & (x <= segs[:, 2] + eps)
        ts.extend(t[hit].tolist())
    ts = sorted(ts)
    merged = []
    for t in ts:
        if not merged or t - merged[-1] > MERGE_MM:
            merged.append(t)
    return merged, collinear


def match_gt(labels, segments, p, n, level, spacing, eps=1e-3, step=0.02):
    """s* (mm along the B normal) and its category for one anchor."""
    ts, collinear = crossings(segments, p, n)
    if collinear:
        return np.nan, "collinear", False
    if not ts:
        return np.nan, "no_crossing", False
    kinds = []
    for t in ts:
        before, after = nearest_label(labels, np.stack([p + (t - eps) * n, p + (t + eps) * n]), spacing)
        if 11 <= before <= 19 and after == 0:
            kinds.append(("forward", int(before)))
        elif before == 0 and 11 <= after <= 19:
            kinds.append(("reverse", int(after)))
        else:
            kinds.append(("tangent", -1))
    if len(ts) > 1:
        return np.nan, "multiple_crossings", False
    kind, gt_level = kinds[0]
    if kind != "forward":
        return np.nan, kind, False
    t = ts[0]
    path = np.linspace(0, t, max(2, int(np.ceil(abs(t) / step)) + 1))
    values = nearest_label(labels, p[None] + path[:, None] * n[None], spacing)
    if np.isin(values, list(BLOCKING)).any():
        return np.nan, "crosses_vertebra_or_canal", False
    return float(t), "ok", gt_level != level


def distance_to_interface(segments, points, limit=TRUNCATE_MM):
    """Euclidean in-plane distance (mm) of points [...,2] to the nearest GT interface segment, capped."""
    h, v = segments
    flat = points.reshape(-1, 2)
    best = np.full(len(flat), limit, dtype=np.float64)
    if len(h):
        dx = np.maximum(np.maximum(h[None, :, 1] - flat[:, 1:2], flat[:, 1:2] - h[None, :, 2]), 0)
        best = np.minimum(best, np.hypot(dx, flat[:, 0:1] - h[None, :, 0]).min(1))
    if len(v):
        dy = np.maximum(np.maximum(v[None, :, 1] - flat[:, 0:1], flat[:, 0:1] - v[None, :, 2]), 0)
        best = np.minimum(best, np.hypot(dy, flat[:, 1:2] - v[None, :, 0]).min(1))
    return best.reshape(points.shape[:-1])


# ------------------------------------------------------------- statistics ---

class Bootstrap:
    """Case-paired percentile bootstrap; the same resampling indices for every method of a stage."""

    def __init__(self, cases):
        self.cases = list(cases)
        self.index = np.random.default_rng(SEED).integers(0, len(self.cases), (BOOTSTRAP, len(self.cases)))

    def interval(self, per_case):
        """per_case: {case: value} (missing / NaN = no valid point: excluded, never zero)."""
        values = np.array([per_case.get(c, np.nan) for c in self.cases], dtype=np.float64)
        valid = np.isfinite(values)
        if not valid.any():
            return dict(mean=None, lo=None, hi=None, n=0, excluded=self.cases)
        if valid.all():
            means = values[self.index].mean(1)
        else:
            masked = np.where(valid, values, 0.0)[self.index]
            weights = valid[self.index]
            with np.errstate(invalid="ignore"):
                means = masked.sum(1) / weights.sum(1)
            means = means[np.isfinite(means)]
        return dict(mean=float(values[valid].mean()), lo=float(np.percentile(means, 2.5)),
                    hi=float(np.percentile(means, 97.5)), n=int(valid.sum()),
                    excluded=[c for c, ok in zip(self.cases, valid) if not ok])

    def paired(self, a, b):
        diff = {c: a[c] - b[c] for c in self.cases
                if c in a and c in b and np.isfinite(a[c]) and np.isfinite(b[c])}
        entry = self.interval(diff)
        entry["improved"] = int(sum(v > 0 for v in diff.values()))
        entry["worse"] = int(sum(v < 0 for v in diff.values()))
        return entry


def case_mean(values, mask=None):
    values = np.asarray(values, dtype=np.float64)
    if mask is not None:
        values = values[mask]
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else np.nan


# --------------------------------------------------------------- commands ---

def load_tower(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return ImageTower(args.hub, args.device)


def stage_cases(args, inputs, stage):
    cases = inputs["labelled"] if stage == "z1" else inputs["valid"]
    selected = args.cases or cases
    unknown = sorted(set(selected) - set(cases))
    if unknown:
        raise ValueError(f"Not {stage} cases: {unknown}")
    return [(cases.index(c), c) for c in cases if c in selected]


def source_paths(inputs, stage, case):
    split = "train" if stage == "z1" else "valid"
    image = inputs["mha"] / split / "image" / f"{case}.mha"
    if stage == "z1":
        return image, inputs["mha"] / "train" / "label" / f"{case}.mha", "label"
    return image, inputs["base"] / "predictions" / f"{case}.mha", "prediction"


def anchors_for(out, inputs, stage, index, case, protocol):
    """Anchors (cached and hash-checked) plus normalised image planes and spacing."""
    split = "train" if stage == "z1" else "valid"
    record = inputs["records"][(split, case)]
    image_path, source_path, kind = source_paths(inputs, stage, case)
    image, plan = read_canonical(image_path, record, "image", check_hash=True)
    source, _ = read_canonical(source_path, record, kind)
    spacing = plane_spacing(plan)
    identity = dict(protocol=protocol["protocol_sha256"], image=record["converted_image_array_sha256"],
                    source=array_hash(source), case=case, stage=stage, index=index)
    path = out / "anchors" / stage / f"{case}.npz"
    anchors, accounting, normalised = build_anchors(planes(source), planes(image), spacing, stage, index)
    if path.exists():
        with np.load(path) as old:
            if str(old["identity"]) != digest(identity) or not all(
                    np.array_equal(old[k], v) for k, v in anchors.items()):
                raise ValueError(f"{path} was built from other inputs or another protocol")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, identity=digest(identity), **anchors)
    accounting.update(case=case, stage=stage, spacing_si_ap_mm=list(spacing), slices=int(image.shape[0]),
                      anchors_sha256=file_hash(path), identity=identity,
                      single_junction=int((anchors["junctions"] <= 1).sum()))
    return anchors, accounting, normalised, spacing, plan


def embeddings_for(out, tower, stage, case, anchors, accounting, normalised, spacing, fov, batch):
    path = out / "embeddings" / stage / f"{case}_fov{fov:g}.npz"
    key = digest(dict(anchors=accounting["anchors_sha256"], identity=accounting["identity"], fov=fov,
                      tower=tower.info["weights_sha256"]))
    if path.exists():
        with np.load(path) as old:
            if str(old["key"]) == key:
                return old["embeddings"], old["intensity"], 0
    started = time.time()
    emb, intensity = embed_case(tower, normalised, anchors, spacing, fov, batch)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, key=key, embeddings=emb, intensity=intensity)
    print(f"{stage} {case} fov {fov:g} mm: {emb.shape[0] * emb.shape[1]} patches, {time.time() - started:.1f} s",
          flush=True)
    return emb, intensity, emb.shape[0] * emb.shape[1]


def run_stage(args, stage):
    import torch
    out = args.out
    protocol, text = load_text(out)
    inputs = study_inputs(args)
    if stage == "z2":
        check_base(inputs, args.expected_step)
    if not args.any_revision:
        check_revisions(args.hub, False)
    tower = load_tower(args)
    if tower.proj.shape[0] != len(text["d1@main"]):
        raise ValueError("Image and text embedding sizes differ")
    if (stage == "z1" and len(inputs["labelled"]) != 17 or stage == "z2" and len(inputs["valid"]) != 21) \
            and not args.any_revision:
        raise ValueError("Expected 17 labelled / 21 valid cases")
    cases = stage_cases(args, inputs, stage)
    tau = float(protocol["logit_scale"])
    rand = random_directions(len(text["d1@main"]))
    started, patches, accountings = time.time(), 0, {}
    if tower.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(tower.device)
    prepared = {}
    for index, case in cases:
        prepared[case] = anchors_for(out, inputs, stage, index, case, protocol)
        accountings[case] = prepared[case][1]
        print(f"{stage} {case}: {accountings[case]['sampled']} anchors of {accountings[case]['usable']} usable / "
              f"{accountings[case]['candidates']} candidates", flush=True)
    if cases:
        qa_overlay(out, stage, cases[0][1], prepared[cases[0][1]])
    # Primary field of view first, then the two sensitivity scales.
    for fov in FOVS:
        for index, case in cases:
            anchors, accounting, normalised, spacing, _ = prepared[case]
            emb, intensity, made = embeddings_for(out, tower, stage, case, anchors, accounting, normalised,
                                                  spacing, fov, args.batch)
            patches += made
            scores, order, direction, _, checks = method_scores(emb, intensity, text, tau)
            rand_scores = direction @ rand.T                    # [A,5,999]
            folder = out / ("z1_scores" if stage == "z1" else "valid_predictions")
            folder.mkdir(parents=True, exist_ok=True)
            payload = {f"S__{k}": v for k, v in scores.items()}
            if stage == "z2":
                for name, S in scores.items():
                    shift, tie = choose(S)
                    payload[f"shift__{name}"], payload[f"tie__{name}"] = shift, tie
                payload["shift__random"] = choose(np.moveaxis(rand_scores, 2, 1))[0].astype(np.int8)
            else:
                payload["random_A1"] = ((win(rand_scores[:, 2] - rand_scores[:, 1]) +
                                         win(rand_scores[:, 2] - rand_scores[:, 3])) / 2).astype(np.float32)
            np.savez(folder / f"{case}_fov{fov:g}.npz", anchors_sha256=accounting["anchors_sha256"],
                     **{f"order__{k}": v for k, v in order.items()}, **payload)
            accounting.setdefault("checks", {})[f"fov{fov:g}"] = checks
    runtime = dict(stage=stage, seconds=time.time() - started, patches_encoded=patches,
                   peak_cuda_bytes=int(torch.cuda.max_memory_allocated(tower.device))
                   if tower.device.type == "cuda" else None,
                   embedding_cache_bytes=int(sum(p.stat().st_size for p in (out / "embeddings" / stage).glob("*.npz"))),
                   tower=tower.info, command=" ".join(sys.argv))
    name = "anchors_z1.json" if stage == "z1" else "anchors_z2.json"
    write_json(out / "anchors" / name, dict(cases=accountings, runtime=runtime))
    if stage == "z2":
        lock = {p.name: file_hash(p) for p in sorted((out / "valid_predictions").glob("*.npz"))}
        write_json(out / "prediction_hashes.json", dict(files=lock, protocol_sha256=protocol["protocol_sha256"],
                                                         anchors=file_hash(out / "anchors" / name),
                                                         gt_opened=False, locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    print(json.dumps(runtime, indent=1, default=str))


def qa_overlay(out, stage, case, prepared):
    """Manual review only: one slice with its anchors and normals, and the seven 12 mm patches of one anchor."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    anchors, _, normalised, spacing, _ = prepared
    if not len(anchors["slice"]):
        return
    k = int(np.bincount(anchors["slice"]).argmax())
    rows = np.flatnonzero(anchors["slice"] == k)
    plane = normalised[k]
    s = np.asarray(spacing)
    folder = out / "qa"
    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6 * plane.shape[0] * s[0] / (plane.shape[1] * s[1])))
    ax.imshow(plane, cmap="gray", extent=(-s[1] / 2, (plane.shape[1] - .5) * s[1], (plane.shape[0] - .5) * s[0], -s[0] / 2))
    p, n = anchors["p"][rows], anchors["n"][rows]
    ax.quiver(p[:, 1], p[:, 0], n[:, 1], n[:, 0], color="yellow", angles="xy", scale_units="xy", scale=0.5, width=0.003)
    ax.scatter(p[:, 1], p[:, 0], s=4, c="red")
    ax.set_title(f"{stage} {case} slice {k}: {len(rows)} anchors (arrow = outward normal, 2 mm)")
    fig.savefig(folder / f"{stage}_{case}_slice{k}.png", dpi=150)
    plt.close(fig)
    import torch
    centres = centre_points({k2: v[rows[:1]] for k2, v in anchors.items()})[0]
    patches = render_patches(plane, centres, PRIMARY_FOV, spacing, torch.device("cpu"))[:, 0].numpy()
    fig, axes = plt.subplots(1, len(OFFSETS), figsize=(2 * len(OFFSETS), 2.2))
    for ax, img, off in zip(axes, patches, OFFSETS):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{off:+d} mm")
        ax.axis("off")
    fig.savefig(folder / f"{stage}_{case}_patches.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ score ---

def verify_lock(out, protocol):
    lock = read_json(out / "prediction_hashes.json")
    if lock["protocol_sha256"] != protocol["protocol_sha256"]:
        raise ValueError("Locked predictions belong to another protocol")
    found = {p.name: file_hash(p) for p in sorted((out / "valid_predictions").glob("*.npz"))}
    if found != lock["files"]:
        raise ValueError("valid_predictions changed after they were locked")
    if file_hash(out / "anchors" / "anchors_z2.json") != lock["anchors"]:
        raise ValueError("anchors_z2.json changed after the predictions were locked")
    return lock


def load_npz(path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def z1_case(out, case, fov, anchors):
    data = load_npz(out / "z1_scores" / f"{case}_fov{fov:g}.npz")
    single = anchors["junctions"] <= 1
    rows = {}
    for key in data:
        if not key.startswith("S__"):
            continue
        name = key[3:]
        m = z1_metrics(data[key])
        rows[name] = {k: case_mean(v) for k, v in m.items()}
        rows[name]["A1_single_junction"] = case_mean(m["A1"], single)
        rows[name]["curve"] = data[key].mean(0).tolist()
    order = {k[7:]: case_mean(win(v)) for k, v in data.items() if k.startswith("order__")}
    return rows, order, data["random_A1"].astype(np.float64).mean(0), data


def z2_case(out, case, fov, anchors, labels, spacing):
    data = load_npz(out / "valid_predictions" / f"{case}_fov{fov:g}.npz")
    count = len(anchors["slice"])
    target = np.full(count, np.nan)
    category = np.empty(count, dtype=object)
    renumbered = np.zeros(count, dtype=bool)
    near = np.full((count, len(SHIFTS)), TRUNCATE_MM)
    cache = {}
    for i in range(count):
        k = int(anchors["slice"][i])
        if k not in cache:
            cache[k] = interface_segments(labels[k], spacing)
        target[i], category[i], renumbered[i] = match_gt(labels[k], cache[k], anchors["p"][i], anchors["n"][i],
                                                         int(anchors["level"][i]), spacing)
        points = anchors["p"][i][None] + np.asarray(SHIFTS, float)[:, None] * anchors["n"][i][None]
        near[i] = distance_to_interface(cache[k], points)
    return data, target, category, renumbered, near


def evaluate_shift(shift, target, near):
    """Per-anchor G, |error|, within 1 mm, and coverage distances for chosen shifts [A]."""
    idx = np.searchsorted(SHIFTS, shift)
    after = near[np.arange(len(shift)), idx]
    return dict(G=np.abs(target) - np.abs(shift - target), error_after=np.abs(shift - target),
                within1=(np.abs(shift - target) <= 1).astype(float), cover_delta=near[:, 2] - after)


def strata(gradient0):
    """Per-case tertiles of the T2-gradient control at s = 0 (image + sampling source only)."""
    if not len(gradient0):
        return np.zeros(0, dtype=object)
    cuts = np.quantile(gradient0, [1 / 3, 2 / 3])
    return np.where(gradient0 <= cuts[0], "low", np.where(gradient0 <= cuts[1], "mid", "high"))


def command_score(args):
    out = args.out
    protocol, text = load_text(out)
    inputs = study_inputs(args)
    tables = dict(per_case=[], paired=[], coverage=[])
    summary = dict(protocol_sha256=protocol["protocol_sha256"], z0=read_json(out / "prompts.json")["z0"])
    z1_accounting = read_json(out / "anchors" / "anchors_z1.json")["cases"]
    z1_cases = sorted(z1_accounting)
    # ---------------- Z1 ----------------
    boot1 = Bootstrap(z1_cases)
    summary["z1"] = {}
    for fov in FOVS:
        per_case, orders, random_a1 = {}, {}, []
        for case in z1_cases:
            anchors = load_npz(out / "anchors" / "z1" / f"{case}.npz")
            if file_hash(out / "anchors" / "z1" / f"{case}.npz") != z1_accounting[case]["anchors_sha256"]:
                raise ValueError(f"{case}: Z1 anchors changed")
            if not len(anchors["slice"]):
                continue
            per_case[case], orders[case], ra, data = z1_case(out, case, fov, anchors)
            random_a1.append(ra)
            grad0 = data["S__gradient"][:, 2]
            layer = strata(grad0)
            for name in per_case[case]:
                m = z1_metrics(data[f"S__{name}"])
                for level in ("low", "mid", "high"):
                    per_case[case][name][f"A1_{level}_contrast"] = case_mean(m["A1"], layer == level)
        methods = sorted({m for rows in per_case.values() for m in rows})
        result = dict(methods={}, order={}, paired={})
        for name in methods:
            entry = {}
            for metric in ("A1", "A1_in", "A1_out", "A2", "five", "A1_single_junction",
                           "A1_low_contrast", "A1_mid_contrast", "A1_high_contrast"):
                entry[metric] = boot1.interval({c: per_case[c][name][metric] for c in per_case if name in per_case[c]})
            entry["curve"] = np.mean([per_case[c][name]["curve"] for c in per_case], 0).tolist()
            result["methods"][name] = entry
            for c in per_case:
                tables["per_case"].append(dict(stage="Z1", fov=fov, method=name, case=c,
                                               **{k: v for k, v in per_case[c][name].items() if k != "curve"}))
        for key in ("T1", "T2", "T3", "tissue"):
            result["order"][key] = boot1.interval({c: orders[c][key] for c in orders})
        for ref in methods:
            if ref != "T1" and "T1" in methods:
                e = boot1.paired({c: per_case[c]["T1"]["A1"] for c in per_case},
                                 {c: per_case[c][ref]["A1"] for c in per_case})
                result["paired"][ref] = e
                tables["paired"].append(dict(stage="Z1", fov=fov, comparison=f"T1 - {ref}", metric="A1", **row_of(e)))
        if random_a1:
            dist = np.mean(random_a1, 0)
            t1 = result["methods"]["T1"]["A1"]["mean"]
            result["random_A1"] = dict(median=float(np.median(dist)), p95=float(np.percentile(dist, 95)),
                                       T1_rank=int((dist >= t1).sum()) + 1, directions=RANDOM_DIRECTIONS)
        summary["z1"][f"fov{fov:g}"] = result
    for case in z1_cases:
        acc = z1_accounting[case]
        tables["coverage"].append(dict(stage="Z1", case=case, candidates=acc["candidates"], usable=acc["usable"],
                                       sampled=acc["sampled"], empty_groups=acc["empty_groups"],
                                       single_junction=acc["single_junction"],
                                       exclusions=json.dumps(acc["exclusions"], sort_keys=True)))
    # ---------------- Z2 ----------------
    if (out / "prediction_hashes.json").exists():
        verify_lock(out, protocol)
        base_result = check_base(inputs, args.expected_step)
        confusion = {c["case"]: np.asarray(c["confusion"]) for c in base_result["cases"]}
        z2_accounting = read_json(out / "anchors" / "anchors_z2.json")["cases"]
        z2_cases = sorted(z2_accounting)
        boot2 = Bootstrap(z2_cases)
        gt_planes = {}
        # The valid ground truth is opened only here, after the lock was verified.
        for case in z2_cases:
            record = inputs["records"][("valid", case)]
            gt, plan = read_canonical(inputs["mha"] / "valid" / "label" / f"{case}.mha", record, "label")
            pred, _ = read_canonical(inputs["base"] / "predictions" / f"{case}.mha", record, "prediction")
            matrix = np.bincount(gt.ravel().astype(np.int64) * 20 + pred.ravel(), minlength=400).reshape(20, 20)
            if not np.array_equal(matrix, confusion[case]):
                raise ValueError(f"{case}: B prediction differs from score.py's confusion matrix")
            if array_hash(pred) != z2_accounting[case]["identity"]["source"]:
                raise ValueError(f"{case}: prediction differs from the one the anchors were built on")
            gt_planes[case] = (planes(gt), plane_spacing(plan))
        summary["z2"] = {}
        for fov in FOVS:
            summary["z2"][f"fov{fov:g}"] = score_z2_fov(out, fov, z2_cases, z2_accounting, gt_planes, boot2, tables)
    else:
        summary["z2"] = None
    summary["runtime"] = {}
    for stage in ("z1", "z2"):
        path = out / "anchors" / f"anchors_{stage}.json"
        if path.exists():
            info = read_json(path)
            runtime = dict(info["runtime"])
            runtime["patches_in_cache"] = int(sum(c["sampled"] for c in info["cases"].values()) * len(OFFSETS) * len(FOVS))
            runtime.pop("tower", None)
            summary["runtime"][stage] = runtime
    summary["decision"] = decide(summary)
    write_tables(out, tables)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(report(summary, protocol))
    print((out / "report.md").read_text())


def row_of(entry):
    return dict(delta=entry["mean"], lo=entry["lo"], hi=entry["hi"], improved=entry.get("improved"),
                worse=entry.get("worse"), n_cases=entry["n"], excluded=";".join(entry["excluded"]))


def score_z2_fov(out, fov, cases, accounting, gt_planes, boot, tables):
    per_case, categories, random_g, interaction = {}, {}, [], {}
    confusion_tables = {}
    for case in cases:
        path = out / "anchors" / "z2" / f"{case}.npz"
        if file_hash(path) != accounting[case]["anchors_sha256"]:
            raise ValueError(f"{case}: Z2 anchors changed")
        anchors = load_npz(path)
        if not len(anchors["slice"]):
            continue
        labels, spacing = gt_planes[case]
        data, target, category, renumbered, near = z2_case(out, case, fov, anchors, labels, spacing)
        ok = category == "ok"
        names, counts = np.unique(category.astype(str), return_counts=True)
        categories[case] = dict(zip(names.tolist(), counts.tolist()), same_tissue_renumbered=int(renumbered[ok].sum()))
        layer = strata(data["S__gradient"][:, 2])
        group = np.where(target < -GROUP_MM, "shrink", np.where(target > GROUP_MM, "expand", "keep"))
        shifts = {k[7:]: v for k, v in data.items() if k.startswith("shift__") and k != "shift__random"}
        shifts.update({k: np.full(len(target), v) for k, v in POLICIES.items()})
        rows = {}
        for name, shift in shifts.items():
            m = evaluate_shift(shift, target, near)
            row = dict(G=case_mean(m["G"], ok), error_before=case_mean(np.abs(target), ok),
                       error_after=case_mean(m["error_after"], ok), within1=case_mean(m["within1"], ok),
                       cover_before=case_mean(near[:, 2]), cover_after=case_mean(near[np.arange(len(shift)),
                                                                                           np.searchsorted(SHIFTS, shift)]),
                       cover_delta=case_mean(m["cover_delta"]), n_eligible=int(ok.sum()), n_anchors=len(target),
                       tie_rate=case_mean(data[f"tie__{name}"]) if f"tie__{name}" in data else 0.0)
            for level in ("low", "mid", "high"):
                row[f"G_{level}_contrast"] = case_mean(m["G"], ok & (layer == level))
            for g in ("shrink", "keep", "expand"):
                row[f"G_{g}"] = case_mean(m["G"], ok & (group == g))
            wrong_shrink = ok & (group != "shrink")
            row["wrong_shrink_rate"] = case_mean((shift < 0).astype(float), wrong_shrink)
            inside = ok & (np.abs(target) <= 1)
            row["pushed_out_of_1mm"] = case_mean((m["error_after"] > 1).astype(float), inside)
            rows[name] = row
            matrix = confusion_tables.setdefault(name, np.zeros((3, 3), dtype=np.int64))
            gi = np.searchsorted(["expand", "keep", "shrink"], group[ok])
            ai = np.sign(shift[ok]).astype(int) + 1               # 0 shrink, 1 keep, 2 expand
            np.add.at(matrix, (np.array([2, 1, 0])[gi], ai), 1)
        best = np.max([np.abs(target) - np.abs(s - target) for s in SHIFTS], 0)
        rows["oracle_best"] = dict(G=case_mean(best, ok), n_eligible=int(ok.sum()))
        rnd = data["shift__random"].astype(np.float64)
        random_g.append(np.array([case_mean(np.abs(target) - np.abs(rnd[:, r] - target), ok)
                                  for r in range(rnd.shape[1])]) if ok.any() else np.full(rnd.shape[1], np.nan))
        per_case[case] = rows
        if ok.any() and all(k in rows for k in ("T1", "indep_T0", "T2", "indep_generic")):
            interaction[case] = ((rows["T1"]["G"] - rows["indep_T0"]["G"]) - (rows["T2"]["G"] - rows["indep_generic"]["G"]))
    result = dict(methods={}, paired={}, categories=categories, action_confusion={}, random_G=None)
    methods = sorted({m for rows in per_case.values() for m in rows})
    metrics = ("G", "error_before", "error_after", "within1", "cover_delta", "tie_rate", "G_low_contrast",
               "G_mid_contrast", "G_high_contrast", "G_shrink", "G_keep", "G_expand", "wrong_shrink_rate",
               "pushed_out_of_1mm")
    for name in methods:
        entry = {}
        for metric in metrics:
            values = {c: per_case[c][name].get(metric, np.nan) for c in per_case if name in per_case[c]}
            if any(np.isfinite(v) for v in values.values()):
                entry[metric] = boot.interval(values)
        result["methods"][name] = entry
        for c in per_case:
            if name in per_case[c]:
                tables["per_case"].append(dict(stage="Z2", fov=fov, method=name, case=c, **per_case[c][name]))
        if name in confusion_tables:
            result["action_confusion"][name] = dict(rows_should=["shrink", "keep", "expand"],
                                                    cols_action=["shrink", "keep", "expand"],
                                                    counts=confusion_tables[name].tolist())
    if "T1" in methods:
        for ref in methods:
            if ref == "T1" or ref == "oracle_best":
                continue
            for metric in ("G", "cover_delta"):
                e = boot.paired({c: per_case[c]["T1"][metric] for c in per_case},
                                {c: per_case[c][ref][metric] for c in per_case if ref in per_case[c]})
                result["paired"].setdefault(ref, {})[metric] = e
                tables["paired"].append(dict(stage="Z2", fov=fov, comparison=f"T1 - {ref}", metric=metric, **row_of(e)))
    result["interaction"] = boot.interval(interaction)
    tables["paired"].append(dict(stage="Z2", fov=fov, comparison="(T1-indep_T0)-(T2-indep_generic)", metric="G",
                                 **row_of(result["interaction"])))
    if random_g:
        stack = np.array(random_g)
        dist = np.nanmean(stack, 0)
        t1 = result["methods"].get("T1", {}).get("G", {}).get("mean")
        result["random_G"] = dict(median=float(np.median(dist)), p95=float(np.percentile(dist, 95)),
                                  T1_rank=int((dist >= t1).sum()) + 1 if t1 is not None else None,
                                  directions=RANDOM_DIRECTIONS)
    if fov == PRIMARY_FOV:
        for case in cases:
            acc = accounting[case]
            tables["coverage"].append(dict(stage="Z2", case=case, candidates=acc["candidates"], usable=acc["usable"],
                                           sampled=acc["sampled"], empty_groups=acc["empty_groups"],
                                           single_junction=acc["single_junction"],
                                           exclusions=json.dumps(acc["exclusions"], sort_keys=True),
                                           gt_match=json.dumps(categories.get(case, {}), sort_keys=True)))
    return result


def decide(summary):
    """The pre-set continuation table (primary: 12 mm, main template, h = 1 mm, T1)."""
    key = f"fov{PRIMARY_FOV:g}"
    z1 = summary["z1"].get(key, {}).get("methods", {}).get("T1")
    rows = []

    def add(check, passed, detail):
        rows.append(dict(check=check, passed=passed, detail=detail))

    if z1:
        a1 = z1["A1"]
        add("Z1 localises", a1["lo"] is not None and a1["lo"] > 0.5 and z1["A1_in"]["mean"] > 0.5 and
            z1["A1_out"]["mean"] > 0.5,
            dict(A1=a1, A1_in=z1["A1_in"]["mean"], A1_out=z1["A1_out"]["mean"]))
    z2 = (summary.get("z2") or {}).get(key)
    if z2 and "T1" in z2["methods"]:
        g = z2["methods"]["T1"]["G"]
        p = z2["paired"]

        def lower_positive(ref, metric="G"):
            e = p.get(ref, {}).get(metric)
            return bool(e and e["lo"] is not None and e["lo"] > 0), e

        shrink_ok, shrink = lower_positive("shrink")
        add("Z2 corrects real errors", bool(g["lo"] is not None and g["lo"] > 0 and shrink_ok),
            dict(G=g, T1_minus_shrink=shrink))
        indep_ok, indep = lower_positive("indep_T0")
        add("Q21 adds over independent T0", indep_ok, dict(T1_minus_indep_T0=indep))
        generic_ok, generic = lower_positive("T2")
        random = z2.get("random_G") or {}
        add("Medical wording adds", bool(generic_ok and random and g["mean"] > random["p95"]),
            dict(T1_minus_T2=generic, random=random))
        visual_ok, visual = lower_positive("visual")
        gradient_ok, gradient = lower_positive("gradient")
        cover = z2["methods"]["T1"].get("cover_delta", {})
        add("Beats both visual controls", bool(visual_ok and gradient_ok and cover.get("mean") is not None
                                               and cover["mean"] >= 0),
            dict(T1_minus_visual=visual, T1_minus_gradient=gradient, cover_delta=cover))
    return dict(rows=rows, all_passed=bool(rows) and len(rows) == 5 and all(r["passed"] for r in rows),
                note="Each row is shown with its estimate and interval; partial passes are not a pass. "
                     "Few valid cases or intervals spanning the bound = undetermined.")


def fmt(e, digits=3):
    if not e or e.get("mean") is None:
        return "n/a"
    return f"{e['mean']:+.{digits}f} [{e['lo']:+.{digits}f}, {e['hi']:+.{digits}f}] (n={e['n']})"


def report(summary, protocol):
    lines = ["# Q21 frozen BiomedCLIP boundary directions", "",
             f"protocol {protocol['protocol_sha256'][:12]} · primary: {PRIMARY_FOV:g} mm FOV, main template, "
             f"h = {HALF:g} mm, normalised difference T1 · differences are T1 minus control · case bootstrap "
             f"{BOOTSTRAP} draws, seed {SEED}", "", "## Pre-set decision", "",
             "| check | passed | estimate |", "| --- | --- | --- |"]
    for row in summary["decision"]["rows"]:
        d = row["detail"]
        text = "; ".join(f"{k}: {fmt(v) if isinstance(v, dict) and 'mean' in v else v}"
                         for k, v in d.items() if not isinstance(v, dict) or "mean" in v)
        if "random" in d and d["random"]:
            text += f"; random p95 {d['random']['p95']:+.3f}, T1 rank {d['random']['T1_rank']}/{RANDOM_DIRECTIONS + 1}"
        lines.append(f"| {row['check']} | {'yes' if row['passed'] else 'no'} | {text} |")
    lines += ["", summary["decision"]["note"], "", "## Z0 text directions (main template)", ""]
    z0 = summary["z0"]["templates"]["main"]
    lines.append(f"|a| = {z0['norm_a']:.4f}, |g| = {z0['norm_g']:.4f}, d1·d2 = {z0['d1_dot_d2']:+.4f}, "
                 f"|r|/|a| = {z0['r_over_a']:.4f}; cos(m_in, m_out) = {z0['cos_m_in_m_out']:.4f}; "
                 f"cross-template cos d1 = {summary['z0']['cross_template_cos_d1']}")
    for fov in FOVS:
        key = f"fov{fov:g}"
        z1 = summary["z1"].get(key)
        if not z1:
            continue
        lines += ["", f"## Z1 · {fov:g} mm{' (primary)' if fov == PRIMARY_FOV else ' (exploratory)'}", "",
                  "| method | order / A1 | A1 in | A1 out | A2 | five-way | A1 single junction | T1 - method (A1) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, e in z1["methods"].items():
            lines.append(f"| {name} | {fmt(e['A1'])} | {e['A1_in']['mean']:.3f} | {e['A1_out']['mean']:.3f} | "
                         f"{e['A2']['mean']:.3f} | {e['five']['mean']:.3f} | {fmt(e['A1_single_junction'])} | "
                         f"{fmt(z1['paired'].get(name))} |")
        lines.append("")
        lines.append("Inside/outside order at the true interface: " +
                     ", ".join(f"{k} {fmt(v)}" for k, v in z1["order"].items()))
        if z1.get("random_A1"):
            r = z1["random_A1"]
            lines.append(f"Random directions A1: median {r['median']:.3f}, p95 {r['p95']:.3f}, T1 rank {r['T1_rank']}")
        curve = z1["methods"].get("T1", {}).get("curve")
        if curve:
            lines.append("T1 mean score at s = -2..+2 mm: " + ", ".join(f"{v:+.4f}" for v in curve))
    for fov in FOVS:
        z2 = (summary.get("z2") or {}).get(f"fov{fov:g}")
        if not z2:
            continue
        lines += ["", f"## Z2 · {fov:g} mm{' (primary)' if fov == PRIMARY_FOV else ' (exploratory)'}", "",
                  "| method | G (mm) | error after | within 1 mm | coverage delta | ties | T1 - method (G) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, e in z2["methods"].items():
            pg = z2["paired"].get(name, {}).get("G")
            lines.append(f"| {name} | {fmt(e.get('G'))} | {e.get('error_after', {}).get('mean', float('nan')):.3f} | "
                         f"{e.get('within1', {}).get('mean', float('nan')):.3f} | {fmt(e.get('cover_delta'))} | "
                         f"{e.get('tie_rate', {}).get('mean', float('nan')):.3f} | {fmt(pg)} |")
        t1 = z2["methods"].get("T1", {})
        lines += ["", "T1 by required action: " + ", ".join(f"{g} {fmt(t1.get('G_' + g))}" for g in ("shrink", "keep", "expand")),
                  "T1 by contrast tertile: " + ", ".join(f"{g} {fmt(t1.get(f'G_{g}_contrast'))}" for g in ("low", "mid", "high")),
                  f"Wrong shrink rate T1 {fmt(t1.get('wrong_shrink_rate'))}; pushed out of 1 mm {fmt(t1.get('pushed_out_of_1mm'))}",
                  f"Interaction (T1-indep_T0)-(T2-indep_generic): {fmt(z2['interaction'])}"]
        if z2.get("random_G"):
            r = z2["random_G"]
            lines.append(f"Random directions G: median {r['median']:+.3f}, p95 {r['p95']:+.3f}, T1 rank {r['T1_rank']}")
        if "T1" in z2["action_confusion"]:
            c = z2["action_confusion"]["T1"]["counts"]
            lines.append("T1 action table (rows should shrink/keep/expand, cols did shrink/keep/expand): " + str(c))
        totals = {}
        for case_counts in z2["categories"].values():
            for k, v in case_counts.items():
                totals[k] = totals.get(k, 0) + v
        lines.append(f"GT matching categories (all cases): {totals}")
    lines += ["", "## Runtime (last invocation of each stage)", ""]
    for stage, r in summary.get("runtime", {}).items():
        peak = f"{r['peak_cuda_bytes'] / 2**30:.2f} GiB" if r.get("peak_cuda_bytes") else "n/a"
        lines.append(f"- {stage}: {r['seconds']:.0f} s, {r['patches_encoded']} patches encoded "
                     f"({r['patches_in_cache']} in cache), peak CUDA {peak}, embedding cache "
                     f"{r['embedding_cache_bytes'] / 2**20:.0f} MiB · `{r['command']}`")
    lines += ["", "Z1 is built from the GT interface; its scores are not segmentation gains. The 21 valid cases were "
              "used in earlier exploration: development validation only."]
    return "\n".join(lines) + "\n"


def write_tables(out, tables):
    for name, rows in tables.items():
        if not rows:
            continue
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("stage", "fov", "method", "comparison",
                                                                               "metric", "case"), k))
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, tower=True):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--any-revision", action="store_true", help="synthetic checks only: skip pinned revisions "
                       "and the 17/21 case counts")
        if tower:
            p.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")

    def study(p):
        p.add_argument("--study", type=Path, required=True)
        p.add_argument("--spider", type=Path, required=True)
        p.add_argument("--budget", type=int, default=10)
        p.add_argument("--arm", default="B")
        p.add_argument("--geometry-manifest", type=Path, help="default: <spider>/spider_image_geometry_manifest.json")
        p.add_argument("--expected-step", type=int, default=17200, help="final step of B (0 = do not check)")

    text = sub.add_parser("text", help="Z0 fixed sentences")
    common(text)
    for name, helptext in (("gt", "Z1 labelled training cases"), ("predict", "Z2 valid, before GT")):
        p = sub.add_parser(name, help=helptext)
        common(p)
        study(p)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--batch", type=int, default=256, help="patches per forward pass")
        p.add_argument("--cases", nargs="+", help="subset (quick look); anchors do not change")
    score = sub.add_parser("score", help="lock check, valid GT, statistics")
    common(score, tower=False)
    study(score)
    args = parser.parse_args(argv)
    if args.command == "text":
        command_text(args)
    elif args.command == "gt":
        run_stage(args, "z1")
    elif args.command == "predict":
        run_stage(args, "z2")
    else:
        command_score(args)


if __name__ == "__main__":
    main()
