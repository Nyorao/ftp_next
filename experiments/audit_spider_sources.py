"""Read-only audit of what the raw SPIDER release holds beyond the T2 PNGs.

Run it once on the cluster before designing any T1, metadata or label-set
module (docs/contextunet_multisource_lowlabel_20261130.md, step D5). It answers:

1. Inventory. For the 210 manifest patients: which raw images/masks exist per
   sequence (t1, t2, t2_SPACE), and the header + row count of the release CSVs
   (overview.csv, radiological_gradings.csv) if they are present.
2. Label conversion. Cross-tabulates raw T2 mask values against the 20-class
   converted label volume, voxel by voxel, after the manifest's verified axis
   transform. This shows what happened to raw labels outside
   {0..9, 100, 201..209}: partially visible vertebrae (101-125 in the public
   release), vertebrae >= 10, discs >= 210.
3. T1 alignment. Whether each patient's T1 image lies on the same voxel grid as
   its T2 image (header only), and, where masks are opened, how far the T1 mask
   agrees with the T2 mask (exact equality, foreground Dice, label agreement).
4. Optional: for D0's spurious (case, class) pairs, whether the raw mask holds a
   structure of that level that the conversion removed (e.g. a partially
   visible vertebra mapped to background).

Never trains, never loads a model, never writes outside --output-dir.
Masks are opened only for the fully labelled training budget (first
--labelnum sorted training slices, whole cases only) and valid, unless
--include-unlabeled / --include-test are given. Image headers are read for all
patients; image pixels are never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = re.compile(r"^(\d+)_(t1|t2|t2_SPACE)\.mha$")
EXPECTED_RAW = set(range(0, 10)) | {100} | set(range(201, 210))


def sitk():
    import SimpleITK
    return SimpleITK


def header(path):
    reader = sitk().ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return {"size_xyz": list(reader.GetSize()), "spacing_xyz_mm": list(reader.GetSpacing()),
            "origin_xyz": list(reader.GetOrigin()), "direction": list(reader.GetDirection())}


def compare_grids(first, second, spacing_atol=1e-4, origin_atol=1e-2, direction_atol=1e-4):
    diffs = {
        "size_equal": first["size_xyz"] == second["size_xyz"],
        "max_spacing_diff_mm": float(np.max(np.abs(np.subtract(first["spacing_xyz_mm"], second["spacing_xyz_mm"])))),
        "max_origin_diff_mm": float(np.max(np.abs(np.subtract(first["origin_xyz"], second["origin_xyz"])))),
        "max_direction_diff": float(np.max(np.abs(np.subtract(first["direction"], second["direction"])))),
    }
    diffs["same_grid"] = bool(diffs["size_equal"] and diffs["max_spacing_diff_mm"] <= spacing_atol
                              and diffs["max_origin_diff_mm"] <= origin_atol
                              and diffs["max_direction_diff"] <= direction_atol)
    return diffs


def inventory(spider_root):
    files = defaultdict(dict)
    for kind in ("images", "masks"):
        folder = spider_root / kind
        if not folder.is_dir():
            continue
        for path in folder.glob("*.mha"):
            match = SOURCE.fullmatch(path.name)
            if match:
                files[match[1]].setdefault(kind, set()).add(match[2])
    return files


def read_csv_summary(path, patients):
    """Header, row count and, if a patient column exists, rows per manifest patient."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return {"path": str(path), "header": [], "rows": 0}
    head, body = rows[0], rows[1:]
    summary = {"path": str(path), "header": head, "rows": len(body)}
    candidates = [i for i, name in enumerate(head) if "patient" in name.lower()]
    if candidates:
        column = candidates[0]
        counts = Counter()
        for row in body:
            if column < len(row):
                digits = re.findall(r"\d+", row[column])
                if digits:
                    counts[str(int(digits[0]))] += 1
        summary["patient_column"] = head[column]
        summary["rows_per_patient"] = {pid: counts.get(pid, 0) for pid in sorted(patients, key=int)}
        summary["manifest_patients_with_rows"] = sum(counts.get(pid, 0) > 0 for pid in patients)
    return summary


def find_csv(spider_root, name):
    for folder in (spider_root, spider_root.parent):
        path = folder / name
        if path.is_file():
            return path
    hits = sorted(spider_root.rglob(name)) if spider_root.is_dir() else []
    return hits[0] if hits else None


def labeled_cases(records, labelnum):
    """Whole training cases inside the first `labelnum` sorted training slices."""
    train = sorted((r for r in records if r["split"] == "train"), key=lambda r: r["case"])
    total, cases = 0, set()
    for record in train:
        count = record["sagittal_plan"]["canonical_shape"][0]
        if total + count > labelnum:
            break
        total += count
        cases.add(record["case"])
    return cases


def transformed_mask(path, transform):
    array = sitk().GetArrayFromImage(sitk().ReadImage(str(path)))
    array = array.transpose(transform["transpose_zyx"])
    if transform["flip_axes_zyx"]:
        array = np.flip(array, tuple(transform["flip_axes_zyx"]))
    return np.ascontiguousarray(array)


def crosstab(raw, converted):
    key = raw.astype(np.int64) * 64 + converted.astype(np.int64)
    values, counts = np.unique(key, return_counts=True)
    table = defaultdict(dict)
    for value, count in zip(values.tolist(), counts.tolist()):
        table[int(value // 64)][int(value % 64)] = int(count)
    return {raw_value: dict(row) for raw_value, row in sorted(table.items())}


def mask_agreement(t2_path, t1_path):
    image = sitk()
    t2, t1 = image.ReadImage(str(t2_path)), image.ReadImage(str(t1_path))
    grid = compare_grids(header(t2_path), header(t1_path))
    resampled = not grid["same_grid"]
    if resampled:
        t1 = image.Resample(t1, t2, image.Transform(), image.sitkNearestNeighbor, 0, t1.GetPixelID())
    a, b = image.GetArrayFromImage(t2), image.GetArrayFromImage(t1)
    fa, fb = a > 0, b > 0
    union = fa | fb
    denominator = int(fa.sum() + fb.sum())
    return {"resampled_to_t2_grid": resampled, "exact_equal": bool(not resampled and np.array_equal(a, b)),
            "foreground_dice": 2 * float((fa & fb).sum()) / denominator if denominator else None,
            "label_agreement_on_union": float((a[union] == b[union]).mean()) if union.any() else None,
            "t2_labels": sorted(int(v) for v in np.unique(a)), "t1_labels": sorted(int(v) for v in np.unique(b))}


def level_of(class_id):
    if 1 <= class_id <= 9:
        return "vertebra", class_id
    if 11 <= class_id <= 19:
        return "disc", class_id - 10
    return None, None


def spurious_matches(path, conversions):
    rows = []
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            case, class_id = row["case"], int(row["class_id"])
            tissue, level = level_of(class_id)
            table = conversions.get(case)
            entry = {"run": row.get("run", ""), "case": case, "class_id": class_id,
                     "position": row.get("position", ""), "pred_voxels": int(row.get("pred_voxels", 0) or 0),
                     "audited": table is not None}
            if table is not None and tissue is not None:
                raw_labels = [level, 100 + level] if tissue == "vertebra" else [200 + level]
                for raw_label in raw_labels:
                    mapped = table.get(raw_label, {})
                    entry[f"raw_{raw_label}_voxels"] = int(sum(mapped.values()))
                    entry[f"raw_{raw_label}_converted_to"] = {str(k): v for k, v in mapped.items()}
            rows.append(entry)
    return rows


def audit(args):
    manifest = json.loads(Path(args.manifest).read_text())
    records = manifest["records"]
    first_source = Path(records[0]["source_image"])
    spider_root = Path(args.spider_root) if args.spider_root else first_source.parent.parent
    files = inventory(spider_root)
    patients = {r["patient_id"] for r in records}
    open_masks = {r["case"] for r in records if r["split"] == "valid"}
    open_masks |= labeled_cases(records, args.labelnum)
    if args.include_unlabeled:
        open_masks |= {r["case"] for r in records if r["split"] == "train"}
    if args.include_test:
        open_masks |= {r["case"] for r in records if r["split"] == "test"}

    sequence_counts = Counter()
    for pid in patients:
        for sequence in files.get(pid, {}).get("images", ()):
            sequence_counts[f"images/{sequence}"] += 1
        for sequence in files.get(pid, {}).get("masks", ()):
            sequence_counts[f"masks/{sequence}"] += 1
    release_counts = Counter(f"{kind}/{seq}" for pid in files for kind, seqs in files[pid].items() for seq in seqs)

    cases, conversions, raw_totals = [], {}, defaultdict(Counter)
    for record in sorted(records, key=lambda r: r["case"]):
        pid, case, split = record["patient_id"], record["case"], record["split"]
        t2_image = Path(record["source_image"])
        t1_image = t2_image.with_name(f"{pid}_t1.mha")
        t2_mask = spider_root / "masks" / f"{pid}_t2.mha"
        t1_mask = spider_root / "masks" / f"{pid}_t1.mha"
        entry = {"case": case, "split": split, "patient_id": pid,
                 "has_t1_image": t1_image.is_file(), "has_t1_mask": t1_mask.is_file(),
                 "has_t2_space_image": t2_image.with_name(f"{pid}_t2_SPACE.mha").is_file(),
                 "masks_opened": case in open_masks}
        if t2_image.is_file() and t1_image.is_file():
            entry["t1_vs_t2_image_grid"] = compare_grids(header(t2_image), header(t1_image))
        if case in open_masks and t2_mask.is_file():
            converted_path = Path(record["converted_image"]).parent.parent / "label" / f"{case}.mha"
            if converted_path.is_file():
                raw = transformed_mask(t2_mask, record["verified_transform"])
                converted = sitk().GetArrayFromImage(sitk().ReadImage(str(converted_path)))
                if raw.shape != converted.shape:
                    entry["conversion_error"] = f"shape {raw.shape} != {converted.shape}"
                else:
                    table = crosstab(raw, converted)
                    conversions[case] = table
                    for raw_value, row in table.items():
                        raw_totals[raw_value].update({str(k): v for k, v in row.items()})
                    vertebrae = [c for c in range(1, 10) if (converted == c).any()]
                    partial = sorted(v for v in table if 101 <= v <= 125)
                    entry["unexpected_raw_labels"] = sorted(v for v in table if v not in EXPECTED_RAW)
                    entry["partial_vertebra_levels"] = [v - 100 for v in partial]
                    entry["converted_top_vertebra"] = max(vertebrae) if vertebrae else None
                    entry["partial_converted_to"] = {str(v): table[v] for v in partial}
            else:
                entry["conversion_error"] = f"missing converted label {converted_path}"
            if t1_mask.is_file():
                entry["t1_vs_t2_mask"] = mask_agreement(t2_mask, t1_mask)
        cases.append(entry)

    csvs = {}
    for name in ("overview.csv", "radiological_gradings.csv"):
        path = find_csv(spider_root, name)
        csvs[name] = read_csv_summary(path, patients) if path else None

    report = {
        "spider_root": str(spider_root), "manifest": str(Path(args.manifest).resolve()),
        "labels_opened_for_cases": sorted(open_masks), "image_pixels_read": False,
        "release_file_counts": dict(sorted(release_counts.items())),
        "manifest_patient_file_counts": dict(sorted(sequence_counts.items())),
        "raw_to_converted_voxels": {str(k): dict(v) for k, v in sorted(raw_totals.items())},
        "csv": csvs, "cases": cases,
    }
    if args.spurious_pairs:
        report["spurious_pairs"] = spurious_matches(args.spurious_pairs, conversions)
    return report


def summarize(report):
    cases = report["cases"]
    lines = ["# SPIDER source audit", "",
             f"Raw root: `{report['spider_root']}`. Image pixels read: no. "
             f"Masks opened for {len(report['labels_opened_for_cases'])} cases.", "",
             "## 1. Files per sequence", "", "| scope | counts |", "|---|---|",
             f"| whole raw folder | {report['release_file_counts']} |",
             f"| 210 manifest patients | {report['manifest_patient_file_counts']} |", ""]
    lines += ["## 2. Raw T2 label -> converted 20-class label (voxels, audited cases)", "",
              "| raw | converted value: voxels |", "|---:|---|"]
    for raw, row in report["raw_to_converted_voxels"].items():
        flag = "" if int(raw) in EXPECTED_RAW else " **(outside 0-9/100/201-209)**"
        lines.append(f"| {raw}{flag} | {row} |")
    audited = [c for c in cases if "partial_vertebra_levels" in c]
    with_partial = [c for c in audited if c["partial_vertebra_levels"]]
    lines += ["", f"Cases audited: {len(audited)}; with raw partially visible vertebrae (101-125): "
              f"{len(with_partial)}.", ""]
    if with_partial:
        lines += ["| case | split | partial levels | converted top vertebra | partial voxels -> converted |",
                  "|---|---|---|---:|---|"]
        for c in with_partial:
            lines.append(f"| {c['case']} | {c['split']} | {c['partial_vertebra_levels']} | "
                         f"{c['converted_top_vertebra']} | {c['partial_converted_to']} |")
    errors = [c for c in cases if "conversion_error" in c]
    if errors:
        lines += ["", f"Conversion check failed for {len(errors)} cases, e.g. {errors[0]['case']}: "
                  f"{errors[0]['conversion_error']}"]
    grids = [c["t1_vs_t2_image_grid"] for c in cases if "t1_vs_t2_image_grid" in c]
    lines += ["", "## 3. T1 vs T2", "",
              f"T1 image present: {sum(c['has_t1_image'] for c in cases)}/{len(cases)}; "
              f"T1 mask present: {sum(c['has_t1_mask'] for c in cases)}/{len(cases)}; "
              f"T2 SPACE image present: {sum(c['has_t2_space_image'] for c in cases)}/{len(cases)}.",
              f"T1 on the same voxel grid as T2 (header): {sum(g['same_grid'] for g in grids)}/{len(grids)}."]
    masks = [c["t1_vs_t2_mask"] for c in cases if "t1_vs_t2_mask" in c]
    if masks:
        dices = [m["foreground_dice"] for m in masks if m["foreground_dice"] is not None]
        lines.append(f"Opened T1/T2 mask pairs: {len(masks)}; exactly equal: "
                     f"{sum(m['exact_equal'] for m in masks)}; foreground Dice min/median: "
                     f"{min(dices):.4f}/{float(np.median(dices)):.4f}." if dices else "")
    lines += ["", "## 4. Release CSVs", ""]
    for name, summary in report["csv"].items():
        if summary is None:
            lines.append(f"- `{name}`: not found under the raw root or its parent.")
        else:
            lines.append(f"- `{name}`: {summary['rows']} rows; header {summary['header']}; "
                         f"manifest patients with rows: {summary.get('manifest_patients_with_rows', 'no patient column')}.")
    if "spurious_pairs" in report:
        lines += ["", "## 5. D0 spurious pairs vs raw structures", "",
                  "| run | case | class | position | raw structures of that level (voxels -> converted) |",
                  "|---|---|---:|---|---|"]
        for row in report["spurious_pairs"]:
            raw = {k: v for k, v in row.items() if k.startswith("raw_")}
            lines.append(f"| {row['run']} | {row['case']} | {row['class_id']} | {row['position']} | "
                         f"{raw if row['audited'] else 'case not audited'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(ROOT / "data/spider_image_geometry_manifest.json"))
    parser.add_argument("--spider-root", default="", help="raw SPIDER folder holding images/ and masks/; "
                        "default: two levels above the manifest's source_image")
    parser.add_argument("--labelnum", type=int, default=1496)
    parser.add_argument("--include-unlabeled", action="store_true",
                        help="also open masks of unlabeled training cases (off by default)")
    parser.add_argument("--include-test", action="store_true", help="also open test masks (off by default)")
    parser.add_argument("--spurious-pairs", default="", help="spurious_pairs.csv from diagnose_union_drop.py")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new directory")
    report = audit(args)
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "report.md").write_text(summarize(report))
    print((output / "report.md").read_text())


if __name__ == "__main__":
    main()
