"""Follow-up to audit_spider_sources.py (D5): T1 detail, CSV linkage, cranial margin, D6.

Reads D5's ``report.json``, the release CSVs, and the converted 20-class label
volumes of the cases D5 already opened (labelled budget + valid). It answers:

A. T1 vs T2 in detail: per split availability and grid match; for opened mask
   pairs, Dice by (same grid, exactly equal), and every pair with Dice < 0.95.
B. overview.csv linkage via ``new_file_name``: vendor / field strength / scanner
   (anonymised) / slice spacing per split, spacing agreement with the manifest,
   and whether ``num_vertebrae`` / ``num_discs`` equal the mask's own counts
   (i.e. are annotation-derived).
C. radiological_gradings.csv linkage: graded IVD levels vs disc levels in the
   mask, per audited case; graded count vs ``num_discs`` for all 210 patients.
D. Cranial margin: distance (mm) from the highest labelled vertebra/disc to the
   cranial image border. A large gap leaves room for an unannotated vertebra
   above the GT top (roadmap sec. 10, item 3); a gap near 0 means the top
   labelled vertebra is cut by the border, i.e. partial vertebrae carry
   ordinary labels.
E. Optional D6: per-case primary / union-present Dice of saved valid runs,
   stratified by slice spacing, vendor and field strength (descriptive only).
F. Class coverage of the low-label budgets (first 8/17/34/68 sorted training
   cases, LS0): in how many labelled cases each of the 19 classes occurs.

Never opens unlabelled-training or test masks, never reads image pixels, never
trains. Birth date and sex are not written; scanner serial numbers are replaced
by anonymous ids.

    python experiments/audit_spider_followup.py \
      --audit-dir outputs/spider_source_audit_20261130 \
      [--spurious-pairs .../spurious_pairs.csv] \
      [--run A=.../valid_step_6000.json --run KV-pos=.../valid_step_6000.json] \
      --output-dir outputs/spider_source_followup_20261201
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from freqssl.geometry import canonicalize  # noqa: E402  (numpy only)

FILE = re.compile(r"^(\d+)_(t1|t2|t2_SPACE)(?:\.mha)?$")
STRUCTURES = [*range(1, 10), *range(11, 20)]


def quantiles(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    q = np.quantile(values, [0, 0.1, 0.5, 0.9, 1])
    return {"n": len(values), "min": float(q[0]), "p10": float(q[1]), "median": float(q[2]),
            "p90": float(q[3]), "max": float(q[4])}


def read_rows(path):
    if path is None or not Path(path).is_file():
        return None
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def find(spider_root, name):
    for folder in (spider_root, spider_root.parent):
        if (folder / name).is_file():
            return folder / name
    return None


def t1_detail(cases):
    by_split = defaultdict(Counter)
    for case in cases:
        grid = case.get("t1_vs_t2_image_grid")
        by_split[case["split"]]["patients"] += 1
        by_split[case["split"]]["t1"] += case["has_t1_image"]
        by_split[case["split"]]["same_grid"] += bool(grid and grid["same_grid"])
    groups, low = defaultdict(list), []
    for case in cases:
        pair = case.get("t1_vs_t2_mask")
        if not pair:
            continue
        grid = case["t1_vs_t2_image_grid"]
        groups[f"same_grid={grid['same_grid']}, exact_equal={pair['exact_equal']}"].append(pair["foreground_dice"])
        if pair["foreground_dice"] is None or pair["foreground_dice"] < 0.95:
            low.append({"case": case["case"], "split": case["split"], "same_grid": grid["same_grid"],
                        "size_equal": grid["size_equal"], "max_origin_diff_mm": round(grid["max_origin_diff_mm"], 2),
                        "max_spacing_diff_mm": round(grid["max_spacing_diff_mm"], 4),
                        "foreground_dice": pair["foreground_dice"],
                        "label_agreement": pair["label_agreement_on_union"],
                        "same_label_set": pair["t1_labels"] == pair["t2_labels"]})
    return {"by_split": {k: dict(v) for k, v in sorted(by_split.items())},
            "dice_by_group": {k: quantiles(v) for k, v in sorted(groups.items())}, "low_dice_pairs": low}


def label_facts(record):
    """Counts and cranial margin from the converted label volume, canonical (slice, AP, SI)."""
    import SimpleITK as sitk
    path = Path(record["converted_image"]).parent.parent / "label" / f"{record['case']}.mha"
    array = canonicalize(sitk.GetArrayFromImage(sitk.ReadImage(str(path))), record["sagittal_plan"])
    spacing_si = record["sagittal_plan"]["canonical_spacing_mm"][2]
    present = [int(c) for c in np.unique(array) if c in STRUCTURES]
    si_rows = {c: np.nonzero((array == c).any((0, 1)))[0] for c in present}
    vertebrae = [c for c in present if c < 10]
    discs = [c - 10 for c in present if c > 10]
    facts = {"vertebrae": vertebrae, "disc_levels": discs, "si_rows": array.shape[2], "spacing_si_mm": spacing_si}
    if present:
        top_row = min(int(rows.min()) for rows in si_rows.values())
        facts["gap_top_structure_mm"] = top_row * spacing_si
    if vertebrae:
        top = max(vertebrae)
        facts["top_vertebra"] = top
        facts["gap_top_vertebra_mm"] = int(si_rows[top].min()) * spacing_si
        facts["top_vertebra_touches_border"] = int(si_rows[top].min()) <= 1
        if 1 in si_rows and top != 1:
            # Canonical SI increases caudally, so L5 (class 1) must sit lower.
            facts["orientation_ok"] = bool(si_rows[1].mean() > si_rows[top].mean())
    return facts


def stratum_values(record, overview_row):
    spacing = record["sagittal_plan"]["canonical_spacing_mm"][0]
    values = {"spacing": "<=3.6mm" if spacing <= 3.6 else ">3.6mm"}
    if overview_row:
        values["vendor"] = overview_row.get("Manufacturer", "").strip() or "?"
        values["field_T"] = overview_row.get("MagneticFieldStrength", "").strip() or "?"
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit-dir", required=True, help="output directory of audit_spider_sources.py")
    parser.add_argument("--manifest", default=str(ROOT / "data/spider_image_geometry_manifest.json"))
    parser.add_argument("--spurious-pairs", default="")
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=VALID_JSON")
    parser.add_argument("--network", default="teacher1")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new directory")
    audit = json.loads((Path(args.audit_dir) / "report.json").read_text())
    spider_root = Path(audit["spider_root"])
    records = {r["case"]: r for r in json.loads(Path(args.manifest).read_text())["records"]}
    opened = set(audit["labels_opened_for_cases"])
    report = {"audit_dir": str(Path(args.audit_dir).resolve()), "masks_read_for": sorted(opened),
              "image_pixels_read": False, "t1": t1_detail(audit["cases"])}

    # B. overview.csv
    overview_rows = read_rows(find(spider_root, "overview.csv"))
    overview = {}
    for row in overview_rows or []:
        match = FILE.fullmatch(Path(row.get("new_file_name", "").strip()).name)
        if match:
            overview[(str(int(match[1])), match[2])] = row
    scanners = {}
    composition = defaultdict(lambda: defaultdict(Counter))
    spacing_mismatch, t1_by_vendor = [], defaultdict(Counter)
    has_t1 = {c["case"]: c["has_t1_image"] for c in audit["cases"]}
    for case, record in sorted(records.items()):
        row = overview.get((str(int(record["patient_id"])), "t2"))
        split = record["split"]
        if row is None:
            composition[split]["linked"]["no"] += 1
            continue
        composition[split]["linked"]["yes"] += 1
        serial = row.get("DeviceSerialNumber", "").strip()
        scanners.setdefault(serial, f"S{len(scanners) + 1}")
        for key, value in (("vendor", row.get("Manufacturer", "")), ("field_T", row.get("MagneticFieldStrength", "")),
                           ("scanner", scanners[serial]), ("official_subset", row.get("subset", ""))):
            composition[split][key][value.strip() or "?"] += 1
        t1_by_vendor[row.get("Manufacturer", "").strip() or "?"]["t1" if has_t1.get(case) else "no_t1"] += 1
        manifest_spacing = record["sagittal_plan"]["canonical_spacing_mm"][0]
        for column in ("SpacingBetweenSlices", "SliceThickness"):
            try:
                value = float(row.get(column, ""))
            except ValueError:
                continue
            if abs(value - manifest_spacing) > 0.05:
                spacing_mismatch.append({"case": case, "column": column, "csv": value,
                                         "manifest": round(manifest_spacing, 3)})
    report["overview"] = {"found": overview_rows is not None, "rows": len(overview_rows or []),
                          "linked_series": len(overview),
                          "composition": {s: {k: dict(v) for k, v in c.items()} for s, c in sorted(composition.items())},
                          "t1_availability_by_vendor": {k: dict(v) for k, v in sorted(t1_by_vendor.items())},
                          "spacing_mismatches": spacing_mismatch, "scanner_ids_anonymised": len(scanners)}

    # C/D. converted labels of already-opened cases
    facts, errors = {}, {}
    for case in sorted(opened):
        try:
            facts[case] = label_facts(records[case])
        except Exception as error:  # report, do not stop the audit
            errors[case] = f"{type(error).__name__}: {error}"
    counts = Counter()
    for case, fact in facts.items():
        row = overview.get((str(int(records[case]["patient_id"])), "t2"))
        if row:
            for column, key in (("num_vertebrae", "vertebrae"), ("num_discs", "disc_levels")):
                try:
                    counts[f"{column}=={'mask' if int(float(row[column])) == len(fact[key]) else 'differs'}"] += 1
                except (KeyError, ValueError):
                    counts[f"{column}==unreadable"] += 1
    report["overview"]["count_columns_vs_mask"] = dict(counts)

    grading_rows = read_rows(find(spider_root, "radiological_gradings.csv"))
    graded = defaultdict(set)
    raw_levels = []
    for row in grading_rows or []:
        try:
            pid, level = str(int(float(row["Patient"]))), int(float(row["IVD label"]))
        except (KeyError, ValueError):
            continue
        raw_levels.append(level)
        graded[pid].add(level - 200 if level > 200 else level)
    linkage, examples = Counter(), []
    for case, fact in facts.items():
        mask, grades = set(fact["disc_levels"]), graded.get(str(int(records[case]["patient_id"])), set())
        kind = ("equal" if grades == mask else "graded_subset_of_mask" if grades < mask else
                "graded_superset_of_mask" if grades > mask else "partial_overlap")
        linkage[kind] += 1
        if kind != "equal" and len(examples) < 15:
            examples.append({"case": case, "graded": sorted(grades), "mask_disc_levels": sorted(mask)})
    count_vs_overview = Counter()
    for record in records.values():
        pid = str(int(record["patient_id"]))
        row = overview.get((pid, "t2"))
        if row and pid in graded:
            try:
                count_vs_overview["equal" if len(graded[pid]) == int(float(row["num_discs"])) else "differs"] += 1
            except (KeyError, ValueError):
                count_vs_overview["unreadable"] += 1
    report["gradings"] = {"found": grading_rows is not None, "rows": len(grading_rows or []),
                          "ivd_label_range": [min(raw_levels), max(raw_levels)] if raw_levels else None,
                          "patients": len(graded), "audited_case_linkage": dict(linkage),
                          "non_equal_examples": examples,
                          "graded_count_vs_overview_num_discs_all_patients": dict(count_vs_overview)}

    margins = [f for f in facts.values() if "gap_top_vertebra_mm" in f]
    report["cranial_margin"] = {
        "cases": len(margins), "label_read_errors": errors,
        "top_vertebra_touches_border": sum(f["top_vertebra_touches_border"] for f in margins),
        "gap_top_vertebra_mm": quantiles([f["gap_top_vertebra_mm"] for f in margins]),
        "gap_top_structure_mm": quantiles([f.get("gap_top_structure_mm") for f in margins]),
        "orientation_failures": sorted(c for c, f in facts.items() if f.get("orientation_ok") is False),
        "per_case": {c: {k: f.get(k) for k in ("split", "top_vertebra", "gap_top_vertebra_mm",
                                                 "gap_top_structure_mm", "top_vertebra_touches_border")}
                     for c, f in facts.items()}}
    for case in report["cranial_margin"]["per_case"]:
        report["cranial_margin"]["per_case"][case]["split"] = records[case]["split"]
    if args.spurious_pairs:
        with Path(args.spurious_pairs).open(newline="") as handle:
            pairs = list(csv.DictReader(handle))
        report["spurious_pair_margins"] = [
            {"run": p.get("run", ""), "case": p["case"], "class_id": int(p["class_id"]),
             "position": p.get("position", ""), "pred_voxels": int(p.get("pred_voxels", 0) or 0),
             "gap_top_vertebra_mm": facts.get(p["case"], {}).get("gap_top_vertebra_mm"),
             "top_vertebra": facts.get(p["case"], {}).get("top_vertebra")} for p in pairs]

    # F. class coverage of the case-level low-label budgets (LS0)
    train = sorted(c for c in facts if records[c]["split"] == "train")
    coverage = {}
    for budget in (8, 17, 34, 68):
        chosen = train[:budget]
        if len(chosen) < budget:
            continue
        per_class = Counter()
        for case in chosen:
            per_class.update(facts[case]["vertebrae"])
            per_class.update(10 + level for level in facts[case]["disc_levels"])
        coverage[str(budget)] = {str(c): per_class.get(c, 0) for c in STRUCTURES}
    report["label_budget_class_coverage"] = coverage

    # E. optional D6 stratification
    if args.run:
        import diagnose_union_drop as d0
        strata = {}
        for spec in args.run:
            label, _, path = spec.partition("=")
            if not path:
                raise SystemExit(f"--run expects LABEL=PATH, got {spec!r}")
            table = defaultdict(lambda: {"n": 0, "primary": [], "union": [], "spurious_pairs": 0})
            for case in d0.load_network(path, args.network):
                summary = d0.case_summary(case, [])
                record = records[case["case"]]
                row = overview.get((str(int(record["patient_id"])), "t2"))
                for key, value in stratum_values(record, row).items():
                    cell = table[f"{key}={value}"]
                    cell["n"] += 1
                    cell["primary"].append(summary["primary"])
                    cell["union"].append(summary["union"])
                    cell["spurious_pairs"] += summary["M"]
            strata[label] = {k: {"n": v["n"], "primary": float(np.mean(v["primary"])),
                                 "union": float(np.mean(v["union"])), "spurious_pairs": v["spurious_pairs"]}
                             for k, v in sorted(table.items())}
        report["d6_strata"] = strata

    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "report.md").write_text(render(report))
    print((output / "report.md").read_text())


def render(report):
    t1, ov, gr, cm = report["t1"], report["overview"], report["gradings"], report["cranial_margin"]
    lines = ["# SPIDER source audit follow-up", "",
             f"Converted label volumes read for {len(report['masks_read_for'])} cases (labelled budget + valid). "
             "Image pixels: no.", "", "## A. T1 vs T2", "", "| split | patients | with T1 | T1 on T2 grid |",
             "|---|---:|---:|---:|"]
    for split, c in t1["by_split"].items():
        lines.append(f"| {split} | {c.get('patients', 0)} | {c.get('t1', 0)} | {c.get('same_grid', 0)} |")
    lines += ["", "| opened pairs | foreground Dice quantiles |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in t1["dice_by_group"].items()]
    lines += ["", f"Pairs with Dice < 0.95: {len(t1['low_dice_pairs'])}", ""]
    if t1["low_dice_pairs"]:
        keys = list(t1["low_dice_pairs"][0])
        lines += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        lines += ["| " + " | ".join(str(p[k]) for k in keys) + " |" for p in t1["low_dice_pairs"]]
    lines += ["", "## B. overview.csv", "", f"Found: {ov['found']}; rows: {ov['rows']}; linked series: "
              f"{ov['linked_series']}; scanners (anonymised): {ov['scanner_ids_anonymised']}.", ""]
    for split, composition in ov["composition"].items():
        lines.append(f"- **{split}**: " + "; ".join(f"{k} {dict(v)}" for k, v in composition.items()))
    lines += ["", f"T1 availability by T2 vendor: {ov['t1_availability_by_vendor']}",
              f"Slice spacing CSV vs manifest mismatches (>0.05 mm): {len(ov['spacing_mismatches'])}"
              + (f", e.g. {ov['spacing_mismatches'][:3]}" if ov["spacing_mismatches"] else ""),
              f"num_vertebrae / num_discs vs the mask's own counts (audited cases): {ov['count_columns_vs_mask']}",
              "", "## C. radiological_gradings.csv", "",
              f"Found: {gr['found']}; rows: {gr['rows']}; patients: {gr['patients']}; raw IVD label range: "
              f"{gr['ivd_label_range']}.",
              f"Graded IVD levels vs disc levels in the mask (audited cases): {gr['audited_case_linkage']}",
              f"Graded count vs overview num_discs (all patients): "
              f"{gr['graded_count_vs_overview_num_discs_all_patients']}"]
    if gr["non_equal_examples"]:
        lines.append(f"Non-equal examples: {gr['non_equal_examples']}")
    lines += ["", "## D. Cranial margin of the GT", "",
              f"Cases: {cm['cases']}; top labelled vertebra touches the cranial border: "
              f"{cm['top_vertebra_touches_border']}; orientation failures: {cm['orientation_failures']}; "
              f"read errors: {len(cm['label_read_errors'])}.",
              f"Gap from top labelled vertebra to border (mm): {cm['gap_top_vertebra_mm']}",
              f"Gap from top labelled vertebra/disc to border (mm): {cm['gap_top_structure_mm']}"]
    if "spurious_pair_margins" in report:
        lines += ["", "| run | case | class | position | pred voxels | top GT vertebra | gap to border mm |",
                  "|---|---|---:|---|---:|---:|---:|"]
        for p in report["spurious_pair_margins"]:
            gap = p["gap_top_vertebra_mm"]
            lines.append(f"| {p['run']} | {p['case']} | {p['class_id']} | {p['position']} | {p['pred_voxels']} | "
                         f"{p['top_vertebra']} | {'' if gap is None else f'{gap:.1f}'} |")
    coverage = report.get("label_budget_class_coverage", {})
    if coverage:
        budgets = list(coverage)
        lines += ["", "## F. Labelled cases containing each class, per case budget (LS0)", "",
                  "| class | " + " | ".join(f"first {b}" for b in budgets) + " |",
                  "|---:|" + "---:|" * len(budgets)]
        for c in STRUCTURES:
            lines.append(f"| {c} | " + " | ".join(str(coverage[b][str(c)]) for b in budgets) + " |")
    if "d6_strata" in report:
        lines += ["", "## E. D6 strata (descriptive; valid only)", "",
                  "| run | stratum | n | primary % | union % | spurious pairs |", "|---|---|---:|---:|---:|---:|"]
        for run, table in report["d6_strata"].items():
            for stratum, v in table.items():
                lines.append(f"| {run} | {stratum} | {v['n']} | {100 * v['primary']:.2f} | "
                             f"{100 * v['union']:.2f} | {v['spurious_pairs']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
