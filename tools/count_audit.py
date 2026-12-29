"""Where does counting from the caudal end go wrong? Labelled TRAINING cases only, no model.

    python tools/count_audit.py --output outputs/count_audit

The first real run of tools/case_count.py (2026-12-29) numbered only about 91% of the structures
right on the reference labels of the validation cases, where nothing has to be corrected. That is
a fault of the counting rule. This tool looks for it on the 17 labelled training cases of pct10 and
never opens valid or test, so that a repaired rule is not fitted to the cases that judge it.

Every reference is counted as it is and with three simulated network errors:

  clean     the reference
  repeat    L2 and everything above one level low, L2/L3 included (as in SPIDER_170); in every other
            slice the L2/L3 disc is predicted as bone, so that two vertebrae touch
  jump      L3 called T12 (as in SPIDER_126)
  missing   each structure of each slice is missing with probability 0.1

Choice, fixed before the first run: of the 12 rules (split x small x canal, see case_count.RULE) the
one with the highest mean share of right structures over cases and conditions; within 0.1 points
the one listed first. It is usable if that rule has at least 98% on clean and no case below 90% in
any condition. If no rule is usable, counting stops here. Usable only means the rule may be judged
again by field_check.py; the numbers here say nothing about real predictions.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelkey.data.volume import CLASS_NAMES, layout_from_reference  # noqa: E402
from levelkey.paths import expand  # noqa: E402
from levelkey.utils import write_json  # noqa: E402
from tools.case_count import CANAL_CLASS, CHAIN_CLASS, POSITION, RULE, case_structures, number_structures  # noqa: E402
from tools.field_check import PNG_ROOT, to_slices  # noqa: E402

RULES = [dict(split=s, small=m, canal=c) for s, m, c in product((0.5, 0.8, None), (0.0, 0.3), (False, True))]
CONDITIONS = ("clean", "repeat", "jump", "missing")
CLEAN, WORST, TIE = 98.0, 90.0, 0.1


def moved(labels, chosen, steps):
    position = POSITION[labels]
    target = np.clip(position + 2 * steps, position % 2, 16 + position % 2)
    return np.where((position >= 0) & chosen(position), np.array(CHAIN_CLASS)[target], labels).astype(labels.dtype)


def disturbed(labels, condition, seed):
    """[slices, AP, SI] reference labels -> what a network with this error would predict."""
    if condition == "repeat":
        output = moved(labels, lambda p: p >= 6, -1)
        output[::2][labels[::2] == CHAIN_CLASS[6]] = CHAIN_CLASS[5]
        return output
    if condition == "jump":
        return moved(labels, lambda p: p == 5, 3)
    output = labels.copy()
    if condition == "missing":
        rng = np.random.default_rng(seed)
        for plane in output:
            for value in CHAIN_CLASS:
                if rng.random() < 0.1:
                    plane[plane == value] = 0
    return output


def judged(audit, planes, cleaned):
    """One row per structure: slice, true position, counted position, slice with canal, size."""
    rows = []
    for index, structures in enumerate(audit):
        canal = bool((cleaned[index] == CANAL_CLASS).any())
        for item in structures:
            real = POSITION[planes[index][item["rows"], item["cols"]]]
            real = real[(real >= 0) & (real % 2 == item["tissue"])]
            if len(real):
                rows.append(dict(slice=index, true=int(np.bincount(real).argmax()), counted=item["position"],
                                 canal=canal, size=len(item["rows"]), height=float(item["height"]),
                                 centre=[float(v) for v in item["centre"]]))
    return rows


def first_faults(rows, pitch):
    """Where the count leaves the reference: neighbours whose step is wrong, or a wrong start."""
    faults = []
    for index in sorted({r["slice"] for r in rows}):
        own = [r for r in rows if r["slice"] == index]
        if own[0]["counted"] != own[0]["true"]:
            faults.append(dict(kind="start", slice=index, at=own[0]["true"], canal=own[0]["canal"],
                               off=own[0]["counted"] - own[0]["true"]))
        for below, above in zip(own, own[1:]):
            counted, true = above["counted"] - below["counted"], above["true"] - below["true"]
            if counted == true:
                continue
            distance = float(np.linalg.norm(np.subtract(above["centre"], below["centre"]))) / (pitch / 2)
            kind = "one vertebra cut" if true == 0 and counted > 0 else "out of order" if true < 0 else \
                "too many steps" if counted > true else "too few steps"
            faults.append(dict(kind=kind, slice=index, at=above["true"], canal=own[0]["canal"], off=counted - true,
                               distance=round(distance, 2), height=round(above["height"] / pitch, 2),
                               sizes=[below["size"], above["size"]]))
    return faults


def run_case(path):
    image = sitk.ReadImage(str(path))
    volume = sitk.GetArrayFromImage(image)
    axis, flip = layout_from_reference(volume, min(volume.shape))
    reference = to_slices(volume, axis, flip)
    spacing = np.delete(image.GetSpacing()[::-1], axis)
    planes, name = reference.transpose(0, 2, 1), Path(path).stem
    shares, faults = [], []
    for condition in CONDITIONS:
        cleaned, slices = case_structures(disturbed(reference, condition, int("".join(filter(str.isdigit, name)) or 0)), spacing)
        for number, rule in enumerate(RULES):
            audit, pitch = number_structures(cleaned, slices, spacing, "network", rule)
            rows = judged(audit, planes, cleaned)
            right = [r["true"] == r["counted"] for r in rows]
            shares.append(dict(case=name, condition=condition, rule=number, structures=len(rows),
                               right=100 * float(np.mean(right)) if right else 0.0))
            if condition == "clean":
                faults += [dict(f, case=name, rule=number) for f in first_faults(rows, pitch or 1.0)]
    return shares, faults


def choose(shares):
    """(index, usable, table) by the choice fixed in the module docstring."""
    table = []
    for number, rule in enumerate(RULES):
        own = [r for r in shares if r["rule"] == number]
        by = {c: float(np.mean([r["right"] for r in own if r["condition"] == c])) for c in CONDITIONS}
        worst = min(own, key=lambda r: r["right"])
        table.append(dict(rule, number=number, **by, mean=float(np.mean(list(by.values()))), worst=worst["right"],
                          worst_case=f"{worst['case']} {worst['condition']}"))
    top = max(row["mean"] for row in table)
    best = next(row for row in table if row["mean"] >= top - TIE)
    return best["number"], bool(best["clean"] >= CLEAN and best["worst"] >= WORST), table


def report(shares, faults):
    best, usable, table = choose(shares)
    lines = [f"# Counting rules on {len({r['case'] for r in shares})} labelled training cases (reference labels)", "",
             f"Chosen: rule {best}, {'USABLE' if usable else 'NOT USABLE: counting stops here'}. Rule 0 was used on 2026-12-29.", "",
             "Mean share of structures numbered right, %.", "",
             "| rule | split | small | canal | " + " | ".join(CONDITIONS) + " | mean | worst case |",
             "|---|---|---|---|" + "---:|" * (len(CONDITIONS) + 1) + "---|"]
    for row in table:
        lines.append(f"| {row['number']}{' *' if row['number'] == best else ''} | {row['split']} | {row['small']} | {row['canal']} | "
                     + " | ".join(f"{row[c]:.1f}" for c in CONDITIONS) + f" | {row['mean']:.1f} | {row['worst']:.1f} ({row['worst_case']}) |")
    name = lambda position: CLASS_NAMES[CHAIN_CLASS[position]]
    for number in dict.fromkeys((0, best)):
        own = [f for f in faults if f["rule"] == number]
        lines += ["", f"## Faults of rule {number} on the clean reference: {len(own)}", "",
                  "| kind | in slices with canal | without canal |", "|---|---:|---:|"]
        count = Counter((f["kind"], f["canal"]) for f in own)
        lines += [f"| {k} | {count[k, True]} | {count[k, False]} |" for k in sorted({k for k, _ in count})]
        lines += ["", "distance in chain steps (vertebra to its disc is about 1), height in pitches; at most 25 faults,",
                  "one per case and kind first.", "", "| case | slice | canal | kind | at | off by | distance | height | sizes |",
                  "|---|---:|---|---|---|---:|---:|---:|---|"]
        seen = Counter()
        ranked = []
        for f in own:
            seen[f["case"], f["kind"]] += 1
            ranked.append((seen[f["case"], f["kind"]], f))
        for _, f in sorted(ranked, key=lambda item: item[0])[:25]:
            lines.append(f"| {f['case']} | {f['slice']} | {'yes' if f['canal'] else 'no'} | {f['kind']} | {name(f['at'])} | "
                         f"{f['off']:+d} | {f.get('distance', '-')} | {f.get('height', '-')} | {f.get('sizes', '-')} |")
    lines += ["", "## Clean share per case, %", "", "| case | rule 0 | chosen |", "|---|---:|---:|"]
    clean = {(r["case"], r["rule"]): r["right"] for r in shares if r["condition"] == "clean"}
    lines += [f"| {case} | {clean[case, 0]:.1f} | {clean[case, best]:.1f} |" for case in sorted({c for c, _ in clean})]
    return "\n".join(lines) + "\n", dict(chosen=best, usable=usable, rule=RULES[best], table=table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root-path", type=Path, help="slice_png_order folder (default: SPIDER_PNG_ROOT, else the config default)")
    parser.add_argument("--labeled-split", type=Path, help="label budget (default: <root-path>/../splits/pct10.json)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if (args.output / "report.md").exists():
        parser.error(f"{args.output} already holds a report")
    root = args.root_path or Path(expand(PNG_ROOT))
    split = args.labeled_split or root.parent / "splits/pct10.json"
    cases = sorted(json.loads(Path(split).read_text())["labeled_cases"])
    paths = [root.parent / "mha/train/label" / f"{case}.mha" for case in cases]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"No reference volume: {missing}")
    shares, faults = [], []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for part, found in pool.map(run_case, paths):
            shares += part
            faults += found
            print(part[0]["case"], "done", flush=True)
    text, result = report(shares, faults)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "result.json", dict(result, shares=shares, faults=faults, cases=cases))
    (args.output / "report.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
