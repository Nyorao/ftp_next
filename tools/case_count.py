"""Number the vertebrae and discs of each slice by counting from the caudal end (tools/field_check.py).

SPIDER numbers the chain L5/S1, L5, L4/L5, L4, ... from the caudal end, without gaps or repeats.
A network that numbers every pixel by itself can call two neighbouring vertebrae L3 or jump from
L4 to T12. Counting cannot: only the first number is read from the network, the others follow.

In one slice, on the anterior column only (the spinous process of a vertebra lies behind the
next one below, so its rows do not tell the level):

  1. structures = connected components of one class; fragments of the same tissue that share at
     least half of the shorter craniocaudal extent are one structure; a vertebra as long and as
     large as several is cut into that many (a missed disc between two vertebrae)
  2. going up, neighbours are the smallest number of chain steps apart that fits their tissues
     (vertebra-disc 1, 3, ...; same tissue 0, 2, 4, ...) and lies nearest to their distance; one
     step = half the pitch, pitch = median distance of same-tissue neighbours over the case.
     One missed structure therefore leaves a hole instead of shifting everything above it
  3. the start is the shift on which most of the START lowest structures agree under the
     network's own numbers (start="network"), or the lowest structure is L5/S1 or L5 (start="end")

Where counting confirms the network, its labels stay as they are, posterior arches included.

Limits: a wrong start moves the whole slice; two missed neighbours are only recovered through
the distance; transitional vertebrae follow the count, whatever the reference calls them.
"""
import numpy as np
from scipy import ndimage

from levelkey.data.level_ruler import EIGHT, anterior_mask, min_pixels
from tools.case_field import CANAL_CLASS, CHAIN_CLASS, CHAIN_LENGTH

START = 4             # lowest structures that vote for the start: L5/S1, L5, L4/L5, L4
BODY = 0.75           # height of a vertebral body / pitch
# The rule as first run on real predictions (2026-12-29). tools/count_audit.py compares others.
#   split  a vertebra is cut in two once it is this many pitches longer than a body (None: never)
#   small  structures below this share of the slice's median size for their tissue are not counted
#   canal  only slices that show the canal are counted; the others give no votes
RULE = dict(split=0.5, small=0.0, canal=False)
POSITION = np.full(20, -1)
POSITION[list(CHAIN_CLASS)] = np.arange(CHAIN_LENGTH)


def main_canal(labels):
    """Labels without canal voxels outside the largest 3D canal component (far false canals)."""
    parts, count = ndimage.label(labels == CANAL_CLASS)
    if count < 2:
        return labels
    keep = np.bincount(parts.ravel())[1:].argmax() + 1
    return np.where((parts > 0) & (parts != keep), 0, labels)


def find_structures(plane, front, spacing, smallest):
    """Anterior structures of one slice (rows SI, cranial first), from caudal to cranial."""
    found = []
    for value in np.unique(plane[front]):
        if POSITION[value] < 0:
            continue
        parts, _ = ndimage.label(front & (plane == value), structure=EIGHT)
        for index, box in enumerate(ndimage.find_objects(parts), 1):
            rows, cols = np.nonzero(parts[box] == index)
            rows, cols = rows + box[0].start, cols + box[1].start
            found.append(dict(tissue=int(POSITION[value] % 2), rows=rows, cols=cols))
    merged = []
    for tissue in (0, 1):
        groups = []
        for part in sorted((p for p in found if p["tissue"] == tissue), key=lambda p: -p["rows"].mean()):
            for group in groups:
                low = max(group["rows"].min(), part["rows"].min())
                high = min(group["rows"].max(), part["rows"].max())
                if high - low + 1 >= 0.5 * (min(np.ptp(group["rows"]), np.ptp(part["rows"])) + 1):
                    group.update(rows=np.concatenate((group["rows"], part["rows"])),
                                 cols=np.concatenate((group["cols"], part["cols"])))
                    break
            else:
                groups.append(dict(part))
        merged += groups
    return described([g for g in merged if len(g["rows"]) >= smallest], plane, spacing)


def described(groups, plane, spacing):
    for group in groups:
        rows, cols = group["rows"], group["cols"]
        group["centre"] = np.array([rows.mean() * spacing[0], cols.mean() * spacing[1]])
        group["height"] = (np.ptp(rows) + 1) * spacing[0]
        own = POSITION[plane[rows, cols]]
        group["own"] = int(np.bincount(own[own >= 0]).argmax())
    return sorted(groups, key=lambda g: -g["centre"][0])


def case_pitch(slices):
    """Median distance of same-tissue neighbours over all slices, in mm (None if there are none)."""
    gaps = []
    for structures in slices:
        for tissue in (0, 1):
            own = [s["centre"] for s in structures if s["tissue"] == tissue]
            gaps += [float(np.linalg.norm(b - a)) for a, b in zip(own, own[1:])]
    return float(np.median(gaps)) if gaps else None


def drop_small(structures, share):
    usual = {t: np.median([len(s["rows"]) for s in structures if s["tissue"] == t] or [0]) for t in (0, 1)}
    return [s for s in structures if len(s["rows"]) >= share * usual[s["tissue"]]]


def split_long(structures, plane, spacing, pitch, need=0.5):
    """Cut vertebrae that are as long and as large as two or more into equal parts.

    Both conditions: a tilted body (L5) is tall in rows but not large."""
    output = []
    areas = [len(s["rows"]) for s in structures if s["tissue"]]
    usual = np.median(areas) if areas else 1
    for item in structures:
        parts = 1
        if item["tissue"]:
            parts = max(1, min(1 + int(np.floor(item["height"] / pitch - BODY + 1 - need)), int(np.round(len(item["rows"]) / usual))))
        edges = np.linspace(item["rows"].min(), item["rows"].max() + 1, parts + 1)
        for low, high in zip(edges, edges[1:]):
            inside = (item["rows"] >= low) & (item["rows"] < high)
            if inside.any():
                output.append(dict(tissue=item["tissue"], rows=item["rows"][inside], cols=item["cols"][inside]))
    return described(output, plane, spacing)


def count_up(structures, pitch, start="network"):
    """Chain position of every structure (may leave 0..17: then it has no level)."""
    if not structures:
        return np.zeros(0, int)
    steps = [structures[0]["tissue"]]
    for below, above in zip(structures, structures[1:]):
        distance = np.linalg.norm(above["centre"] - below["centre"]) / (pitch / 2)
        odd = int(below["tissue"] != above["tissue"])
        steps.append(steps[-1] + odd + 2 * max(0, int(np.round((distance - odd) / 2))))
    steps = np.array(steps)
    if start == "network":
        shifts = np.array([s["own"] for s in structures[:START]]) - steps[:START]
        values, votes = np.unique(shifts, return_counts=True)
        tied = values[votes == votes.max()]
        steps = steps + tied[np.abs(tied).argmin()]           # a tie goes to the anatomical start
    return steps


def keep_agreeing(plane, target):
    """Everything outside the counted structures (mostly posterior arches) keeps the network's
    number if counting confirmed that number in this slice, and gets none if it did not."""
    counted = target > 0
    changed = set(np.unique(plane[counted & (target != plane)]))
    confirmed = set(np.unique(plane[counted & (target == plane)])) - changed
    if not changed:
        confirmed |= set(np.unique(plane[~counted]))
    rest = ~counted & (POSITION[plane] >= 0) & np.isin(plane, list(confirmed))
    target[rest] = plane[rest]


def case_structures(labels, spacing):
    """Labels [slices, AP, SI] -> (the same as [slices, SI, AP], structures of every slice)."""
    cleaned = main_canal(labels).transpose(0, 2, 1)
    front = anterior_mask(cleaned)
    if front is None:
        front = np.ones(cleaned.shape[1:], bool)
    smallest = min_pixels(np.sqrt(front.size) / 224)
    return cleaned, [find_structures(plane, front, spacing, smallest) for plane in cleaned]


def number_structures(cleaned, slices, spacing, start="network", rule=RULE):
    """Per slice, the structures that count with their chain position and own number."""
    if rule["small"]:
        slices = [drop_small(structures, rule["small"]) for structures in slices]
    if rule["canal"]:
        slices = [found if (plane == CANAL_CLASS).any() else [] for plane, found in zip(cleaned, slices)]
    pitch, audit = case_pitch(slices), []
    for plane, structures in zip(cleaned, slices):
        if pitch and rule["split"] is not None:
            structures = split_long(structures, plane, spacing, pitch, rule["split"])
        positions = count_up(structures, pitch or 1.0, start)
        audit.append([dict(item, position=int(p)) for item, p in zip(structures, positions)])
    return audit, pitch


def count_case(labels, spacing, start="network", rule=RULE):
    """Labels [slices, AP, SI] (cranial first) -> the same array with counted numbers and nothing else.

    Structures below size or without a level, and posterior parts: see keep_agreeing.

    spacing: (SI, AP) in mm. Also returns, per slice, the structures with position and own number."""
    cleaned, slices = case_structures(labels, spacing)
    audit, _ = number_structures(cleaned, slices, spacing, start, rule)
    output = np.zeros_like(cleaned)
    for plane, target, structures in zip(cleaned, output, audit):
        for item in structures:
            if 0 <= item["position"] < CHAIN_LENGTH:
                target[item["rows"], item["cols"]] = CHAIN_CLASS[item["position"]]
        if structures or not rule["canal"]:
            keep_agreeing(plane, target)
    return output.transpose(0, 2, 1), audit


def count_audit(audit, truth):
    """Per structure that overlaps a reference level of its tissue: (counted right, own number right)."""
    planes, rows = truth.transpose(0, 2, 1), []
    for index, structures in enumerate(audit):
        for item in structures:
            real = POSITION[planes[index][item["rows"], item["cols"]]]
            real = real[(real >= 0) & (real % 2 == item["tissue"])]
            if len(real):
                level = int(np.bincount(real).argmax())
                rows.append((item["position"] == level, item["own"] == level))
    return dict(structures=len(rows), counted=sum(r[0] for r in rows), own=sum(r[1] for r in rows))
