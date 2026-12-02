"""Synthetic (not SPIDER) estimate of the network-grid resolution ceiling.

Used only to size the question before ``resolution_ceiling.py`` is run on real
valid labels; the numbers in docs/next_modules_20261202.md section 2 come from
this script. A disc is an ellipse in the sagittal plane (AP semi-axis 20 mm,
SI semi-axis h/2, tilted), a vertebral body proxy is 35 x 25 mm. Native grid
512 px at 0.586 mm (300 mm FOV). The four conversions V1-V4 are the same as in
``resolution_ceiling.py``. Averages over random sub-pixel centre offsets.

  python experiments/simulate_resolution_ceiling.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resolution_ceiling import area_matrix, bilinear_matrix, exact_index, floor_index  # noqa: E402

NATIVE, PX, FOV = 512, 0.586, 300.0


def ellipse(cx, cy, a, b, tilt_deg):
    yy, xx = np.mgrid[0:NATIVE, 0:NATIVE].astype(float)
    x, y = (xx + 0.5) * PX - cx, (yy + 0.5) * PX - cy
    t = np.deg2rad(tilt_deg)
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def dice(p, g):
    return 200.0 * (p & g).sum() / (p.sum() + g.sum())


def run(n_out, height_mm, tilt, a_mm=20.0, trials=20, seed=0):
    rng = np.random.default_rng(seed)
    fi, fo = floor_index(NATIVE, n_out), floor_index(n_out, NATIVE)
    ei, eo = exact_index(NATIVE, n_out), exact_index(n_out, NATIVE)
    area, bil = area_matrix(NATIVE, n_out), bilinear_matrix(n_out, NATIVE)
    scores = np.zeros((trials, 4))
    for k in range(trials):
        c = 150.0 + rng.uniform(-5, 5, size=2)
        g = ellipse(c[0], c[1], a_mm, height_mm / 2.0, tilt)
        small = g[np.ix_(fi, fi)]
        scores[k] = (dice(small[np.ix_(fo, fo)], g),
                     dice(bil @ small.astype(float) @ bil.T >= 0.5, g),
                     dice(g[np.ix_(ei, ei)][np.ix_(eo, eo)], g),
                     dice(bil @ (area @ g.astype(float) @ area.T) @ bil.T >= 0.5, g))
    return scores.mean(0)


if __name__ == "__main__":
    print("| grid | mm/px | structure | height mm | tilt | V1 floor_nearest | V2 nearest_logit | V3 nearest_exact | V4 area_bilinear |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for n_out in (224, 384):
        for h in (4, 8, 12):
            for tilt in (0, 30):
                r = run(n_out, h, tilt)
                print(f"| {n_out} | {FOV / n_out:.2f} | disc | {h} | {tilt} | " + " | ".join(f"{v:.1f}" for v in r) + " |")
        r = run(n_out, 25, 15, a_mm=17.5)
        print(f"| {n_out} | {FOV / n_out:.2f} | vertebral body | 25 | 15 | " + " | ".join(f"{v:.1f}" for v in r) + " |")
