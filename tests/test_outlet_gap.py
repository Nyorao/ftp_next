"""Known errors must land in the right part, and an unfinished control must not break the report."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import outlet_gap as og  # noqa: E402
from tools.case_trajectory import case_dice  # noqa: E402


def confusion(moves=(), edge=0):
    """100 voxels in classes 7, 8, 10, 18; ``moves`` renames a class, ``edge`` voxels per class go to background."""
    cm, moves = np.zeros((20, 20), np.int64), dict(moves)
    cm[0, 0] = 1000
    for c in (7, 8, 10, 18):
        cm[c, moves.get(c, c)] += 100 - edge
        cm[c, 0] += edge
    return cm


def test_split():
    total, tissue, level = og.parts(confusion({8: 7}))
    assert tissue == pytest.approx(100) and level < -20 and total == pytest.approx(tissue + level)
    total, tissue, level = og.parts(confusion(edge=20))
    assert level == 0 and total == tissue < 95
    assert og.parts(confusion({18: 0}))[2] == 0            # missed as background: tissue part
    assert og.parts(confusion({18: 8}))[2] == 0            # disc called vertebra: tissue part
    random = np.random.default_rng(0).integers(0, 50, (20, 20))
    assert og.parts(random)[0] == pytest.approx(case_dice(random))
    assert og.repaired(random).sum() == random.sum() and (og.repaired(random).sum(1) == random.sum(1)).all()


def write_run(path, history, fine):
    path.mkdir(parents=True)
    for step, cm in history.items():
        rows = [dict(case=name, anatomy=dict(confusion_gt_rows_pred_columns=(cm if name == "SPIDER_175" else confusion()).tolist()))
                for name in ("SPIDER_001", *og.WATCH)]
        (path / f"valid_step_{step}.json").write_text(json.dumps(dict(teacher1=dict(cases=rows, upsample="offset_linear"))))
    with (path / "metrics.jsonl").open("w") as stream:
        for step in range(1, max(history) + 1):
            row = dict(kind="train", step=step, supervised_s1=1.0, reference_names=["a"], reference_indices=[step])
            if fine:
                row.update(supervised_s1=1.7, detail=dict(supervised_main=0.8))
            stream.write(json.dumps(row) + "\n")
        stream.write('{"kind": "tr')                       # cut off while the run is writing


def test_report(tmp_path):
    good, bad = confusion(), confusion({8: 7})
    write_run(tmp_path / "s/pct10/K0-6k-outlet", {500: good, 2000: good, 6000: bad}, True)
    write_run(tmp_path / "s/pct10/K0-6k", {500: bad}, False)
    write_run(tmp_path / "l/pct10/JOINT-pos-TA-K0", {2150: good, 6020: bad, 17200: good}, False)
    run = subprocess.run([sys.executable, str(ROOT / "tools/outlet_gap.py"), "--study", str(tmp_path / "s"),
                          "--long", str(tmp_path / "l")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    text = (tmp_path / "s/outlet_gap.md").read_text()
    assert "| 1–100 | 1.0000 | 0.8000 | -20.0% |" in text and "相同的比例 100.0%" in text
    level = -og.parts(bad)[2] / 4
    assert f"| 500 | {level:+.2f} | +0.00 | {level:+.2f} | 1 / 0 | +0.00 |" in text
    assert "K0-6k：只到第 500 步" in text and "### K0-long，2150 → 6020 步" in text
    assert text.count("T10 100→0") == 2
