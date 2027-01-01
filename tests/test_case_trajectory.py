"""Known per-validation histories must come back as the right state, destination and difference."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import case_trajectory as ct  # noqa: E402

STEPS = [430 * k for k in range(1, 9)]              # second half = the last four


def confusion(moves):
    """100 GT voxels for classes 7, 8, 18; ``moves`` sends a whole class elsewhere."""
    cm = np.zeros((20, 20), np.int64)
    cm[0, 0] = 1000
    for c in (7, 8, 18):
        cm[c, moves.get(c, c)] = 100
    return cm


def write_run(path, history, upsample=None):
    path.mkdir(parents=True)
    for step, moves in zip(STEPS, history):
        rows = [dict(case=name, classes=[], anatomy=dict(confusion_gt_rows_pred_columns=confusion(m).tolist()))
                for name, m in (("SPIDER_160", moves), ("SPIDER_001", {}))]
        network = dict(cases=rows, **({"upsample": upsample} if upsample else {}))
        (path / f"valid_step_{step}.json").write_text(json.dumps(dict(teacher1=network)))


@pytest.mark.parametrize("lost, state", [
    ([0, 0, 0], "held"), ([1, 1, 1], "lost"), ([0, 1, 1], "dropped"), ([1, 0, 0], "recovered"),
    ([0, 1, 0], "flips"), ([1, 0, 1], "flips")])
def test_states(lost, state):
    assert ct.classify([bool(v) for v in lost]) == state


def test_destination_codes():
    assert ct.destination(confusion({}), 8) == "="
    assert ct.destination(confusion({8: 0}), 8) == "b"
    assert ct.destination(confusion({8: 7}), 8) == "-"
    assert ct.destination(confusion({8: 9}), 8) == "+"
    assert ct.destination(confusion({8: 10}), 8) == "x"      # canal has a neighbouring id, not a neighbouring level
    assert ct.destination(confusion({18: 8}), 18) == "x"


def test_report(tmp_path):
    ok, bg, down = {}, {18: 0}, {8: 7}
    write_run(tmp_path / "pct10/BASE", [ok, ok, ok, ok, ok, bg, ok, ok])
    write_run(tmp_path / "pct10/ARM", [ok, ok, ok, ok, ok] + [{**bg, **down}] * 3, "offset_linear")
    scored = tmp_path / "evaluation/last_valid_offset_linear/pct10/ARM"
    scored.mkdir(parents=True)
    (scored / "results.json").write_text(json.dumps(dict(cases=[
        dict(case="SPIDER_160", confusion=confusion({18: 0, 8: 7}).tolist())])))
    run = subprocess.run([sys.executable, str(ROOT / "tools/case_trajectory.py"), "--study", str(tmp_path),
                          "--pair", "BASE=ARM", "--watch", "SPIDER_160:8,18"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    text = (tmp_path / "evaluation/case_trajectory/report.md").read_text()
    assert "| BASE -> ARM | SPIDER_160 T10 | held 0/4 | dropped 3/4 | base holds it, arm does not: compatible" in text
    assert "| BASE -> ARM | SPIDER_160 T10/T11 | flips 1/4 | dropped 3/4 | base loses it too: fluctuation" in text
    assert "ARM   Dice 9999|9000" in text and "goes ====|=---" in text and "goes ====|=bbb" in text
    assert "T11 100 (score)" in text and "T10/T11 100 (training validation)" in text
    # Last step: T11 keeps 100 of 300 voxels -> Dice 2/3, T10 and the disc 0: case mean 22.22 against 100, two cases.
    assert "| ARM - BASE (upsample differs) | -38.89 |" in text and text.rstrip().endswith("| 0/4 | +0.00 |")
    assert len((tmp_path / "evaluation/case_trajectory/trajectory.csv").read_text().splitlines()) == 1 + 2 * 2 * 8


def test_reading_between_the_thresholds_is_undecided():
    row = lambda lost: dict(lost=lost, n=20)
    assert ct.verdict(row(2), row(15)).endswith("module effect")
    assert ct.verdict(row(3), row(20)) == "undecided"
    assert ct.verdict(row(0), row(14)) == "undecided"
    assert ct.verdict(row(5), row(20)).endswith("fluctuation")
    assert ct.verdict(row(20), row(0)) == "arm holds it"


def test_run_elsewhere_and_missing_run(tmp_path):
    write_run(tmp_path / "a/pct10/BASE", [{}] * 8)
    write_run(tmp_path / "b/pct10/ARM", [{8: 0}] * 8)
    run = subprocess.run([sys.executable, str(ROOT / "tools/case_trajectory.py"), "--study", str(tmp_path / "a"),
                          "--pair", "BASE=ARM", "--pair", "BASE=GONE", "--watch", "SPIDER_160:8",
                          "--run", f"ARM={tmp_path / 'b/pct10/ARM'}"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "| BASE -> ARM | SPIDER_160 T10 | held 0/4 | lost 4/4 | base holds it" in run.stdout
    assert "SKIPPED GONE: no such folder" in run.stdout and "BASE -> GONE" not in run.stdout


def test_class_without_ground_truth_is_refused(tmp_path):
    write_run(tmp_path / "pct10/BASE", [{}] * 8)
    write_run(tmp_path / "pct10/ARM", [{}] * 8)
    run = subprocess.run([sys.executable, str(ROOT / "tools/case_trajectory.py"), "--study", str(tmp_path),
                          "--pair", "BASE=ARM", "--watch", "SPIDER_160:9"], capture_output=True, text=True)
    assert run.returncode and "no GT voxels of class 9" in run.stderr
