"""Duplicate, shifted and lost top levels are told apart, and the start of the final loss is found."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import top_duplicates as td  # noqa: E402


def confusion(moves=(), classes=(6, 7, 8, 10, 17, 18)):
    """100 voxels per class; ``moves`` = {class: {destination: voxels}}, the rest stays."""
    cm = np.zeros((20, 20), np.int64)
    cm[0, 0] = 1000
    for c in classes:
        cm[c, c] = 100
    for c, to in dict(moves).items():
        for k, n in to.items():
            cm[c, k] += n
            cm[c, c] -= n
    return cm


def test_states():
    assert set(td.states(confusion()).values()) == {"="} and 10 not in td.states(confusion())
    found = td.states(confusion({8: {7: 46, 0: 54}, 18: {0: 90, 17: 10}}))
    assert (found[8], found[7], found[18], found[17]) == ("d", "=", "b", "=")
    found = td.states(confusion({8: {7: 90}, 7: {6: 90}, 6: {5: 90}}))      # the whole chain one level down
    assert [found[c] for c in (6, 7, 8)] == ["s", "s", "s"]
    found = td.states(confusion({8: {5: 90}, 7: {5: 90}}))                  # one number twice, right for neither
    assert (found[7], found[8]) == ("s", "s")
    assert td.states(confusion({18: {8: 95}}))[18] == "b"                   # a disc called vertebra has no disc number


@pytest.mark.parametrize("line, index", [("==dd", 2), ("d=d", 2), ("dd", 0), ("=d=", None), ("=db", None)])
def test_onset(line, index):
    assert td.onset(line) == index


def test_report(tmp_path):
    good, bad = confusion(), confusion({8: {7: 90}, 18: {0: 100}})
    histories = {("43", "JOINT-pos-TA-K0"): [good, good, bad, bad], ("43", "MT"): [bad] * 4,
                 ("44", "JOINT-pos-TA-K0"): [good, bad, good, good], ("44", "MT"): [good] * 4}
    for (seed, arm), history in histories.items():
        folder = tmp_path / seed / "pct10" / arm
        folder.mkdir(parents=True)
        for k, cm in enumerate(history, 1):
            cases = [dict(case=c, anatomy=dict(confusion_gt_rows_pred_columns=m.tolist()))
                     for c, m in (("SPIDER_175", cm), ("SPIDER_001", confusion(classes=(5, 6, 10, 16))))]
            (folder / f"valid_step_{430 * k}.json").write_text(json.dumps(dict(teacher1=dict(cases=cases))))
    td.main(["--study", f"43={tmp_path / '43'}", "--study", f"44={tmp_path / '44'}", "--output-dir", str(tmp_path / "out")])
    data = json.loads((tmp_path / "out/top_duplicates.json").read_text())
    row = data["JOINT-pos-TA-K0-43"]["cases"]["SPIDER_175"]
    assert row["vertebra_states"] == "==dd" and row["disc_states"] == "==bb" and row["since"] == 1290 and row["learned"]
    assert row["cost"] == pytest.approx((100 - 200 * 10 / 110 + 100) / 6)
    assert not data["MT-43"]["cases"]["SPIDER_175"]["learned"] and data["MT-43"]["cases"]["SPIDER_175"]["since"] == 430
    assert data["JOINT-pos-TA-K0-44"]["cases"]["SPIDER_175"]["since"] is None
    text = (tmp_path / "out/top_duplicates.md").read_text()
    assert "| JOINT-pos-TA-K0 | 43 | 2 | 1（175） | 1（175） | 0 | 1 |" in text
    assert "| MT | 43 | 2 | 1（175） | 0 | 1（175） | 1 |" in text
    assert "seed 44：先学会后丢 0 例，不到 3 例。" in text and "SPIDER_001" not in text
