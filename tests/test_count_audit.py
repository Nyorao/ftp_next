"""tools/count_audit.py on synthetic spines."""
import json

import numpy as np
import pytest
import SimpleITK as sitk

from levelkey.utils import write_json
from tests.test_field_check import make_case
from tools import count_audit
from tools.case_count import RULE, count_case


def test_rule_zero_is_the_rule_already_run():
    assert count_audit.RULES[0] == RULE


def test_simulated_errors():
    truth = make_case(4)[1].transpose(0, 2, 1)
    assert np.array_equal(count_audit.disturbed(truth, "clean", 0), truth)
    repeat = count_audit.disturbed(truth, "repeat", 0)
    assert (repeat[truth == 4] == 3).all() and (repeat[truth == 3] == 3).all() and (repeat[truth == 12] == 12).all()
    assert (repeat[::2][truth[::2] == 14] == 3).all() and (repeat[1::2][truth[1::2] == 14] == 13).all()
    assert (count_audit.disturbed(truth, "jump", 0)[truth == 3] == 6).all()
    missing = count_audit.disturbed(truth, "missing", 0)
    assert 0 < (missing != truth).sum() < 0.3 * (truth > 0).sum() and not missing[missing != truth].any()


def test_canal_rule_leaves_other_slices_without_votes():
    truth = make_case(4)[1].transpose(0, 2, 1)
    counted, audit = count_case(truth, (1.0, 1.0), rule=dict(RULE, canal=True))
    shows = (truth == 10).any((1, 2))
    assert shows.any() and not shows.all()
    assert np.array_equal((counted > 0).any((1, 2)), shows) and np.array_equal([bool(a) for a in audit], shows)


def test_faults_name_the_cut_vertebra_and_the_start():
    row = lambda true, counted, y: dict(slice=0, true=true, counted=counted, canal=True, size=9, height=8.0, centre=[y, 0.0])
    rows = [row(1, 3, 90.0), row(1, 5, 80.0), row(2, 6, 75.0), row(4, 10, 60.0)]
    faults = count_audit.first_faults(rows, 10.0)
    assert [(f["kind"], f["off"]) for f in faults] == [("start", 2), ("one vertebra cut", 2), ("too many steps", 2)]


@pytest.mark.parametrize("clean,worst,usable", [(99, 95, True), (97, 95, False), (99, 80, False)])
def test_choice(clean, worst, usable):
    shares = [dict(case=c, condition=k, rule=n, right=(clean if c == "a" else worst if k == "jump" else clean) - 5 * (n not in (3, 7)))
              for n in range(len(count_audit.RULES)) for k in count_audit.CONDITIONS for c in ("a", "b")]
    assert count_audit.choose(shares)[:2] == (3, usable)


def test_runs_on_labelled_training_cases_only(tmp_path):
    folder = tmp_path / "mha/train/label"
    folder.mkdir(parents=True)
    for seed in (1, 4, 8):
        image = sitk.GetImageFromArray(np.moveaxis(make_case(seed)[1], 0, 2))
        image.SetSpacing((4.0, 1.0, 1.0))
        sitk.WriteImage(image, str(folder / f"SPIDER_{seed:03d}.mha"))
    write_json(tmp_path / "pct10.json", dict(labeled_cases=["SPIDER_001", "SPIDER_004"]))
    command = ["--root-path", str(tmp_path / "slice_png_order"), "--labeled-split", str(tmp_path / "pct10.json"),
               "--output", str(tmp_path / "out"), "--workers", "1"]
    count_audit.main(command)
    result = json.loads((tmp_path / "out/result.json").read_text())
    assert result["cases"] == ["SPIDER_001", "SPIDER_004"] == sorted({r["case"] for r in result["shares"]})
    assert result["table"][0]["clean"] == 100 and "Chosen" in (tmp_path / "out/report.md").read_text()
    with pytest.raises(SystemExit):
        count_audit.main(command)
