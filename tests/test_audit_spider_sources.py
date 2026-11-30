"""Synthetic checks for the read-only SPIDER source audit."""
import json

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

from experiments import audit_spider_sources as a


def write(path, array, spacing=(0.6, 0.6, 3.3), origin=(0.0, 0.0, 0.0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    sitk.WriteImage(image, str(path))


def record(case, split, pid, raw_root, converted_root, slices, transpose=(0, 1, 2)):
    return {"case": case, "split": split, "patient_id": pid,
            "source_image": str(raw_root / "images" / f"{pid}_t2.mha"),
            "converted_image": str(converted_root / split / "image" / f"{case}.mha"),
            "verified_transform": {"transpose_zyx": list(transpose), "flip_axes_zyx": []},
            "sagittal_plan": {"canonical_shape": [slices, 8, 8]}}


@pytest.fixture
def dataset(tmp_path):
    raw_root, converted_root = tmp_path / "SPIDER", tmp_path / "mha"
    # Patient 7 (train, labelled): vertebrae 1-2, disc 201, canal 100, partial vertebra 103 on top.
    raw = np.zeros((4, 8, 8), np.uint8)
    raw[:, 6:8] = 1
    raw[:, 5] = 201
    raw[:, 3:5] = 2
    raw[:, 0:2] = 103
    raw[:, :, 0] = 100
    converted = raw.copy()
    converted[raw == 100] = 10
    converted[raw == 201] = 11
    converted[raw == 103] = 0          # the conversion dropped the partial vertebra
    write(raw_root / "images" / "7_t2.mha", np.zeros_like(raw))
    write(raw_root / "masks" / "7_t2.mha", raw)
    write(raw_root / "images" / "7_t1.mha", np.zeros_like(raw))
    write(raw_root / "masks" / "7_t1.mha", raw)          # identical, same grid
    write(converted_root / "train" / "label" / "SPIDER_001.mha", converted)
    # Patient 9 (valid): stored transposed; T1 on a shifted grid with a different mask.
    raw9 = np.zeros((4, 8, 8), np.uint8)
    raw9[:, 4:8] = 1
    write(raw_root / "images" / "9_t2.mha", np.zeros_like(raw9))
    write(raw_root / "masks" / "9_t2.mha", raw9)
    write(raw_root / "images" / "9_t1.mha", np.zeros_like(raw9), origin=(0.0, 0.6, 0.0))
    t1 = np.zeros_like(raw9)
    t1[:, 2:8] = 1
    write(raw_root / "masks" / "9_t1.mha", t1, origin=(0.0, 0.6, 0.0))
    write(converted_root / "valid" / "label" / "SPIDER_002.mha", raw9.transpose(1, 2, 0).copy())
    # Patient 11 (train, beyond the label budget): its masks must stay closed by default.
    write(raw_root / "images" / "11_t2.mha", np.zeros_like(raw9))
    write(raw_root / "masks" / "11_t2.mha", raw9)
    manifest = {"records": [record("SPIDER_001", "train", "7", raw_root, converted_root, 4),
                            record("SPIDER_002", "valid", "9", raw_root, converted_root, 4, (1, 2, 0)),
                            record("SPIDER_003", "train", "11", raw_root, converted_root, 4)]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (raw_root / "radiological_gradings.csv").write_text("Patient,IVD label,Pfirrman grade\n7,1,3\n7,2,4\n9,1,2\n")
    (tmp_path / "pairs.csv").write_text("run,case,class_id,class_name,pred_voxels,position\n"
                                        "A,SPIDER_001,3,3,50,above_top+1\nA,SPIDER_003,3,3,9,above_top+1\n")
    return tmp_path


def test_audit_reports_conversion_t1_and_spurious(dataset):
    out = dataset / "out"
    a.main(["--manifest", str(dataset / "manifest.json"), "--labelnum", "4",
            "--spurious-pairs", str(dataset / "pairs.csv"), "--output-dir", str(out)])
    report = json.loads((out / "report.json").read_text())
    assert report["labels_opened_for_cases"] == ["SPIDER_001", "SPIDER_002"]
    assert report["raw_to_converted_voxels"]["103"] == {"0": 56}
    cases = {c["case"]: c for c in report["cases"]}
    first = cases["SPIDER_001"]
    assert first["partial_vertebra_levels"] == [3] and first["converted_top_vertebra"] == 2
    assert first["unexpected_raw_labels"] == [103]
    assert first["t1_vs_t2_image_grid"]["same_grid"] and first["t1_vs_t2_mask"]["exact_equal"]
    second = cases["SPIDER_002"]
    assert "conversion_error" not in second and second["unexpected_raw_labels"] == []
    assert not second["t1_vs_t2_image_grid"]["same_grid"]
    assert second["t1_vs_t2_mask"]["resampled_to_t2_grid"]
    assert second["t1_vs_t2_mask"]["foreground_dice"] < 1
    assert not cases["SPIDER_003"]["masks_opened"] and "partial_vertebra_levels" not in cases["SPIDER_003"]
    grading = report["csv"]["radiological_gradings.csv"]
    assert grading["rows"] == 3 and grading["rows_per_patient"] == {"7": 2, "9": 1, "11": 0}
    assert report["csv"]["overview.csv"] is None
    pairs = report["spurious_pairs"]
    assert pairs[0]["raw_103_voxels"] == 56 and pairs[0]["raw_103_converted_to"] == {"0": 56}
    assert not pairs[1]["audited"]
    text = (out / "report.md").read_text()
    assert "outside 0-9/100/201-209" in text and "SPIDER_001" in text


def test_existing_output_is_refused(dataset):
    (dataset / "out").mkdir()
    with pytest.raises(SystemExit):
        a.main(["--manifest", str(dataset / "manifest.json"), "--output-dir", str(dataset / "out")])
