"""The outlet arm without its outlet must be the main network's own 224 prediction, and the parts must add up."""
from dataclasses import replace
import json

import numpy as np
import pytest

from levelkey.utils import file_hash, read_json, write_json
from test_detail_outlet import outlet_config
from test_smoke import workspace  # noqa: F401
from tools import outlet_bypass as ob


def test_bypass_end_to_end(workspace, monkeypatch):  # noqa: F811
    import torch
    import SimpleITK as sitk
    from levelkey.cli import score
    from levelkey.evaluation.scoring import aggregate, case_rows, tissue_and_confusion
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model, run_experiment
    tmp, data = workspace
    study, run = tmp / "s", tmp / "s/pct10/K0-6k-outlet"
    manifest = tmp / "geometry.json"
    write_json(manifest, {})
    cfg = replace(outlet_config(data, tmp), output_dir=str(run), max_steps=2, eval_every=2)
    run_experiment(cfg, "cpu")
    spacing = (4., .6, .6)
    monkeypatch.setattr(score, "verified_spacing", lambda *_: (spacing, None))
    load = load_model

    def strong_outlet(path, device):     # two steps leave a correction too small to change a label
        model, loaded, payload = load(path, device)
        loaded.context_geometry_manifest = str(manifest)
        with torch.no_grad():
            model.teachers[0].detail_outlet.head.bias.copy_(torch.tensor([0., 9., 9., 9.]))
        return model, loaded, payload
    monkeypatch.setattr("levelkey.training.engine.load_model", strong_outlet)
    model, loaded, _ = strong_outlet(run / "last.pt", "cpu")
    dataset, records = prepare_validation(loaded)
    indices = {name: i for i, name in enumerate(dataset.names)}

    def result(off):
        keep = model.teachers[0].detail_outlet
        model.teachers[0].detail_outlet = None if off else keep
        model.eval()
        cases = []
        for record in records:
            target = sitk.GetArrayFromImage(sitk.ReadImage(record["reference"]))
            volume = score.predict_case(model, dataset, indices, record, torch.device("cpu"), "teacher1",
                                        loaded.eval_batch_size)["offset_linear"]
            tissue, confusion = tissue_and_confusion(volume, target)
            cases.append(dict(case=record["case"], classes=case_rows(volume, target, spacing), tissue_dice=tissue,
                              confusion=np.asarray(confusion)))
        model.teachers[0].detail_outlet = keep
        return dict(comparison_protocol={}, network="teacher1", split="valid", upsample="offset_linear", step=2,
                    **aggregate(cases), cases=[{**c, "confusion": c["confusion"].tolist()} for c in cases])
    on, off = result(False), result(True)
    assert on["cases"] != off["cases"]
    for checkpoint in ("last", "best"):
        digest = file_hash(run / f"{checkpoint}.pt")
        for arm, values in (("K0-6k", off), ("K0-6k-outlet", on)):      # a control equal to the bypassed network
            write_json(study / f"evaluation/{checkpoint}_valid_offset_linear/pct10/{arm}/results.json",
                       dict(values, checkpoint_kind=checkpoint, checkpoint_sha256=digest))
    for _ in range(2):                   # the second call reads the stored result
        ob.main(["--study", str(study), "--device", "cpu"])
    stored = read_json(study / "evaluation/outlet_bypass/pct10_last.json")
    assert stored["cases"] == json.loads(json.dumps(off["cases"]))
    text = (study / "outlet_bypass.md").read_text()
    assert text.count("按预设规则") == 1 and "+0.00 [+0.00, +0.00]，0 / 0 |" in text
    # a prediction that this machine cannot reproduce is refused
    (study / "evaluation/outlet_bypass/pct10_last.json").unlink()
    path = study / "evaluation/last_valid_offset_linear/pct10/K0-6k-outlet/results.json"
    broken = read_json(path); broken["cases"][0]["confusion"][0][0] += 1
    write_json(path, broken)
    with pytest.raises(ValueError, match="does not reproduce"):
        ob.main(["--study", str(study), "--device", "cpu"])
