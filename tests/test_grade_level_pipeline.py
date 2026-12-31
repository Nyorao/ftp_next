"""Build, audit and replay a grade table on a drawn study with real files: axes, isolation, sealing, readings. CPU.

The volumes, PNG slices and the geometry manifest are real files that pass verify_dataset_geometry. The snapshot
network is a tiny one after four steps; where the test needs sensible labels, its predictions are replaced by the
drawn labels, in one case shifted by one level on most slices. Says nothing about SPIDER.
"""
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import SimpleITK as sitk
import torch

from levelkey.config import load_config
from levelkey.utils import file_hash, read_json, write_json
from scripts import build_grade_cache as build
from test_grade_level import write_csv
from test_grade_level_training import everywhere
from test_level_order import spine
from test_level_pseudo import shifted_slices
from test_smoke import CONFIG_DIR, shrink
from tools import audit_grade_level as audit
from tools import grade_level as gl
from tools import replay_grade_level as replay
from tools.level_pseudo import ACCEPTED

SIZE = 160
SLICES, TRAIN, SHIFTED, BAD_HEADER, NO_CHAIN, NO_ROWS = 9, 14, "SPIDER_007", "SPIDER_005", "SPIDER_009", "SPIDER_010"
CASES = [f"SPIDER_{i:03}" for i in range(2, TRAIN + 1)]                 # SPIDER_001 is the labelled one


def paint(labels, rows, rng):
    """Discs, end plates and bodies whose brightness shows the gradings."""
    image = np.full(labels.shape, 20.0)
    image[(labels > 0) & (labels < 10)] = 90
    image[labels == 10] = 250
    index = np.indices(labels.shape)
    for level, row in rows.items():
        disc = labels == 10 + level
        top, bottom, left = index[1][disc].min(), index[1][disc].max(), index[2][disc].min()
        image[disc] = 170 - 25 * row[7] + 40 * row[4] * (index[2][disc] > left + 16)
        band = lambda low, high: (labels > 0) & (labels < 10) & (index[2] < left + 45) & (index[1] >= low) & (index[1] < high)
        image[band(top - 6, top)] += 50 * row[0]
        image[band(bottom + 1, bottom + 7)] += 50 * row[1]
        image[band(top - 20, top - 6)] += 30 * row[3]
    image += rng.normal(0, 3, image.shape)
    image[:, 0, 0], image[:, 0, 1] = 0, 255                             # fixes the per-slice gray range of the converter
    return image.clip(0, 255).round().astype(np.int16)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    from levelkey.inference.predictor import legacy_gray8, image_geometry
    from levelkey.training.engine import run_experiment
    import hashlib
    tmp = tmp_path_factory.mktemp("grades")
    spider = tmp / "spider"
    png, mha, records, csv_rows, truth = spider / "slice_png_order", spider / "mha", [], [], {}
    rng = np.random.default_rng(0)
    for i in range(1, TRAIN + 3):
        case, split = f"SPIDER_{i:03}", "train" if i <= TRAIN else ("valid", "test")[i - TRAIN - 1]
        labels = spine(slices=SLICES)
        rows = {}
        for level in range(1, 8):
            flags = rng.integers(0, 2, 7)
            grade = int(rng.integers(1, 6))
            flags[5] = grade >= 4
            rows[level] = [*flags.tolist(), grade]
        image, truth[case] = paint(labels, rows, rng), labels
        if case != NO_ROWS:
            csv_rows += [[100 + i, level, *row] for level, row in rows.items()]
        for folder, array in (("image", image), ("label", labels.astype(np.uint8))):
            (png / split / folder).mkdir(parents=True, exist_ok=True)
            (mha / split / folder).mkdir(parents=True, exist_ok=True)
            volume = sitk.GetImageFromArray(array[:, ::-1].transpose(1, 2, 0))          # z up, y back, x = slice
            volume.SetSpacing((4., 1., 1.))
            verified = image_geometry(volume)
            if case == BAD_HEADER:
                volume.SetSpacing((1., 1., 4.))
            sitk.WriteImage(volume, str(mha / split / folder / f"{case}.mha"))
            for s, plane in enumerate(array):
                stored = legacy_gray8(plane) if folder == "image" else plane.astype(np.uint16)
                Image.fromarray(stored).save(png / split / folder / f"{case}_{s}_{SLICES}.png")
            if folder == "image":
                records.append(dict(case=case, split=split, source_image=str(spider / "images" / f"{case}.mha"), patient_id=str(100 + i), converted_image=str(mha / split / "image" / f"{case}.mha"),
                    converted_image_array_sha256=hashlib.sha256(sitk.GetArrayFromImage(volume).tobytes()).hexdigest(), verified_geometry=verified,
                    metadata_fields_requiring_correction=["spacing_xyz_mm"] if case == BAD_HEADER else []))
    write_json(spider / "spider_image_geometry_manifest.json", dict(records=records))
    write_csv(spider / "radiological_gradings.csv", csv_rows)
    group = tmp / "study/pct10"
    cfg = replace(shrink(load_config(CONFIG_DIR / "reference_joint/seed43/JOINT-pos-TA.yaml"), png, group / "JOINT-pos-TA-K0"),
                  image_size=SIZE, labelnum=SLICES, max_samples=TRAIN * SLICES, labeled_cases=("SPIDER_001",), max_steps=8, eval_every=8,
                  checkpoint_every=4)
    group.mkdir(parents=True)
    cfg = _assets(cfg, group, spider / "spider_image_geometry_manifest.json")
    run_experiment(cfg, "cpu", stop_after=4)
    split = read_json(group / "JOINT-pos-TA-K0/split.json")
    write_json(spider / "splits/pct10.json", {k: split[k] for k in ("labeled_cases", "labeled_files", "unlabeled_files")})
    return dict(tmp=tmp, spider=spider, run=group / "JOINT-pos-TA-K0", cfg=cfg, truth=truth)


def _assets(cfg, group, manifest):
    """prepare_assets of test_smoke.py, but with the real geometry manifest."""
    from levelkey.cli.build_cache import main as build_cache, source_base
    from levelkey.training.engine import run_experiment
    from test_smoke import write_config
    cfg = replace(cfg, reference_teacher=str(group / "A/last.pt"), reference_cache=str(group / "cache"), context_geometry_manifest=str(manifest))
    run_experiment(replace(source_base(cfg), output_dir=str(group / "A"), max_steps=1, eval_every=1, checkpoint_every=0), "cpu")
    build_cache(["--config", str(write_config(cfg, group / "cache.yaml")), "--device", "cpu"])
    return cfg.validate()


def network_grid(labels):
    """Upright native labels -> the training grid as the dataset reads it, [slice, AP, SI]."""
    from torch.nn import functional as F
    return F.interpolate(torch.from_numpy(labels.transpose(0, 2, 1).copy())[:, None].float(), size=(SIZE, SIZE), mode="nearest")[:, 0].numpy().astype(np.uint8)


def predicted(case, truth):
    label = truth[case]
    if case == SHIFTED:
        label = shifted_slices(label, range(1, 7))
    if case == NO_CHAIN:
        label = np.where(label == 10, 0, label)
    return network_grid(label)


@pytest.fixture(scope="module")
def table(study):
    """S built while every hidden label and every valid and test file is out of reach."""
    spider, away = study["spider"], study["tmp"] / "away"
    hidden = [spider / "mha/train/label", spider / "mha/valid", spider / "mha/test", spider / "slice_png_order/valid",
              spider / "slice_png_order/test", spider / "slice_png_order/train/label"]
    away.mkdir()
    for i, path in enumerate(hidden):
        path.rename(away / str(i))
    patch = pytest.MonkeyPatch()
    patch.setattr(build, "snapshot_labels", lambda run, checkpoint, device, cases: (
        (c, predicted(c, study["truth"]), np.ones((SLICES, SIZE, SIZE), bool)) for c in cases))
    out = study["tmp"] / "tables/seed43"
    try:
        summary = build.main(["--run", str(study["run"]), "--checkpoint", "step_4.pt", "--output-dir", str(out), "--device", "cpu"])
    finally:
        patch.undo()
        for i, path in enumerate(hidden):
            (away / str(i)).rename(path)
    return out, summary


def test_table_proposes_the_neighbour_for_the_shifted_case_only(study, table):
    out, summary = table
    proposals = read_json(out / "S/proposals.json")["proposals"]
    assert set(summary) == {"S", "S-shuffle"} and list(summary["S"]["active"]) == [SHIFTED]
    p = proposals[SHIFTED]
    assert p["start"] == 1 and p["offset"] == -1 and .5 < p["support"] <= 1 and p["alpha"] == pytest.approx(p["support"] - .5)
    assert proposals[NO_CHAIN]["reason"].startswith("no chain") and proposals[NO_ROWS]["reason"].startswith("no complete grading")
    manifest, truth = read_json(out / "S/manifest.json"), network_grid(study["truth"][SHIFTED])
    assert {n.rsplit("_", 2)[0] for n, d in manifest["slices"].items() if d} == {SHIFTED}
    for s in range(1, 7):                                              # maps are in the network's axes: alt is the hidden label
        with np.load(out / f"S/maps/{SHIFTED}_{s}_{SLICES}.png.npz") as saved:
            used = saved["alpha"] > 0
            assert used.sum() > 300 and (saved["alt"][used] == truth[s][used]).mean() > .98
    assert all(manifest["slices"][f"{SHIFTED}_{s}_{SLICES}.png"] is None for s in (0, 7, 8))      # already another class than the vote
    text = json.dumps(proposals) + json.dumps(manifest)
    assert not any(word in text for word in ("true_start", "false_alarm", "limit", "dice", "truth"))


def test_image_stage_uses_the_verified_spacing(table):
    out, _ = table
    cases, manifest = read_json(out / "image/cases.json"), read_json(out / "image/manifest.json")
    assert manifest["header_spacing_wrong"] == [BAD_HEADER]
    for case in CASES:
        assert cases[case]["spacing_mm"] == pytest.approx([4, 330 / SIZE, 140 / SIZE])
    assert cases[CASES[0]]["start"] == 0 and len(cases[CASES[0]]["discs"]) == 7 and cases[CASES[0]]["discs"][2]["slices"] == [3, 4, 5]


def test_folders_are_sealed_and_never_rewritten(study, table):
    out, _ = table
    args = ["--run", str(study["run"]), "--checkpoint", "step_4.pt", "--output-dir", str(out), "--device", "cpu"]
    with pytest.raises(FileExistsError, match="never rewritten"):
        build.main(args)
    assert not (out / "S/scores.npz").stat().st_mode & 0o222
    copy = study["tmp"] / "copy"
    shutil.copytree(out, copy)
    path = copy / "S/proposals.json"
    path.chmod(0o644)
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="changed after it was sealed"):
        build.opened(copy / "S")


def test_text_tables_share_folds_donors_and_missing_rows(study, table, monkeypatch):
    from tools import disc_prompts
    out, _ = table
    copy, seen = study["tmp"] / "text", []
    shutil.copytree(out / "image", copy / "image")

    def encode(hub, sentences):
        seen.extend(sentences)
        rng = np.random.default_rng(len(sentences))
        return torch.from_numpy(rng.normal(size=(len(sentences), 512))).float(), dict(truncated=0, weights_sha256="w")
    monkeypatch.setattr(disc_prompts, "encode_sentences", encode)
    build.main(["--run", str(study["run"]), "--checkpoint", "step_4.pt", "--output-dir", str(copy), "--representations", "T"])
    assert seen and not any("SPIDER" in s or "level" in s.lower() for s in seen)
    s, t = (read_json(p / "proposals.json") for p in (out / "S", copy / "T"))
    assert s["cases"] == t["cases"] and s["folds"] == t["folds"] and s["partners"] == t["partners"]
    assert all(f["rank"] >= 8 and 0 < f["explained"] <= 1 for f in t["fits"])


def test_snapshot_teacher_labels_equal_the_earlier_inference(study):
    from tools.level_consistency import pseudo_confusions
    old = {}
    pseudo_confusions(study["run"], "step_4", "cpu", 1, lambda case, gt, label, accepted, _: old.update({case: (label, accepted)}))
    (case, label, accepted), = build.snapshot_labels(study["run"], "step_4.pt", torch.device("cpu"), CASES[:1])
    assert case in old and np.array_equal(label, old[case][0]) and np.array_equal(accepted, old[case][1])


def test_wrong_runs_are_refused(study, tmp_path):
    split = read_json(study["spider"] / "splits/pct10.json")
    write_json(tmp_path / "other.json", dict(split, unlabeled_files=split["unlabeled_files"][1:]))
    with pytest.raises(ValueError, match="declared budget"):
        build.check_run(study["run"], "step_4.pt", tmp_path / "other.json")
    assert build.check_run(study["run"], "step_4.pt")[2] == 4
    with pytest.raises(Exception):
        build.check_run(study["run"].parent / "A", "last.pt")


def test_audit_reads_the_table_and_changes_nothing(study, table):
    out, _ = table
    before = {p: file_hash(p) for p in out.rglob("*") if p.is_file()}
    result = audit.main(["tables", "--table", str(out), "--output-dir", str(study["tmp"] / "audit")])
    assert before == {p: file_hash(p) for p in out.rglob("*") if p.is_file()}
    seed = result["seeds"]["43"]
    assert seed["shifted"] == {SHIFTED: 1} and seed["header_spacing_wrong"] == [BAD_HEADER]
    s = seed["tables"]["S"]
    assert s["hard"]["fixed"] == [SHIFTED] and not s["hard"]["broken"] and s["hard"]["text_wrong"] < s["hard"]["vote_wrong"]
    soft = s["soft"]
    assert soft["delta"] > 0 and soft["to_wrong"] == 0 and soft["cases"] == 1 and soft["top_case"] == SHIFTED and soft["without_top"] == 0
    # The reversed direction moves a wrong number to another wrong number: no gain, no loss.
    assert soft["opposite"] == 0 and set(s["rules"]["controls"]) == {"usual", "other", "levels"} and len(s["rules"]["curve"]) == 11
    assert "rules" not in seed["tables"]["S-shuffle"] and all(v is None for v in result["decision"]["T"].values())
    with pytest.raises(ValueError, match="must not write"):
        audit.main(["tables", "--table", str(out), "--output-dir", str(out / "audit")])
    # Other hidden labels change the judgement and never the table.
    label = study["spider"] / "slice_png_order/train/label"
    keep = {p: p.read_bytes() for p in label.glob(f"{SHIFTED}_*.png")}
    for p in keep:
        Image.fromarray(shifted_slices(np.asarray(Image.open(p)).astype(np.int64)[None], (0,))[0].astype(np.uint16)).save(p)
    try:
        other = audit.main(["tables", "--table", str(out), "--output-dir", str(study["tmp"] / "audit2")])
    finally:
        for p, data in keep.items():
            p.write_bytes(data)
    assert other["seeds"]["43"]["tables"]["S"]["soft"]["delta"] < 0
    assert before == {p: file_hash(p) for p in out.rglob("*") if p.is_file()}


def test_history_shows_both_spacings(study):
    run = study["run"]
    folder = study["tmp"] / "pseudo_labels/pct10-JOINT-pos-TA-K0-43-last"
    folder.mkdir(parents=True)
    write_json(folder / "source.json", dict(checkpoint=file_hash(run / "last.pt")))
    for case in CASES:
        np.savez_compressed(folder / f"{case}.npz", labels=predicted(case, study["truth"]).transpose(0, 2, 1) + np.uint8(ACCEPTED))
    result = audit.main(["history", "--study", f"43={run.parents[1]}", "--labels", str(folder.parent), "--checkpoints", "last",
                         "--output-dir", str(study["tmp"] / "history")])
    assert result["header_spacing_wrong"] == [BAD_HEADER] and set(result["rows"]) == {"last/43/label header", "last/43/verified image"}
    assert result["rows"]["last/43/verified image"]["hard"]["fixed"] == [SHIFTED]


def test_replay_counts_real_batches_and_updates_nothing(study, table):
    out, _ = table
    idle = replay.main(["--table", str(out), "--device", "cpu", "--batches", "1", "--output", str(study["tmp"] / "replay_idle.json")])
    assert idle["batches"] == 1 and idle["first_step"] == 5 and idle["model_unchanged"]
    assert "没有任何像素激活" in (study["tmp"] / "replay_idle.md").read_text() or idle["active_pixels"]
    busy = study["tmp"] / "busy"
    shutil.copytree(out / "image", busy / "image")
    manifest, rng = read_json(out / "S/manifest.json"), np.random.default_rng(0)
    (busy / "S/maps").mkdir(parents=True)
    for name in manifest["slices"]:                                     # a proposal on every pixel, so that some must act
        path = busy / f"S/maps/{name}.npz"
        np.savez_compressed(path, **dict(zip(("base", "alt", "alpha"), everywhere(SIZE, rng, .4))))
        manifest["slices"][name] = file_hash(path)
    write_json(busy / "S/manifest.json", manifest)
    result = replay.main(["--table", str(busy), "--device", "cpu", "--batches", "2", "--output", str(study["tmp"] / "replay.json")])
    t = result["totals"]
    assert t["proposed"] == t["teacher_already_alt"] + t["teacher_elsewhere"] + t["not_anchored"] + t["usable"]
    assert result["active_pixels"] > 0 and result["mean_gradient_change"] > 0 and 0 < result["mean_alpha_weight_share"] < .5
    assert sum(result["active_cases"].values()) == t["active"] == t["active_up"] + t["active_down"]


def test_the_sealed_table_trains(study, table):
    from levelkey.training.engine import run_experiment
    out, _ = table
    cfg = replace(study["cfg"], output_dir=str(study["tmp"] / "S-run"), grade_level="S", grade_cache=str(out / "S"),
                  grade_cache_sha256=file_hash(out / "S/manifest.json"), grade_start_step=4, max_steps=5, eval_every=5, checkpoint_every=0)
    assert run_experiment(cfg, "cpu")["status"] == "completed"
    rows = [json.loads(line) for line in (Path(cfg.output_dir) / "metrics.jsonl").read_text().splitlines()]
    assert [("grade" in r) for r in rows if r["kind"] == "train"] == [False] * 4 + [True]


# ---------------------------------------------------------- pure readings ---

def test_soft_target_counts_mass_not_cases():
    row = lambda pixels, right=0., wrong=0., neither=0.: dict(pixels=pixels, right=right, wrong=wrong, neither=neither, opposite=0.)
    out = audit.soft_target({"a": row(100, right=40.), "b": row(100, wrong=10.), "c": row(200), "d": row(100, neither=5.)})
    assert out["delta"] == pytest.approx(100 * 30 / 500) and out["cases"] == 3 and out["both_wrong"] == pytest.approx(1)
    assert out["top_case"] == "a" and out["without_top"] == pytest.approx(-100 * 10 / 400)
    assert out["worst_case"] == "b" and out["worst_change"] == -10 and (out["helped"], out["harmed"]) == (1, 1)
    assert audit.soft_target({"a": row(0)})["delta"] == 0


def test_decision_needs_every_condition_in_both_seeds():
    def seed(s=.1, t=.2, shuffled=.0, passed=True):
        table = lambda d: {"soft": {"delta": d}, "rules": {"passed": passed}}
        return {"tables": {"S": table(s), "T": table(t), "T-shuffle": table(shuffled)}}
    active = {(s, k): 5 for s in ("43", "44") for k in ("S", "T")}
    good = {"43": seed(), "44": seed()}
    done = lambda seeds, replays=active: {k: all(v is True for v in c.values()) for k, c in audit.decide(seeds, replays).items()}
    assert done(good) == {"S": True, "T": True}
    assert done({"43": seed(), "44": seed(s=-.1)}) == {"S": False, "T": True} and done({"43": seed(), "44": seed(t=.05)})["T"] is False
    assert done({"43": seed(), "44": seed(passed=False)}) == {"S": False, "T": False}
    assert done(good, {}) == {"S": False, "T": False} and done({"43": seed()}) == {"S": False, "T": False}
    assert None in audit.decide(good, {})["S"].values()
    assert done(good, {**active, ("44", "S"): 0})["S"] is False


def test_grading_rules_leave_real_shifts_undecided_without_any():
    from test_level_grades import patients
    measured, findings, truth = patients(np.random.default_rng(0), count=20, noise=1.0)
    out = gl.cross_scores({c: x for c, (x, _) in measured.items()}, dict.fromkeys(measured, 0), findings)
    row = audit.grading_rules(out["cases"], out["scores"], dict.fromkeys(measured, 0), truth)
    assert list(row["checks"].values())[:3] == [True] * 3 and list(row["checks"].values())[3] is None and not row["passed"]
