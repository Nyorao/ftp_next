"""tools/relation_query.py: relation scores, control arms, rule, and one tiny run of the whole command."""
import json
import shutil
import sys
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import pytest
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import edge_refiner as er  # noqa: E402
from tools import relation_query as rq  # noqa: E402


def sentences(seed=0):
    """Like BiomedCLIP: a large common direction plus small differences."""
    rng = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(1, 64, generator=rng) * 3 + torch.randn(4, 64, generator=rng), dim=1)


def model(kind, seed=0):
    torch.manual_seed(seed)
    return er.build_model(1, 8, rq.query_payload(kind, sentences(), seed))


def column(*rows):
    """Tissue maps [1, 4, 60, 40] of horizontal slabs (tissue, first row, last row + 1)."""
    tissue = torch.zeros(60, 40, dtype=torch.long)
    for value, first, last in rows:
        tissue[first:last] = value
    return torch.nn.functional.one_hot(tissue, 4).permute(2, 0, 1).float()[None]


def test_all_arms_start_from_the_same_unet_and_change_nothing():
    plain = model("plain").state_dict()
    coarse, image = column((1, 5, 25), (3, 28, 38)), torch.randn(1, 1, 60, 40)
    for kind in rq.ARMS:
        network = model(kind)
        state = network.state_dict()
        assert all(torch.equal(state[k], v) for k, v in plain.items())
        logits = er.refined_logits(network, image, coarse, torch.tensor([-1]))
        assert torch.equal(logits.argmax(1), coarse.argmax(1))


def test_banks_of_the_control_arms():
    text, mismatched, learned = (rq.query_payload(k, sentences(), 0)["bank"] for k in ("text", "mismatched", "learned"))
    assert torch.allclose(text.norm(dim=1), torch.ones(4)) and torch.equal(mismatched, text[[0, 2, 1, 3]])
    assert not torch.allclose(learned, text) and rq.query_payload("plain", sentences(), 0) is None
    subjects = [("disc lies" in s) for s in rq.SENTENCES]
    assert subjects == [True, False, True, False]                                   # true pairs: disc and vertebra
    assert [subjects[i] for i in rq.MISMATCH] == [True, True, False, False]          # wrong pairs: same structure
    trainable = {k: "bank" in dict(model(k).named_parameters()) for k in ("text", "mismatched", "one_side", "learned")}
    assert trainable == {"text": False, "mismatched": False, "one_side": False, "learned": True}
    with pytest.raises(ValueError, match="same vector"):
        rq.unit_bank(torch.ones(4, 8))


def test_one_sided_mean_matches_a_direct_loop():
    x = torch.randn(1, 2, 9, 7)
    for down in (False, True):
        out = rq.one_sided_mean(x, 3, 3, down)
        for r, c in ((0, 0), (4, 3), (8, 6)):
            rows = [i for i in (range(r, r + 4) if down else range(r - 3, r + 1)) if 0 <= i < 9]
            cols = [j for j in range(c - 1, c + 2) if 0 <= j < 7]
            assert torch.allclose(out[0, :, r, c], x[0][:, rows][:, :, cols].sum((1, 2)) / 12, atol=1e-6)


def test_scores_need_both_structures_in_the_right_order():
    network, x = model("text"), torch.randn(1, 8, 60, 40)
    # rows grow towards the feet (cranial = -1): vertebra on top, strip of rows 25-27, disc below
    both = network.scores(x, column((1, 5, 25), (3, 28, 38)), torch.tensor([-1]))[0]
    assert (both[0, 26].abs() > 0).all() and (both[1, 26] == 0).all()
    swapped = network.scores(x, column((3, 15, 25), (1, 28, 48)), torch.tensor([-1]))[0]
    assert (swapped[0, 26] == 0).all() and (swapped[1, 26].abs() > 0).all()
    alone = column((3, 28, 38))
    assert (network.scores(x, alone, torch.tensor([-1])) == 0).all()
    assert (model("one_side").scores(x, alone, torch.tensor([-1]))[0, 0, 26].abs() > 0).all()


def test_score_is_correct_pairing_minus_swapped_pairing():
    network, x = model("text"), torch.randn(1, 8, 60, 40)
    coarse = column((1, 5, 25), (3, 28, 38))
    score = network.scores(x, coarse, torch.tensor([-1]))[0, 0, 26, 20]
    features = network.embed(x)[0]
    unit = torch.nn.functional.normalize
    vertebra, disc = (unit(features[:, rows, 18:23].sum((1, 2)), dim=0) for rows in (slice(14, 25), slice(28, 39)))
    disc = unit(features[:, 28:38, 18:23].sum((1, 2)), dim=0)
    q = unit(network.project(network.bank), dim=1)
    assert network.window == (12, 5)
    assert torch.allclose(score, disc @ q[0] + vertebra @ q[1] - disc @ q[1] - vertebra @ q[0], atol=1e-5)


def test_scores_follow_a_vertical_flip():
    network, x = model("text"), torch.randn(2, 8, 60, 40)
    coarse = torch.cat([column((1, 5, 25), (3, 28, 38)), column((3, 5, 15), (1, 17, 40))])
    direct = network.scores(x, coarse, torch.tensor([-1, 1]))
    flipped = network.scores(x.flip(2), coarse.flip(2), torch.tensor([1, -1])).flip(2)
    assert direct.abs().max() > 0 and torch.allclose(direct, flipped, atol=1e-5)


def test_training_patches_report_where_the_head_is():
    tissue = np.zeros((200, 200), dtype=np.uint8)
    tissue[60:95, 60:140], tissue[100:112, 60:140] = 1, 3          # vertebra towards smaller rows
    item = {"images": np.zeros((1, 200, 200), np.float16), "tissue": tissue, "network_px": (2.5, 2.5),
            "edges": np.argwhere(tissue == 3).astype(np.int32)[:1]}
    seen = set()
    for stored in (-1, 1):
        for seed in range(30):
            sample = er.make_sample({**item, "cranial": stored}, {**er.SETTINGS, "patch": 96, "margin": 16},
                                    np.random.default_rng(seed))
            rows = [np.nonzero(sample[2].numpy() == t)[0] for t in (1, 3)]
            if all(len(r) for r in rows):
                vertebra_first = rows[0].mean() < rows[1].mean()
                assert sample[4] == (stored if vertebra_first else -stored)
                seen.add((stored, vertebra_first))
    assert len(seen) == 4


def test_gradients_reach_every_part_of_the_gate():
    for kind in ("gate", "learned", "one_side", "text"):
        network = model(kind)
        torch.nn.init.normal_(network.head.weight)
        coarse = column((1, 5, 25), (3, 28, 38))
        er.refined_logits(network, torch.randn(1, 1, 60, 40), coarse, torch.tensor([-1])).square().mean().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in network.parameters())


def test_rule():
    good = {"mean": 0.4, "ci": [0.1, 0.7], "by_seed": [0.5, 0.4, 0.3]}
    better, unclear = {"ci": [0.01, 0.2]}, {"ci": [-0.01, 0.2]}
    assert rq.decide(good, 0.05, better, better) == "go"
    assert rq.decide(good, 0.05, unclear, better) == rq.decide(good, 0.0, better, unclear) == "no_text"
    for change in ({"mean": 0.29}, {"ci": [-0.1, 0.7]}, {"by_seed": [0.9, 0.4, -0.1]}):
        assert rq.decide({**good, **change}, 0.0, better, better) == "stop"
    assert rq.decide(good, 0.06, better, better) == "stop"
    assert rq.CRITERIA == {"dice_gain_min": 0.3, "hd95_increase_max": 0.05}


def test_summary_compares_paired_cases():
    def values(shift):
        return {f"c{i}": {"dice": 80 + i + shift, "hd95": 5.0, "vertebra": 90.0, "canal": 90.0, "disc": np.nan}
                for i in range(4)}
    shifts = {"base": 0, "plain": 1, "gate": 1.1, "learned": 1.2, "one_side": 1.3, "text": 1.6, "mismatched": 1.4}
    results = {s: {arm: values(v + s / 1000) for arm, v in shifts.items()} for s in (42, 43, 44)}
    with np.errstate(all="ignore"):
        s = rq.summarise(results)
    assert s["steps"]["text - plain"]["mean"] == pytest.approx(0.6) and s["decision"] == "go"
    assert s["steps"]["text - one_side"]["by_seed"] == pytest.approx([0.3] * 3) and s["hd95_change"] == 0
    results[43]["text"].pop("c3")
    with pytest.raises(ValueError, match="differ"):
        rq.summarise(results)


def test_whole_command(tmp_path, monkeypatch, spider_data, two_cpu_threads):
    import test_smoke as ts
    from dataclasses import replace
    from levelkey.cli import score
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    monkeypatch.chdir(tmp_path)
    records = []
    for split, cases in (("valid", ["SPIDER_003"]), ("train", ["SPIDER_001", "SPIDER_002"])):
        for case in cases:
            image = sitk.ReadImage(str(spider_data.parent / f"mha/{split}/label/{case}.mha"))
            records.append({"case": case, "split": split, "metadata_fields_requiring_correction": [],
                            "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                                                  "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}})
    manifest = tmp_path / "geometry.json"
    manifest.write_text(json.dumps({"records": records}))
    study = tmp_path / "study"
    (study / "pct10").mkdir(parents=True)

    def outputs(model, dataset, indices, record, device, network, batch_size):
        for name in record["slice_names"]:
            with Image.open(dataset.root / "label" / name) as stored:
                label = torch.from_numpy(np.array(stored).astype(np.int64)).T
            maps = torch.nn.functional.one_hot(label.roll(1, 0), 20).permute(2, 0, 1).float()[None]
            small = torch.nn.functional.interpolate(maps, size=(32, 32), mode="bilinear", align_corners=False)[0]
            yield torch.log(small.clamp_min(1e-3)), tuple(label.shape), True
    monkeypatch.setitem(er.SETTINGS, "width", 8)
    parser = er.build_parser

    def small_patches():
        built = parser()
        train = next(a for a in built._actions if a.dest == "command").choices["train"]
        train.set_defaults(batch=2, patch=32, margin=8, log_every=1)
        return built
    monkeypatch.setattr(er, "build_parser", small_patches)
    out = tmp_path / "out"
    out.mkdir()
    torch.save({"sentences": list(rq.SENTENCES), "vectors": sentences(), "info": {}}, out / "sentences.pt")
    command = ["--study", f"42={study}", "--budget", "10", "--arm", "K0", "--checkpoint", "last", "--geometry-manifest",
               str(manifest), "--device", "cpu", "--steps", "2", "--workers", "0", "--output-dir", str(out)]
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry), \
            mock.patch("levelkey.cli.score._network_outputs", side_effect=outputs):
        cfg = ts.prepare_assets(ts.shrink(load_config(ROOT / "configs/reference_joint/seed42/JOINT-pos-TA.yaml"),
                                          spider_data, study / "pct10/K0"), study / "pct10")
        run_experiment(replace(cfg, reference_sampling="fixed").validate(), "cpu")
        (study / "pct10/K0/valid_step_2.json").unlink()     # holds the counts of the real scores
        with pytest.raises(FileNotFoundError, match="Score the unrefined arm first"):
            rq.main(command)
        score.main(["--output-dir", str(study), "--device", "cpu", "--geometry-manifest", str(manifest),
                    "--runs", "pct10/K0"])
        rq.main(command)
        first = (out / "report.md").read_text()
        with mock.patch.object(er, "train", side_effect=AssertionError("trained twice")), \
                mock.patch.object(er, "evaluate", side_effect=AssertionError("evaluated twice")):
            rq.main(command)
        assert (out / "report.md").read_text() == first and "种子不全，不作判定" in first
        assert json.loads((out / "relation_query.json").read_text())["summary"]["cases"] == ["SPIDER_003"]
        folder = study / "evaluation/last_valid_offset_linear/pct10"
        assert (folder / "edge_refiner_K0_relation_query.md").is_file() and not (folder / "edge_refiner_K0.md").exists()
        refiners = study / "pct10/refiners"
        for kind in rq.ARMS:
            _, payload = er.load_refiner(refiners / f"rq-{kind}/refiner.pt", "cpu")
            assert (payload["query"] or {"kind": "plain"})["kind"] == kind and payload["seed"] == 0
        # The plain arm is the edge refiner trained by its own command.
        er.main(["train", "--study", str(study), "--budget", "10", "--arm", "K0", "--geometry-manifest", str(manifest),
                 "--device", "cpu", "--name", "same", "--steps", "2", "--workers", "0"])
        own, plain = (torch.load(refiners / n / "refiner.pt", weights_only=True)["state_dict"] for n in ("same", "rq-plain"))
        assert all(torch.equal(own[k], plain[k]) for k in own)
        with pytest.raises(ValueError, match="other settings"):
            rq.main([*command[:-1], str(out), "--steps", "3"])
        shutil.rmtree(refiners / "rq-text")
        with mock.patch.object(er, "train", side_effect=RuntimeError("only the missing arm")) as train:
            with pytest.raises(RuntimeError):
                rq.main(command)
        assert train.call_count == 1 and train.call_args[0][0].name == "rq-text"
