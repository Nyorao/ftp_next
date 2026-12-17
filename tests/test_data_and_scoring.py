"""Data access, reference provenance, and native-volume scoring regressions."""

import builtins
from dataclasses import replace
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

from levelkey.config import ExperimentConfig
from levelkey.data.dataset import build_training_data
from levelkey.training.engine import run_experiment
from levelkey.evaluation.volumes import anatomical_diagnostics, prepare_validation
from levelkey.data.reference_cache import build_prediction_cache
from levelkey.data.volume import aggregate_cases, volume_metrics


@pytest.fixture
def config(spider_data, tmp_path):
    return ExperimentConfig(
        root_path=str(spider_data), output_dir=str(tmp_path / "run"),
        method="mean_teacher", image_size=32, base_channels=4, max_channels=32,
        labelnum=4, max_samples=8, batch_size=4, labeled_bs=2,
        max_steps=1, eval_every=1, eval_batch_size=2, cpu_threads=2,
        warmup_steps=0, ramp_steps=0, confidence=0.0, background_confidence=0.0,
    ).validate()


@pytest.mark.parametrize("context", ["none", "adaptive"])
def test_unlabeled_sample_opens_no_mask(config, context, monkeypatch):
    opened = []
    original_open = Image.open

    def record_open(path, *args, **kwargs):
        opened.append(Path(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", record_open)
    dataset, _, split = build_training_data(replace(config, slice_context=context))
    name = split["unlabeled_files"][0]
    assert (dataset.root / "label" / name).is_file()
    sample = dataset[dataset.names.index(name)]
    assert not sample["is_labeled"]
    assert (sample["label"] == -100).all()
    assert dataset.root / "image" / name in opened
    assert all(path.parent == dataset.root / "image" for path in opened)

    name = split["labeled_files"][0]
    sample = dataset[dataset.names.index(name)]
    assert sample["is_labeled"]
    assert set(sample["label"].unique().tolist()) == {0, 1, 3}
    assert dataset.root / "label" / name in opened


def test_explicit_training_cases_drive_labeled_batches(config):
    selected = replace(config, labeled_cases=["SPIDER_002"], slice_context="adaptive")
    cfg = ExperimentConfig.from_dict(selected.to_dict()).validate()
    dataset, sampler, split = build_training_data(cfg)

    assert split["training_partition_unit"] == "case"
    assert split["labeled_cases"] == ["SPIDER_002"]
    assert split["unlabeled_cases"] == ["SPIDER_001"]
    assert len(dataset.labeled_names) == cfg.labelnum
    for batch in sampler:
        assert [dataset.names[index] in dataset.labeled_names for index in batch] == [True, True, False, False]


def test_training_and_validation_open_no_test_files(config, monkeypatch, two_cpu_threads):
    png = Path(config.root_path)
    test_roots = (png / "test", png.parent / "mha" / "test")
    for root in test_roots:
        assert any((root / "image").iterdir()) and any((root / "label").iterdir())

    def reject_test_path(path):
        if isinstance(path, (str, Path)):
            resolved = Path(path).resolve()
            assert not any(resolved.is_relative_to(root) for root in test_roots), resolved

    def guarded_open(open_file):
        def read(path, *args, **kwargs):
            reject_test_path(path)
            return open_file(path, *args, **kwargs)
        return read

    original_read_metadata = sitk.ImageFileReader.ReadImageInformation

    def read_metadata(reader):
        reject_test_path(reader.GetFileName())
        return original_read_metadata(reader)

    monkeypatch.setattr(builtins, "open", guarded_open(builtins.open))
    monkeypatch.setattr(io, "open", guarded_open(io.open))
    monkeypatch.setattr(Image, "open", guarded_open(Image.open))
    monkeypatch.setattr(sitk, "ReadImage", guarded_open(sitk.ReadImage))
    monkeypatch.setattr(sitk.ImageFileReader, "ReadImageInformation", read_metadata)
    result = run_experiment(config, "cpu")
    assert result["status"] == "completed"
    assert result["final_validation"]["teacher1"]["overall"]["cases"] == 1


def test_training_rejects_case_shared_with_test(config):
    png = Path(config.root_path)
    test_image = next((png / "test" / "image").glob("*.png"))
    train_image = next((png / "train" / "image").glob("*.png"))
    test_image.rename(test_image.with_name(train_image.name))
    with pytest.raises(ValueError, match="Overlapping SPIDER case identifiers"):
        build_training_data(config)


def test_reference_cache_requires_the_specified_teacher(config, tmp_path, monkeypatch, two_cpu_threads):
    source = replace(config, slice_context="adaptive")
    run_experiment(source, "cpu")
    teacher = Path(source.output_dir) / "last.pt"
    teacher_hash = sha256(teacher.read_bytes()).hexdigest()

    reference_cache = tmp_path / "cache"
    training, _, _ = build_training_data(source)
    validation, _ = prepare_validation(source)
    for dataset in (training, validation):
        manifest = build_prediction_cache(teacher, dataset, reference_cache / dataset.split, batch_size=2)
        assert manifest["teacher_sha256"] == teacher_hash

    # The geometry audit is independent of which teacher produced each cache.
    monkeypatch.setattr("levelkey.data.case_context.verify_dataset_geometry", lambda *_: ({}, {}))
    conditioned = replace(
        source, reference_condition="position", context_geometry_manifest="fixture.json",
        reference_teacher=str(teacher), reference_teacher_sha256=teacher_hash,
        reference_cache=str(reference_cache),
    ).validate()
    cached_training, _, split = build_training_data(conditioned)
    cached_validation, _ = prepare_validation(conditioned)
    assert split["reference_conditioning"]["teacher_sha256"] == teacher_hash
    assert cached_validation.reference_cache.manifest["teacher_sha256"] == teacher_hash
    assert cached_training.cache.read(training.names[0]).shape == (20, 32, 32)

    alternate = replace(source, seed=source.seed + 1, output_dir=str(tmp_path / "alternate"))
    run_experiment(alternate, "cpu")
    other_teacher = Path(alternate.output_dir) / "last.pt"
    other_hash = sha256(other_teacher.read_bytes()).hexdigest()
    assert other_hash != teacher_hash

    wrong_checkpoint = replace(conditioned, reference_teacher=str(other_teacher))
    wrong_cache = replace(wrong_checkpoint, reference_teacher_sha256=other_hash)
    for prepare in (build_training_data, prepare_validation):
        with pytest.raises(ValueError, match="Frozen reference teacher changed"):
            prepare(wrong_checkpoint)
        with pytest.raises(ValueError, match="Reference cache provenance"):
            prepare(wrong_cache)


def test_native_volume_dice_and_spider_class_mapping():
    target = np.array([[[1, 1, 9], [10, 11, 19]], [[0, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    prediction = np.array([[[1, 2, 10], [10, 11, 19]], [[11, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    rows = volume_metrics(prediction, target, (1, 1, 1), surfaces=False)
    expected_names = [
        "L5 vertebra", "L4 vertebra", "L3 vertebra", "L2 vertebra", "L1 vertebra",
        "T12 vertebra", "T11 vertebra", "T10 vertebra", "T9 vertebra", "spinal canal",
        "L5/S1 disc", "L4/L5 disc", "L3/L4 disc", "L2/L3 disc", "L1/L2 disc",
        "T12/L1 disc", "T11/T12 disc", "T10/T11 disc", "T9/T10 disc",
    ]
    assert [(row["class_id"], row["class_name"]) for row in rows] == list(enumerate(expected_names, 1))

    classes = {row["class_id"]: row for row in rows}
    assert classes[1]["dice"] == pytest.approx(2 / 3)
    assert classes[10]["dice"] == pytest.approx(2 / 3)
    assert classes[11]["dice"] == pytest.approx(2 / 3)
    assert classes[19]["dice"] == 1
    assert classes[9]["dice"] == 0 and classes[9]["missed_gt_class"]
    assert classes[2]["dice"] is None and classes[2]["dice_union_present"] == 0
    assert classes[2]["false_positive_absent_class"]
    assert classes[3]["dice_union_present"] is None

    # A perfect one-voxel case has the same aggregate weight as the larger case.
    perfect = np.full((1, 1, 1), 9, dtype=np.uint8)
    scores = aggregate_cases([
        {"case": "SPIDER_001", "classes": rows},
        {"case": "SPIDER_002", "classes": volume_metrics(perfect, perfect, (1, 1, 1), surfaces=False)},
    ])
    assert scores["per_case"][0]["dice"] == pytest.approx(3 / 5)
    assert scores["per_case"][0]["dice_union_present"] == pytest.approx(1 / 2)
    assert scores["overall"]["dice"] == pytest.approx(4 / 5)
    assert scores["overall"]["dice_union_present"] == pytest.approx(3 / 4)

    anatomy = anatomical_diagnostics(prediction, target)
    assert anatomy["tissue_dice"] == pytest.approx({"vertebra": 4 / 5, "canal": 2 / 3, "disc": 4 / 5})
    assert anatomy["numbered_gt_pixels"] == 5
    assert anatomy["same_tissue_wrong_level_pixels"] == 1
    assert anatomy["confusion_gt_rows_pred_columns"][1][2] == 1
    assert anatomy["confusion_gt_rows_pred_columns"][9][10] == 1
