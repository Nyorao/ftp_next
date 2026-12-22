"""Complete native-volume validation without offline frequency assets.

Checkpoint selection uses per-case foreground overlap only. Physical spacing
corrections do not alter these metrics; no HD95/ASD in millimetres is reported.
The legacy volume utilities are reused without importing the legacy trainer.
"""

from pathlib import Path

import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch

from levelkey.data.volume import (
    aggregate_cases, geometry, group_complete_slices, layout_from_reference,
    reconstruct, same_geometry, volume_metrics,
)
from levelkey.data.dataset import SpiderSliceDataset
from levelkey.evaluation.upsample import DEFAULT_UPSAMPLE, OffsetLinear, check_method, slice_labels
from levelkey.inference.context_cache import iter_cached_logits


METRIC_POLICY = {
    "primary": "foreground GT-present class mean within each case, then equal-weight case mean",
    "supplementary": "foreground GT-or-prediction-present class mean within each case, then case mean",
    "background_excluded": True,
    "empty_gt_pred_class_pair": "excluded from both means",
    "false_positive_absent_gt_class": "excluded from primary, zero in union-present supplement",
    "surface_metrics_requested": False,
    "spacing_note": "Dice and IoU are voxel-overlap metrics; physical-spacing corrections do not affect them.",
}


def _audit_raw_case(png_root, volume_root, split, case, names):
    """Check PNG/native label identity and raw-image geometry, without LF/HF."""
    reference_path = Path(volume_root) / split / "label" / f"{case}.mha"
    reference = sitk.ReadImage(str(reference_path))
    target = sitk.GetArrayFromImage(reference)
    if not set(np.unique(target)).issubset(range(20)):
        raise ValueError(f"Unexpected reference labels in {reference_path}")
    axis, flip = layout_from_reference(target, len(names))
    slices = []
    for name in names:
        image_path = Path(png_root) / split / "image" / name
        label_path = Path(png_root) / split / "label" / name
        with Image.open(image_path) as image:
            # Only the shape is needed here. Pixels are read by the dataset.
            image_size = image.size
            if image.mode not in ("1", "L", "I", "I;16", "I;16B", "I;16L", "F"):
                raise ValueError(f"Expected grayscale image: {image_path}")
        with Image.open(label_path) as image:
            label = np.array(image)
        if label.ndim != 2 or label.shape != (image_size[1], image_size[0]):
            raise ValueError(f"PNG image/label shape mismatch: {name}")
        slices.append(label)
    restored = reconstruct(slices, axis, flip, target.shape)
    mismatches = int(np.count_nonzero(restored != target))
    if mismatches:
        raise ValueError(f"{case}: PNG label round-trip has {mismatches} mismatched voxels")
    raw_path = Path(volume_root) / split / "image" / f"{case}.mha"
    # Reading metadata suffices for image/label geometry consistency and avoids
    # allocating an additional full-resolution intensity volume during audit.
    raw = sitk.ImageFileReader()
    raw.SetFileName(str(raw_path))
    raw.ReadImageInformation()
    if not same_geometry(raw, reference):
        raise ValueError(f"{case}: MHA image and label geometry differ")
    if min(reference.GetSpacing()) <= 0:
        raise ValueError(f"{case}: invalid voxel spacing")
    return {"case": case, "split": split, "slice_count": len(names), "slice_names": list(names),
            "reference": str(reference_path), "array_shape_zyx": list(target.shape),
            "slice_axis": axis, "undo_vertical_flip": flip, "geometry": geometry(reference),
            "label_roundtrip_mismatched_voxels": mismatches, "image_label_geometry_equal": True,
            "gt_class_voxels": np.bincount(target.ravel(), minlength=20).tolist(),
            "offline_frequency_files_required": False, "metric_policy": dict(METRIC_POLICY)}


def prepare_validation(cfg, split="valid"):
    """Audit complete validation cases, or a test split only when explicitly selected."""
    if split not in ("valid", "test"):
        raise ValueError("Volume evaluation split must be valid or explicitly requested test")
    dataset = SpiderSliceDataset(cfg.root_path, split, cfg.image_size, augment=False, seed=cfg.seed,
                                 slice_context=cfg.slice_context)
    groups = group_complete_slices(dataset.names)
    volume_root = getattr(cfg, "volume_root", None) or Path(cfg.root_path).parent / "mha"
    records = [_audit_raw_case(cfg.root_path, volume_root, split, case, names)
               for case, names in groups.items()]
    if cfg.reference_condition != 'none':
        from levelkey.data.reference_cache import ReferencePredictionCache
        from levelkey.utils import file_hash
        from levelkey.data.case_context import verify_dataset_geometry
        teacher_hash = file_hash(cfg.reference_teacher)
        if cfg.reference_teacher_sha256 and teacher_hash != cfg.reference_teacher_sha256:
            raise ValueError('Frozen reference teacher changed')
        _, dataset.reference_geometry = verify_dataset_geometry(dataset, cfg.context_geometry_manifest)
        cache_dir = Path(cfg.reference_cache) / split
        if split == "test" and not cache_dir.exists():
            # Explicit test evaluation only. Keep test probabilities out of the training cache.
            dataset.test_source = (cfg.reference_teacher, teacher_hash)
        else:
            dataset.reference_cache = ReferencePredictionCache(cache_dir, dataset, teacher_hash)
        if cfg.row_bundle:
            from levelkey.data.row_features import RowCache
            dataset.row_cache = RowCache(cfg, split, getattr(dataset, 'reference_cache', None))
    return dataset, records


def anatomical_diagnostics(prediction, target):
    """Native-grid counts; tissue Dice and level errors never replace class Dice."""
    family = np.array([0] + [1] * 9 + [2] + [3] * 9)
    confusion = np.bincount(target.astype(np.int64).ravel() * 20 + prediction.ravel(),
                            minlength=400).reshape(20, 20)
    true_tissue, pred_tissue = family[target], family[prediction]
    tissue_dice = {}
    for value, name in ((1, "vertebra"), (2, "canal"), (3, "disc")):
        gt, pred = true_tissue == value, pred_tissue == value
        denominator = int(gt.sum() + pred.sum())
        tissue_dice[name] = float(2 * (gt & pred).sum() / denominator) if gt.any() else None
    numbered = (true_tissue == 1) | (true_tissue == 3)
    wrong_level = numbered & (true_tissue == pred_tissue) & (prediction != target)
    return {"tissue_dice": tissue_dice, "confusion_gt_rows_pred_columns": confusion.tolist(),
            "numbered_gt_pixels": int(numbered.sum()), "same_tissue_wrong_level_pixels": int(wrong_level.sum())}


def _context_case_slices(model, dataset, indices, record, device, network, batch_size, upsample, linear,
                         probabilities=None):
    backbones = {"teacher1": model.teachers[0], "student1": model.students[0]}
    if network not in backbones:
        raise ValueError(f"Unknown network: {network}")
    backbone = backbones[network]
    names = record["slice_names"]
    def read(index):
        return dataset.read_image(indices[names[index]])
    slices = []
    if getattr(backbone, 'reference_condition', 'none') != 'none':
        from levelkey.inference.reference import iter_reference_logits
        if probabilities is None:
            cache = dataset.reference_cache
            read_probability = lambda i: cache.read(names[i])
            reference_index = cache.selected[record['case']]
        else:
            read_probability = probabilities.__getitem__
            reference_index = None
        iterator = iter_reference_logits(backbone, len(names), read, read_probability, device, batch_size,
            reference_index=reference_index, read_row=lambda i, ref: dataset.row_cache.read(names[i], ref, device))
    else:
        iterator = iter_cached_logits(backbone, len(names), read, device, batch_size)
    for start, logits in iterator:
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite context logits")
        for offset, scores in enumerate(logits):
            # Shape comes only from the input image, never from a reference mask.
            with Image.open(dataset.root / "image" / names[start + offset]) as image:
                shape = image.size
            slices.append(slice_labels(scores, shape, upsample, True, linear).T.copy())
    return slices


@torch.inference_mode()
def evaluate_volumes(model, dataset, records, device, networks=("teacher1",), batch_size=8,
                     upsample=DEFAULT_UPSAMPLE, row_example=None):
    """Score named networks from the same in-memory checkpoint, independently.

    Each slice's class probabilities go from the network grid to the original
    transposed PNG shape with ``upsample`` (levelkey/evaluation/upsample.py:
    ``offset_linear`` = linear on probabilities, then argmax; ``nearest`` = the
    argmax resized with nearest neighbour, the protocol of runs trained before
    2026-12-11), then are transposed back before native 3D reconstruction. The
    method is recorded as ``upsample`` per network. Only one case and one input
    minibatch are held at a time; no full-dataset probability maps are retained.
    """
    check_method(upsample)
    linear = OffsetLinear()
    if batch_size < 1 or isinstance(networks, str):
        raise ValueError("batch_size must be positive and networks must be a sequence of names")
    networks = tuple(networks)
    if not networks or len(set(networks)) != len(networks):
        raise ValueError("networks must be nonempty and unique")
    if dataset.split == "train" or dataset.augment:
        raise ValueError("Native-volume evaluation requires unaugmented validation/test data")
    records = list(records)
    groups = group_complete_slices(dataset.names)
    if len({record["case"] for record in records}) != len(records):
        raise ValueError("Duplicate evaluation case records")
    if {record["case"]: record["slice_names"] for record in records} != groups:
        raise ValueError("Evaluation records must cover every complete dataset case in numeric slice order")
    indices = {name: index for index, name in enumerate(dataset.names)}
    cases = {name: [] for name in networks}
    source = None
    if dataset.split == "test" and hasattr(dataset, "test_source"):
        from levelkey.inference.reference import load_frozen_source, source_probabilities
        checkpoint, digest = dataset.test_source
        source, _ = load_frozen_source(checkpoint, device, digest)
    was_training = model.training
    model.eval()
    try:
        for record in records:
            slices = {network: [] for network in networks}
            case_names = record["slice_names"]
            row_stats = {}
            if hasattr(dataset, 'row_cache') and 'teacher1' in networks:
                from levelkey.models.row_semantics import RowRecorder
                mixer = model.teachers[0].reference_adapters[0].row_mixer
                mixer.recorder = RowRecorder(visualize=row_example is not None and not cases['teacher1'])
            context = dataset.slice_context != "none"
            if context:
                probabilities = None
                if source is not None:
                    probabilities = source_probabilities(source, len(case_names),
                        lambda i: dataset.read_image(indices[case_names[i]]), device, batch_size)
                slices = {network: _context_case_slices(model, dataset, indices, record, device,
                                                        network, batch_size, upsample, linear, probabilities)
                          for network in networks}
                del probabilities
                if hasattr(dataset, 'row_cache') and 'teacher1' in networks:
                    monitor = mixer.recorder
                    mixer.recorder = None
                    row_stats['teacher1'] = monitor.summary()
                    if monitor.example is not None:
                        np.savez_compressed(row_example, case=record['case'], target=case_names[0],
                                            **monitor.example)
            for start in ([] if context else range(0, len(case_names), batch_size)):
                samples = [dataset[indices[name]] for name in case_names[start:start + batch_size]]
                images = torch.stack([sample["image"] for sample in samples]).to(device)
                cached = {network: model.predict_proba(images, network) for network in sorted(networks)}
                for network in networks:
                    probabilities = cached[network]
                    if (probabilities.ndim != 4 or probabilities.shape[0] != len(samples)
                            or not 0 < probabilities.shape[1] <= 20
                            or not torch.isfinite(probabilities).all()):
                        raise ValueError(f"Invalid class probabilities from {network}")
                    for scores, sample in zip(probabilities, samples):
                        slices[network].append(slice_labels(scores, sample["label"].shape, upsample,
                                                            False, linear).T.copy())
                    del probabilities
                del images, samples, cached
            reference = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(reference)
            if list(target.shape) != list(record["array_shape_zyx"]):
                raise ValueError(f"Reference changed since audit: {record['case']}")
            for network in networks:
                prediction = reconstruct(slices.pop(network), record["slice_axis"],
                                         record["undo_vertical_flip"], record["array_shape_zyx"])
                classes = volume_metrics(prediction, target, tuple(reversed(reference.GetSpacing())),
                                         surfaces=False)
                cases[network].append({"case": record["case"], "classes": classes,
                                       "anatomy": anatomical_diagnostics(prediction, target)})
                if network in row_stats:
                    cases[network][-1]['row_semantics'] = row_stats[network]
                del prediction
            del target, reference
    finally:
        model.train(was_training)
    return {network: dict(aggregate_cases(rows), cases=rows, metric_policy=dict(METRIC_POLICY),
                          upsample=upsample)
            for network, rows in cases.items()}
