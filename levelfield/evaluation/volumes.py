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

from levelfield.data.volume import (
    aggregate_cases, geometry, group_complete_slices, layout_from_reference,
    reconstruct, same_geometry, volume_metrics,
)
from levelfield.data.dataset import SpiderSliceDataset
from levelfield.evaluation.upsample import DEFAULT_UPSAMPLE, OffsetLinear, check_method, slice_labels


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
    dataset = SpiderSliceDataset(cfg.root_path, split, cfg.image_size, augment=False, seed=cfg.seed)
    groups = group_complete_slices(dataset.names)
    volume_root = getattr(cfg, "volume_root", None) or Path(cfg.root_path).parent / "mha"
    records = [_audit_raw_case(cfg.root_path, volume_root, split, case, names)
               for case, names in groups.items()]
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


def predict_slices(model, dataset, indices, record, device, network, batch_size):
    """Yield (class probabilities [20, h, w], native transposed shape) of a case, in slice order."""
    names = record["slice_names"]
    probabilities = model.predict_case(lambda i: dataset.read_image(indices[names[i]]), len(names),
                                       network, device, batch_size)
    if not torch.isfinite(probabilities).all():
        raise ValueError(f"{record['case']}: non-finite probabilities from {network}")
    for name, scores in zip(names, probabilities):
        with Image.open(dataset.root / "image" / name) as image:   # shape from the image only
            shape = image.size
        yield scores, shape


@torch.inference_mode()
def evaluate_volumes(model, dataset, records, device, networks=("teacher1",), batch_size=8,
                     upsample=DEFAULT_UPSAMPLE):
    """Score named networks on complete native volumes.

    Class probabilities go from the network grid to the PNG grid with ``upsample``
    (levelfield/evaluation/upsample.py) and are stacked into the native volume. One case is
    held in memory at a time.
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
    if len({record["case"] for record in records}) != len(records):
        raise ValueError("Duplicate evaluation case records")
    if {r["case"]: r["slice_names"] for r in records} != group_complete_slices(dataset.names):
        raise ValueError("Evaluation records must cover every complete dataset case in numeric slice order")
    indices = {name: index for index, name in enumerate(dataset.names)}
    cases = {name: [] for name in networks}
    was_training = model.training
    model.eval()
    try:
        for record in records:
            reference = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(reference)
            if list(target.shape) != list(record["array_shape_zyx"]):
                raise ValueError(f"Reference changed since audit: {record['case']}")
            for network in networks:
                slices = [slice_labels(scores, shape, upsample, linear, model.tissue_first).T.copy() for scores, shape in
                          predict_slices(model, dataset, indices, record, device, network, batch_size)]
                prediction = reconstruct(slices, record["slice_axis"], record["undo_vertical_flip"],
                                         record["array_shape_zyx"])
                cases[network].append({
                    "case": record["case"],
                    "classes": volume_metrics(prediction, target, tuple(reversed(reference.GetSpacing())),
                                              surfaces=False),
                    "anatomy": anatomical_diagnostics(prediction, target)})
    finally:
        model.train(was_training)
    return {network: dict(aggregate_cases(rows), cases=rows, metric_policy=dict(METRIC_POLICY),
                          upsample=upsample)
            for network, rows in cases.items()}
