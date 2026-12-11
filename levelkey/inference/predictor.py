"""Single-network inference from scalar volumes, without annotation files.

The legacy training inputs were quantized with Matplotlib's per-slice gray
colormap. Reproduce that operation before resizing, rather than introducing
an untested intensity-preprocessing change at inference time.
"""

import hashlib
from pathlib import Path

from matplotlib import colormaps, colors
import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch
from torch import nn
from torch.nn import functional as F

from levelkey.config import ExperimentConfig
from levelkey.data.dataset import _image_shape
from levelkey.data.geometry import canonicalize, restore_native, sagittal_plan
from levelkey.evaluation.upsample import DEFAULT_UPSAMPLE, OffsetLinear, check_method, slice_labels
from levelkey.models.unet import build_backbone


def image_geometry(image):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar three-dimensional image")
    return {"size_xyz": list(image.GetSize()),
            "spacing_xyz_mm": list(image.GetSpacing()),
            "origin_xyz": list(image.GetOrigin()),
            "direction": list(image.GetDirection())}


def read_volume(path, geometry_record=None):
    """Read only an image; optionally repair known converted-image metadata.

    A repair is accepted only for the exact manifest path, shape and complete
    voxel hash. Raw source images normally use their own trustworthy header.
    No reference mask or class centroid is used to determine orientation.
    """
    path = Path(path).resolve()
    image = sitk.ReadImage(str(path))
    provided = image_geometry(image)
    array = sitk.GetArrayFromImage(image)
    if not np.isfinite(array).all():
        raise ValueError("Input image contains non-finite intensities")
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    verified = provided
    if geometry_record is not None:
        if Path(geometry_record["converted_image"]).resolve() != path:
            raise ValueError("Geometry record refers to a different image")
        if digest != geometry_record["converted_image_array_sha256"]:
            raise ValueError("Image voxel hash does not match the geometry manifest")
        verified = geometry_record["verified_geometry"]
        if list(array.shape[::-1]) != verified["size_xyz"]:
            raise ValueError("Image shape does not match verified geometry")
    plan = sagittal_plan(verified)
    return array, plan, {"input": str(path), "input_array_sha256": digest,
                         "provided_geometry": provided, "output_geometry": verified,
                         "geometry_source": "verified_image_manifest" if geometry_record else "input_header",
                         "sagittal_plan": plan, "annotation_files_read": 0}


def legacy_gray8(slice_ap_si):
    """Exactly reproduce PIL -> imsave(cmap='gray') -> grayscale conversion."""
    value = np.asarray(slice_ap_si)
    if value.ndim != 2 or not value.size or not np.isfinite(value).all():
        raise ValueError("Expected a finite nonempty image slice")
    # PIL can change int16 to int32 / float64 to float32. That affects the
    # Normalize arithmetic and must agree with the original converter.
    value = np.asarray(Image.fromarray(value))
    return colormaps["gray"](colors.Normalize()(value), bytes=True)[..., 0].copy()


def prepare_slice(slice_ap_si, image_size):
    """Return (1,H,W), using the exact unaugmented training normalization."""
    gray = legacy_gray8(slice_ap_si)
    image = torch.from_numpy(gray.astype(np.float32))[None, None]
    image = F.interpolate(image, size=_image_shape(image_size), mode="bilinear", align_corners=False)[0]
    return (image - image.mean()) / image.std(unbiased=False).clamp_min(1e-6)


class SingleNetwork(nn.Module):
    """One selected backbone returning class probabilities."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        return self.backbone(images).float().softmax(1)


def load_single_network(path, device, network=None):
    """Load one network from a format-3 checkpoint; no training system on GPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 3:
        raise ValueError("Expected a format-3 checkpoint")
    cfg = ExperimentConfig.from_dict(payload["config"]).validate()
    network = network or cfg.primary_network
    names = {"student1": "students", "teacher1": "teachers"}
    if network not in names:
        raise ValueError("Select student1 or teacher1")
    with torch.random.fork_rng(devices=[]):
        backbone = build_backbone(cfg)
    prefix = f"{names[network]}.0."
    state = {key[len(prefix):]: value for key, value in payload["model"].items() if key.startswith(prefix)}
    backbone.load_state_dict(state, strict=True)
    if cfg.reference_condition != 'none':
        backbone.reference_teacher_path = cfg.reference_teacher
        backbone.reference_teacher_sha256 = cfg.reference_teacher_sha256
    model = SingleNetwork(backbone).requires_grad_(False).eval().to(device)
    return model, cfg, {"network": network, "checkpoint_step": payload["step"],
                        "parameters_loaded": sum(p.numel() for p in model.parameters()),
                        "backbones_loaded": 1, "method": cfg.method, "slice_context": cfg.slice_context,
                        "reference_condition": cfg.reference_condition,
                        "reference_sources": cfg.reference_sources,
                        "reference_teacher_required": cfg.reference_condition != 'none'}


@torch.inference_mode()
def predict_volume(model, array_zyx, plan, image_size, device, batch_size=8, reference_teacher=None,
                   upsample=DEFAULT_UPSAMPLE):
    """Per slice network grid -> canonical (AP, SI) grid with ``upsample`` (default offset_linear:
    linear on probabilities, then argmax; levelkey/evaluation/upsample.py, the same arithmetic as
    training validation and scripts/score.py), then the inverse layout; no structural postprocessing."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    check_method(upsample)
    linear = OffsetLinear()
    canonical = canonicalize(array_zyx, plan)
    labels = np.empty(canonical.shape, dtype=np.uint8)
    was_training = model.training
    model.eval()
    reference_counter = None
    try:
        context = getattr(getattr(model, "backbone", None), "slice_context", "none") != "none"
        if context:
            from levelkey.inference.context_cache import iter_cached_logits
            # Legacy PNG IDs follow increasing acquisition-array slice index.
            # Canonicalizing LR can reverse that index; adaptive weights are
            # ordered, so retain acquisition order while normalizing each plane.
            reverse_slices = 0 in plan["flip_canonical_axes"]
            ordered = canonical[::-1] if reverse_slices else canonical
            read_image = lambda index: prepare_slice(ordered[index], image_size)
            if getattr(model.backbone, 'reference_condition', 'none') != 'none':
                from levelkey.inference.reference import frozen_source_predictions, iter_reference_logits
                source = reference_teacher or model.backbone.reference_teacher_path
                probabilities, source_receipt = frozen_source_predictions(source, len(ordered), read_image,
                    device, model.backbone.reference_teacher_sha256, batch_size)
                reference_stats = {}
                iterator = iter_reference_logits(model.backbone, len(ordered), read_image,
                    lambda index: probabilities[index], device, batch_size, stats=reference_stats)
                model.reference_receipt = dict(source=source_receipt, target=reference_stats,
                    selection='maximum predicted canal area; middle-distance/index tie break',
                    sources=getattr(model.backbone, 'reference_sources', 'case'),
                    neighbor_slots='slices i-1 and i+1; absent slots have zero validity',
                    source_checkpoint=source, backbones_required=2)
                from levelkey.inference.profiling import WorkCounter
                import time
                reference_counter = WorkCounter(model.backbone)
                target_started = time.monotonic()
            else:
                iterator = iter_cached_logits(model.backbone, len(ordered), read_image, device, batch_size)
            for start, logits in iterator:
                if logits.shape[1] != 20 or not torch.isfinite(logits).all():
                    raise ValueError("Invalid context segmentation logits")
                values = np.stack([slice_labels(scores, canonical.shape[1:], upsample, True, linear)
                                   for scores in logits])
                if reverse_slices:
                    labels[len(labels)-start-len(logits):len(labels)-start] = values[::-1]
                else:
                    labels[start:start + len(logits)] = values
            if reference_counter is not None:
                if str(device).startswith('cuda'):
                    torch.cuda.synchronize(device)
                model.reference_receipt['target'].update(reference_counter.finish(), seconds=time.monotonic()-target_started)
                reference_counter = None
        for start in ([] if context else range(0, len(canonical), batch_size)):
            samples = canonical[start:start + batch_size]
            images = torch.stack([prepare_slice(value, image_size) for value in samples]).to(device)
            probabilities = model(images)
            if (probabilities.shape != (len(samples), 20, *_image_shape(image_size))
                    or not torch.isfinite(probabilities).all()):
                raise ValueError("Invalid segmentation probabilities")
            labels[start:start + len(samples)] = np.stack([
                slice_labels(scores, canonical.shape[1:], upsample, False, linear) for scores in probabilities])
    finally:
        if reference_counter is not None:
            reference_counter.finish()
        model.train(was_training)
    return restore_native(labels, plan)


def prediction_image(labels_zyx, geometry):
    if list(labels_zyx.shape[::-1]) != geometry["size_xyz"]:
        raise ValueError("Prediction and output geometry shapes differ")
    image = sitk.GetImageFromArray(labels_zyx.astype(np.uint8))
    image.SetSpacing(geometry["spacing_xyz_mm"])
    image.SetOrigin(geometry["origin_xyz"])
    image.SetDirection(geometry["direction"])
    return image
