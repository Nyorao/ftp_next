"""Single-volume inference from scalar images, without annotation files.

The legacy training inputs were quantized with Matplotlib's per-slice gray
colormap. Reproduce that operation before resizing, rather than introducing
an untested intensity-preprocessing change at inference time.
"""

import hashlib
import json
from pathlib import Path

from matplotlib import colormaps, colors
import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch
from torch.nn import functional as F

from levelfield.data.dataset import _image_shape
from levelfield.data.geometry import canonicalize, restore_native, sagittal_plan
from levelfield.evaluation.upsample import DEFAULT_UPSAMPLE, OffsetLinear, check_method, slice_labels
from levelfield.models.system import check_network


def image_geometry(image):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar three-dimensional image")
    return {"size_xyz": list(image.GetSize()),
            "spacing_xyz_mm": list(image.GetSpacing()),
            "origin_xyz": list(image.GetOrigin()),
            "direction": list(image.GetDirection())}


def _find_geometry(path, digest, manifest_path):
    """Match relocated SPIDER images by voxel digest, never by case name alone."""
    name = "spider_image_geometry_manifest.json"
    # The standard layout is <spider>/mha/<split>/image/<case>.mha.
    candidates = [Path(manifest_path)] if manifest_path else [
        *(parent / name for parent in path.parents[:4]), Path(__file__).resolve().parents[2] / "data" / name]
    for candidate in dict.fromkeys(candidates):
        if not manifest_path and not candidate.is_file():
            continue
        records = json.loads(candidate.read_text())["records"]
        exact = [r for r in records if Path(r["converted_image"]).resolve() == path]
        matches = exact or [r for r in records if r["converted_image_array_sha256"] == digest]
        if not matches:
            if any(r["metadata_fields_requiring_correction"] and Path(r["converted_image"]).name == path.name
                   for r in records):
                raise ValueError(f"Known geometry correction for {path.name} cannot be verified against {candidate}")
            continue
        if len(matches) != 1 or matches[0]["converted_image_array_sha256"] != digest:
            raise ValueError(f"Ambiguous geometry or voxel hash mismatch for {path} in {candidate}")
        return matches[0], candidate.resolve()
    if manifest_path:
        raise ValueError(f"No matching image in {manifest_path}")
    return None, None


def read_volume(path, geometry_record=None, *, manifest_path=None):
    """Read only an image; optionally repair known converted-image metadata.

    Explicit records from dataset audits require the exact manifest path.
    Deployment also accepts relocated volumes with matching shape and complete voxel hash.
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
    selected_manifest = None
    if geometry_record is None:
        geometry_record, selected_manifest = _find_geometry(path, digest, manifest_path)
    if geometry_record is not None:
        if selected_manifest is None and Path(geometry_record["converted_image"]).resolve() != path:
            raise ValueError("Geometry record refers to a different image")
        if digest != geometry_record["converted_image_array_sha256"]:
            raise ValueError("Image voxel hash does not match the geometry manifest")
        verified = geometry_record["verified_geometry"]
        if list(array.shape[::-1]) != verified["size_xyz"]:
            raise ValueError("Image shape does not match verified geometry")
    plan = sagittal_plan(verified)
    return array, plan, {"input": str(path), "input_array_sha256": digest,
                         "geometry_manifest": str(selected_manifest) if selected_manifest else None,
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


def load_network(path, device, network=None):
    """Load a format-3 checkpoint for inference; returns (model, cfg, receipt entries)."""
    from levelfield.training.engine import load_model
    model, cfg, payload = load_model(path, device)
    network = check_network(cfg, network or cfg.primary_network)
    model.requires_grad_(False).eval()
    return model, cfg, {"network": network, "checkpoint_step": payload["step"], "method": cfg.method,
                        "decoder": cfg.decoder, "case_field": cfg.case_field and not network.endswith("_local"),
                        "network_parameters": sum(p.numel() for p in model.backbone(network).parameters()),
                        "forward_passes_per_slice": 1}


@torch.inference_mode()
def predict_volume(model, network, array_zyx, plan, image_size, device, batch_size=8, upsample=DEFAULT_UPSAMPLE):
    """Label volume in the input's own array layout; the arithmetic of training validation."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    check_method(upsample)
    linear, canonical = OffsetLinear(), canonicalize(array_zyx, plan)
    probabilities = model.predict_case(lambda i: prepare_slice(canonical[i], image_size), len(canonical),
                                       network, device, batch_size)
    if not torch.isfinite(probabilities).all():
        raise ValueError("Invalid segmentation probabilities")
    labels = np.stack([slice_labels(scores, canonical.shape[1:], upsample, linear, model.tissue_first)
                       for scores in probabilities]).astype(np.uint8)
    return restore_native(labels, plan)


def prediction_image(labels_zyx, geometry):
    if list(labels_zyx.shape[::-1]) != geometry["size_xyz"]:
        raise ValueError("Prediction and output geometry shapes differ")
    image = sitk.GetImageFromArray(labels_zyx.astype(np.uint8))
    image.SetSpacing(geometry["spacing_xyz_mm"])
    image.SetOrigin(geometry["origin_xyz"])
    image.SetDirection(geometry["direction"])
    return image
