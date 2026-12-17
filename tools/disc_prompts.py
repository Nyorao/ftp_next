"""Local disc/background decisions on a frozen segmentation. No level discovery or renumbering."""
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from levelkey.utils import file_hash

CLIP = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
ATTRIBUTES = tuple(product(range(1, 6), range(2), range(2)))
FIELDS = ("Pfirrman grade", "Disc narrowing", "Disc bulging")
CROSS = ndi.generate_binary_structure(2, 1)


def describe(grade, narrow, bulge):
    height = "narrowed disc space" if narrow else "no disc space narrowing"
    contour = "disc bulging" if bulge else "no disc bulging"
    return (f"Sagittal T2 MRI of an intervertebral disc with Pfirrmann grade {grade}, "
            f"{height} and {contour}. Delineate the outer disc margin from surrounding tissue.")


def snapshot(hub, name):
    """Local Hugging Face snapshot directory of `name` (refs/main), no network."""
    root = Path(hub) / ("models--" + name.replace("/", "--"))
    return root / "snapshots" / (root / "refs/main").read_text().strip()


def encode_sentences(hub, sentences, max_length=256):
    """Offline BiomedCLIP text tower: last-layer CLS -> original MLP projection -> L2 norm (FP32)."""
    from transformers import BertConfig, BertModel, BertTokenizer

    clip, bert = snapshot(hub, CLIP), snapshot(hub, BERT)
    checkpoint = clip / "open_clip_pytorch_model.bin"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = BertModel(BertConfig.from_json_file(str(bert / "config.json")), add_pooling_layer=False)
    weights = {k.removeprefix("text.transformer."): v for k, v in state.items()
               if k.startswith("text.transformer.") and not k.endswith(".position_ids")}
    encoder.load_state_dict(weights, strict=True)
    encoder.eval().requires_grad_(False)
    tokenizer = BertTokenizer.from_pretrained(str(bert), local_files_only=True)
    tokens = tokenizer(list(sentences), padding=True, truncation=True, max_length=max_length,
                       return_tensors="pt")
    with torch.no_grad():
        cls = encoder(**tokens).last_hidden_state[:, 0]
        hidden = F.gelu(F.linear(cls, state["text.proj.0.weight"]))
        vectors = F.normalize(F.linear(hidden, state["text.proj.2.weight"]))
    if not torch.isfinite(vectors).all() or vectors.shape[0] != len(sentences):
        raise ValueError("Invalid BiomedCLIP text vectors")
    return vectors, dict(model=CLIP, revision=clip.name, tokenizer_revision=bert.name,
                         weights_sha256=file_hash(checkpoint), vocab_sha256=file_hash(bert / "vocab.txt"),
                         logit_scale=float(state["logit_scale"].exp()) if "logit_scale" in state else None,
                         truncated=int((tokens["attention_mask"].sum(1) >= max_length).sum()))


def encode_prompts(hub):
    """Offline BiomedCLIP text tower only. Never tokenize patient identifiers or level lists."""
    prompts = [describe(*a) for a in ATTRIBUTES]
    vectors, info = encode_sentences(hub, prompts)
    if vectors.shape != (len(prompts), 512):
        raise ValueError("Invalid BiomedCLIP prompt vectors")
    info = {k: info[k] for k in ("model", "revision", "tokenizer_revision", "weights_sha256", "vocab_sha256")}
    return vectors, dict(info, prompts=prompts, fields=list(FIELDS))


def banks(vectors, seed):
    """All heads have identical input width and initial weights. SVD preserves centered dot products."""
    def compact(x):
        centered = x - x.mean(0)
        u, s, _ = torch.linalg.svd(centered, full_matrices=False)
        return F.pad(u * s / centered.square().sum(1).mean().sqrt(), (0, len(ATTRIBUTES) - len(s)))

    grade, narrow, bulge = torch.tensor(ATTRIBUTES).T
    structured = torch.cat([F.one_hot(grade - 1, 5), narrow[:, None].float(), bulge[:, None].float()], 1)
    text = compact(vectors)
    random = torch.randn(len(ATTRIBUTES), 512, generator=torch.Generator().manual_seed(seed))
    return dict(visual=torch.zeros_like(text), structured=compact(structured),
                random=compact(random), text=text)


class DiscHead(nn.Module):
    """Pixel classifier. A prompt modulates local visual channels by scale and bias."""
    def __init__(self, features, width=64):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.GELU())
        self.condition = nn.Linear(len(ATTRIBUTES), 2 * width, bias=False)
        self.score = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.condition.weight)

    def forward(self, x, prompt):
        scale, bias = self.condition(prompt).chunk(2, -1)
        return self.score(self.visual(x) * (1 + scale.tanh()) + bias).squeeze(-1)


def jitter(labels, spacing, rng):
    """Synthetic contour errors on labeled train slices only. Preserve non-disc foreground."""
    disc = labels >= 11
    outside, nearest = ndi.distance_transform_edt(~disc, sampling=spacing, return_indices=True)
    inside = ndi.distance_transform_edt(disc, sampling=spacing)
    signed = np.where(disc, inside, -outside)
    signed -= np.sign(signed) * min(spacing) / 2
    small = tuple(max(2, round(n*s / 4)) for n, s in zip(labels.shape, spacing))
    noise = ndi.zoom(rng.normal(size=small), np.array(labels.shape) / small, order=3)
    shifted = ndi.gaussian_filter(signed, 0.7 / np.array(spacing)) + 0.65 * noise + rng.normal(0, 0.3)
    return np.where((labels > 0) & ~disc, labels, np.where(shifted > 0, labels[tuple(nearest)], 0))


def points(image, labels, spacing):
    """Return (indices, predicted disc ID, features) for the one-pixel disc/background interface."""
    disc = labels >= 11
    bg = labels == 0
    rim = (disc & ndi.binary_dilation(bg, CROSS)) | (bg & ndi.binary_dilation(disc, CROSS))
    if not rim.any():
        return None
    y, x = np.nonzero(rim)
    # A background point can enter only the single disc touching it. Skip ambiguous contacts.
    high = ndi.maximum_filter(np.where(disc, labels, 0), footprint=CROSS)
    low = ndi.minimum_filter(np.where(disc, labels, 20), footprint=CROSS)
    keep = high[y, x] == low[y, x]
    y, x = y[keep], x[keep]
    if not y.size:
        return None
    level = high[y, x]
    # Sample MRI and mask patches in physical units. No ground truth enters this function.
    offsets = np.array([-4., -2., -1., -0.5, 0., 0.5, 1., 2., 4.], dtype=np.float32)
    dy, dx = np.meshgrid(offsets / spacing[0], offsets / spacing[1], indexing="ij")
    coords = np.array([y[:, None] + dy.ravel(), x[:, None] + dx.ravel()])
    sample = lambda a: ndi.map_coordinates(a.astype(np.float32), coords, order=1, mode="nearest")
    intensities = sample(image)
    local = intensities - intensities.mean(1, keepdims=True)
    features = np.concatenate([intensities, local / (0.15 + local.std(1, keepdims=True)),
                               sample(disc), sample(bg)], axis=1)
    return (y, x), level, features


def correct(labels, indices, level, logits, threshold=0.75):
    """Conservative edits. Preserve a core and require new pixels to touch a retained disc."""
    result = labels.copy()
    old = labels[indices]
    margin = np.log(threshold / (1 - threshold))
    remove = (old >= 11) & (logits < -margin)
    add = (old == 0) & (logits > margin)
    y, x = indices
    result[y[remove], x[remove]] = 0
    # Do not delete a component completely, even if the disc is only one pixel thick.
    for value in np.unique(old[remove]):
        components, count = ndi.label(labels == value, np.ones((3, 3)))
        lost = np.setdiff1d(np.arange(1, count + 1), np.unique(components[result == value]))
        if lost.size:
            result[np.isin(components, lost)] = value
    touching = ndi.maximum_filter(result, footprint=CROSS)[indices] == level
    selected = add & touching
    result[y[selected], x[selected]] = level[selected]
    return result
