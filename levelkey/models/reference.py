"""SI-windowed position-key reference branches after A's triplet CRF.

KV-pos: one case reference slice (frozen-A probabilities + image) per sample.
NB-pos: slices i-1 and i+1 of the target, with their frozen-A probabilities.
JOINT-pos: both branches, each with its own mask encoder, attention and gates;
their residuals are added to the same stride-8/16 CRF features.

Spatial axes are (AP, SI). Coordinates are normalized *unaugmented* SI pixel
centres, transported with the image, not row numbers in the augmented tensor.
K2 optionally redistributes the case E3 attention within original SI bins.
K2v2 leaves all position-key branches alone and adds a separate E3 residual
that weights the AP columns of one height by frozen text responses.
Values always come from the mask encoder.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from levelkey.models.unet import _group_count
from levelkey.models.slice_context import ContextUNet


def si_coordinates(batch, shape, device=None):
    h, w = shape
    y = (torch.arange(w, device=device, dtype=torch.float32) + .5) / w
    return y[None, None, None].expand(batch, 1, h, w).clone()


def spatial_resize(value, shape):
    return F.interpolate(value, size=shape, mode="area")


def position_encoding(y, width=128):
    frequency = torch.exp(torch.arange(0, width, 2, device=y.device) * (-math.log(10000.) / width))
    phase = y[..., None] * (2 * math.pi) * frequency
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)


class MaskEncoder(nn.Module):
    def __init__(self, output_channels):
        super().__init__()
        layers = []
        previous = 21
        for channels in (16, 32, 64, 128):
            layers.append(nn.Sequential(
                nn.Conv2d(previous, channels, 3, 2, 1, bias=False),
                nn.GroupNorm(_group_count(channels), channels), nn.LeakyReLU(.01),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.GroupNorm(_group_count(channels), channels), nn.LeakyReLU(.01)))
            previous = channels
        self.layers = nn.ModuleList(layers)
        self.outputs = nn.ModuleList(nn.Conv2d(c, out, 1) for c, out in zip((64, 128), output_channels))

    def forward(self, image, probabilities):
        x, values = torch.cat((image, probabilities), 1), []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i >= 2:
                values.append(self.outputs[i - 2](x))
        return values


class RowWindowAttention(nn.Module):
    """Position-key attention over the keys within +-window SI rows.

    ``key_norm``/``key`` never change the output (see ``forward``); they are
    kept so that the initialization stream, the AdamW update set and the
    checkpoint keys of the trained KV-pos/NB-pos/JOINT-pos runs are unchanged.
    They are also counted in the parameter totals of those runs.
    """
    def __init__(self, channels, window, dimension=128, heads=4):
        super().__init__()
        self.window = window
        self.dimension, self.heads, self.head_dim = dimension, heads, dimension // heads
        self.query_norm, self.key_norm = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.query = nn.Linear(channels, dimension, bias=False)
        self.key = nn.Linear(channels, dimension, bias=False)
        self.value = nn.Linear(channels, dimension, bias=False)
        self.output = nn.Conv2d(dimension, channels, 1)
        self.gate = nn.Parameter(torch.zeros(()))
        bias = -.5 * (torch.arange(-window, window + 1).float() / window).square()
        self.row_bias = nn.Parameter(bias[None].repeat(heads, 1))
        self.attention_macs = 0
        self.row_mixer = None

    def _bias(self, delta):
        index = (delta + self.window).clamp(0, 2 * self.window)
        lower = index.floor().long()
        upper = (lower + 1).clamp_max(2 * self.window)
        fraction = index - lower
        return self.row_bias[:, lower] * (1 - fraction) + self.row_bias[:, upper] * fraction

    def attend(self, q, k, v, qy, ky, qvalid, kvalid, rows, semantic=None):
        # Each batch element owns a reference bank. No cross-patient softmax.
        outputs = []
        for batch in range(len(q)):
            order = torch.argsort(ky[batch], stable=True)
            sy = ky[batch, order]
            query_y = qy[batch]
            radius = (self.window + 1e-5) / rows
            left = torch.searchsorted(sy.contiguous(), (query_y - radius).contiguous())
            right = torch.searchsorted(sy.contiguous(), (query_y + radius).contiguous(), right=True)
            width = max(1, int((right - left).max()))
            offset = torch.arange(width, device=q.device)[None]
            slots = offset < (right - left)[:, None]
            indices = order[(left[:, None] + offset).clamp_max(len(sy) - 1)]
            delta = (ky[batch, indices] - query_y[:, None]) * rows
            legal = slots & (delta.abs() <= self.window + 1e-5)
            legal &= (kvalid[batch, indices] > .999) & (qvalid[batch, :, None] > .999)
            key = k[batch, indices].reshape(len(query_y), -1, self.heads, self.head_dim)
            value = v[batch, indices].reshape_as(key)
            query = q[batch].reshape(-1, self.heads, self.head_dim)
            logits = torch.einsum("qhd,qkhd->hqk", query, key) / math.sqrt(self.head_dim)
            logits = logits + self._bias(delta)
            # Avoid NaNs when an entire query is padding or has no legal key.
            logits = logits.masked_fill(~legal[None], -1e9)
            weights = logits.softmax(-1) * legal[None]
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            if semantic is not None:
                weights = self.row_mixer(semantic, batch, weights, indices, legal, query_y,
                                         ky[batch], rows, kvalid[batch])
            output = torch.einsum("hqk,qkhd->qhd", weights, value).flatten(1)
            outputs.append(output)
            self.attention_macs += 2 * len(query_y) * indices.shape[1] * self.dimension
        return torch.stack(outputs)

    def forward(self, feature, key_image, value_mask, qsi, ksi, qvalid, kvalid, fields=None):
        b, c, h, w = feature.shape
        flatten = lambda x: x.flatten(2).transpose(1, 2)
        qy, ky = qsi.flatten(1), ksi.flatten(1)
        q_image = self.query_norm(flatten(feature))
        q = self.query(q_image) + position_encoding(qy * w, self.dimension)
        semantic = None
        if key_image is None:
            # Neighbour branch: keys are SI positions only.
            k = position_encoding(ky * w, self.dimension)
        else:
            # Case branch (KV-pos): the key projection of the reference
            # features is multiplied by zero, so keys are again SI positions
            # only. Kept bit for bit; see the class docstring.
            k_image = self.key_norm(flatten(key_image))
            content = self.key(k_image)
            k = content * 0. + position_encoding(ky * w, self.dimension)
            if self.row_mixer is not None:
                if fields is None:
                    raise ValueError('K2 requires target and reference row features')
                semantic = self.row_mixer.prepare(q_image, k_image, fields)
        v = self.value(flatten(value_mask))
        result = self.attend(q, k, v, qy, ky, qvalid.flatten(1), kvalid.flatten(1), w, semantic)
        residual = self.gate.tanh() * self.output(result.transpose(1, 2).reshape(b, self.dimension, h, w))
        # output has a bias; no eligible bank must still produce exactly zero.
        with torch.no_grad():
            key_y = ky.masked_fill(kvalid.flatten(1) <= .999, float('inf'))
            distance = (qy[:, :, None] - key_y[:, None]).abs().amin(-1)
            available = ((distance * w <= self.window + 1e-5) & (qvalid.flatten(1) > .999)).reshape(b, 1, h, w)
        return residual * available


REFERENCE_SOURCES = ("case", "neighbors", "case_neighbors")
# Offset for the neighbour branch's private initialization stream (see below).
NEIGHBOR_INIT_OFFSET = 7919


class ReferenceContextUNet(ContextUNet):
    """A's triplet CRF plus SI-windowed reference banks at stride 8/16.

    ``reference_sources`` chooses the banks: ``case`` (KV-pos) is one case
    reference slice; ``neighbors`` (NB-pos) is a separate bank built from
    slices i-1 and i+1; ``case_neighbors`` (JOINT-pos) adds both residuals to
    the same CRF output.
    """
    reference_condition = "position"

    def __init__(self, num_classes, base_channels, max_channels, mode="adaptive",
                 reference_windows=(2, 1), reference_sources="case", row_bundle="", row_bundle_sha256="",
                 row_cross_match=False, row_module="mixer"):
        super().__init__(num_classes, base_channels, max_channels, mode)
        if reference_sources not in REFERENCE_SOURCES:
            raise ValueError("Unknown reference_sources")
        self.reference_sources = reference_sources
        self.uses_case_reference = reference_sources in ("case", "case_neighbors")
        self.uses_neighbor_reference = reference_sources in ("neighbors", "case_neighbors")
        self.reference_teacher_path = ""
        self.reference_teacher_sha256 = ""
        self.row_bundle = row_bundle
        self.row_bundle_sha256 = row_bundle_sha256
        # Training only: a dict here receives the E3 residuals of the next decode.
        self.residual_tap = None
        channels = [self.widths[k] for k in (3, 4)]
        if self.uses_case_reference:
            with torch.random.fork_rng(devices=[]):
                self.mask_encoder = MaskEncoder(channels)
                self.reference_adapters = nn.ModuleList(
                    RowWindowAttention(c, w) for c, w in zip(channels, reference_windows))
        else:
            self.mask_encoder = None
            self.reference_adapters = nn.ModuleList()
        self.neighbor_mask_encoder = None
        self.neighbor_adapters = nn.ModuleList()
        if self.uses_neighbor_reference:
            with torch.random.fork_rng(devices=[]):
                # The case block above is forked, so the generator here is the
                # post-backbone state in every arm. Reseeding from one draw of
                # it gives the neighbour branch identical weights in the
                # neighbour-only and joint arms, distinct from the case branch.
                seed = int(torch.randint(0, 2 ** 31 - 1, ()))
                torch.random.default_generator.manual_seed(seed + NEIGHBOR_INIT_OFFSET)
                self.neighbor_mask_encoder = MaskEncoder(channels)
                self.neighbor_adapters = nn.ModuleList(
                    RowWindowAttention(c, w) for c, w in zip(channels, reference_windows))
        self.column_attention = None
        if row_bundle and row_module == "column":
            from levelkey.models.column_attention import ColumnAttention
            with torch.random.fork_rng(devices=[]):
                self.column_attention = ColumnAttention(channels[0], cross_match=row_cross_match)
        elif row_bundle:
            from levelkey.models.row_semantics import RowMixer
            with torch.random.fork_rng(devices=[]):
                self.reference_adapters[0].row_mixer = RowMixer(channels[0], reference_windows[0],
                                                               cross_match=row_cross_match)

    @property
    def semantic_module(self):
        """The text-driven E3 module (K2v2 or K2) that holds the log and ranking taps."""
        return self.reference_adapters[0].row_mixer if self.column_attention is None else self.column_attention

    def prepare_reference(self, image, probabilities, si, valid, encoded=None):
        if image.ndim != 4 or image.shape[1] != 1 or probabilities.shape != (len(image), 20, *image.shape[-2:]):
            raise ValueError("Reference image/probability shape mismatch")
        if si.shape != image.shape or valid.shape != image.shape:
            raise ValueError("Reference coordinates/validity must align with its image")
        if not all(torch.isfinite(v).all() for v in (image, probabilities, si, valid)):
            raise ValueError("Nonfinite reference input")
        keys = (self.encode(image) if encoded is None else encoded)[3:]
        if self.training:
            values = self.mask_encoder(image, probabilities)
        else:
            chunks = []
            for start in range(0, len(image), self.inference_microbatch):
                im, pr = image[start:start+self.inference_microbatch], probabilities[start:start+self.inference_microbatch]
                n = len(im)
                im = self._pad(im); pr = self._pad(pr)
                chunks.append([v[:n] for v in self.mask_encoder(im, pr)])
            values = [torch.cat([chunk[k] for chunk in chunks]) for k in range(2)]
        shapes = [v.shape[-2:] for v in keys]
        return [dict(key=key, value=value, si=spatial_resize(si, shape), valid=spatial_resize(valid, shape))
                for key, value, shape in zip(keys, values, shapes)]

    def encode_neighbor_values(self, image, probabilities):
        """Per-slice neighbour values, [N,1,H,W] + [N,20,H,W] -> stride 8/16."""
        if self.neighbor_mask_encoder is None:
            raise ValueError("This model has no neighbour reference branch")
        if image.ndim != 4 or image.shape[1] != 1 or probabilities.shape != (len(image), 20, *image.shape[-2:]):
            raise ValueError("Neighbour image/probability shape mismatch")
        if not (torch.isfinite(image).all() and torch.isfinite(probabilities).all()):
            raise ValueError("Nonfinite neighbour input")
        if self.training:
            return self.neighbor_mask_encoder(image, probabilities)
        chunks = []
        for start in range(0, len(image), self.inference_microbatch):
            im, pr = image[start:start+self.inference_microbatch], probabilities[start:start+self.inference_microbatch]
            n = len(im)
            chunks.append([v[:n] for v in self.neighbor_mask_encoder(self._pad(im), self._pad(pr))])
        return [torch.cat([chunk[k] for chunk in chunks]) for k in range(2)]

    @staticmethod
    def neighbor_bank(values, si, valid):
        """Stack the slots of each sample along AP into one key set per sample.

        values: per level [B,S,C,h,w]; si: [B,1,H,W]; valid: [B,S,H,W] with a
        zero map for a slot that lies outside the volume. All slots share the
        target affine, hence the same SI map. Slots of one sample share one
        softmax; different samples never do.
        """
        bank = []
        for value in values:
            b, s, c, h, w = value.shape
            if valid.shape != (b, s, *si.shape[-2:]) or si.shape[:2] != (b, 1):
                raise ValueError("Neighbour bank coordinates/validity mismatch")
            bank.append(dict(value=value.transpose(1, 2).reshape(b, c, s * h, w),
                             si=spatial_resize(si, (h, w)).repeat(1, 1, s, 1),
                             valid=spatial_resize(valid, (h, w)).reshape(b, 1, s * h, w)))
        return bank

    def prepare_neighbors(self, reference):
        image, probabilities, valid = (reference["neighbor_image"], reference["neighbor_probabilities"],
                                       reference["neighbor_valid"])
        b, s = image.shape[:2]
        if image.ndim != 4 or probabilities.shape != (b, s, 20, *image.shape[-2:]) or valid.shape != image.shape:
            raise ValueError("Expected neighbour image [B,S,H,W], probabilities [B,S,20,H,W], validity [B,S,H,W]")
        if not torch.isfinite(valid).all():
            raise ValueError("Nonfinite neighbour validity")
        values = self.encode_neighbor_values(image.reshape(b * s, 1, *image.shape[-2:]),
                                             probabilities.reshape(b * s, 20, *image.shape[-2:]))
        return self.neighbor_bank([v.reshape(b, s, *v.shape[1:]) for v in values], reference["si"], valid)

    @staticmethod
    def select_bank(bank, indices):
        return [{key: None if value is None else value[indices] for key, value in level.items()} for level in bank]

    def _pad(self, value):
        if len(value) < self.inference_microbatch:
            value = torch.cat((value, value.new_zeros((self.inference_microbatch-len(value), *value.shape[1:]))))
        return value

    def decode_reference(self, triplets, bank, query_si, query_valid, donor=None, mix=None, neighbor_bank=None):
        skips = [triplets[0][:, 1], triplets[1][:, 1]]
        skips.extend(fuse(value) for fuse, value in zip(self.context_fusion, triplets[2:]))
        if bank is None and neighbor_bank is None:
            return self.decode_features(skips)
        for offset, level in enumerate((3, 4)):
            original = skips[level]
            shape = original.shape[-2:]
            qsi, qvalid = spatial_resize(query_si, shape), spatial_resize(query_valid, shape)
            def case_residual(reference, si, valid, active):
                fields = None
                if self.row_bundle and offset == 0 and self.column_attention is None:
                    fields = reference['row_query'], reference['row_key'], active.flatten(1)
                return self.reference_adapters[offset](original, reference["key"], reference["value"],
                    si, reference["si"], valid, reference["valid"], fields)
            def column_residual(reference, si, valid, active):
                return self.column_attention(reference["value"], si, reference["si"], valid, reference["valid"],
                                             reference["row_query"], reference["row_key"], active)
            def neighbor_residual(reference, si, valid, active):
                return self.neighbor_adapters[offset](original, None, reference["value"],
                    si, reference["si"], valid, reference["valid"])
            def routed(residual, level_bank):
                mixed = donor is not None and mix is not None and bool(mix.any())
                mask = spatial_resize(mix, shape) if mixed else None
                recorder = self.semantic_module.recorder if mixed and 'row_query' in level_bank else None
                if recorder is not None:
                    recorder.source = None
                own = residual(level_bank, qsi, qvalid, 1-mask if mixed else qvalid)
                if mixed:
                    other = {key: None if value is None else value[donor] for key, value in level_bank.items()}
                    if recorder is not None:
                        recorder.source = donor.tolist()
                    borrowed = residual(other, qsi[donor], qvalid[donor], mask)
                    own = own * (1 - mask) + borrowed * mask
                return own
            value = original
            if bank is not None:
                value = value + routed(case_residual, bank[offset])
                if self.column_attention is not None and offset == 0:
                    value = value + routed(column_residual, bank[offset])
            if neighbor_bank is not None:
                value = value + routed(neighbor_residual, neighbor_bank[offset])
            if self.residual_tap is not None and offset == 0:
                self.residual_tap.update(context=original - triplets[level][:, 1], position=value - original,
                                         si=qsi, valid=qvalid)
            skips[level] = value
        return self.decode_features(skips)

    def forward_features(self, images, reference=None, *, return_e1=False):
        if return_e1 and (not self.training or reference is None):
            raise ValueError("The centre E1 tap is only used during reference training")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Reference model requires an unchanged local triplet")
        encoded = self.encode(images.reshape(-1, 1, *images.shape[-2:]))
        triplets = [v.reshape(len(images), 3, *v.shape[1:]) for v in encoded]
        if reference is None:
            return self.context_features(triplets)
        bank = (self.prepare_reference(reference["image"], reference["probabilities"],
            reference["si"], reference["valid"]) if self.uses_case_reference else None)
        if self.row_bundle:
            bank[0].update(row_query=reference['row_query'], row_key=reference['row_key'])
        neighbors = self.prepare_neighbors(reference) if self.uses_neighbor_reference else None
        if not self.training:
            if reference.get('donor') is not None:
                raise ValueError('CutMix routing is training-only')
            pad_bank = lambda levels, start, end: None if levels is None else [
                {k: None if v is None else self._pad(v[start:end]) for k, v in level.items()} for level in levels]
            results = []
            for start in range(0, len(images), self.inference_microbatch):
                end = min(len(images), start+self.inference_microbatch)
                results.append(self.decode_reference([self._pad(v[start:end]) for v in triplets],
                    pad_bank(bank, start, end), self._pad(reference['si'][start:end]),
                    self._pad(reference['valid'][start:end]),
                    neighbor_bank=pad_bank(neighbors, start, end))[:end-start])
            return torch.cat(results)
        features = self.decode_reference(triplets, bank, reference["si"], reference["valid"],
                                         reference.get("donor"), reference.get("mix"), neighbors)
        # The reference encoders may have been called since the target was encoded.
        return (features, triplets[1][:, 1]) if return_e1 else features

    def forward(self, images, reference=None):
        return self.project(self.forward_features(images, reference))

    def forward_with_features(self, images, reference=None):
        features = self.forward_features(images, reference)
        return self.project(features), features
