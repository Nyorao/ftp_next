"""Case-level spine coordinate field: closed-form Bayesian numbering across a patient's slices.

All sagittal slices of a scan share scanner coordinates, so "which level is this?" is one
smooth function of position per patient and one label per structure, not one decision per
pixel. The model is

    u(x) = phi(x)^T theta,  theta ~ N(m0, S0)                      one theta per patient
    s_j ~ (1 - e) N(u(x_j), sigma^2) + e / 18                      network vote j on another slice
    P(level of structure k) ~ N(s; mean of u over k, tau_k^2) * ((1 - e) q_k(s) + e / 9)

phi is a tensor product of Chebyshev polynomials in the craniocaudal (SI) and anteroposterior
(AP) coordinates plus a linear through-plane term; (m0, S0) come from the labelled patients;
sigma is the known spread of a structure around its chain position; e, the share of votes that
contradict the curve, is estimated per case and also limits how far a slice may trust its own
numbering q_k. EM alternates

    E: responsibility of every (pixel, chain position) under the current curve
    M: weighted ridge regression for theta and the outlier share e, both closed form

The slice being labelled never votes for itself (leave-one-slice-out). Properties the tests check:

* no trainable parameter; without usable context the network output is returned unchanged;
* any number of context slices, in any order;
* only p(level | tissue) can change, never a tissue probability; with the tissue-first decoding of
  decide() the predicted tissue map is therefore identical too.

What it cannot do: if most slices of a case agree on a wrong number, the field follows them.

Copied from the LevelField branch (levelfield/anatomy.py, models/field.py, training/engine.py at
2832c6c) for tools/field_check.py. It lives in tools/, not in levelkey/, so that the sources
hashed by training runs do not change; no training or inference code uses it.

SPIDER class IDs as (tissue, level) pairs and as positions on the spine chain.

SPIDER counts from the caudal end: vertebra 1 = L5 ... 9 = T9, disc 11 = L5/S1 ...
19 = T9/T10, 10 = canal. Along the spine the two numbered tissues alternate:

    chain   0       1    2       3    4       5   ...  16       17
            L5/S1   L5   L4/L5   L4   L3/L4   L3  ...  T9/T10   T9

so discs sit at even and vertebrae at odd chain positions. Two structures of the same
tissue are always two chain units apart, with the other tissue between them.
"""
import math

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from levelkey.data.dataset import _case_id

NUM_CLASSES = 20
CHAIN_LENGTH = 18
BACKGROUND, VERTEBRA, CANAL, DISC = range(4)
TISSUES = ("background", "vertebra", "canal", "disc")
CANAL_CLASS = 10

# chain position -> class ID (0 -> 11, 1 -> 1, 2 -> 12, ...)
CHAIN_CLASS = tuple(11 + s // 2 if s % 2 == 0 else (s + 1) // 2 for s in range(CHAIN_LENGTH))
DISC_POSITIONS = tuple(range(0, CHAIN_LENGTH, 2))
VERTEBRA_POSITIONS = tuple(range(1, CHAIN_LENGTH, 2))
# class ID -> tissue
CLASS_TISSUE = tuple([BACKGROUND] + [VERTEBRA] * 9 + [CANAL] + [DISC] * 9)


def _chain(p):
    """Interleave disc and vertebra channels: p[:, CHAIN_CLASS] without advanced indexing, whose
    deterministic CUDA backward is slow."""
    return torch.stack((p[:, 11:20], p[:, 1:10]), 2).flatten(1, 2)


def tissue_mass(probabilities):
    """20-class probabilities [N,20,H,W] -> tissue probabilities [N,4,H,W]."""
    p = probabilities
    return torch.stack((p[:, 0], p[:, 1:10].sum(1), p[:, CANAL_CLASS], p[:, 11:20].sum(1)), 1)


def chain_mass(probabilities):
    """20-class probabilities -> mass at each chain position [N,18,H,W] (background and canal dropped)."""
    return _chain(probabilities)


def compose(tissue_log, chain_logits):
    """log p(class) = log p(tissue) + log p(level | tissue).

    tissue_log: log-probabilities [N,4,H,W]; chain_logits: [N,18,H,W]. The level
    distribution of a tissue is a softmax over that tissue's nine chain positions only,
    so nothing added to chain_logits can move probability between tissues.
    """
    vertebra = chain_logits[:, 1::2].log_softmax(1) + tissue_log[:, VERTEBRA:VERTEBRA + 1]
    disc = chain_logits[:, 0::2].log_softmax(1) + tissue_log[:, DISC:DISC + 1]
    return torch.cat((tissue_log[:, :1], vertebra, tissue_log[:, CANAL:CANAL + 1], disc), 1)


def decompose(log_probabilities):
    """Inverse of compose up to a per-tissue constant: (tissue_log [N,4], chain_logits [N,18])."""
    p = log_probabilities
    tissue = torch.stack((p[:, 0], p[:, 1:10].logsumexp(1), p[:, CANAL_CLASS], p[:, 11:20].logsumexp(1)), 1)
    return tissue, _chain(p)


def decide(probabilities, tissue_first):
    """Class map [H,W] of [20,H,W] probabilities.

    Flat networks: argmax over the 20 classes. Networks with separate tissue and level factors
    (tissue_first): the most likely tissue, then the most likely level of that tissue, so that
    nothing that only changes levels can move a tissue border."""
    if not tissue_first:
        return probabilities.argmax(0)
    tissue = tissue_mass(probabilities[None])[0].argmax(0)
    vertebra, disc = probabilities[1:10].argmax(0) + 1, probabilities[11:20].argmax(0) + 11
    labels = torch.where(tissue == VERTEBRA, vertebra, torch.where(tissue == DISC, disc, torch.zeros_like(disc)))
    return torch.where(tissue == CANAL, torch.full_like(labels, CANAL_CLASS), labels)


def chebyshev(x, degree):
    values = [torch.ones_like(x), x]
    for _ in range(degree - 1):
        values.append(2 * x * values[-1] - values[-2])
    return torch.stack(values[:degree + 1], -1)


class CaseField(nn.Module):
    def __init__(self, si_degree=3, ap_degree=2, sigmas=(1.0, 0.7, 0.5, 0.5, 0.5), structure_sigma=0.4, outlier=0.1,
                 outlier_strength=20.0, effective_votes=60.0, stride=8, tilt_std=0.5):
        super().__init__()
        self.si_degree, self.ap_degree = int(si_degree), int(ap_degree)
        # sigma is annealed so that the first fits still see shifted votes; the last value is the
        # geometric spread (a vertebral body covers about +-0.75 chain units, a disc +-0.25).
        self.sigmas, self.stride = tuple(float(v) for v in sigmas), int(stride)
        # The centre of a structure lies closer to its chain position than its single pixels do.
        self.structure_sigma = float(structure_sigma)
        self.outlier, self.outlier_strength = float(outlier), float(outlier_strength)
        self.effective_votes = float(effective_votes)
        in_plane = (self.si_degree + 1) * (self.ap_degree + 1)
        self.dimension = in_plane + 1
        # Weak generic prior until fit_prior() sees the labelled cases: the FOV holds about
        # 7 vertebrae + 7 discs and chain positions fall from cranial (row 0) to caudal.
        mean = torch.zeros(self.dimension, dtype=torch.float64)
        mean[0], mean[1 * (self.ap_degree + 1)] = 7.0, -7.0
        std = torch.full((self.dimension,), 2.0, dtype=torch.float64)
        std[-1] = tilt_std
        self.register_buffer("prior_mean", mean)
        self.register_buffer("prior_precision", torch.diag(std ** -2))
        self.register_buffer("prior_fits", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------- geometry ---

    def basis(self, height, width, device):
        """phi at pixel centres, [H*W, D]; axis -2 is AP, axis -1 is SI (network layout)."""
        ap = (torch.arange(height, device=device, dtype=torch.float64) + 0.5) / height * 2 - 1
        si = (torch.arange(width, device=device, dtype=torch.float64) + 0.5) / width * 2 - 1
        plane = torch.einsum("wi,ha->hwia", chebyshev(si, self.si_degree), chebyshev(ap, self.ap_degree))
        plane = plane.reshape(height * width, -1)
        return torch.cat((plane, plane.new_zeros(len(plane), 1)), 1)

    def pool(self, mass):
        """Average chain mass over stride x stride cells: [..., 18, H, W] -> [..., cells, 18]."""
        shape = mass.shape
        pooled = torch.nn.functional.avg_pool2d(mass.reshape(-1, *shape[-3:]), self.stride)
        return pooled.flatten(2).transpose(1, 2).reshape(*shape[:-3], -1, shape[-3])

    # ------------------------------------------------------------ inference ---

    @torch.no_grad()
    def infer(self, votes, dz, valid=None):
        """Posterior of the field of each target slice from its context slices.

        votes [T,S,J,18] pooled chain mass; dz [T,S] signed slice offsets (context - target);
        valid [T,S] bool. Returns dict(theta [T,D], covariance [T,D,D], outlier [T], mass [T]).
        """
        votes, dz = votes.double(), dz.double() / 8.0
        if valid is not None:
            votes = votes * valid[..., None, None]
        targets, slices, cells, _ = votes.shape
        side = math.isqrt(cells)
        if side * side != cells:
            raise ValueError("The field expects square network inputs")
        full = self.basis(side, side, votes.device)[None, None].expand(targets, slices, -1, -1).clone()
        full[..., -1] = dz[..., None]                 # through-plane term, constant within a slice
        positions = torch.arange(CHAIN_LENGTH, device=votes.device, dtype=torch.float64)
        total = votes.sum((1, 2, 3))
        outlier = votes.new_full((targets,), self.outlier)
        theta, factor = None, None
        responsibility = votes
        for step, sigma in enumerate((None, *self.sigmas)):
            if step:
                centre = torch.einsum("tsjd,td->tsj", full, theta)
                density = (-(positions - centre[..., None]) ** 2 / (2 * sigma ** 2)).exp()
                inlier = (1 - outlier)[:, None, None, None] * density / (sigma * math.sqrt(2 * math.pi))
                responsibility = votes * inlier / (inlier + outlier[:, None, None, None] / CHAIN_LENGTH)
                kept = responsibility.sum((1, 2, 3))
                # Beta prior on the outlier share, worth outlier_strength votes.
                count = total.clamp_max(self.effective_votes)
                share = 1 - kept / total.clamp_min(1e-12)
                outlier = ((share * count + self.outlier * self.outlier_strength)
                           / (count + self.outlier_strength)).clamp(1e-3, 0.999)
            weight = responsibility.sum(-1)
            mass = weight.sum((1, 2))
            # Neighbouring pixels are not independent observations: the whole context counts as
            # at most effective_votes of them, less if it shows hardly any spine.
            scale = self.effective_votes / mass.clamp_min(self.effective_votes)
            scale = (scale / (sigma or self.sigmas[0]) ** 2)[:, None]
            weighted = full * weight[..., None]
            precision = torch.einsum("tsjd,tsje->tde", weighted, full) * scale[..., None] + self.prior_precision
            moment = torch.einsum("tsjd,tsj->td", full, (responsibility * positions).sum(-1)) * scale
            moment = moment + self.prior_precision @ self.prior_mean
            factor = torch.linalg.cholesky(precision)
            theta = torch.cholesky_solve(moment[..., None], factor)[..., 0]
        return dict(theta=theta, covariance=torch.cholesky_inverse(factor), outlier=outlier, mass=total)

    def coordinate(self, posterior, height, width):
        """Posterior mean and variance of the coordinate u on a pixel grid, each [T,H,W]."""
        phi = self.basis(height, width, posterior["theta"].device)   # the target itself has dz = 0
        mean = posterior["theta"] @ phi.T
        variance = torch.einsum("jd,tde,je->tj", phi, posterior["covariance"], phi)
        shape = (len(mean), height, width)
        return mean.reshape(shape), variance.reshape(shape)

    def structures(self, tissue, coordinate):
        """Structures of one slice: {tissue: (integer map, 0 = none, number of structures)}.

        A structure is a 2D connected component of the predicted tissue. One vertebra spans about
        1.5 chain units, two touching ones about 3.5; a component longer than 2.6 (touching facet
        joints, fused bodies) is cut at the field's level boundaries. NumPy arrays [H,W].
        """
        output = {}
        for value, parity in ((VERTEBRA, 1), (DISC, 0)):
            components, count = ndimage.label(tissue == value)
            if count:
                numbers = np.arange(1, count + 1)
                span = (ndimage.maximum(coordinate, components, numbers)
                        - ndimage.minimum(coordinate, components, numbers))
                long = np.concatenate(([False], span > 2.6))[components]
                if long.any():
                    level = np.clip(np.round((coordinate - parity) / 2).astype(np.int64), -20, 20) + 21
                    key = components.astype(np.int64) * 64 + np.where(long, level, 0)
                    values, inverse = np.unique(key[components > 0], return_inverse=True)
                    components[components > 0] = inverse.reshape(-1) + 1
                    count = len(values)
            output[value] = (components, count)
        return output

    def evidence(self, positions, centre, spread):
        """log N(chain position; field at a structure's centre), up to a constant, [structures, 9]."""
        return -(positions - centre[:, None]) ** 2 / (2 * (spread + self.structure_sigma ** 2))[:, None]

    @torch.no_grad()
    def number(self, log_probabilities, posterior, minimum_mass=1.0, grow=3):
        """Re-number the target slices: 20-class log-probabilities in, the same with new levels out.

        Every structure gets one level distribution: the network's average level vote inside it,
        trusted up to the case's outlier share, times the field at its centre. Tissue
        probabilities are returned untouched. Structures are grown by ``grow`` pixels so soft
        borders read the level of the structure they belong to; other pixels, and targets whose
        context shows less than minimum_mass cells of spine, keep the network's levels.
        Connected components are a host operation, so this runs in NumPy.
        """
        tissue_log, chain = decompose(log_probabilities)
        mean, variance = (v.cpu().numpy() for v in self.coordinate(posterior, *chain.shape[-2:]))
        tissue = tissue_log.argmax(1).cpu().numpy()
        usable = (posterior["mass"] >= minimum_mass).tolist()
        host = chain.cpu().numpy().copy()
        for index, outlier in enumerate(posterior["outlier"].tolist()):
            if not usable[index]:
                continue
            parts = self.structures(tissue[index], mean[index])
            for value, parity in ((VERTEBRA, 1), (DISC, 0)):
                core, count = parts[value]
                if not count:
                    continue
                inside = core > 0
                owner = core[inside]
                size = np.bincount(owner, minlength=count + 1).clip(1).astype(np.float64)
                average = lambda values: np.bincount(owner, values, count + 1) / size
                local = host[index, parity::2][:, inside].astype(np.float64)
                local = np.exp(local - local.max(0))
                own = np.stack([average(level) for level in local / local.sum(0)], 1)
                positions = np.arange(parity, CHAIN_LENGTH, 2, dtype=np.float64)
                level = self.evidence(positions, average(mean[index][inside]), average(variance[index][inside]))
                level = level + np.log((1 - outlier) * own + outlier / 9)
                level = level - np.logaddexp.reduce(level, axis=1, keepdims=True)
                grown = core
                for _ in range(grow):
                    grown = np.where(grown == 0, ndimage.maximum_filter(grown, 3, mode="constant"), grown)
                target = grown > 0
                host[index, parity::2][:, target] = level[grown[target]].T
        return compose(tissue_log, torch.from_numpy(host).to(chain))

    # ---------------------------------------------------------------- prior ---

    @torch.no_grad()
    def fit_one(self, votes, ridge=1e-2):
        """Least-squares field of single slices ([N,J,18] one-hot mass) for the empirical prior."""
        votes = votes.double()
        side = math.isqrt(votes.shape[1])
        phi = self.basis(side, side, votes.device)[:, :-1]
        positions = torch.arange(CHAIN_LENGTH, device=votes.device, dtype=torch.float64)
        weight = votes.sum(-1)
        weight = weight / weight.sum(1, keepdim=True)
        target = (votes * positions).sum(-1) / votes.sum((1, 2))[:, None]
        start = self.prior_mean[:-1]
        gram = torch.einsum("jd,nj,je->nde", phi, weight, phi)
        moment = torch.einsum("jd,nj->nd", phi, target) - torch.einsum("nde,e->nd", gram, start)
        eye = torch.eye(phi.shape[1], dtype=phi.dtype, device=phi.device) * ridge
        return start + torch.linalg.solve(gram + eye, moment[..., None])[..., 0]

    @torch.no_grad()
    def set_prior(self, thetas, groups, shrink=0.5, inflation=2.0, floor=0.1):
        """Empirical Bayes: mean and shrunk covariance of labelled-slice fields.

        groups holds the case of each row; every case has the same total weight. inflation
        covers the few labelled patients (17 at 10%), shrink pulls correlations to zero.
        """
        thetas = thetas.double().to(self.prior_mean.device)
        cases = sorted(set(groups))
        if len(cases) < 2:
            return False
        weight = thetas.new_tensor([1.0 / groups.count(g) for g in groups]) / len(cases)
        mean = weight @ thetas
        centred = thetas - mean
        covariance = centred.T @ (centred * weight[:, None])
        diagonal = torch.diag(covariance.diagonal())
        covariance = inflation * ((1 - shrink) * covariance + shrink * diagonal)
        covariance = covariance + floor ** 2 * torch.eye(len(covariance), dtype=covariance.dtype,
                                                         device=covariance.device)
        self.prior_mean[:-1] = mean
        self.prior_precision[:-1, :-1] = torch.linalg.inv(covariance)
        self.prior_fits.fill_(len(thetas))
        return True


def fit_field_prior(field, dataset, labeled, draws=3):
    """Empirical prior of the coordinate field from the labelled training slices (labels only).

    Each labelled slice is fitted under its augmentation of ``draws`` epochs. The returned
    agreement is a check of the polynomial itself: the share of labelled numbered pixels
    (vertebral bodies, arches and discs) for which the nearest chain position of their own
    tissue, under their own slice's fitted curve, is the true one.
    """
    epoch = dataset.epoch
    device = field.prior_mean.device
    rows, groups, agreeing, numbered = [], [], 0, 0
    try:
        for draw in range(draws):
            dataset.set_epoch(draw)
            for start in range(0, len(labeled), 32):
                samples = [dataset[i] for i in labeled[start:start + 32]]
                labels = torch.stack([sample["label"] for sample in samples]).to(device)
                chain = torch.stack([labels == c for c in CHAIN_CLASS], 1)
                votes = field.pool(chain.float())
                levels = (chain.flatten(2).sum(-1) > 0).sum(1)
                keep = ((levels >= 5) & (votes.sum((1, 2)) >= 4)).cpu()
                if not keep.any():
                    continue
                theta = field.fit_one(votes[keep.to(device)])
                rows.append(theta)
                groups += [_case_id(sample["file_name"]) for sample, ok in zip(samples, keep.tolist()) if ok]
                phi = field.basis(*labels.shape[-2:], device)[:, :-1]
                coordinate = (theta @ phi.T).reshape(-1, *labels.shape[-2:])
                kept = chain[keep.to(device)]
                position = kept.double().argmax(1)
                mask = kept.any(1)
                agreeing += int(((coordinate - position).abs()[mask] < 1).sum())
                numbered += int(mask.sum())
    finally:
        dataset.set_epoch(epoch)
    fitted = bool(rows) and field.set_prior(torch.cat(rows), groups)
    return dict(fitted=fitted, slices=len(groups), cases=len(set(groups)), draws=draws,
                polynomial_level_agreement=agreeing / numbered if numbered else None,
                mean=field.prior_mean.tolist(),
                std=torch.linalg.inv(field.prior_precision).diagonal().sqrt().tolist())
