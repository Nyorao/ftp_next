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
  levelfield/evaluation/upsample.py the predicted tissue map is therefore identical too.

What it cannot do: if most slices of a case agree on a wrong number, the field follows them.
"""
import math

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from levelfield.anatomy import CHAIN_LENGTH, DISC, VERTEBRA, compose, decompose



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
