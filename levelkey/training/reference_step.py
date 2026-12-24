"""Mean Teacher step for the reference arms; the frozen A source gets no gradients.

The EMA teacher sees the target and its references after the shared affine
augmentation, before intensity perturbation and CutMix. The student sees the
strong view, independently perturbed reference images, and CutMix-routed
references: a mixed-in region uses the donor sample's reference residual, so
each pixel is conditioned on references from the patient it came from.
"""
from itertools import chain

import torch

from levelkey.data.level_ruler import rectify_batch
from levelkey.data.tissue_anchor import anchor_keep, route_keep
from levelkey.training.augment import aligned_cutmix, strong_view
from levelkey.training.disc_alignment import alignment_weight
from levelkey.training.losses import segmentation_loss, masked_pseudo_loss, linear_ramp
from levelkey.training.row_ranking import ranking_loss


NEIGHBOR_INTENSITY_OFFSETS = (800000011, 1000000007)


def train_reference_step(model, optimizer, batch, cfg, device, step, alignment=None, row_column=None):
    model.train()
    image = batch['image'].to(device)
    label = batch['label'].to(device)
    labeled = batch['is_labeled'].to(device).bool()
    if not labeled.any() or not (~labeled).any():
        raise ValueError('Reference training requires both labeled and unlabeled targets')
    reference = {key: batch['reference_' + key].to(device) for key in ('image', 'probabilities', 'si', 'valid')}
    if cfg.row_bundle:
        for key in ('row_query','row_key'):
            reference[key] = batch['reference_' + key].to(device)
    neighbors = cfg.reference_sources in ('neighbors', 'case_neighbors')
    if neighbors:
        for key in ('neighbor_image', 'neighbor_probabilities', 'neighbor_valid'):
            reference[key] = batch['reference_' + key].to(device)
    select = lambda values, mask: {k: v[mask] for k, v in values.items()}
    ruler_metrics = {}
    with torch.no_grad():
        target = model.teachers[0](image[~labeled], reference=select(reference, ~labeled)).softmax(1)
        if cfg.pseudo_ruler != 'none':
            target, ruler_metrics = rectify_batch(target, batch, ~labeled, cfg)
        keep, anchor_metrics = None, {}
        if cfg.pseudo_anchor != 'none':
            keep, anchor_metrics = anchor_keep(target, batch['anchor_tissue'].to(device)[~labeled], cfg)
    seed = cfg.seed + step * 104729
    strong = strong_view(image, seed, cfg.noise_std, cfg.gain_std)
    condition = dict(reference)
    condition['image'] = strong_view(reference['image'], seed + 600000101, cfg.noise_std, cfg.gain_std)
    if neighbors:
        # One independent intensity stream per slot; offsets do not reuse any
        # existing stream, so the target, case reference and CutMix are unchanged.
        condition['neighbor_image'] = torch.cat([
            strong_view(reference['neighbor_image'][:, j:j+1], seed + offset, cfg.noise_std, cfg.gain_std)
            for j, offset in enumerate(NEIGHBOR_INTENSITY_OFFSETS)], 1)
    mixed, target, donor, mask = aligned_cutmix(strong[~labeled], target, seed + 17,
                                               cfg.cutmix_probability, return_routing=True)
    if keep is not None:
        keep = route_keep(keep, donor, mask)
    strong = strong.clone(); strong[~labeled] = mixed
    indices = torch.arange(len(image), device=device)
    indices[~labeled] = indices[~labeled][donor]
    condition['donor'] = indices
    condition['mix'] = image.new_zeros((len(image), 1, *image.shape[-2:]))
    condition['mix'][~labeled] = mask
    optimizer.zero_grad(set_to_none=True)
    student = model.students[0]
    record = cfg.row_bundle and (step == 0 or (step+1) % cfg.log_every == 0)
    if cfg.row_bundle:
        mixer = student.semantic_module
    if record:
        mixer.recorder = mixer.new_recorder(self_pairs=batch['reference_is_target'].tolist())
    if cfg.row_ranking_weight:
        captured = dict.fromkeys(batch['is_labeled'].nonzero().flatten().tolist())
        mixer.ranking_rows = captured
    aux_weight = alignment_weight(step) if alignment is not None else 0.
    if row_column is not None:
        student.residual_tap = {}
    try:
        if aux_weight:
            features, e1 = student.forward_features(strong, reference=condition, return_e1=True)
            logits = student.project(features)
        else:
            logits = student(strong, reference=condition)
    finally:
        if cfg.row_ranking_weight:
            mixer.ranking_rows = None
        if row_column is not None:
            tap, student.residual_tap = student.residual_tap, None
    supervised = segmentation_loss(logits[labeled], label[labeled])
    unsupervised, coverage = masked_pseudo_loss(logits[~labeled], target,
        cfg.confidence, cfg.background_confidence, cfg.background_weight, keep=keep)
    ramp = linear_ramp(step, cfg.warmup_steps, cfg.ramp_steps)
    weight = cfg.unsupervised_weight * ramp
    loss = supervised + weight * unsupervised
    if cfg.row_ranking_weight:
        rank_loss, rank_stats = ranking_loss(captured, label, batch['row_reference_label'].to(device),
                                             detailed=record)
        loss = loss + cfg.row_ranking_weight * rank_loss
        if record and mixer.cross_matrix is not None:
            rank_stats['cross_matrix_norm'] = float(mixer.cross_matrix.detach().norm())
    parameters = student.parameters()
    if aux_weight:
        aux, stats = alignment.loss(e1, batch, target, bool(mask.any()), step)
        loss = loss + aux_weight * aux
        parameters = chain(parameters, alignment.head.parameters())
        # This view only feeds the auxiliary loss. Measure its weighted E1 gradient.
        e1.retain_grad()
    if row_column is not None:
        split_loss, split_stats = row_column.loss(tap, label, labeled)
        loss = loss + row_column.weight * split_loss
        parameters = chain(parameters, row_column.heads.parameters())
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Nonfinite reference loss at step {step}')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    metrics = dict(loss=float(loss.detach()), supervised_s1=float(supervised.detach()),
        unsupervised_s1=float(unsupervised.detach()), unsupervised_weight=weight,
        grad_norm_s1=float(norm), ema_decay=model.update_teachers(),
        reference_self_pairs=int(batch['reference_is_target'].sum()),
        reference_names=list(batch['reference_name']), reference_indices=batch['reference_index'].tolist(),
        context_gamma=[float(m.gamma.detach()) for m in student.context_fusion])
    metrics.update({key + '_s1': value for key, value in coverage.items()})
    metrics.update(ruler_metrics)
    if aux_weight:
        metrics["disc_alignment"] = dict(**stats, loss=float(aux.detach()), weight=aux_weight,
                                         e1_grad_norm=float(e1.grad.norm()))
    metrics.update(anchor_metrics)
    if row_column is not None:
        metrics['row_column'] = dict(loss=float(split_loss.detach()), weight=row_column.weight,
                                     mode=row_column.mode, **split_stats)
    if cfg.row_ranking_weight:
        metrics['row_ranking'] = dict(weight=cfg.row_ranking_weight, **rank_stats)
    if record:
        metrics['row_semantics'] = mixer.recorder.summary()
        mixer.recorder = None
    if cfg.row_module == 'column':
        metrics['semantic_gate'] = float(mixer.gate.detach().tanh())
    metrics['reference_gates'] = [float(m.gate.detach().tanh()) for m in student.reference_adapters]
    if neighbors:
        metrics['reference_sources'] = cfg.reference_sources
        metrics['reference_neighbor_gates'] = [float(m.gate.detach().tanh()) for m in student.neighbor_adapters]
        metrics['reference_neighbor_slots'] = int(batch['reference_neighbor_present'].sum())
    return metrics
