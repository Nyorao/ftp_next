"""Mean Teacher step for the reference arms; the frozen A source gets no gradients.

The EMA teacher sees the target and its references after the shared affine
augmentation, before intensity perturbation and CutMix. The student sees the
strong view, independently perturbed reference images, and CutMix-routed
references: a mixed-in region uses the donor sample's reference residual, so
each pixel is conditioned on references from the patient it came from.
"""
from itertools import chain

import torch

from levelkey.data.grade_level import activity, route_proposal, usable_proposals
from levelkey.data.level_ruler import rectify_batch
from levelkey.data.tissue_anchor import anchor_keep, route_keep
from levelkey.models.detail import repeat2
from levelkey.training.augment import aligned_cutmix, strong_view
from levelkey.training.disc_alignment import alignment_weight
from levelkey.training.losses import segmentation_loss, masked_pseudo_loss, linear_ramp


NEIGHBOR_INTENSITY_OFFSETS = (800000011, 1000000007)


def train_reference_step(model, optimizer, batch, cfg, device, step, alignment=None):
    model.train()
    image = batch['image'].to(device)
    label = batch['label'].to(device)
    labeled = batch['is_labeled'].to(device).bool()
    if not labeled.any() or not (~labeled).any():
        raise ValueError('Reference training requires both labeled and unlabeled targets')
    reference = {key: batch['reference_' + key].to(device) for key in ('image', 'probabilities', 'si', 'valid')}
    neighbors = cfg.reference_sources in ('neighbors', 'case_neighbors')
    if neighbors:
        for key in ('neighbor_image', 'neighbor_probabilities', 'neighbor_valid'):
            reference[key] = batch['reference_' + key].to(device)
    select = lambda values, mask: {k: v[mask] for k, v in values.items()}
    ruler_metrics = {}
    outlet = cfg.detail_outlet
    detail = batch['detail_image'].to(device) if outlet else None
    with torch.no_grad():
        teacher = model.teachers[0]
        teacher_features = teacher.forward_features(image[~labeled], reference=select(reference, ~labeled))
        teacher_logits = teacher.project(teacher_features)
        target = teacher_logits.softmax(1)
        if outlet:
            detail_target = teacher.refine(teacher_features, teacher_logits, detail[~labeled]).softmax(1)
        if cfg.pseudo_ruler != 'none':
            target, ruler_metrics = rectify_batch(target, batch, ~labeled, cfg)
        keep, anchor_metrics = None, {}
        if cfg.pseudo_anchor != 'none':
            anchor_tissue = batch['anchor_tissue'].to(device)[~labeled]
            keep, anchor_metrics = anchor_keep(target, anchor_tissue, cfg)
            if outlet:
                detail_keep, detail_anchor = anchor_keep(detail_target, repeat2(anchor_tissue), cfg)
        grade = None
        if cfg.grade_level != 'none' and step >= cfg.grade_start_step:
            *grade, grade_metrics = usable_proposals(target, *(batch['grade_' + key].to(device)[~labeled]
                                                               for key in ('base', 'alt', 'alpha')), anchor_tissue)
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
    if grade is not None:
        alt, alpha = (route_proposal(value, donor, mask) for value in grade)
        names = [name for name, known in zip(batch['file_name'], batch['is_labeled'].tolist()) if not known]
        grade_metrics.update(activity(target, alt, alpha, keep, donor, mask, cfg, names))
        grade = alt, alpha, cfg.grade_level == 'tissue-only'
    if outlet:
        # The same gain, donors and rectangle as the 224 view; only the noise is drawn anew.
        fine_mask = repeat2(mask)
        fine = strong_view(detail, seed, cfg.noise_std, cfg.gain_std)
        route = lambda values: torch.where(fine_mask > 0, values[donor], values)
        fine_mixed, detail_target = route(fine[~labeled]), route(detail_target)
        fine = fine.clone(); fine[~labeled] = fine_mixed
        detail_keep = None if keep is None else route_keep(detail_keep, donor, fine_mask)
    strong = strong.clone(); strong[~labeled] = mixed
    indices = torch.arange(len(image), device=device)
    indices[~labeled] = indices[~labeled][donor]
    condition['donor'] = indices
    condition['mix'] = image.new_zeros((len(image), 1, *image.shape[-2:]))
    condition['mix'][~labeled] = mask
    optimizer.zero_grad(set_to_none=True)
    student = model.students[0]
    aux_weight = alignment_weight(step) if alignment is not None else 0.
    if aux_weight:
        features, e1 = student.forward_features(strong, reference=condition, return_e1=True)
        logits = student.project(features)
    elif outlet:
        features = student.forward_features(strong, reference=condition)
        logits = student.project(features)
        fine_logits = student.refine(features, logits, fine)
    else:
        logits = student(strong, reference=condition)
    supervised = segmentation_loss(logits[labeled], label[labeled])
    unsupervised, coverage = masked_pseudo_loss(logits[~labeled], target,
        cfg.confidence, cfg.background_confidence, cfg.background_weight, keep=keep, soft=grade)
    if outlet:
        # The outlet adds the same two losses on its own grid, with weight one.
        fine_supervised = segmentation_loss(fine_logits[labeled], batch['detail_label'].to(device)[labeled])
        fine_unsupervised, fine_coverage = masked_pseudo_loss(fine_logits[~labeled], detail_target,
            cfg.confidence, cfg.background_confidence, cfg.background_weight, keep=detail_keep)
        supervised_main, unsupervised_main = supervised, unsupervised
        supervised, unsupervised = supervised + fine_supervised, unsupervised + fine_unsupervised
    ramp = linear_ramp(step, cfg.warmup_steps, cfg.ramp_steps)
    weight = cfg.unsupervised_weight * ramp
    loss = supervised + weight * unsupervised
    parameters = student.parameters()
    if aux_weight:
        aux, stats = alignment.loss(e1, batch, target, bool(mask.any()), step)
        loss = loss + aux_weight * aux
        parameters = chain(parameters, alignment.head.parameters())
        # This view only feeds the auxiliary loss. Measure its weighted E1 gradient.
        e1.retain_grad()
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
    if outlet:
        # supervised_s1 / unsupervised_s1 above are the sums of both grids.
        metrics['detail'] = dict(supervised_main=float(supervised_main.detach()),
            supervised_fine=float(fine_supervised.detach()), unsupervised_main=float(unsupervised_main.detach()),
            unsupervised_fine=float(fine_unsupervised.detach()), coverage=fine_coverage['coverage'],
            foreground_coverage=fine_coverage['foreground_coverage'],
            head_norm=float(student.detail_outlet.head.weight.detach().norm()))
        if cfg.pseudo_anchor != 'none':
            metrics['detail']['anchor_excluded_selected_fraction'] = detail_anchor['anchor_excluded_selected_fraction']
    if aux_weight:
        metrics["disc_alignment"] = dict(**stats, loss=float(aux.detach()), weight=aux_weight,
                                         e1_grad_norm=float(e1.grad.norm()))
    metrics.update(anchor_metrics)
    if grade is not None:
        metrics['grade'] = grade_metrics
    metrics['reference_gates'] = [float(m.gate.detach().tanh()) for m in student.reference_adapters]
    if neighbors:
        metrics['reference_sources'] = cfg.reference_sources
        metrics['reference_neighbor_gates'] = [float(m.gate.detach().tanh()) for m in student.neighbor_adapters]
        metrics['reference_neighbor_slots'] = int(batch['reference_neighbor_present'].sum())
    return metrics
