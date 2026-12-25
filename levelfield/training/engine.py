"""Mean Teacher / LevelField training, atomic checkpoints, and complete-volume validation."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
from torch.utils.data import DataLoader

from levelfield.training.augment import aligned_cutmix, strong_view
from levelfield.config import ExperimentConfig
from levelfield.data.dataset import _case_id, build_training_data
from levelfield.evaluation.volumes import evaluate_volumes, prepare_validation
from levelfield.anatomy import (
    CHAIN_CLASS, CHAIN_LENGTH, DISC, VERTEBRA, chain_mass, compose, decompose,
)
from levelfield.models.system import StudentTeacherSystem, network_names
from levelfield.training.losses import (
    decoupled_pseudo_loss, linear_ramp, masked_pseudo_loss, segmentation_loss,
)
from levelfield.utils import seed_everything, write_json


ROOT = Path(__file__).resolve().parents[2]
# Files a training run never imports: editing them must not block a resume.
NOT_SNAPSHOTTED = ("levelfield/cli/score.py", "levelfield/cli/predict.py", "levelfield/evaluation/scoring.py")


def state_hash(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def snapshot_sources(output):
    """Copy and hash the code a run depends on; resume refuses changed sources."""
    hashes = {}
    paths = [path for path in sorted((ROOT / "levelfield").rglob("*.py"))
             if path.relative_to(ROOT).as_posix() not in NOT_SNAPSHOTTED]
    paths += [ROOT / "scripts/train.py", ROOT / "scripts/evaluate.py"]
    for source in paths:
        relative = source.relative_to(ROOT)
        destination = Path(output) / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(Path(output) / "source_hashes.json", hashes)
    return hashes


def make_optimizer(model, cfg):
    return torch.optim.AdamW(model.student_parameters(), lr=cfg.base_lr,
                             weight_decay=cfg.weight_decay)


def pseudo_labels(model, batch, unlabeled, cfg, device, use_field):
    """EMA-teacher class probabilities of the unlabeled images, checked by the case field.

    The context slices share the affine of their target. The target does not vote, and the
    field changes only p(level | tissue).
    """
    images = batch["image"].to(device=device, dtype=torch.float32)[unlabeled]
    scores = model.teacher_logits(images).float()
    if not use_field:
        return scores.softmax(1), {}
    context = batch["context"][unlabeled.cpu()].to(device=device, dtype=torch.float32)
    count, slices = context.shape[:2]
    votes = model.teacher_logits(context.flatten(0, 1)[:, None]).float().softmax(1)
    votes = model.field.pool(chain_mass(votes)).unflatten(0, (count, slices))
    posterior = model.field.infer(votes, batch["context_offset"][unlabeled.cpu()].to(device),
                                  batch["context_valid"][unlabeled.cpu()].to(device))
    before = scores.log_softmax(1)
    after = model.field.number(before, posterior)
    tissue_log, own = decompose(before)
    _, field = decompose(after)
    agree = [own[:, parity::2].argmax(1) == field[:, parity::2].argmax(1) for parity in (0, 1)]
    if cfg.field_training == "agree":
        # A contradicted level becomes uniform, which closes the level gate of the loss.
        keep = torch.stack(agree, 1).repeat(1, CHAIN_LENGTH // 2, 1, 1)
        after = compose(tissue_log, torch.where(keep, field, torch.zeros_like(field)))
    tissue = tissue_log.argmax(1)
    numbered = (tissue == VERTEBRA) | (tissue == DISC)
    changed = numbered & ~torch.where(tissue == VERTEBRA, agree[1], agree[0])
    return after.exp(), {"field_outlier_share": float(posterior["outlier"].mean()),
                         "field_disagreement": float(changed.sum() / numbered.sum().clamp_min(1))}


def train_step(model, optimizer, batch, cfg, device, step):
    """One Mean Teacher step.

    The EMA teacher labels the unlabeled half before intensity perturbation; the student sees
    a strong view with pseudo-label CutMix. No validation metric gates training.
    """
    model.train()
    images = batch["image"].to(device=device, dtype=torch.float32)
    labels = batch["label"].to(device=device, dtype=torch.long)
    labeled = batch["is_labeled"].to(device=device, dtype=torch.bool)
    if not labeled.any() or not (~labeled).any():
        raise ValueError("Every training batch must contain both labeled and unlabeled images")
    weight = cfg.unsupervised_weight * linear_ramp(step, cfg.warmup_steps, cfg.ramp_steps)
    if cfg.method == "supervised":
        weight = 0.0
    metrics = {"unsupervised_weight": weight}
    target = None
    seed = cfg.seed + step * 104729
    strong = strong_view(images, seed, cfg.noise_std, cfg.gain_std)
    if cfg.method != "supervised":
        with torch.no_grad():
            # The field costs context_slices extra teacher passes; skip it while its weight is 0.
            target, field_metrics = pseudo_labels(model, batch, ~labeled, cfg, device,
                                                  cfg.case_field and weight > 0)
        metrics.update(field_metrics)
        mixed, target = aligned_cutmix(strong[~labeled], target, seed + 17, cfg.cutmix_probability)
        strong = strong.clone()
        strong[~labeled] = mixed
    optimizer.zero_grad(set_to_none=True)
    logits = model.students[0](strong)
    supervised = segmentation_loss(logits[labeled].float(), labels[labeled])
    unsupervised = logits.float().sum() * 0.0
    if target is not None:
        pseudo_loss = decoupled_pseudo_loss if cfg.decoupled_loss else masked_pseudo_loss
        unsupervised, coverage = pseudo_loss(logits[~labeled].float(), target, cfg.confidence,
                                             cfg.background_confidence, cfg.background_weight)
        metrics.update({f"{key}_s1": value for key, value in coverage.items()})
    loss = supervised + weight * unsupervised
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss at step {step}")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.students[0].parameters(), cfg.grad_clip, error_if_nonfinite=True)
    metrics.update(supervised_s1=float(supervised.detach()), unsupervised_s1=float(unsupervised.detach()),
                   grad_norm_s1=float(norm))
    optimizer.step()
    metrics["ema_decay"] = model.update_teachers()
    metrics["loss"] = float(loss.detach())
    return metrics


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


def save_checkpoint(path, model, optimizer, cfg, step, best_score):
    path = Path(path)
    temporary = path.with_suffix(".pt.tmp")
    payload = {"format_version": 3, "config": cfg.to_dict(), "model": model.state_dict(),
               "optimizer": optimizer.state_dict(), "step": step, "best_score": best_score,
               "torch_rng": torch.get_rng_state()}
    torch.save(payload, temporary)
    temporary.replace(path)


def load_model(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 3:
        raise ValueError("Expected a format-3 checkpoint")
    cfg = ExperimentConfig.from_dict(payload["config"]).validate()
    model = StudentTeacherSystem(cfg)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device), cfg, payload


def recover_log(output, step):
    """Retain crash-tail evidence while replaying from the last complete checkpoint."""
    path = output / "metrics.jsonl"
    if not path.exists():
        return
    lines = path.read_text().splitlines(keepends=True)
    keep, tail = [], []
    for index, line in enumerate(lines):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError("Corrupt metrics log before the last line")
            tail.append(line)
            continue
        (keep if payload["step"] <= step else tail).append(line)
    if not tail:
        return
    best = output / "best.pt"
    if best.exists() and torch.load(best, map_location="cpu", weights_only=True)["step"] > step:
        raise ValueError("best.pt is newer than the resume checkpoint; resume best.pt to retain its selection history")
    recovery = output / "recovery" / f"after_step_{step}_{time.time_ns()}"
    recovery.mkdir(parents=True)
    (recovery / "metrics_tail.jsonl").write_text("".join(tail))
    for artifact in output.glob("valid_step_*.json"):
        if int(artifact.stem.split("_")[-1]) > step:
            artifact.replace(recovery / artifact.name)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(keep))
    temporary.replace(path)
    write_json(recovery / "receipt.json", {"resume_step": step, "archived_log_lines": len(tail),
               "reason": "Replay uncheckpointed updates after interruption; old evidence retained"})


def _completed_result(output, cfg, checkpoint):
    """A completed checkpoint needs no update, even after a crash before result.json."""
    step = checkpoint["step"]
    path = output / "result.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    complete = result.get("status") == "completed" and result.get("step") == step
    if complete and result.get("final_validation") is not None:
        return result
    validation = json.loads((output / f"valid_step_{step}.json").read_text())
    if not complete:
        model = StudentTeacherSystem(cfg)
        model.load_state_dict(checkpoint["model"], strict=True)
        best = checkpoint["best_score"]
        result = dict(status="completed", step=step, primary_network=cfg.primary_network,
                      peak_allocated_bytes=None, peak_reserved_bytes=None, seconds_this_invocation=None,
                      best_valid_dice=None if best < 0 else best,
                      final_student1_hash=state_hash(model.students[0]),
                      final_teacher1_hash=state_hash(model.teachers[0]),
                      test_evaluated=False, efficacy_verified=False)
    result["final_validation"] = validation
    write_json(path, result)
    write_json(output / "status.json", result)
    return result


def run_experiment(cfg, device, resume=None, stop_after=None):
    """stop_after pauses without altering the planned LR or pseudo-label schedule."""
    cfg.validate()
    device = torch.device(device)
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    output = Path(cfg.output_dir).resolve()
    if resume is not None:
        if Path(resume).resolve().parent != output:
            raise ValueError("Resume in the original run directory")
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 3:
            raise ValueError("Expected a format-3 checkpoint")
        saved = ExperimentConfig.from_dict(checkpoint["config"]).validate()
        if saved.to_dict() != cfg.to_dict() or not 0 <= checkpoint["step"] <= cfg.max_steps:
            raise ValueError("Resume requires exactly the saved protocol, including total step budget")
        cfg = saved
        if checkpoint["step"] == cfg.max_steps:
            return _completed_result(output, cfg, checkpoint)
        result_path = output / "result.json"
        if result_path.exists() and json.loads(result_path.read_text()).get("status") == "completed":
            raise ValueError("Cannot rewind a completed run to an earlier checkpoint")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this execution environment")
    output.mkdir(parents=True, exist_ok=True)
    if resume is None and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a run: {output}")
    seed_everything(cfg)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    training, sampler, split_manifest = build_training_data(cfg)
    validation, records = prepare_validation(cfg)
    model = StudentTeacherSystem(cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    step, best, last_validation = 0, -1.0, None
    initial_hash = state_hash(model.students[0])
    if resume is not None:
        saved_split = json.loads((output / "split.json").read_text())
        if saved_split != split_manifest:
            raise ValueError("Dataset split changed since the checkpoint")
        hashes = json.loads((output / "source_hashes.json").read_text())
        if any(not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
               for name, digest in hashes.items()):
            raise ValueError("Source changed since the run; resume from its snapshot or start a new run")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        step, best = checkpoint["step"], checkpoint["best_score"]
        del checkpoint
        recover_log(output, step)
    else:
        write_json(output / "config.json", cfg.to_dict())
        write_json(output / "split.json", split_manifest)
        write_json(output / "validation_audit.json", records)
        snapshot_sources(output)
        if cfg.case_field:
            prior = fit_field_prior(model.field, training, range(cfg.labelnum))
            write_json(output / "field_prior.json", prior)
            print(f"FIELD prior from {prior['slices']} fits of {prior['cases']} labelled cases, "
                  f"polynomial level agreement {prior['polynomial_level_agreement']}", flush=True)
        write_json(output / "manifest.json", {
            "protocol": "levelfield_v1", "primary_network": cfg.primary_network,
            "selection": "best primary-network Dice on all complete native valid volumes",
            "steps_per_epoch": len(sampler), "planned_steps": cfg.max_steps,
            "batch_size": cfg.batch_size, "labeled_bs": cfg.labeled_bs,
            "initial_student1_hash": initial_hash,
            "trainable_parameters": sum(p.numel() for group in optimizer.param_groups
                                        for p in group["params"] if p.requires_grad),
            "decoder": cfg.decoder, "decoupled_loss": cfg.decoupled_loss, "case_field": cfg.case_field,
            "context_slices": cfg.context_slices if cfg.case_field else 0,
            "parameters_per_student": [sum(p.numel() for p in s.parameters()) for s in model.students],
            "torch_version": str(torch.__version__), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "test_content_accessed": False,
            "supervision": "confidence-masked hard pseudo labels",
            "not_official_reproduction": True, "efficacy_verified": False})
    def save(name):
        save_checkpoint(output / name, model, optimizer, cfg, step, best)

    end_step = min(cfg.max_steps, step + stop_after) if stop_after else cfg.max_steps
    if cfg.checkpoint_every and step and step % cfg.checkpoint_every == 0 and not (output / f"step_{step}.pt").exists():
        save(f"step_{step}.pt")
    write_json(output / "status.json", {"status": "running", "step": step, "pid": os.getpid()})
    try:
        with (output / "metrics.jsonl").open("a", buffering=1) as log:
            while step < end_step:
                epoch, offset = divmod(step, len(sampler))
                training.set_epoch(epoch)
                sampler.set_epoch(epoch)
                loader = DataLoader(training, batch_sampler=sampler, num_workers=cfg.num_workers,
                                    pin_memory=device.type == "cuda",
                                    generator=torch.Generator().manual_seed(cfg.seed + epoch))
                for batch_index, batch in enumerate(loader):
                    if batch_index < offset:
                        continue
                    if time.monotonic() - started > cfg.max_seconds:
                        save("last.pt")
                        raise TimeoutError(f"Run exceeded {cfg.max_seconds} seconds; last checkpoint is resumable")
                    lr = cfg.base_lr * (1 - step / cfg.max_steps) ** 0.9
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    metrics = train_step(model, optimizer, batch, cfg, device, step)
                    step += 1
                    log.write(json.dumps(dict(metrics, kind="train", step=step, epoch=step/len(sampler), lr=lr), allow_nan=False) + "\n")
                    if step == 1 or step % cfg.log_every == 0:
                        print(f"{cfg.method} step={step}/{cfg.max_steps} loss={metrics['loss']:.4f} "
                              f"u_weight={metrics['unsupervised_weight']:.3f} "
                              f"coverage_s1={metrics.get('coverage_s1', 0):.4f}", flush=True)
                        write_json(output / "status.json", {"status": "running", "step": step,
                                   "pid": os.getpid(), "elapsed_seconds": time.monotonic()-started,
                                   "best_dice": None if best < 0 else best})
                    if step % cfg.eval_every == 0 or step == cfg.max_steps:
                        networks = network_names(cfg)
                        last_validation = evaluate_volumes(model, validation, records, device,
                                                           networks=networks, batch_size=cfg.eval_batch_size)
                        write_json(output / f"valid_step_{step}.json", last_validation)
                        score = last_validation[cfg.primary_network]["overall"]["dice"]
                        log.write(json.dumps({"kind": "validation", "step": step,
                                              "primary_network": cfg.primary_network, "dice": score}, allow_nan=False) + "\n")
                        improved = score is not None and score > best
                        if improved:
                            best = score
                        save("last.pt")       # first: best.pt must never be newer than last.pt
                        if improved:
                            save("best.pt")
                        print(f"VALID {cfg.method} step={step} {cfg.primary_network} dice={score} best={best}", flush=True)
                        write_json(output / "status.json", {"status": "running", "step": step, "pid": os.getpid(), "best_dice": best})
                    if cfg.checkpoint_every and step % cfg.checkpoint_every == 0:
                        save(f"step_{step}.pt")
                    if step >= end_step:
                        break
        if step % cfg.eval_every and step != cfg.max_steps:
            save("last.pt")
        result = {"status": "completed" if step == cfg.max_steps else "paused", "step": step,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                  "seconds_this_invocation": time.monotonic()-started,
                  "best_valid_dice": None if best < 0 else best, "primary_network": cfg.primary_network,
                  "final_student1_hash": state_hash(model.students[0]),
                  "final_teacher1_hash": state_hash(model.teachers[0]),
                  "final_validation": last_validation, "test_evaluated": False,
                  "efficacy_verified": False}
        write_json(output / "result.json", result)
        write_json(output / "status.json", result)
        return result
    except BaseException as error:
        # A failed step may have invalid gradients; preserve the last successfully
        # written checkpoint rather than labeling partially updated state resumable.
        write_json(output / "status.json", {"status": "failed", "step": step,
                   "error": f"{type(error).__name__}: {error}",
                   "last_checkpoint": str(output / "last.pt") if (output / "last.pt").exists() else None})
        raise
