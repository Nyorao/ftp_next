"""Evaluate a format-3 checkpoint on complete native SPIDER volumes (Dice/IoU, as in training).

    python scripts/evaluate.py --checkpoint <run>/last.pt --network teacher1 [--split test]

Network grid -> native grid with offset_linear by default (as training validation since
2026-12-11); ``--upsample nearest`` reproduces the validation of older runs.
"""
import argparse
import json
from pathlib import Path

import torch

from levelkey.evaluation.upsample import DEFAULT_UPSAMPLE, UPSAMPLE_METHODS
from levelkey.evaluation.volumes import evaluate_volumes, prepare_validation
from levelkey.training.engine import load_model
from levelkey.utils import resolve_device, seed_everything, write_json


def evaluate_checkpoint(checkpoint, root_path, split, networks, device, output_dir=None,
                        upsample=DEFAULT_UPSAMPLE):
    model, cfg, payload = load_model(checkpoint, device)
    if root_path:
        cfg.root_path = root_path
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split=split)
    networks = networks or [cfg.primary_network]
    metrics = evaluate_volumes(model, dataset, records, device, networks=networks,
                               batch_size=cfg.eval_batch_size, upsample=upsample)
    result = {"checkpoint": str(Path(checkpoint).resolve()), "step": payload["step"],
              "split": split, "networks": metrics,
              "selection_network": cfg.primary_network,
              "surface_distances_computed": False, "postprocessing": "none", "upsample": upsample}
    if output_dir:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "results.json").exists():
            raise FileExistsError(directory / "results.json")
        write_json(directory / "results.json", result)
    print(json.dumps({"split": split, "step": payload["step"],
                      "overall": {name: value["overall"] for name, value in metrics.items()}}, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root-path")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--network", choices=("student", "teacher", "student1", "teacher1"))
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--upsample", choices=UPSAMPLE_METHODS, default=DEFAULT_UPSAMPLE)
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    version = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("format_version")
    if version != 3:
        parser.error("Only format-3 checkpoints are supported; the FTP v2 evaluator was removed "
                     "on 2026-12-02 (commit 0061779 still has it)")
    network = {"student": "student1", "teacher": "teacher1"}.get(args.network, args.network)
    evaluate_checkpoint(args.checkpoint, args.root_path, args.split,
                        [network] if network else None, device, args.output_dir, args.upsample)


if __name__ == "__main__":
    main()
