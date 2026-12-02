"""Evaluate a freqssl format-3 checkpoint on complete native SPIDER volumes."""
import argparse

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root-path")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--network", choices=("student", "teacher", "student1", "teacher1"))
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    version = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("format_version")
    if version != 3:
        parser.error("Only freqssl format-3 checkpoints are supported; the FTP v2 evaluator was removed "
                     "on 2026-12-02 (tag pre-jointpos-cleanup-20261202)")
    from freqssl.cli import evaluate_checkpoint
    network = {"student": "student1", "teacher": "teacher1"}.get(args.network, args.network)
    evaluate_checkpoint(args.checkpoint, args.root_path, args.split,
                        [network] if network else None, device, args.output_dir)


if __name__ == "__main__":
    main()
