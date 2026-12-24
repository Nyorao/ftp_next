"""Small helpers shared by training, evaluation and the command line tools."""

import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def write_json(path, value):
    """Atomic JSON write (temporary file + rename); NumPy scalars become Python numbers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                                    default=lambda o: o.item() if isinstance(o, np.generic) else o) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_everything(cfg):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.backends.cudnn.deterministic = cfg.deterministic
    torch.backends.cudnn.benchmark = not cfg.deterministic


def resolve_device(value):
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
