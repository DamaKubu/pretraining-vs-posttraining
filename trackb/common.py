import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

OUT_DIR = os.environ.get("TRACKB_OUT_DIR", "/mnt/windows/moral_pilot/trackb")
DATA_DIR = os.path.join(OUT_DIR, "data")
RUNS_DIR = os.path.join(OUT_DIR, "runs")


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def amp_dtype(device):
    if device == "cuda":
        return torch.bfloat16
    return torch.float32


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
