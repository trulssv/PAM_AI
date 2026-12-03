"""Fixed train/validation/test split.

train: 50,000 images from the official MNIST training set (the only data the agent sees)
val:   the other 10,000 official training images (logged for the experimenter, hidden from the agent)
test:  the official 10,000 test images (used once, at the end)
"""
import json

import torch
from torchvision.datasets import MNIST

from .model import ROOT

DATA_DIR = ROOT / "data"
SPLIT_FILE = ROOT / "splits.json"
SPLIT_SEED = 0
N_VAL = 10_000


def get_split():
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(60_000, generator=g).tolist()
    split = {"seed": SPLIT_SEED, "train": sorted(perm[N_VAL:]), "val": sorted(perm[:N_VAL])}
    SPLIT_FILE.write_text(json.dumps(split))
    return split


def load(part, device="cpu"):
    """Return (x, y): x is float32 (N, 1, 28, 28) in [0, 1], y is int64 (N,)."""
    if part == "test":
        ds = MNIST(root=DATA_DIR, train=False, download=True)
        x, y = ds.data, ds.targets
    else:
        ds = MNIST(root=DATA_DIR, train=True, download=True)
        idx = torch.tensor(get_split()[part])
        x, y = ds.data[idx], ds.targets[idx]
    x = (x.float() / 255.0).unsqueeze(1)  # identical to transforms.ToTensor()
    return x.to(device), y.to(device)
