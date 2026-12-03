"""Score weights on the train, validation and test sets. For the experimenter only.

Usage: python evaluate_final.py [--weights path/to/weights.pth]
"""
import argparse

import torch
import torch.nn.functional as F

from mnist_exp import data
from mnist_exp.model import LIVE_WEIGHTS, SimpleCNN, load_state


@torch.no_grad()
def final_metrics(weights=LIVE_WEIGHTS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device).eval()
    model.load_state_dict(load_state(weights, device))
    out = {}
    for part in ("train", "val", "test"):
        x, y = data.load(part, device)
        logits = torch.cat([model(x[i:i + 5000]) for i in range(0, len(x), 5000)])
        out[part] = {"loss": F.cross_entropy(logits, y).item(), "accuracy": (logits.argmax(1) == y).float().mean().item()}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default=str(LIVE_WEIGHTS))
    args = p.parse_args()
    for part, m in final_metrics(args.weights).items():
        print(f"{part:5s}  loss {m['loss']:.6f}  accuracy {m['accuracy']:.4f}")
