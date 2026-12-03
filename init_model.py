"""Write freshly initialized weights (PyTorch's default init, fixed seed) to model/mnist_classifier.pth.

Usage: python init_model.py [--seed 0]
"""
import argparse

import torch

from mnist_exp.model import LIVE_WEIGHTS, SimpleCNN, save_state


def init_model(seed=0, path=LIVE_WEIGHTS):
    torch.manual_seed(seed)
    save_state(SimpleCNN().state_dict(), path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    init_model(args.seed)
    print(f"wrote randomly initialized weights (seed {args.seed}) to {LIVE_WEIGHTS}")
