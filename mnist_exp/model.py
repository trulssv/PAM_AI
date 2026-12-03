"""The fixed classifier architecture used throughout the experiment."""
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
LIVE_WEIGHTS = ROOT / "model" / "mnist_classifier.pth"


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x, return_activations=False):
        a1 = torch.relu(self.conv1(x))            # (N, 32, 28, 28)
        p1 = self.pool(a1)                        # (N, 32, 14, 14)
        a2 = torch.relu(self.conv2(p1))           # (N, 64, 14, 14)
        p2 = self.pool(a2)                        # (N, 64, 7, 7)
        h = torch.relu(self.fc1(p2.flatten(1)))   # (N, 128)
        logits = self.fc2(h)                      # (N, 10)
        if return_activations:
            return logits, {"conv1": a1, "conv2": a2, "fc1": h}
        return logits


def load_state(path=LIVE_WEIGHTS, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def save_state(state, path=LIVE_WEIGHTS):
    """Write atomically, so an interrupted save never leaves a corrupt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
