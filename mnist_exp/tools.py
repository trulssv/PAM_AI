"""The agent's three tools: eval, read and write.

Each tool returns plain text. Invalid input raises ToolError, whose message is
returned to the agent as an error result.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data
from .model import LIVE_WEIGHTS, SimpleCNN, load_state, save_state

MAX_SAMPLES = 5
MAX_READ_VALUES = 2000
SMALL_TENSOR = 256  # read without an index shows the values of tensors this small


class ToolError(Exception):
    pass


def _fmt(v):
    return float(f"{v:.5g}")


def _nested(t):
    """Tensor -> nested lists of rounded floats."""
    if t.dim() == 0:
        return _fmt(t.item())
    return [_nested(s) for s in t]


def _dump(obj):
    return json.dumps(obj, separators=(",", ":"))


def parse_index(index, shape):
    """Parse '3, :' or '0:4, 0, 1:3' into an indexing tuple. Basic indexing only."""
    if index is None or index.strip() == "":
        return ()
    parts = [p.strip() for p in index.split(",")]
    if len(parts) > len(shape):
        raise ToolError(f"index '{index}' has {len(parts)} dimensions, tensor has {len(shape)} (shape {list(shape)})")
    out = []
    for dim, (part, size) in enumerate(zip(parts, shape)):
        try:
            if ":" in part:
                bits = [int(b) if b.strip() else None for b in part.split(":")]
                if len(bits) > 3:
                    raise ValueError
                s = slice(*bits)
                if len(range(*s.indices(size))) == 0:
                    raise ToolError(f"slice '{part}' in dimension {dim} selects nothing (size {size})")
                out.append(s)
            else:
                i = int(part)
                if not -size <= i < size:
                    raise ToolError(f"index {i} out of range in dimension {dim} (size {size})")
                out.append(i)
        except ValueError:
            raise ToolError(f"cannot parse '{part}' in index '{index}': use integers and start:stop[:step] slices")
    return tuple(out)


def _summary(t):
    t = t.float()
    return {
        "shape": list(t.shape), "numel": t.numel(),
        "mean": _fmt(t.mean().item()), "std": _fmt(t.std().item()) if t.numel() > 1 else 0.0,
        "min": _fmt(t.min().item()), "max": _fmt(t.max().item()), "l2_norm": _fmt(t.norm().item()),
    }


def _image_grid(img):
    """28x28 image in [0,1] -> 28 lines, '.' for 0 and digits 1-9 for intensity."""
    rows = []
    for row in img.squeeze(0):
        rows.append("".join("." if v < 0.05 else str(min(9, max(1, round(v.item() * 9)))) for v in row))
    return "\n".join(rows)


def _channel_stats(a):
    """(C, H, W) activation -> per-channel [mean, max, fraction active]."""
    flat = a.flatten(1)
    return [[_fmt(m), _fmt(x), _fmt(f)] for m, x, f in zip(
        flat.mean(1).tolist(), flat.max(1).values.tolist(), (flat > 0).float().mean(1).tolist())]


class Workspace:
    """Live weights plus a numbered snapshot after every change.

    The live weights are model/mnist_classifier.pth. Snapshots are
    <run_dir>/weights/vNNNN.pth; v0000 is the starting point.
    """

    def __init__(self, run_dir, device=None):
        self.run_dir = Path(run_dir)
        self.weights_dir = self.run_dir / "weights"
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SimpleCNN().to(self.device).eval()
        self.x_train, self.y_train = data.load("train", self.device)
        self._val = None
        if self.version() is None:
            self._snapshot(load_state(), {"action": "start"})

    # ---- versions -------------------------------------------------------
    def version(self):
        files = sorted(self.weights_dir.glob("v*.pth"))
        return int(files[-1].stem[1:]) if files else None

    def _snapshot(self, state, log_entry):
        v = 0 if self.version() is None else self.version() + 1
        save_state(state, self.weights_dir / f"v{v:04d}.pth")
        save_state(state, LIVE_WEIGHTS)
        with open(self.run_dir / "writes.jsonl", "a") as f:
            f.write(json.dumps({"version": v, "time": time.time(), **log_entry}) + "\n")
        return v

    # ---- evaluation -----------------------------------------------------
    @torch.no_grad()
    def _logits(self, x, batch=5000):
        self.model.load_state_dict(load_state(device=self.device))
        return torch.cat([self.model(x[i:i + batch]) for i in range(0, len(x), batch)])

    @torch.no_grad()
    def metrics(self, part):
        """Loss and accuracy on 'train', 'val' or 'test' for the live weights (not an agent tool)."""
        if part == "train":
            x, y = self.x_train, self.y_train
        elif part == "val":
            if self._val is None:
                self._val = data.load("val", self.device)
            x, y = self._val
        else:
            x, y = data.load("test", self.device)
        logits = self._logits(x)
        return {"loss": F.cross_entropy(logits, y).item(), "accuracy": (logits.argmax(1) == y).float().mean().item()}

    # ---- tool: eval -----------------------------------------------------
    @torch.no_grad()
    def eval(self, samples=None, misclassified=0, activations=False):
        samples = list(samples or [])
        n = len(self.y_train)
        for i in samples:
            if not isinstance(i, int) or not 0 <= i < n:
                raise ToolError(f"sample index {i!r} must be an integer in [0, {n - 1}]")
        if not isinstance(misclassified, int) or misclassified < 0:
            raise ToolError("misclassified must be a non-negative integer")
        if len(samples) + misclassified > MAX_SAMPLES:
            raise ToolError(f"at most {MAX_SAMPLES} samples per eval (samples + misclassified)")

        logits = self._logits(self.x_train)
        y = self.y_train
        losses = F.cross_entropy(logits, y, reduction="none")
        pred = logits.argmax(1)
        confusion = torch.zeros(10, 10, dtype=torch.long, device=y.device)
        confusion.index_put_((y, pred), torch.ones_like(y), accumulate=True)
        per_class = (confusion.diag().float() / confusion.sum(1).clamp(min=1)).tolist()

        out = [
            f"train_loss: {losses.mean().item():.6f}",
            f"train_accuracy: {(pred == y).float().mean().item():.4f}",
            f"accuracy_per_digit: {_dump([round(a, 4) for a in per_class])}",
            "confusion_matrix (row = true digit, column = predicted digit):",
            *[f"  {d}: {_dump(r)}" for d, r in enumerate(confusion.tolist())],
            f"logit_mean_per_class: {_dump([_fmt(v) for v in logits.mean(0).tolist()])}",
        ]

        if misclassified:
            wrong = (pred != y).nonzero().squeeze(1)
            g = torch.Generator().manual_seed(self.version() or 0)
            pick = wrong[torch.randperm(len(wrong), generator=g)[:misclassified].to(wrong.device)].tolist()
            samples += pick
            if len(pick) < misclassified:
                out.append(f"(only {len(pick)} misclassified samples exist)")

        for i in samples:
            x = self.x_train[i:i + 1]
            lg, acts = self.model(x, return_activations=True)
            probs = torch.softmax(lg, 1)[0]
            block = [
                f"\n--- sample {i}: label {y[i].item()}, predicted {lg.argmax(1).item()}, "
                f"loss {losses[i].item():.4f}, p(label) {probs[y[i]].item():.4f}",
                f"logits: {_dump([_fmt(v) for v in lg[0].tolist()])}",
                "image (28x28, '.' = 0, 1-9 = intensity):",
                _image_grid(x[0]),
            ]
            if activations:
                block += [
                    "conv1 after ReLU, per channel [mean, max, fraction active]: " + _dump(_channel_stats(acts["conv1"][0])),
                    "conv2 after ReLU, per channel [mean, max, fraction active]: " + _dump(_channel_stats(acts["conv2"][0])),
                    "fc1 after ReLU (128 values): " + _dump([_fmt(v) for v in acts["fc1"][0].tolist()]),
                ]
            out += block
        return "\n".join(out)

    # ---- tool: read -----------------------------------------------------
    def read(self, param, index=None):
        state = load_state()
        if param == "all":
            return "\n".join(f"{k}: {_dump(_summary(t))}" for k, t in state.items())
        if param not in state:
            raise ToolError(f"unknown parameter '{param}'. Parameters: {', '.join(state)}")
        t = state[param]
        if not index:
            out = f"{param}: {_dump(_summary(t))}"
            if t.numel() <= SMALL_TENSOR:
                out += f"\nvalues: {_dump(_nested(t))}"
            else:
                out += "\n(pass an index such as '0, :' to see values)"
            return out
        sub = t[parse_index(index, t.shape)]
        if sub.numel() > MAX_READ_VALUES:
            raise ToolError(f"slice has {sub.numel()} values; the limit per read is {MAX_READ_VALUES}. Narrow the index.")
        return f"{param}[{index}] shape {list(sub.shape)}:\n{_dump(_nested(sub))}"

    # ---- tool: write ----------------------------------------------------
    def write(self, action, edits=None, version=None):
        if action == "restore":
            if not isinstance(version, int):
                raise ToolError("restore needs an integer 'version'")
            src = self.weights_dir / f"v{version:04d}.pth"
            if not src.exists():
                raise ToolError(f"version {version} does not exist (latest is {self.version()})")
            v = self._snapshot(load_state(src), {"action": "restore", "from_version": version})
            return f"restored version {version}; the live weights are now version {v}"

        if action != "set":
            raise ToolError("action must be 'set' or 'restore'")
        if not edits:
            raise ToolError("'set' needs a non-empty list of edits")
        state = load_state()
        log = []
        for k, e in enumerate(edits):
            if not isinstance(e, dict) or set(e) - {"param", "index", "values"} or "param" not in e or "values" not in e:
                raise ToolError(f"edit {k}: expected an object with 'param', 'index' (optional) and 'values'")
            param, index = e["param"], e.get("index") or ""
            if param not in state:
                raise ToolError(f"edit {k}: unknown parameter '{param}'")
            idx = parse_index(index, state[param].shape)
            target = state[param][idx]
            try:
                vals = torch.tensor(e["values"], dtype=state[param].dtype)
            except (TypeError, ValueError) as err:
                raise ToolError(f"edit {k}: values must be a number or a nested list of numbers ({err})")
            if not torch.isfinite(vals).all():
                raise ToolError(f"edit {k}: values must be finite")
            if vals.dim() and tuple(vals.shape) != tuple(target.shape):
                raise ToolError(f"edit {k}: values have shape {list(vals.shape)}, but {param}[{index}] has shape "
                                f"{list(target.shape)}. Give a single number to fill the slice, or a matching nested list.")
            state[param][idx] = vals
            log.append({"param": param, "index": index, "n_values": target.numel()})
        v = self._snapshot(state, {"action": "set", "edits": log})
        changed = ", ".join(f"{e['param']}[{e['index']}] ({e['n_values']} values)" for e in log)
        return f"wrote {changed}; the live weights are now version {v}"
