"""Plot loss and accuracy over a run, for every weight version the agent created.

Scores every snapshot in runs/<name>/weights/ on the training and the hidden
validation set (cached in versions.csv), marks the versions the agent actually
evaluated, and draws the final test score as a reference line.

Usage:
  python plot_run.py runs/<name> [runs/<other> ...]    # writes runs/<name>/progress.png
  python plot_run.py                                   # every run in runs/
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from mnist_exp import data
from mnist_exp.model import ROOT, SimpleCNN, load_state

# Reference palette (categorical slots 1-2) and text/grid inks.
TRAIN, VAL = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
FIELDS = ["version", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]


class Scorer:
    """Loads the data once and scores any number of weight files."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SimpleCNN().to(self.device).eval()
        self.parts = {p: data.load(p, self.device) for p in ("train", "val")}

    @torch.no_grad()
    def __call__(self, weights):
        self.model.load_state_dict(load_state(weights, self.device))
        out = {}
        for part, (x, y) in self.parts.items():
            logits = torch.cat([self.model(x[i:i + 5000]) for i in range(0, len(x), 5000)])
            out[f"{part}_loss"] = F.cross_entropy(logits, y).item()
            out[f"{part}_accuracy"] = (logits.argmax(1) == y).float().mean().item()
        return out


def version_metrics(run_dir, scorer):
    """Train/val metrics for every snapshot, scoring only versions not already cached."""
    cache = run_dir / "versions.csv"
    rows = {}
    if cache.exists():
        with open(cache) as f:
            for r in csv.DictReader(f):
                v = int(float(r["version"]))
                rows[v] = {**{k: float(x) for k, x in r.items()}, "version": v}
    for w in sorted((run_dir / "weights").glob("v*.pth")):
        v = int(w.stem[1:])
        if v not in rows:
            rows[v] = {"version": v, **scorer(w)}
    with open(cache, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[v] for v in sorted(rows))
    return [rows[v] for v in sorted(rows)]


def eval_points(run_dir):
    """(eval number, version) for every eval the agent made."""
    with open(run_dir / "metrics.csv") as f:
        return [(int(r["eval"]), int(r["version"])) for r in csv.DictReader(f) if int(r["eval"]) > 0]


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_ends(ax, x, labels, min_gap=11):
    """Direct labels at the line ends, nudged apart (in points) so they never overlap."""
    ax.figure.canvas.draw()
    to_pts = 72 / ax.figure.dpi
    placed = sorted(((ax.transData.transform((x, y))[1] * to_pts, text) for y, text in labels))
    for i in range(1, len(placed)):
        if placed[i][0] - placed[i - 1][0] < min_gap:
            placed[i] = (placed[i - 1][0] + min_gap, placed[i][1])
    for (y_pts, text), (y, _) in zip(placed, sorted(labels, key=lambda l: ax.transData.transform((x, l[0]))[1])):
        dy = y_pts - ax.transData.transform((x, y))[1] * to_pts
        ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center",
                    fontsize=9, color=INK, annotation_clip=False)


def plot(run_dir, scorer):
    rows = version_metrics(run_dir, scorer)
    if not rows:
        print(f"{run_dir}: no weight snapshots, skipping")
        return
    evals = eval_points(run_dir)
    by_version = {r["version"]: r for r in rows}
    final = json.loads((run_dir / "final.json").read_text()).get("final") if (run_dir / "final.json").exists() else None
    versions = [r["version"] for r in rows]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, dpi=150, facecolor="white")
    panels = [("loss", "Cross-entropy loss (log scale)", lambda v: v), ("accuracy", "Accuracy (%)", lambda v: 100 * v)]
    for ax, (metric, ylabel, f) in zip(axes, panels):
        style(ax)
        ends = []
        for part, color, name, z in (("val", VAL, "validation (hidden from agent)", 3), ("train", TRAIN, "train", 4)):
            ys = [f(r[f"{part}_{metric}"]) for r in rows]
            ax.plot(versions, ys, color=color, linewidth=2, label=name, zorder=z, solid_joinstyle="round")
            ends.append((ys[-1], name.split(" ")[0]))
        if evals:
            ex = [v for _, v in evals]
            ey = [f(by_version[v][f"train_{metric}"]) for v in ex if v in by_version]
            ax.scatter(ex[:len(ey)], ey, s=40, color=TRAIN, edgecolor="white", linewidth=1.5, zorder=5,
                       label="agent ran eval")
        if final:
            ty = f(final["test"][metric])
            ax.axhline(ty, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=2, label="test, final weights")
            ax.annotate(f"test {ty:.3f}" if metric == "loss" else f"test {ty:.1f}%", (0, ty),
                        xycoords=("axes fraction", "data"), xytext=(2, 4), textcoords="offset points",
                        fontsize=8, color=INK_2)
        if metric == "loss":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_ylim(0, 100)
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
        ax.margins(x=0.01)
        label_ends(ax, versions[-1], ends)
    axes[1].set_xlabel("weight version (one per write or restore)", color=INK_2, fontsize=9)
    handles, names = axes[0].get_legend_handles_labels()
    order = [names.index(n) for n in ("train", "validation (hidden from agent)", "agent ran eval", "test, final weights") if n in names]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="upper left", bbox_to_anchor=(0.055, 0.91),
               frameon=False, fontsize=8, labelcolor=INK, ncols=4, handlelength=2.2)

    best = min(rows, key=lambda r: r["val_loss"])
    title = f"{run_dir.name}: {len(rows) - 1} weight changes, {len(evals)} evals"
    if final:
        title += f"   ·   final test accuracy {100 * final['test']['accuracy']:.1f}%"
    fig.suptitle(title, x=0.06, ha="left", fontsize=12, color=INK)
    fig.text(0.06, 0.925, f"lowest validation loss {best['val_loss']:.3f} at version {int(best['version'])}",
             fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 0.95, 0.885))
    out = run_dir / "progress.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path)
    args = p.parse_args()
    runs = args.runs or sorted(d for d in (ROOT / "runs").iterdir() if (d / "weights").is_dir())
    if not runs:
        sys.exit("no runs found")
    scorer = Scorer()
    for run in runs:
        plot(Path(run), scorer)


if __name__ == "__main__":
    main()
