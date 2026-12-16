"""Draw sampling curves and paired structural results from the public summary tables."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from intervals import CONDITIONS, CUTOFF, METRICS

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("AF3 query", "AF3 MSA", "Boltz-2 query")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sampling_curve(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, metric, title in zip(axes, ("mean_any", "mean_top1"),
                                 ("Any successful candidate", "Native-confidence Top-1")):
        for arm, label, color, marker in zip(CONDITIONS, LABELS, ("#1f77b4", "#00865c", "#b94d12"), ("o", "s", "^")):
            subset = sorted((r for r in rows if r["condition"] == arm), key=lambda r: int(r["candidates"]))
            ax.plot([int(r["candidates"]) for r in subset], [float(r[metric]) for r in subset],
                    color=color, marker=marker, ms=3.8, label=label)
        ax.set_title(title)
        ax.set_xlabel("Candidates per input")
        ax.set_xticks([5, 10, 20, 30, 40, 50])
        ax.set_ylim(0, 15)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Successful inputs out of 67\nMean across seed subsets")
    axes[1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(output, dpi=190, metadata={"Software": None})
    plt.close(fig)


def structure_and_msa(rows, output):
    top = {(r["condition"], r["complex_id"]): r for r in rows}
    if len(top) != 201 or any(int(r["rank"]) != 1 for r in rows):
        raise ValueError("Expected 67 top-ranked candidates in each condition")
    colors = ("#31658c", "#14816b", "#b45722")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    ax = axes[0]
    for arm, label, color in zip(CONDITIONS, LABELS, colors):
        x = np.sort([float(r["ligand_rmsd"]) for (a, _), r in top.items() if a == arm])
        ax.step(x, np.arange(1, len(x) + 1) / len(x) * 100, where="post", color=color, label=label, lw=2)
    ax.axvline(CUTOFF, color="#555555", lw=1, ls="--")
    ax.text(CUTOFF * 1.05, 82, "2 Å threshold", color="#444444", fontsize=9)
    ax.set(xscale="log", xlabel="Top-1 ligand RMSD after RNA alignment (Å)",
           ylabel="Cumulative share of inputs (%)", ylim=(0, 102), title="Ligand placement across 67 inputs")
    ax.set_xticks([.5, 1, 2, 5, 10, 20, 50, 100])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    ax = axes[1]
    single, msa = CONDITIONS[:2]
    ids = sorted(i for (a, i), r in top.items() if a == msa and r["has_homologs"] == "1")
    if len(ids) != 32:
        raise ValueError("Expected 32 AF3 inputs with homologs")
    rng = np.random.default_rng(42)
    ax.axhline(0, color="#555555", ls="--", lw=1)
    for j, field in enumerate(METRICS):
        delta = [float(top[msa, i][field]) - float(top[single, i][field]) for i in ids]
        ax.scatter(j + rng.uniform(-.15, .15, size=len(ids)), delta, color=colors[1],
                   edgecolor="none", alpha=.62, s=24)
        ax.hlines(np.median(delta), j - .27, j + .27, color="#142d24", lw=2.5)
    ax.set(yscale="symlog", ylabel="RMSD change, MSA minus single sequence (Å)",
           title="AF3 with homologs in the MSA · 10 Å pocket")
    ax.set_xticks(range(len(METRICS)), ["RNA\nglobal", "Pocket\nglobal", "Pocket\nlocal",
                                       "Ligand\nglobal", "Ligand\nlocal"])
    ax.set_yticks([-40, -20, -10, -5, -2, 0, 2, 5, 10, 20])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("One point per input (n = 32), horizontal bar = median")
    for axis in axes:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.grid(axis="y", color="#dddddd", alpha=.6, lw=.6)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=180, metadata={"Software": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "recomputed/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sampling_curve(read_rows(args.results / "sampling-curve.csv"), args.output / "sampling-curve.png")
    structure_and_msa(read_rows(args.results / "top1-10a.csv"), args.output / "structure-10a.png")


if __name__ == "__main__":
    main()
