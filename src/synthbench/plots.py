"""Render the README figure from results/metrics.json: `python -m synthbench.plots results`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = [
    ("marginal", "Marginals"),
    ("pairwise", "Pairwise"),
    ("detect", "Undetectability"),
    ("utility_ratio", "Utility kept vs. real"),
]
COLORS = ["#4C6EF5", "#12B886", "#F59F00", "#E64980"]


def render(results_dir: Path) -> Path:
    data = json.loads((results_dir / "metrics.json").read_text())
    models = {k: v for k, v in data["models"].items() if k != "copy_of_train"}
    order = sorted(models, key=lambda m: models[m]["score"], reverse=True)

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    width = 0.2
    for i, (key, label) in enumerate(METRICS):
        vals = []
        for m in order:
            r = models[m]
            vals.append(max(0.0, 1 - 2 * abs(r["detection_auc"] - 0.5)) if key == "detect" else min(r[key], 1.0))
        xs = [j + (i - 1.5) * width for j in range(len(order))]
        ax.bar(xs, vals, width, label=label, color=COLORS[i])
    for j, m in enumerate(order):
        ax.text(j, 1.04, f"score {models[m]['score']:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(order)), [m.replace("_", " ") for m in order])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("higher is better")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    ax.set_title("Synthetic readmission data: fidelity and utility by generator", loc="left", fontsize=11)
    fig.tight_layout()
    out = results_dir / "scores.png"
    fig.savefig(out)
    return out


if __name__ == "__main__":
    print(render(Path(sys.argv[1] if len(sys.argv) > 1 else "results")))
