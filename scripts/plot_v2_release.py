"""Rebuild the Phase 2–4 publication figures from the archived scores."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"random": "#657487", "flow": "#1a788a", "gpu": "#1a788a"}


def phase2(folder):
    stats = [json.loads((folder / path).read_text(encoding="utf8")) for path in
             ("cpu/throughput/timing.json", "l4/timing-120.json")]
    cpu, gpu = stats
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained")
    axes[0].set_title("Hybrid training throughput")
    rates = [row["graphs_per_second"] for row in stats]
    axes[0].barh(["CPU (FP32)", "L4 (BF16)"], rates,
                 color=[COLORS["random"], COLORS["gpu"]])
    axes[0].set_xlabel("Graphs per second")
    axes[0].set_xlim(0, 1.24 * max(rates))
    axes[0].bar_label(axes[0].containers[0], fmt="%.2f", padding=5)

    axes[1].set_title("L4 peak CUDA memory")
    mem = [gpu[key] / 2**20 for key in ("peak_allocated_bytes", "peak_reserved_bytes")]
    axes[1].barh(["Allocated", "Reserved"], mem, color=["#1a788a", "#9ec4cd"])
    axes[1].set_xlabel("MiB")
    axes[1].set_xlim(0, 1.23 * max(mem))
    axes[1].bar_label(axes[1].containers[0], fmt="%.2f", padding=5)
    fig.suptitle(f"Phase 2 · {cpu['measured_steps']} measured updates, batch {cpu['batch_size']}")
    fig.savefig(folder / "phase2_throughput.png", dpi=170)
    plt.close(fig)


def phase3(folder):
    with (folder / "summary.csv").open(encoding="utf8", newline="") as stream:
        scores = {(r["benchmark"], r["method"], r["stage"]): r for r in csv.DictReader(stream)}
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.1), layout="constrained")
    for j, design in enumerate(("adaptec1", "bigblue3")):
        axes[0, j].set_title(design)
        for ax, metric, scale, ylabel in (
                (axes[0, j], "hpwl", 1e6, "Official HPWL (millions)"),
                (axes[1, j], "density_overflow", 1, "Scaled Overflow (%)")):
            for i, method in enumerate(("random", "flow")):
                values = [float(scores[design, method, stage][metric]) / scale for stage in ("lg", "lg_dp")]
                x = [k + (i - .5) * .34 for k in range(2)]
                ax.bar(x, values, width=.34, color=COLORS[method], label=method.capitalize())
            ax.set_xticks([0, 1], ["LG-only", "LG+DP"])
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=.25)
            ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(),
               loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Phase 3 · Original ISPD Perl scores")
    fig.savefig(folder / "phase3_official_scores.png", dpi=170)
    plt.close(fig)


def phase4(folder):
    from scripts.report_phase4 import figure

    with (folder / "localization.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = ("coarse_ratio", "projected_ratio", "expanded_ratio", "lg_ratio", "lg_dp_ratio")
    for row in rows:
        for key in keys:
            row[key] = float(row[key]) if row[key] else None
    figure(folder / "phase4_stage_comparison.png", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results/v2_l4"))
    parser.add_argument("--phases", type=int, nargs="+", choices=(2, 3, 4), default=(2, 3, 4))
    args = parser.parse_args()
    builders = {2: phase2, 3: phase3, 4: phase4}
    for number in args.phases:
        builders[number](args.results_root / f"phase{number}")
