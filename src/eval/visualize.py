"""Export plot data and publication-ready Project 7 figures."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


LABELS = {
    "random": "Random",
    "small_pure": "Small / Pure",
    "small_hybrid": "Small / Hybrid",
    "small_gat_only": "GAT-only / Hybrid",
    "medium_hybrid": "Medium / Hybrid",
    "guided_hybrid": "Small / Hybrid + guide",
}


def save_figure(fig, name):
    fig.savefig(name.with_suffix(".png"), dpi=155, bbox_inches="tight")
    fig.savefig(name.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def density_image(design, xy, bins=64):
    dim = design.upper - design.lower
    mask = ~design.is_fixed
    selected = xy[mask] + design.size[mask] * 0.5
    centers = (selected - design.lower) / dim
    # For visualization only, assign each object's physical area to its center bin.
    counts = np.histogram2d(*np.clip(centers, 0, 1).T, bins=bins, range=((0, 1), (0, 1)),
                            weights=design.size[mask].prod(axis=1))[0]
    return counts.T / (dim.prod() / bins**2)


def save_layout_diagnostics(root, method, design, graph, trajectory, candidate, output, euler_steps):
    folder = root / "plot_data"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(before=density_image(design, candidate), after=density_image(design, output),
                  movable=graph["movable_mask"].numpy())
    if trajectory:
        arrays.update(times=np.array(list(trajectory)) / euler_steps,
                      xy=np.stack([position.numpy() for position in trajectory.values()]))
    np.savez_compressed(folder / f"{method}.npz", **arrays)


def comparison_heatmap(ratios, names, designs, title, output):
    fig, ax = plt.subplots(figsize=(8.2, 5.2), layout="constrained")
    span = max(1.0, np.max(np.abs(ratios[np.isfinite(ratios)]), initial=0))
    color = plt.colormaps["RdBu_r"].with_extremes(bad="#e8e8e8")
    image = ax.imshow(ratios, aspect="auto", cmap=color, norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span))
    for (i, j), value in np.ndenumerate(ratios):
        label = f"{value:+.1f}%" if np.isfinite(value) else "—"
        ax.text(j, i, label, va="center", ha="center", fontsize=10,
                color="white" if np.isfinite(value) and abs(value) > span * 0.55 else "#202020")
    ax.set_xticks(np.arange(len(names)), [LABELS[name] for name in names], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(designs)), designs)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.82, label="Change vs. Random + LG (%)")
    save_figure(fig, output)


def render_report(root, designs, figure_design):
    report = root / "summary.csv"
    with report.open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    charts = root / "figures"
    charts.mkdir(parents=True, exist_ok=True)
    table = {(row["benchmark"], row["method"]): row for row in scores}
    methods = [name for name in LABELS if name != "random" and any(key[1] == name for key in table)]
    aggregates = []
    if methods:
        ratios = np.full((len(designs), len(methods)), np.nan)
        adjusted = np.full_like(ratios, np.nan)
        for i, design in enumerate(designs):
            baseline = table.get((design, "random"), {})
            base = baseline.get("hpwl")
            base_density = baseline.get("density_overflow")
            if not base:
                continue
            for j, method in enumerate(methods):
                row = table.get((design, method), {})
                value = row.get("hpwl")
                density = row.get("density_overflow")
                if value:
                    ratio = float(value) / float(base)
                    ratios[i, j] = 100 * (ratio - 1)
                    if density not in (None, "") and base_density not in (None, ""):
                        adjusted[i, j] = 100 * (ratio * (100 + float(density)) / (100 + float(base_density)) - 1)
        comparison_heatmap(ratios, methods, designs, "Official HPWL change after CPU legalization",
                           charts / "official_hpwl")
        if np.isfinite(adjusted).any():
            comparison_heatmap(adjusted, methods, designs, "Density-adjusted HPWL change after CPU legalization",
                               charts / "density_adjusted_hpwl")
        for j, method in enumerate(methods):
            raw = ratios[np.isfinite(ratios[:, j]), j]
            scored = adjusted[np.isfinite(adjusted[:, j]), j]
            aggregates.append(dict(method=method, official_pairs=len(raw), raw_hpwl_wins=int((raw < 0).sum()),
                                   raw_geomean_pct=100 * np.expm1(np.log1p(raw / 100).mean()) if len(raw) else "",
                                   density_pairs=len(scored),
                                   adjusted_geomean_pct=100 * np.expm1(np.log1p(scored / 100).mean())
                                   if len(scored) else ""))
        with (root / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(aggregates[0]))
            writer.writeheader()
            writer.writerows(aggregates)

    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for name, title in LABELS.items():
        trace = root / "checkpoints" / name / "training.csv"
        if trace.is_file():
            with trace.open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
            ax.plot([int(v["step"]) for v in history], [float(v["validation_loss"]) for v in history],
                    marker="o", markersize=3, label=title)
    if ax.lines:
        ax.grid(alpha=0.2)
        ax.set(xlabel="Optimizer step", ylabel="Masked velocity MSE", title="Synthetic validation curves")
        ax.legend(frameon=False)
        save_figure(fig, charts / "training")
    else:
        plt.close(fig)

    plot_data = root / "plot_data"
    flow = plot_data / "small_hybrid.npz"
    if flow.is_file():
        with np.load(flow) as data:
            if "xy" in data:
                fig, axes = plt.subplots(1, len(data["times"]), figsize=(11.9, 2.8), layout="constrained")
                for ax, t, xy in zip(axes, data["times"], data["xy"]):
                    movable = data["movable"]
                    ax.scatter(*xy[movable].T, c="#3672ab", s=8, alpha=0.75)
                    ax.scatter(*xy[~movable].T, c="#ca6a34", s=8, marker="s")
                    ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", title=f"t = {t:.2f}")
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.suptitle(f"{figure_design} · Small / Hybrid coarse trajectory")
                save_figure(fig, charts / "placement_evolution")

    density_files = [path for key in ("random", "small_hybrid", "guided_hybrid")
                     if (path := plot_data / f"{key}.npz").is_file()]
    if density_files:
        panels = []
        for file in density_files:
            with np.load(file) as data:
                panels.append((LABELS[file.stem], data["before"], data["after"]))
        vmax = max(1.0, max(float(np.quantile(panel[1], 0.98)) for panel in panels))
        fig, axes = plt.subplots(2, len(panels), figsize=(3.35 * len(panels), 5.7), squeeze=False,
                                 layout="constrained")
        for j, (label, before, after) in enumerate(panels):
            for i, (title, values) in enumerate((("Before LG", before), ("After LG", after))):
                ax = axes[i, j]
                image = ax.imshow(values, origin="lower", cmap="magma", vmin=0, vmax=vmax)
                ax.set_title(f"{label}\n{title}", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{figure_design} · Binned movable-cell area")
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.80, label="Movable area / bin area")
        save_figure(fig, charts / "placement_density")

    reference_path = root / "synthetic_reference.csv"
    if reference_path.is_file():
        with reference_path.open(encoding="utf-8", newline="") as stream:
            reference = {(row["test_set"], row["method"]): row for row in csv.DictReader(stream)}
        methods_ref = [name for name in LABELS if ("pure", name) in reference]
        if methods_ref:
            fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), sharey=True, layout="constrained")
            for ax, subset, denominator in zip(axes, ("pure", "hybrid"), ("known optimum", "constructed bound")):
                values = [float(reference[(subset, name)]["geometric_mean"]) for name in methods_ref]
                ax.bar(np.arange(len(values)), values, color="#417ab0")
                ax.axhline(1, color="#333333", linestyle="--", linewidth=1)
                ax.set_xticks(np.arange(len(values)), [LABELS[name] for name in methods_ref], rotation=28, ha="right")
                ax.set(title=f"{subset.title()} · {denominator}")
            axes[0].set_ylabel("Geometric mean of HPWL / reference")
            save_figure(fig, charts / "synthetic_reference")

    header = "| Circuit | Method | Legal | Official HPWL | Density overflow |\n| --- | --- | --- | ---: | ---: |\n"
    lines = []
    for design in designs:
        for method in ("random", *methods):
            row = table.get((design, method), {})
            hpwl = f"{float(row['hpwl']):,.2f}" if row.get("hpwl") else "—"
            density = row.get("density_overflow") or "—"
            lines.append(f"| {design} | {LABELS[method]} | {row.get('legal', '—')} | {hpwl} | {density} |")
    overview = []
    if aggregates:
        overview.extend(["| Method | Official pairs | Raw HPWL wins | Raw geomean Δ | Density-adjusted geomean Δ |",
                         "| --- | ---: | ---: | ---: | ---: |"])
        for row in aggregates:
            raw_delta = row["raw_geomean_pct"]
            adjusted_delta = row["adjusted_geomean_pct"]
            raw_text = f"{raw_delta:+.2f}%" if raw_delta != "" else "—"
            adjusted_text = f"{adjusted_delta:+.2f}%" if adjusted_delta != "" else "—"
            overview.append(f"| {LABELS[row['method']]} | {row['official_pairs']} | {row['raw_hpwl_wins']}"
                            f" | {raw_text} | {adjusted_text} |")
    (root / "results.md").write_text("# ISPD 2005 official evaluation\n\n" + "\n".join(overview) + "\n\n"
                                     + header + "\n".join(lines) + "\n", encoding="utf-8")
