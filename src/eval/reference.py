"""Measure a held-out, known-optimum PEKO-style placement gap."""

import csv
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from scripts.train import load_model
from src.data.gen_synth import generate
from src.models.flow_matching import initial_positions, sample


def snap_to_grid(graph, predicted):
    extent = np.rint(1 / graph["node_feat"][0, :2].numpy()).astype(int)
    width, height = extent
    yy, xx = np.indices((height, width))
    sites = np.column_stack((xx.ravel(), yy.ravel()))
    movable = graph["movable_mask"].numpy()
    targets = (graph["x1"].numpy() + 1) * extent / 2 - 0.5
    placed = np.rint(targets).astype(int)
    fixed = placed[~movable]
    free = np.ones(len(sites), dtype=bool)
    free[fixed[:, 1] * width + fixed[:, 0]] = False
    allowed = sites[free]
    centers = (predicted.numpy()[movable] + 1) * extent / 2 - 0.5
    costs = ((centers[:, None] - allowed[None, :]) ** 2).sum(-1)
    rows, columns = linear_sum_assignment(costs)
    assert len(rows) == movable.sum()
    placed[np.flatnonzero(movable)[rows]] = allowed[columns]
    return placed


def reference_diagnostic(root, variants, seed, steps, count=16):
    models = {}
    for variant in variants:
        path = root / "checkpoints" / variant / "best.pt"
        if path.is_file():
            models[variant] = load_model(torch.load(path, map_location="cpu", weights_only=True))
    records = []
    for hybrid in (False, True):
        examples = generate(0, count, seed + 8192, hybrid)["validation"]
        for name in ("random", *models):
            ratios = []
            for index, graph in enumerate(examples):
                generator = torch.Generator().manual_seed(seed + index)
                xy = sample(models[name], graph, generator, steps) if name in models else initial_positions(graph, generator)
                assignment = snap_to_grid(graph, xy)
                edges = graph["pin_node"].numpy().reshape(-1, 2)
                hpwl = np.abs(assignment[edges[:, 0]] - assignment[edges[:, 1]]).sum()
                ref = graph["reference_hpwl"]
                if ref == 0:
                    continue
                ratio = float(hpwl / ref)
                if graph["optimum_known"] and ratio < 1:
                    raise RuntimeError("Legal synthetic HPWL is below the known optimum")
                ratios.append(ratio)
            if ratios:
                records.append(dict(method=name, test_set="hybrid" if hybrid else "pure",
                                    reference="constructed upper bound" if hybrid else "known optimum",
                                    graphs=len(ratios), geometric_mean=math.exp(np.log(ratios).mean()),
                                    median=float(np.median(ratios))))
    if records:
        output = root / "synthetic_reference.csv"
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"Synthetic reference diagnostics: {output}", flush=True)
    return records
