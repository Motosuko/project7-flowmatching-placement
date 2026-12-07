"""Summarize the graph-size and fanout shift from synthetic to ISPD 2005."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from scripts.prepare_ispd import DESIGNS
from src.data.gen_synth import generate


def summarize(label, objects, fixed, degrees):
    nets = sum(degrees.values())
    pins = sum(degree * count for degree, count in degrees.items())
    return {
        "dataset": label, "objects": objects, "fixed_objects": fixed, "nets": nets,
        "mean_net_degree": pins / nets, "degree_gt_2_pct": 100 * sum(n for d, n in degrees.items() if d > 2) / nets,
        "max_net_degree": max(degrees),
    }


def ispd_stats(data_dir, design):
    folder = data_dir / design
    objects = fixed = 0
    with (folder / f"{design}.nodes").open("rb") as stream:
        for line in stream:
            if line.startswith(b"NumNodes"):
                objects = int(line.split()[-1])
            elif line.startswith(b"NumTerminals"):
                fixed = int(line.split()[-1])
            if objects and fixed:
                break
    degrees = Counter()
    with (folder / f"{design}.nets").open("rb") as stream:
        for line in stream:
            if line.startswith(b"NetDegree"):
                degrees[int(line.split()[2])] += 1
    return summarize(design, objects, fixed, degrees)


def synthetic_stats(hybrid):
    rows = generate(128, 16, 7, hybrid)
    graphs = rows["train"] + rows["validation"]
    degrees = Counter()
    for graph in graphs:
        degrees.update(np.rint(graph["net_degree"].numpy()).astype(int).tolist())
    return summarize("synthetic_hybrid" if hybrid else "synthetic_pure",
                     sum(len(g["movable_mask"]) for g in graphs),
                     sum((~g["movable_mask"]).sum().item() for g in graphs), degrees)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.work_dir / "data" / "ispd2005"
    rows = [synthetic_stats(False), synthetic_stats(True)]
    rows.extend(ispd_stats(root, name) for name in DESIGNS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
