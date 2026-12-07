"""Score the published PEKO-MS placements and matched random/flow layouts."""

import argparse
import csv
import re
import time
from pathlib import Path

import torch
import numpy as np

from scripts.prepare_ispd import prepare_evaluators
from scripts.prepare_peko import DENSITIES, prepare
from scripts.train import load_model
from src.bookshelf.cluster import cluster_design
from src.bookshelf.parser import read_bookshelf, records, write_pl
from src.eval.legalize import legalize
from src.eval.official_eval import measure_hpwl
from src.eval.row_geometry import validate_rows
from src.models.flow_matching import initial_positions, sample
from src.uncluster.expand import expand


def read_positions(design, path):
    xy = np.full_like(design.xy_ll, np.nan)
    for row in records(path):
        index = design.names[row[0]]
        if np.isfinite(xy[index, 0]):
            raise ValueError(f"Repeated placement for {row[0]!r}")
        xy[index] = float(row[1]), float(row[2])
    return xy


def run(args):
    inputs = prepare(args.work_dir)
    tools = prepare_evaluators(args.work_dir)
    torch.set_num_threads(args.threads)
    model = load_model(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    root = args.work_dir / "peko-geometry"
    root.mkdir(parents=True, exist_ok=True)
    bounds = {}
    for line in (inputs / "optimalHPWL.txt").read_text().splitlines():
        match = re.search(r"(\w+)\s*\|\s*([\d.e+]+)\s*/\s*([\d.e+]+)", line)
        if match:
            bounds[match[1]] = tuple(map(float, match.groups()[1:]))
    rows = []
    for name in args.designs:
        print(f"PEKO-MS {name}", flush=True)
        design = read_bookshelf(inputs / name / "Peko.aux")
        graph, mapping = cluster_design(design)
        reference_hpwl = None
        for method in ("reference", "random", "flow"):
            start = time.perf_counter()
            folder = root / name / method
            folder.mkdir(parents=True, exist_ok=True)
            placement = inputs / name / "Peko-opt.pl"
            row = dict(design=name, method=method, objects=len(design.size), fixed=int(design.is_fixed.sum()),
                       target_density=DENSITIES[name], legal=False, hpwl=None,
                       published_reference=bounds[name][0], published_lower_bound=bounds[name][1])
            try:
                if method == "reference":
                    xy = read_positions(design, placement)
                else:
                    rng = torch.Generator().manual_seed(args.seed)
                    xy = sample(model, graph, rng, args.steps) if method == "flow" else initial_positions(graph, rng)
                    placement = folder / "placed.pl"
                    xy = legalize(design, expand(design, mapping, xy.numpy(), args.seed))
                    write_pl(design, xy, placement)
                    xy = read_positions(design, placement)
                diagnostic = validate_rows(design, xy)
                row["legal"] = not diagnostic
                row["legality_diagnostic"] = diagnostic
                if row["legal"] or method == "reference":
                    row["hpwl"] = measure_hpwl(design, placement, tools, folder)
            except (ValueError, RuntimeError, OSError) as error:
                row["error"] = str(error)
            if method == "reference":
                reference_hpwl = row.get("hpwl")
            row["ratio_to_recomputed_reference"] = (row["hpwl"] / reference_hpwl
                                                    if reference_hpwl and row["hpwl"] is not None else None)
            row["seconds"] = round(time.perf_counter() - start, 3)
            rows.append(row)
            columns = list(dict.fromkeys(key for record in rows for key in record))
            with (root / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--designs", nargs="+", choices=DENSITIES, default=list(DENSITIES))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
