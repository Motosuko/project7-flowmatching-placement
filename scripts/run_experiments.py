"""Train four Project 7 ablations and evaluate them on ISPD 2005."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.prepare_ispd import DESIGNS
from scripts.train import load_model, run as train_model
from src.bookshelf.cluster import cluster_design
from src.bookshelf.parser import read_bookshelf, write_pl
from src.eval.legalize import legalize
from src.eval.official_eval import evaluate
from src.models.flow_matching import initial_positions, sample
from src.uncluster.expand import expand


RUNS = {
    "small_pure": ("small", "pure", "global"),
    "small_hybrid": ("small", "hybrid", "global"),
    "small_gat_only": ("small", "hybrid", "local"),
    "medium_hybrid": ("medium", "hybrid", "global"),
}
METHODS = ("random", *RUNS)
SCHEMA = (
    "benchmark", "method", "legalizer", "seed", "coarse_nodes", "euler_steps", "official_window_rows",
    "legalizer_rms_shift", "legal", "hpwl", "density_overflow", "density_status", "seconds", "error",
)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2), encoding="utf-8")
    partial.replace(path)


def write_report(root, designs, methods):
    rows = []
    for design in designs:
        for method in methods:
            metric = root / "reports" / design / method / "metrics.json"
            if metric.is_file():
                rows.append(json.loads(metric.read_text(encoding="utf-8")))
    summary = root / "summary.csv"
    partial = summary.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCHEMA)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(summary)
    return rows


def train_all(args, root):
    for name, (size, dataset, arch) in RUNS.items():
        print(f"Training {name} ({size}, {dataset}, {arch})", flush=True)
        train_model(argparse.Namespace(
            work_dir=root, threads=args.threads, device=args.device, seed=args.seed, size=size, arch=arch,
            dataset=dataset, run_name=name, train_graphs=args.train_graphs, val_graphs=args.val_graphs,
            steps=args.train_steps, save_every=min(50, args.train_steps), resume=True,
        ))


def finish_trial(design, output_path, tools, report, row, density, started):
    try:
        row.update(evaluate(design, output_path, tools, report, density, row["official_window_rows"]))
    except (OSError, RuntimeError, ValueError) as error:
        row["error"] = str(error)
    row["seconds"] = round(time.perf_counter() - started, 3)
    save_json(report / "metrics.json", row)
    return row


def prepare_trial(args, root, name, method, design, graph, mapping, models, snapshot_steps):
    move = ~design.is_fixed
    generator = torch.Generator().manual_seed(args.seed)
    if method == "random":
        positions = initial_positions(graph, generator)
        trajectory = {}
    else:
        guide = args.guidance if method == "guided_hybrid" else 0
        model = models["small_hybrid" if guide else method]
        snapshots = snapshot_steps if name == args.figure_design and method in {"small_hybrid", "guided_hybrid"} else ()
        result = sample(model, graph, generator, args.euler_steps, snapshots, guide)
        positions, trajectory = result if snapshots else (result, {})
    candidate = expand(design, mapping, positions.numpy(), args.seed)
    output = legalize(design, candidate)
    placement = root / "placements" / name / f"{method}.pl"
    write_pl(design, output, placement)
    if name == args.figure_design:
        from src.eval.visualize import save_layout_diagnostics
        save_layout_diagnostics(root, method, design, graph, trajectory, candidate, output, args.euler_steps)
    rms_shift = np.sqrt(np.mean(np.sum((output[move] - candidate[move]) ** 2, axis=1)))
    return placement, float(rms_shift)


def evaluate_all(args, root, designs):
    tools = args.work_dir / "tools" / "ispd2006"
    models = {}
    for name in RUNS:
        path = root / "checkpoints" / name / "best.pt"
        models[name] = load_model(torch.load(path, map_location="cpu", weights_only=True))
    methods = (*METHODS, "guided_hybrid") if args.guidance else METHODS
    snapshot_steps = tuple(round(args.euler_steps * value / 4) for value in range(5))
    torch.set_num_threads(args.threads)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in designs:
            pending = []
            todo = []
            for method in methods:
                metric = root / "reports" / name / method / "metrics.json"
                if metric.is_file():
                    previous = json.loads(metric.read_text(encoding="utf-8"))
                    if previous.get("hpwl") is not None and previous.get("density_status") not in {"tool-error", "not-run"}:
                        continue
                todo.append(method)
            if not todo:
                print(f"Reusing completed {name} checks", flush=True)
                continue
            print(f"Loading {name}; pending {len(todo)} official checks", flush=True)
            aux = args.work_dir / "data" / "ispd2005" / name / f"{name}.aux"
            design = read_bookshelf(aux)
            graph, mapping = cluster_design(design, args.clusters)
            # The official switch only changes how many rows are checked per
            # pass. Bound Perl's site map even on the widest circuit.
            width = int(design.upper[0] - design.lower[0] + 1)
            window = min(260, max(100, 5_000_000 // max(width, 1)))
            for method in todo:
                started = time.perf_counter()
                report = root / "reports" / name / method
                row = dict(benchmark=name, method=method, legalizer="cpu-lg", seed=args.seed,
                           coarse_nodes=len(graph["fixed_xy"]), euler_steps=0 if method == "random" else args.euler_steps,
                           official_window_rows=window, legal=False)
                print(f"Preparing {name} {method}", flush=True)
                try:
                    placement, shift = prepare_trial(args, root, name, method, design, graph, mapping, models,
                                                     snapshot_steps)
                    row["legalizer_rms_shift"] = shift
                    future = pool.submit(finish_trial, design, placement, tools, report, row, args.density, started)
                    pending.append(future)
                except (OSError, RuntimeError, ValueError) as error:
                    row["error"] = str(error)
                    row["seconds"] = round(time.perf_counter() - started, 3)
                    save_json(report / "metrics.json", row)
                    print(f"{name} {method}: {error}", flush=True)
                if len(pending) >= args.workers:
                    print(pending.pop(0).result(), flush=True)
                    write_report(root, designs, methods)
            for future in pending:
                print(future.result(), flush=True)
            write_report(root, designs, methods)
    rows = write_report(root, designs, methods)
    expected = len(designs) * len(methods)
    scored = sum(row.get("hpwl") is not None for row in rows)
    print(f"Official HPWL: {scored}/{expected}; summary: {root / 'summary.csv'}", flush=True)
    return scored == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("train", "evaluate", "diagnostic", "report", "all"), default="all")
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    parser.add_argument("--figure-design", choices=DESIGNS, default="adaptec1")
    parser.add_argument("--run-name", default="ablation-v1")
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--clusters", type=int, default=128)
    parser.add_argument("--euler-steps", type=int, default=12)
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--train-graphs", type=int, default=128)
    parser.add_argument("--val-graphs", type=int, default=16)
    parser.add_argument("--density", type=float, default=0.60)
    parser.add_argument("--guidance", type=float, default=0.0)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use a directory name for --run-name")
    if min(args.workers, args.threads, args.clusters, args.train_steps, args.train_graphs, args.val_graphs) < 1:
        parser.error("Thread counts and experiment sizes must be positive")
    if args.euler_steps < 4 or args.euler_steps % 4:
        parser.error("Euler steps must be a positive multiple of four for quarter-time snapshots")
    if not 0 < args.density <= 1 or args.guidance < 0:
        parser.error("Density must be in (0, 1] and guidance must be nonnegative")
    root = args.work_dir / "experiments" / args.run_name
    protocol = dict(seed=args.seed, clusters=args.clusters, euler_steps=args.euler_steps,
                    train_steps=args.train_steps, train_graphs=args.train_graphs, val_graphs=args.val_graphs,
                    density=args.density, guidance=args.guidance, figure_design=args.figure_design)
    config = root / "protocol.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != protocol:
        parser.error("This run name already uses a different protocol; choose a new name")
    save_json(config, protocol)
    if args.stage in {"train", "all"}:
        train_all(args, root)
    succeeded = True
    if args.stage in {"evaluate", "all"}:
        succeeded = evaluate_all(args, root, args.designs)
    if args.stage in {"diagnostic", "all"}:
        from src.eval.reference import reference_diagnostic
        torch.set_num_threads(args.threads)
        reference_diagnostic(root, RUNS, args.seed, args.euler_steps)
    if args.stage in {"report", "all"}:
        from src.eval.visualize import render_report
        render_report(root, args.designs, args.figure_design)
    if not succeeded:
        raise SystemExit("Some official scores are missing; see the per-placement logs.")


if __name__ == "__main__":
    main()
