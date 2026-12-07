"""Train repeated placements and test seed and Euler-step sensitivity."""

import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.prepare_ispd import DESIGNS, prepare_benchmark, prepare_evaluators
from scripts.run_experiments import RUNS, save_json
from scripts.train import load_model, run as train
from src.bookshelf.cluster import cluster_design
from src.bookshelf.parser import read_bookshelf, write_pl
from src.eval.legalize import legalize
from src.eval.official_eval import evaluate
from src.models.flow_matching import initial_positions, sample
from src.uncluster.expand import expand


def checkpoint(root, seed, method):
    return root / f"seed-{seed}" / "checkpoints" / method / "best.pt"


def train_models(args, root):
    for seed in args.seeds:
        for method in args.methods:
            size, dataset, arch = RUNS[method]
            path = checkpoint(root, seed, method)
            started = time.perf_counter()
            train(SimpleNamespace(work_dir=root / f"seed-{seed}", seed=seed,
                                  run_name=method, size=size, dataset=dataset, arch=arch,
                                  device=args.device, steps=args.train_steps, save_every=50,
                                  threads=args.threads, resume=True, train_graphs=128, val_graphs=16))
            timing = path.parent / "followup.json"
            if not timing.exists():
                if args.device == "cuda":
                    torch.cuda.synchronize()
                save_json(timing, dict(seed=seed, method=method, steps=args.train_steps,
                                       seconds=round(time.perf_counter() - started, 4),
                                       device=args.device,
                                       accelerator=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                                       torch_version=torch.__version__))


def trials(args):
    for seed in args.seeds:
        yield seed, "random", 0
        for method in args.methods:
            yield seed, method, args.euler_steps[0]
    # The same checkpoint and same initial coordinates isolate solver resolution.
    for steps in args.euler_steps[1:]:
        yield args.seeds[0], args.methods[-1], steps


def score(args, root):
    tools = prepare_evaluators(args.work_dir)
    torch.set_num_threads(args.threads)
    models = {(seed, method): load_model(torch.load(checkpoint(root, seed, method),
                                                 map_location="cpu", weights_only=True))
              for seed in args.seeds for method in args.methods}
    rows = []
    for name in args.designs:
        design = read_bookshelf(prepare_benchmark(args.work_dir, name))
        graph, mapping = cluster_design(design)
        width = int(design.upper[0] - design.lower[0] + 1)
        window = min(260, max(100, 5_000_000 // max(width, 1)))
        for seed, method, steps in trials(args):
            folder = root / "scores" / name / f"{seed}-{method}-{steps}"
            folder.mkdir(parents=True, exist_ok=True)
            report = folder / "metrics.json"
            if report.is_file():
                prior = json.loads(report.read_text(encoding="utf-8"))
                if prior.get("hpwl") is not None and prior.get("density_overflow") is not None:
                    rows.append(prior)
                    continue
            generator = torch.Generator().manual_seed(seed)
            start = time.perf_counter()
            xy = (sample(models[seed, method], graph, generator, steps) if steps else
                  initial_positions(graph, generator))
            sample_seconds = time.perf_counter() - start
            start = time.perf_counter()
            candidate = expand(design, mapping, xy.numpy(), seed)
            placement = folder / "placed.pl"
            write_pl(design, legalize(design, candidate), placement)
            placement_seconds = time.perf_counter() - start
            start = time.perf_counter()
            metrics = evaluate(design, placement, tools, folder, 0.60, window)
            row = dict(design=name, seed=seed, method=method, euler_steps=steps, train_steps=args.train_steps,
                       sample_seconds=sample_seconds, expand_legalize_write_seconds=placement_seconds,
                       score_seconds=time.perf_counter() - start, **metrics)
            save_json(report, row)
            rows.append(row)
            print(row, flush=True)
        with (root / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--methods", nargs="+", choices=RUNS, default=["small_pure", "medium_hybrid"])
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=["adaptec1", "bigblue1"])
    parser.add_argument("--train-steps", type=int, default=1200)
    parser.add_argument("--euler-steps", nargs="+", type=int, default=[12, 32, 64])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.threads, args.train_steps, *args.euler_steps) < 1:
        parser.error("Steps and threads must be positive")
    root = args.work_dir / f"robustness-{args.device}-{args.train_steps}"
    if args.stage in ("train", "all"):
        train_models(args, root)
    if args.stage in ("evaluate", "all"):
        score(args, root)
