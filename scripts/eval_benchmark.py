"""Compare random and flow placements using the same legalization and official scoring."""

import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from scripts.train import load_model
from src.bookshelf.cluster import cluster_design
from src.bookshelf.parser import read_bookshelf, write_pl
from src.eval.dreamplace import dreamplace_legalize
from src.eval.legalize import legalize
from src.eval.official_eval import evaluate
from src.models.flow_matching import initial_positions, sample
from src.uncluster.expand import expand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--benchmark", default="adaptec1")
    parser.add_argument("--aux", type=Path, help="Use a prepared Bookshelf manifest")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--label", help="Keep this experiment in a separate subdirectory")
    parser.add_argument("--random-only", action="store_true")
    parser.add_argument("--placer", type=Path, help="Optional DREAMPlace install's dreamplace/Placer.py")
    parser.add_argument("--detailed", action="store_true")
    parser.add_argument("--density", type=float)
    parser.add_argument("--clusters", type=int, default=128)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.detailed and not args.placer:
        parser.error("Detailed placement requires --placer")
    if min(args.clusters, args.steps, args.threads) < 1:
        parser.error("Clusters, Euler steps and threads must be positive")
    if args.density is not None and not 0 < args.density <= 1:
        parser.error("Density target must be in (0, 1]")
    if args.label and (Path(args.label).name != args.label or args.label in {".", ".."}):
        parser.error("Label must be a directory name")
    torch.set_num_threads(args.threads)

    aux = args.aux or args.work_dir / "data" / "ispd2005" / args.benchmark / f"{args.benchmark}.aux"
    tools = args.work_dir / "tools" / "ispd2006"
    if not all((tools / f"{name}.pl").is_file() for name in ("check_legality", "hpwl", "check_density_target")):
        parser.error("Prepare the official ISPD scripts with scripts/prepare_ispd.py first")
    model = None
    arch = None
    dataset = None
    if not args.random_only:
        checkpoint = args.checkpoint or args.work_dir / "checkpoints" / "small-pure" / "best.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        arch = state.get("arch", "global")
        dataset = state["config"][0]
        model = load_model(state)

    print(f"Reading {aux}", flush=True)
    design = read_bookshelf(aux)
    graph, mapping = cluster_design(design, args.clusters)
    print(f"{len(mapping):,} objects -> {len(graph['fixed_xy'])} coarse nodes, "
          f"{len(graph['net_degree'])} coarse hyperedges", flush=True)
    backend = "dreamplace-dp" if args.detailed else "dreamplace-lg" if args.placer else "cpu-lg"
    default_root = Path(aux.stem) / backend
    if args.label:
        default_root /= args.label
    placements = args.work_dir / "placements" / default_root
    reports = args.work_dir / "reports" / default_root
    scores = []
    for method in (("random", "fm") if model is not None else ("random",)):
        tick = time.perf_counter()
        generator = torch.Generator().manual_seed(args.seed)
        centers = (sample(model, graph, generator, args.steps) if method == "fm"
                   else initial_positions(graph, generator))
        candidate = expand(design, mapping, centers.numpy(), args.seed)
        raw_path = placements / f"{method}.input.pl"
        output_path = placements / f"{method}.pl"
        write_pl(design, candidate, raw_path)
        print(f"Legalizing {method} with {backend}", flush=True)
        stage = reports / method
        output = (dreamplace_legalize(design, raw_path, args.placer, stage, args.detailed)
                  if args.placer else legalize(design, candidate))
        write_pl(design, output, output_path)
        rms_shift = np.sqrt(np.mean(np.sum((output[~design.is_fixed] - candidate[~design.is_fixed]) ** 2, axis=1)))
        metrics = evaluate(design, output_path, tools, stage, args.density)
        scores.append({"benchmark": aux.stem, "method": method, "backend": backend, "seed": args.seed,
                       "architecture": arch if method == "fm" else None, "dataset": dataset if method == "fm" else None,
                       "coarse_nodes": len(centers), "euler_steps": args.steps if method == "fm" else 0,
                       "legalizer_rms_shift": float(rms_shift), **metrics, "seconds": time.perf_counter() - tick})
        print(scores[-1], flush=True)

    summary = reports / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(f"Summary: {summary}", flush=True)
    if not all(row["legal"] for row in scores):
        raise SystemExit("An official legality check failed. See the run logs.")


if __name__ == "__main__":
    main()
