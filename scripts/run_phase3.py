"""Compare Random and Flow under identical weighted expansion, XDP LG and DP."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.prepare_ispd import DESIGNS, prepare_benchmark, prepare_evaluators
from scripts.prepare_v2 import cached_design
from scripts.run_experiments import save_json
from scripts.train import load_model
from src.bookshelf.parser import read_bookshelf, write_pl
from src.eval.official_eval import evaluate
from src.eval.row_geometry import validate_rows
from src.eval.xdp import XDP
from src.models.batch_v2 import pack_graphs, placement_energy, sample_candidates
from src.models.flow_matching import graph_to, initial_positions
from src.uncluster.weighted import WeightedExpansion


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def proposals(model, graph, args, method):
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    with torch.no_grad():
        if method == "random":
            xy = initial_positions(graph, rng)
            values = placement_energy(graph, xy, args.density_weight)
        else:
            xy, values = sample_candidates(model, graph, rng, args.steps, args.integrator,
                                          args.guidance, args.density_weight)
        best = int(values.argmin())
        length = len(xy) // args.samples
        return xy[best * length:(best + 1) * length], best, values.tolist()


def metrics_for_stage(design, coords, tools, folder, density, window):
    if not np.array_equal(coords[design.is_fixed], design.xy_ll[design.is_fixed]):
        raise AssertionError("Fixed coordinates changed")
    violation = validate_rows(design, coords)
    if violation:
        raise AssertionError(f"{folder.name}: {violation}")
    path = folder / "placed.pl"
    start = time.perf_counter()
    write_pl(design, coords, path)
    write_seconds = time.perf_counter() - start
    start = time.perf_counter()
    row = evaluate(design, path, tools, folder, density, window)
    score_seconds = time.perf_counter() - start
    if not row["legal"] or row["hpwl"] is None or row["density_overflow"] is None:
        raise AssertionError(f"Incomplete official metrics in {folder}")
    return dict(**row, adjusted_hpwl=row["hpwl"] * (1 + row["density_overflow"] / 100),
                write_seconds=write_seconds, official_seconds=score_seconds)


def save_summary(root):
    rows = [json.loads(file.read_text(encoding="utf8")) for file in sorted(root.glob("*/*/*/metrics.json"))]
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    partial = root / "summary.partial"
    with partial.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(root / "summary.csv")


def run(args):
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA runtime unavailable")
    device = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    root = args.work_dir / "experiments" / args.run_name / "phase3-benchmark"
    protocol = dict(seed=args.seed, num_groups=512, samples=args.samples, steps=args.steps,
                    integrator=args.integrator, guidance=args.guidance, density_weight=args.density_weight,
                    dp_density_weight=args.dp_density_weight, dp_passes=args.dp_passes, density=args.density,
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    accelerator=device, threads=args.threads, expand_iterations=3, gp_calls=0)
    protocol_path = root / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf8")) != protocol:
        raise ValueError("Phase 3 run name already contains a different protocol")
    save_json(protocol_path, protocol)
    model = load_model(torch.load(args.checkpoint, map_location="cpu", weights_only=True)).to(args.device)
    tools = prepare_evaluators(args.work_dir)
    for name in args.designs:
        if all((root / name / method / stage / "metrics.json").is_file()
               for method in ("random", "flow") for stage in ("lg", "lg_dp")):
            continue
        start = time.perf_counter()
        aux = prepare_benchmark(args.work_dir, name)
        design = read_bookshelf(aux)
        cached, _ = cached_design(aux, root.parent, threads=args.threads)
        mapping = cached["mapping"].numpy()
        graph = graph_to(pack_graphs([cached["graph"]] * args.samples), args.device)
        expander = WeightedExpansion(design, mapping, args.device)
        xdp = XDP(design, root / "native")
        synchronize(args.device)
        setup = time.perf_counter() - start
        width = design.upper[0] - design.lower[0] + 1
        window = min(260, max(100, int(5_000_000 / max(width, 1))))
        print(f"{name}: {len(mapping)} objects, {len(xdp.macros)} movable macros, "
              f"{len(cached['graph']['node_feat'])} coarse nodes, setup {setup:.2f}s", flush=True)
        for method in ("random", "flow"):
            if all((root / name / method / stage / "metrics.json").is_file() for stage in ("lg", "lg_dp")):
                continue
            start = time.perf_counter()
            xy, selected, candidates = proposals(model, graph, args, method)
            synchronize(args.device)
            sampling_seconds = time.perf_counter() - start
            start = time.perf_counter()
            candidate = expander.expand(xy, seed=args.seed)
            synchronize(args.device)
            expansion_seconds = time.perf_counter() - start
            start = time.perf_counter()
            legalized, layout, macro_status = xdp.legalize(candidate)
            lg_seconds = time.perf_counter() - start
            row = dict(benchmark=name, method=method, seed=args.seed, target_density=args.density,
                       accelerator=device, setup_seconds=setup, sampling_seconds=sampling_seconds,
                       expansion_seconds=expansion_seconds, lg_seconds=lg_seconds, macro_status=macro_status,
                       selected=selected, coarse_energy=candidates[selected], gp_calls=0)
            for stage in ("lg", "lg_dp"):
                dp_seconds = 0.0
                stats = {}
                coords = legalized
                if stage == "lg_dp":
                    start = time.perf_counter()
                    coords, stats = xdp.detail(legalized, layout, args.dp_passes, args.dp_density_weight, args.density)
                    dp_seconds = time.perf_counter() - start
                folder = root / name / method / stage
                official = metrics_for_stage(design, coords, tools, folder, args.density, window)
                record = dict(row, stage=stage, **official, dp_seconds=dp_seconds,
                              placement_seconds=sampling_seconds + expansion_seconds + lg_seconds + dp_seconds,
                              **stats)
                save_json(folder / "metrics.json", record)
                save_summary(root)
                print(json.dumps(record), flush=True)
        del xdp, expander, graph, design
    save_summary(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True, type=Path)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=["adaptec1", "bigblue3"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--integrator", choices=("euler", "heun"), default="euler")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=0.08)
    parser.add_argument("--density-weight", type=float, default=5.0)
    parser.add_argument("--dp-density-weight", type=float, default=0.15)
    parser.add_argument("--dp-passes", type=int, default=2)
    parser.add_argument("--density", type=float, default=0.60)
    args = parser.parse_args()
    if (Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."} or
            min(args.threads, args.steps, args.samples, args.dp_passes) < 1 or
            min(args.guidance, args.density_weight, args.dp_density_weight) < 0 or not 0 < args.density <= 1):
        parser.error("Invalid Phase 3 protocol")
    run(args)
