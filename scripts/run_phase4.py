"""Paired multi-seed diagnostics from each coarse candidate to legal placement."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from scripts.evaluate_peko import read_positions
from scripts.prepare_ispd import DESIGNS, prepare_benchmark
from scripts.prepare_peko import DENSITIES, prepare as prepare_peko
from scripts.prepare_v2 import cached_design
from scripts.run_experiments import save_json
from scripts.run_phase3 import synchronize
from scripts.train import load_model
from scripts.train_phase4 import COUNTS, HOLDOUT_SEED, SEEDS
from scripts.train_v2 import checkpoint_folder
from src.bookshelf.parser import Bookshelf, read_bookshelf, write_pl
from src.data.synth_v2 import sample_graph
from src.eval.placement_metrics import PlacementMetrics
from src.eval.row_geometry import validate_rows
from src.eval.xdp import XDP
from src.models.batch_v2 import pack_graphs, placement_energy, sample_candidates
from src.models.flow_matching import graph_to, initial_positions
from src.uncluster.weighted import WeightedExpansion


TIERS = ("synth_peko", "synth_peku", "peko_ms", "ispd")
STAGES = ("projected", "expanded", "lg", "lg_dp")
METHODS = ("random", *COUNTS)
AUDIT_ISPD = ("adaptec1", "bigblue3")
AUDIT_PEKO = ("adaptec5", "newblue7")


@dataclass(frozen=True)
class Case:
    tier: str
    name: str
    target: float
    synth: dict | None = None
    fraction: float | None = None
    aux: Path | None = None
    reference: Path | None = None
    published: tuple | None = None


def synth_cases(count):
    sequences = np.random.SeedSequence(HOLDOUT_SEED).spawn(count)
    seeds = [seq.generate_state(1)[0] for seq in sequences]
    for i, seed in enumerate(seeds):
        yield Case("synth_peko", f"base{i:02d}", 0.60, sample_graph(seed, "peko"))
    for fraction in (0.15, 0.30, 0.50):
        for i, seed in enumerate(seeds):
            graph = sample_graph(seed, "peku", fraction / (1 - fraction))
            yield Case("synth_peku", f"long{int(100*fraction):02d}-base{i:02d}", 0.60, graph, fraction)


def synthetic_design(graph):
    width, height = graph["core"].numpy()
    y = np.arange(height)
    rows = np.column_stack((y, np.ones_like(y), np.zeros_like(y), np.ones_like(y),
                            np.ones_like(y), np.full_like(y, width))).astype(np.float64)
    pointer = np.r_[0, np.cumsum(graph["net_degree"].numpy(), dtype=np.int32)]
    return Bookshelf({}, {}, graph["site_size"].numpy().astype(np.float64),
                     graph["site_xy"].numpy().astype(np.float64), ~graph["movable_mask"].numpy(), rows,
                     graph["pin_node"].numpy().astype(np.int32), pointer,
                     np.zeros((len(graph["pin_node"]), 2), dtype=np.float32),
                     graph["net_weight"].numpy())


def cases(args):
    for case in synth_cases(args.holdout_bases):
        if case.tier in args.tiers:
            yield case
    if "ispd" in args.tiers:
        for name in args.ispd:
            yield Case("ispd", name, 0.60, aux=prepare_benchmark(args.work_dir, name))
    if "peko_ms" in args.tiers:
        root = prepare_peko(args.work_dir)
        bounds = {name: (float(ref), float(lower)) for name, ref, lower in
                  re.findall(r"(\w+)\s*\|\s*([\d.e+]+)\s*/\s*([\d.e+]+)",
                             (root / "optimalHPWL.txt").read_text())}
        for name in args.peko_ms:
            yield Case("peko_ms", name, DENSITIES[name], aux=root / name / "Peko.aux",
                       reference=root / name / "Peko-opt.pl", published=bounds[name])


def models_for(args, experiment):
    models = {}
    provenance = {}
    for method in COUNTS:
        for seed in args.seeds:
            folder = checkpoint_folder(experiment, method, seed, args.device)
            path = folder / "best.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            latest = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
            if latest["step"] != latest["protocol"]["steps"] or state["protocol"] != latest["protocol"]:
                raise RuntimeError(f"Training incomplete in {folder}")
            models[method, seed] = load_model(state).to(args.device)
            provenance[f"{method}-{seed}"] = dict(step=state["step"], budget=latest["step"],
                                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if args.phase3_checkpoint:
        path = args.phase3_checkpoint
        state = torch.load(path, map_location="cpu", weights_only=True)
        models["phase3", None] = load_model(state).to(args.device)
        provenance["phase3"] = dict(step=state["step"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return models, provenance


@torch.no_grad()
def coarse_positions(graph, model, seed, device, guidance):
    rng = torch.Generator(device=device).manual_seed(seed)
    if model is None:
        coords = initial_positions(graph, rng)
        score = placement_energy(graph, coords, 5)
    else:
        coords, score = sample_candidates(model, graph, rng, steps=24, guidance=guidance)
    synchronize(device)
    return coords, score


def audit_kind(case, method, seed, stage):
    if seed == 7 and method in METHODS and case.tier == "ispd" and case.name in AUDIT_ISPD:
        return "all_perl"
    if (seed == 7 and method in ("random", "hybrid") and case.tier == "peko_ms" and
            case.name in AUDIT_PEKO and stage == "lg_dp"):
        return "perl_hpwl"
    return None


def score_layout(coords, stage, elapsed, elapsed_dp, case, design, metrics, output, method, seed):
    start = time.perf_counter()
    failure = validate_rows(design, coords)
    geometry_seconds = time.perf_counter() - start
    row = dict(legal=not failure, geometry_seconds=geometry_seconds, lg_seconds=elapsed,
               dp_seconds=elapsed_dp, reason=failure)
    if not failure:
        start = time.perf_counter()
        row.update(metrics.measure(coords))
        row["metric_seconds"] = time.perf_counter() - start
        audit = audit_kind(case, method, seed, stage)
        if audit:
            start = time.perf_counter()
            write_pl(design, coords, output / stage / "placed.pl")
            row["write_seconds"] = time.perf_counter() - start
            row["audit"] = audit
    return row


def downstream(case, design, xdp, metrics, chosen, output, method, seed):
    start = time.perf_counter()
    try:
        legal, layout, macro_status = xdp.legalize(chosen)
    except (RuntimeError, ValueError) as error:
        return {"lg": dict(legal=False, reason=str(error), lg_seconds=time.perf_counter() - start),
                "lg_dp": dict(legal=False, reason="LG failed")}
    duration = time.perf_counter() - start
    lg = score_layout(legal, "lg", duration, 0, case, design, metrics, output, method, seed)
    lg["macro_status"] = macro_status
    if not lg["legal"]:
        return dict(lg=lg, lg_dp=dict(legal=False, reason="LG failed row geometry"))
    lg["mean_lg_displacement"] = float(np.abs(legal[metrics.movable] - chosen[metrics.movable]).sum(1).mean())
    start = time.perf_counter()
    try:
        detailed, stats = xdp.detail(legal, layout, passes=2, density_weight=0.15, target=case.target)
    except (RuntimeError, ValueError) as error:
        return dict(lg=lg, lg_dp=dict(legal=False, reason=str(error), dp_seconds=time.perf_counter() - start))
    dp = time.perf_counter() - start
    detail = score_layout(detailed, "lg_dp", duration, dp, case, design, metrics, output, method, seed)
    detail.update(stats, macro_status=macro_status)
    return dict(lg=lg, lg_dp=detail)


def benchmark(case, design, xdp, metrics, expander, packed, models, seed, method, same_slot, args, output):
    guided = method != "phase3_unguided"
    model = None if method == "random" else models[
        ("phase3", None) if method.startswith("phase3") else (method, seed)]
    start = time.perf_counter()
    coords, score = coarse_positions(packed, model, seed, args.device, 0.08 if guided else 0)
    seconds = time.perf_counter() - start
    best = int(score.argmin())
    with torch.no_grad():
        wire = placement_energy(packed, coords, 0).tolist()
    candidates, kept = [], None
    for slot, xy in enumerate(coords.chunk(4)):
        projected = metrics.measure(metrics.project(xy.cpu().numpy()))
        start = time.perf_counter()
        expanded = expander.expand(xy, seed=seed)
        synchronize(args.device)
        expansion_seconds = time.perf_counter() - start
        fine = metrics.measure(expanded)
        candidates.append(dict(slot=slot, energy=float(score[slot]), wire_energy=wire[slot],
                               weighted_overlap_energy=float(score[slot]) - wire[slot],
                               projected=projected, expanded=fine,
                               expansion_seconds=expansion_seconds))
        if slot == best:
            kept = expanded
    result = downstream(case, design, xdp, metrics, kept, output, method, seed)
    for stage, row in result.items():
        if row.get("legal"):
            row["placement_seconds"] = (seconds + candidates[best]["expansion_seconds"] +
                                         row["lg_seconds"] + row["dp_seconds"])
    oracle = min(candidates, key=lambda item: item["expanded"]["hpwl"])["slot"]
    return dict(tier=case.tier, design=case.name, method=method, seed=seed, gp_calls=0,
                target=case.target, best_slot=best, random_slot=best if same_slot is None else same_slot,
                expanded_oracle_slot=oracle, sampling_seconds=seconds, candidates=candidates, **result)


def run_case(case, args, experiment, output, models, requested_methods=None):
    methods = METHODS
    if case.tier == "ispd" and case.name in AUDIT_ISPD and args.phase3_checkpoint:
        methods += ("phase3", "phase3_unguided")
    if requested_methods is not None:
        methods = tuple(method for method in methods if method in requested_methods)
    root = output / "records" / case.tier / case.name
    if all((root / str(seed) / method / "metrics.json").exists() for seed in args.seeds for method in methods):
        return
    start = time.perf_counter()
    if case.synth:
        design, graph = synthetic_design(case.synth), case.synth
        mapping = np.arange(len(design.size), dtype=np.int32)
    else:
        design = read_bookshelf(case.aux)
        cache, _ = cached_design(case.aux, experiment, threads=args.threads, design=design)
        graph, mapping = cache["graph"], cache["mapping"].numpy()
    xdp = XDP(design, output / "native")
    metrics = PlacementMetrics(design, mapping, xdp.library, case.target, case.tier == "ispd")
    expander = WeightedExpansion(design, mapping, args.device)
    packed = graph_to(pack_graphs([graph] * 4), args.device)
    synchronize(args.device)
    setup = time.perf_counter() - start
    info = dict(tier=case.tier, design=case.name, objects=len(mapping), coarse_nodes=len(graph["node_feat"]),
                original_nets=len(design.net_weight), coarse_nets=len(graph["net_weight"]),
                setup_seconds=setup, reference_hpwl=None, target=case.target, aux=str(case.aux or ""))
    if case.synth:
        info.update(layout_seed=case.synth["layout_seed"], nominal_long_fraction=case.fraction,
                    actual_long_fraction=1 - case.synth["local_net_count"] / len(design.net_weight),
                    reference_hpwl=case.synth["reference_hpwl"], reference_kind=case.synth["reference_kind"])
        assert not validate_rows(design, design.xy_ll)
        assert metrics.hpwl(design.xy_ll)["hpwl"] == info["reference_hpwl"]
    elif case.reference:
        reference = read_positions(design, case.reference)
        failure = validate_rows(design, reference)
        info.update(reference_hpwl=metrics.hpwl(reference)["hpwl"], reference_path=str(case.reference),
                    reference_geometry_legal=not failure, reference_geometry_diagnostic=failure,
                    published_reference=case.published[0], published_lower_bound=case.published[1],
                    reference_kind="published_near_optimal")
    save_json(root / "design.json", info)
    print(f"Phase 4 design {case.tier}/{case.name} {len(mapping)} objects setup={setup:.2f}s", flush=True)
    for seed in args.seeds:
        slot = None
        for method in methods:
            location = root / str(seed) / method
            path = location / "metrics.json"
            if path.exists():
                record = json.loads(path.read_text())
            else:
                record = benchmark(case, design, xdp, metrics, expander, packed,
                                   models, seed, method, slot, args, location)
                record["setup_seconds"] = setup
                if info["reference_hpwl"]:
                    for stage in ("lg", "lg_dp"):
                        if record[stage].get("legal"):
                            record[stage]["reference_ratio"] = record[stage]["hpwl"] / info["reference_hpwl"]
                save_json(path, record)
            if method == "random":
                slot = record["best_slot"]
            stage = record["lg_dp"]
            hpwl = stage.get("hpwl")
            print(f"Phase 4 result {case.tier}/{case.name} seed={seed} {method} "
                  f"LG+DP={'legal' if stage['legal'] else stage['reason']} HPWL={hpwl}", flush=True)


def run(args):
    torch.set_num_threads(args.threads)
    experiment = args.work_dir / "experiments" / args.run_name
    output = experiment / "phase4-benchmark"
    models, provenance = models_for(args, experiment)
    protocol = dict(gp_calls=0, seeds=args.seeds, corpora=provenance, holdout_seed=HOLDOUT_SEED,
                    holdout_bases=args.holdout_bases, coarse_groups=512, threads=args.threads,
                    samples=4, sampler_steps=24, guidance=0.08, expansion_passes=3, dp_passes=2,
                    accelerator=torch.cuda.get_device_name() if args.device == "cuda" else "CPU")
    protocol["scope"] = dict(tiers=args.tiers, ispd=args.ispd, peko_ms=args.peko_ms)
    path = output / (f"protocol-{args.shard}.json" if args.shard else "protocol.json")
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Cannot resume a Phase 4 run with a changed protocol")
    save_json(path, protocol)
    for case in cases(args):
        run_case(case, args, experiment, output, models)
    print("PHASE4 PLACEMENT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--holdout-bases", type=int, default=8)
    parser.add_argument("--tiers", choices=TIERS, nargs="+", default=list(TIERS))
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    parser.add_argument("--ispd", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    parser.add_argument("--peko-ms", choices=DENSITIES, nargs="+", default=list(DENSITIES))
    parser.add_argument("--phase3-checkpoint", type=Path)
    parser.add_argument("--shard", choices=("synthetic", "real1", "real2", "real3", "real4"))
    run(parser.parse_args())
