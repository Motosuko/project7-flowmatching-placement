"""Rank multiple coarse v2 placements with optional sampling guidance."""

import argparse
from pathlib import Path

import torch

from scripts.train import load_model, save_atomic
from src.models.batch_v2 import pack_graphs, sample_candidates
from src.models.flow_matching import graph_to


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--integrator", choices=("euler", "heun"), default="euler")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=0)
    parser.add_argument("--density-weight", type=float, default=5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.steps, args.num_samples) < 1 or min(args.guidance, args.density_weight) < 0:
        parser.error("Invalid sampling protocol")
    cache = torch.load(args.graph_cache, map_location="cpu", weights_only=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_model(checkpoint).to(args.device)
    batch = graph_to(pack_graphs([cache["graph"]] * args.num_samples), args.device)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    coordinates, energies = sample_candidates(model, batch, generator, args.steps, args.integrator,
                                               args.guidance, args.density_weight)
    chosen = int(energies.argmin())
    n = len(cache["graph"]["node_feat"])
    save_atomic(dict(coarse_xy=coordinates[chosen * n:(chosen + 1) * n].cpu(), mapping=cache["mapping"],
                     energies=energies.cpu(), chosen=chosen, seed=args.seed, steps=args.steps,
                     integrator=args.integrator, guidance=args.guidance,
                     density_weight=args.density_weight, graph_protocol=cache["protocol"],
                     model_protocol=checkpoint.get("protocol")), args.output)
    print(f"Selected candidate {chosen} with energy {float(energies[chosen]):.6f}")


if __name__ == "__main__":
    main()
