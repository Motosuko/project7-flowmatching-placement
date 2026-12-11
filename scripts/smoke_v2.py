"""Verify v2 corpora, packed attention, placement sampling and fixed anchors."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from scripts.prepare_ispd import prepare_benchmark
from scripts.prepare_v2 import cached_design
from scripts.train import load_model
from scripts.train_v2 import checkpoint_folder, prepare_corpus
from src.models.batch_v2 import pack_graphs, sample_candidates
from src.models.flow_matching import graph_to


def check_layout(graph):
    width, height = graph["core"].tolist()
    area = np.zeros((width, height), dtype=bool)
    for (x, y), (w, h) in zip(graph["site_xy"].tolist(), graph["site_size"].tolist()):
        assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
        assert not area[x:x + w, y:y + h].any()
        area[x:x + w, y:y + h] = True
    assert 256 <= len(graph["node_feat"]) <= 1024


@torch.no_grad()
def check_independence(model, examples):
    graph = pack_graphs(examples)
    positions = graph["x1"]
    times = positions.new_tensor([0.2, 0.7])
    baseline = model(graph, positions, times)
    for i, example in enumerate(examples):
        start, stop = graph["node_ptr"][i:i + 2]
        expected = model(example, example["x1"], times[i])
        torch.testing.assert_close(baseline[start:stop], expected, atol=2e-5, rtol=2e-5)
    perturbed = positions.clone()
    perturbed[graph["node_ptr"][1]:] += 20
    torch.testing.assert_close(baseline[:graph["node_ptr"][1]],
                               model(graph, perturbed, times)[:graph["node_ptr"][1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True, type=Path)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backend", choices=("auto", "rcm", "mtkahypar"), default="auto")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.work_dir / "experiments" / args.run_name
    corpus = {family: prepare_corpus(root, family, 16, 4, 7) for family in ("peko", "peku", "hybrid")}
    for family, sets in corpus.items():
        assert {g["layout_seed"] for g in sets["train"]}.isdisjoint(g["layout_seed"] for g in sets["validation"])
        for graph in sets["train"] + sets["validation"]:
            check_layout(graph)
        degrees = torch.cat([g["net_degree"] for g in sets["train"]])
        assert int(degrees.max()) > 2 and int(degrees.max()) <= 20
        print(f"{family}: nodes {min(len(g['node_feat']) for g in sets['train'])}"
              f"-{max(len(g['node_feat']) for g in sets['train'])}, "
              f"mean degree {float(degrees.mean()):.2f}, max {int(degrees.max())}", flush=True)
    for split in ("train", "validation"):
        for pure, long in zip(corpus["peko"][split], corpus["peku"][split]):
            for key in ("x1", "fixed_xy", "movable_mask"):
                assert torch.equal(pure[key], long[key])
            count = len(pure["pin_node"])
            assert torch.equal(pure["pin_node"], long["pin_node"][:count])
            assert pure["reference_kind"] == "proven_optimal"
            assert long["reference_kind"] == "feasible_upper_bound"
            assert long["reference_hpwl"] > pure["reference_hpwl"]
    checkpoint = checkpoint_folder(root, "hybrid", 7, args.device) / "best.pt"
    model = load_model(torch.load(checkpoint, map_location="cpu", weights_only=True))
    check_independence(model, corpus["hybrid"]["validation"][:2])
    model.to(args.device)
    aux = prepare_benchmark(args.work_dir, "adaptec1")
    start = time.perf_counter()
    cache, path = cached_design(aux, root, backend=args.backend)
    cached, repeated = cached_design(aux, root, backend=args.backend)
    assert path == repeated and torch.equal(cache["mapping"], cached["mapping"])
    graph = cache["graph"]
    assert 512 <= len(graph["node_feat"]) <= 1024 and len(cache["mapping"]) == 211447
    elapsed = time.perf_counter() - start
    packed = graph_to(pack_graphs([graph] * 4), args.device)
    scores = {}
    unguided = None
    for label, method, guidance in (("euler", "euler", 0.0), ("euler_guided", "euler", 0.08),
                                    ("heun_guided", "heun", 0.08)):
        generator = torch.Generator(device=args.device).manual_seed(7)
        xy, energy = sample_candidates(model, packed, generator, args.steps, method, guidance)
        fixed = ~packed["movable_mask"]
        assert torch.isfinite(xy).all() and torch.isfinite(energy).all()
        assert (xy[~fixed].abs() <= 1).all()
        assert torch.equal(xy[fixed], packed["fixed_xy"][fixed])
        if label == "euler":
            unguided = xy
        elif label == "euler_guided":
            assert not torch.equal(unguided[~fixed], xy[~fixed])
        scores[label] = [float(v) for v in energy]
        chosen = int(energy.argmin())
        coordinates = xy[packed["node_ptr"][chosen]:packed["node_ptr"][chosen + 1]]
        torch.save(coordinates.cpu(), root / f"candidate-{args.device}-{label}.pt")
    assert all(math.isfinite(value) for group in scores.values() for value in group)
    result = dict(nodes=len(graph["node_feat"]), nets=len(graph["net_degree"]), partition=cache["methods"],
                  setup_and_cache_check_seconds=elapsed, seed=7, sample_steps=args.steps, candidates=scores)
    (root / f"smoke-{args.device}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
