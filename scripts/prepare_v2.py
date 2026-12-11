"""Cache v2 coarse graphs for the ISPD 2005 and PEKO-MS benchmark suites."""

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import torch

from scripts.prepare_ispd import DESIGNS, prepare_benchmark
from scripts.prepare_peko import DENSITIES, prepare as prepare_peko
from scripts.train import save_atomic
from src.bookshelf.cluster_v2 import cluster_design_v2
from src.bookshelf.parser import read_bookshelf


def input_digest(aux):
    digest = hashlib.sha256()
    entries = aux.read_text(encoding="ascii").partition(":")[2].split()
    for path in [aux, *(aux.parent / name for name in sorted(entries))]:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def cached_design(aux, folder, groups=512, max_nodes=1024, backend="auto", seed=7, threads=2, design=None):
    try:
        mtk_version = version("mtkahypar")
    except PackageNotFoundError:
        mtk_version = None
    config = dict(version="coarse-1", groups=groups, max_nodes=max_nodes, backend=backend,
                  mtkahypar=mtk_version, scipy=version("scipy"), numpy=version("numpy"),
                  seed=seed, threads=threads, source=input_digest(aux))
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    path = folder / "cache" / f"{aux.parent.name}-k{groups}-{key}.pt"
    if not path.is_file():
        if design is None:
            design = read_bookshelf(aux)
        graph, mapping, methods = cluster_design_v2(design, groups, max_nodes, backend, seed, threads)
        save_atomic(dict(graph=graph, mapping=torch.as_tensor(mapping), methods=methods, protocol=config), path)
    return torch.load(path, map_location="cpu", weights_only=True), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True, type=Path)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--designs", nargs="+", choices=(*DESIGNS, *DENSITIES, "all"), default=["all"])
    parser.add_argument("--num-groups", type=int, default=512)
    parser.add_argument("--max-nodes", type=int, default=1024)
    parser.add_argument("--backend", choices=("auto", "rcm", "mtkahypar"), default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use one directory component for --run-name")
    if args.threads < 1:
        parser.error("Threads must be positive")
    names = (*DESIGNS, *DENSITIES) if "all" in args.designs else args.designs
    for name in names:
        if name in DESIGNS:
            aux = prepare_benchmark(args.work_dir, name)
        else:
            aux = prepare_peko(args.work_dir) / name / "Peko.aux"
        graph, cache = cached_design(aux, args.work_dir / "experiments" / args.run_name,
                                     args.num_groups, args.max_nodes, args.backend, args.seed, args.threads)
        print(name, len(graph["graph"]["node_feat"]), graph["methods"], cache, flush=True)


if __name__ == "__main__":
    main()
