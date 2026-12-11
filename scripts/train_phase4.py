"""Train the three Phase 4 families with matched corpora and optimizer budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import subprocess
import sys

from scripts.run_experiments import save_json
from scripts.train_v2 import checkpoint_folder, prepare_corpus


COUNTS = {"peko": (2000, 200), "peku": (2000, 200), "hybrid": (4000, 400)}
SEEDS = (7, 19, 42)
CORPUS_SEED = 20261210
HOLDOUT_SEED = 410730
STEPS = 3000


def prepare_family(root, family):
    train_count, val_count = COUNTS[family]
    fraction = 0.30 if family == "peku" else None
    data = prepare_corpus(root, family, train_count, val_count, CORPUS_SEED, fraction)
    stats = {}
    for split, graphs in data.items():
        nodes = [g["node_feat"].shape[0] for g in graphs]
        edges = sum(len(g["net_weight"]) for g in graphs)
        pins = sum(len(g["pin_node"]) for g in graphs)
        stats[split] = dict(graphs=len(graphs), min_nodes=min(nodes), max_nodes=max(nodes),
                            mean_degree=pins / edges,
                            nonlocal_net_fraction=1 - sum(g["local_net_count"] for g in graphs) / edges,
                            layout_seeds=[g["layout_seed"] for g in graphs])
    save_json(root / f"corpus-{family}.json", stats)
    print(f"Phase 4 corpus ready {family}: {train_count}/{val_count}, "
          f"{stats['train']['nonlocal_net_fraction']:.3f} added-net fraction", flush=True)


def train_all(work, run_name, steps):
    root = work / "experiments" / run_name
    with ProcessPoolExecutor(max_workers=3) as pool:
        preparations = {family: pool.submit(prepare_family, root, family) for family in COUNTS}
        for family, future in preparations.items():
            future.result()
            for seed in SEEDS:
                folder = checkpoint_folder(root, family, seed, "cuda")
                print(f"Phase 4 training {family} seed={seed} steps={steps}", flush=True)
                args = [sys.executable, "-u", "-m", "scripts.train_v2", "--work_dir", str(work),
                        "--run-name", run_name, "--family", family, "--seed", str(seed),
                        "--corpus-seed", str(CORPUS_SEED), "--device", "cuda", "--steps", str(steps),
                        "--save-every", str(max(1, math.ceil(steps / 6)))]
                if family == "peku":
                    args += ["--peku-long-fraction", "0.30"]
                if (folder / "latest.pt").exists():
                    args.append("--resume")
                subprocess.run(args, check=True)
    print("PHASE4 TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    train_all(args.work_dir, args.run_name, args.steps)
