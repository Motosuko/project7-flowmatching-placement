"""Train the batched placement flow in an isolated v2 experiment directory."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import time

import torch

from scripts.run_experiments import save_json
from scripts.train import save_atomic
from src.data.synth_v2 import FAMILIES, generate
from src.models.batch_v2 import batch_loss, pack_graphs
from src.models.flow_matching import PlacementFlow, graph_to


CORPUS_VERSION = "multipin-2"


def checkpoint_folder(root, family, seed, device):
    return root / "checkpoints" / f"{CORPUS_VERSION}-{family}-seed{seed}-{device}"


def prepare_corpus(root, family, train_count, val_count, seed, peku_fraction=None):
    suffix = "" if peku_fraction is None else f"-long{peku_fraction:.9g}"
    path = root / "cache" / f"{CORPUS_VERSION}-{family}-{seed}-{train_count}-{val_count}{suffix}.pt"
    if not path.is_file():
        # The generator takes the number of added nets relative to the local net count.
        ratio = 0.30 if peku_fraction is None else peku_fraction / (1 - peku_fraction)
        save_atomic(generate(family, train_count, val_count, seed, ratio), path)
    return torch.load(path, map_location="cpu", weights_only=True)


def batches(graphs, batch_size):
    # Bucketing reduces padding. The recorded step selects a deterministic batch.
    graph_order = sorted(graphs, key=lambda g: len(g["node_feat"]))
    return [pack_graphs(graph_order[first:first + batch_size])
            for first in range(0, len(graph_order), batch_size)]


@torch.no_grad()
def validate(model, validation, args, precision):
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 2)
    weighted, count = 0.0, 0
    with torch.autocast(args.device, dtype=precision, enabled=args.device == "cuda"):
        for graph in validation:
            length = len(graph["valid_nodes"])
            weighted += length * float(batch_loss(model, graph_to(graph, args.device), generator))
            count += length
    return weighted / count


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    precision = torch.bfloat16 if bf16 else torch.float16 if args.device == "cuda" else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda" and not bf16)
    model_config = dict(width=args.width, heads=4, blocks=2, use_attention=True)
    model = PlacementFlow(**model_config).to(args.device)
    ema = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    corpus_seed = args.seed if args.corpus_seed is None else args.corpus_seed
    corpus = prepare_corpus(args.root, args.family, args.train_graphs, args.val_graphs, corpus_seed,
                            args.peku_long_fraction)
    training = batches(corpus["train"], args.batch_size)
    validation = batches(corpus["validation"], args.batch_size)
    del corpus
    folder = checkpoint_folder(args.root, args.family, args.seed, args.device)
    latest, best_file = folder / "latest.pt", folder / "best.pt"
    protocol = dict(corpus=CORPUS_VERSION, family=args.family, device=args.device, seed=args.seed,
                    precision=str(precision), architecture=model_config, steps=args.steps, warmup=args.warmup,
                    ema_decay=args.ema_decay, batch_size=args.batch_size, train_graphs=args.train_graphs,
                    val_graphs=args.val_graphs)
    if args.corpus_seed is not None:
        protocol["corpus_seed"] = corpus_seed
    if args.peku_long_fraction is not None:
        protocol["peku_long_fraction"] = args.peku_long_fraction
    best, start, history = math.inf, 1, []
    if latest.exists():
        if not args.resume:
            raise FileExistsError(f"{latest} already exists. Use --resume.")
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        if checkpoint["protocol"] != protocol:
            raise ValueError("Resume requires the original v2 training protocol")
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        generator.set_state(checkpoint["generator"])
        start, best, history = checkpoint["step"] + 1, checkpoint["best"], checkpoint["history"]
    stop = args.until or args.steps
    if start > stop:
        return latest

    measured_graphs = measured_steps = 0
    peak_allocated = peak_reserved = 0
    projection_types = set()
    hook = model.node_in.register_forward_hook(
        lambda module, inputs, output: projection_types.add(str(output.dtype)))
    measure_start = max(start, args.measure_after + 1)
    timer = None
    elapsed = 0.0
    try:
        for step in range(start, stop + 1):
            if step == measure_start:
                synchronize(args.device)
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                timer = time.perf_counter()
            graph = graph_to(training[(step - 1) % len(training)], args.device)
            if step <= args.warmup:
                lr_ratio = step / args.warmup
            else:
                fraction = (step - args.warmup - 1) / max(1, args.steps - args.warmup - 1)
                lr_ratio = 0.05 + 0.95 * (1 + math.cos(math.pi * fraction)) / 2
            optimizer.param_groups[0]["lr"] = 3e-4 * lr_ratio
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=precision, enabled=args.device == "cuda"):
                loss = batch_loss(model, graph, generator)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - args.ema_decay)
            if timer is not None:
                measured_graphs += len(graph["valid_nodes"])
                measured_steps += 1
            if step % args.save_every == 0 or step == stop:
                if timer is not None:
                    synchronize(args.device)
                    elapsed += time.perf_counter() - timer
                    if args.device == "cuda":
                        peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated())
                        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
                val = validate(ema, validation, args, precision)
                train_value = float(loss.detach())
                if not math.isfinite(train_value) or not math.isfinite(val):
                    raise RuntimeError("Non-finite v2 loss")
                improved = val < best
                best = min(best, val)
                history.append(dict(step=step, train_loss=train_value, validation_loss=val))
                state = dict(protocol=protocol, model_config=model_config, model=model.state_dict(),
                             ema=ema.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                             generator=generator.get_state(), step=step, best=best, history=history)
                if improved or not best_file.exists():
                    save_atomic({**state, "model": ema.state_dict()}, best_file)
                save_atomic(state, latest)
                print(f"step={step} train={train_value:.5f} validation={val:.5f}", flush=True)
                if timer is not None:
                    synchronize(args.device)
                    if args.device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    timer = time.perf_counter()
    finally:
        hook.remove()
    save_json(folder / "timing.json", dict(
        device=args.device, accelerator=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        torch_version=str(torch.__version__), native_bf16=bf16, projection_types=sorted(projection_types),
        batch_size=args.batch_size, measured_steps=measured_steps, measured_graphs=measured_graphs,
        train_seconds=elapsed, graphs_per_second=measured_graphs / elapsed if elapsed else None,
        peak_allocated_bytes=peak_allocated if args.device == "cuda" and measured_steps else None,
        peak_reserved_bytes=peak_reserved if args.device == "cuda" and measured_steps else None,
        history=history))
    return latest


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--run-name", default="v2_l4")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--family", choices=FAMILIES, default="hybrid")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--corpus-seed", type=int)
    parser.add_argument("--peku-long-fraction", type=float,
                        help="Nominal added-net fraction of the final PEKU net list")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--train-graphs", type=int)
    parser.add_argument("--val-graphs", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--measure-after", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--until", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    defaults = (4000, 400) if args.family == "hybrid" else (2000, 200)
    args.train_graphs = defaults[0] if args.train_graphs is None else args.train_graphs
    args.val_graphs = defaults[1] if args.val_graphs is None else args.val_graphs
    args.warmup = min(args.steps - 1, max(1, round(args.steps * 0.05))) if args.warmup is None else args.warmup
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("Use one directory component for --run-name")
    if (min(args.steps, args.threads, args.batch_size, args.width, args.save_every,
            args.train_graphs, args.val_graphs) < 1 or args.width % 4 or
            not 0 <= args.warmup < args.steps or not 0 <= args.ema_decay < 1 or args.measure_after < 0 or
            args.until is not None and not 1 <= args.until <= args.steps or
            args.peku_long_fraction is not None and
            (args.family != "peku" or not 0 <= args.peku_long_fraction <= 0.5)):
        parser.error("Invalid training configuration")
    args.root = args.work_dir / "experiments" / args.run_name
    return args


if __name__ == "__main__":
    train(arguments())
