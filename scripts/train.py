"""Train the small conditional placement flow on one packed synthetic dataset."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from src.data.gen_synth import generate
from src.models.flow_matching import PlacementFlow, flow_loss, graph_to


MODEL_SIZES = {"tiny": (32, 0), "small": (64, 2), "medium": (128, 2)}


def load_model(state):
    config = state.get("model_config", {"use_attention": state.get("arch", "global") == "global"})
    model = PlacementFlow(**config)
    model.load_state_dict(state["model"])
    return model.eval()


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
    try:
        torch.save(payload, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def validate(model, examples, device, dtype, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=device == "cuda"):
        value = sum(flow_loss(model, graph_to(graph, device), generator).item() for graph in examples) / len(examples)
    model.train()
    return value


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required for --device cuda")
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16 if device == "cuda" else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and not bf16)
    width, blocks = MODEL_SIZES[args.size]
    model_config = {"width": width, "blocks": blocks, "use_attention": args.arch == "global"}
    model = PlacementFlow(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)

    dataset_path = args.work_dir / "cache" / f"synth-v2-{args.dataset}-{args.seed}-{args.train_graphs}-{args.val_graphs}.pt"
    if not dataset_path.is_file():
        save_atomic(generate(args.train_graphs, args.val_graphs, args.seed, args.dataset == "hybrid"), dataset_path)
    examples = torch.load(dataset_path, map_location="cpu", weights_only=True)
    signature = (args.dataset, args.seed, args.train_graphs, args.val_graphs, args.steps)
    out = args.work_dir / "checkpoints" / args.run_name
    latest, best_path = out / "latest.pt", out / "best.pt"
    best = float("inf")
    history = []
    first_step = 1
    if args.resume and latest.is_file():
        prior = torch.load(latest, map_location="cpu", weights_only=True)
        if tuple(prior["config"]) != signature or prior.get("arch", "global") != args.arch:
            raise ValueError("Resume requires the same dataset, architecture, seed and total step budget")
        if prior.get("model_config", {"width": 32, "blocks": 0, "use_attention": args.arch == "global"}) != model_config:
            raise ValueError("Resume requires the same model size")
        model.load_state_dict(prior["model"])
        optimizer.load_state_dict(prior["optimizer"])
        if scaler.is_enabled() and prior["scaler"]:
            scaler.load_state_dict(prior["scaler"])
        if prior["device"] == device:
            generator.set_state(prior["generator"])
        else:
            generator.manual_seed(args.seed + prior["step"] + 1)
        first_step, best = prior["step"] + 1, prior["best"]
        history = prior.get("history", [])
    elif latest.exists():
        raise FileExistsError(f"{latest} already exists; use --resume or change --run-name")

    if first_step > args.steps:
        print(f"Training already completed: {latest}", flush=True)
        return

    if not history and first_step == 1:
        history.append({"step": 0, "train_loss": None,
                        "validation_loss": validate(model, examples["validation"], device, dtype, args.seed + 2)})
    model.train()
    for step in range(first_step, args.steps + 1):
        index = (step - 1) % len(examples["train"])
        graph = graph_to(examples["train"][index], device)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = 3e-4 * (0.05 + 0.95 * (1 + math.cos(math.pi * (step - 1) / args.steps)) / 2)
        with torch.autocast(device, dtype=dtype, enabled=device == "cuda"):
            loss = flow_loss(model, graph, generator)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
        scaler.step(optimizer)
        scaler.update()

        if step % args.save_every == 0 or step == args.steps:
            val = validate(model, examples["validation"], device, dtype, args.seed + 2)
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite validation loss at step {step}")
            improved = val < best
            best = min(best, val)
            history.append({"step": step, "train_loss": loss.item(), "validation_loss": val})
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "device": device, "generator": generator.get_state(),
                     "step": step, "best": best, "config": signature, "arch": args.arch,
                     "model_config": model_config, "history": history}
            if improved:
                save_atomic(state, best_path)
            save_atomic(state, latest)
            with (out / "training.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("step", "train_loss", "validation_loss"))
                writer.writeheader()
                writer.writerows(history)
            print(f"step={step:4} train={loss.item():.5f} val={val:.5f} best={best:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--dataset", choices=("pure", "hybrid"), default="pure")
    parser.add_argument("--arch", choices=("global", "local"), default="global")
    parser.add_argument("--size", choices=tuple(MODEL_SIZES), default="tiny")
    parser.add_argument("--run-name", default="small-pure")
    parser.add_argument("--train-graphs", type=int, default=128)
    parser.add_argument("--val-graphs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.train_graphs, args.val_graphs, args.steps, args.save_every, args.threads) < 1:
        parser.error("Graph counts, steps, save interval and threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
