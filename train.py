"""Train the packed A²-Edit experts and router and export their inference weights."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from asquareedit import FILL_MODEL, REDUX_MODEL


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all",), default="all", nargs="?", help="Run joint training (default)")
    parser.add_argument("--data", action="append", required=True, type=Path, metavar="DIRECTORY",
                        help="Paired image and mask directory. Repeat to combine data sources.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty directory for both weights")
    parser.add_argument("--fill-model", default=FILL_MODEL)
    parser.add_argument("--redux-model", default=REDUX_MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=1, help="Number of pairs per batch on each process")
    parser.add_argument("--accumulate", type=int, default=1, help="Batches per joint optimizer update")
    parser.add_argument("--steps", type=int, required=True, help="Number of joint expert and router updates")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--optimizer", choices=("adamw", "prodigy"), default="adamw")
    parser.add_argument("--lr", type=float, help="Learning rate for the packed experts")
    parser.add_argument("--router-lr", type=float, default=0.001)
    parser.add_argument("--mask-mode", choices=("fine", "rough", "box", "anneal"), default="anneal")
    parser.add_argument("--no-checkpointing", action="store_true", help="Disable transformer gradient checkpointing")
    parser.add_argument("--init-router", type=Path, help="Initialize the router from a compatible checkpoint")
    args = parser.parse_args()
    if args.size < 16 or args.size % 16:
        parser.error("--size must be a positive multiple of 16")
    if min(args.steps, args.batch_size, args.accumulate) < 1 or args.workers < 0:
        parser.error("Steps, batch size and accumulation must be positive, and workers must be nonnegative")
    if (args.lr is not None and not args.lr > 0) or not args.router_lr > 0:
        parser.error("Learning rates must be positive")
    return args


def check_cuda_workers(acc):
    """Check the device bound by Accelerate and the workers' first collective."""
    import torch
    if acc.device.type != "cuda":
        raise RuntimeError(f"CUDA training was requested, but rank {acc.process_index} is on {acc.device}. "
                           "Check the launcher configuration and ACCELERATE_USE_CPU.")
    with torch.cuda.device(acc.device):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"Rank {acc.process_index} needs BF16 support on {acc.device}")
        name = torch.cuda.get_device_name(acc.device)
        print(f"Rank {acc.process_index}/{acc.num_processes} uses {acc.device} ({name})", flush=True)
        if acc.num_processes > 1:
            ready = torch.ones((), dtype=torch.int32, device=acc.device)
            workers = acc.reduce(ready, reduction="sum").item()
            if workers != acc.num_processes:
                raise RuntimeError(f"CUDA collective reached {workers} of {acc.num_processes} workers")
            acc.print(f"CUDA communication verified across {workers} workers", flush=True)


def publish_weights(staging, output):
    try:
        staging.rename(output)
    except FileExistsError:
        # Windows cannot rename a directory over an existing empty one.
        output.rmdir()
        staging.rename(output)


def train(args):
    import torch
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin, set_seed
    from training.data import EditDataset
    from training.joint import train_joint
    from training.models import load_redux

    cpu = args.device == "cpu"
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested, but PyTorch cannot see a CUDA device")
    acc = Accelerator(cpu=cpu, mixed_precision="no" if cpu else "bf16",
                      kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=True)],
                      gradient_accumulation_plugin=GradientAccumulationPlugin(
                          num_steps=args.accumulate, sync_with_dataloader=False))
    if not cpu:
        check_cuda_workers(acc)
    set_seed(args.seed)
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a new or empty output directory for the checkpoint pair: {output}")
    dataset = EditDataset(args.data, size=args.size)
    empty = dataset.filter_empty_masks(acc.process_index, acc.num_processes)
    if empty:
        acc.print(f"Skipped {len(empty)} pair(s) with empty masks. {len(dataset)} usable pairs.", flush=True)
    dtype = torch.float32 if cpu else torch.bfloat16
    redux = load_redux(args.redux_model, dtype, acc.device)
    staging = nullcontext()
    if acc.is_main_process:
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = TemporaryDirectory(dir=output.parent, prefix="." + output.name + "-")
    with staging as directory:
        train_joint(args, acc, redux, dataset, dtype, directory)
        if acc.is_main_process:
            publish_weights(Path(directory), output)
            acc.print(f"Saved inference weights in {output}", flush=True)
        acc.wait_for_everyone()
    acc.end_training()


if __name__ == "__main__":
    train(arguments())
