"""Phase 3: time ONE training epoch and extrapolate the training budget.

This script exists to answer a single question before any real training starts:
*how long would the 200-epoch AMUN training schedule actually take on a GTX 1650?*

It runs **exactly one epoch**, discards the resulting weights, and prints
projected wall-clock times for 20 / 50 / 100 / 200 epochs. It never saves a
checkpoint, so it cannot accidentally become the start of a real training run.

Usage::

    # one full epoch over the training set, used for the projection
    .venv\\Scripts\\python.exe experiments/timed_epoch.py

    # tiny smoke run (<= 1000 samples, batch size 32) -- correctness only
    .venv\\Scripts\\python.exe experiments/timed_epoch.py --smoke

The projection is optimistic by construction: it excludes per-epoch evaluation
and checkpoint I/O, and the first epoch carries one-off CUDA/cuDNN warm-up cost.
Treat the printed numbers as a lower bound with roughly +10-20% overhead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.data import load_cifar10, make_loader  # noqa: E402
from medus.models import build_model, count_parameters  # noqa: E402
from medus.utils.config import PROJECT_ROOT, deep_merge, load_config  # noqa: E402
from medus.utils.device import empty_cache, get_device, memory_summary_gb  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402

PROJECTION_EPOCHS = (20, 50, 100, 200)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="data/cifar10.yaml")
    parser.add_argument("--model-config", default="model/resnet18.yaml")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny run: 1000 samples, batch size 32 (correctness check, not timing)",
    )
    parser.add_argument(
        "--smoke-size", type=int, default=1000, help="samples used by --smoke"
    )
    parser.add_argument(
        "--no-amp", action="store_true", help="disable automatic mixed precision"
    )
    return parser.parse_args()


def format_duration(seconds: float) -> str:
    """Render a duration as ``HHh MMm SSs``, omitting empty leading units."""
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def main() -> int:
    args = parse_args()
    cfg = deep_merge(load_config("base.yaml"), load_config(args.data_config))
    cfg = deep_merge(cfg, load_config(args.model_config))

    # Training throughput, not SEC evaluation: cuDNN autotuning is worth more
    # than bitwise determinism here, and nothing is saved from this run.
    seed_everything(cfg["seed"], deterministic=False)

    device = get_device(prefer=cfg["device"]["prefer"])
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    use_amp = bool(cfg["device"].get("amp", True)) and device.is_cuda and not args.no_amp
    batch_size = (
        data_cfg["batch_size"]["debug"] if args.smoke else data_cfg["batch_size"]["train"]
    )

    print("=" * 68)
    print("MED-US timed epoch" + ("  [SMOKE MODE]" if args.smoke else ""))
    print("=" * 68)
    print(f"  device                 {device.device}")
    if device.is_cuda:
        print(f"  gpu                    {device.gpu_name} ({device.total_memory_gb} GB)")
    print(f"  model                  {model_cfg['name']}")
    print(f"  batch size             {batch_size}")
    print(f"  mixed precision        {use_amp}")

    # --- data --------------------------------------------------------------
    bundle = load_cifar10(data_cfg)
    dataset = bundle.train_augmented
    if args.smoke:
        subset_size = min(args.smoke_size, len(dataset))
        dataset = torch.utils.data.Subset(dataset, list(range(subset_size)))
        print(f"  samples                {subset_size} (smoke subset)")
    else:
        print(f"  samples                {len(dataset)} (full training set)")

    loader = make_loader(dataset, batch_size, True, data_cfg, seed=cfg["seed"])
    print(f"  batches per epoch      {len(loader)}")

    # --- model -------------------------------------------------------------
    model = build_model(model_cfg, num_classes=data_cfg["num_classes"]).to(device.device)
    print(f"  parameters             {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=train_cfg["lr"],
        momentum=train_cfg["momentum"],
        weight_decay=train_cfg["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # --- one epoch ---------------------------------------------------------
    print("\n[running exactly one epoch]")
    model.train()
    running_loss = 0.0
    correct = 0
    seen = 0

    if device.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device.device, non_blocking=True)
        labels = labels.to(device.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

        if step % 100 == 0:
            print(f"    step {step:>4}/{len(loader)}  loss {loss.item():.4f}")

    if device.is_cuda:
        torch.cuda.synchronize()
    epoch_seconds = time.perf_counter() - start

    train_loss = running_loss / seen
    train_acc = correct / seen

    print(f"\n  epoch time             {format_duration(epoch_seconds)} "
          f"({epoch_seconds:.1f} s)")
    print(f"  throughput             {seen / epoch_seconds:.0f} samples/s")
    print(f"  train loss             {train_loss:.4f}")
    print(f"  train accuracy         {train_acc:.4f}")
    if device.is_cuda:
        print(f"  peak cuda memory       {memory_summary_gb()['max_allocated_gb']} GB "
              f"of {device.total_memory_gb} GB")

    # --- projection --------------------------------------------------------
    projections: dict[int, float] = {}
    if args.smoke:
        print("\n  (smoke mode: timing is not representative, no projection printed)")
    else:
        print("\n" + "-" * 68)
        print("  PROJECTED TRAINING TIME (single epoch extrapolation)")
        print("-" * 68)
        for epochs in PROJECTION_EPOCHS:
            total = epoch_seconds * epochs
            projections[epochs] = total
            print(f"    {epochs:>3} epochs           {format_duration(total)}")
        print("\n  Excludes per-epoch evaluation, checkpointing, and any other")
        print("  GPU load. Add roughly 10-20% overhead. The first epoch also")
        print("  carries one-off cuDNN warm-up, so this is a mild overestimate")
        print("  per epoch but an underestimate of total pipeline time.")

    # --- persist -----------------------------------------------------------
    report = {
        "mode": "smoke" if args.smoke else "full",
        "device": device.device,
        "gpu": device.gpu_name,
        "model": model_cfg["name"],
        "batch_size": batch_size,
        "amp": use_amp,
        "samples": seen,
        "batches": len(loader),
        "epoch_seconds": round(epoch_seconds, 2),
        "samples_per_second": round(seen / epoch_seconds, 1),
        "train_loss": round(train_loss, 4),
        "train_accuracy": round(train_acc, 4),
        "peak_cuda_memory_gb": (
            memory_summary_gb().get("max_allocated_gb") if device.is_cuda else None
        ),
        "projected_seconds": {str(k): round(v, 1) for k, v in projections.items()},
        "projected_readable": {
            str(k): format_duration(v) for k, v in projections.items()
        },
    }
    suffix = "smoke" if args.smoke else "full"
    out_path = PROJECT_ROOT / "results" / f"timed_epoch_{model_cfg['name']}_{suffix}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {out_path.relative_to(PROJECT_ROOT)}")

    del model, optimizer
    empty_cache()

    print("\n" + "=" * 68)
    print("Exactly one epoch was run. No checkpoint was saved.")
    print("STOP: confirm the training budget before starting a real run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
