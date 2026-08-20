"""Train the original (pre-unlearning) model.

This produces the fixed starting point ``M_original`` for every SEC evaluation:
ResNet-18 trained on the **full** CIFAR-10 training set, following the AMUN
protocol (200 epochs, SGD, lr 0.1, x0.1 every 40 epochs).

Note this is *not* a retrained reference model -- it is trained on all 50 000
samples, including ``D_f``. The retrained-on-``D_r``-only reference is a
separate, later, Chapter 5 artefact and is deliberately not produced here.

Usage::

    .venv\\Scripts\\python.exe experiments/train_original.py
    .venv\\Scripts\\python.exe experiments/train_original.py --resume

Checkpoints (``results/checkpoints/``):

``*_latest.pt``  written after every epoch; the resume point
``*_best.pt``    best test accuracy so far
``*_final.pt``   written once training completes

Per-epoch metrics are appended to ``results/<run_name>_log.csv``.

Precision is fp32. AMP stays disabled: on the GTX 1650 fp16 was ~3x slower and
produced NaN activations in layer4 (see docs/environment.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.data import load_cifar10, make_loader  # noqa: E402
from medus.models import (  # noqa: E402
    CheckpointMetadata,
    build_model,
    count_parameters,
    save_checkpoint,
)
from medus.utils.config import PROJECT_ROOT, deep_merge, load_config, resolve_path  # noqa: E402
from medus.utils.device import describe_environment, get_device, memory_summary_gb  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402

#: Epochs at which an extended summary block is printed.
SUMMARY_EPOCHS = (5, 20, 50, 100, 200)

CSV_COLUMNS = [
    "epoch",
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "lr",
    "epoch_time",
    "total_elapsed_time",
]


class TrainingAborted(RuntimeError):
    """Raised when training must stop: non-finite loss or CUDA OOM."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="data/cifar10.yaml")
    parser.add_argument("--model-config", default="model/resnet18.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    parser.add_argument(
        "--resume", action="store_true", help="resume from the latest checkpoint"
    )
    return parser.parse_args()


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, criterion: nn.Module, device: str
) -> tuple[float, float]:
    """Return ``(loss, accuracy)`` over ``loader``. Forward passes only."""
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
) -> tuple[float, float]:
    """One fp32 training epoch. Raises ``TrainingAborted`` on a non-finite loss."""
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)

        if not torch.isfinite(loss):
            raise TrainingAborted(
                f"non-finite loss ({loss.item()}) at epoch {epoch}, step {step}. "
                f"Training stopped; the latest checkpoint on disk is from the "
                f"previous epoch and is unaffected."
            )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

    return total_loss / seen, correct / seen


def append_csv_row(path: Path, row: dict[str, object]) -> None:
    """Append one epoch's metrics, writing the header if the file is new."""
    is_new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def print_summary(
    epoch: int, total_epochs: int, history: list[dict], elapsed: float
) -> None:
    """Extended progress block printed at the milestone epochs."""
    best = max(history, key=lambda r: r["test_acc"])
    remaining = (elapsed / epoch) * (total_epochs - epoch)
    print("\n" + "=" * 68)
    print(f"  SUMMARY AT EPOCH {epoch}/{total_epochs}")
    print("=" * 68)
    print(f"    train loss / acc     {history[-1]['train_loss']:.4f} / "
          f"{history[-1]['train_acc']:.4f}")
    print(f"    test  loss / acc     {history[-1]['test_loss']:.4f} / "
          f"{history[-1]['test_acc']:.4f}")
    print(f"    best test acc        {best['test_acc']:.4f} (epoch {best['epoch']})")
    print(f"    learning rate        {history[-1]['lr']:.5f}")
    print(f"    elapsed              {format_duration(elapsed)}")
    print(f"    est. remaining       {format_duration(remaining)}")
    if torch.cuda.is_available():
        print(f"    peak cuda memory     {memory_summary_gb()['max_allocated_gb']} GB")
    print("=" * 68 + "\n")


def main() -> int:
    args = parse_args()
    cfg = deep_merge(load_config("base.yaml"), load_config(args.data_config))
    cfg = deep_merge(cfg, load_config(args.model_config))

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    total_epochs = args.epochs or train_cfg["epochs"]

    # Throughput matters more than bitwise determinism for this one-off run: the
    # resulting checkpoint is fixed on disk, and everything downstream (the SEC)
    # runs with deterministic=True. Seeds are still set and recorded.
    seed_everything(cfg["seed"], deterministic=False)

    device_info = get_device(prefer=cfg["device"]["prefer"], index=cfg["device"]["index"])
    device = device_info.device

    use_amp = bool(cfg["device"].get("amp", False))
    if use_amp:
        print("ERROR: amp is enabled in the config. fp16 is unstable on this GPU "
              "(NaN in layer4) and slower than fp32. Set device.amp: false.")
        return 1

    run_name = f"{data_cfg['name']}_{model_cfg['name']}_seed{cfg['seed']}"
    checkpoint_dir = resolve_path(cfg["paths"]["checkpoints"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / f"{run_name}_latest.pt"
    best_path = checkpoint_dir / f"{run_name}_best.pt"
    final_path = checkpoint_dir / f"{run_name}_final.pt"
    csv_path = PROJECT_ROOT / "results" / f"{run_name}_log.csv"

    print("=" * 68)
    print("MED-US original-model training")
    print("=" * 68)
    print(f"  run name               {run_name}")
    print(f"  dataset                {data_cfg['name']} (full training set, incl. D_f)")
    print(f"  model                  {model_cfg['name']}")
    print(f"  epochs                 {total_epochs}")
    print(f"  device                 {device}"
          + (f"  ({device_info.gpu_name})" if device_info.is_cuda else ""))
    print(f"  precision              fp32 (amp disabled)")
    print(f"  train / eval batch     {data_cfg['batch_size']['train']} / "
          f"{data_cfg['batch_size']['eval']}")
    print(f"  optimizer              SGD lr={train_cfg['lr']} "
          f"momentum={train_cfg['momentum']} wd={train_cfg['weight_decay']}")
    print(f"  scheduler              step x{train_cfg['lr_gamma']} every "
          f"{train_cfg['lr_step_size']} epochs")

    # --- data --------------------------------------------------------------
    bundle = load_cifar10(data_cfg)
    train_loader = make_loader(
        bundle.train_augmented,
        data_cfg["batch_size"]["train"],
        True,
        data_cfg,
        seed=cfg["seed"],
    )
    test_loader = make_loader(
        bundle.test, data_cfg["batch_size"]["eval"], False, data_cfg, seed=cfg["seed"]
    )
    print(f"  train samples          {bundle.train_size} ({len(train_loader)} batches)")
    print(f"  test samples           {bundle.test_size} ({len(test_loader)} batches)")

    # --- model, optimiser, schedule ---------------------------------------
    model = build_model(model_cfg, num_classes=data_cfg["num_classes"]).to(device)
    print(f"  parameters             {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=train_cfg["lr"],
        momentum=train_cfg["momentum"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=train_cfg["lr_step_size"], gamma=train_cfg["lr_gamma"]
    )

    # --- resume ------------------------------------------------------------
    start_epoch = 1
    best_acc = 0.0
    history: list[dict] = []

    if args.resume and latest_path.is_file():
        payload = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        metadata = payload.get("metadata", {})
        start_epoch = int(metadata.get("epoch", 0)) + 1
        best_acc = float(metadata.get("metrics", {}).get("best_test_acc", 0.0))
        print(f"\n  RESUMED from {latest_path.name} at epoch {start_epoch} "
              f"(best test acc so far {best_acc:.4f})")
        if csv_path.is_file():
            import pandas as pd

            history = pd.read_csv(csv_path).to_dict("records")
    elif args.resume:
        print(f"\n  --resume given but {latest_path.name} does not exist; "
              f"starting from epoch 1")

    if start_epoch > total_epochs:
        print(f"\n  Nothing to do: checkpoint is already at epoch {start_epoch - 1} "
              f"of {total_epochs}.")
        return 0

    (PROJECT_ROOT / "results" / f"{run_name}_environment.json").write_text(
        json.dumps(describe_environment(), indent=2), encoding="utf-8"
    )

    # --- training loop -----------------------------------------------------
    print(f"\n{'epoch':>6} {'tr_loss':>9} {'tr_acc':>8} {'te_loss':>9} "
          f"{'te_acc':>8} {'lr':>8} {'time':>9} {'elapsed':>10}")
    print("-" * 74)

    if device_info.is_cuda:
        torch.cuda.reset_peak_memory_stats()

    run_start = time.perf_counter()
    previous_elapsed = float(history[-1]["total_elapsed_time"]) if history else 0.0

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            epoch_start = time.perf_counter()
            current_lr = optimizer.param_groups[0]["lr"]

            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)
            scheduler.step()

            epoch_time = time.perf_counter() - epoch_start
            total_elapsed = previous_elapsed + (time.perf_counter() - run_start)

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "test_loss": round(test_loss, 6),
                "test_acc": round(test_acc, 6),
                "lr": round(current_lr, 8),
                "epoch_time": round(epoch_time, 2),
                "total_elapsed_time": round(total_elapsed, 2),
            }
            history.append(row)
            append_csv_row(csv_path, row)

            print(f"{epoch:>6} {train_loss:>9.4f} {train_acc:>8.4f} "
                  f"{test_loss:>9.4f} {test_acc:>8.4f} {current_lr:>8.5f} "
                  f"{format_duration(epoch_time):>9} "
                  f"{format_duration(total_elapsed):>10}", flush=True)

            is_best = test_acc > best_acc
            if is_best:
                best_acc = test_acc

            metadata = CheckpointMetadata(
                model_name=model_cfg["name"],
                dataset=data_cfg["name"],
                seed=cfg["seed"],
                epoch=epoch,
                metrics={
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                    "best_test_acc": best_acc,
                },
                notes=(
                    "original model, trained on the FULL CIFAR-10 training set "
                    "(includes D_f); fp32, amp disabled"
                ),
            )

            save_checkpoint(latest_path, model, metadata, optimizer, scheduler)
            if is_best:
                save_checkpoint(best_path, model, metadata, optimizer, scheduler)

            if epoch in SUMMARY_EPOCHS:
                print_summary(epoch, total_epochs, history, total_elapsed)

    except TrainingAborted as exc:
        print("\n" + "!" * 68)
        print("TRAINING ABORTED -- non-finite loss")
        print("!" * 68)
        print(f"  {exc}")
        print(f"  latest checkpoint    {latest_path}")
        print(f"  log                  {csv_path}")
        return 1

    except torch.cuda.OutOfMemoryError as exc:
        print("\n" + "!" * 68)
        print("TRAINING ABORTED -- CUDA OUT OF MEMORY")
        print("!" * 68)
        print(f"  {exc}")
        print(f"  memory               {memory_summary_gb()}")
        print(f"  Reduce data.batch_size.train (currently "
              f"{data_cfg['batch_size']['train']}) and resume with --resume.")
        print(f"  latest checkpoint    {latest_path}")
        return 1

    except KeyboardInterrupt:
        print("\n\n  Interrupted. Resume with:")
        print("    .venv\\Scripts\\python.exe experiments/train_original.py --resume")
        print(f"  latest checkpoint    {latest_path}")
        return 130

    # --- completion --------------------------------------------------------
    final_metadata = CheckpointMetadata(
        model_name=model_cfg["name"],
        dataset=data_cfg["name"],
        seed=cfg["seed"],
        epoch=total_epochs,
        metrics={
            "final_test_acc": history[-1]["test_acc"],
            "final_train_acc": history[-1]["train_acc"],
            "best_test_acc": best_acc,
        },
        notes=(
            f"FINAL original model after {total_epochs} epochs on the full "
            f"CIFAR-10 training set; fp32, amp disabled"
        ),
    )
    save_checkpoint(final_path, model, final_metadata)

    best = max(history, key=lambda r: r["test_acc"])
    total_time = history[-1]["total_elapsed_time"]

    print("\n" + "=" * 68)
    print("TRAINING COMPLETE")
    print("=" * 68)
    print(f"  epochs                 {total_epochs}")
    print(f"  final test accuracy    {history[-1]['test_acc']:.4f}")
    print(f"  best  test accuracy    {best['test_acc']:.4f} (epoch {best['epoch']})")
    print(f"  final train accuracy   {history[-1]['train_acc']:.4f}")
    print(f"  total time             {format_duration(total_time)}")
    print(f"  latest / best / final  {latest_path.name} / {best_path.name} / "
          f"{final_path.name}")
    print(f"  log                    {csv_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
