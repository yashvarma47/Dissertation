"""Phase 3: construct the models and verify their forward passes and layer groups.

Builds ResNet-18 and VGG19 for CIFAR-10, runs a forward pass on both CPU and
CUDA, validates each model's layer-group registry against its config, and
round-trips a checkpoint.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/check_models.py

No training is performed; VGG19 is constructed only, never trained.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.models import (  # noqa: E402
    CheckpointMetadata,
    build_model,
    build_registry,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from medus.utils.config import PROJECT_ROOT, load_config  # noqa: E402
from medus.utils.device import empty_cache, get_device, memory_summary_gb  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402

MODEL_CONFIGS = {
    "resnet18": "model/resnet18.yaml",
    "vgg19": "model/vgg19.yaml",
}


def main() -> int:
    seed_everything(42, deterministic=True)
    device = get_device()
    data_cfg = load_config("data/cifar10.yaml")["data"]
    num_classes = data_cfg["num_classes"]
    eval_bs = data_cfg["batch_size"]["eval"]

    print("=" * 68)
    print("MED-US model check (CIFAR-10, no training)")
    print("=" * 68)
    print(f"  device                 {device.device}")
    if device.is_cuda:
        print(f"  gpu                    {device.gpu_name} ({device.total_memory_gb} GB)")

    report: dict[str, object] = {"device": device.device, "models": {}}
    failures: list[str] = []

    for short_name, config_name in MODEL_CONFIGS.items():
        model_cfg = load_config(config_name)["model"]
        print(f"\n--- {short_name} ({model_cfg['name']}) " + "-" * (40 - len(short_name)))

        model = build_model(model_cfg, num_classes=num_classes)
        n_params = count_parameters(model)
        print(f"  parameters             {n_params:,}")

        # --- layer-group registry -----------------------------------------
        try:
            registry = build_registry(model, model_cfg)
            print(f"  layer groups (L)       {len(registry)}")
            for group in registry:
                print(
                    f"    [{group.index}] {group.name:<18} "
                    f"{group.n_parameters:>3} parameter tensors"
                )
        except (KeyError, ValueError) as exc:
            failures.append(f"{short_name} layer groups: {exc}")
            print(f"  layer groups           FAILED: {exc}")
            continue

        # --- forward pass, CPU --------------------------------------------
        model.eval()
        dummy = torch.randn(4, 3, data_cfg["image_size"], data_cfg["image_size"])
        with torch.no_grad():
            cpu_out = model(dummy)
        print(f"  forward (cpu)          {tuple(dummy.shape)} -> {tuple(cpu_out.shape)}")
        if cpu_out.shape != (4, num_classes):
            failures.append(f"{short_name}: unexpected CPU output shape {cpu_out.shape}")

        # --- forward pass, CUDA, at the configured eval batch size ---------
        gpu_shape = None
        if device.is_cuda:
            model.to(device.device)
            batch = torch.randn(
                eval_bs, 3, data_cfg["image_size"], data_cfg["image_size"],
                device=device.device,
            )
            with torch.no_grad():
                gpu_out = model(batch)
            torch.cuda.synchronize()
            gpu_shape = tuple(gpu_out.shape)
            print(f"  forward (cuda, bs={eval_bs:<3}) {tuple(batch.shape)} -> {gpu_shape}")
            print(f"  cuda memory            {memory_summary_gb()}")
            if gpu_out.shape != (eval_bs, num_classes):
                failures.append(f"{short_name}: unexpected CUDA output shape {gpu_shape}")
            model.cpu()
            del batch, gpu_out
            empty_cache()

        # --- freeze/unfreeze primitive ------------------------------------
        registry.freeze_all()
        frozen = count_parameters(model, trainable_only=True)
        registry.set_trainable([True] * len(registry))
        unfrozen = count_parameters(model, trainable_only=True)
        print(f"  freeze all -> trainable {frozen:,}")
        print(f"  unfreeze   -> trainable {unfrozen:,}")
        if frozen != 0 or unfrozen != n_params:
            failures.append(f"{short_name}: freeze/unfreeze did not round-trip")

        report["models"][short_name] = {  # type: ignore[index]
            "architecture": model_cfg["name"],
            "parameters": n_params,
            "layer_groups": registry.summary(),
            "output_shape_cpu": list(cpu_out.shape),
            "output_shape_cuda": list(gpu_shape) if gpu_shape else None,
        }

    # --- checkpoint round-trip --------------------------------------------
    print("\n--- checkpoint save/load " + "-" * 43)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    original = build_model(model_cfg, num_classes=num_classes)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "roundtrip.pt"
        save_checkpoint(
            path,
            original,
            CheckpointMetadata(
                model_name="resnet18",
                dataset="cifar10",
                seed=42,
                epoch=0,
                notes="Phase 3 checkpoint round-trip test (untrained weights)",
            ),
        )
        restored = build_model(model_cfg, num_classes=num_classes)
        metadata = load_checkpoint(path, restored)

    identical = all(
        torch.equal(a, b)
        for a, b in zip(original.state_dict().values(), restored.state_dict().values())
    )
    print(f"  weights identical      {'OK' if identical else 'FAILED'}")
    print(f"  metadata               {metadata['model_name']}/{metadata['dataset']} "
          f"seed={metadata['seed']} torch={metadata['torch_version']}")
    if not identical:
        failures.append("checkpoint round-trip changed the weights")

    out_path = PROJECT_ROOT / "results" / "model_check.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {out_path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 68)
    if failures:
        print("RESULT: FAIL")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("RESULT: PASS -- models ready. No training performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
