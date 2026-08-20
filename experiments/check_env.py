"""Phase 2 environment check.

Verifies that the MED-US environment is correctly installed and reports the
hardware facts that constrain the rest of the project.

Run from the project root with the venv interpreter::

    .venv\\Scripts\\python.exe experiments/check_env.py

Writes ``results/environment.json`` for the dissertation's reproducibility
appendix. Exits with status 1 if a hard requirement is missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running as a plain script without installing the package first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.utils.config import PROJECT_ROOT, load_config  # noqa: E402
from medus.utils.device import describe_environment, get_device  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402


def _line(label: str, value: object) -> None:
    print(f"  {label:<24} {value}")


def main() -> int:
    print("=" * 68)
    print("MED-US environment check")
    print("=" * 68)

    failures: list[str] = []

    # --- imports -----------------------------------------------------------
    print("\n[1] Package imports")
    try:
        import numpy
        import pandas
        import sklearn
        import torch
        import torchvision
        import yaml

        _line("torch", torch.__version__)
        _line("torchvision", torchvision.__version__)
        _line("numpy", numpy.__version__)
        _line("pandas", pandas.__version__)
        _line("scikit-learn", sklearn.__version__)
        _line("PyYAML", yaml.__version__)
    except ImportError as exc:
        failures.append(f"import failed: {exc}")
        print(f"  FAILED: {exc}")
        return _finish(failures)

    # --- CUDA --------------------------------------------------------------
    print("\n[2] CUDA / device")
    device = get_device()
    _line("cuda available", device.cuda_available)
    _line("resolved device", device.device)
    if device.is_cuda:
        _line("gpu", device.gpu_name)
        _line("total memory (GB)", device.total_memory_gb)
        _line("compute capability", device.compute_capability)
        _line("torch cuda version", torch.version.cuda)

        # Real allocation + matmul: proves the driver/runtime pair actually works,
        # which `torch.cuda.is_available()` alone does not.
        probe = torch.randn(512, 512, device=device.device)
        _ = (probe @ probe).sum().item()
        torch.cuda.synchronize()
        _line("gpu matmul probe", "OK")
    else:
        # Not fatal -- the code runs on CPU -- but it makes the project infeasible.
        print("  WARNING: no CUDA device. Training and SEC evaluation will be")
        print("           unusably slow on CPU. Check the torch build:")
        print("           pip install -r requirements-torch.txt "
              "--index-url https://download.pytorch.org/whl/cu121")
        failures.append("CUDA not available")

    # --- config loading ----------------------------------------------------
    print("\n[3] Config loading")
    for name in ("base.yaml", "data/cifar10.yaml", "model/resnet18.yaml",
                 "operators/lookup.yaml", "evolution/nsga2.yaml"):
        try:
            cfg = load_config(name)
            _line(name, f"OK ({len(cfg)} top-level keys)")
        except Exception as exc:  # noqa: BLE001 - report any config problem
            failures.append(f"config {name}: {exc}")
            _line(name, f"FAILED: {exc}")

    # --- seeding -----------------------------------------------------------
    print("\n[4] Seeding")
    state = seed_everything(42, deterministic=True)
    a = torch.randn(4)
    seed_everything(42, deterministic=True)
    b = torch.randn(4)
    reproducible = torch.equal(a, b)
    _line("seed", state.seed)
    _line("deterministic", state.deterministic)
    _line("reproducible draw", "OK" if reproducible else "FAILED")
    if not reproducible:
        failures.append("seeding is not reproducible")

    # --- persist -----------------------------------------------------------
    out_path = PROJECT_ROOT / "results" / "environment.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(describe_environment(), indent=2), encoding="utf-8")
    print(f"\n  environment snapshot -> {out_path.relative_to(PROJECT_ROOT)}")

    return _finish(failures)


def _finish(failures: list[str]) -> int:
    print("\n" + "=" * 68)
    if failures:
        print("RESULT: FAIL")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("RESULT: PASS -- environment ready for Phase 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
