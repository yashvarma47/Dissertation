"""Phase 3: build and verify the CIFAR-10 instance-level unlearning split.

Downloads CIFAR-10 if needed, creates (or reloads) the deterministic ``D_f`` /
``D_r`` partition, writes the forget indices in AMUN's CSV format, and verifies
that the split is a genuine partition.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/prepare_data.py

No training is performed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.data import (  # noqa: E402
    build_unlearning_loaders,
    get_or_create_split,
    load_cifar10,
)
from medus.utils.config import PROJECT_ROOT, deep_merge, load_config  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="data/cifar10.yaml")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="resample the split even if the index CSV already exists",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = deep_merge(load_config("base.yaml"), load_config(args.data_config))
    seed_everything(cfg["seed"], deterministic=cfg["deterministic"])

    data_cfg = cfg["data"]
    split_cfg = cfg["split"]

    print("=" * 68)
    print(f"MED-US data preparation -- {data_cfg['name']}")
    print("=" * 68)

    # --- datasets ----------------------------------------------------------
    print("\n[1] Loading CIFAR-10 (downloads on first run)")
    bundle = load_cifar10(data_cfg)
    print(f"  train set              {bundle.train_size}")
    print(f"  test set  (D_T)        {bundle.test_size}")

    # --- split -------------------------------------------------------------
    print("\n[2] Instance-level forget/retain split")
    split, created = get_or_create_split(
        dataset_size=bundle.train_size,
        forget_fraction=split_cfg["forget_fraction"],
        seed=split_cfg["split_seed"],
        path=split_cfg["index_file"],
        overwrite=args.overwrite,
    )
    print(f"  status                 {'created' if created else 'loaded from disk'}")
    print(f"  strategy               {split_cfg['strategy']} (NOT class unlearning)")
    print(f"  forget_fraction        {split.forget_fraction}")
    print(f"  split seed             {split.seed}")
    print(f"  |D_f|                  {split.n_forget}")
    print(f"  |D_r|                  {split.n_retain}")
    print(f"  |D_f| + |D_r|          {split.n_forget + split.n_retain}")
    print(f"  index file             {split_cfg['index_file']}")

    # --- verification ------------------------------------------------------
    print("\n[3] Split verification")
    split.validate()  # raises on overlap / gaps / duplicates / out-of-range
    print("  disjoint D_f and D_r   OK")
    print("  covers training set    OK")
    print("  no duplicates          OK")

    # Reproducibility: resampling with the same seed must give the same D_f.
    from medus.data.splits import create_split

    replica = create_split(bundle.train_size, split.forget_fraction, split.seed)
    identical = bool((replica.forget_indices == split.forget_indices).all())
    print(f"  reproducible resample  {'OK' if identical else 'FAILED'}")
    if not identical:
        return 1

    # --- loaders -----------------------------------------------------------
    print("\n[4] Loaders")
    loaders = build_unlearning_loaders(
        bundle, split, data_cfg, seed=cfg["seed"], batch_size_key="train"
    )
    sizes = loaders.sizes()
    print(f"  |D_f| loader           {sizes['forget']}")
    print(f"  |D_r| loader           {sizes['retain']}")
    print(f"  |D_T| loader           {sizes['test']}")
    print(f"  batch sizes            {data_cfg['batch_size']}")

    images, labels = next(iter(loaders.forget_eval))
    print(f"  D_f batch shape        {tuple(images.shape)}  labels {tuple(labels.shape)}")

    # --- persist -----------------------------------------------------------
    report = {
        "dataset": data_cfg["name"],
        "train_size": bundle.train_size,
        "test_size": bundle.test_size,
        "split": split.summary(),
        "loader_sizes": sizes,
        "batch_size": data_cfg["batch_size"],
    }
    out_path = PROJECT_ROOT / "results" / "splits" / f"{data_cfg['name']}_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {out_path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 68)
    print("RESULT: PASS -- split ready. No training performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
