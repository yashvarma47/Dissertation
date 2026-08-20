"""Phase 5 demonstration: encode and decode chromosomes against the real model.

Prints the search-space bounds derived from the live layer-group registry, then
decodes three chromosomes: the identity (no-op), a hand-written single-action
strategy, and a random one. No model is modified and no GPU work is done -- this
shows only the genome-to-plan mapping.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/demo_chromosome.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome, ChromosomeBounds, decode  # noqa: E402
from medus.models import build_model, build_registry  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402


def main() -> int:
    seed_everything(42, deterministic=True)

    model_cfg = load_config("model/resnet18.yaml")["model"]
    data_cfg = load_config("data/cifar10.yaml")["data"]
    registry = build_registry(
        build_model(model_cfg, num_classes=data_cfg["num_classes"]), model_cfg
    )
    bounds = ChromosomeBounds.from_registry(n_groups=len(registry))

    print("=" * 68)
    print("MED-US chromosome demonstration")
    print("=" * 68)
    print(f"  model                  {model_cfg['name']}")
    print(f"  layer groups (L)       {len(registry)}  {registry.names}")
    print(f"  gradient operators     {bounds.n_gradient_operators} (implemented) "
          f"lookup ids {list(bounds.gradient_operator_ids)}")
    print(f"  smoothing operators    {bounds.n_smoothing_operators} (implemented) "
          f"lookup ids {list(bounds.smoothing_operator_ids)}")
    print(f"  intensity levels       0..{bounds.max_level}")
    print(f"  genome length          {bounds.n_genes} (5 x L)")
    print(f"  search space           {bounds.search_space_size():,} genomes")

    examples: list[tuple[str, Chromosome]] = []

    examples.append(("identity (no-op)", Chromosome.identity(bounds)))

    # GA at MEDIUM on layer4 only -- the classic "unlearn in the deepest block".
    hand_written = Chromosome.identity(bounds)
    hand_written.b[4] = 1
    hand_written.g[4] = 0      # GA
    hand_written.d_g[4] = 3    # MEDIUM
    examples.append(("hand-written: GA[MEDIUM] on layer4", hand_written))

    # Dual-channel: both the gradient and smoothing genes fire on one group,
    # demonstrating the fixed gradient-then-smoothing order.
    dual = Chromosome.identity(bounds)
    dual.b[4] = 1
    dual.g[4] = 0      # GA
    dual.d_g[4] = 2    # LOW
    dual.s[4] = 0      # WNOISE (lookup id 4)
    dual.d_s[4] = 4    # HIGH
    dual.b[5] = 1
    dual.d_s[5] = 2    # smoothing only on fc
    examples.append(("dual-channel: GA + WNOISE on layer4, WNOISE on fc", dual))

    examples.append(
        ("random (p_active=0.5)", Chromosome.random(bounds, np.random.default_rng(0)))
    )

    report = []
    for title, chromosome in examples:
        print("\n" + "-" * 68)
        print(f"  {title}")
        print("-" * 68)
        print(f"    b     {chromosome.b.tolist()}")
        print(f"    g     {chromosome.g.tolist()}")
        print(f"    s     {chromosome.s.tolist()}")
        print(f"    d_g   {chromosome.d_g.tolist()}")
        print(f"    d_s   {chromosome.d_s.tolist()}")

        strategy = decode(chromosome, registry.names)
        print()
        for line in strategy.describe().splitlines():
            print(f"    {line}")
        print(f"\n    cache key            {strategy.canonical_key()}")
        print(f"    estimated epochs     {strategy.estimated_epochs():g}")

        report.append({"title": title, **strategy.to_dict()})

    out_path = PROJECT_ROOT / "results" / "chromosome_demo.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {out_path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 68)
    print("Decoding only -- no model was modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
