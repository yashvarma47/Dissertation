"""Is there any forget-specific structure in the network at all?

Every search so far has landed on S ~ 1: damage to D_f and damage to D_r are
empirically identical. The proposed explanation is that D_f and D_r are the same
ten CIFAR-10 classes, so the network uses the same channels for both and there
is no forget-specific region to remove.

That is a testable claim about the *network*, not about the search, and it does
not need an unlearning run to answer. This measures it directly.

Method
------
For each layer group, and each Conv2d/Linear module inside it, take the
root-mean-square input activation per channel -- forward passes only, no
gradients -- and form a normalised contrast:

.. math::

    c_j = \\frac{a^{f}_j - a^{r}_j}{a^{f}_j + a^{r}_j}

``c_j`` near 0 means channel ``j`` responds the same to both sets. Large
positive values would mean genuinely forget-specific channels: the structure an
unlearning operator would need in order to be selective.

The null control, which is the point
------------------------------------
A raw contrast is meaningless on its own, because two samples of ANY data give
a non-zero contrast through sampling noise alone. So D_r is split into two
disjoint halves and the identical contrast is computed between them:

.. math::

    c^{\\text{null}}_j = \\frac{a^{r_1}_j - a^{r_2}_j}{a^{r_1}_j + a^{r_2}_j}

Both halves are retain data, so **any** structure this finds is noise by
construction. It is the yardstick:

* if the D_f-vs-D_r contrast is much wider than the null, forget-specific
  channels exist and the operators simply failed to exploit them;
* if the two look alike, D_f is statistically indistinguishable from more
  retain data, and no weight-editing operator could ever have been selective.

All three sets are sampled to the SAME size, or the comparison would be rigged:
a larger sample has less noise and would look artificially "specific".

Run::

    .venv\\Scripts\\python.exe experiments/analyse_forget_specificity.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.evaluation import SEC  # noqa: E402
from medus.operators.selection import (  # noqa: E402
    _input_activation_norms,
    _target_modules,
)
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402


def batches_from(loader, limit: int):
    """Yield batches until ``limit`` samples have been seen."""
    seen = 0
    for images, labels in loader:
        if seen >= limit:
            return
        yield images, labels
        seen += images.shape[0]


def halves(loader, limit: int):
    """Split a loader's stream into two disjoint, equally sized halves."""
    first: list[Any] = []
    second: list[Any] = []
    seen = 0
    for images, labels in loader:
        if seen < limit:
            first.append((images, labels))
        elif seen < 2 * limit:
            second.append((images, labels))
        else:
            break
        seen += images.shape[0]
    return first, second


def contrast(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """(a - b) / (a + b), per channel, guarded against dead channels."""
    total = (a + b).clamp(min=1e-12)
    return ((a - b) / total).cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="evaluation/sec_full.yaml")
    parser.add_argument(
        "--samples", type=int, default=5000,
        help="Samples per set. All three sets use this many, so the noise "
             "floor is identical across them.",
    )
    parser.add_argument("--out", default="results/analysis/forget_specificity")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["sec"]["objective_mode"] = "forget_acc"   # no reference model needed

    print("=" * 100)
    print("IS THERE ANY FORGET-SPECIFIC STRUCTURE IN THE NETWORK?")
    print("=" * 100)
    sec = SEC(cfg)
    model = sec.model
    model.eval()
    print(f"  device {sec.device}   {args.samples} samples per set")
    print("  three sets, all the same size:")
    print("    D_f            the forget set")
    print("    D_r half A     retain data")
    print("    D_r half B     different retain data  <- the null control\n")

    retain_a, retain_b = halves(sec.loaders.retain_eval, args.samples)

    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []

    for group in sec.registry.groups:
        modules = _target_modules(model, group)
        if not modules:
            continue

        forget = _input_activation_norms(
            model, modules, batches_from(sec.loaders.forget_eval, args.samples),
            sec.device,
        )
        first = _input_activation_norms(model, modules, retain_a, sec.device)
        second = _input_activation_norms(model, modules, retain_b, sec.device)

        real_all: list[float] = []
        null_all: list[float] = []

        for name, _module in modules:
            if name not in forget or name not in first or name not in second:
                continue
            a_f, a_1, a_2 = forget[name], first[name], second[name]
            a_r = (a_1 + a_2) / 2.0

            real = contrast(a_f, a_r)
            null = contrast(a_1, a_2)
            real_all.extend(real.tolist())
            null_all.extend(null.tolist())

            for channel, (r, n) in enumerate(zip(real, null)):
                rows.append({
                    "group": group.name, "module": name, "channel": channel,
                    "rms_forget": round(float(a_f[channel]), 6),
                    "rms_retain": round(float(a_r[channel]), 6),
                    "contrast_forget_vs_retain": round(float(r), 6),
                    "contrast_null_retain_vs_retain": round(float(n), 6),
                })

        if not real_all:
            continue

        real_np = np.array(real_all)
        null_np = np.array(null_all)
        # How many channels look more forget-specific than the noise floor
        # allows? The null's 99th percentile is that floor: by construction 1%
        # of pure-noise channels sit above it.
        threshold = float(np.percentile(np.abs(null_np), 99))
        beyond = int((np.abs(real_np) > threshold).sum())

        summary.append({
            "group": group.name,
            "channels": len(real_np),
            "real_sd": float(real_np.std()),
            "null_sd": float(null_np.std()),
            "ratio_sd": float(real_np.std() / max(null_np.std(), 1e-12)),
            "real_max_abs": float(np.abs(real_np).max()),
            "null_max_abs": float(np.abs(null_np).max()),
            "null_p99": threshold,
            "channels_beyond_noise": beyond,
            "pct_beyond_noise": 100.0 * beyond / len(real_np),
        })

    print("-" * 100)
    print("RESULTS PER LAYER GROUP")
    print("-" * 100)
    print(f"  {'group':<9}{'channels':>9}{'spread real':>13}{'spread null':>13}"
          f"{'ratio':>8}{'above noise':>13}")
    for s in summary:
        print(f"  {s['group']:<9}{s['channels']:>9}{s['real_sd']:>13.5f}"
              f"{s['null_sd']:>13.5f}{s['ratio_sd']:>8.2f}"
              f"{s['channels_beyond_noise']:>7} ({s['pct_beyond_noise']:.1f}%)")

    print("\n  Reading this table:")
    print("    'spread real' -- how different D_f looks from D_r, per channel")
    print("    'spread null' -- how different retain data looks from OTHER")
    print("                     retain data. This is pure noise by construction.")
    print("    'ratio'       -- real / null. Near 1.0 means D_f is")
    print("                     indistinguishable from more retain data.")
    print("    'above noise' -- channels exceeding the null's 99th percentile.")
    print("                     Pure noise would give about 1%.")

    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "channel_contrast.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    # Groups with a handful of channels cannot support this statistic and
    # will dominate any max() taken over the summary. ResNet-18's `stem` reads
    # the three RGB inputs, so "1 of 3 channels above the noise floor" reads as
    # 33% and looks alarming while meaning nothing. Excluded from the verdict
    # and reported separately.
    MIN_CHANNELS = 32
    large = [s for s in summary if s["channels"] >= MIN_CHANNELS]
    small = [s for s in summary if s["channels"] < MIN_CHANNELS]
    if small:
        print("  excluded from the verdict, too few channels to be meaningful: "
              + ", ".join(f"{s['group']} ({s['channels']})" for s in small))
    ratios = [s["ratio_sd"] for s in large]
    pct = [s["pct_beyond_noise"] for s in large]
    total_channels = sum(s["channels"] for s in large)
    total_beyond = sum(s["channels_beyond_noise"] for s in large)
    overall_pct = 100.0 * total_beyond / max(total_channels, 1)
    worst = max(large, key=lambda s: s["ratio_sd"])
    print(f"  ratio of real to null spread: median {statistics.median(ratios):.2f},"
          f" max {max(ratios):.2f} (in {worst['group']})")
    print(f"  channels above the noise floor: median {statistics.median(pct):.1f}%")
    print(f"  overall: {total_beyond} of {total_channels} channels = {overall_pct:.2f}%"
          f"   (pure noise would give ~1.00%)")
    print()
    if max(ratios) < 1.5 and overall_pct <= 1.5:
        print("  NO forget-specific structure found.")
        print("  D_f is statistically indistinguishable from more retain data at")
        print("  every layer group. There is no subset of channels that responds")
        print("  to the forget set and not to the retain set, so no weight-editing")
        print("  operator could target one without hitting the other.")
        print("  This explains S ~ 1 directly: it is a property of the DATA and the")
        print("  trained network, not a shortcoming of the operators or the search.")
    elif max(ratios) < 3.0:
        print("  WEAK forget-specific structure.")
        print("  Slightly more separation than noise, but not enough for an")
        print("  operator to exploit reliably.")
    else:
        print("  REAL forget-specific structure EXISTS.")
        print("  Some channels respond distinctly to D_f. The operators failed to")
        print("  exploit it, which makes S ~ 1 a targeting failure rather than an")
        print("  impossibility -- and worth another attempt.")
    print(f"\n  wrote {(out / 'channel_contrast.csv').relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
