"""Is selective forgetting achievable with the current operator library?

Three pilots have circled this question without naming it. The Phase 7 pilot
found ``corr(obj1, obj2) = -0.9992``; the Stage 4 pilot flipped that to
``+0.9966``; the capped ``loss_kl`` pilot found ``corr(f2, f3) = +0.9999``. Each
is the same underlying observation from a different angle: **damage to D_f and
damage to everything else move together.**

That is a claim about the OPERATORS, not about the objectives -- and it decides
whether a large NSGA-II run (with or without LoRA) can find anything. If no
strategy can raise forget loss without paying proportionally in retain loss,
then no search will discover one, because it does not exist.

This measures it directly, over every evaluation already banked. No GPU, no new
SEC calls: the numbers were all written when the measurements were made.

Selectivity ratio
-----------------
For a candidate model M against the original M_o::

    S = (L_f(M) - L_f(M_o)) / (L_r(M) - L_r(M_o))

i.e. how much forget-set loss was bought per unit of retain-set loss paid.

    S ~ 1     damage is indiscriminate -- no selectivity
    S > 1     the strategy hurts D_f more than D_r  <- what unlearning needs
    S < 1     worse than indiscriminate

The retrained reference is the benchmark: it has L_f = 0.1873 against the
original's 0.0009, while its retain loss stays at ~0.001. Its selectivity is
therefore enormous -- that is precisely what "never saw the data" buys, and what
an unlearning operator is trying to approximate after the fact.

Run::

    .venv\\Scripts\\python.exe experiments/analyse_selectivity.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.utils.config import PROJECT_ROOT  # noqa: E402

#: Measured on the SEC's debug subsets for the untouched original model.
ORIGINAL_FORGET_LOSS = 0.000857
ORIGINAL_RETAIN_LOSS = 0.001000
#: The retrained reference, for comparison.
REFERENCE_FORGET_LOSS = 0.1873
REFERENCE_RETAIN_LOSS = 0.0012

#: Above this, an objective value is a numerical explosion rather than a result.
EXPLODED = 1.0e6
#: Ignore candidates that barely moved: a tiny denominator makes the ratio
#: meaningless (dividing noise by noise), not impressive.
MIN_RETAIN_DAMAGE = 0.01


def load_rows() -> list[dict[str, Any]]:
    """Every banked evaluation that recorded both losses.

    Only the loss_kl pilots record f1 = -L_f and f2 = L_r directly. The earlier
    accuracy-based pilots stored accuracies as objectives, so their losses are
    not recoverable from the objective columns -- they are reported separately
    below rather than silently mixed in.
    """
    rows: list[dict[str, Any]] = []
    base = PROJECT_ROOT / "results" / "nsga2"

    for run_dir in sorted(base.iterdir()):
        history = run_dir / "evaluation_history.csv"
        if not history.is_file():
            continue
        summary = run_dir / "pilot_summary.json"
        mode = "unknown"
        if summary.is_file():
            try:
                mode = (json.loads(summary.read_text(encoding="utf-8"))
                        .get("config", {}).get("objective_mode", "forget_acc"))
            except Exception:
                pass

        with history.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                row["_run"] = run_dir.name
                row["_mode"] = mode
                rows.append(row)
    return rows


def main() -> int:
    rows = load_rows()
    by_mode: Counter[str] = Counter(r["_mode"] for r in rows)

    print("=" * 100)
    print("SELECTIVITY ANALYSIS -- can the operator library forget D_f without")
    print("                       damaging everything else?")
    print("=" * 100)
    print(f"  banked evaluations : {len(rows)}")
    for mode, n in by_mode.most_common():
        print(f"      {mode:<20} {n}")
    print()
    print("  Only loss_kl runs record f1 = -L_f and f2 = L_r, so only those can")
    print("  give a selectivity ratio. Accuracy-mode runs are excluded rather")
    print("  than converted -- their losses were never stored.")

    usable = [
        r for r in rows
        if r["_mode"] == "loss_kl" and r["status"] == "ok"
    ]

    records = []
    for r in usable:
        f1 = float(r["obj1_forget_acc"])
        f2 = float(r["obj2_utility_loss"])
        if abs(f1) >= EXPLODED or abs(f2) >= EXPLODED:
            continue
        forget_loss = -f1                 # f1 = -L_f
        retain_loss = f2                  # f2 =  L_r

        forget_gain = forget_loss - ORIGINAL_FORGET_LOSS
        retain_cost = retain_loss - ORIGINAL_RETAIN_LOSS
        if retain_cost < MIN_RETAIN_DAMAGE:
            continue
        records.append({
            "ratio": forget_gain / retain_cost,
            "forget_loss": forget_loss,
            "retain_loss": retain_loss,
            "forget_gain": forget_gain,
            "retain_cost": retain_cost,
            "f3": float(r["obj3_privacy_leakage"]),
            "operators": r["operators"],
            "n_actions": int(r["n_actions"]),
            "groups": r.get("active_groups", ""),
            "run": r["_run"],
        })

    print(f"\n  usable for the ratio: {len(records)}"
          f"  (excluded: exploded, and retain damage < {MIN_RETAIN_DAMAGE})")

    if not records:
        print("\n  Not enough data. Run a loss_kl pilot first.")
        return 1

    ratios = [x["ratio"] for x in records]
    print("\n" + "-" * 100)
    print("SELECTIVITY RATIO  S = (L_f gained) / (L_r paid)")
    print("-" * 100)
    print(f"  best     {max(ratios):8.3f}")
    print(f"  median   {statistics.median(ratios):8.3f}")
    print(f"  mean     {statistics.mean(ratios):8.3f}")
    print(f"  worst    {min(ratios):8.3f}")
    print()
    for threshold in (1.0, 1.5, 2.0, 3.0, 5.0):
        n = sum(1 for x in ratios if x >= threshold)
        print(f"  S >= {threshold:<4} : {n:>4} of {len(ratios)}  ({100*n/len(ratios):5.1f}%)")

    reference_ratio = (
        (REFERENCE_FORGET_LOSS - ORIGINAL_FORGET_LOSS)
        / max(REFERENCE_RETAIN_LOSS - ORIGINAL_RETAIN_LOSS, 1e-9)
    )
    print(f"\n  For scale, the RETRAINED REFERENCE achieves S ~ {reference_ratio:.0f}")
    print("  (it gains the full forget loss while paying essentially no retain cost).")

    print("\n" + "-" * 100)
    print("TOP 10 MOST SELECTIVE STRATEGIES")
    print("-" * 100)
    print(f"  {'S':>6}  {'L_f':>8} {'L_r':>8} {'f3=KL':>8}  {'n':>2}  operators")
    for x in sorted(records, key=lambda d: -d["ratio"])[:10]:
        print(f"  {x['ratio']:>6.3f}  {x['forget_loss']:>8.4f} {x['retain_loss']:>8.4f} "
              f"{x['f3']:>8.4f}  {x['n_actions']:>2}  {x['operators'][:56]}")

    print("\n" + "-" * 100)
    print("WHICH OPERATORS APPEAR IN SELECTIVE STRATEGIES?")
    print("-" * 100)
    top = sorted(records, key=lambda d: -d["ratio"])[: max(len(records) // 4, 5)]
    bottom = sorted(records, key=lambda d: d["ratio"])[: max(len(records) // 4, 5)]

    def freq(bucket):
        c: Counter[str] = Counter()
        for x in bucket:
            for name in set(x["operators"].split("|")):
                if name and name != "(none)":
                    c[name] += 1
        return c

    top_f, bottom_f = freq(top), freq(bottom)
    names = sorted(set(top_f) | set(bottom_f))
    print(f"  comparing the top {len(top)} vs bottom {len(bottom)} by selectivity\n")
    print(f"  {'operator':<16}{'top':>6}{'bottom':>8}{'lift':>8}")
    for name in sorted(names, key=lambda n: -(top_f[n] / max(bottom_f[n], 1))):
        lift = top_f[name] / max(bottom_f[name], 1)
        print(f"  {name:<16}{top_f[name]:>6}{bottom_f[name]:>8}{lift:>8.2f}")

    print("\n" + "-" * 100)
    print("ACTION COUNT vs SELECTIVITY")
    print("-" * 100)
    by_n: dict[int, list[float]] = {}
    for x in records:
        by_n.setdefault(x["n_actions"], []).append(x["ratio"])
    for n in sorted(by_n):
        v = by_n[n]
        print(f"  {n:>2} actions : {len(v):>3} strategies, median S {statistics.median(v):6.3f},"
              f" best {max(v):6.3f}")

    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    best = max(ratios)
    if best < 1.2:
        print("  CEILING ~1: the library damages D_f and D_r indiscriminately.")
        print("  No search will find selective forgetting, because none exists")
        print("  in this operator set. This is a finding, not a tuning problem.")
    elif best < 3.0:
        print(f"  MILD selectivity exists (best S = {best:.2f}) but is modest.")
        print("  A larger search could concentrate on it, though the ceiling")
        print("  limits how good the final front can be.")
    else:
        print(f"  REAL selectivity exists (best S = {best:.2f}).")
        print("  Strategies that forget disproportionately DO exist and are rare,")
        print("  which is exactly the case where a large search pays off.")

    out = PROJECT_ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "selectivity.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda d: -d["ratio"]))
    print(f"\n  wrote results/analysis/selectivity.csv ({len(records)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
