"""Selector ablation: does how you choose connections change selectivity?

Three MicroGA runs, identical in every respect except the rule that decides
WHICH connections an operator edits:

``random``         the null model -- ignores the data entirely
``magnitude``      weight size only -- the classical pruning criterion, data-free
``instance_damp``  per-instance forget directions with retain-anchor protection

Same operators, objectives, population, generations, seed and subsets in all
three arms, so any difference in S is attributable to the selector and nothing
else.

The number that decides it is S measured at FULL fidelity, not at the search's
own subset size. Small-sample S has now misled this project three times --
7.075 collapsed to 1.299, 1.462 collapsed to 1.008 -- so the search numbers are
reported alongside only to show the size of that gap, never as the result.

Run::

    .venv\\Scripts\\python.exe experiments/compare_selectors.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.utils.config import PROJECT_ROOT  # noqa: E402

#: Measured on the untouched original over the debug subsets.
ORIGINAL_FORGET_LOSS = 0.000857
ORIGINAL_RETAIN_LOSS = 0.001000
#: Below this the model barely moved and S is noise over noise.
MIN_RETAIN_DAMAGE = 0.005

ARMS = [
    ("random", "A", "chosen at random (null model)"),
    ("magnitude", "B", "weight size only (data-free)"),
    ("instance_damp", "C", "per-instance forget directions + anchor protection"),
]

#: Everything measured so far, for context.
PRIOR = [
    ("gradient library, NSGA-II 50 x 100", 5050, 1.047, 1.002),
    ("gradient-free, global forget contrast", 510, 1.016, 0.487),
    ("gentle single operators", 12, 1.023, 1.006),
]
REFERENCE_S = 932.0


def selectivity(forget_loss: float, retain_loss: float) -> float | None:
    gain = forget_loss - ORIGINAL_FORGET_LOSS
    cost = retain_loss - ORIGINAL_RETAIN_LOSS
    return gain / cost if cost >= MIN_RETAIN_DAMAGE else None


def read(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def arm_result(rule: str) -> dict[str, Any] | None:
    full = read(
        PROJECT_ROOT / "results" / "nsga2"
        / f"microga_sel_{rule}_fullfidelity" / "front_full_fidelity.csv"
    )
    if not full:
        return None

    values, rows = [], []
    for r in full:
        forget_loss = -float(r["obj1_full"])
        retain_loss = float(r["obj2_full"])
        s = selectivity(forget_loss, retain_loss)
        if s is not None:
            values.append(s)
        rows.append({
            "S": s, "forget_loss": forget_loss, "retain_loss": retain_loss,
            "kl": float(r["obj3_full"]), "operators": r["operators"],
            "n_actions": r["n_actions"],
        })

    summary_path = (
        PROJECT_ROOT / "results" / "nsga2" / f"microga_sel_{rule}" / "pilot_summary.json"
    )
    wall = evaluated = None
    if summary_path.is_file():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            wall = data.get("wall_clock_minutes") or data.get("wall_clock")
            evaluated = data.get("evaluated")
        except Exception:
            pass

    return {
        "rule": rule,
        "rows": rows,
        "n_moving": len(values),
        "best": max(values) if values else None,
        "median": statistics.median(values) if values else None,
        "mean": statistics.mean(values) if values else None,
        "above_one": sum(1 for v in values if v > 1.0),
        "wall": wall,
        "evaluated": evaluated,
    }


def main() -> int:
    print("=" * 100)
    print("SELECTOR ABLATION -- does choosing connections differently change S?")
    print("=" * 100)
    print("  S = (forget loss gained) / (retain loss paid), at FULL fidelity")
    print("      S = 1  damage is indiscriminate")
    print("      S > 1  the forget set is hurt more  <- what unlearning needs\n")

    results = []
    for rule, tag, description in ARMS:
        result = arm_result(rule)
        if result is None:
            print(f"  {tag}. {rule:<15} not finished yet")
            continue
        result["tag"], result["description"] = tag, description
        results.append(result)

    if not results:
        print("  No arm has completed. Run the ablation first.")
        return 1

    print("-" * 100)
    print(f"  {'arm':<4}{'selector':<16}{'best S':>9}{'median S':>10}"
          f"{'mean S':>9}{'S>1':>6}{'n':>4}  how connections are chosen")
    print("-" * 100)
    for r in results:
        print(f"  {r['tag']:<4}{r['rule']:<16}"
              f"{r['best']:>9.3f}{r['median']:>10.3f}{r['mean']:>9.3f}"
              f"{r['above_one']:>4}/{r['n_moving']:<3}"
              f"  {r['description']}")

    best_arm = max(results, key=lambda r: r["best"])
    controls = [r for r in results if r["rule"] != "instance_damp"]
    instance = next((r for r in results if r["rule"] == "instance_damp"), None)

    print("\n" + "-" * 100)
    print("EVERY STRATEGY ON EACH FRONT")
    print("-" * 100)
    for r in results:
        print(f"\n  {r['tag']}. {r['rule']}")
        print(f"    {'S':>7} {'forget loss':>12} {'retain loss':>12}  strategy")
        for row in sorted(r["rows"], key=lambda d: -(d["S"] or -1)):
            s = f"{row['S']:7.3f}" if row["S"] is not None else "     --"
            print(f"    {s} {row['forget_loss']:12.4f} {row['retain_loss']:12.4f}"
                  f"  {row['operators'][:44]}")

    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    if instance and controls:
        best_control = max(controls, key=lambda r: r["best"])
        gain = instance["best"] - best_control["best"]
        print(f"  Instance-DAMP best S     {instance['best']:.3f}")
        print(f"  Best control best S      {best_control['best']:.3f}"
              f"  ({best_control['rule']})")
        print(f"  Difference               {gain:+.3f}")
        print()
        if instance["best"] > 1.2 and gain > 0.15:
            print("  THE SELECTOR WORKS. Instance-DAMP breaks the S ~ 1 ceiling and")
            print("  beats both data-free controls. Forget-specific structure exists")
            print("  and per-instance contrast finds it where a global mean could not.")
        elif gain > 0.05:
            print("  MARGINAL. Instance-DAMP is ahead of the controls but still near")
            print("  the S ~ 1 ceiling. The direction is right; the effect is too")
            print("  small to call selective forgetting achieved.")
        else:
            print("  NO IMPROVEMENT. Instance-DAMP performs like the data-free")
            print("  controls. Choosing connections per instance, with anchor")
            print("  protection, does not overcome the ceiling -- which makes the")
            print("  ceiling a property of the problem rather than of the selector.")
    print(f"\n  For scale, retraining without D_f achieves S ~ {REFERENCE_S:.0f}.")

    print("\n" + "-" * 100)
    print("IN CONTEXT -- everything measured so far, all at full fidelity")
    print("-" * 100)
    print(f"  {'method':<44}{'strategies':>11}{'best S':>9}{'median S':>10}")
    for name, n, best, median in PRIOR:
        print(f"  {name:<44}{n:>11}{best:>9.3f}{median:>10.3f}")
    for r in results:
        label = f"gradient-free, selector = {r['rule']}"
        print(f"  {label:<44}{'510':>11}{r['best']:>9.3f}{r['median']:>10.3f}")
    print(f"  {'retraining without D_f (gold standard)':<44}{'—':>11}"
          f"{REFERENCE_S:>9.0f}{'—':>10}")

    out = PROJECT_ROOT / "results" / "analysis" / "selector_ablation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "rows"} for r in results], indent=2
    ), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
