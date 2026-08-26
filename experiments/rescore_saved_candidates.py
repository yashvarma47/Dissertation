"""Stage 1a: did the capped f1 hide good candidates that were already found?

The question is not whether the search *could* find selective strategies. It is
whether it already did, and then ranked them badly because ``f1 = -min(L_f, ln C)``
rewards reaching the ceiling.

That is answerable from saved data alone, with no GPU: every evaluated candidate
in every run recorded its objectives, and the full-fidelity checks recorded raw
losses. This re-ranks all of them under the f1 variants that need only ``L_f``,
and asks whether any candidate the old objective buried looks good under a
different one.

What this can and cannot do
---------------------------
Two of the five proposed variants need only the forget loss:

    v1  -min(L_f, ln C)      the current objective
    v2  |L_f - ln C|         a target band rather than a maximum

The other three -- KL to uniform, JS to uniform, JS to the retrained reference --
need the candidate's per-sample probability distribution over D_f, and nothing in
this project ever saved one. They are handled in stage 1b, which captures logits
once per candidate and then makes all five variants free.

A caveat the cap itself creates
-------------------------------
``obj1`` is stored *after* clipping, so for a saturated candidate the recorded
value is exactly ``-ln C`` whatever its true forget loss was. v2 cannot
distinguish a candidate sitting precisely at the target from one that blew far
past it. The full-fidelity CSVs store raw ``forget_loss`` separately and are
therefore usable for v2; the debug-scale histories are not, and are reported for
v1 only. That information loss is worth stating plainly: it is a real cost of
the cap, not a limitation of this script.

Run::

    .venv\\Scripts\\python.exe experiments/rescore_saved_candidates.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.utils.config import PROJECT_ROOT  # noqa: E402

CAP = math.log(10.0)
ORIGINAL_FORGET_LOSS = 0.000857
ORIGINAL_RETAIN_LOSS = 0.001000
MIN_RETAIN_DAMAGE = 0.005
SATURATED_RETAIN_LIMIT = 0.5
#: The retrained reference's forget loss -- the target a "band" objective aims at.
REFERENCE_FORGET_LOSS = 0.1873


def classify(forget_loss: float, retain_loss: float) -> tuple[str, float | None]:
    gain = forget_loss - ORIGINAL_FORGET_LOSS
    cost = retain_loss - ORIGINAL_RETAIN_LOSS
    s = gain / cost if cost >= MIN_RETAIN_DAMAGE else None
    if cost < MIN_RETAIN_DAMAGE:
        return "inert", s
    if retain_loss >= forget_loss:
        return "wrecked", s
    if abs(forget_loss - CAP) <= 1e-3:
        return ("saturated_useful" if retain_loss < SATURATED_RETAIN_LIMIT
                else "saturated_expensive"), s
    return "useful", s


def dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def pareto_front(points: list[tuple[float, ...]]) -> list[int]:
    return [
        i for i, p in enumerate(points)
        if not any(dominates(q, p) for j, q in enumerate(points) if j != i)
    ]


def load_full_fidelity() -> list[dict[str, Any]]:
    """Every candidate that has raw full-fidelity losses recorded."""
    rows: list[dict[str, Any]] = []
    base = PROJECT_ROOT / "results" / "nsga2"
    for path in sorted(base.glob("*_fullfidelity/front_full_fidelity.csv")):
        run = path.parent.name.replace("_fullfidelity", "")
        with path.open(encoding="utf-8-sig") as handle:
            for r in csv.DictReader(handle):
                if r.get("status") != "ok":
                    continue
                rows.append({
                    "run": run,
                    "key": r["canonical_key"],
                    # RAW, not clipped -- SECResult stores the objective and the
                    # underlying loss separately, which is what makes v2 possible
                    # at full fidelity and impossible on the debug histories.
                    "forget_loss": float(r["forget_loss"]),
                    "retain_loss": float(r["retain_loss"]),
                    "test_loss": float(r.get("test_loss") or "nan"),
                    "kl_to_reference": float(r.get("kl_to_reference") or "nan"),
                    "operators": r["operators"],
                    "chromosome": r.get("chromosome", ""),
                })
    return rows


def variants(row: dict[str, Any]) -> dict[str, float]:
    lf = row["forget_loss"]
    return {
        "v1_capped": -min(lf, CAP),
        "v2_band_lnC": abs(lf - CAP),
        "v2b_band_reference": abs(lf - REFERENCE_FORGET_LOSS),
    }


def report_variant(name: str, rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    points = [(variants(r)[key], r["retain_loss"], r["kl_to_reference"])
              for r in rows]
    points = [(a, b, c if c == c else 0.0) for a, b, c in points]
    front_idx = pareto_front(points)
    front = [rows[i] for i in front_idx]

    counts: dict[str, int] = {}
    values = []
    for r in front:
        label, s = classify(r["forget_loss"], r["retain_loss"])
        counts[label] = counts.get(label, 0) + 1
        if s is not None and label in ("useful", "saturated_useful"):
            values.append(s)

    retains = [r["retain_loss"] for r in front]
    tests = [r["test_loss"] for r in front if r["test_loss"] == r["test_loss"]]
    return {
        "variant": name,
        "front_size": len(front),
        "useful": counts.get("useful", 0),
        "saturated_useful": counts.get("saturated_useful", 0),
        "saturated_expensive": counts.get("saturated_expensive", 0),
        "wrecked": counts.get("wrecked", 0),
        "inert": counts.get("inert", 0),
        "best_S": max(values) if values else None,
        "median_S": statistics.median(values) if values else None,
        "median_retain_loss": statistics.median(retains) if retains else None,
        "median_test_loss": statistics.median(tests) if tests else None,
        "all_front_non_wrecked": counts.get("wrecked", 0) == 0,
        "front": front,
    }


def main() -> int:
    rows = load_full_fidelity()
    print("=" * 100)
    print("STAGE 1a -- RE-SCORING SAVED CANDIDATES (no GPU, no operators re-run)")
    print("=" * 100)
    print(f"  {len(rows)} candidates with raw full-fidelity losses, "
          f"from {len(set(r['run'] for r in rows))} runs")
    print(f"  ln(C) = {CAP:.4f}   retrained reference forget loss = "
          f"{REFERENCE_FORGET_LOSS}\n")

    print("  Variants computable from saved data:")
    print("    v1  -min(L_f, ln C)          the current objective")
    print("    v2  |L_f - ln C|             target the ceiling as a BAND")
    print("    v2b |L_f - 0.1873|           target the RETRAINED REFERENCE instead")
    print("\n  KL-to-uniform, JS-to-uniform and JS-to-reference need per-sample")
    print("  probabilities, which were never saved. Stage 1b captures them.\n")

    results = []
    for name, key in (("v1_capped", "v1_capped"),
                      ("v2_band_lnC", "v2_band_lnC"),
                      ("v2b_band_reference", "v2b_band_reference")):
        results.append(report_variant(name, rows, key))

    print("-" * 100)
    print(f"  {'f1 variant':<22}{'front':>6}{'useful':>8}{'sat-ok':>8}"
          f"{'wrecked':>9}{'inert':>7}{'best S':>9}{'med S':>8}{'med retain':>12}")
    print("-" * 100)
    for r in results:
        best = f"{r['best_S']:.3f}" if r["best_S"] else "  --"
        med = f"{r['median_S']:.3f}" if r["median_S"] else "  --"
        print(f"  {r['variant']:<22}{r['front_size']:>6}{r['useful']:>8}"
              f"{r['saturated_useful']:>8}{r['wrecked']:>9}{r['inert']:>7}"
              f"{best:>9}{med:>8}{r['median_retain_loss']:>12.4f}")

    print("\n" + "-" * 100)
    print("TOP STRATEGIES SELECTED BY EACH VARIANT")
    print("-" * 100)
    for r in results:
        print(f"\n  {r['variant']}  (front of {r['front_size']}, "
              f"{'NO wrecked models' if r['all_front_non_wrecked'] else str(r['wrecked']) + ' wrecked'})")
        print(f"    {'label':<20}{'S':>8}{'forget':>9}{'retain':>9}{'test':>9}  strategy")
        ranked = sorted(
            r["front"],
            key=lambda d: -(classify(d["forget_loss"], d["retain_loss"])[1] or -1),
        )
        for c in ranked[:6]:
            label, s = classify(c["forget_loss"], c["retain_loss"])
            st = f"{s:8.3f}" if s is not None else "      --"
            print(f"    {label:<20}{st}{c['forget_loss']:>9.4f}"
                  f"{c['retain_loss']:>9.4f}{c['test_loss']:>9.4f}  "
                  f"{c['operators'][:34]}")

    print("\n" + "=" * 100)
    print("INTERPRETATION")
    print("=" * 100)
    baseline = results[0]
    others = results[1:]
    fewer_wrecked = [r for r in others if r["wrecked"] < baseline["wrecked"]]
    better_s = [
        r for r in others
        if r["best_S"] and baseline["best_S"] and r["best_S"] > baseline["best_S"] + 0.05
    ]
    if better_s:
        print("  A different f1 surfaces candidates with clearly better S.")
        print("  The capped objective was HIDING better candidates that the")
        print("  search had already found.")
    elif fewer_wrecked:
        print("  The alternative objectives produce cleaner fronts -- fewer wrecked")
        print("  models -- but S does not improve. The cap was hurting FRONT")
        print("  QUALITY without causing the selectivity ceiling.")
    else:
        print("  No variant improves either front quality or S. The objective was")
        print("  not the main reason for low selectivity.")
    print("\n  Note: the same candidates are being re-ranked, so no variant can")
    print("  invent a selective strategy that was never evaluated. This tests")
    print("  whether one was found and then buried -- not whether one exists.")

    out = PROJECT_ROOT / "results" / "analysis" / "rescore_stage1a.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "front"} for r in results], indent=2
    ), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
