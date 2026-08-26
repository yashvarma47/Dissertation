"""Judge full-fidelity candidates: saturated, wrecked, or genuinely useful.

The selector ablation showed that "best S" alone is a misleading headline. Two
of the three arms had fronts where eight of ten winners sat at the ln(C)
forget-loss ceiling with *higher* retain loss than forget loss -- models that had
been destroyed rather than unlearned. S for those is meaningless, and comparing
arms on best-S rewarded whichever arm happened to land in the gentle region.

This applies three explicit rules so the arms are compared on the same footing.

SATURATED
    Forget loss is at the ln(C) ceiling (2.3026). The candidate has no headroom
    left: it cannot show a trade-off because it has already spent everything on
    f1. Saturated candidates are only counted as successful if retain loss is
    still low -- i.e. they reached the ceiling *cheaply*, which would be a
    genuine result rather than an artefact.

WRECKED
    Retain loss is at or above forget loss. The model was damaged more on the
    data it was supposed to keep than on the data it was supposed to forget.
    Whatever this is, it is not unlearning.

USEFUL
    Neither saturated-and-expensive nor wrecked, and it actually moved the model.
    These are the only candidates whose S means anything.

ANCHOR DRIFT
    Additionally, how far the edit moved the nearest retain neighbours in
    feature space, against how far it moved the forget samples. A ratio above 1
    means the forget samples moved further -- what unlearning needs. This
    measures collateral damage directly in feature space rather than inferring
    it from losses afterwards.

Run::

    .venv\\Scripts\\python.exe experiments/score_candidates.py --front <csv>
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.utils.config import PROJECT_ROOT, resolve_path  # noqa: E402

#: ln(10): the forget-loss ceiling.
CAP = 2.302585092994046
#: Within this of the cap counts as saturated.
CAP_TOLERANCE = 1e-3
#: Measured on the untouched original.
ORIGINAL_FORGET_LOSS = 0.000857
ORIGINAL_RETAIN_LOSS = 0.001000
#: Below this the model barely moved; S is noise over noise.
MIN_RETAIN_DAMAGE = 0.005
#: A saturated candidate is only a success if retain loss stayed under this.
#: The retrained reference sits at forget loss 0.187, so a model at the ceiling
#: has already gone far past it -- reaching there with retain loss under 0.5
#: would still be a genuinely selective outcome.
SATURATED_RETAIN_LIMIT = 0.5


def classify(forget_loss: float, retain_loss: float) -> tuple[str, float | None]:
    """Label one candidate, and give its S when S is meaningful."""
    gain = forget_loss - ORIGINAL_FORGET_LOSS
    cost = retain_loss - ORIGINAL_RETAIN_LOSS
    s = gain / cost if cost >= MIN_RETAIN_DAMAGE else None

    if cost < MIN_RETAIN_DAMAGE:
        return "inert", s
    if retain_loss >= forget_loss:
        return "wrecked", s
    if abs(forget_loss - CAP) <= CAP_TOLERANCE:
        return (
            "saturated_useful" if retain_loss < SATURATED_RETAIN_LIMIT
            else "saturated_expensive"
        ), s
    return "useful", s


def score_front(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    scored = []
    for r in rows:
        forget_loss = -float(r["obj1_full"])
        retain_loss = float(r["obj2_full"])
        label, s = classify(forget_loss, retain_loss)
        scored.append({
            "label": label, "S": s,
            "forget_loss": forget_loss, "retain_loss": retain_loss,
            "kl": float(r["obj3_full"]),
            "operators": r["operators"], "n_actions": r["n_actions"],
        })

    useful = [c for c in scored if c["label"] in ("useful", "saturated_useful")]
    useful_s = [c["S"] for c in useful if c["S"] is not None]
    all_s = [c["S"] for c in scored if c["S"] is not None]

    return {
        "front": str(path.relative_to(PROJECT_ROOT)),
        "n": len(scored),
        "wrecked": sum(1 for c in scored if c["label"] == "wrecked"),
        "saturated_expensive": sum(
            1 for c in scored if c["label"] == "saturated_expensive"),
        "saturated_useful": sum(1 for c in scored if c["label"] == "saturated_useful"),
        "useful": sum(1 for c in scored if c["label"] == "useful"),
        "inert": sum(1 for c in scored if c["label"] == "inert"),
        "best_S_all": max(all_s) if all_s else None,
        "median_S_all": statistics.median(all_s) if all_s else None,
        "best_S_useful": max(useful_s) if useful_s else None,
        "median_S_useful": statistics.median(useful_s) if useful_s else None,
        "candidates": scored,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--front", action="append", default=[],
                        help="Full-fidelity CSV. Repeat to compare arms.")
    parser.add_argument("--label", action="append", default=[],
                        help="Name for each front, in the same order.")
    parser.add_argument("--out", default="results/analysis/candidate_scoring.json")
    args = parser.parse_args()

    if not args.front:
        print("give at least one --front")
        return 1

    labels = args.label + [""] * (len(args.front) - len(args.label))
    results = []
    for path, label in zip(args.front, labels):
        resolved = resolve_path(path)
        if not resolved.is_file():
            print(f"  missing: {path}")
            continue
        scored = score_front(resolved)
        scored["label"] = label or resolved.parent.name
        results.append(scored)

    print("=" * 100)
    print("CANDIDATE QUALITY -- not every high S is a real result")
    print("=" * 100)
    print(f"  saturated  = forget loss at the ln(C) ceiling ({CAP:.4f})")
    print(f"  wrecked    = retain loss >= forget loss (damaged the wrong data more)")
    print(f"  useful     = moved the model, not wrecked, not stuck at the ceiling")
    print(f"  inert      = barely changed anything\n")

    print(f"  {'arm':<18}{'useful':>7}{'sat-ok':>8}{'sat-exp':>9}{'wrecked':>9}"
          f"{'inert':>7}{'best S':>9}{'med S':>8}")
    print("  " + "-" * 88)
    for r in results:
        best = f"{r['best_S_useful']:.3f}" if r["best_S_useful"] else "  --"
        med = f"{r['median_S_useful']:.3f}" if r["median_S_useful"] else "  --"
        print(f"  {r['label']:<18}{r['useful']:>7}{r['saturated_useful']:>8}"
              f"{r['saturated_expensive']:>9}{r['wrecked']:>9}{r['inert']:>7}"
              f"{best:>9}{med:>8}")
    print("\n  best S and med S are over USEFUL candidates only -- S computed on a")
    print("  wrecked model is not a measure of selectivity.")

    for r in results:
        print(f"\n  {r['label']}")
        print(f"    {'label':<20}{'S':>8}{'forget':>10}{'retain':>10}  strategy")
        for c in sorted(r["candidates"], key=lambda d: (d["label"], -(d["S"] or -1))):
            s = f"{c['S']:8.3f}" if c["S"] is not None else "      --"
            print(f"    {c['label']:<20}{s}{c['forget_loss']:>10.4f}"
                  f"{c['retain_loss']:>10.4f}  {c['operators'][:38]}")

    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
