"""Re-evaluate a finished Pareto front at full fidelity.

The 50 x 100 search measured every objective on the DEBUG subsets -- 512 forget
samples, 1024 retain, 1024 test. That is the right economy for 5050 evaluations
and the wrong basis for a results table. The front is only 50 strategies, so
re-measuring just those on the full data is affordable.

What this does NOT do is re-run the search. It takes the genomes the search
already selected and asks what their objectives are when measured properly.

Two honest caveats, both explained at length in configs/evaluation/sec_full.yaml:

* ``batch_cap`` is held at the search value. It bounds what OPERATORS consume,
  so raising it would execute 50 different strategies rather than re-measure
  these 50.
* ``forget_subset_size`` is not a pure measurement knob -- it sizes the forget
  operators' input as well as the forget evaluation -- so a genome evaluated
  here is not bit-identical in behaviour to the same genome during the search.
  This is one legitimate cause of ranking shifts, and shifts are reported rather
  than smoothed over.

Usage::

    # Step 2: cost measurement on a few representative members
    .venv\\Scripts\\python.exe experiments/evaluate_front.py --limit 3

    # Step 3: the whole front
    .venv\\Scripts\\python.exe experiments/evaluate_front.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome, ChromosomeBounds  # noqa: E402
from medus.evaluation import SEC  # noqa: E402
from medus.evolutionary import fast_non_dominated_sort  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

#: Objective values above this are numerical explosions, not results. The ln(C)
#: cap bounds f1 only, so f2 and f3 can still run away.
EXPLODED = 10.0


def load_front(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def pick_representatives(front: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Span the front rather than sampling its head.

    Cost scales with strategy length and with how much work the operators do, so
    timing the first k rows would measure whatever the front happens to open
    with. These are chosen across the f1 range: the least aggressive strategy,
    the most aggressive, and evenly spaced points between.
    """
    ordered = sorted(front, key=lambda r: float(r["obj1_forget_acc"]))
    if k >= len(ordered):
        return ordered
    idx = np.linspace(0, len(ordered) - 1, k).round().astype(int)
    return [ordered[i] for i in idx]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="evaluation/sec_full.yaml")
    parser.add_argument(
        "--front",
        default="results/nsga2/full_loss_kl/pareto_front.csv",
        help="Pareto front CSV produced by the search.",
    )
    parser.add_argument(
        "--out-dir", default="results/nsga2/full_loss_kl_fullfidelity"
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Evaluate only this many members, spread across the front. "
             "0 = the whole front. Use a small value to measure cost first.",
    )
    parser.add_argument(
        "--objective-mode", default="loss_kl",
        help="Must match the search that produced the front.",
    )
    parser.add_argument(
        "--reference-checkpoint",
        default="results/checkpoints/cifar10_resnet18_seed42_retain_dr_best.pt",
    )
    parser.add_argument("--forget-loss-cap", type=float, default=2.302585092994046)
    args = parser.parse_args()

    cfg = load_config(args.config)
    # The front's objectives only mean anything under the same mode, cap and
    # reference model that produced them.
    cfg["sec"]["objective_mode"] = args.objective_mode
    cfg["sec"]["reference_checkpoint"] = args.reference_checkpoint
    cfg["sec"]["forget_loss_cap"] = args.forget_loss_cap

    front_path = resolve_path(args.front)
    front = load_front(front_path)
    targets = pick_representatives(front, args.limit) if args.limit else front

    print("=" * 100)
    print("FULL-FIDELITY RE-EVALUATION OF THE PARETO FRONT")
    print("=" * 100)
    print(f"  front            {front_path.relative_to(PROJECT_ROOT)}  ({len(front)} members)")
    print(f"  evaluating       {len(targets)}"
          f"{' (spread across the f1 range)' if args.limit else ' (all)'}")
    print(f"  config           {args.config}")

    print("\n  building SEC (loads the model, the reference, and the full loaders)...")
    build_started = time.perf_counter()
    sec = SEC(cfg)
    build_seconds = time.perf_counter() - build_started
    print(f"  SEC ready in {build_seconds:.1f} s")
    print(f"  device           {sec.device}")
    print(f"  eval sizes       {sec.loaders.sizes() if hasattr(sec.loaders, 'sizes') else 'see below'}")
    for name in ("forget_eval", "retain_eval", "test_eval", "mia_nonmember"):
        loader = getattr(sec.loaders, name, None)
        n = len(loader.dataset) if loader is not None else 0
        print(f"      {name:<16} {n}")
    print(f"  batch_cap        {sec.batch_cap}   (held at the search value)")
    print(f"  objective_mode   {sec.objective_mode}")
    if sec.reference_forget_acc is not None:
        print(f"  reference D_f acc {sec.reference_forget_acc:.4f}")

    bounds = ChromosomeBounds.from_registry(n_groups=6, implemented_only=True)

    rows: list[dict[str, Any]] = []
    timings: list[float] = []
    print("\n--- evaluating " + "-" * 84)
    for i, member in enumerate(targets):
        genes = [int(x) for x in member["chromosome"].split()]
        chromosome = Chromosome.from_vector(np.array(genes), bounds)

        started = time.perf_counter()
        result = sec.evaluate(chromosome)
        elapsed = time.perf_counter() - started
        timings.append(elapsed)

        debug = (float(member["obj1_forget_acc"]),
                 float(member["obj2_utility_loss"]),
                 float(member["obj3_privacy_leakage"]))
        rows.append({
            "front_position": int(member["front_position"]),
            "canonical_key": member["canonical_key"],
            "status": result.status,
            "obj1_full": result.obj1,
            "obj2_full": result.obj2,
            "obj3_full": result.obj3,
            "obj1_debug": debug[0],
            "obj2_debug": debug[1],
            "obj3_debug": debug[2],
            "forget_loss": result.forget_loss,
            "forget_acc": result.forget_acc,
            "retain_loss": result.retain_loss,
            "retain_acc": result.retain_acc,
            "test_acc": result.test_acc,
            "test_loss": result.test_loss,
            "original_test_acc": result.original_test_acc,
            "kl_to_reference": result.kl_to_reference,
            "mia_auc": result.mia_auc,
            "n_actions": int(member["n_actions"]),
            "active_groups": member["active_groups"],
            "operators": member["operators"],
            "runtime_seconds": round(elapsed, 3),
            "chromosome": member["chromosome"],
            "error": result.error or "",
        })

        eta = ""
        if i + 1 < len(targets):
            mean_so_far = statistics.mean(timings)
            eta = f"   eta {(len(targets) - i - 1) * mean_so_far / 60:5.1f} min"
        print(f"  [{i+1:>2}/{len(targets)}] pos {int(member['front_position']):>2}  "
              f"{result.status:<7} "
              f"f1 {result.obj1:+8.4f} (debug {debug[0]:+8.4f})  "
              f"f2 {result.obj2:7.4f}  f3 {result.obj3:7.4f}  "
              f"{elapsed:6.1f} s{eta}", flush=True)

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_sample{len(targets)}" if args.limit else ""
    csv_path = out_dir / f"front_full_fidelity{suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n--- timing " + "-" * 88)
    print(f"  per strategy   mean {statistics.mean(timings):7.1f} s   "
          f"median {statistics.median(timings):7.1f} s   "
          f"min {min(timings):6.1f}   max {max(timings):6.1f}")
    print(f"  SEC build      {build_seconds:.1f} s (once)")
    projected = build_seconds + len(front) * statistics.mean(timings)
    print(f"  projected for all {len(front)} members: "
          f"{projected/60:.1f} min = {projected/3600:.2f} h")

    ok = [r for r in rows if r["status"] == "ok"]
    if args.limit == 0 and len(ok) > 1:
        report_rank_shift(rows, ok, out_dir)

    print(f"\n  wrote {csv_path.relative_to(PROJECT_ROOT)}")
    (out_dir / "summary.json").write_text(json.dumps({
        "front": str(front_path.relative_to(PROJECT_ROOT)),
        "evaluated": len(rows),
        "front_size": len(front),
        "sec_build_seconds": round(build_seconds, 1),
        "runtime_seconds": {
            "mean": round(statistics.mean(timings), 2),
            "median": round(statistics.median(timings), 2),
            "min": round(min(timings), 2),
            "max": round(max(timings), 2),
            "total": round(sum(timings), 1),
        },
        "config": args.config,
        "objective_mode": args.objective_mode,
        "forget_loss_cap": args.forget_loss_cap,
        "batch_cap": sec.batch_cap,
        "eval_sizes": {
            name: (len(getattr(sec.loaders, name).dataset)
                   if getattr(sec.loaders, name, None) is not None else 0)
            for name in ("forget_eval", "retain_eval", "test_eval", "mia_nonmember")
        },
    }, indent=2), encoding="utf-8")
    return 0


def report_rank_shift(rows, ok, out_dir: Path) -> None:
    """Did full-fidelity measurement change the front?

    Two questions, kept separate because they have different consequences:

    1. Does the ORDER change? A strategy that looked third-best on 512 forget
       samples may not be third-best on 5000.
    2. Is the front still a front? Members that were mutually non-dominated on
       the debug subsets may dominate one another once measured properly, which
       would mean the reported front is not one.
    """
    print("\n--- ranking shift vs debug subsets " + "-" * 64)

    for key, label in (("obj1", "f1"), ("obj2", "f2"), ("obj3", "f3")):
        debug_order = [r["canonical_key"] for r in
                       sorted(ok, key=lambda r: r[f"{key}_debug"])]
        full_order = [r["canonical_key"] for r in
                      sorted(ok, key=lambda r: r[f"{key}_full"])]
        moved = sum(1 for a, b in zip(debug_order, full_order) if a != b)
        ranks = {k: i for i, k in enumerate(debug_order)}
        shifts = [abs(ranks[k] - i) for i, k in enumerate(full_order)]
        try:
            rho = statistics.correlation(
                [r[f"{key}_debug"] for r in ok], [r[f"{key}_full"] for r in ok]
            )
        except Exception:
            rho = float("nan")
        print(f"  {label}: {moved}/{len(ok)} positions changed, "
              f"max rank move {max(shifts)}, corr(debug, full) = {rho:+.4f}")

    finite = [r for r in ok
              if abs(r["obj1_full"]) < EXPLODED
              and r["obj2_full"] < EXPLODED and r["obj3_full"] < EXPLODED]
    if len(finite) > 1:
        objectives = [(r["obj1_full"], r["obj2_full"], r["obj3_full"]) for r in finite]
        fronts = fast_non_dominated_sort(objectives)
        print(f"\n  re-sorted at full fidelity: {len(fronts)} front(s), "
              f"sizes {[len(f) for f in fronts]}")
        if len(fronts) > 1:
            dominated = len(finite) - len(fronts[0])
            print(f"  {dominated} of {len(finite)} members are NO LONGER "
                  f"non-dominated once measured on the full data.")
            print("  Reported rather than filtered: the debug-subset front is an "
                  "approximation, and this is the size of the error.")
            lost = [finite[i]["canonical_key"] for f in fronts[1:] for i in f]
            (out_dir / "no_longer_nondominated.txt").write_text(
                "\n".join(lost), encoding="utf-8"
            )
        else:
            print("  All members remain mutually non-dominated at full fidelity.")


if __name__ == "__main__":
    raise SystemExit(main())
