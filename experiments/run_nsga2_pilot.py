"""Phase 7: NSGA-II pilot run and analysis.

Larger than the smoke test, still controlled: 20 individuals over 5 generations
against the final Phase 6e atomic lookup table. The question is whether NSGA-II
finds genuine trade-off structure, and whether rank starts discriminating once
the population is large enough for domination to bite -- the 8-individual smoke
test collapsed to a single front, so rank did no work there.

Runs the search, then produces the five analyses the Phase 7 brief asks for:
Pareto structure, balanced candidates, operator usage, action counts, runtime.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/run_nsga2_pilot.py

Stops after the pilot. Does not start the full experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome, decode  # noqa: E402
from medus.evaluation import SEC  # noqa: E402
from medus.evolutionary import (  # noqa: E402
    NSGA2,
    OBJECTIVE_NAMES,
    NSGA2Config,
    PopulationEvaluator,
    ResumeMismatch,
    SearchState,
    assert_compatible,
    build_fingerprint,
    fast_non_dominated_sort,
    load_state,
    record_from_dict,
    restore_population,
    save_state,
)
from medus.evolutionary.checkpoint import CHECKPOINT_VERSION  # noqa: E402
from medus.operators import (  # noqa: E402
    is_selectable,
    n_operators,
    operator_spec,
    selectable_operators,
)
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402

FORBIDDEN = {"RL", "L1_SPARSE", "BE", "AMUN", "FF"}


class StopAfterGeneration(Exception):
    """Raised to stop a run cleanly at a chosen generation, for resume tests."""

    def __init__(self, generation: int) -> None:
        super().__init__(f"stopped after generation {generation}")
        self.generation = generation


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------

def analyse_pareto(result, history) -> dict[str, Any]:
    front_sizes_by_generation = [
        {"generation": r.generation, "n_fronts": len(r.front_sizes),
         "front_sizes": r.front_sizes}
        for r in history
    ]
    columns = list(zip(*result.objectives))
    final_fronts = fast_non_dominated_sort(result.objectives)
    return {
        "pareto_front_size": len(result.pareto_front()),
        "population_size": len(result.population),
        "n_fronts_final": len(final_fronts),
        "final_front_sizes": [len(f) for f in final_fronts],
        "fronts_per_generation": front_sizes_by_generation,
        "objectives": {
            name: {"best": round(min(c), 6), "worst": round(max(c), 6),
                   "median": round(statistics.median(c), 6)}
            for name, c in zip(OBJECTIVE_NAMES, columns)
        },
        # The smoke test produced exactly one front over 8 individuals, so rank
        # carried no information and crowding distance did all the selecting.
        "rank_is_informative": len(final_fronts) > 1,
        "smoke_test_n_fronts": 1,
    }


def analyse_candidates(records, thresholds, near_miss, front_keys) -> dict[str, Any]:
    """Screen every evaluated individual against the pilot filters.

    Two filter shapes are supported, because the meaning of ``obj1`` depends on
    the objective mode:

    ``forget_acc_max``  legacy. Under ``objective_mode: forget_acc``, a LOW
                        forget accuracy is the goal.
    ``obj1_gap_max``    Phase 8. Under ``gap_to_reference``, ``obj1`` is already
                        the distance from the retrained model, so the threshold
                        applies to ``obj1`` directly. Reusing ``forget_acc_max``
                        here would count severe over-forgetting as success.
    """
    gap_mode = "obj1_gap_max" in thresholds
    loss_mode = "f1_max" in thresholds

    seen: dict[str, Any] = {}
    for r in records:
        if r.status != "ok" or r.canonical_key in seen:
            continue
        seen[r.canonical_key] = r

    def row(r, label):
        return {
            "label": label,
            "canonical_key": r.canonical_key,
            "on_final_front": r.canonical_key in front_keys,
            "obj1_forget_acc": round(r.obj1, 6),
            "obj2_utility_loss": round(r.obj2, 6),
            "obj3_privacy_leakage": round(r.obj3, 6),
            "n_actions": r.n_actions,
            "operators": r.operators,
            "active_groups": r.active_groups,
            "chromosome": " ".join(str(g) for g in r.chromosome),
        }

    if loss_mode:
        # loss_kl mode: all three objectives are raw and unbounded, so each has
        # its own threshold rather than a shared shape.
        balanced = [
            row(r, "balanced") for r in seen.values()
            if r.obj1 <= thresholds["f1_max"]
            and r.obj2 <= thresholds["f2_max"]
            and r.obj3 <= thresholds["f3_max"]
        ]
        balanced.sort(key=lambda d: (d["obj3_privacy_leakage"], d["obj1_forget_acc"]))
        return {
            "thresholds": dict(thresholds),
            "unique_strategies_screened": len(seen),
            "balanced": balanced,
            "near_miss_forget_costly": [],
            "near_miss_utility_preserving": [],
            "counts": {"balanced": len(balanced),
                       "near_miss_forget_costly": 0,
                       "near_miss_utility_preserving": 0},
        }

    obj1_max = thresholds["obj1_gap_max"] if gap_mode else thresholds["forget_acc_max"]

    balanced, forget_costly, utility_weak = [], [], []
    for r in seen.values():
        if (r.obj1 < obj1_max
                and r.obj2 < thresholds["utility_loss_max"]
                and r.obj3 < thresholds["privacy_leakage_max"]):
            balanced.append(row(r, "balanced"))
        elif gap_mode:
            # Near-miss buckets: close to the reference but too costly, or
            # cheap but too far from the reference.
            if (r.obj1 < obj1_max
                    and thresholds["utility_loss_max"] <= r.obj2 < 0.5):
                forget_costly.append(
                    row(r, "near-miss: near reference, utility cost 0.3-0.5")
                )
            elif (r.obj2 < thresholds["utility_loss_max"]
                  and obj1_max <= r.obj1 < 0.25):
                utility_weak.append(
                    row(r, f"near-miss: keeps utility, obj1 gap {obj1_max}-0.25")
                )
        elif (r.obj1 < obj1_max
              and thresholds["utility_loss_max"] <= r.obj2 < near_miss["utility_loss_relaxed_max"]):
            forget_costly.append(row(r, "near-miss: forgets well, utility cost 0.3-0.5"))
        elif (r.obj2 < thresholds["utility_loss_max"]
              and obj1_max <= r.obj1 < near_miss["forget_acc_relaxed_max"]):
            utility_weak.append(row(r, "near-miss: keeps utility, forget_acc 0.5-0.8"))

    for bucket in (balanced, forget_costly, utility_weak):
        bucket.sort(key=lambda d: (d["obj1_forget_acc"], d["obj2_utility_loss"]))

    return {
        "thresholds": {**thresholds, **near_miss},
        "unique_strategies_screened": len(seen),
        "balanced": balanced,
        "near_miss_forget_costly": forget_costly,
        "near_miss_utility_preserving": utility_weak,
        "counts": {
            "balanced": len(balanced),
            "near_miss_forget_costly": len(forget_costly),
            "near_miss_utility_preserving": len(utility_weak),
        },
    }


def analyse_operators(records) -> dict[str, Any]:
    gradient_names = set(selectable_operators("gradient"))
    smoothing_names = set(selectable_operators("smoothing"))

    gradient_counts: Counter[str] = Counter()
    smoothing_counts: Counter[str] = Counter()
    combinations: Counter[str] = Counter()

    for r in records:
        if r.operators in ("", "(none)"):
            combinations["(identity - no actions)"] += 1
            continue
        names = r.operators.split("|")
        for name in names:
            if name in gradient_names:
                gradient_counts[name] += 1
            elif name in smoothing_names:
                smoothing_counts[name] += 1
        combinations["|".join(names)] += 1

    never_gradient = sorted(gradient_names - set(gradient_counts))
    never_smoothing = sorted(smoothing_names - set(smoothing_counts))

    # Unordered operator pairs that co-occur inside one strategy.
    pairs: Counter[tuple[str, str]] = Counter()
    for r in records:
        if r.operators in ("", "(none)"):
            continue
        names = sorted(set(r.operators.split("|")))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pairs[(names[i], names[j])] += 1

    return {
        "gradient_frequency": dict(gradient_counts.most_common()),
        "smoothing_frequency": dict(smoothing_counts.most_common()),
        "never_selected": {"gradient": never_gradient, "smoothing": never_smoothing},
        "all_operators_used": not never_gradient and not never_smoothing,
        "most_common_full_combinations": [
            {"operators": k, "count": v} for k, v in combinations.most_common(10)
        ],
        "most_common_pairs": [
            {"pair": f"{a}+{b}", "count": v} for (a, b), v in pairs.most_common(10)
        ],
    }


def analyse_actions(records) -> dict[str, Any]:
    ok = [r for r in records if r.status == "ok"]
    distribution = Counter(r.n_actions for r in ok)

    by_count: dict[int, dict[str, float]] = {}
    for n in sorted(distribution):
        bucket = [r for r in ok if r.n_actions == n]
        by_count[n] = {
            "count": len(bucket),
            "mean_utility_loss": round(statistics.mean(r.obj2 for r in bucket), 4),
            "mean_forget_acc": round(statistics.mean(r.obj1 for r in bucket), 4),
            "mean_privacy_leakage": round(statistics.mean(r.obj3 for r in bucket), 4),
            "collapsed_fraction": round(
                sum(1 for r in bucket if r.obj2 > 0.8) / len(bucket), 3
            ),
        }

    counts = [r.n_actions for r in ok]
    losses = [r.obj2 for r in ok]
    correlation = None
    if len(set(counts)) > 1 and len(set(losses)) > 1:
        correlation = round(statistics.correlation(counts, losses), 4)

    high = [r for r in ok if r.n_actions >= 4]
    return {
        "distribution": {str(k): v for k, v in sorted(distribution.items())},
        "by_action_count": {str(k): v for k, v in by_count.items()},
        "pearson_r_actions_vs_utility_loss": correlation,
        "high_action_strategies": {
            "threshold": 4,
            "n": len(high),
            "mean_utility_loss": round(statistics.mean(r.obj2 for r in high), 4) if high else None,
            "fraction_collapsed_utility_loss_over_0.8": round(
                sum(1 for r in high if r.obj2 > 0.8) / len(high), 3) if high else None,
        },
    }


def analyse_runtime(records, config, summary) -> dict[str, Any]:
    ran = [r for r in records if not r.cached]
    slowest = sorted(ran, key=lambda r: r.runtime_seconds, reverse=True)[:8]

    per_operator: dict[str, list[float]] = {}
    for r in ran:
        if r.operators in ("", "(none)"):
            continue
        for name in set(r.operators.split("|")):
            per_operator.setdefault(name, []).append(r.runtime_seconds)

    mean = summary["mean"]
    return {
        **summary,
        "slowest_strategies": [
            {"runtime_seconds": round(r.runtime_seconds, 3),
             "n_actions": r.n_actions,
             "operators": r.operators,
             "active_groups": r.active_groups}
            for r in slowest
        ],
        "mean_runtime_when_operator_present": {
            name: round(statistics.mean(times), 3)
            for name, times in sorted(
                per_operator.items(), key=lambda kv: -statistics.mean(kv[1])
            )
        },
        "projection": {
            "note": (
                "Uncached evaluations x mean runtime. The mean is unreliable on "
                "its own -- per-individual cost varies several-fold with the "
                "number of active groups and which operators are drawn -- so the "
                "worst case is given alongside."
            ),
            "pilot_uncached_evaluations": summary["n"],
            "full_run_20x30_evaluations_before_caching": 20 + 20 * 30,
            "full_run_estimate_at_mean_minutes": round((20 + 20 * 30) * mean / 60, 1),
            "full_run_estimate_at_max_minutes": round(
                (20 + 20 * 30) * summary["max"] / 60, 1),
        },
    }


# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="search/nsga2_pilot.yaml")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        help=(
            "resume from a search checkpoint. With no value, uses "
            "<results_dir>/search_state.pkl. Refuses to continue if the config "
            "differs from the one the checkpoint was written under."
        ),
    )
    parser.add_argument(
        "--stop-after-generation",
        type=int,
        default=None,
        help="stop cleanly after this generation (used to test resume).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    search_cfg = cfg["search"]

    checkpoint = resolve_path(cfg["sec"]["checkpoint"])
    hash_before = sha256(checkpoint)
    seed_everything(int(search_cfg["seed"]), deterministic=False)

    print("=" * 100)
    print("MED-US NSGA-II PILOT RUN (Phase 7)")
    print("=" * 100)
    print("  Pilot, not the final experiment. 20 x 5 is large enough to show")
    print("  trade-off structure but not to establish a converged Pareto front.")
    print()

    sec = SEC(cfg)
    bounds = sec.bounds

    print(f"  device                 {sec.device}")
    print(f"  checkpoint             {checkpoint.name}")
    print(f"  eval sizes             {sec.loaders.sizes()}")
    print(f"  batch_cap              {sec.batch_cap}")
    print(f"  original_test_acc      {sec.original_test_acc:.4f}")
    print(f"  layer groups (L)       {bounds.n_groups}   genome {bounds.n_genes}")
    print(f"  gradient operator ids  {list(bounds.gradient_operator_ids)}")
    print(f"  smoothing operator ids {list(bounds.smoothing_operator_ids)}")
    print(f"  population / gens      {search_cfg['population_size']} / {search_cfg['generations']}")
    print(f"  seed                   {search_cfg['seed']}")
    print(f"  objective_mode         {sec.objective_mode}")
    if sec.reference_forget_acc is not None:
        print(f"  reference_forget_acc   {sec.reference_forget_acc:.4f}  (measured)")

    # --- pre-flight: gene mapping unchanged, nothing forbidden reachable ---
    checks: list[tuple[str, bool, str]] = []
    mapping_ok = (bounds.gradient_operator_ids == (0, 1, 3, 6, 7)
                  and bounds.smoothing_operator_ids == (1, 2, 4, 5, 6))
    checks.append(("4. gene-to-ID mapping unchanged", mapping_ok,
                   f"g={list(bounds.gradient_operator_ids)} "
                   f"s={list(bounds.smoothing_operator_ids)}"))

    blocked = {
        family: [operator_spec(family, i)["name"]
                 for i in range(n_operators(family)) if not is_selectable(family, i)]
        for family in ("gradient", "smoothing")
    }
    reachable_ok = all(
        is_selectable(f, i)
        for f, ids in (("gradient", bounds.gradient_operator_ids),
                       ("smoothing", bounds.smoothing_operator_ids))
        for i in ids
    )
    checks.append(("3a. no non-selectable operator reachable", reachable_ok,
                   f"blocked {blocked['gradient'] + blocked['smoothing']}"))

    # --- run ---------------------------------------------------------------
    evaluator = PopulationEvaluator(
        sec=sec, cache_objectives=bool(search_cfg.get("cache_objectives", True))
    )
    config = NSGA2Config(
        population_size=int(search_cfg["population_size"]),
        generations=int(search_cfg["generations"]),
        crossover_probability=float(search_cfg["crossover_probability"]),
        mutation_probability=search_cfg.get("mutation_probability"),
        p_active=float(search_cfg.get("p_active", 0.5)),
        seed=int(search_cfg["seed"]),
        normalise_objectives=bool(search_cfg.get("normalise_objectives", False)),
    )
    algorithm = NSGA2(bounds=bounds, config=config, evaluate=evaluator)

    # --- checkpointing / resume -------------------------------------------
    out_dir_early = resolve_path(search_cfg["results_dir"])
    checkpoint_path = out_dir_early / "search_state.pkl"
    fingerprint = build_fingerprint(search_cfg, cfg.get("sec", {}))
    checkpointing = bool(search_cfg.get("checkpoint_every_generation", False))

    resume_from = None
    resumed_elapsed = 0.0
    if args.resume is not None:
        path = Path(args.resume) if args.resume else checkpoint_path
        state = load_state(path)
        assert_compatible(state, fingerprint)      # refuses on any drift
        evaluator.import_state({
            "records": state.records, "cache": state.cache,
            "cached_status": state.cached_status, "counters": state.counters,
        })
        # The RNG state MUST be restored before run(), or the resumed search
        # draws a different stream and stops being the same experiment.
        algorithm.rng.bit_generator.state = state.rng_state
        resume_from = (
            state.generation,
            restore_population(state, bounds),
            [tuple(o) for o in state.objectives],
            [record_from_dict(h) for h in state.history],
        )
        resumed_elapsed = state.elapsed_seconds
        print(f"\nRESUMED from {path.name}")
        print(f"    completed generations : {state.generation}")
        print(f"    evaluations recorded  : {len(state.records)}")
        print(f"    cache entries         : {len(state.cache)}")
        print(f"    elapsed so far        : {resumed_elapsed/3600:.2f} h")
        if state.generation >= config.generations:
            print(f"\nNothing to do: already at generation {state.generation} "
                  f"of {config.generations}.")
            return 0

    print("\n--- running " + "-" * 86)

    def on_generation(generation, population, objectives) -> None:
        fronts = fast_non_dominated_sort(objectives)
        best = tuple(round(min(c), 4) for c in zip(*objectives))
        sizes = str([len(f) for f in fronts])
        spent = resumed_elapsed + (time.perf_counter() - started)
        eta = ""
        if generation > 0:
            per_gen = spent / max(generation, 1)
            remaining = (config.generations - generation) * per_gen
            eta = f"  eta {remaining/3600:5.2f}h"
        print(f"  gen {generation:>3}: fronts {sizes:<24} "
              f"best {best}   eval {evaluator.evaluated}  "
              f"cached {evaluator.cache_hits}{eta}", flush=True)

        if checkpointing:
            state_now = evaluator.export_state()
            save_state(checkpoint_path, SearchState(
                version=CHECKPOINT_VERSION,
                generation=generation,
                population=[c.to_vector().tolist() for c in population],
                objectives=[tuple(float(v) for v in o) for o in objectives],
                rng_state=algorithm.rng.bit_generator.state,
                history=[h.to_dict() for h in algorithm.history],
                records=state_now["records"],
                cache=state_now["cache"],
                cached_status=state_now["cached_status"],
                counters=state_now["counters"],
                fingerprint=fingerprint,
                results_dir=str(out_dir_early),
                elapsed_seconds=spent,
            ))

        if (args.stop_after_generation is not None
                and generation >= args.stop_after_generation):
            raise StopAfterGeneration(generation)

    started = time.perf_counter()
    try:
        result = algorithm.run(
            on_generation=on_generation, resume_from=resume_from
        )
    except StopAfterGeneration as stop:
        print(f"\nSTOPPED cleanly after generation {stop.generation} "
              f"(--stop-after-generation). Checkpoint written to "
              f"{checkpoint_path.name}; resume with --resume.")
        return 0
    elapsed = resumed_elapsed + (time.perf_counter() - started)

    # --- post-run checks ---------------------------------------------------
    ran = [r for r in evaluator.records if not r.cached]
    ok = [r for r in ran if r.status == "ok"]
    nan_count = sum(
        1 for r in evaluator.records
        if not (math.isfinite(r.obj1) and math.isfinite(r.obj2) and math.isfinite(r.obj3))
    )
    used = {n for r in evaluator.records if r.operators not in ("", "(none)")
            for n in r.operators.split("|")}
    leaked = used & FORBIDDEN

    checks += [
        ("1. NSGA-II ran without failures", evaluator.failures == 0,
         f"{len(ok)}/{len(ran)} ok"),
        ("2. no NaN objective values", nan_count == 0, f"nan={nan_count}"),
        ("3b. no non-selectable method executed", not leaked,
         f"used {len(used)} operators" if not leaked else f"LEAKED {leaked}"),
        ("5. all objectives finite", nan_count == 0,
         f"{len(evaluator.records)} slots"),
        ("6. runtime logged per individual",
         all(r.runtime_seconds > 0 for r in ran), f"{len(ran)} timed"),
    ]

    # --- analyses ----------------------------------------------------------
    out_dir = resolve_path(search_cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    history_path = evaluator.write_history(out_dir / "evaluation_history.csv")

    front_indices = result.pareto_front()
    front_keys = set()
    front_rows = []
    for position, index in enumerate(front_indices):
        chromosome = result.population[index]
        strategy = decode(chromosome, sec.registry.names)
        front_keys.add(strategy.canonical_key())
        front_rows.append({
            "front_position": position,
            "canonical_key": strategy.canonical_key(),
            "obj1_forget_acc": round(result.objectives[index][0], 6),
            "obj2_utility_loss": round(result.objectives[index][1], 6),
            "obj3_privacy_leakage": round(result.objectives[index][2], 6),
            "crowding_distance": ("inf" if math.isinf(result.distance[index])
                                  else round(result.distance[index], 6)),
            "n_actions": len(strategy.actions),
            "active_groups": "|".join(strategy.active_groups),
            "operators": "|".join(a.operator_name for a in strategy.actions) or "(none)",
            "strategy": " ; ".join(a.describe() for a in strategy.actions) or "identity",
            "chromosome": " ".join(str(g) for g in chromosome.to_vector().tolist()),
        })
    front_path = write_csv(out_dir / "pareto_front.csv", front_rows)

    generation_rows = []
    for record in result.history:
        row = record.to_dict()
        row["front_sizes"] = "|".join(str(s) for s in row["front_sizes"])
        generation_rows.append(row)
    generations_path = write_csv(out_dir / "generations.csv", generation_rows)

    population_rows = []
    for index, chromosome in enumerate(result.population):
        strategy = decode(chromosome, sec.registry.names)
        population_rows.append({
            "index": index,
            "rank": result.rank[index],
            "crowding_distance": ("inf" if math.isinf(result.distance[index])
                                  else round(result.distance[index], 6)),
            "obj1_forget_acc": round(result.objectives[index][0], 6),
            "obj2_utility_loss": round(result.objectives[index][1], 6),
            "obj3_privacy_leakage": round(result.objectives[index][2], 6),
            "n_actions": len(strategy.actions),
            "active_groups": "|".join(strategy.active_groups),
            "operators": "|".join(a.operator_name for a in strategy.actions) or "(none)",
            "chromosome": " ".join(str(g) for g in chromosome.to_vector().tolist()),
        })
    population_path = write_csv(out_dir / "final_population.csv", population_rows)

    pareto = analyse_pareto(result, result.history)
    candidates = analyse_candidates(
        evaluator.records, search_cfg["balanced_filter"],
        search_cfg.get("near_miss", {}), front_keys,
    )
    # Strict variant, reported alongside so the threshold choice is transparent.
    if "balanced_filter_strict" in search_cfg:
        strict = analyse_candidates(
            evaluator.records, search_cfg["balanced_filter_strict"],
            search_cfg.get("near_miss", {}), front_keys,
        )
        candidates["strict"] = {
            "thresholds": strict["thresholds"],
            "counts": strict["counts"],
            "balanced": strict["balanced"],
        }
    operators = analyse_operators(evaluator.records)
    actions = analyse_actions(evaluator.records)
    runtime = analyse_runtime(evaluator.records, config, evaluator.runtime_summary())

    checks += [
        ("7. cache hit rate reported", True,
         f"{evaluator.cache_hits}/{len(evaluator.records)} "
         f"= {evaluator.cache_hits / len(evaluator.records):.1%}"),
        ("8. Pareto front saved", front_path.exists(), f"{len(front_rows)} rows"),
        ("9. generation history saved",
         generations_path.exists() and history_path.exists()
         and population_path.exists(), f"{len(evaluator.records)} rows"),
    ]

    hash_after = sha256(checkpoint)
    checks.append(("10. checkpoint unchanged", hash_before == hash_after,
                   hash_after[:16]))

    summary = {
        "phase": "7 - NSGA-II pilot",
        "note": ("Pilot run. Larger than the smoke test and large enough to show "
                 "trade-off structure, but not a converged Pareto front."),
        "config": {
            "config_file": args.config,
            "dataset": "cifar10", "model": "resnet18",
            "checkpoint": checkpoint.name,
            "population_size": config.population_size,
            "generations": config.generations,
            "seed": config.seed,
            "crossover_probability": config.crossover_probability,
            "mutation_probability": algorithm.mutation_probability,
            "p_active": config.p_active,
            "cache_objectives": evaluator.cache_objectives,
            "objective_mode": sec.objective_mode,
            "reference_forget_acc": (
                float(sec.reference_forget_acc)
                if sec.reference_forget_acc is not None else None
            ),
            "batch_cap": sec.batch_cap,
            "eval_sizes": sec.loaders.sizes(),
            "n_groups": bounds.n_groups,
            "n_genes": bounds.n_genes,
            "gradient_operator_ids": list(bounds.gradient_operator_ids),
            "smoothing_operator_ids": list(bounds.smoothing_operator_ids),
            "blocked_operators": blocked,
        },
        "counts": {
            "total_individual_slots": len(evaluator.records),
            "individuals_evaluated": evaluator.evaluated,
            "cache_hits": evaluator.cache_hits,
            "cache_hit_rate": round(evaluator.cache_hits / len(evaluator.records), 4),
            "unique_strategies": evaluator.cache_size,
            "successes": len(ok),
            "failures": evaluator.failures,
            "nan_objectives": nan_count,
            "generations_run": config.generations,
        },
        "pareto": pareto,
        "candidates": candidates,
        "operators": operators,
        "actions": actions,
        "runtime": {**runtime, "wall_clock_total": round(elapsed, 2)},
        "outputs": {
            "pareto_front": str(front_path.relative_to(PROJECT_ROOT)),
            "evaluation_history": str(history_path.relative_to(PROJECT_ROOT)),
            "generations": str(generations_path.relative_to(PROJECT_ROOT)),
            "final_population": str(population_path.relative_to(PROJECT_ROOT)),
        },
        "checkpoint_sha256_before": hash_before,
        "checkpoint_sha256_after": hash_after,
        "checkpoint_unchanged": hash_before == hash_after,
        "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in checks],
    }
    (out_dir / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # --- console report ----------------------------------------------------
    print("\n--- Pareto front " + "-" * 81)
    for row in front_rows:
        print(f"  [{row['front_position']:>2}] obj1 {row['obj1_forget_acc']:.4f}  "
              f"obj2 {row['obj2_utility_loss']:.4f}  obj3 {row['obj3_privacy_leakage']:.4f}  "
              f"n={row['n_actions']}  {row['operators'][:56]}")

    print("\n--- balanced candidates " + "-" * 74)
    if candidates["balanced"]:
        for c in candidates["balanced"]:
            print(f"  obj1 {c['obj1_forget_acc']:.4f}  obj2 {c['obj2_utility_loss']:.4f}  "
                  f"obj3 {c['obj3_privacy_leakage']:.4f}  front={c['on_final_front']}  "
                  f"{c['operators']}")
    else:
        print("  none met all three thresholds")
    for label, key in (("forgets well, utility 0.3-0.5", "near_miss_forget_costly"),
                       ("keeps utility, forget 0.5-0.8", "near_miss_utility_preserving")):
        print(f"  near-miss ({label}): {len(candidates[key])}")
        for c in candidates[key][:4]:
            print(f"      obj1 {c['obj1_forget_acc']:.4f}  obj2 {c['obj2_utility_loss']:.4f}  "
                  f"obj3 {c['obj3_privacy_leakage']:.4f}  {c['operators']}")

    print("\n--- operator usage " + "-" * 79)
    print(f"  gradient  {operators['gradient_frequency']}")
    print(f"  smoothing {operators['smoothing_frequency']}")
    print(f"  never selected: {operators['never_selected']}")

    print("\n--- checks " + "-" * 87)
    for name, passed, detail in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<46}{detail}")

    failed = [c for c in checks if not c[1]]
    print("\n" + "=" * 100)
    print(f"  slots / evaluated / cached   {len(evaluator.records)} / "
          f"{evaluator.evaluated} / {evaluator.cache_hits} "
          f"({evaluator.cache_hits / len(evaluator.records):.1%})")
    print(f"  successes / failures / NaN   {len(ok)} / {evaluator.failures} / {nan_count}")
    print(f"  runtime per individual       mean {runtime['mean']}s  "
          f"min {runtime['min']}s  max {runtime['max']}s")
    print(f"  wall clock                   {elapsed / 60:.1f} min")
    print(f"  Pareto front / fronts        {pareto['pareto_front_size']} / "
          f"{pareto['n_fronts_final']}  {pareto['final_front_sizes']}")
    print(f"  outputs                      {out_dir.relative_to(PROJECT_ROOT)}")
    print(f"  CHECKPOINT UNCHANGED         {hash_before == hash_after}")
    print("\nRESULT:", "PASS" if not failed else "FAIL")
    print("Pilot complete. Full NSGA-II experiment NOT started.")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
