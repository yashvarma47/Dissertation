"""Phase 7: NSGA-II smoke test.

Proves the search plumbing works end to end -- chromosome generation, decoding
through the final Phase 6e atomic lookup table, SEC evaluation, non-dominated
sorting, and output. It is **not** the experiment: 8 individuals over 2
generations cannot say anything about the Pareto front, and this script prints
that warning next to its own results so the numbers are not mistaken for
findings.

Ten checks are asserted, matching the Phase 7 brief::

    1  chromosomes generated correctly (valid genes, right length)
    2  gene indices map to the correct lookup-table operator IDs
    3  no non-selectable method is reachable
    4  SEC runs successfully for every individual
    5  all three objectives finite
    6  no NaN, no failed evaluations
    7  Pareto front saved
    8  population history saved
    9  runtime per individual logged
    10 level 0 / no-op behaviour still valid

Run from the project root::

    .venv\\Scripts\\python.exe experiments/run_nsga2_smoke.py

Stops after the smoke test. Does not start the full search.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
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
    crowding_distance,
    fast_non_dominated_sort,
)
from medus.operators import is_selectable, n_operators, operator_spec  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from medus.utils.seeding import seed_everything  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Checks:
    """Collect pass/fail results so every check is reported, not just the first."""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def record(self, name: str, passed: bool, detail: str = "") -> bool:
        self.results.append((name, passed, detail))
        return passed

    @property
    def failed(self) -> list[tuple[str, bool, str]]:
        return [r for r in self.results if not r[1]]

    def report(self) -> None:
        print("\n" + "=" * 100)
        print("PHASE 7 SMOKE-TEST CHECKS")
        print("=" * 100)
        for name, passed, detail in self.results:
            print(f"  {'PASS' if passed else 'FAIL'}  {name:<52}{detail}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="search/nsga2_smoke.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    search_cfg = cfg["search"]
    checks = Checks()

    checkpoint = resolve_path(cfg["sec"]["checkpoint"])
    hash_before = sha256(checkpoint)

    seed_everything(int(search_cfg["seed"]), deterministic=False)

    print("=" * 100)
    print("MED-US NSGA-II SMOKE TEST (Phase 7)")
    print("=" * 100)
    print("  NOTE: this is a plumbing test, not an experiment. The population and")
    print("  generation counts are far too small for the Pareto front to mean")
    print("  anything -- do not read operator conclusions from these numbers.")
    print()

    sec = SEC(cfg)
    bounds = sec.bounds

    print(f"  device                 {sec.device}")
    print(f"  checkpoint             {checkpoint.name}")
    print(f"  eval sizes             {sec.loaders.sizes()}")
    print(f"  batch_cap              {sec.batch_cap}")
    print(f"  original_test_acc      {sec.original_test_acc:.4f}")
    print(f"  baseline forget_acc    {sec.baseline['forget_acc']:.4f}")
    print(f"  layer groups (L)       {bounds.n_groups}  {sec.registry.names}")
    print(f"  gradient operators     {list(bounds.gradient_operator_ids)}")
    print(f"  smoothing operators    {list(bounds.smoothing_operator_ids)}")
    print(f"  population / gens      {search_cfg['population_size']} / {search_cfg['generations']}")

    # ---- check 2 + 3: gene -> lookup ID mapping, and reachability ----------
    expected_gradient = (0, 1, 3, 6, 7)
    expected_smoothing = (1, 2, 4, 5, 6)
    checks.record(
        "2. gene indices map to correct lookup IDs",
        bounds.gradient_operator_ids == expected_gradient
        and bounds.smoothing_operator_ids == expected_smoothing,
        f"g={list(bounds.gradient_operator_ids)} s={list(bounds.smoothing_operator_ids)}",
    )

    blocked = {
        family: [
            operator_spec(family, i)["name"]
            for i in range(n_operators(family))
            if not is_selectable(family, i)
        ]
        for family in ("gradient", "smoothing")
    }
    all_selectable = all(
        is_selectable(family, operator_id)
        for family, ids in (
            ("gradient", bounds.gradient_operator_ids),
            ("smoothing", bounds.smoothing_operator_ids),
        )
        for operator_id in ids
    )
    checks.record(
        "3a. no non-selectable operator in the search space",
        all_selectable,
        f"blocked: {blocked['gradient'] + blocked['smoothing']}",
    )

    # ---- run --------------------------------------------------------------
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
    )
    algorithm = NSGA2(bounds=bounds, config=config, evaluate=evaluator)

    # ---- check 1 + 10 on the initial population, before it is consumed ----
    probe = algorithm.initial_population()
    valid = True
    for chromosome in probe:
        try:
            chromosome.validate()
        except ValueError:
            valid = False
    checks.record(
        "1. chromosomes generated correctly",
        valid and all(c.bounds.n_genes == 5 * bounds.n_groups for c in probe),
        f"{len(probe)} individuals, {bounds.n_genes} genes each",
    )
    checks.record(
        "10a. identity chromosome decodes to zero actions",
        decode(Chromosome.identity(bounds), sec.registry.names).is_no_op,
        "seeded as individual 0",
    )

    print("\n--- running " + "-" * 86)

    def on_generation(generation: int, population, objectives) -> None:
        fronts = fast_non_dominated_sort(objectives)
        best = [round(min(c), 4) for c in zip(*objectives)]
        print(
            f"  gen {generation}: pop {len(population)}  fronts {[len(f) for f in fronts]}  "
            f"best (obj1,obj2,obj3) {tuple(best)}  "
            f"evaluated {evaluator.evaluated}  cached {evaluator.cache_hits}"
        )

    started = time.perf_counter()
    result = algorithm.run(on_generation=on_generation)
    elapsed = time.perf_counter() - started

    # ---- checks 3b, 4, 5, 6, 9, 10b on what actually happened -------------
    used_operators = {
        name
        for record in evaluator.records
        if not record.cached
        for name in record.operators.split("|")
        if name and name != "(none)"
    }
    forbidden = used_operators & {"RL", "L1_SPARSE", "BE", "AMUN", "FF"}
    checks.record(
        "3b. no non-selectable method was executed",
        not forbidden,
        f"used: {sorted(used_operators)}" if not forbidden else f"LEAKED: {forbidden}",
    )

    ran = [r for r in evaluator.records if not r.cached]
    ok = [r for r in ran if r.status == "ok"]
    checks.record(
        "4. SEC ran successfully for every individual",
        len(ok) == len(ran) and len(ran) > 0,
        f"{len(ok)}/{len(ran)} ok",
    )

    finite = all(
        math.isfinite(r.obj1) and math.isfinite(r.obj2) and math.isfinite(r.obj3)
        for r in evaluator.records
    )
    checks.record(
        "5. all three objectives finite for every individual",
        finite,
        f"{len(evaluator.records)} evaluations incl. cache hits",
    )
    checks.record(
        "6. no NaN and no failed evaluations",
        finite and evaluator.failures == 0,
        f"failures={evaluator.failures}",
    )

    runtimes = evaluator.runtime_summary()
    checks.record(
        "9. runtime logged per individual",
        runtimes["n"] == len(ran) and runtimes["min"] > 0.0,
        f"mean {runtimes['mean']}s  range {runtimes['min']}-{runtimes['max']}s",
    )

    # Level 0 / no-op: the identity individual must reproduce the SEC baseline.
    identity_key = decode(Chromosome.identity(bounds), sec.registry.names).canonical_key()
    identity_records = [r for r in evaluator.records if r.canonical_key == identity_key]
    identity_ok = bool(identity_records) and all(
        r.obj1 == 1.0 and r.obj2 == 0.0 and r.n_actions == 0 for r in identity_records
    )
    checks.record(
        "10b. level-0 / no-op individual matches the baseline",
        identity_ok,
        (f"obj1={identity_records[0].obj1} obj2={identity_records[0].obj2} "
         f"seen {len(identity_records)}x") if identity_records else "identity never evaluated",
    )

    # ---- outputs ----------------------------------------------------------
    out_dir = resolve_path(search_cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    history_path = evaluator.write_history(out_dir / "evaluation_history.csv")

    front_indices = result.pareto_front()
    front_rows = []
    for rank_position, index in enumerate(front_indices):
        chromosome = result.population[index]
        strategy = decode(chromosome, sec.registry.names)
        front_rows.append({
            "front_position": rank_position,
            "canonical_key": strategy.canonical_key(),
            "obj1_forget_acc": round(result.objectives[index][0], 6),
            "obj2_utility_loss": round(result.objectives[index][1], 6),
            "obj3_privacy_leakage": round(result.objectives[index][2], 6),
            "crowding_distance": (
                "inf" if math.isinf(result.distance[index])
                else round(result.distance[index], 6)
            ),
            "n_actions": len(strategy.actions),
            "active_groups": "|".join(strategy.active_groups),
            "operators": "|".join(a.operator_name for a in strategy.actions) or "(none)",
            "strategy": " ; ".join(a.describe() for a in strategy.actions) or "identity",
            "chromosome": " ".join(str(g) for g in chromosome.to_vector().tolist()),
        })

    front_path = out_dir / "pareto_front.csv"
    with front_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(front_rows[0]))
        writer.writeheader()
        writer.writerows(front_rows)

    generations_path = out_dir / "generations.csv"
    generation_rows = [record.to_dict() for record in result.history]
    for row in generation_rows:
        row["front_sizes"] = "|".join(str(s) for s in row["front_sizes"])
    with generations_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(generation_rows[0]))
        writer.writeheader()
        writer.writerows(generation_rows)

    final_population = []
    for index, chromosome in enumerate(result.population):
        strategy = decode(chromosome, sec.registry.names)
        final_population.append({
            "index": index,
            "rank": result.rank[index],
            "obj1_forget_acc": round(result.objectives[index][0], 6),
            "obj2_utility_loss": round(result.objectives[index][1], 6),
            "obj3_privacy_leakage": round(result.objectives[index][2], 6),
            "n_actions": len(strategy.actions),
            "operators": "|".join(a.operator_name for a in strategy.actions) or "(none)",
            "chromosome": " ".join(str(g) for g in chromosome.to_vector().tolist()),
        })
    population_path = out_dir / "final_population.csv"
    with population_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(final_population[0]))
        writer.writeheader()
        writer.writerows(final_population)

    columns = list(zip(*result.objectives))
    summary: dict[str, Any] = {
        "phase": "7 - NSGA-II smoke test",
        "warning": (
            "Plumbing test only. Population and generation counts are far too "
            "small for the Pareto front to be meaningful."
        ),
        "config": {
            "config_file": args.config,
            "population_size": config.population_size,
            "generations": config.generations,
            "seed": config.seed,
            "crossover_probability": config.crossover_probability,
            "mutation_probability": algorithm.mutation_probability,
            "p_active": config.p_active,
            "cache_objectives": evaluator.cache_objectives,
            "dataset": "cifar10",
            "model": "resnet18",
            "checkpoint": str(checkpoint.name),
            "batch_cap": sec.batch_cap,
            "eval_sizes": sec.loaders.sizes(),
        },
        "search_space": {
            "n_groups": bounds.n_groups,
            "gradient_operator_ids": list(bounds.gradient_operator_ids),
            "smoothing_operator_ids": list(bounds.smoothing_operator_ids),
            "blocked_operators": blocked,
            "n_genes": bounds.n_genes,
        },
        "counts": {
            "individuals_evaluated": evaluator.evaluated,
            "cache_hits": evaluator.cache_hits,
            "total_individual_slots": len(evaluator.records),
            "unique_strategies": evaluator.cache_size,
            "successes": len(ok),
            "failures": evaluator.failures,
            "generations_run": config.generations,
        },
        "objectives": {
            name: {"best": round(min(column), 6), "worst": round(max(column), 6)}
            for name, column in zip(OBJECTIVE_NAMES, columns)
        },
        "runtime": {**runtimes, "wall_clock_total": round(elapsed, 2)},
        "pareto_front": {
            "size": len(front_indices),
            "saved": str(front_path.relative_to(PROJECT_ROOT)),
        },
        "outputs": {
            "pareto_front": str(front_path.relative_to(PROJECT_ROOT)),
            "evaluation_history": str(history_path.relative_to(PROJECT_ROOT)),
            "generations": str(generations_path.relative_to(PROJECT_ROOT)),
            "final_population": str(population_path.relative_to(PROJECT_ROOT)),
        },
        "checkpoint_sha256_before": hash_before,
    }

    checks.record("7. Pareto front saved", front_path.exists() and len(front_rows) > 0,
                  f"{len(front_rows)} individuals -> {front_path.name}")
    checks.record("8. population history saved",
                  history_path.exists() and generations_path.exists()
                  and population_path.exists(),
                  f"{len(evaluator.records)} rows -> {history_path.name}")

    hash_after = sha256(checkpoint)
    summary["checkpoint_sha256_after"] = hash_after
    summary["checkpoint_unchanged"] = hash_before == hash_after
    checks.record("11. original checkpoint unchanged", hash_before == hash_after,
                  hash_after[:16])

    summary["checks"] = [
        {"name": name, "passed": passed, "detail": detail}
        for name, passed, detail in checks.results
    ]
    summary_path = out_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- report -----------------------------------------------------------
    print("\n--- Pareto front (final generation) " + "-" * 63)
    for row in front_rows:
        print(f"  [{row['front_position']}] obj1 {row['obj1_forget_acc']:.4f}  "
              f"obj2 {row['obj2_utility_loss']:.4f}  obj3 {row['obj3_privacy_leakage']:.4f}  "
              f"{row['operators']}")

    checks.report()

    print("\n" + "=" * 100)
    print(f"  individuals evaluated  {evaluator.evaluated} "
          f"(+{evaluator.cache_hits} cache hits = {len(evaluator.records)} slots)")
    print(f"  unique strategies      {evaluator.cache_size}")
    print(f"  successes / failures   {len(ok)} / {evaluator.failures}")
    print(f"  runtime per individual mean {runtimes['mean']}s  "
          f"min {runtimes['min']}s  max {runtimes['max']}s")
    print(f"  wall clock             {elapsed:.1f}s")
    print(f"  Pareto front size      {len(front_indices)}")
    print(f"  outputs                {out_dir.relative_to(PROJECT_ROOT)}")
    print(f"  CHECKPOINT UNCHANGED   {hash_before == hash_after}")
    print("\nRESULT:", "PASS" if not checks.failed else "FAIL")
    print("Phase 7 smoke test complete. Full NSGA-II search NOT started.")

    return 0 if not checks.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
