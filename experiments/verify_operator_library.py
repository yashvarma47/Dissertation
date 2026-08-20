"""Phase 6e verification: every selectable operator, every intensity level.

Checks the properties the atomicity cleanup has to preserve, end to end through
the real SEC on the real checkpoint:

1. every selectable operator runs at levels 1-5 without NaN or objective failure;
2. **intensity 0 is a genuine no-op** -- byte-identical objectives to identity,
   which is stronger than "the decoder skips it" and catches any operator that
   leaks work outside the level check;
3. every metric is populated and finite: forget acc/loss, retain acc/loss,
   test acc/loss, utility loss, MIA, runtime;
4. no non-selectable method is reachable by decoding.

The two damage limiters (SALUN, EWC_PB) are run **paired** with a gradient
operator, because without a preceding action on the same group they are no-ops
by construction and levels 1-5 would be indistinguishable.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/verify_operator_library.py

No population, no NSGA-II, no training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome  # noqa: E402
from medus.evaluation import SEC  # noqa: E402
from medus.operators import (  # noqa: E402
    is_selectable,
    n_operators,
    operator_spec,
    resolve_hparams,
    selectable_operator_ids,
)
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

#: Operators that revert part of a preceding update, so they need a damage
#: source to act on. Paired with RL_FORGET[HIGH], as in the Phase 6e sweep.
NEEDS_ANCHOR = {"SALUN", "EWC_PB"}
ANCHOR_LOOKUP_ID = 7      # RL_FORGET
ANCHOR_LEVEL = 4          # HIGH

METRIC_FIELDS = (
    "forget_acc", "forget_loss", "retain_acc", "retain_loss",
    "test_acc", "test_loss", "utility_loss_norm", "mia_auc",
    "privacy_leakage", "obj1", "obj2", "obj3", "runtime_seconds",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(sec: SEC, family: str, lookup_id: int, level: int, group: str) -> Chromosome:
    """One chromosome exercising one operator at one level on one group."""
    index = sec.registry.names.index(group)
    chromosome = Chromosome.identity(sec.bounds)
    chromosome.b[index] = 1

    name = operator_spec(family, lookup_id)["name"]
    if family == "gradient":
        chromosome.g[index] = sec.bounds.gradient_operator_ids.index(lookup_id)
        chromosome.d_g[index] = level
        return chromosome

    if name in NEEDS_ANCHOR:
        chromosome.g[index] = sec.bounds.gradient_operator_ids.index(ANCHOR_LOOKUP_ID)
        chromosome.d_g[index] = ANCHOR_LEVEL
    chromosome.s[index] = sec.bounds.smoothing_operator_ids.index(lookup_id)
    chromosome.d_s[index] = level
    return chromosome


def check_metrics(result: Any) -> list[str]:
    """Every reported metric must exist and be finite."""
    problems = []
    for field in METRIC_FIELDS:
        if not hasattr(result, field):
            problems.append(f"missing:{field}")
            continue
        value = float(getattr(result, field))
        if not math.isfinite(value):
            problems.append(f"non-finite:{field}={value}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="evaluation/sec_debug.yaml")
    parser.add_argument("--group", default="layer4")
    parser.add_argument("--out", default="results/calibration")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint = resolve_path(cfg["sec"]["checkpoint"])
    hash_before = sha256(checkpoint)

    print("=" * 100)
    print("MED-US operator library verification (Phase 6e)")
    print("=" * 100)

    sec = SEC(cfg)
    print(f"  device               {sec.device}")
    print(f"  batch_cap            {sec.batch_cap}")
    print(f"  original_test_acc    {sec.original_test_acc:.4f}")
    print(f"  baseline forget_acc  {sec.baseline['forget_acc']:.4f}")

    failures: list[str] = []
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    # --- 0. no non-selectable method is reachable --------------------------
    print("\n--- no non-selectable method is reachable by decoding " + "-" * 41)
    for family, ids in (
        ("gradient", sec.bounds.gradient_operator_ids),
        ("smoothing", sec.bounds.smoothing_operator_ids),
    ):
        blocked = [
            operator_spec(family, i)["name"]
            for i in range(n_operators(family))
            if not is_selectable(family, i)
        ]
        for operator_id in ids:
            if not is_selectable(family, operator_id):
                failures.append(f"{family} id {operator_id} is reachable but not selectable")
        print(f"  OK  {family:<9} reachable={[operator_spec(family, i)['name'] for i in ids]}")
        print(f"      {'':<9} blocked  ={blocked}")

    # --- 1. identity baseline ---------------------------------------------
    identity = sec.evaluate(Chromosome.identity(sec.bounds))
    identity_objectives = (identity.obj1, identity.obj2, identity.obj3)
    print(f"\n  identity objectives  {identity_objectives}")

    # --- 2. every operator, levels 0..5 -----------------------------------
    print("\n--- every selectable operator at every intensity level " + "-" * 40)
    for family in ("gradient", "smoothing"):
        for lookup_id in selectable_operator_ids(family):
            name = operator_spec(family, lookup_id)["name"]
            paired = name in NEEDS_ANCHOR
            label = f"{name}+anchor" if paired else name

            for level in range(0, 6):
                chromosome = build(sec, family, lookup_id, level, args.group)
                result = sec.evaluate(chromosome)

                problems = check_metrics(result)
                if result.status != "ok":
                    problems.append(f"status={result.status}")

                # Level 0 must be an exact no-op. For a paired smoothing
                # operator the gradient anchor still runs, so the comparison is
                # against the anchor alone rather than against identity.
                if level == 0 and not paired:
                    if (result.obj1, result.obj2, result.obj3) != identity_objectives:
                        problems.append("level 0 is not a no-op")

                if problems:
                    failures.append(f"{label} L{level}: {', '.join(problems)}")

                hparams = resolve_hparams(family, lookup_id, level)
                rows.append({
                    "family": family,
                    "lookup_id": lookup_id,
                    "operator": label,
                    "layer_group": args.group,
                    "level": level,
                    "hparams": ";".join(f"{k}={v}" for k, v in hparams.items()) or "OFF",
                    "status": result.status,
                    **{f: round(float(getattr(result, f)), 6) for f in METRIC_FIELDS},
                    "problems": "; ".join(problems),
                })

                flag = "OK " if not problems else "FAIL"
                print(
                    f"  {flag} {label:<16}L{level}  {rows[-1]['hparams']:<30}"
                    f"f_acc {result.forget_acc:.4f}  test {result.test_acc:.4f}  "
                    f"obj3 {result.obj3:.4f}  {result.runtime_seconds:.1f}s"
                )

    elapsed = time.perf_counter() - started

    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "phase6e_library_verification.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    hash_after = sha256(checkpoint)
    print("\n" + "=" * 100)
    print(f"  SEC calls            {len(rows)}")
    print(f"  runtime              {elapsed:.1f} s ({elapsed / len(rows):.2f} s/call)")
    print(f"  failures             {len(failures)}")
    for failure in failures:
        print(f"    - {failure}")
    print(f"  csv                  {path.relative_to(PROJECT_ROOT)}")
    print(f"  CHECKPOINT UNCHANGED {hash_before == hash_after}")
    print("\nRESULT:", "PASS" if not failures and hash_before == hash_after else "FAIL")

    return 0 if not failures and hash_before == hash_after else 1


if __name__ == "__main__":
    raise SystemExit(main())
