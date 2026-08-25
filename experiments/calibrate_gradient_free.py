"""Measure what each level of each gradient-free operator actually does.

The ten operators were added with hand-guessed intensity ladders. Guessed
ladders fail in two ways and both waste a search: if every level destroys the
model, all five rungs read the same; if every level is too gentle, the search
cannot tell them apart from the identity chromosome. Phase 6b hit exactly this
with GA, which moved forget accuracy by nothing at LOW.

This runs each operator alone, at each level, on each layer group, through the
real SEC on the real checkpoint -- so the numbers are the ones the search will
see.

What it reports, per (operator, level, group):

``forget_acc`` / ``test_acc``   how much was forgotten, how much survived
``forget_loss`` / ``retain_loss``  the raw quantities behind f1 and f2
``S``                          (forget loss gained) / (retain loss paid)

``S`` is the number this whole direction turns on. S = 1 means the operator
damages the forget set and the retain set equally, which is what the previous
library did at full fidelity. S > 1 means it is genuinely selective.

Because these operators do no forward-backward passes, the cost here is almost
entirely measurement, so the full sweep is minutes rather than hours.

Run::

    .venv\\Scripts\\python.exe experiments/calibrate_gradient_free.py
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome  # noqa: E402
from medus.evaluation import SEC  # noqa: E402
from medus.operators import selectable_operator_ids, selectable_operators  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

#: Measured on the untouched original over the debug subsets.
ORIGINAL_FORGET_LOSS = 0.000857
ORIGINAL_RETAIN_LOSS = 0.001000
#: Below this the model barely moved, so S is noise divided by noise.
MIN_RETAIN_DAMAGE = 0.005


def single_action(sec: SEC, channel: str, gene: int, level: int, group_index: int) -> Chromosome:
    """A chromosome that fires exactly one operator on exactly one group."""
    chromosome = Chromosome.identity(sec.bounds)
    chromosome.b[group_index] = 1
    if channel == "gradient":
        chromosome.g[group_index] = gene
        chromosome.d_g[group_index] = level
    else:
        chromosome.s[group_index] = gene
        chromosome.d_s[group_index] = level
    return chromosome


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="evaluation/sec_debug.yaml")
    parser.add_argument(
        "--groups", default="layer2,layer4,fc",
        help="Comma-separated layer groups to sweep. Early, late and head give "
             "the range without paying for all six.",
    )
    parser.add_argument("--out", default="results/calibration/gradient_free.csv")
    parser.add_argument(
        "--operators", default="",
        help="Comma-separated operator names to sweep. Empty = all ten. Use it "
             "to re-check only the ladders that changed.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["sec"]["objective_mode"] = "loss_kl"
    cfg["sec"]["forget_loss_cap"] = 2.302585092994046
    cfg["sec"]["reference_checkpoint"] = (
        "results/checkpoints/cifar10_resnet18_seed42_retain_dr_best.pt"
    )

    print("=" * 100)
    print("GRADIENT-FREE INTENSITY CALIBRATION")
    print("=" * 100)
    sec = SEC(cfg)
    names = list(sec.registry.names)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    print(f"  device {sec.device}   groups {groups}")

    channels = {
        "gradient": list(zip(selectable_operator_ids("gradient"),
                             selectable_operators("gradient"))),
        "smoothing": list(zip(selectable_operator_ids("smoothing"),
                              selectable_operators("smoothing"))),
    }
    # The gene index must stay the position in the FULL selectable tuple, so
    # filtering happens at execution time rather than by shrinking the lists.
    wanted = {n.strip() for n in args.operators.split(",") if n.strip()}
    total = sum(
        1 for v in channels.values() for _, n in v if not wanted or n in wanted
    ) * 5 * len(groups)
    print(f"  {total} evaluations to run\n")

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    done = 0

    for channel, operators in channels.items():
        for gene, (lookup_id, name) in enumerate(operators):
            if wanted and name not in wanted:
                continue
            print(f"--- {name} ({channel} channel, lookup id {lookup_id}) " + "-" * 40)
            for group_name in groups:
                gi = names.index(group_name)
                line = []
                for level in range(1, 6):
                    result = sec.evaluate(single_action(sec, channel, gene, level, gi))
                    done += 1
                    gain = -result.obj1 - ORIGINAL_FORGET_LOSS
                    cost = result.obj2 - ORIGINAL_RETAIN_LOSS
                    s = gain / cost if cost >= MIN_RETAIN_DAMAGE else float("nan")
                    rows.append({
                        "operator": name, "channel": channel, "lookup_id": lookup_id,
                        "group": group_name, "level": level,
                        "status": result.status,
                        "forget_acc": round(result.forget_acc, 4),
                        "test_acc": round(result.test_acc, 4),
                        "forget_loss": round(-result.obj1, 6),
                        "retain_loss": round(result.obj2, 6),
                        "kl": round(result.obj3, 6),
                        "selectivity_S": round(s, 4) if s == s else "",
                        "runtime_s": round(result.runtime_seconds, 3),
                    })
                    line.append(
                        f"L{level} f_acc {result.forget_acc:.3f} t_acc {result.test_acc:.3f}"
                        f" S {s:5.2f}" if s == s else
                        f"L{level} f_acc {result.forget_acc:.3f} t_acc {result.test_acc:.3f}"
                        f" S   -- "
                    )
                print(f"  {group_name:<8} " + " | ".join(line), flush=True)

    elapsed = time.perf_counter() - started
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"  {done} evaluations in {elapsed/60:.1f} min "
          f"({elapsed/max(done,1):.2f} s each)")

    usable = [r for r in rows if r["selectivity_S"] != ""]
    if usable:
        values = [float(r["selectivity_S"]) for r in usable]
        print(f"\n  SELECTIVITY over {len(usable)} moving evaluations:")
        print(f"    best {max(values):.3f}   median {statistics.median(values):.3f}"
              f"   mean {statistics.mean(values):.3f}")
        print(f"    S >= 1.2 : {sum(1 for v in values if v >= 1.2)} of {len(values)}")
        print("\n  TOP 10 BY SELECTIVITY:")
        for r in sorted(usable, key=lambda d: -float(d["selectivity_S"]))[:10]:
            print(f"    S {float(r['selectivity_S']):6.3f}  {r['operator']:<13}"
                  f" {r['group']:<8} L{r['level']}  "
                  f"f_acc {r['forget_acc']:.3f} t_acc {r['test_acc']:.3f}")

    print("\n  LADDER HEALTH (does the level actually change anything?)")
    print(f"  {'operator':<14}{'group':<9}  forget_acc across levels 1-5")
    for channel, operators in channels.items():
        for _, name in operators:
            for group_name in groups:
                seq = [r for r in rows if r["operator"] == name and r["group"] == group_name]
                accs = [r["forget_acc"] for r in sorted(seq, key=lambda d: d["level"])]
                spread = max(accs) - min(accs) if accs else 0.0
                flag = ""
                if spread < 0.02:
                    flag = "  <- FLAT: levels do nothing"
                elif min(accs) < 0.15:
                    flag = "  <- destroys the model at the top"
                print(f"  {name:<14}{group_name:<9}  "
                      + " ".join(f"{a:.3f}" for a in accs) + flag)

    print(f"\n  wrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
