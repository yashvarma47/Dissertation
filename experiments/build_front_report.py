"""Dissertation artifacts for the 50 x 100 search: plots, tables, statistics.

Reads what has already been measured and writes figures and CSV tables. No GPU,
no SEC calls, no re-evaluation -- every number here comes from
``results/nsga2/full_loss_kl/`` and, when it exists, the full-fidelity
re-evaluation in ``results/nsga2/full_loss_kl_fullfidelity/``.

The one analysis rule that matters here
---------------------------------------
The ``ln C`` cap bounds **f1 only**. f2 and f3 are uncapped, so a diverged
chromosome can record values up to ~1e34. Those rows are harmless to the search
(dominated on every axis, none reached the front) but they destroy any
correlation, mean or variance computed over the raw history -- the raw
all-evaluations ``corr(f2,f3)`` is +1.00000 purely because of them.

Every aggregate below therefore filters ``|f| > EXPLODED``, and each table says
how many rows it dropped. Nothing is silently discarded.

Run::

    .venv\\Scripts\\python.exe experiments/build_front_report.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.utils.config import PROJECT_ROOT  # noqa: E402

RUN = PROJECT_ROOT / "results" / "nsga2" / "full_loss_kl"
FULL = PROJECT_ROOT / "results" / "nsga2" / "full_loss_kl_fullfidelity"
OUT = PROJECT_ROOT / "results" / "analysis" / "full_loss_kl"

#: Above this an objective value is a numerical explosion, not a result.
EXPLODED = 10.0
#: ln(10): the uniform-predictor cross-entropy, and the f1 ceiling.
CAP = -2.302585092994046
#: Measured on the original model over the SEC's debug subsets.
ORIGINAL_FORGET_LOSS = 0.000857
ORIGINAL_RETAIN_LOSS = 0.001000
#: The retrained reference, for scale.
REFERENCE_S = 932.0

OBJ = ("obj1_forget_acc", "obj2_utility_loss", "obj3_privacy_leakage")
LABEL_SHORT = {
    "best_obj1_forget_acc": "$f_1$ (forgetting)",
    "best_obj2_utility_loss": "$f_2$ (retain loss)",
    "best_obj3_privacy_leakage": "$f_3$ (KL to reference)",
}
LABEL = {
    "obj1_forget_acc": r"$f_1 = -\min(L_f,\ \ln C)$",
    "obj2_utility_loss": r"$f_2 = L_r$",
    "obj3_privacy_leakage": r"$f_3 = \mathrm{KL}(P_r \| P)$",
}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def objectives(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([[float(r[k]) for k in OBJ] for r in rows])


def drop_exploded(A: np.ndarray) -> tuple[np.ndarray, int]:
    keep = (np.abs(A[:, 0]) < EXPLODED) & (A[:, 1] < EXPLODED) & (A[:, 2] < EXPLODED)
    return A[keep], int((~keep).sum())


def selectivity(A: np.ndarray, min_damage: float = 0.01) -> np.ndarray:
    """S = (L_f gained) / (L_r paid), for rows that actually moved.

    A tiny denominator makes the ratio noise divided by noise rather than an
    impressive result, so rows below ``min_damage`` retain cost are excluded.
    """
    gain = (-A[:, 0]) - ORIGINAL_FORGET_LOSS
    cost = A[:, 1] - ORIGINAL_RETAIN_LOSS
    keep = cost >= min_damage
    return gain[keep] / cost[keep]


# -- plots ------------------------------------------------------------------


def plot_fronts(front: list[dict[str, Any]], history: list[dict[str, Any]]) -> None:
    """The three pairwise projections of the Pareto front.

    All evaluations are drawn behind the front in grey so the front's position
    is visible as a boundary rather than as an unanchored scatter of 50 points.
    """
    F = objectives(front)
    H, dropped = drop_exploded(objectives([r for r in history if r["status"] == "ok"]))

    pairs = [(0, 1), (0, 2), (1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    for ax, (i, j) in zip(axes, pairs):
        ax.scatter(H[:, i], H[:, j], s=6, c="0.80", alpha=0.45,
                   label=f"all evaluations (n={len(H)})", rasterized=True)
        ax.scatter(F[:, i], F[:, j], s=42, c="#c0392b", edgecolors="black",
                   linewidths=0.5, zorder=3, label=f"Pareto front (n={len(F)})")
        r = np.corrcoef(F[:, i], F[:, j])[0, 1]
        ax.set_xlabel(LABEL[OBJ[i]])
        ax.set_ylabel(LABEL[OBJ[j]])
        ax.set_title(f"corr on front = {r:+.4f}")
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", fontsize=8, framealpha=0.9)

    fig.suptitle(
        "MED-US 50 x 100 NSGA-II: Pareto front projections  "
        f"(debug subsets; {dropped} diverged evaluations with |f| > {EXPLODED:g} excluded)",
        fontsize=11,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"pareto_fronts.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(generations: list[dict[str, Any]]) -> None:
    """Best-per-objective against generation.

    Shows what the search actually improved over 100 generations -- which, for
    this run, is almost entirely f3.
    """
    gens = [int(g["generation"]) for g in generations]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for key, colour in (("best_obj1_forget_acc", "#c0392b"),
                        ("best_obj2_utility_loss", "#2980b9"),
                        ("best_obj3_privacy_leakage", "#27ae60")):
        if key not in generations[0]:
            continue
        values = [float(g[key]) for g in generations]
        ax.plot(gens, values, label=LABEL_SHORT[key], color=colour, linewidth=1.6)
    ax.set_xlabel("generation")
    ax.set_ylabel("best objective value (minimised)")
    ax.set_title("Best value per objective by generation")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"convergence.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_selectivity(history: list[dict[str, Any]]) -> None:
    """Where selectivity actually lives, against the S = 1 line.

    S = 1 is indiscriminate damage. The mass of the distribution sitting on it
    is the finding; the tail above it is what a future search would target.
    """
    A, _ = drop_exploded(objectives([r for r in history if r["status"] == "ok"]))
    S = selectivity(A)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(S, bins=np.linspace(0, 4, 81), color="#7f8c8d", edgecolor="none")
    ax.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.6,
               label="S = 1: damage is indiscriminate")
    ax.axvline(float(np.median(S)), color="#2980b9", linestyle="-", linewidth=1.4,
               label=f"median = {np.median(S):.3f}")
    ax.set_xlabel(r"selectivity $S = \Delta L_f / \Delta L_r$")
    ax.set_ylabel("strategies")
    ax.set_title(f"Selectivity across {len(S)} evaluations  "
                 f"(best {S.max():.2f}; retrained reference $\\approx$ {REFERENCE_S:.0f})")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"selectivity.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


# -- tables -----------------------------------------------------------------


def table_front(front: list[dict[str, Any]]) -> None:
    rows = []
    for r in sorted(front, key=lambda r: float(r["obj1_forget_acc"])):
        f1 = float(r["obj1_forget_acc"])
        f2 = float(r["obj2_utility_loss"])
        gain, cost = (-f1) - ORIGINAL_FORGET_LOSS, f2 - ORIGINAL_RETAIN_LOSS
        rows.append({
            "front_position": r["front_position"],
            "f1": round(f1, 6),
            "f2": round(f2, 6),
            "f3": round(float(r["obj3_privacy_leakage"]), 6),
            "forget_loss": round(-f1, 6),
            "selectivity_S": round(gain / cost, 4) if cost >= 0.01 else "",
            "at_cap": int(abs(f1 - CAP) < 1e-5),
            "n_actions": r["n_actions"],
            "active_groups": r["active_groups"],
            "operators": r["operators"],
            "strategy": r["strategy"],
            "chromosome": r["chromosome"],
        })
    write(OUT / "table_pareto_front.csv", rows)


def table_balanced(front, history) -> None:
    def passes(r):
        return (float(r["obj1_forget_acc"]) <= -0.1873
                and float(r["obj2_utility_loss"]) <= 0.5
                and float(r["obj3_privacy_leakage"]) <= 0.5)

    rows = []
    for source, name in ((front, "front"),
                         ([r for r in history if r["status"] == "ok"], "all")):
        for r in source:
            if not passes(r):
                continue
            rows.append({
                "source": name,
                "f1": round(float(r["obj1_forget_acc"]), 6),
                "f2": round(float(r["obj2_utility_loss"]), 6),
                "f3": round(float(r["obj3_privacy_leakage"]), 6),
                "n_actions": r["n_actions"],
                "operators": r["operators"],
                "chromosome": r.get("chromosome", ""),
            })
    write(OUT / "table_balanced_candidates.csv",
          sorted(rows, key=lambda d: (d["source"] != "front", d["f3"])))


def table_statistics(front, history, generations) -> dict[str, Any]:
    ok = [r for r in history if r["status"] == "ok"]
    A_raw = objectives(ok)
    A, dropped = drop_exploded(A_raw)
    F = objectives(front)
    S_all, S_front = selectivity(A), selectivity(F)

    def corr(M):
        return {f"corr_{a}_{b}": round(float(np.corrcoef(M[:, i], M[:, j])[0, 1]), 5)
                for (i, a), (j, b) in
                (((0, "f1"), (1, "f2")), ((0, "f1"), (2, "f3")), ((1, "f2"), (2, "f3")))}

    stats = {
        "evaluations": {
            "slots": len(history),
            "ok": len(ok),
            "failed": len(history) - len(ok),
            "exploded_excluded": dropped,
            "explosion_threshold": EXPLODED,
            "max_f2_raw": float(A_raw[:, 1].max()),
            "max_f3_raw": float(A_raw[:, 2].max()),
        },
        "front": {
            "size": len(front),
            "f1_range": [float(F[:, 0].min()), float(F[:, 0].max())],
            "f2_range": [float(F[:, 1].min()), float(F[:, 1].max())],
            "f3_range": [float(F[:, 2].min()), float(F[:, 2].max())],
            **corr(F),
        },
        "all_evaluations_filtered": corr(A),
        "all_evaluations_raw_WARNING": {
            "note": "computed WITHOUT the explosion filter; shown only to "
                    "demonstrate how badly the outliers distort it",
            **corr(A_raw),
        },
        "cap_saturation": {
            "all_evaluations": int((np.abs(A_raw[:, 0] - CAP) < 1e-5).sum()),
            "all_evaluations_pct": round(
                100 * float((np.abs(A_raw[:, 0] - CAP) < 1e-5).mean()), 2),
            "front": int((np.abs(F[:, 0] - CAP) < 1e-5).sum()),
            "front_total": len(F),
        },
        "selectivity": {
            "all_evaluations": {
                "n": len(S_all),
                "best": round(float(S_all.max()), 4),
                "median": round(float(np.median(S_all)), 4),
                "mean": round(float(S_all.mean()), 4),
                "worst": round(float(S_all.min()), 4),
                **{f"n_ge_{t}": int((S_all >= t).sum()) for t in (1.0, 1.5, 2.0, 3.0)},
            },
            "front": {
                "n": len(S_front),
                "best": round(float(S_front.max()), 4),
                "median": round(float(np.median(S_front)), 4),
            },
            "retrained_reference_for_scale": REFERENCE_S,
        },
        "front_spacing_f1_f2_plane": spacing(F),
        "generations": len(generations),
    }
    (OUT / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def spacing(F: np.ndarray) -> dict[str, float]:
    ordered = F[np.argsort(F[:, 0])]
    d = np.linalg.norm(np.diff(ordered[:, :2], axis=0), axis=1)
    return {
        "mean": round(float(d.mean()), 5),
        "sd": round(float(d.std()), 5),
        "min": round(float(d.min()), 5),
        "max": round(float(d.max()), 5),
        "sd_over_mean": round(float(d.std() / d.mean()), 3),
    }


def table_operators(history) -> None:
    ok = [r for r in history if r["status"] == "ok"]
    A, _ = drop_exploded(objectives(ok))
    keep = [r for r in ok
            if abs(float(r[OBJ[0]])) < EXPLODED
            and float(r[OBJ[1]]) < EXPLODED and float(r[OBJ[2]]) < EXPLODED]
    gain = np.array([-float(r[OBJ[0]]) for r in keep]) - ORIGINAL_FORGET_LOSS
    cost = np.array([float(r[OBJ[1]]) for r in keep]) - ORIGINAL_RETAIN_LOSS
    usable = [(g / c, r) for g, c, r in zip(gain, cost, keep) if c >= 0.01]
    usable.sort(key=lambda x: -x[0])
    q = max(len(usable) // 4, 1)

    def freq(bucket):
        c: Counter[str] = Counter()
        for _, r in bucket:
            for name in set(r["operators"].split("|")):
                if name and name != "(none)":
                    c[name] += 1
        return c

    top, bottom = freq(usable[:q]), freq(usable[-q:])
    rows = [{
        "operator": n,
        "top_quartile": top[n],
        "bottom_quartile": bottom[n],
        "lift": round(top[n] / max(bottom[n], 1), 3),
    } for n in sorted(set(top) | set(bottom),
                      key=lambda n: -(top[n] / max(bottom[n], 1)))]
    write(OUT / "table_operator_selectivity.csv", rows)

    groups: Counter[str] = Counter()
    for _, r in usable[:q]:
        for g in r.get("active_groups", "").split("|"):
            if g:
                groups[g] += 1
    write(OUT / "table_layer_groups_top_quartile.csv",
          [{"layer_group": g, "count": c} for g, c in groups.most_common()])


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path.relative_to(PROJECT_ROOT)}  ({len(rows)} rows)")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    front = read_csv(RUN / "pareto_front.csv")
    history = read_csv(RUN / "evaluation_history.csv")
    generations = read_csv(RUN / "generations.csv")

    print("=" * 100)
    print("DISSERTATION ARTIFACTS -- 50 x 100 loss_kl search")
    print("=" * 100)
    print(f"  front {len(front)}   history {len(history)}   generations {len(generations)}")

    plot_fronts(front, history)
    plot_convergence(generations)
    plot_selectivity(history)
    print(f"  wrote 3 figures (png + pdf) to {OUT.relative_to(PROJECT_ROOT)}")

    table_front(front)
    table_balanced(front, history)
    table_operators(history)
    stats = table_statistics(front, history, generations)

    print("\n--- headline statistics " + "-" * 75)
    print(f"  front size            {stats['front']['size']}")
    print(f"  corr(f1,f2) on front  {stats['front']['corr_f1_f2']:+.5f}")
    print(f"  corr(f2,f3) on front  {stats['front']['corr_f2_f3']:+.5f}")
    print(f"  exploded excluded     {stats['evaluations']['exploded_excluded']} "
          f"(max raw f3 = {stats['evaluations']['max_f3_raw']:.3g})")
    print(f"  cap saturation        {stats['cap_saturation']['all_evaluations']} of "
          f"{stats['evaluations']['ok']} evaluations, "
          f"{stats['cap_saturation']['front']} of {stats['cap_saturation']['front_total']} on the front")
    s = stats["selectivity"]["all_evaluations"]
    print(f"  selectivity S         best {s['best']}  median {s['median']}  mean {s['mean']}")
    print(f"  front spacing sd/mean {stats['front_spacing_f1_f2_plane']['sd_over_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
