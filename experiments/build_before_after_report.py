"""Phase 6e: before/after calibration comparison report.

Pure reporting. Reads the saved calibration sweeps in ``results/calibration/``
and the live lookup table, and emits a comparison of the intensity ladders and
measured metrics before and after the atomicity cleanup. **No SEC calls, no
training, no NSGA-II** -- every number is taken from a file that was written
when the measurement was actually made.

What "before" means here
------------------------
Precisely: the state of ``configs/operators/lookup.yaml`` **immediately before
Phase 6e**. Three cases, kept distinct because conflating them would overstate
what changed:

``retained``      the operator was audited as already atomic and its ladder was
                  carried over untouched. The script *verifies* this rather than
                  assuming it: the recorded before-ladder is asserted equal to
                  the live one, so a silent edit would fail the run.
``predecessor``   the operator replaces a demoted composite entry. The before
                  values are that predecessor's ladder -- a different operator,
                  and for L1 a different parameterisation entirely, so the
                  comparison is of ladders, not of like-for-like numbers.
``none``          newly added; there is no before value and none is invented.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/build_before_after_report.py
"""

from __future__ import annotations

import csv
import html
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.operators import operator_spec, resolve_hparams  # noqa: E402
from medus.utils.config import PROJECT_ROOT, resolve_path  # noqa: E402

CALIB = PROJECT_ROOT / "results" / "calibration"

LEVEL_NAMES = {
    0: "OFF", 1: "VERY_LOW", 2: "LOW", 3: "MEDIUM", 4: "HIGH", 5: "VERY_HIGH",
}

# ---------------------------------------------------------------------------
# The ladders as they stood immediately before Phase 6e.
# ---------------------------------------------------------------------------
#: Operators audited as already atomic. Their ladders were carried over
#: untouched -- asserted below, not assumed.
RETAINED_BEFORE: dict[tuple[str, int], list[dict[str, Any]]] = {
    ("gradient", 0): [  # GA -- calibrated Phase 6b
        {"lr": 0.3, "epochs": 1}, {"lr": 0.4, "epochs": 1}, {"lr": 0.1, "epochs": 3},
        {"lr": 0.5, "epochs": 1}, {"lr": 1.0, "epochs": 1},
    ],
    ("gradient", 1): [  # FT -- calibrated Phase 6b
        {"lr": 0.1, "epochs": 1}, {"lr": 0.3, "epochs": 1}, {"lr": 0.3, "epochs": 5},
        {"lr": 1.0, "epochs": 5}, {"lr": 1.5, "epochs": 1},
    ],
    ("gradient", 3): [  # BS -- calibrated Phase 6d Wave 1
        {"lr": 0.005, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.007, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.01, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.02, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.03, "epochs": 1, "fgsm_eps": 0.1},
    ],
    ("gradient", 6): [  # NEGGRAD_PLUS -- calibrated Phase 6d Wave 2
        {"alpha": 0.5, "lr": 0.3, "epochs": 1},
        {"alpha": 0.5, "lr": 0.5, "epochs": 1},
        {"alpha": 0.9, "lr": 1.0, "epochs": 1},
        {"alpha": 0.7, "lr": 1.0, "epochs": 1},
        {"alpha": 0.5, "lr": 1.0, "epochs": 1},
    ],
    ("smoothing", 1): [  # SALUN -- calibrated Phase 6d Wave 2
        {"mask_ratio": 0.9}, {"mask_ratio": 0.7}, {"mask_ratio": 0.5},
        {"mask_ratio": 0.3}, {"mask_ratio": 0.1},
    ],
    ("smoothing", 2): [  # WFISHER -- calibrated Phase 6d Wave 2
        {"alpha": 10.0}, {"alpha": 30.0}, {"alpha": 50.0},
        {"alpha": 70.0}, {"alpha": 85.0},
    ],
    ("smoothing", 4): [  # WNOISE -- calibrated Phase 6c (relative sigma)
        {"sigma": 0.5}, {"sigma": 0.75}, {"sigma": 1.0},
        {"sigma": 1.5}, {"sigma": 2.0},
    ],
}

#: Operators replacing a demoted composite entry. The before values belong to
#: the PREDECESSOR, which is a different operator -- noted in every output.
PREDECESSOR_BEFORE: dict[tuple[str, int], dict[str, Any]] = {
    ("gradient", 7): {  # RL_FORGET replaces composite RL (gradient id 2)
        "name": "RL",
        "note": "composite RL: random-label pass over D_f + true-label pass over D_r",
        "levels": [
            {"lr": 0.01, "epochs": 1}, {"lr": 0.03, "epochs": 1},
            {"lr": 0.1, "epochs": 1}, {"lr": 0.3, "epochs": 1},
            {"lr": 0.7, "epochs": 1},
        ],
    },
    ("smoothing", 5): {  # L1_SHRINK replaces composite L1_SPARSE (smoothing id 0)
        "name": "L1_SPARSE",
        "note": "composite l1-sparse: retain cross-entropy + L1 penalty, descended by SGD",
        "levels": [
            {"alpha": 1.0e-3, "lr": 0.1, "epochs": 1},
            {"alpha": 2.0e-3, "lr": 0.1, "epochs": 1},
            {"alpha": 3.0e-3, "lr": 0.1, "epochs": 1},
            {"alpha": 5.0e-3, "lr": 0.1, "epochs": 1},
            {"alpha": 7.0e-3, "lr": 0.1, "epochs": 1},
        ],
    },
}

#: Newly added, no predecessor.
NEW_OPERATORS = {("smoothing", 6)}  # EWC_PB

SELECTABLE = [
    ("gradient", 0), ("gradient", 1), ("gradient", 3),
    ("gradient", 6), ("gradient", 7),
    ("smoothing", 1), ("smoothing", 2), ("smoothing", 4),
    ("smoothing", 5), ("smoothing", 6),
]

#: Parameter -> human-readable type. Keyed by (operator, parameter) where the
#: same symbol means different things in different operators.
PARAM_TYPES = {
    ("*", "lr"): "learning rate",
    ("*", "epochs"): "epoch count",
    ("BS", "fgsm_eps"): "FGSM epsilon (pixel units, [0,1])",
    ("NEGGRAD_PLUS", "alpha"): "retain/forget balance weight",
    ("WFISHER", "alpha"): "perturbation scale",
    ("L1_SPARSE", "alpha"): "L1 penalty weight",
    ("SALUN", "mask_ratio"): "fraction of weights kept",
    ("WNOISE", "sigma"): "noise scale (multiples of tensor std)",
    ("L1_SHRINK", "strength"): "shrink threshold (multiples of tensor std)",
    ("EWC_PB", "lambda"): "pull-back strength",
    ("EWC_PB", "fisher_quantile"): "Fisher normalisation scale (quantile)",
}


def param_type(operator: str, parameter: str, predecessor: str | None = None) -> str:
    """Resolve a parameter's semantic type.

    ``predecessor`` matters for the replaced operators: ``alpha`` on an
    ``L1_SHRINK`` row is a *before* value belonging to ``L1_SPARSE``, where it
    means the L1 penalty weight. Looking it up under ``L1_SHRINK`` would report
    it as untyped and lose exactly the detail that makes the two ladders
    incomparable.
    """
    for key in ((operator, parameter), (predecessor, parameter), ("*", parameter)):
        if key[0] is not None and key in PARAM_TYPES:
            return PARAM_TYPES[key]
    return "n/a"


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


# ---------------------------------------------------------------------------
# 1. Parameter comparison
# ---------------------------------------------------------------------------

def build_parameter_rows() -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    problems: list[str] = []

    for family, lookup_id in SELECTABLE:
        spec = operator_spec(family, lookup_id)
        code = spec["name"]
        full_name = " ".join(str(spec["full_name"]).split()).split(" -- ")[0]

        predecessor = None
        if (family, lookup_id) in RETAINED_BEFORE:
            status, before_levels, before_source = (
                "retained",
                RETAINED_BEFORE[(family, lookup_id)],
                "same operator, ladder carried over unchanged",
            )
        elif (family, lookup_id) in PREDECESSOR_BEFORE:
            entry = PREDECESSOR_BEFORE[(family, lookup_id)]
            status, before_levels = "predecessor", entry["levels"]
            before_source = f"predecessor {entry['name']} ({entry['note']})"
            predecessor = entry["name"]
        else:
            status, before_levels, before_source = "new", None, "none - newly added operator"

        for level in range(0, 6):
            if level == 0:
                rows.append({
                    "operator_code": code,
                    "operator_name": full_name,
                    "family": family,
                    "lookup_id": lookup_id,
                    "level": 0,
                    "level_name": "OFF",
                    "parameter": "n/a",
                    "parameter_type": "n/a",
                    "before_value": "OFF (no operation)",
                    "after_value": "OFF (no operation)",
                    "changed": "no",
                    "before_source": before_source,
                })
                continue

            after = resolve_hparams(family, lookup_id, level)
            before = before_levels[level - 1] if before_levels else {}

            for parameter in sorted(set(before) | set(after)):
                before_value = before.get(parameter)
                after_value = after.get(parameter)

                if status == "new":
                    changed = "n/a - new operator"
                elif parameter not in before:
                    changed = "new parameter"
                elif parameter not in after:
                    changed = "parameter removed"
                elif float(before_value) == float(after_value):
                    changed = "no"
                else:
                    changed = "yes"

                rows.append({
                    "operator_code": code,
                    "operator_name": full_name,
                    "family": family,
                    "lookup_id": lookup_id,
                    "level": level,
                    "level_name": LEVEL_NAMES[level],
                    "parameter": parameter,
                    "parameter_type": param_type(code, parameter, predecessor),
                    "before_value": fmt(before_value) if status != "new" else "n/a",
                    "after_value": fmt(after_value),
                    "changed": changed,
                    "before_source": before_source,
                })

        # Verify the "retained" claim instead of asserting it in prose only.
        if status == "retained":
            for level in range(1, 6):
                live = resolve_hparams(family, lookup_id, level)
                if {k: float(v) for k, v in live.items()} != {
                    k: float(v) for k, v in before_levels[level - 1].items()
                }:
                    problems.append(
                        f"{code} level {level} is marked retained but the live "
                        f"ladder differs: before={before_levels[level - 1]} "
                        f"after={live}"
                    )

    return rows, problems


# ---------------------------------------------------------------------------
# 2. Metric comparison
# ---------------------------------------------------------------------------

METRIC_OUT = [
    "comparison", "operator_version", "role", "atomic", "selectable",
    "layer_group", "level", "level_name", "hparams",
    "forget_acc", "forget_loss", "retain_acc", "test_acc",
    "utility_loss_norm", "mia_auc", "privacy_leakage",
    "runtime_seconds", "status", "nan_or_failure", "source_file", "source_pass",
]


def load(filename: str) -> list[dict[str, str]]:
    path = CALIB / filename
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_file"] = filename
    return rows


def to_metric_row(
    source: dict[str, str], comparison: str, version: str,
    role: str, atomic: str, selectable: str, level: int,
) -> dict[str, Any]:
    def number(field: str) -> str:
        value = source.get(field, "")
        return "" if value in ("", None) else f"{float(value):.6f}"

    status = source.get("status", "")
    error = (source.get("error") or "").strip()
    problems = (source.get("problems") or "").strip()
    failure = "none"
    if status != "ok":
        failure = f"status={status}"
    elif error or problems:
        failure = error or problems

    return {
        "comparison": comparison,
        "operator_version": version,
        "role": role,
        "atomic": atomic,
        "selectable": selectable,
        "layer_group": source.get("layer_group", ""),
        "level": level,
        "level_name": LEVEL_NAMES.get(level, ""),
        "hparams": source.get("hparams", ""),
        "forget_acc": number("forget_acc"),
        "forget_loss": number("forget_loss"),
        "retain_acc": number("retain_acc"),
        "test_acc": number("test_acc"),
        "utility_loss_norm": number("utility_loss_norm"),
        "mia_auc": number("mia_auc"),
        "privacy_leakage": number("privacy_leakage"),
        "runtime_seconds": number("runtime_seconds"),
        "status": status,
        "nan_or_failure": failure,
        "source_file": source.get("_file", ""),
        "source_pass": source.get("pass", "library-verification"),
    }


#: Composite RL was never run as a dedicated levels pass, so its calibrated
#: points have to be recovered from the probe/fine grids by their hyperparameters.
OLD_RL_HPARAMS = {
    1: "lr=0.01;epochs=1", 2: "lr=0.03;epochs=1", 3: "lr=0.1;epochs=1",
    4: "lr=0.3;epochs=1", 5: "lr=0.7;epochs=1",
}


def build_metric_rows() -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    gaps: list[str] = []

    intensity = load("intensity_sweep_raw.csv")
    wave1 = load("wave1_sweep_raw.csv")
    wave2 = load("wave2_sweep_raw.csv")
    wnoise = load("wnoise_relative_sweep_raw.csv")
    p6e_levels = load("phase6e-levels_sweep_raw.csv")
    verification = load("phase6e_library_verification.csv")

    def levels_from(source, operator, group, pass_name=None):
        found = {}
        for row in source:
            if row["operator"] != operator or row["layer_group"] != group:
                continue
            if pass_name and row["pass"] != pass_name:
                continue
            try:
                level = int(row["level"])
            except (TypeError, ValueError):
                continue
            if 1 <= level <= 5:
                found[level] = row
        return found

    # --- comparison A: composite RL vs atomic RL_FORGET -------------------
    old_rl = {}
    for level, hparams in OLD_RL_HPARAMS.items():
        for row in intensity:
            if row["operator"] == "RL" and row["layer_group"] == "layer4" \
                    and row["hparams"] == hparams:
                old_rl[level] = row
                break
    for level in range(1, 6):
        if level in old_rl:
            rows.append(to_metric_row(
                old_rl[level], "A. RL -> RL_FORGET", "RL (composite, BEFORE)",
                "baseline_reference", "no", "no (demoted)", level,
            ))
        else:
            gaps.append(f"composite RL level {level} on layer4 was never recorded")
    if not levels_from(intensity, "RL", "layer2"):
        gaps.append(
            "composite RL was never swept on layer2 — the Phase 6b sweep ran it "
            "on layer4 only, so no before/after comparison is possible there"
        )

    for group in ("layer4", "layer2"):
        found = levels_from(p6e_levels, "RL_FORGET", group)
        for level in range(1, 6):
            if level in found:
                rows.append(to_metric_row(
                    found[level], "A. RL -> RL_FORGET", "RL_FORGET (atomic, AFTER)",
                    "operator", "yes", "yes", level,
                ))
            else:
                gaps.append(f"RL_FORGET level {level} on {group} missing")

    # --- comparison B: composite L1_SPARSE vs atomic L1_SHRINK ------------
    for group in ("layer4", "layer2"):
        found = levels_from(wave1, "L1_SPARSE", group, "wave1-levels")
        for level in sorted(found):
            rows.append(to_metric_row(
                found[level], "B. L1_SPARSE -> L1_SHRINK",
                "L1_SPARSE (composite, BEFORE)",
                "baseline_reference", "no", "no (demoted)", level,
            ))
    for group in ("layer4", "layer2"):
        found = levels_from(p6e_levels, "L1_SHRINK", group)
        for level in sorted(found):
            rows.append(to_metric_row(
                found[level], "B. L1_SPARSE -> L1_SHRINK",
                "L1_SHRINK (atomic, AFTER)", "operator", "yes", "yes", level,
            ))

    # --- comparison C: EWC_PB, newly added --------------------------------
    for group in ("layer4", "layer2"):
        found = levels_from(p6e_levels, "RL_FORGET+EWC_PB", group)
        for level in sorted(found):
            rows.append(to_metric_row(
                found[level], "C. EWC_PB (new)",
                "EWC_PB (atomic, NEW - paired with RL_FORGET[HIGH])",
                "operator", "yes", "yes", level,
            ))
    gaps.append(
        "EWC_PB has no before values or before metrics: it is a newly added "
        "operator, and none were invented"
    )

    # --- unchanged operators: retained ladders ----------------------------
    retained_sources = [
        ("GA", "layer4", intensity, None, "retained from Phase 6b"),
        ("FT", "layer4", intensity, None, "retained from Phase 6b"),
        ("BS", "layer4", wave1, "wave1-levels", "retained from Phase 6d Wave 1"),
        ("BS", "layer2", wave1, "wave1-levels", "retained from Phase 6d Wave 1"),
        ("NEGGRAD_PLUS", "layer4", wave2, "wave2-levels", "retained from Phase 6d Wave 2"),
        ("NEGGRAD_PLUS", "layer2", wave2, "wave2-levels", "retained from Phase 6d Wave 2"),
        ("WFISHER", "layer4", wave2, "wave2-levels", "retained from Phase 6d Wave 2"),
        ("WFISHER", "layer2", wave2, "wave2-levels", "retained from Phase 6d Wave 2"),
        ("RL+SALUN", "layer4", wave2, "wave2-levels", "retained from Phase 6d Wave 2"),
        ("RL+SALUN", "layer2", wave2, "wave2-levels", "retained from Phase 6d Wave 2"),
        ("WNOISE", "layer4", wnoise, "wnoise-levels", "retained from Phase 6c"),
        ("WNOISE", "layer2", wnoise, "wnoise-levels", "retained from Phase 6c"),
    ]
    for operator, group, source, pass_name, note in retained_sources:
        found = levels_from(source, operator, group, pass_name)
        for level in sorted(found):
            rows.append(to_metric_row(
                found[level], "D. unchanged (ladder retained)",
                f"{operator} ({note})", "operator", "yes", "yes", level,
            ))
        if not found:
            gaps.append(f"{operator} on {group}: no recorded levels pass")

    # --- final re-verification of every operator under the new library ----
    for row in verification:
        level = int(row["level"])
        rows.append(to_metric_row(
            row, "E. final library re-verification",
            row["operator"], "operator", "yes", "yes", level,
        ))

    return rows, gaps


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def ladder_string(family: str, lookup_id: int) -> list[str]:
    out = []
    for level in range(1, 6):
        hparams = resolve_hparams(family, lookup_id, level)
        out.append(", ".join(f"{k}={fmt(v)}" for k, v in hparams.items()))
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel misreads plain UTF-8 CSVs on Windows, and these are meant
    # to be opened by hand for the dissertation tables.
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def esc(value: Any) -> str:
    return html.escape(str(value))


def html_table(columns: list[str], rows: list[list[Any]], classes: str = "") -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="scroller"><table class="{classes}">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def main() -> int:
    parameter_rows, problems = build_parameter_rows()
    metric_rows, gaps = build_metric_rows()

    param_columns = [
        "operator_code", "operator_name", "family", "lookup_id", "level",
        "level_name", "parameter", "parameter_type", "before_value",
        "after_value", "changed", "before_source",
    ]
    write_csv(CALIB / "phase6e_before_after_calibration.csv", parameter_rows, param_columns)
    write_csv(CALIB / "phase6e_before_after_metrics.csv", metric_rows, METRIC_OUT)

    render_html(parameter_rows, metric_rows, problems, gaps)
    render_markdown(parameter_rows, metric_rows, problems, gaps)

    changed = sum(1 for r in parameter_rows if r["changed"] == "yes")
    unchanged = sum(1 for r in parameter_rows if r["changed"] == "no")
    print("=" * 78)
    print("Phase 6e before/after calibration report")
    print("=" * 78)
    print(f"  parameter rows        {len(parameter_rows)}  "
          f"({changed} changed, {unchanged} unchanged)")
    print(f"  metric rows           {len(metric_rows)}")
    print(f"  retained-ladder check {'PASS' if not problems else 'FAIL'}")
    for problem in problems:
        print(f"    ! {problem}")
    print("  recorded data gaps:")
    for gap in gaps:
        print(f"    - {gap}")
    print()
    for name in (
        "results/calibration/phase6e_before_after_calibration.csv",
        "results/calibration/phase6e_before_after_metrics.csv",
        "results/calibration/phase6e_before_after_report.html",
        "docs/phase6e_before_after_calibration.md",
    ):
        print(f"  wrote  {name}")
    return 0 if not problems else 1


# --- the two documents ------------------------------------------------------

EXPLANATION = [
    ("Recalibrated from scratch",
     "RL_FORGET, L1_SHRINK, EWC_PB",
     "Their behaviour is not the behaviour of anything measured before. "
     "79 SEC calls across four passes, zero failures and zero NaN."),
    ("Reused previous calibration",
     "GA, FT, BS, NEGGRAD_PLUS, SALUN, WFISHER, WNOISE",
     "Audited as already atomic; implementation untouched, so the measurements "
     "still describe the operator that runs. The ladders were re-verified in "
     "place rather than re-derived."),
    ("No before value",
     "EWC_PB",
     "Newly added as the fifth smoothing operator. There is no predecessor "
     "entry, so the before columns are empty rather than filled with a "
     "plausible-looking number."),
]


def render_markdown(parameter_rows, metric_rows, problems, gaps) -> None:
    lines: list[str] = []
    add = lines.append

    add("# Phase 6e — before/after calibration comparison\n")
    add("Generated by `experiments/build_before_after_report.py` from the saved")
    add("sweep files in `results/calibration/`. No SEC calls were made to produce")
    add("this document: every number was written when the measurement was taken.\n")
    add("**\"Before\" means the state of `configs/operators/lookup.yaml` immediately")
    add("before Phase 6e**, which is not the same thing for every operator:\n")
    add("| Case | Meaning |")
    add("|---|---|")
    add("| `retained` | Already atomic; ladder carried over untouched. The script asserts the before-ladder equals the live one, so a silent edit fails the run. |")
    add("| `predecessor` | Replaces a demoted composite entry; before values belong to **that predecessor**, a different operator. |")
    add("| `none` | Newly added; no before value exists and none was invented. |")
    add("")

    add("## 1. Parameter comparison\n")
    add("Full table: `results/calibration/phase6e_before_after_calibration.csv`")
    add(f"({len(parameter_rows)} rows — one per operator × level × parameter).\n")
    add("Level 0 is `OFF` for every operator and is a verified no-op, so it is")
    add("listed once per operator and never carries a parameter.\n")

    for family, lookup_id in SELECTABLE:
        spec = operator_spec(family, lookup_id)
        code = spec["name"]
        subset = [r for r in parameter_rows if r["operator_code"] == code and r["level"] > 0]
        source = subset[0]["before_source"] if subset else ""
        add(f"### `{code}` — {family}, lookup id {lookup_id}\n")
        add(f"*Before source: {source}*\n")
        add("| Level | Parameter | Type | Before | After | Changed |")
        add("|---|---|---|---|---|---|")
        for row in subset:
            add(f"| {row['level']} {row['level_name']} | `{row['parameter']}` | "
                f"{row['parameter_type']} | {row['before_value'] or 'n/a'} | "
                f"{row['after_value']} | {row['changed']} |")
        add("")

    add("## 2. Metric comparison\n")
    add("Full table: `results/calibration/phase6e_before_after_metrics.csv`")
    add(f"({len(metric_rows)} rows).\n")

    for comparison in ("A. RL -> RL_FORGET", "B. L1_SPARSE -> L1_SHRINK", "C. EWC_PB (new)"):
        subset = [r for r in metric_rows if r["comparison"] == comparison]
        if not subset:
            continue
        add(f"### {comparison}\n")
        add("| Version | Group | Level | hparams | forget_acc | forget_loss | "
            "retain_acc | test_acc | utility_loss | MIA AUC | runtime (s) | status |")
        add("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in subset:
            add(f"| {row['operator_version']} | {row['layer_group']} | "
                f"{row['level']} | `{row['hparams']}` | {row['forget_acc'][:6]} | "
                f"{row['forget_loss'][:6]} | {row['retain_acc'][:6]} | "
                f"{row['test_acc'][:6]} | {row['utility_loss_norm'][:6]} | "
                f"{row['mia_auc'][:6]} | {row['runtime_seconds'][:5]} | "
                f"{row['nan_or_failure']} |")
        add("")

    add("## 3. Unchanged operators — retained ladders\n")
    add("Previous calibration retained; no value was re-derived.\n")
    add("| Operator | Phase | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |")
    add("|---|---|---|---|---|---|---|")
    phases = {
        "GA": "6b", "FT": "6b", "BS": "6d W1", "NEGGRAD_PLUS": "6d W2",
        "SALUN": "6d W2", "WFISHER": "6d W2", "WNOISE": "6c",
    }
    for family, lookup_id in SELECTABLE:
        code = operator_spec(family, lookup_id)["name"]
        if code not in phases:
            continue
        ladder = ladder_string(family, lookup_id)
        add(f"| `{code}` | {phases[code]} | " + " | ".join(f"`{v}`" for v in ladder) + " |")
    add("")

    add("## 4. What was and was not recalibrated\n")
    for heading, operators, why in EXPLANATION:
        add(f"**{heading}** — {operators}. {why}\n")

    add("### Why the old RL and L1 calibrations could not be reused\n")
    add("**RL.** The composite entry ran a random-label pass over `D_f` *and* a")
    add("true-label pass over `D_r` every epoch. The retain pass was repairing")
    add("collateral damage continuously, so it held the model up at learning rates")
    add("that destroy it without the repair. On `layer4` at `lr = 0.1`, composite")
    add("RL sits at `forget_acc 0.9902 / test_acc 0.9248`; `RL_FORGET` at the same")
    add("learning rate is at `0.0254 / 0.0439`. The whole usable range moved down")
    add("by roughly ten times, so inheriting the ladder would have made all five")
    add("levels read \"model destroyed\".\n")
    add("**L1.** The two entries are not even parameterised in the same units.")
    add("`L1_SPARSE` is dosed by `alpha`, the weight of an L1 penalty inside a")
    add("gradient step, alongside `lr` and `epochs`. `L1_SHRINK` is a direct")
    add("soft-threshold write dosed by `strength`, a multiple of each tensor's own")
    add("standard deviation, with no learning rate and no epochs at all. There is")
    add("no conversion between them. Separately, the old ladder's top two levels")
    add("were **overshoot rather than shrinkage** — a `-lr*alpha*sign(theta)` step")
    add("drives weights past zero once `lr*alpha` exceeds the weight scale — so")
    add("they described a failure mode the replacement cannot exhibit.\n")

    add("## 5. Gaps in the recorded data\n")
    add("Stated rather than filled in:\n")
    for gap in gaps:
        add(f"* {gap}")
    add("")
    if problems:
        add("## ⚠️ Retained-ladder check FAILED\n")
        for problem in problems:
            add(f"* {problem}")
    else:
        add("**Retained-ladder check passed:** every operator marked *retained* has a")
        add("live ladder identical to its pre-Phase-6e values.\n")

    path = PROJECT_ROOT / "docs" / "phase6e_before_after_calibration.md"
    path.write_text("\n".join(lines), encoding="utf-8")


def render_html(parameter_rows, metric_rows, problems, gaps) -> None:
    def chip(value: str) -> str:
        cls = {
            "yes": "chip-yes", "no": "chip-no",
            "new parameter": "chip-new", "parameter removed": "chip-new",
        }.get(value, "chip-na")
        return f'<span class="chip {cls}">{esc(value)}</span>'

    sections: list[str] = []

    # 1. parameters
    blocks = []
    for family, lookup_id in SELECTABLE:
        spec = operator_spec(family, lookup_id)
        code = spec["name"]
        subset = [r for r in parameter_rows if r["operator_code"] == code and r["level"] > 0]
        if not subset:
            continue
        source = subset[0]["before_source"]
        rows = [[
            f'<span class="lv">{r["level"]}</span> {esc(r["level_name"])}',
            f'<code>{esc(r["parameter"])}</code>',
            esc(r["parameter_type"]),
            f'<span class="before">{esc(r["before_value"] or "n/a")}</span>',
            f'<span class="after">{esc(r["after_value"])}</span>',
            chip(r["changed"]),
        ] for r in subset]
        blocks.append(
            f'<div class="opblock"><h3><code>{esc(code)}</code>'
            f'<span class="sub">{esc(subset[0]["operator_name"])}</span></h3>'
            f'<p class="src">Before source: {esc(source)}</p>'
            + html_table(["Level", "Parameter", "Type", "Before", "After", "Changed"], rows)
            + "</div>"
        )
    sections.append(
        '<section><h2><span class="num">01</span> Parameter comparison</h2>'
        '<p class="note">One row per operator, level and parameter. Level 0 is '
        '<code>OFF</code> for every operator and is omitted from these tables — it '
        'carries no parameter and was verified as an exact no-op.</p>'
        + "".join(blocks) + "</section>"
    )

    # 2. metrics
    metric_blocks = []
    titles = {
        "A. RL -> RL_FORGET": "Composite <code>RL</code> → atomic <code>RL_FORGET</code>",
        "B. L1_SPARSE -> L1_SHRINK": "Composite <code>L1_SPARSE</code> → atomic <code>L1_SHRINK</code>",
        "C. EWC_PB (new)": "<code>EWC_PB</code> — newly added",
    }
    for comparison, title in titles.items():
        subset = [r for r in metric_rows if r["comparison"] == comparison]
        if not subset:
            continue
        rows = []
        for r in subset:
            before = "BEFORE" in r["operator_version"]
            rows.append([
                f'<span class="{"vbefore" if before else "vafter"}">'
                f'{esc(r["operator_version"])}</span>',
                esc(r["layer_group"]),
                f'<span class="lv">{r["level"]}</span>',
                f'<code>{esc(r["hparams"])}</code>',
                esc(r["forget_acc"][:6]), esc(r["forget_loss"][:6]),
                esc(r["retain_acc"][:6]), esc(r["test_acc"][:6]),
                esc(r["utility_loss_norm"][:6]), esc(r["mia_auc"][:6]),
                esc(r["runtime_seconds"][:5]),
                f'<span class="chip chip-yes">{esc(r["nan_or_failure"])}</span>'
                if r["nan_or_failure"] == "none"
                else f'<span class="chip chip-no">{esc(r["nan_or_failure"])}</span>',
            ])
        metric_blocks.append(
            f'<div class="opblock"><h3>{title}</h3>'
            + html_table(
                ["Version", "Group", "Lv", "hparams", "forget_acc", "forget_loss",
                 "retain_acc", "test_acc", "utility_loss", "MIA AUC", "runtime",
                 "NaN / failure"], rows)
            + "</div>"
        )
    sections.append(
        '<section><h2><span class="num">02</span> Metric comparison</h2>'
        '<p class="note">Measured through the real SEC on the real checkpoint, '
        'debug subsets, <code>batch_cap = 8</code>. Baseline for reference: '
        '<code>forget_acc 1.0000 / test_acc 0.9502</code>.</p>'
        + "".join(metric_blocks) + "</section>"
    )

    # 3. unchanged
    phases = {
        "GA": "6b", "FT": "6b", "BS": "6d W1", "NEGGRAD_PLUS": "6d W2",
        "SALUN": "6d W2", "WFISHER": "6d W2", "WNOISE": "6c",
    }
    rows = []
    for family, lookup_id in SELECTABLE:
        code = operator_spec(family, lookup_id)["name"]
        if code not in phases:
            continue
        rows.append([f"<code>{esc(code)}</code>", esc(phases[code])]
                    + [f"<code>{esc(v)}</code>" for v in ladder_string(family, lookup_id)])
    sections.append(
        '<section><h2><span class="num">03</span> Unchanged operators</h2>'
        '<p class="note">Audited as already atomic. Previous calibration '
        '<strong>retained in full</strong> — no value re-derived. The generator '
        'asserts each live ladder equals its pre-Phase-6e values, so a silent '
        'edit would fail this report rather than pass unnoticed.</p>'
        + html_table(
            ["Operator", "Calibrated", "Level 1", "Level 2", "Level 3",
             "Level 4", "Level 5"], rows)
        + "</section>"
    )

    # 4. explanation
    items = "".join(
        f"<li><strong>{esc(h)}</strong> — <span class='ops'>{esc(o)}</span>"
        f"<p>{esc(w)}</p></li>"
        for h, o, w in EXPLANATION
    )
    sections.append(f"""<section><h2><span class="num">04</span> What was and was not recalibrated</h2>
<ul class="explain">{items}</ul>
<div class="opblock"><h3>Why the old <code>RL</code> calibration could not be reused</h3>
<p class="note">The composite entry ran a random-label pass over <code>D_f</code>
<em>and</em> a true-label pass over <code>D_r</code> every epoch. The retain pass
repaired collateral damage continuously, holding the model up at learning rates
that destroy it without the repair. On <code>layer4</code> at <code>lr&nbsp;=&nbsp;0.1</code>:
composite RL sits at <code>0.9902 / 0.9248</code>; <code>RL_FORGET</code> at the
same learning rate is at <code>0.0254 / 0.0439</code>. The usable range moved down
roughly tenfold — inheriting the ladder would have made all five levels read
&ldquo;model destroyed&rdquo;.</p></div>
<div class="opblock"><h3>Why the old <code>L1_SPARSE</code> calibration could not be reused</h3>
<p class="note">The two entries are not parameterised in the same units.
<code>L1_SPARSE</code> is dosed by <code>alpha</code>, the weight of an L1 penalty
inside a gradient step, alongside <code>lr</code> and <code>epochs</code>.
<code>L1_SHRINK</code> is a direct soft-threshold write dosed by
<code>strength</code>, a multiple of each tensor's own standard deviation, with no
learning rate and no epochs at all. There is no conversion between them.
Separately, the old ladder's top two levels were <strong>overshoot rather than
shrinkage</strong> — a <code>-lr·alpha·sign(θ)</code> step drives weights past zero
once <code>lr·alpha</code> exceeds the weight scale — so they described a failure
mode the replacement cannot exhibit.</p></div></section>""")

    # 5. gaps
    gap_items = "".join(f"<li>{esc(g)}</li>" for g in gaps)
    verdict = (
        '<div class="verdict ok"><strong>Retained-ladder check passed.</strong> '
        'Every operator marked <em>retained</em> has a live ladder identical to its '
        'pre-Phase-6e values.</div>'
        if not problems else
        '<div class="verdict bad"><strong>Retained-ladder check FAILED.</strong><ul>'
        + "".join(f"<li>{esc(p)}</li>" for p in problems) + "</ul></div>"
    )
    sections.append(
        '<section><h2><span class="num">05</span> Gaps in the recorded data</h2>'
        '<p class="note">Stated rather than filled in.</p>'
        f'<ul class="gaps">{gap_items}</ul>{verdict}</section>'
    )

    document = HTML_SHELL.replace("{{SECTIONS}}", "".join(sections))
    (CALIB / "phase6e_before_after_report.html").write_text(document, encoding="utf-8")


HTML_SHELL = """<title>Calibration Before &amp; After</title>
<style>
:root{
  --paper:#F6F7F9; --surface:#FFFFFF; --ink:#10151C; --muted:#5A6472;
  --faint:#7C8593; --rule:#D9DDE3; --rule-soft:#E8EBEF;
  --accent:#1B4D8F; --accent-bg:#EAF0F8;
  --keep:#2F6B4F; --keep-bg:#E7F0EA; --demote:#8A5A2B; --demote-bg:#F4EDE3;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --paper:#0E1116; --surface:#151A21; --ink:#E6E9EE; --muted:#98A2B0;
    --faint:#7E8895; --rule:#262E38; --rule-soft:#1D242C;
    --accent:#7FA8DC; --accent-bg:#172231;
    --keep:#6FB58C; --keep-bg:#15241C; --demote:#C79A63; --demote-bg:#241B10;
  }
}
:root[data-theme="dark"]{
  --paper:#0E1116; --surface:#151A21; --ink:#E6E9EE; --muted:#98A2B0;
  --faint:#7E8895; --rule:#262E38; --rule-soft:#1D242C;
  --accent:#7FA8DC; --accent-bg:#172231;
  --keep:#6FB58C; --keep-bg:#15241C; --demote:#C79A63; --demote-bg:#241B10;
}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font-family:var(--sans);
  font-size:15px;line-height:1.6;margin:0;padding:3rem 1.5rem 5rem;
  -webkit-font-smoothing:antialiased}
.page{max-width:74rem;margin:0 auto;display:flex;flex-direction:column;gap:3rem}
.masthead{display:flex;flex-direction:column;gap:.7rem;padding-bottom:1.6rem;
  border-bottom:2px solid var(--ink)}
.eyebrow{font-family:var(--mono);font-size:.72rem;letter-spacing:.13em;
  text-transform:uppercase;color:var(--accent)}
h1{font-family:var(--serif);font-size:clamp(1.9rem,4.5vw,2.7rem);line-height:1.1;
  font-weight:600;letter-spacing:-.015em;text-wrap:balance;margin:0}
.standfirst{font-family:var(--serif);font-size:1.1rem;line-height:1.5;
  color:var(--muted);margin:0;max-width:44rem}
.meta{display:flex;flex-wrap:wrap;gap:.5rem 1.5rem;font-family:var(--mono);
  font-size:.74rem;color:var(--faint);padding-top:.3rem}
section{display:flex;flex-direction:column;gap:1rem}
h2{font-family:var(--serif);font-size:1.4rem;font-weight:600;line-height:1.25;
  margin:0;display:flex;align-items:baseline;gap:.75rem}
h2 .num{font-family:var(--mono);font-size:.78rem;font-weight:500;
  color:var(--accent);letter-spacing:.06em}
h3{font-family:var(--serif);font-size:1.05rem;font-weight:600;margin:0;
  display:flex;align-items:baseline;gap:.6rem;flex-wrap:wrap}
h3 .sub{font-family:var(--sans);font-size:.82rem;font-weight:400;color:var(--faint)}
.note{color:var(--muted);font-size:.92rem;margin:0;max-width:52rem}
.src{font-family:var(--mono);font-size:.72rem;color:var(--faint);margin:0}
.opblock{display:flex;flex-direction:column;gap:.6rem;padding-top:.6rem}
.scroller{overflow-x:auto;border:1px solid var(--rule);background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:.82rem;
  font-variant-numeric:tabular-nums}
thead th{text-align:left;font-family:var(--mono);font-size:.65rem;
  letter-spacing:.09em;text-transform:uppercase;font-weight:600;color:var(--faint);
  padding:.6rem .8rem;border-bottom:1px solid var(--rule);white-space:nowrap}
tbody td{padding:.5rem .8rem;border-bottom:1px solid var(--rule-soft);
  vertical-align:top;white-space:nowrap}
tbody tr:last-child td{border-bottom:none}
code{font-family:var(--mono);font-size:.88em}
.lv{font-family:var(--mono);color:var(--accent);font-weight:600}
.before{color:var(--demote)}
.after{color:var(--keep);font-weight:600}
.vbefore{color:var(--demote);font-weight:600}
.vafter{color:var(--keep);font-weight:600}
.chip{display:inline-block;font-family:var(--mono);font-size:.66rem;
  letter-spacing:.05em;text-transform:uppercase;padding:.12rem .45rem;border-radius:2px}
.chip-yes{background:var(--keep-bg);color:var(--keep)}
.chip-no{background:var(--demote-bg);color:var(--demote)}
.chip-new{background:var(--accent-bg);color:var(--accent)}
.chip-na{background:var(--rule-soft);color:var(--faint)}
ul.explain{list-style:none;padding:0;margin:0;display:flex;flex-direction:column;
  gap:1rem;max-width:52rem}
ul.explain li{border-left:3px solid var(--accent);padding-left:1rem}
ul.explain .ops{font-family:var(--mono);font-size:.8rem;color:var(--accent)}
ul.explain p{margin:.3rem 0 0;color:var(--muted);font-size:.92rem}
ul.gaps{margin:0;padding-left:1.2rem;color:var(--muted);font-size:.92rem;
  max-width:52rem;display:flex;flex-direction:column;gap:.4rem}
.verdict{padding:1rem 1.2rem;font-size:.92rem;border-left:3px solid}
.verdict.ok{background:var(--keep-bg);border-color:var(--keep);color:var(--keep)}
.verdict.bad{background:var(--demote-bg);border-color:var(--demote);color:var(--demote)}
footer{border-top:1px solid var(--rule);padding-top:1.2rem;font-size:.82rem;
  color:var(--faint);display:flex;flex-direction:column;gap:.35rem}
</style>
<div class="page">
<header class="masthead">
  <div class="eyebrow">Phase 6e · Calibration audit</div>
  <h1>Calibration Before &amp; After</h1>
  <p class="standfirst">Every intensity value in the MED-US operator library,
  compared against its state immediately before the atomicity cleanup — which
  changed, which was retained, and which had no before value at all.</p>
  <div class="meta">
    <span>ResNet-18 · CIFAR-10</span>
    <span>batch_cap 8 · debug subsets</span>
    <span>generated from saved sweeps — no new SEC calls</span>
  </div>
</header>
{{SECTIONS}}
<footer>
  <div>Parameter table: <code>results/calibration/phase6e_before_after_calibration.csv</code></div>
  <div>Metric table: <code>results/calibration/phase6e_before_after_metrics.csv</code></div>
  <div>Generator: <code>experiments/build_before_after_report.py</code></div>
</footer>
</div>"""


if __name__ == "__main__":
    raise SystemExit(main())
