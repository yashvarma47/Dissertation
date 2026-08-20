"""Phase 6b: calibrate the operator intensity ladder.

The provisional levels in ``configs/operators/lookup.yaml`` were never measured.
Phase 6 showed GA at LOW moving ``forget_acc`` by exactly nothing, which means
much of the search space is indistinguishable from the identity chromosome --
NSGA-II would have no gradient to follow.

This script sweeps each implemented operator alone on one layer group and
records what actually happens, in three passes:

``current``   the five levels as they stand in the lookup table
``probe``     a wider grid, beyond the current ladder, to find the ceiling
``confirm``   the recommended ladder re-run on a second layer group (``fc``)

Everything runs through the real SEC on the real checkpoint, so the numbers are
the same ones the search will see.

Run from the project root::

    .venv\\Scripts\\python.exe experiments/calibrate_intensity.py
    .venv\\Scripts\\python.exe experiments/calibrate_intensity.py --pass current

Important: the ladder is only valid for the ``batch_cap`` it was calibrated
under. ``batch_cap`` truncates every operator epoch, so it partly neuters the
``epochs`` dimension of the mapping. Recalibrate if Phase 7 changes it.

No population, no NSGA-II, no training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome  # noqa: E402
from medus.evaluation import SEC  # noqa: E402
from medus.operators import resolve_hparams  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

#: Operator name -> (family, LOOKUP-TABLE id).
#:
#: Gene values are NOT the same as lookup ids and must never be hardcoded:
#: genes index into the selectable-id tuple, which shifts whenever an operator
#: is implemented. Adding L1_SPARSE (lookup id 0) moved WNOISE's gene value from
#: 0 to 1. `make_chromosome` resolves the gene through the live bounds.
#: Entries marked DEMOTED are no longer selectable (Phase 6e atomicity cleanup).
#: They are kept here so the historical passes that produced their ladders stay
#: readable, but `make_chromosome` will refuse them with an explicit message --
#: a loud failure is correct, because re-running those passes would be
#: calibrating an operator no chromosome can use.
OPERATORS = {
    "GA": ("gradient", 0),
    "FT": ("gradient", 1),
    "RL": ("gradient", 2),              # DEMOTED: composite (forget + retain)
    "BS": ("gradient", 3),
    "NEGGRAD_PLUS": ("gradient", 6),
    "RL_FORGET": ("gradient", 7),
    "L1_SPARSE": ("smoothing", 0),      # DEMOTED: composite (retain CE + L1)
    "SALUN": ("smoothing", 1),
    "WFISHER": ("smoothing", 2),
    "WNOISE": ("smoothing", 4),
    "L1_SHRINK": ("smoothing", 5),
    "EWC_PB": ("smoothing", 6),
}

LOOKUP_IDS = {name: lookup_id for name, (_, lookup_id) in OPERATORS.items()}

#: Wider grids, deliberately extending past the current ladder so the sweep
#: finds where each operator starts to bite and where it destroys the model.
PROBE_GRIDS: dict[str, list[dict[str, Any]]] = {
    "GA": [
        {"lr": 1.0e-4, "epochs": 1},
        {"lr": 1.0e-3, "epochs": 1},
        {"lr": 3.0e-3, "epochs": 1},
        {"lr": 1.0e-2, "epochs": 1},
        {"lr": 3.0e-2, "epochs": 1},
        {"lr": 1.0e-1, "epochs": 1},
        {"lr": 3.0e-1, "epochs": 1},
    ],
    "FT": [
        {"lr": 1.0e-3, "epochs": 1},
        {"lr": 1.0e-2, "epochs": 1},
        {"lr": 3.0e-2, "epochs": 1},
        {"lr": 1.0e-1, "epochs": 1},
        {"lr": 1.0e-1, "epochs": 2},
        {"lr": 3.0e-1, "epochs": 1},
    ],
    "RL": [
        {"lr": 1.0e-3, "epochs": 1},
        {"lr": 1.0e-2, "epochs": 1},
        {"lr": 3.0e-2, "epochs": 1},
        {"lr": 1.0e-1, "epochs": 1},
        {"lr": 1.0e-1, "epochs": 2},
        {"lr": 3.0e-1, "epochs": 1},
    ],
    "WNOISE": [
        {"sigma": 0.005},
        {"sigma": 0.01},
        {"sigma": 0.02},
        {"sigma": 0.05},
        {"sigma": 0.1},
        {"sigma": 0.2},
        {"sigma": 0.5},
    ],
}

#: Extreme grid for the loss-based operators. Pass 2 showed GA and FT barely
#: moving even at lr 0.3: the original model has ~0.001 loss on BOTH D_f and
#: D_r, so d(loss)/d(theta) is nearly zero and both operators are
#: *gradient-starved*. This pass establishes whether they can bite at all
#: within the batch_cap, or whether the limit is structural.
STRONG_GRIDS: dict[str, list[dict[str, Any]]] = {
    "GA": [
        {"lr": 1.0, "epochs": 1},
        {"lr": 3.0, "epochs": 1},
        {"lr": 10.0, "epochs": 1},
        {"lr": 3.0, "epochs": 3},
        {"lr": 10.0, "epochs": 3},
        {"lr": 30.0, "epochs": 3},
    ],
    "FT": [
        {"lr": 1.0, "epochs": 1},
        {"lr": 3.0, "epochs": 1},
        {"lr": 10.0, "epochs": 3},
    ],
    "RL": [
        {"lr": 0.3, "epochs": 3},
        {"lr": 1.0, "epochs": 1},
        {"lr": 1.0, "epochs": 3},
        {"lr": 3.0, "epochs": 1},
    ],
    "WNOISE": [
        {"sigma": 0.0125},
        {"sigma": 0.015},
        {"sigma": 0.0175},
    ],
}

#: Fine grid across the cliff. Pass 2b located GA's transition between lr 0.3
#: ("nothing happens") and lr 1.0 ("model destroyed"), and FT's between 1.0 and
#: 3.0. A usable ladder needs graded points inside those windows, so this pass
#: resolves them.
FINE_GRIDS: dict[str, list[dict[str, Any]]] = {
    "GA": [
        {"lr": 0.4, "epochs": 1},
        {"lr": 0.5, "epochs": 1},
        {"lr": 0.6, "epochs": 1},
        {"lr": 0.7, "epochs": 1},
        {"lr": 0.8, "epochs": 1},
        {"lr": 0.9, "epochs": 1},
    ],
    "FT": [
        {"lr": 1.5, "epochs": 1},
        {"lr": 2.0, "epochs": 1},
        {"lr": 2.5, "epochs": 1},
    ],
    "RL": [
        {"lr": 0.5, "epochs": 1},
        {"lr": 0.7, "epochs": 1},
    ],
}

#: Steps-not-learning-rate hypothesis. Passes 2b/2c showed GA going from "no
#: effect" at lr 0.4 to "model destroyed" at lr 0.5 -- a knife edge with no
#: usable middle, which is unusable as a five-level ladder. The alternative
#: lever is the number of optimiser steps: many small steps at a subcritical
#: learning rate should degrade the model gradually instead of blowing it up.
EPOCH_GRIDS: dict[str, list[dict[str, Any]]] = {
    "GA": [
        {"lr": 0.1, "epochs": 3},
        {"lr": 0.1, "epochs": 5},
        {"lr": 0.1, "epochs": 10},
        {"lr": 0.3, "epochs": 3},
        {"lr": 0.3, "epochs": 5},
        {"lr": 0.4, "epochs": 3},
    ],
    "FT": [
        {"lr": 0.1, "epochs": 5},
        {"lr": 0.3, "epochs": 5},
        {"lr": 1.0, "epochs": 5},
    ],
}

#: Relative-WNOISE probe (Phase 6c). Sigma is now a multiple of each parameter
#: tensor's own standard deviation, so the same value should mean roughly the
#: same perturbation in every layer group. Swept across three groups of very
#: different scale to test exactly that.
WNOISE_RELATIVE_GRID: list[dict[str, Any]] = [
    {"sigma": 0.01},
    {"sigma": 0.05},
    {"sigma": 0.1},
    {"sigma": 0.2},
    {"sigma": 0.3},
    {"sigma": 0.5},
    {"sigma": 0.75},
    {"sigma": 1.0},
    {"sigma": 1.25},
    {"sigma": 1.5},
    {"sigma": 1.75},
    {"sigma": 2.0},
    {"sigma": 3.0},
]

#: Layer groups the relative sweep runs over: a deep conv block, a shallower
#: one, and the classifier.
WNOISE_GROUPS = ("layer4", "layer2", "fc")

#: Wave-1 operator probes (Phase 6d).
#:
#: BS trains on adversarially-derived *wrong* labels, so like RL its loss is
#: high and its gradient healthy -- expect a graded response rather than GA's
#: cliff. fgsm_eps is in PIXEL units on [0, 1]; the reference hard-codes 0.1.
#:
#: L1_SPARSE is FT plus alpha * ||theta_group||_1. FT's cross-entropy term is
#: gradient-starved, but the L1 term is not: its gradient is alpha * sign(theta),
#: a constant magnitude. So alpha, not lr, should be the effective lever.
WAVE1_GRIDS: dict[str, list[dict[str, Any]]] = {
    "BS": [
        {"lr": 0.01, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.03, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.1, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.3, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.5, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.7, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 1.0, "epochs": 1, "fgsm_eps": 0.1},
        # epsilon sensitivity at a fixed, mid-range learning rate
        {"lr": 0.3, "epochs": 1, "fgsm_eps": 0.02},
        {"lr": 0.3, "epochs": 1, "fgsm_eps": 0.05},
        {"lr": 0.3, "epochs": 1, "fgsm_eps": 0.2},
        {"lr": 0.3, "epochs": 1, "fgsm_eps": 0.3},
    ],
    "L1_SPARSE": [
        {"alpha": 1.0e-5, "lr": 0.1, "epochs": 1},
        {"alpha": 1.0e-4, "lr": 0.1, "epochs": 1},
        {"alpha": 1.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 1.0e-2, "lr": 0.1, "epochs": 1},
        {"alpha": 3.0e-2, "lr": 0.1, "epochs": 1},
        {"alpha": 1.0e-1, "lr": 0.1, "epochs": 1},
        {"alpha": 3.0e-1, "lr": 0.1, "epochs": 1},
        {"alpha": 1.0, "lr": 0.1, "epochs": 1},
    ],
}

#: Wave-1 fine grids. The first probe showed both operators biting far earlier
#: than expected: BS already forgets at lr 0.01 (unlike GA, which needs 0.4),
#: and L1_SPARSE cliffs between alpha 1e-3 and 1e-2. Both ladders therefore live
#: below the initial grid.
WAVE1_FINE: dict[str, list[dict[str, Any]]] = {
    "BS": [
        {"lr": 0.0005, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.001, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.002, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.003, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.005, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.007, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.02, "epochs": 1, "fgsm_eps": 0.1},
    ],
    "L1_SPARSE": [
        {"alpha": 2.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 3.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 4.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 5.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 7.0e-3, "lr": 0.1, "epochs": 1},
    ],
}

#: Wave-2 probes (Phase 6d).
#:
#: NegGrad+ is expected to inherit GA/FT's gradient starvation -- both terms of
#: its loss are near-zero on a pristine model -- so the grid reaches high lrs.
#: alpha trades retention against forgetting: lower alpha weights the ascent
#: term more heavily.
#:
#: Wfisher's alpha scales a WoodFisher-corrected gradient-difference vector,
#: whose natural magnitude is unknown a priori, so the grid spans four orders.
WAVE2_GRIDS: dict[str, list[dict[str, Any]]] = {
    "NEGGRAD_PLUS": [
        {"alpha": 0.5, "lr": 0.1, "epochs": 1},
        {"alpha": 0.5, "lr": 0.3, "epochs": 1},
        {"alpha": 0.5, "lr": 0.5, "epochs": 1},
        {"alpha": 0.5, "lr": 1.0, "epochs": 1},
        {"alpha": 0.3, "lr": 0.5, "epochs": 1},
        {"alpha": 0.1, "lr": 0.5, "epochs": 1},
        {"alpha": 0.1, "lr": 1.0, "epochs": 1},
        {"alpha": 0.9, "lr": 1.0, "epochs": 1},
    ],
    "WFISHER": [
        {"alpha": 0.1},
        {"alpha": 1.0},
        {"alpha": 3.0},
        {"alpha": 10.0},
        {"alpha": 30.0},
        {"alpha": 100.0},
        {"alpha": 300.0},
        {"alpha": 1000.0},
    ],
}

#: Wave-2 fine grids. The probe showed alpha, not lr, is NegGrad+'s usable
#: lever: at lr 1.0, alpha 0.9 -> f_acc 0.875 while alpha 0.5 -> 0.229. Wfisher
#: needs filling in between alpha 30 and 100.
WAVE2_FINE: dict[str, list[dict[str, Any]]] = {
    "NEGGRAD_PLUS": [
        {"alpha": 0.95, "lr": 1.0, "epochs": 1},
        {"alpha": 0.85, "lr": 1.0, "epochs": 1},
        {"alpha": 0.8, "lr": 1.0, "epochs": 1},
        {"alpha": 0.7, "lr": 1.0, "epochs": 1},
        {"alpha": 0.6, "lr": 1.0, "epochs": 1},
    ],
    "WFISHER": [
        {"alpha": 50.0},
        {"alpha": 70.0},
        {"alpha": 85.0},
    ],
}

CSV_COLUMNS = [
    "pass", "operator", "family", "layer_group", "level", "hparams",
    "status", "forget_acc", "forget_loss", "forgetting_score",
    "retain_acc", "test_acc", "utility_loss_norm",
    "mia_auc", "privacy_leakage",
    "obj1", "obj2", "obj3",
    "parameter_delta_norm", "runtime_seconds", "error",
]


#: Phase 6e: the atomic replacements need calibrating from scratch.
#:
#: RL_FORGET is the composite RL minus its retain pass. The retain pass was
#: repairing collateral damage every epoch, so the same lr must forget more and
#: cost more utility without it -- the old RL ladder cannot simply be inherited.
#:
#: L1_SHRINK is a soft-threshold write with no data and no optimiser, so its
#: lever is `strength` (the threshold as a multiple of each tensor's std) and it
#: shares no units at all with the L1_SPARSE ladder it replaces.
PHASE6E_GRIDS: dict[str, list[dict[str, Any]]] = {
    "RL_FORGET": [
        {"lr": 3.0e-3, "epochs": 1},
        {"lr": 1.0e-2, "epochs": 1},
        {"lr": 3.0e-2, "epochs": 1},
        {"lr": 1.0e-1, "epochs": 1},
        {"lr": 3.0e-1, "epochs": 1},
        {"lr": 7.0e-1, "epochs": 1},
        {"lr": 1.0e0, "epochs": 1},
    ],
    "L1_SHRINK": [
        {"strength": 0.05},
        {"strength": 0.1},
        {"strength": 0.2},
        {"strength": 0.4},
        {"strength": 0.6},
        {"strength": 0.8},
        {"strength": 1.0},
        {"strength": 1.5},
        {"strength": 2.0},
    ],
}

#: Fine grids across the interesting region found by PHASE6E_GRIDS.
#:
#: RL_FORGET's whole usable range turned out to sit BELOW lr 0.03: at 0.01 it is
#: already at f_acc 0.69, and by 0.03 the model is destroyed (0.09). The
#: composite RL was still at f_acc 0.99 at lr 0.1 -- an order of magnitude of
#: headroom that the retain pass was buying. This is the clearest single piece of
#: evidence that the composite entry was hiding a second action.
#:
#: L1_SHRINK was already monotone across the coarse grid; this grid only fills in
#: the spacing so levels 1-2 are distinguishable rather than both reading 1.0000.
PHASE6E_FINE: dict[str, list[dict[str, Any]]] = {
    "RL_FORGET": [
        {"lr": 4.0e-3, "epochs": 1},
        {"lr": 5.0e-3, "epochs": 1},
        {"lr": 6.0e-3, "epochs": 1},
        {"lr": 7.0e-3, "epochs": 1},
        {"lr": 8.0e-3, "epochs": 1},
        {"lr": 1.2e-2, "epochs": 1},
        {"lr": 1.5e-2, "epochs": 1},
        {"lr": 2.0e-2, "epochs": 1},
    ],
    "L1_SHRINK": [
        {"strength": 0.3},
        {"strength": 0.5},
        {"strength": 0.7},
        {"strength": 0.9},
        {"strength": 1.1},
        {"strength": 1.2},
        {"strength": 1.3},
    ],
}

#: EWC_PB must be swept PAIRED with a gradient operator: like SalUn it reverts
#: part of a preceding update, so with no anchor it is a no-op by construction.
#: The damage source is RL_FORGET at its calibrated HIGH level.
#:
#: The first sweep showed the graded region is lambda in [0.1, 0.6]: by 0.8 the
#: pull-back is complete on layer4 (forget_acc back to 1.0000) and further
#: lambda buys nothing. These points resolve that region.
PHASE6E_PULLBACK_GRID: list[dict[str, Any]] = [
    {"lambda": 0.05, "fisher_quantile": 0.99},
    {"lambda": 0.1, "fisher_quantile": 0.99},
    {"lambda": 0.2, "fisher_quantile": 0.99},
    {"lambda": 0.3, "fisher_quantile": 0.99},
    {"lambda": 0.4, "fisher_quantile": 0.99},
    {"lambda": 0.5, "fisher_quantile": 0.99},
    {"lambda": 0.6, "fisher_quantile": 0.99},
    {"lambda": 0.8, "fisher_quantile": 0.99},
    {"lambda": 1.0, "fisher_quantile": 0.99},
]

#: Gradient operator used as the damage source for the paired smoothing sweeps.
#: Phase 6d used composite RL here; it is no longer selectable, so its atomic
#: replacement takes over.
PAIRED_DAMAGE_OPERATOR = "RL_FORGET"
PAIRED_DAMAGE_LEVEL = 4  # HIGH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="evaluation/sec_debug.yaml")
    parser.add_argument(
        "--pass", dest="which", default="all",
        choices=["all", "current", "probe", "strong", "fine", "epochs", "confirm",
                 "wnoise-relative", "wnoise-levels",
                 "wave1", "wave1-fine", "wave1-levels",
                 "wave2", "wave2-fine", "wave2-levels",
                 "phase6e", "phase6e-fine", "phase6e-pullback", "phase6e-levels"],
    )
    parser.add_argument("--group", default="layer4")
    parser.add_argument("--out", default="results/calibration")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_chromosome(sec: SEC, operator: str, group_name: str) -> Chromosome:
    """A chromosome with exactly one operator active on one layer group."""
    family, lookup_id = OPERATORS[operator]
    index = sec.registry.names.index(group_name)

    # Resolve the gene from the live selectable-id tuple, never hardcode it.
    selectable = (
        sec.bounds.gradient_operator_ids
        if family == "gradient"
        else sec.bounds.smoothing_operator_ids
    )
    if lookup_id not in selectable:
        raise ValueError(
            f"{operator} (lookup id {lookup_id}) is not selectable; "
            f"available {family} ids: {selectable}"
        )
    gene = selectable.index(lookup_id)

    chromosome = Chromosome.identity(sec.bounds)
    chromosome.b[index] = 1
    if family == "gradient":
        chromosome.g[index] = gene
        chromosome.d_g[index] = 3          # any non-zero level; hparams overridden
    else:
        chromosome.s[index] = gene
        chromosome.d_s[index] = 3
    return chromosome


def make_paired_chromosome(
    sec: SEC,
    gradient_operator: str,
    gradient_level: int,
    smoothing_operator: str,
    group_name: str,
) -> Chromosome:
    """A chromosome with a gradient AND a smoothing operator on the same group.

    Required for SalUn, which by construction does nothing unless a gradient
    operator ran on the same layer group first -- it restores the non-salient
    part of *that operator's* update.
    """
    index = sec.registry.names.index(group_name)
    _, gradient_lookup = OPERATORS[gradient_operator]
    _, smoothing_lookup = OPERATORS[smoothing_operator]

    chromosome = Chromosome.identity(sec.bounds)
    chromosome.b[index] = 1
    chromosome.g[index] = sec.bounds.gradient_operator_ids.index(gradient_lookup)
    chromosome.d_g[index] = gradient_level
    chromosome.s[index] = sec.bounds.smoothing_operator_ids.index(smoothing_lookup)
    chromosome.d_s[index] = 3  # overridden by the sweep
    return chromosome


def run_paired_point(
    sec: SEC,
    pass_name: str,
    gradient_operator: str,
    gradient_level: int,
    smoothing_operator: str,
    group_name: str,
    level: Any,
    hparams: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a gradient+smoothing pair, overriding ONLY the smoothing hparams.

    The gradient action keeps its calibrated level so the sweep isolates the
    smoothing operator's effect on a fixed amount of damage.
    """
    chromosome = make_paired_chromosome(
        sec, gradient_operator, gradient_level, smoothing_operator, group_name
    )
    # Per-family override: the gradient action keeps its own calibrated
    # hyperparameters while only the smoothing action is swept.
    result = sec.evaluate(
        chromosome,
        override_hparams={
            "gradient": resolve_hparams(
                "gradient", OPERATORS[gradient_operator][1], gradient_level
            ),
            "smoothing": hparams,
        },
    )

    row = {
        "pass": pass_name,
        "operator": f"{gradient_operator}+{smoothing_operator}",
        "family": "smoothing",
        "layer_group": group_name,
        "level": level,
        "hparams": ";".join(f"{k}={v}" for k, v in hparams.items()),
        "status": result.status,
        "forget_acc": round(result.forget_acc, 6),
        "forget_loss": round(result.forget_loss, 6),
        "forgetting_score": round(result.forgetting_score, 6),
        "retain_acc": round(result.retain_acc, 6),
        "test_acc": round(result.test_acc, 6),
        "utility_loss_norm": round(result.utility_loss_norm, 6),
        "mia_auc": round(result.mia_auc, 6),
        "privacy_leakage": round(result.privacy_leakage, 6),
        "obj1": round(result.obj1, 6),
        "obj2": round(result.obj2, 6),
        "obj3": round(result.obj3, 6),
        "parameter_delta_norm": round(result.parameter_delta_norm, 6),
        "runtime_seconds": round(result.runtime_seconds, 3),
        "error": (result.error or "").splitlines()[0] if result.error else "",
    }
    flag = "OK " if result.status == "ok" else "FAIL"
    print(
        f"  {flag} {row['operator']:<16}{group_name:<8}L{str(level):<4}"
        f"{row['hparams']:<22}"
        f"f_acc {row['forget_acc']:.4f}  test {row['test_acc']:.4f}  "
        f"obj3 {row['obj3']:.4f}  |dW| {row['parameter_delta_norm']:.3f}  "
        f"{row['runtime_seconds']:.1f}s"
    )
    return row


def run_point(
    sec: SEC,
    pass_name: str,
    operator: str,
    group_name: str,
    level: Any,
    hparams: dict[str, Any],
) -> dict[str, Any]:
    """One SEC call at one (operator, group, hyperparameter) point."""
    chromosome = make_chromosome(sec, operator, group_name)
    result = sec.evaluate(chromosome, override_hparams=hparams)

    row = {
        "pass": pass_name,
        "operator": operator,
        "family": OPERATORS[operator][0],
        "layer_group": group_name,
        "level": level,
        "hparams": ";".join(f"{k}={v}" for k, v in hparams.items()),
        "status": result.status,
        "forget_acc": round(result.forget_acc, 6),
        "forget_loss": round(result.forget_loss, 6),
        "forgetting_score": round(result.forgetting_score, 6),
        "retain_acc": round(result.retain_acc, 6),
        "test_acc": round(result.test_acc, 6),
        "utility_loss_norm": round(result.utility_loss_norm, 6),
        "mia_auc": round(result.mia_auc, 6),
        "privacy_leakage": round(result.privacy_leakage, 6),
        "obj1": round(result.obj1, 6),
        "obj2": round(result.obj2, 6),
        "obj3": round(result.obj3, 6),
        "parameter_delta_norm": round(result.parameter_delta_norm, 6),
        "runtime_seconds": round(result.runtime_seconds, 3),
        "error": (result.error or "").splitlines()[0] if result.error else "",
    }

    flag = "OK " if result.status == "ok" else "FAIL"
    print(
        f"  {flag} {operator:<7}{group_name:<8}L{str(level):<4}"
        f"{row['hparams']:<26}"
        f"f_acc {row['forget_acc']:.4f}  test {row['test_acc']:.4f}  "
        f"obj3 {row['obj3']:.4f}  |dW| {row['parameter_delta_norm']:.3f}  "
        f"{row['runtime_seconds']:.1f}s"
    )
    return row


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    checkpoint = resolve_path(cfg["sec"]["checkpoint"])
    hash_before = sha256(checkpoint)

    print("=" * 100)
    print("MED-US operator intensity calibration sweep")
    print("=" * 100)

    sec = SEC(cfg)
    print(f"  device                 {sec.device}")
    print(f"  eval sizes             {sec.loaders.sizes()}")
    print(f"  batch_cap              {sec.batch_cap}   <-- the ladder is only valid for this value")
    print(f"  original_test_acc      {sec.original_test_acc:.4f}")
    print(f"  baseline forget_acc    {sec.baseline['forget_acc']:.4f}")

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    if args.which in ("all", "current"):
        print("\n--- PASS 1: current lookup-table levels on " + args.group + " " + "-" * 40)
        for operator in OPERATORS:
            for level in range(1, 6):
                family = OPERATORS[operator][0]
                hparams = resolve_hparams(family, LOOKUP_IDS[operator], level)
                rows.append(run_point(sec, "current", operator, args.group, level, hparams))

    if args.which in ("all", "probe"):
        print("\n--- PASS 2: probe grid beyond the current ladder " + "-" * 46)
        for operator, grid in PROBE_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(run_point(sec, "probe", operator, args.group, f"p{index}", hparams))

    if args.which in ("all", "strong"):
        print("\n--- PASS 2b: extreme grid -- are GA/FT gradient-starved? " + "-" * 38)
        for operator, grid in STRONG_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(run_point(sec, "strong", operator, args.group, f"s{index}", hparams))

    if args.which in ("all", "fine"):
        print("\n--- PASS 2c: fine grid across the cliff " + "-" * 55)
        for operator, grid in FINE_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(run_point(sec, "fine", operator, args.group, f"f{index}", hparams))

    if args.which in ("all", "epochs"):
        print("\n--- PASS 2d: steps rather than learning rate " + "-" * 50)
        for operator, grid in EPOCH_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(run_point(sec, "epochs", operator, args.group, f"e{index}", hparams))

    if args.which == "wnoise-relative":
        print("\n--- Relative WNOISE probe across layer groups " + "-" * 49)
        for group_name in WNOISE_GROUPS:
            for index, hparams in enumerate(WNOISE_RELATIVE_GRID):
                rows.append(
                    run_point(sec, "wnoise-relative", "WNOISE", group_name,
                              f"r{index}", hparams)
                )

    if args.which == "wnoise-levels":
        print("\n--- Relative WNOISE: calibrated levels 1-5 per group " + "-" * 42)
        for group_name in WNOISE_GROUPS:
            for level in range(1, 6):
                hparams = resolve_hparams("smoothing", LOOKUP_IDS["WNOISE"], level)
                rows.append(
                    run_point(sec, "wnoise-levels", "WNOISE", group_name, level, hparams)
                )

    if args.which == "wave1":
        print("\n--- Wave 1 probe: Boundary Shrink and L1-Sparse " + "-" * 47)
        for operator, grid in WAVE1_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(run_point(sec, "wave1", operator, args.group, f"w{index}", hparams))

    if args.which == "wave2":
        print("\n--- Wave 2 probe: NegGrad+ and Wfisher " + "-" * 56)
        for operator, grid in WAVE2_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(run_point(sec, "wave2", operator, args.group, f"w{index}", hparams))

        print("\n--- Wave 2 probe: SalUn (paired with RL[HIGH]) " + "-" * 48)
        for index, ratio in enumerate([0.9, 0.7, 0.5, 0.3, 0.1, 0.01]):
            rows.append(
                run_paired_point(
                    sec, "wave2", "RL", 4, "SALUN", args.group,
                    f"w{index}", {"mask_ratio": ratio},
                )
            )

    if args.which == "wave2-fine":
        print("\n--- Wave 2 fine grid " + "-" * 74)
        for operator, grid in WAVE2_FINE.items():
            for index, hparams in enumerate(grid):
                rows.append(
                    run_point(sec, "wave2-fine", operator, args.group, f"f{index}", hparams)
                )

    if args.which == "wave2-levels":
        print("\n--- Wave 2: calibrated levels 1-5 " + "-" * 61)
        for operator in ("NEGGRAD_PLUS", "WFISHER"):
            for group_name in (args.group, "layer2"):
                for level in range(1, 6):
                    family = OPERATORS[operator][0]
                    hparams = resolve_hparams(family, LOOKUP_IDS[operator], level)
                    rows.append(
                        run_point(sec, "wave2-levels", operator, group_name, level, hparams)
                    )
        for group_name in (args.group, "layer2"):
            for level in range(1, 6):
                hparams = resolve_hparams("smoothing", LOOKUP_IDS["SALUN"], level)
                rows.append(
                    run_paired_point(
                        sec, "wave2-levels", "RL", 4, "SALUN", group_name, level, hparams
                    )
                )

    if args.which == "wave1-fine":
        print("\n--- Wave 1 fine grid " + "-" * 74)
        for operator, grid in WAVE1_FINE.items():
            for index, hparams in enumerate(grid):
                rows.append(
                    run_point(sec, "wave1-fine", operator, args.group, f"wf{index}", hparams)
                )

    if args.which == "wave1-levels":
        print("\n--- Wave 1: calibrated levels 1-5 on two groups " + "-" * 47)
        for operator in ("BS", "L1_SPARSE"):
            for group_name in (args.group, "layer2"):
                for level in range(1, 6):
                    family = OPERATORS[operator][0]
                    hparams = resolve_hparams(family, LOOKUP_IDS[operator], level)
                    rows.append(
                        run_point(sec, "wave1-levels", operator, group_name, level, hparams)
                    )

    if args.which == "phase6e":
        print("\n--- Phase 6e probe: atomic RL_FORGET and L1_SHRINK " + "-" * 44)
        for operator, grid in PHASE6E_GRIDS.items():
            for index, hparams in enumerate(grid):
                rows.append(
                    run_point(sec, "phase6e", operator, args.group, f"a{index}", hparams)
                )

    if args.which == "phase6e-fine":
        print("\n--- Phase 6e fine grid " + "-" * 72)
        for operator, grid in PHASE6E_FINE.items():
            for index, hparams in enumerate(grid):
                rows.append(
                    run_point(sec, "phase6e-fine", operator, args.group, f"f{index}", hparams)
                )

    if args.which == "phase6e-pullback":
        print(
            f"\n--- Phase 6e probe: EWC_PB (paired with "
            f"{PAIRED_DAMAGE_OPERATOR}[L{PAIRED_DAMAGE_LEVEL}]) " + "-" * 30
        )
        for group_name in (args.group, "layer2"):
            for index, hparams in enumerate(PHASE6E_PULLBACK_GRID):
                rows.append(
                    run_paired_point(
                        sec, "phase6e-pullback", PAIRED_DAMAGE_OPERATOR,
                        PAIRED_DAMAGE_LEVEL, "EWC_PB", group_name,
                        f"a{index}", hparams,
                    )
                )

    if args.which == "phase6e-levels":
        print("\n--- Phase 6e: calibrated levels 1-5 on two groups " + "-" * 45)
        for operator in ("RL_FORGET", "L1_SHRINK"):
            for group_name in (args.group, "layer2"):
                for level in range(1, 6):
                    family = OPERATORS[operator][0]
                    hparams = resolve_hparams(family, LOOKUP_IDS[operator], level)
                    rows.append(
                        run_point(sec, "phase6e-levels", operator, group_name, level, hparams)
                    )
        for group_name in (args.group, "layer2"):
            for level in range(1, 6):
                hparams = resolve_hparams("smoothing", LOOKUP_IDS["EWC_PB"], level)
                rows.append(
                    run_paired_point(
                        sec, "phase6e-levels", PAIRED_DAMAGE_OPERATOR,
                        PAIRED_DAMAGE_LEVEL, "EWC_PB", group_name, level, hparams,
                    )
                )

    if args.which in ("all", "confirm"):
        print("\n--- PASS 3: confirmation on fc (GA and WNOISE) " + "-" * 48)
        for operator in ("GA", "WNOISE"):
            for index, hparams in enumerate(PROBE_GRIDS[operator]):
                rows.append(run_point(sec, "confirm", operator, "fc", f"p{index}", hparams))

    elapsed = time.perf_counter() - started

    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pass-specific filename so a later sweep cannot silently overwrite the raw
    # evidence behind an earlier ladder.
    stem = "intensity" if args.which == "all" else args.which
    raw_path = out_dir / f"{stem}_sweep_raw.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    hash_after = sha256(checkpoint)
    print("\n" + "=" * 100)
    print(f"  SEC calls              {len(rows)}")
    print(f"  sweep runtime          {elapsed:.1f} s  ({elapsed / max(len(rows), 1):.2f} s/call)")
    print(f"  failures               {sum(1 for r in rows if r['status'] != 'ok')}")
    print(f"  raw csv                {raw_path.relative_to(PROJECT_ROOT)}")
    print(f"  CHECKPOINT UNCHANGED   {hash_before == hash_after}")

    return 0 if hash_before == hash_after else 1


if __name__ == "__main__":
    raise SystemExit(main())
