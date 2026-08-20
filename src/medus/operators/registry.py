"""Operator registry: gene value + intensity level -> executable operator.

This module is the only place where a chromosome's **ordinal** intensity level
becomes a **concrete** hyperparameter. Nothing else in the codebase may hard-code
a learning rate or an epoch count -- they all come from
``configs/operators/lookup.yaml`` through :func:`resolve_hparams`.

Intensity semantics
-------------------
``0`` is ``OFF`` and means *skip this operator entirely*; it never indexes the
lookup table. Levels ``1..5`` map onto ``levels[0..4]``, so the off-by-one is
handled here, once.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from medus.operators.base import UnlearningOperator
from medus.operators.gradient import GRADIENT_OPERATORS
from medus.operators.smoothing import SMOOTHING_OPERATORS
from medus.utils.config import load_config

#: Intensity level meaning ``skip``. Never used as a lookup index.
LEVEL_OFF = 0
#: Highest valid intensity level.
MAX_LEVEL = 5


def _implementations(family: str) -> dict[str, Any]:
    if family == "gradient":
        return GRADIENT_OPERATORS
    if family == "smoothing":
        return SMOOTHING_OPERATORS
    raise KeyError(f"unknown operator family '{family}' (expected gradient/smoothing)")


@lru_cache(maxsize=1)
def load_lookup(path: str = "operators/lookup.yaml") -> dict[str, Any]:
    """Load and cache the operator lookup table."""
    return load_config(path)


def _family_key(family: str) -> str:
    if family == "gradient":
        return "gradient_operators"
    if family == "smoothing":
        return "smoothing_operators"
    raise KeyError(f"unknown operator family '{family}' (expected gradient/smoothing)")


def operator_spec(family: str, operator_id: int) -> dict[str, Any]:
    """Return the lookup-table entry for one operator.

    Raises
    ------
    KeyError
        If ``operator_id`` is not a valid gene value for this family. Operator
        IDs are contiguous from 0 precisely so a gene can be validated this way.
    """
    table = load_lookup()[_family_key(family)]
    if operator_id not in table:
        raise KeyError(
            f"{family} operator id {operator_id} is out of range; "
            f"valid ids are 0..{len(table) - 1}"
        )
    return table[operator_id]


def n_operators(family: str) -> int:
    """Number of operators in a family -- the upper bound for the ``g``/``s`` genes."""
    return len(load_lookup()[_family_key(family)])


def resolve_hparams(family: str, operator_id: int, level: int) -> dict[str, Any]:
    """Map an ordinal intensity level to concrete hyperparameters.

    Parameters
    ----------
    level:
        ``0`` (OFF) returns an empty dict -- the caller must skip the operator.
        ``1..5`` index ``levels[level - 1]``.

    Raises
    ------
    ValueError
        If ``level`` is outside ``0..5``.
    """
    if not LEVEL_OFF <= level <= MAX_LEVEL:
        raise ValueError(
            f"intensity level {level} out of range; expected {LEVEL_OFF}..{MAX_LEVEL}"
        )
    if level == LEVEL_OFF:
        return {}

    spec = operator_spec(family, operator_id)
    levels = spec["levels"]
    if len(levels) != MAX_LEVEL:
        raise ValueError(
            f"operator '{spec['name']}' defines {len(levels)} intensity levels, "
            f"expected {MAX_LEVEL}"
        )
    return dict(levels[level - 1])


def is_selectable(family: str, operator_id: int) -> bool:
    """Can a chromosome choose this operator?

    Selectability is a property of the lookup table, **not** of whether an
    implementation exists. After the Phase 6e atomicity cleanup two operators are
    implemented but deliberately not selectable:

    * ``RL`` (gradient id 2) -- composite: a random-label pass over ``D_f``
      *followed by* a retain pass over ``D_r``. Two atomic actions in one entry.
    * ``L1_SPARSE`` (smoothing id 0) -- composite: retain cross-entropy *plus* an
      L1 penalty, i.e. a retain update bundled inside a smoothing operator.

    Both are kept as runnable baseline/ablation references (the dissertation
    compares MED-US strategies against published methods), but the MED-US
    operator library itself contains only atomic operators, so neither may appear
    in a chromosome. Entries that are merely unported (``BE``, ``AMUN``, ``FF``)
    are non-selectable for the same reason via the same field.
    """
    return bool(operator_spec(family, operator_id).get("selectable", False))


def build_operator(family: str, operator_id: int) -> UnlearningOperator:
    """Instantiate the operator selected by a ``g`` or ``s`` gene value.

    Raises
    ------
    NotImplementedError
        If the operator is declared in the lookup table but not yet ported.
    """
    spec = operator_spec(family, operator_id)
    name = spec["name"]

    table = _implementations(family)
    if name not in table:
        raise NotImplementedError(
            f"{family} operator '{name}' (id {operator_id}) is declared in "
            f"configs/operators/lookup.yaml but has no implementation yet. "
            f"Implemented: {sorted(table)}"
        )
    return table[name]()


def describe(family: str, operator_id: int, level: int) -> str:
    """One-line human-readable description, used in decoded-strategy logs."""
    spec = operator_spec(family, operator_id)
    if level == LEVEL_OFF:
        return f"{spec['name']}[OFF]"
    level_name = load_lookup()["intensity_levels"][level]
    hparams = resolve_hparams(family, operator_id, level)
    rendered = ", ".join(f"{k}={v}" for k, v in hparams.items())
    return f"{spec['name']}[{level_name}: {rendered}]"


def implemented_operator_ids(family: str) -> list[int]:
    """Lookup-table IDs of the operators in ``family`` that are implemented.

    IDs are **not** assumed to be contiguous or to start at 0: ``WNOISE`` is
    smoothing ID 4 while IDs 0-3 are declared but unported. Callers that need a
    selectable set (notably ``ChromosomeBounds``) must use these IDs rather than
    a count, otherwise gene value 0 would silently resolve to an unimplemented
    operator.
    """
    table = _implementations(family)
    return [
        operator_id
        for operator_id in range(n_operators(family))
        if operator_spec(family, operator_id)["name"] in table
    ]


def implemented_operators(family: str) -> list[str]:
    """Names of the operators in ``family`` that currently have implementations."""
    return [
        operator_spec(family, operator_id)["name"]
        for operator_id in implemented_operator_ids(family)
    ]


def selectable_operator_ids(family: str) -> list[int]:
    """Lookup-table IDs a chromosome may actually choose.

    This -- not :func:`implemented_operator_ids` -- is what
    :class:`~medus.chromosome.genome.ChromosomeBounds` is built from. The two
    differ by the composite operators (``RL``, ``L1_SPARSE``), which are
    implemented and runnable as baselines but are not part of the atomic MED-US
    operator library. Every selectable ID is checked to be implemented, so a
    lookup-table typo cannot open a hole that only fails mid-evaluation.
    """
    table = _implementations(family)
    ids = []
    for operator_id in range(n_operators(family)):
        spec = operator_spec(family, operator_id)
        if not spec.get("selectable", False):
            continue
        if spec["name"] not in table:
            raise NotImplementedError(
                f"{family} operator '{spec['name']}' (id {operator_id}) is marked "
                f"selectable in configs/operators/lookup.yaml but has no "
                f"implementation. Mark it `selectable: false` or implement it."
            )
        ids.append(operator_id)
    return ids


def selectable_operators(family: str) -> list[str]:
    """Names of the operators a chromosome may choose, in gene order."""
    return [
        operator_spec(family, operator_id)["name"]
        for operator_id in selectable_operator_ids(family)
    ]
