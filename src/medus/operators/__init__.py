"""Unlearning operators.

An operator modifies a model, restricted to **one layer group**. Which operator
runs on which group, and how hard, is what the chromosome encodes.

``base.py``      the ``UnlearningOperator`` interface, ``OperatorContext`` /
                 ``OperatorResult``, and ``restrict_to_group`` -- the context
                 manager that confines an operator to a single group (gradients
                 *and* BatchNorm statistics).
``gradient.py``  gradient / update operators (the ``g`` gene).
``smoothing.py`` smoothing / regularisation operators (the ``s`` gene).
``registry.py``  gene value + ordinal intensity level -> executable operator and
                 concrete hyperparameters, driven by
                 ``configs/operators/lookup.yaml``.

The atomicity rule (Phase 6e)
-----------------------------
Every **selectable** operator is a single atomic layer-wise action: one loss and
one update loop, or one direct parameter write. Published *methods* -- which
compose several atomic actions, or wrap one in a whole training procedure -- are
baseline/reference material and are never selectable by a chromosome.

Selectable library, 5 + 5:

===========  ==================  ====================================
Gene value   Gradient (``g``)    Smoothing (``s``)
===========  ==================  ====================================
``0``        ``GA``              ``SALUN``
``1``        ``FT``              ``WFISHER``
``2``        ``BS``              ``WNOISE``
``3``        ``NEGGRAD_PLUS``    ``L1_SHRINK``
``4``        ``RL_FORGET``       ``EWC_PB``
===========  ==================  ====================================

Implemented but **not selectable** -- composite methods kept as runnable
baselines: ``RL`` (random-label pass + retain pass) and ``L1_SPARSE`` (retain
cross-entropy + L1 penalty). Declared but unported: ``BE``, ``AMUN``, ``FF``.

Provenance: ``GA``, ``FT``, ``BS``, ``NEGGRAD_PLUS`` and ``WFISHER`` are
**reimplementations verified line-by-line against the reference source code**
(downloaded to ``reference_external/``); ``RL_FORGET``, ``SALUN`` and ``EWC_PB``
are **atomic actions extracted** from larger methods; ``WNOISE`` and
``L1_SHRINK`` are MED-US originals. No reference method body is copied here.
Every claim, comparison and recorded deviation is in
``docs/operator_source_inventory.md``; the atomicity audit is in
``docs/operator_method_audit.md``.

Selectable operators are **not contiguous** in the lookup table -- the selectable
gradient IDs are ``(0, 1, 3, 6, 7)`` and the smoothing IDs ``(1, 2, 4, 5, 6)`` --
so use ``registry.selectable_operator_ids`` rather than a count when building a
search space.
"""

from medus.operators.base import (
    GradientOperatorBase,
    OperatorContext,
    OperatorResult,
    UnlearningOperator,
    delta_norm,
    parameter_snapshot,
    restrict_to_group,
)
from medus.operators.gradient import (
    GRADIENT_OPERATORS,
    BoundaryShrink,
    FineTune,
    GradientAscent,
    NegGradPlus,
    RandomLabel,
    RandomLabelForget,
)
from medus.operators.registry import (
    LEVEL_OFF,
    MAX_LEVEL,
    build_operator,
    describe,
    implemented_operator_ids,
    implemented_operators,
    is_selectable,
    load_lookup,
    n_operators,
    operator_spec,
    resolve_hparams,
    selectable_operator_ids,
    selectable_operators,
)
from medus.operators.smoothing import (
    SMOOTHING_OPERATORS,
    FisherPullBack,
    L1Shrink,
    L1Sparse,
    SalUn,
    WeightNoise,
    Wfisher,
)

__all__ = [
    "UnlearningOperator",
    "GradientOperatorBase",
    "OperatorContext",
    "OperatorResult",
    "restrict_to_group",
    "parameter_snapshot",
    "delta_norm",
    "GradientAscent",
    "FineTune",
    "RandomLabel",
    "RandomLabelForget",
    "BoundaryShrink",
    "NegGradPlus",
    "GRADIENT_OPERATORS",
    "WeightNoise",
    "L1Sparse",
    "L1Shrink",
    "SalUn",
    "Wfisher",
    "FisherPullBack",
    "SMOOTHING_OPERATORS",
    "LEVEL_OFF",
    "MAX_LEVEL",
    "build_operator",
    "describe",
    "implemented_operator_ids",
    "implemented_operators",
    "is_selectable",
    "load_lookup",
    "n_operators",
    "operator_spec",
    "resolve_hparams",
    "selectable_operator_ids",
    "selectable_operators",
]
