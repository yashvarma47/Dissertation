"""Objectives, privacy metrics, and the Solution Evaluation Component (SEC).

``metrics.py``   Forward-pass accuracy/loss on ``D_f`` / ``D_r`` / ``D_T``, and
                 the objective transforms.
``privacy.py``   Pluggable privacy metric. ``mia_auc`` -- a cheap forward-pass
                 membership inference attack -- is the default inside the search.
``sec.py``       The SEC: reset to ``theta_original`` -> execute the decoded
                 strategy -> evaluate by forward passes -> return ``(f1, f2, f3)``.

Objectives (all **minimised**, per NSGA-II convention)
------------------------------------------------------
======  ==========================  =====================================
``f1``  forgetting                  ``forget_acc`` -- accuracy on ``D_f``
``f2``  utility loss                normalised drop in test accuracy
``f3``  privacy leakage             ``2 * |MIA AUC - 0.5|``
======  ==========================  =====================================

Sign convention -- read this before interpreting any result. The identity
chromosome scores ``f1 = 1.0``, which is the **worst** forgetting value: the
model is untouched and still remembers ``D_f`` perfectly. It is the baseline,
not a success. ``forgetting_score = 1 - forget_acc`` is the human-readable
counterpart and must never be used as the objective, since NSGA-II minimises.

Privacy plug-in policy
----------------------
``privacy_metric = "mia_auc"`` is the default everywhere inside the search loop.
Full RMIA (~128 shadow models) is far too expensive per chromosome on a 4 GB GPU
and is reserved as an optional *post-hoc* validation of the final Pareto front.

.. todo::
   If the supervisor later confirms RMIA must be the primary ``f3``, only the
   privacy back-end changes: register an ``rmia_auc`` implementation in
   ``PRIVACY_METRICS`` and switch ``privacy_metric`` in the config. The SEC
   interface and every caller stay untouched.
"""

from medus.evaluation.metrics import (
    EvalOutput,
    evaluate,
    forgetting_objective,
    memorisation_gap_objective,
    reference_logits,
    normalise_objectives,
    kl_to_reference,
    uniform_predictor_loss,
    forget_loss_band_objective,
    forget_loss_objective,
    forgetting_score,
    utility_objective,
)
from medus.evaluation.privacy import (
    PRIVACY_METRICS,
    PrivacyResult,
    compute_mia_auc,
    get_privacy_metric,
    leakage_from_auc,
    membership_scores,
)
from medus.evaluation.sec import (
    OBJECTIVE_MODES,
    UNBOUNDED_MODES,
    PENALTY_OBJECTIVES_UNBOUNDED,
    PENALTY_OBJECTIVES,
    SEC,
    SECResult,
    append_summary,
    save_result,
)

__all__ = [
    "OBJECTIVE_MODES",
    "UNBOUNDED_MODES",
    "PENALTY_OBJECTIVES_UNBOUNDED",
    "EvalOutput",
    "evaluate",
    "forgetting_objective",
    "memorisation_gap_objective",
    "reference_logits",
    "normalise_objectives",
    "kl_to_reference",
    "uniform_predictor_loss",
    "forget_loss_band_objective",
    "forget_loss_objective",
    "forgetting_score",
    "utility_objective",
    "PRIVACY_METRICS",
    "PrivacyResult",
    "compute_mia_auc",
    "get_privacy_metric",
    "leakage_from_auc",
    "membership_scores",
    "SEC",
    "SECResult",
    "PENALTY_OBJECTIVES",
    "save_result",
    "append_summary",
]
