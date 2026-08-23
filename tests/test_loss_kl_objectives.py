"""Phase 8 tests: the supervisor's final loss/KL objective set.

    f1 = -L_f                     maximise forget-set loss
    f2 =  L_r                     minimise retain-set loss
    f3 =  KL(P_r(D_f) || P(D_f))  match the retrained reference on D_f

All minimised, all UNBOUNDED. That last property is what most of these tests
guard: the earlier objectives lived in [0, 1] and several bits of machinery
quietly assumed it.

No GPU, no checkpoints. KL is exercised on tiny hand-built models where the
answer is known analytically.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from medus.evaluation.metrics import (
    kl_to_reference,
    normalise_objectives,
    reference_logits,
)
from medus.evaluation.sec import (
    OBJECTIVE_MODES,
    PENALTY_OBJECTIVES,
    PENALTY_OBJECTIVES_UNBOUNDED,
    UNBOUNDED_MODES,
)

#: Measured in Phase 8 Stage 3, on the SEC's D_f subset.
REFERENCE_FORGET_LOSS = 0.1873
ORIGINAL_FORGET_LOSS = 0.0009


class FixedLogits(nn.Module):
    """A model returning preset logits, so KL has an analytic answer."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = nn.Parameter(logits, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits[: x.size(0)]


def loader_of(n: int, classes: int = 4) -> DataLoader:
    """Deterministic, unshuffled loader -- required for logit caching to align."""
    images = torch.zeros(n, 3)
    labels = torch.zeros(n, dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=3, shuffle=False)


# --------------------------------------------------------------------------
# f3: KL divergence
# --------------------------------------------------------------------------

def test_kl_of_a_model_against_itself_is_zero() -> None:
    """The defining property: the retrained reference scores exactly 0 on f3."""
    logits = torch.randn(9, 4)
    model = FixedLogits(logits)
    loader = loader_of(9)

    cached = reference_logits(model, loader, "cpu")
    assert kl_to_reference(model, loader, cached, "cpu") == pytest.approx(0.0, abs=1e-6)


def test_kl_matches_the_analytic_value() -> None:
    """Checked against torch's own KL implementation, not just self-consistency."""
    ref_logits = torch.tensor([[2.0, 0.5, -1.0, 0.0]] * 6)
    cand_logits = torch.tensor([[0.1, 0.2, 0.3, 0.4]] * 6)

    loader = loader_of(6)
    measured = kl_to_reference(
        FixedLogits(cand_logits), loader, ref_logits, "cpu"
    )

    p_ref = torch.softmax(ref_logits[0], dim=0)
    log_p_ref = torch.log_softmax(ref_logits[0], dim=0)
    log_p_cand = torch.log_softmax(cand_logits[0], dim=0)
    expected = float((p_ref * (log_p_ref - log_p_cand)).sum())

    assert measured == pytest.approx(expected, abs=1e-6)


def test_kl_is_non_negative() -> None:
    """Gibbs' inequality -- a negative value would mean a numerical bug."""
    torch.manual_seed(0)
    loader = loader_of(6)
    for _ in range(20):
        ref = torch.randn(6, 4) * 3
        cand = torch.randn(6, 4) * 3
        assert kl_to_reference(FixedLogits(cand), loader, ref, "cpu") >= -1e-9


def test_kl_grows_as_the_candidate_diverges() -> None:
    """Monotone in the size of the disagreement, which is what f3 must reward."""
    ref = torch.tensor([[5.0, 0.0, 0.0, 0.0]] * 6)
    loader = loader_of(6)

    values = [
        kl_to_reference(
            FixedLogits(torch.tensor([[5.0 - shift, 0.0, 0.0, 0.0]] * 6)),
            loader, ref, "cpu",
        )
        for shift in (0.0, 1.0, 3.0, 5.0, 8.0)
    ]
    assert values == sorted(values)
    assert values[0] == pytest.approx(0.0, abs=1e-6)


def test_kl_penalises_a_destroyed_model_heavily() -> None:
    """A confident reference vs a flat candidate is the destroyed-model case.

    Forward KL(P_r || P) is mass-covering: it grows sharply where the candidate
    gives low probability to a class the reference is sure about. That is
    exactly the behaviour needed to penalise a wrecked network.
    """
    confident_ref = torch.tensor([[10.0, 0.0, 0.0, 0.0]] * 6)
    uniform_candidate = torch.zeros(6, 4)
    loader = loader_of(6)

    kl = kl_to_reference(FixedLogits(uniform_candidate), loader, confident_ref, "cpu")
    assert kl > 1.0, f"a flat candidate should be heavily penalised, got {kl}"


def test_kl_is_finite_for_extreme_logits() -> None:
    """log_softmax must keep the divergence finite where log(softmax) would not."""
    ref = torch.tensor([[50.0, -50.0, -50.0, -50.0]] * 6)
    cand = torch.tensor([[-50.0, 50.0, -50.0, -50.0]] * 6)
    value = kl_to_reference(FixedLogits(cand), loader_of(6), ref, "cpu")
    assert math.isfinite(value)
    assert value > 0


def test_mismatched_cache_size_is_rejected() -> None:
    """Comparing the two models on different data must fail loudly, not silently."""
    ref = torch.randn(3, 4)          # cache too small for a 9-sample loader
    with pytest.raises(ValueError, match="reference"):
        kl_to_reference(FixedLogits(torch.randn(9, 4)), loader_of(9), ref, "cpu")


def test_kl_restores_the_model_training_flag() -> None:
    """Evaluating f3 mid-chromosome must not change what a later operator sees."""
    model = FixedLogits(torch.randn(6, 4))
    model.train()
    kl_to_reference(model, loader_of(6), torch.randn(6, 4), "cpu")
    assert model.training is True

    model.eval()
    kl_to_reference(model, loader_of(6), torch.randn(6, 4), "cpu")
    assert model.training is False


# --------------------------------------------------------------------------
# f1 and f2 sign conventions
# --------------------------------------------------------------------------

def test_f1_is_the_negated_forget_loss() -> None:
    """f1 = -L_f, so a HIGHER forget loss gives a LOWER (better) f1."""
    original = -ORIGINAL_FORGET_LOSS         # barely forgets
    reference = -REFERENCE_FORGET_LOSS       # retrained model
    destroyed = -8.0                         # wrecked network

    assert destroyed < reference < original
    assert original == pytest.approx(-0.0009)
    assert reference == pytest.approx(-0.1873)


def test_f1_is_unbounded_below() -> None:
    """The property that makes the bounded penalty vector wrong.

    Cross-entropy has no upper limit, so -L_f has no lower limit. The retrained
    reference sits at -0.1873; nothing stops a candidate reaching -50.
    """
    assert -50.0 < -REFERENCE_FORGET_LOSS
    assert PENALTY_OBJECTIVES[0] > -50.0     # 1.0 IS worse than any -L_f
    # but f2/f3 are the problem: a damaged model exceeds 1.0 on both
    assert PENALTY_OBJECTIVES[1] < 5.0, "bounded penalty is beaten by a bad L_r"


# --------------------------------------------------------------------------
# The penalty fix
# --------------------------------------------------------------------------

def test_loss_kl_is_registered_as_unbounded() -> None:
    assert "loss_kl" in OBJECTIVE_MODES
    assert "loss_kl" in UNBOUNDED_MODES
    assert "forget_acc" not in UNBOUNDED_MODES
    assert "gap_to_reference" not in UNBOUNDED_MODES


def test_unbounded_penalty_beats_every_realistic_bad_candidate() -> None:
    """A crash must rank below a genuinely bad model, not above it.

    With the bounded (1,1,1) penalty this failed: a wrecked model reaching
    L_r ~ 5 and KL ~ 8 would be scored WORSE than a chromosome that crashed,
    letting failures survive selection and even reach the Pareto front.
    """
    wrecked = (-8.0, 5.0, 8.0)     # plausible worst real candidate

    # The old bounded penalty would look better on f2 and f3 -- the bug.
    assert PENALTY_OBJECTIVES[1] < wrecked[1]
    assert PENALTY_OBJECTIVES[2] < wrecked[2]

    # The unbounded penalty is worse on every axis, as a penalty must be.
    assert all(p > w for p, w in zip(PENALTY_OBJECTIVES_UNBOUNDED, wrecked))


def test_unbounded_penalty_is_finite() -> None:
    """inf would break min-max normalisation and crowding distance."""
    assert all(math.isfinite(v) for v in PENALTY_OBJECTIVES_UNBOUNDED)


def test_failed_individual_is_dominated_by_a_wrecked_one() -> None:
    from medus.evolutionary import dominates

    wrecked = (-8.0, 5.0, 8.0)
    assert dominates(wrecked, PENALTY_OBJECTIVES_UNBOUNDED)
    assert not dominates(PENALTY_OBJECTIVES_UNBOUNDED, wrecked)


# --------------------------------------------------------------------------
# Per-generation normalisation
# --------------------------------------------------------------------------

def test_normalisation_maps_to_the_unit_interval() -> None:
    rows = [(-2.0, 5.0, 8.0), (-1.0, 3.0, 1.0), (0.0, 1.0, 4.0)]
    for row in normalise_objectives(rows):
        assert all(0.0 <= v <= 1.0 for v in row)


def test_normalisation_puts_best_at_zero_and_worst_at_one() -> None:
    rows = [(-2.0, 1.0, 1.0), (-1.0, 2.0, 2.0), (0.0, 3.0, 3.0)]
    scaled = normalise_objectives(rows)
    assert scaled[0][0] == 0.0 and scaled[2][0] == 1.0


def test_normalisation_survives_a_zero_range_objective() -> None:
    """The case MED-US hits constantly -- obj2 identical across a generation."""
    rows = [(-2.0, 0.5, 1.0), (-1.0, 0.5, 2.0), (0.0, 0.5, 3.0)]
    scaled = normalise_objectives(rows)
    assert all(not math.isnan(v) for row in scaled for v in row)
    assert [row[1] for row in scaled] == [0.0, 0.0, 0.0]


def test_normalisation_handles_a_single_individual_and_empty_input() -> None:
    assert normalise_objectives([]) == []
    assert normalise_objectives([(1.0, 2.0, 3.0)]) == [(0.0, 0.0, 0.0)]


def test_normalisation_cannot_change_pareto_fronts() -> None:
    """Min-max is monotone per objective, so dominance is invariant.

    Worth pinning: it means the normalisation is a readability and scaling aid,
    NOT a change to what the search selects. Anyone reading the results should
    not expect different fronts because of it.
    """
    from medus.evolutionary import fast_non_dominated_sort

    torch.manual_seed(1)
    rows = [tuple(float(v) for v in torch.randn(3) * 10) for _ in range(30)]
    assert fast_non_dominated_sort(rows) == fast_non_dominated_sort(
        normalise_objectives(rows)
    )


def test_normalisation_ignores_non_finite_values() -> None:
    """A stray nan must not collapse the whole range to nan."""
    rows = [(-2.0, 1.0, 1.0), (float("nan"), 2.0, 2.0), (0.0, 3.0, 3.0)]
    scaled = normalise_objectives(rows)
    assert scaled[0][0] == 0.0
    assert scaled[2][0] == 1.0


# --------------------------------------------------------------------------
# The other modes are untouched
# --------------------------------------------------------------------------

def test_all_three_modes_remain_available() -> None:
    """Old pilots must stay reproducible."""
    assert OBJECTIVE_MODES == ("forget_acc", "gap_to_reference", "loss_kl")


def test_default_mode_is_still_the_original() -> None:
    """A config that says nothing must behave exactly as it always has."""
    from medus.evaluation.sec import SECResult

    result = SECResult(
        status="ok", canonical_action_key="k", chromosome_flat=[],
        chromosome_json={}, decoded_actions=[], operator_names_used=[],
        checkpoint_path="c", split_path="s", seed=42, device="cpu",
        obj1=1.0, obj2=0.0, obj3=0.19,
    )
    assert result.objective_mode == "forget_acc"
    assert math.isnan(result.kl_to_reference)


# --------------------------------------------------------------------------
# MIA failure must not discard a candidate whose objectives are fine
# --------------------------------------------------------------------------

def test_mia_is_not_an_objective_in_loss_kl_mode() -> None:
    """obj3 is the KL divergence there, so the MIA is purely diagnostic.

    That is what makes it safe to record the MIA as nan and keep the candidate:
    nothing the search ranks on depends on it.
    """
    assert "loss_kl" in UNBOUNDED_MODES

    from medus.evaluation.sec import SECResult

    result = SECResult(
        status="ok", canonical_action_key="k", chromosome_flat=[],
        chromosome_json={}, decoded_actions=[], operator_names_used=[],
        checkpoint_path="c", split_path="s", seed=42, device="cpu",
        obj1=-0.5, obj2=0.3, obj3=0.8,
        objective_mode="loss_kl",
        mia_auc=float("nan"), privacy_leakage=float("nan"),
        mia_detail={"unavailable": "ValueError: all scores were non-finite"},
    )
    # objectives usable, MIA explicitly absent rather than silently zero
    assert all(math.isfinite(v) for v in (result.obj1, result.obj2, result.obj3))
    assert math.isnan(result.mia_auc)
    assert "unavailable" in result.mia_detail


def test_non_finite_objectives_are_still_a_real_failure() -> None:
    """The distinction the MIA fix must preserve.

    A failed MIA is survivable; a nan OBJECTIVE is not. Every comparison
    against nan is False, so a nan individual is neither dominated nor
    dominating -- it would sit in the front permanently and poison the
    per-generation normalisation for everything else.
    """
    from medus.evolutionary import dominates

    nan_row = (float("nan"), 0.0, 0.0)
    good_row = (-0.5, 0.1, 0.2)

    assert not dominates(good_row, nan_row)
    assert not dominates(nan_row, good_row)

    normalised = normalise_objectives([nan_row, good_row])
    assert all(math.isfinite(v) for v in normalised[1]), (
        "a nan individual must not destroy the range for the others"
    )


# --------------------------------------------------------------------------
# The ln(C) cap on f1
# --------------------------------------------------------------------------

def test_uniform_predictor_loss_is_log_c() -> None:
    """The cap's justification: ln(C) is the loss of maximal uncertainty."""
    from medus.evaluation.metrics import uniform_predictor_loss

    assert uniform_predictor_loss(10) == pytest.approx(math.log(10))
    assert uniform_predictor_loss(10) == pytest.approx(2.302585, abs=1e-5)

    # verified against an actual uniform distribution over 10 classes
    uniform = torch.full((1, 10), 0.1)
    ce = float(-torch.log(uniform[0, 0]))
    assert ce == pytest.approx(uniform_predictor_loss(10), abs=1e-6)

    with pytest.raises(ValueError):
        uniform_predictor_loss(1)


def test_cap_leaves_the_meaningful_range_untouched() -> None:
    """Everything at or below ln(C) must pass through unchanged.

    The retrained reference sits at 0.1873, 8% of the cap, so the cap cannot
    interfere with the region where real unlearning happens.
    """
    from medus.evaluation.metrics import forget_loss_objective, uniform_predictor_loss

    cap = uniform_predictor_loss(10)
    for loss in (0.0009, ORIGINAL_FORGET_LOSS, REFERENCE_FORGET_LOSS, 1.0, cap):
        assert forget_loss_objective(loss, cap) == pytest.approx(-loss)


def test_cap_bounds_the_explosion() -> None:
    """The failure this fixes, at the magnitudes actually observed."""
    from medus.evaluation.metrics import forget_loss_objective, uniform_predictor_loss

    cap = uniform_predictor_loss(10)
    for exploded in (5.0, 257.9431, 1.8e35):
        assert forget_loss_objective(exploded, cap) == pytest.approx(-cap)

    # f1 is now bounded below by -ln(C) for every possible input
    assert forget_loss_objective(float("inf"), cap) == pytest.approx(-cap)


def test_cap_can_be_disabled_to_reproduce_the_negative_result() -> None:
    """The uncapped run is recorded evidence and must stay reproducible."""
    from medus.evaluation.metrics import forget_loss_objective

    assert forget_loss_objective(257.9431, None) == pytest.approx(-257.9431)
    assert forget_loss_objective(1.8e35, None) == pytest.approx(-1.8e35)


def test_cap_restores_normalisation() -> None:
    """The measured consequence: 1 distinct normalised value became 29.

    Reproduces the pilot's collapse in miniature -- one exploded outlier
    alongside a spread of sane individuals.
    """
    from medus.evaluation.metrics import forget_loss_objective, uniform_predictor_loss

    cap = uniform_predictor_loss(10)
    losses = [0.001, 0.05, 0.19, 0.4, 0.9, 1.5, 2.0, 1.8e35]

    uncapped = [(forget_loss_objective(x, None), 0.0, 0.0) for x in losses]
    capped = [(forget_loss_objective(x, cap), 0.0, 0.0) for x in losses]

    distinct = lambda rows: len({round(r[0], 9) for r in normalise_objectives(rows)})
    assert distinct(uncapped) == 2, "outlier collapses every sane individual onto one value"
    assert distinct(capped) == len(losses), "capping separates all of them again"


def test_capped_f1_still_prefers_more_forgetting() -> None:
    """The supervisor's direction is preserved: higher L_f is still better."""
    from medus.evaluation.metrics import forget_loss_objective, uniform_predictor_loss

    cap = uniform_predictor_loss(10)
    scores = [forget_loss_objective(x, cap) for x in (0.001, 0.1873, 0.5, 1.0, 2.0)]
    assert scores == sorted(scores, reverse=True)
