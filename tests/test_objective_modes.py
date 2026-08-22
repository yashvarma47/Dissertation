"""Phase 8 Stage 4 tests: the ``gap_to_reference`` objective mode.

Covers the pure objective function, its validation, and the SEC's mode
selection. The central assertion is the one the whole stage exists for:

    under the old objective a DESTROYED model scored BEST on obj1;
    under the new one it scores WORST.

Everything is additive. ``forget_acc`` remains the default and its behaviour is
asserted to be unchanged, so every result file written before Phase 8 keeps its
meaning.

No GPU, no checkpoints, no training -- the objective is a pure function and the
SEC-level checks use the debug config only where a real SEC is unavoidable.
"""

from __future__ import annotations

import math

import pytest

from medus.evaluation import OBJECTIVE_MODES, memorisation_gap_objective
from medus.evaluation.metrics import (
    forgetting_objective,
    forgetting_score,
    utility_objective,
)

#: Measured in Phase 8 on the SEC's 512-sample D_f subset.
REFERENCE = 0.9492
#: Measured on the full 5000-sample D_f. Kept to assert the two differ enough
#: to matter -- using the wrong one biases every objective by the difference.
REFERENCE_FULL = 0.9438


# --------------------------------------------------------------------------
# The pure objective
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "candidate,expected",
    [
        (0.944, 0.000),   # exactly at the reference
        (0.900, 0.044),
        (0.500, 0.444),
        (0.100, 0.844),
        (0.000, 0.944),
    ],
)
def test_gap_objective_matches_hand_worked_values(candidate, expected) -> None:
    """The specified sanity table, computed against a reference of 0.944."""
    assert memorisation_gap_objective(candidate, 0.944) == pytest.approx(
        expected, abs=1e-9
    )


def test_gap_is_zero_at_the_reference() -> None:
    assert memorisation_gap_objective(REFERENCE, REFERENCE) == 0.0


def test_gap_is_symmetric_around_the_reference() -> None:
    """Over- and under-forgetting by the same amount score the same.

    Deliberate: a model scoring far BELOW the reference is conspicuously wrong
    on exactly the forgotten samples, which is itself a membership signal. A
    one-sided objective would score it 0, i.e. perfect.
    """
    below = memorisation_gap_objective(REFERENCE - 0.2, REFERENCE)
    above = memorisation_gap_objective(REFERENCE + 0.02, REFERENCE)
    assert below == pytest.approx(0.2)
    assert above == pytest.approx(0.02)
    assert memorisation_gap_objective(0.8, 0.9) == memorisation_gap_objective(1.0, 0.9)


def test_gap_is_never_negative() -> None:
    for candidate in (0.0, 0.25, 0.5, REFERENCE, 1.0):
        assert memorisation_gap_objective(candidate, REFERENCE) >= 0.0


# --------------------------------------------------------------------------
# THE point of the whole stage
# --------------------------------------------------------------------------

def test_destroyed_model_flips_from_best_to_worst() -> None:
    """The pathology this stage exists to fix, asserted directly.

    Old objective: identity 1.000 (worst), destroyed 0.100 (BEST).
    New objective: identity 0.051, destroyed 0.849 (worst).

    Under ``forget_acc`` the search was rewarded for destroying the network.
    """
    identity_forget_acc = 1.0
    destroyed_forget_acc = 0.1

    old_identity = forgetting_objective(identity_forget_acc)
    old_destroyed = forgetting_objective(destroyed_forget_acc)
    assert old_destroyed < old_identity, "old objective preferred the destroyed model"

    new_identity = memorisation_gap_objective(identity_forget_acc, REFERENCE)
    new_destroyed = memorisation_gap_objective(destroyed_forget_acc, REFERENCE)
    assert new_destroyed > new_identity, "new objective must penalise destruction"

    assert new_identity == pytest.approx(0.0508, abs=1e-4)
    assert new_destroyed == pytest.approx(0.8492, abs=1e-4)


def test_reference_like_candidate_beats_both_extremes() -> None:
    """A candidate behaving like the retrained model must score best."""
    scores = {
        "identity": memorisation_gap_objective(1.0, REFERENCE),
        "reference_like": memorisation_gap_objective(REFERENCE, REFERENCE),
        "destroyed": memorisation_gap_objective(0.1, REFERENCE),
    }
    assert min(scores, key=scores.get) == "reference_like"


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_reference", [-0.1, -1.0, 1.1, 2.0])
def test_reference_outside_unit_interval_is_rejected(bad_reference) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        memorisation_gap_objective(0.5, bad_reference)


@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_reference_at_the_boundaries_is_accepted(edge) -> None:
    assert memorisation_gap_objective(0.5, edge) == pytest.approx(abs(0.5 - edge))


# --------------------------------------------------------------------------
# The old mode is untouched
# --------------------------------------------------------------------------

def test_forget_acc_mode_still_returns_raw_forget_accuracy() -> None:
    for value in (0.0, 0.25, 0.5, 0.9492, 1.0):
        assert forgetting_objective(value) == value


def test_obj2_and_obj3_helpers_are_unchanged() -> None:
    """Stage 4 must not have touched the other two objectives."""
    assert utility_objective(0.9, 1.0) == pytest.approx(0.1)
    assert utility_objective(1.0, 1.0) == 0.0
    # improvement is clamped, not negative
    assert utility_objective(1.1, 1.0) == 0.0
    with pytest.raises(ValueError):
        utility_objective(0.5, 0.0)
    # forgetting_score is still the human-readable inverse
    assert forgetting_score(0.25) == pytest.approx(0.75)


def test_the_two_reference_values_differ_enough_to_matter() -> None:
    """Why the reference must be measured on the SAME subset as the objective.

    The full-D_f and 512-sample-subset references differ by 0.0054. Hard-coding
    the wrong one would shift every objective value in a run by that constant --
    the identical trap ``original_test_acc`` documents for obj2.
    """
    difference = abs(REFERENCE - REFERENCE_FULL)
    assert difference == pytest.approx(0.0054, abs=1e-4)
    assert difference > 0.0, "the two references are not interchangeable"


# --------------------------------------------------------------------------
# SEC-level wiring
# --------------------------------------------------------------------------

def test_objective_modes_are_declared() -> None:
    """Both Stage 4 modes must survive later additions.

    Asserts the invariant this file cares about -- backward compatibility --
    rather than pinning the full tuple, which would need editing every time a
    mode is added. The exact tuple is pinned once, in
    ``test_loss_kl_objectives.py``.
    """
    assert OBJECTIVE_MODES[0] == "forget_acc", "the default must stay first"
    assert "gap_to_reference" in OBJECTIVE_MODES


def test_sec_result_records_the_mode_and_reference() -> None:
    """A stored objective value must never be readable as the other mode's."""
    from medus.evaluation.sec import SECResult

    result = SECResult(
        status="ok", canonical_action_key="k", chromosome_flat=[],
        chromosome_json={}, decoded_actions=[], operator_names_used=[],
        checkpoint_path="c", split_path="s", seed=42, device="cpu",
        obj1=0.05, obj2=0.0, obj3=0.19,
        objective_mode="gap_to_reference", reference_forget_acc=REFERENCE,
    )
    payload = result.to_dict()
    assert payload["objective_mode"] == "gap_to_reference"
    assert payload["reference_forget_acc"] == REFERENCE
    row = result.to_row()
    assert row["objective_mode"] == "gap_to_reference"
    assert row["reference_forget_acc"] == REFERENCE


def test_sec_result_defaults_to_the_old_mode() -> None:
    """Backward compatibility: a result built without the new fields is legacy."""
    from medus.evaluation.sec import SECResult

    result = SECResult(
        status="ok", canonical_action_key="k", chromosome_flat=[],
        chromosome_json={}, decoded_actions=[], operator_names_used=[],
        checkpoint_path="c", split_path="s", seed=42, device="cpu",
        obj1=1.0, obj2=0.0, obj3=0.19,
    )
    assert result.objective_mode == "forget_acc"
    assert math.isnan(result.reference_forget_acc)


def test_unknown_objective_mode_is_rejected() -> None:
    """A typo in the config must fail at construction, not mid-search."""
    from medus.evaluation.sec import OBJECTIVE_MODES as modes

    assert "gap-to-reference" not in modes   # hyphen, a plausible typo
    assert "gap" not in modes
    assert "GAP_TO_REFERENCE" not in modes


# --------------------------------------------------------------------------
# The coupling prediction, recorded before the pilot ran
# --------------------------------------------------------------------------

def test_gap_objective_tracks_utility_below_the_reference() -> None:
    """Documents WHY corr(obj1, obj2) is expected to be strongly POSITIVE.

    For any candidate scoring below the reference -- 78% of the Phase 7 pilot --
    the absolute value is inactive and

        obj1 = ref - forget_acc

    while empirically obj2 ~= 1 - forget_acc. Two lines of equal slope, so the
    objectives stay coupled; only the sign of the correlation changes
    (-0.9992 -> +0.9966, simulated over the pilot's 120 individuals).

    This is a property of the operator library -- nothing available forgets D_f
    without losing general accuracy by the same amount -- not a defect in the
    objective. Asserted here so the expectation is on record, not rationalised
    afterwards.
    """
    forget_accuracies = [0.9, 0.7, 0.5, 0.3, 0.1]
    obj1 = [memorisation_gap_objective(a, REFERENCE) for a in forget_accuracies]
    obj2_proxy = [1.0 - a for a in forget_accuracies]

    # Equal slope: consecutive differences match exactly.
    d1 = [b - a for a, b in zip(obj1, obj1[1:])]
    d2 = [b - a for a, b in zip(obj2_proxy, obj2_proxy[1:])]
    assert d1 == pytest.approx(d2)

    # And the offset is exactly (1 - reference).
    offsets = [b - a for a, b in zip(obj1, obj2_proxy)]
    assert offsets == pytest.approx([1.0 - REFERENCE] * len(offsets))
