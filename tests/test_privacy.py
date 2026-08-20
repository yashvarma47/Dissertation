"""Phase 6 smoke tests: the membership inference attack behind objective f3."""

from __future__ import annotations

import numpy as np
import pytest

from medus.evaluation.privacy import (
    PRIVACY_METRICS,
    SCORE_TYPES,
    compute_mia_auc,
    get_privacy_metric,
    leakage_from_auc,
    membership_scores,
)


def make_scores(member_loss, nonmember_loss):
    """Build the four arrays ``compute_mia_auc`` expects from two loss lists.

    Confidence is derived as ``exp(-loss)``, which is monotone-decreasing in
    loss just like the real relationship.
    """
    member_loss = np.asarray(member_loss, dtype=np.float64)
    nonmember_loss = np.asarray(nonmember_loss, dtype=np.float64)
    return dict(
        member_loss=member_loss,
        member_confidence=np.exp(-member_loss),
        nonmember_loss=nonmember_loss,
        nonmember_confidence=np.exp(-nonmember_loss),
    )


# --------------------------------------------------------------------------
# leakage transform
# --------------------------------------------------------------------------

def test_chance_level_auc_means_zero_leakage() -> None:
    assert leakage_from_auc(0.5) == pytest.approx(0.0)


def test_perfect_attack_means_maximum_leakage() -> None:
    assert leakage_from_auc(1.0) == pytest.approx(1.0)


def test_inverted_attack_also_means_maximum_leakage() -> None:
    """AUC far BELOW 0.5 is also a leak -- the Streisand effect.

    Aggressive unlearning can make D_f anomalously badly fit, which identifies
    it just as surely. A naive ``auc - 0.5`` objective would reward that.
    """
    assert leakage_from_auc(0.0) == pytest.approx(1.0)
    assert leakage_from_auc(0.3) == pytest.approx(leakage_from_auc(0.7))


def test_leakage_is_bounded() -> None:
    for auc in np.linspace(0.0, 1.0, 21):
        assert 0.0 <= leakage_from_auc(auc) <= 1.0


# --------------------------------------------------------------------------
# score construction
# --------------------------------------------------------------------------

def test_neg_loss_score_ranks_low_loss_as_member_like() -> None:
    scores = membership_scores(np.array([0.1, 2.0]), np.array([0.9, 0.1]), "neg_loss")
    assert scores[0] > scores[1]


def test_confidence_score_ranks_high_confidence_as_member_like() -> None:
    scores = membership_scores(np.array([0.1, 2.0]), np.array([0.9, 0.1]), "confidence")
    assert scores[0] > scores[1]


def test_unknown_score_type_raises() -> None:
    with pytest.raises(KeyError, match="unknown score_type"):
        membership_scores(np.array([1.0]), np.array([0.5]), "nonsense")


# --------------------------------------------------------------------------
# the attack
# --------------------------------------------------------------------------

def test_memorised_members_are_detected() -> None:
    """Members with near-zero loss and non-members with high loss => AUC ~ 1."""
    result = compute_mia_auc(**make_scores([0.001] * 50, [3.0] * 50))
    assert result.auc == pytest.approx(1.0)
    assert result.leakage == pytest.approx(1.0)


def test_identical_distributions_give_chance_level() -> None:
    result = compute_mia_auc(**make_scores([1.0] * 50, [1.0] * 50))
    assert result.auc == pytest.approx(0.5)
    assert result.leakage == pytest.approx(0.0)


def test_inverted_distributions_are_detected_as_leakage() -> None:
    """Members fitted WORSE than non-members still leaks membership."""
    result = compute_mia_auc(**make_scores([3.0] * 50, [0.001] * 50))
    assert result.auc == pytest.approx(0.0)
    assert result.leakage == pytest.approx(1.0)


def test_partial_separation_gives_intermediate_auc() -> None:
    rng = np.random.default_rng(0)
    result = compute_mia_auc(
        **make_scores(rng.normal(0.5, 0.3, 500), rng.normal(1.0, 0.3, 500))
    )
    assert 0.5 < result.auc < 1.0
    assert result.leakage == pytest.approx(2 * abs(result.auc - 0.5))


def test_both_score_types_are_reported() -> None:
    result = compute_mia_auc(**make_scores([0.1] * 20, [2.0] * 20))
    assert set(result.auc_by_score_type) == set(SCORE_TYPES)
    assert result.auc == result.auc_by_score_type["neg_loss"]


def test_score_type_selects_the_reported_auc() -> None:
    scores = make_scores([0.1] * 20, [2.0] * 20)
    by_loss = compute_mia_auc(**scores, score_type="neg_loss")
    by_confidence = compute_mia_auc(**scores, score_type="confidence")
    assert by_loss.score_type == "neg_loss"
    assert by_confidence.score_type == "confidence"
    assert by_confidence.auc == by_confidence.auc_by_score_type["confidence"]


def test_group_sizes_are_recorded() -> None:
    result = compute_mia_auc(**make_scores([0.1] * 12, [2.0] * 34))
    assert result.n_members == 12
    assert result.n_nonmembers == 34


def test_unbalanced_groups_are_accepted() -> None:
    """AUC is insensitive to class imbalance, so this must not raise."""
    result = compute_mia_auc(**make_scores([0.01] * 500, [3.0] * 10))
    assert result.auc == pytest.approx(1.0)


def test_empty_group_raises() -> None:
    with pytest.raises(ValueError, match="needs both groups"):
        compute_mia_auc(**make_scores([], [1.0, 2.0]))
    with pytest.raises(ValueError, match="needs both groups"):
        compute_mia_auc(**make_scores([1.0, 2.0], []))


def test_all_nonfinite_scores_raise_rather_than_return_nan() -> None:
    """A destroyed model should fail loudly, not silently poison the objective."""
    with pytest.raises(ValueError, match="non-finite"):
        compute_mia_auc(**make_scores([np.nan, np.inf], [1.0, 2.0]))


def test_result_is_json_serialisable() -> None:
    import json

    json.dumps(compute_mia_auc(**make_scores([0.1] * 5, [2.0] * 5)).to_dict())


# --------------------------------------------------------------------------
# pluggability
# --------------------------------------------------------------------------

def test_mia_auc_is_the_registered_default() -> None:
    assert get_privacy_metric("mia_auc") is compute_mia_auc


def test_rmia_is_registered_but_refuses_to_run() -> None:
    """RMIA must be reachable by name yet explicitly unavailable in the loop."""
    assert "rmia_auc" in PRIVACY_METRICS
    with pytest.raises(NotImplementedError, match="shadow models"):
        get_privacy_metric("rmia_auc")()


def test_unknown_metric_raises() -> None:
    with pytest.raises(KeyError, match="unknown privacy metric"):
        get_privacy_metric("nonsense")
