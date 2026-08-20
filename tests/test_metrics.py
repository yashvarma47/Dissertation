"""Phase 6 smoke tests: forward-pass metrics and the objective transforms.

Objective-transform tests run on plain floats and are instant. The evaluation
tests use a tiny synthetic model and dataset so nothing here needs the GPU or
the trained checkpoint.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from medus.evaluation.metrics import (
    evaluate,
    forgetting_objective,
    forgetting_score,
    utility_objective,
)

NUM_CLASSES = 4


class PerfectModel(nn.Module):
    """Predicts the label encoded in the first feature -- 100% accurate."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        labels = x[:, 0].long()
        return torch.nn.functional.one_hot(labels, NUM_CLASSES).float() * 20.0


class ConstantModel(nn.Module):
    """Always predicts class 0."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(x.shape[0], NUM_CLASSES)
        logits[:, 0] = 20.0
        return logits


@pytest.fixture()
def loader() -> DataLoader:
    labels = torch.arange(NUM_CLASSES).repeat(8)          # 32 samples, balanced
    features = labels.float().unsqueeze(1)
    return DataLoader(TensorDataset(features, labels), batch_size=8)


# --------------------------------------------------------------------------
# evaluate()
# --------------------------------------------------------------------------

def test_perfect_model_scores_one(loader) -> None:
    output = evaluate(PerfectModel(), loader)
    assert output.accuracy == pytest.approx(1.0)
    assert output.n_samples == 32
    assert output.loss < 1e-6


def test_constant_model_scores_chance(loader) -> None:
    """Predicting one class on a balanced 4-class set gives 1/4."""
    assert evaluate(ConstantModel(), loader).accuracy == pytest.approx(0.25)


def test_per_sample_arrays_have_one_entry_per_sample(loader) -> None:
    output = evaluate(PerfectModel(), loader)
    assert output.per_sample_loss.shape == (32,)
    assert output.per_sample_confidence.shape == (32,)
    assert output.per_sample_correct.shape == (32,)
    assert output.per_sample_correct.all()


def test_per_sample_collection_can_be_skipped(loader) -> None:
    output = evaluate(PerfectModel(), loader, collect_per_sample=False)
    assert output.per_sample_loss.size == 0
    assert output.accuracy == pytest.approx(1.0)  # aggregates still computed


def test_aggregate_loss_is_the_mean_of_per_sample_losses(loader) -> None:
    output = evaluate(ConstantModel(), loader)
    assert output.loss == pytest.approx(float(output.per_sample_loss.mean()), rel=1e-5)


def test_confidence_is_a_probability(loader) -> None:
    confidence = evaluate(ConstantModel(), loader).per_sample_confidence
    assert (confidence >= 0).all() and (confidence <= 1).all()


def test_evaluation_restores_training_mode(loader) -> None:
    """Evaluating between two operators must not change what the next one sees."""
    model = PerfectModel()
    model.train()
    evaluate(model, loader)
    assert model.training is True

    model.eval()
    evaluate(model, loader)
    assert model.training is False


def test_evaluation_uses_eval_mode_internally() -> None:
    """BatchNorm must use running stats, or accuracy depends on batch grouping."""
    seen: list[bool] = []

    class ModeRecorder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(self.bn.training)
            return torch.zeros(x.shape[0], NUM_CLASSES)

    model = ModeRecorder()
    model.train()
    labels = torch.zeros(8, dtype=torch.long)
    loader = DataLoader(TensorDataset(torch.randn(8, 1), labels), batch_size=4)
    evaluate(model, loader)

    assert seen and not any(seen), "forward ran in training mode during evaluation"


def test_evaluation_builds_no_gradient_graph(loader) -> None:
    """Objectives must be forward-pass only (supervisor requirement)."""

    class GradientProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(1, NUM_CLASSES)
            self.requires_grad_seen: list[bool] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.linear(x)
            self.requires_grad_seen.append(out.requires_grad)
            return out

    model = GradientProbe()
    evaluate(model, loader)
    assert not any(model.requires_grad_seen)
    assert all(p.grad is None for p in model.parameters())


def test_empty_loader_raises() -> None:
    empty = DataLoader(TensorDataset(torch.empty(0, 1), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty loader"):
        evaluate(PerfectModel(), empty)


# --------------------------------------------------------------------------
# Objective transforms
# --------------------------------------------------------------------------

def test_forgetting_objective_is_the_raw_accuracy() -> None:
    assert forgetting_objective(0.42) == pytest.approx(0.42)


def test_identity_scores_the_worst_forgetting_objective() -> None:
    """An unchanged model still remembers D_f perfectly: obj1 = 1.0 is WORST."""
    assert forgetting_objective(1.0) == pytest.approx(1.0)
    assert forgetting_score(1.0) == pytest.approx(0.0)


def test_forgetting_score_is_the_complement() -> None:
    for accuracy in (0.0, 0.25, 0.5, 1.0):
        assert forgetting_score(accuracy) == pytest.approx(1.0 - accuracy)


def test_forgetting_objective_and_score_move_oppositely() -> None:
    """Guards the sign convention that NSGA-II depends on."""
    assert forgetting_objective(0.2) < forgetting_objective(0.8)
    assert forgetting_score(0.2) > forgetting_score(0.8)


def test_utility_objective_is_zero_when_accuracy_is_preserved() -> None:
    assert utility_objective(0.9479, 0.9479) == pytest.approx(0.0)


def test_utility_objective_is_normalised() -> None:
    # lost 10% of 0.9 => 0.09 absolute => 0.1 normalised
    assert utility_objective(0.81, 0.9) == pytest.approx(0.1)


def test_utility_objective_clamps_improvements_to_zero() -> None:
    """A strategy that raises test accuracy must not get a negative objective."""
    assert utility_objective(0.96, 0.9479) == pytest.approx(0.0)


def test_utility_objective_reaches_one_when_utility_is_destroyed() -> None:
    assert utility_objective(0.0, 0.9479) == pytest.approx(1.0)


def test_utility_objective_rejects_a_nonpositive_reference() -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        utility_objective(0.5, 0.0)
