"""Phase 6 smoke tests: the Solution Evaluation Component.

These need the downloaded CIFAR-10 and the trained checkpoint, so the whole
module skips cleanly when either is missing. A module-scoped SEC fixture keeps
construction (data + checkpoint) to one cost for the file.

Tiny subsets are used throughout so the suite stays runnable.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from medus.chromosome import Chromosome, decode
from medus.evaluation import PENALTY_OBJECTIVES, SEC, append_summary, save_result
from medus.utils.config import load_config, resolve_path

pytestmark = pytest.mark.slow


def _requirements_present(cfg: dict) -> str | None:
    if not (resolve_path(cfg["data"]["root"]) / "cifar-10-batches-py").is_dir():
        return "CIFAR-10 not downloaded; run experiments/prepare_data.py"
    if not resolve_path(cfg["sec"]["checkpoint"]).is_file():
        return "trained checkpoint missing; run experiments/train_original.py"
    return None


@pytest.fixture(scope="module")
def cfg() -> dict:
    config = load_config("evaluation/sec_debug.yaml")
    # Shrink further: these tests check behaviour, not measurement quality.
    config["sec"].update(
        forget_subset_size=128,
        eval_subset_size=256,
        mia_nonmember_size=128,
        batch_cap=2,
        num_workers=0,
    )
    reason = _requirements_present(config)
    if reason:
        pytest.skip(reason)
    return config


@pytest.fixture(scope="module")
def sec(cfg: dict) -> SEC:
    return SEC(cfg)


def group_index(sec: SEC, name: str) -> int:
    return sec.registry.names.index(name)


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------

def test_sec_builds_disjoint_evaluation_sets(sec: SEC) -> None:
    sizes = sec.loaders.sizes()
    assert sizes["forget"] == 128
    assert sizes["mia_nonmember"] == 128
    assert sizes["test"] == 256


def test_mia_nonmembers_are_disjoint_from_the_utility_subset(sec: SEC) -> None:
    """f2 and f3 must never share a sample, or the objectives become coupled."""
    test_indices = set(sec.loaders.test_eval.dataset.indices)
    mia_indices = set(sec.loaders.mia_nonmember.dataset.indices)
    assert not (test_indices & mia_indices)


def test_baseline_is_measured_on_the_sec_subsets(sec: SEC) -> None:
    """obj2's reference must come from the same subset the objective uses."""
    assert sec.original_test_acc == pytest.approx(sec.baseline["test_acc"])


def test_original_model_memorised_the_forget_set(sec: SEC) -> None:
    """Precondition for the project: f1 must start at its worst value."""
    assert sec.baseline["forget_acc"] == pytest.approx(1.0)


def test_bounds_expose_only_selectable_operators(sec: SEC) -> None:
    # 5 + 5 atomic operators after the Phase 6e cleanup. IDs are non-contiguous
    # for two reasons: unported entries (gradient 4/5, smoothing 3) and demoted
    # composite methods (gradient 2 RL, smoothing 0 L1_SPARSE).
    assert sec.bounds.gradient_operator_ids == (8, 9, 10, 11, 12)
    assert sec.bounds.smoothing_operator_ids == (7, 8, 9, 10, 11)


def test_sec_cannot_decode_a_non_selectable_method(sec: SEC) -> None:
    """No chromosome may reach a composite method, at any gene value.

    The gene is an index into the selectable tuple, so this is really a test
    that the tuple has no room for one: every reachable gradient/smoothing gene
    must land on an operator the lookup table marks `selectable: true`.
    """
    from medus.operators import is_selectable

    for family, ids in (
        ("gradient", sec.bounds.gradient_operator_ids),
        ("smoothing", sec.bounds.smoothing_operator_ids),
    ):
        for operator_id in ids:
            assert is_selectable(family, operator_id)

    # And the out-of-range gene is rejected rather than wrapping around to one.
    with pytest.raises(IndexError):
        sec.bounds.gradient_operator_id(len(sec.bounds.gradient_operator_ids))


# --------------------------------------------------------------------------
# 1. Identity chromosome
# --------------------------------------------------------------------------

def test_identity_decodes_to_no_actions(sec: SEC) -> None:
    strategy = decode(Chromosome.identity(sec.bounds), sec.registry.names)
    assert strategy.is_no_op and len(strategy.actions) == 0


def test_identity_leaves_the_model_bit_for_bit_unchanged(sec: SEC) -> None:
    sec.evaluate(Chromosome.identity(sec.bounds))
    assert sec.is_pristine()


def test_identity_objectives(sec: SEC) -> None:
    result = sec.evaluate(Chromosome.identity(sec.bounds))

    assert result.status == "ok"
    assert result.decoded_actions == []
    assert result.operator_names_used == []

    # f1 = 1.0 is the WORST forgetting value: the model still remembers D_f.
    assert result.forget_acc == pytest.approx(1.0)
    assert result.obj1 == pytest.approx(result.forget_acc)
    assert result.forgetting_score == pytest.approx(0.0)

    # Utility is untouched, so obj2 must be exactly zero.
    assert result.obj2 == pytest.approx(0.0, abs=1e-9)
    assert result.test_acc == pytest.approx(sec.original_test_acc)

    assert 0.0 <= result.obj3 <= 1.0


def test_identity_result_is_saveable(sec: SEC, tmp_path: Path) -> None:
    result = sec.evaluate(Chromosome.identity(sec.bounds))
    path = save_result(result, tmp_path / "identity.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["chromosome_json"]["b"] == [0] * 6


# --------------------------------------------------------------------------
# 2. GA chromosome
# --------------------------------------------------------------------------

@pytest.fixture()
def ga_chromosome(sec: SEC) -> Chromosome:
    chromosome = Chromosome.identity(sec.bounds)
    index = group_index(sec, "layer4")
    chromosome.b[index] = 1
    chromosome.g[index] = 0     # MASK (first selectable gradient-channel op)
    chromosome.d_g[index] = 3   # MEDIUM
    return chromosome


def test_ga_decodes_to_one_action(sec: SEC, ga_chromosome: Chromosome) -> None:
    strategy = decode(ga_chromosome, sec.registry.names)
    assert len(strategy.actions) == 1
    assert strategy.actions[0].operator_name == "MASK"
    assert strategy.actions[0].group_name == "layer4"


def test_ga_changes_only_its_layer_group(sec: SEC, ga_chromosome: Chromosome) -> None:
    before = {k: v.clone() for k, v in sec._original_state.items()}
    sec.evaluate(ga_chromosome)
    after = sec.model.state_dict()

    changed = {
        name for name, tensor in after.items()
        if not torch.equal(tensor.cpu(), before[name])
    }
    assert changed, "MASK changed nothing at all"
    assert all(name.startswith("layer4.") for name in changed), (
        f"MASK leaked outside layer4: {sorted(changed - {n for n in changed if n.startswith('layer4.')})}"
    )


def test_ga_produces_finite_metrics(sec: SEC, ga_chromosome: Chromosome) -> None:
    result = sec.evaluate(ga_chromosome)
    assert result.status == "ok"
    for value in (result.obj1, result.obj2, result.obj3,
                  result.forget_loss, result.test_loss, result.mia_auc):
        assert np.isfinite(value), f"non-finite metric: {value}"
    assert result.operator_names_used == ["MASK"]
    assert result.runtime_seconds > 0


def test_ga_result_records_the_operator_execution(sec: SEC, ga_chromosome) -> None:
    result = sec.evaluate(ga_chromosome)
    assert len(result.operator_results) == 1
    record = result.operator_results[0]
    assert record["operator"] == "MASK"
    assert record["group"] == "layer4"
    assert record["steps"] > 0
    assert record["parameter_delta_norm"] > 0
    assert record["diverged"] is False


# --------------------------------------------------------------------------
# 3. WNOISE chromosome
# --------------------------------------------------------------------------

@pytest.fixture()
def wnoise_chromosome(sec: SEC) -> Chromosome:
    chromosome = Chromosome.identity(sec.bounds)
    index = group_index(sec, "fc")
    chromosome.b[index] = 1
    # Resolve the gene from the selectable-ID tuple; it is not the lookup ID and
    # it shifts as the library changes. WNOISE moved 1 -> 2 in the Phase 6e
    # cleanup, then was demoted entirely on 2026-08-25; NOISE (lookup id 8) is
    # its forget-masked replacement and what this test now exercises.
    chromosome.s[index] = sec.bounds.smoothing_operator_ids.index(8)
    chromosome.d_s[index] = 3   # MEDIUM
    return chromosome


def test_wnoise_changes_only_its_layer_group(sec: SEC, wnoise_chromosome) -> None:
    before = {k: v.clone() for k, v in sec._original_state.items()}
    sec.evaluate(wnoise_chromosome)
    after = sec.model.state_dict()

    changed = {
        name for name, tensor in after.items()
        if not torch.equal(tensor.cpu(), before[name])
    }
    # NOISE touches weights only. "Connection" is a weight-matrix notion, so
    # the selection step never marks a bias -- unlike WNOISE, which perturbed
    # every parameter tensor in the group indiscriminately. The layer-group
    # containment property under test is unaffected.
    assert changed == {"fc.weight"}


def test_wnoise_is_deterministic(sec: SEC, wnoise_chromosome) -> None:
    first = sec.evaluate(wnoise_chromosome)
    weights_first = sec.model.fc.weight.detach().clone()

    second = sec.evaluate(wnoise_chromosome)
    weights_second = sec.model.fc.weight.detach().clone()

    assert torch.equal(weights_first, weights_second)
    assert first.objectives == pytest.approx(second.objectives)


def test_wnoise_uses_the_smoothing_channel(sec: SEC, wnoise_chromosome) -> None:
    result = sec.evaluate(wnoise_chromosome)
    assert result.operator_names_used == ["NOISE"]
    assert result.decoded_actions[0]["family"] == "smoothing"
    # MEDIUM, relative sigma calibrated in Phase 6c
    # From the lookup table, not pinned: the NOISE ladder is calibrated and
    # moves. MEDIUM is level 3, and lookup id 8 is NOISE.
    from medus.operators import resolve_hparams

    assert result.decoded_actions[0]["hparams"]["sigma"] == resolve_hparams(
        "smoothing", 8, 3
    )["sigma"]


# --------------------------------------------------------------------------
# 4. Determinism and isolation
# --------------------------------------------------------------------------

def test_same_chromosome_gives_same_objectives(sec: SEC, ga_chromosome) -> None:
    """If this fails, the NSGA-II fitness signal is partly noise.

    Regression guard for the Phase 6 determinism bug: each DataLoader holds one
    seeded generator that advances on every iteration, so without an explicit
    rewind the second evaluation shuffled differently and obj3 drifted by ~1e-3.
    """
    first = sec.evaluate(ga_chromosome)
    second = sec.evaluate(ga_chromosome)
    assert first.objectives == pytest.approx(second.objectives, abs=1e-9)
    assert first.canonical_action_key == second.canonical_action_key


def test_repeated_evaluation_reproduces_the_weights(sec: SEC, ga_chromosome) -> None:
    """The stronger statement: the unlearned model itself must be identical."""
    sec.evaluate(ga_chromosome)
    first = copy.deepcopy(sec.model.state_dict())
    sec.evaluate(ga_chromosome)
    for name, tensor in sec.model.state_dict().items():
        assert torch.equal(tensor, first[name]), f"non-deterministic weights at {name}"


def test_evaluations_do_not_contaminate_each_other(sec: SEC, ga_chromosome) -> None:
    """A destructive chromosome must not affect the next evaluation."""
    sec.evaluate(ga_chromosome)
    identity = sec.evaluate(Chromosome.identity(sec.bounds))
    assert identity.forget_acc == pytest.approx(1.0)
    assert sec.is_pristine()


def test_evaluation_order_does_not_matter(sec: SEC, ga_chromosome, wnoise_chromosome) -> None:
    ga_first = sec.evaluate(ga_chromosome)
    wnoise_after = sec.evaluate(wnoise_chromosome)

    wnoise_alone = sec.evaluate(wnoise_chromosome)
    ga_alone = sec.evaluate(ga_chromosome)

    assert ga_first.objectives == pytest.approx(ga_alone.objectives, abs=1e-9)
    assert wnoise_after.objectives == pytest.approx(wnoise_alone.objectives, abs=1e-9)


def test_checkpoint_file_is_never_written(sec: SEC, cfg: dict, ga_chromosome) -> None:
    import hashlib

    path = resolve_path(cfg["sec"]["checkpoint"])
    digest = lambda: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731

    before = digest()
    sec.evaluate(ga_chromosome)
    sec.evaluate(Chromosome.identity(sec.bounds))
    assert digest() == before


# --------------------------------------------------------------------------
# 5. Safety
# --------------------------------------------------------------------------

def test_divergence_returns_a_failed_result_not_an_exception(sec: SEC) -> None:
    """A destructive chromosome must be rankable, not fatal."""
    chromosome = Chromosome.identity(sec.bounds)
    index = group_index(sec, "layer4")
    chromosome.b[index] = 1
    chromosome.g[index] = 0
    chromosome.d_g[index] = 5

    result = sec.evaluate(chromosome)

    # At the configured intensity MASK may or may not diverge; either outcome is
    # valid, but the result must always be well-formed and finite-or-penalty.
    assert result.status in {"ok", "failed"}
    if result.status == "failed":
        assert result.objectives == PENALTY_OBJECTIVES
        assert result.error
    else:
        assert all(np.isfinite(v) for v in result.objectives)


def test_operator_exception_is_captured_as_a_failed_result(sec: SEC, monkeypatch) -> None:
    from medus.evaluation import sec as sec_module

    def explode(*args, **kwargs):
        raise RuntimeError("simulated operator failure")

    monkeypatch.setattr(sec_module, "build_operator", explode)

    chromosome = Chromosome.identity(sec.bounds)
    index = group_index(sec, "fc")
    chromosome.b[index] = 1
    chromosome.d_g[index] = 2

    result = sec.evaluate(chromosome)
    assert result.status == "failed"
    assert result.objectives == PENALTY_OBJECTIVES
    assert "simulated operator failure" in result.error


def test_failed_results_are_dominated_by_any_valid_one(sec: SEC) -> None:
    """Penalty objectives must be worst-case in every dimension."""
    assert PENALTY_OBJECTIVES == (1.0, 1.0, 1.0)
    valid = sec.evaluate(Chromosome.identity(sec.bounds))
    assert all(v <= p for v, p in zip(valid.objectives, PENALTY_OBJECTIVES))


def test_saving_refuses_to_overwrite(sec: SEC, tmp_path: Path) -> None:
    result = sec.evaluate(Chromosome.identity(sec.bounds))
    path = tmp_path / "result.json"
    save_result(result, path)
    with pytest.raises(FileExistsError, match="not overwritten by default"):
        save_result(result, path)
    save_result(result, path, overwrite=True)  # explicit, allowed


def test_summary_csv_appends(sec: SEC, tmp_path: Path) -> None:
    import csv

    result = sec.evaluate(Chromosome.identity(sec.bounds))
    path = tmp_path / "summary.csv"
    append_summary(result, path)
    append_summary(result, path)

    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["status"] == "ok"


# --------------------------------------------------------------------------
# Result record completeness
# --------------------------------------------------------------------------

def test_result_carries_every_required_diagnostic(sec: SEC, ga_chromosome) -> None:
    payload = sec.evaluate(ga_chromosome).to_dict()
    required = {
        "chromosome_flat", "chromosome_json", "decoded_actions",
        "canonical_action_key", "checkpoint_path", "split_path",
        "forget_acc", "forget_loss", "forgetting_score",
        "retain_acc", "retain_loss", "test_acc", "test_loss",
        "original_test_acc", "utility_loss_norm",
        "mia_auc", "privacy_leakage",
        "obj1", "obj2", "obj3",
        "runtime_seconds", "seed", "device", "operator_names_used",
    }
    assert required <= set(payload)
    json.dumps(payload)  # must be serialisable


def test_chromosome_flat_round_trips(sec: SEC, ga_chromosome) -> None:
    result = sec.evaluate(ga_chromosome)
    restored = Chromosome.from_vector(result.chromosome_flat, sec.bounds)
    assert restored == ga_chromosome
