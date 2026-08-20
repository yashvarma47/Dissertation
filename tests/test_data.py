"""Phase 3 smoke tests: splits and data loaders.

Split tests run without CIFAR-10 (they operate on index arrays), so they are
fast and always execute. Loader tests need the downloaded dataset and skip
cleanly when it is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medus.data.splits import (
    AMUN_INDEX_COLUMN,
    UnlearningSplit,
    create_split,
    get_or_create_split,
    load_split,
    save_split,
)
from medus.utils.config import load_config, resolve_path

CIFAR10_TRAIN_SIZE = 50_000


# --------------------------------------------------------------------------
# Split construction
# --------------------------------------------------------------------------

def test_split_sizes_match_fraction() -> None:
    split = create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=1)
    assert split.n_forget == 5_000
    assert split.n_retain == 45_000


def test_forget_and_retain_are_disjoint() -> None:
    split = create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=1)
    assert np.intersect1d(split.forget_indices, split.retain_indices).size == 0


def test_split_covers_the_training_set_exactly() -> None:
    split = create_split(1000, 0.1, seed=1)
    union = np.union1d(split.forget_indices, split.retain_indices)
    np.testing.assert_array_equal(union, np.arange(1000))


def test_split_is_deterministic_for_a_seed() -> None:
    a = create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=1)
    b = create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=1)
    np.testing.assert_array_equal(a.forget_indices, b.forget_indices)


def test_different_seeds_give_different_forget_sets() -> None:
    a = create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=1)
    b = create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=10)
    assert not np.array_equal(a.forget_indices, b.forget_indices)


def test_split_does_not_disturb_the_global_rng() -> None:
    """Creating a split must not perturb other seeded streams."""
    np.random.seed(123)
    expected = np.random.rand(3)
    np.random.seed(123)
    create_split(CIFAR10_TRAIN_SIZE, 0.1, seed=1)
    np.testing.assert_array_equal(np.random.rand(3), expected)


def test_forget_indices_are_sorted_and_unique() -> None:
    split = create_split(CIFAR10_TRAIN_SIZE, 0.5, seed=1)
    assert np.all(np.diff(split.forget_indices) > 0)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_invalid_fraction_rejected(fraction: float) -> None:
    with pytest.raises(ValueError):
        create_split(CIFAR10_TRAIN_SIZE, fraction, seed=1)


def test_overlapping_split_is_rejected() -> None:
    """The partition invariant is enforced at construction, not just on demand."""
    with pytest.raises(ValueError, match="overlap"):
        UnlearningSplit(
            forget_indices=np.array([0, 1, 2]),
            retain_indices=np.array([2, 3, 4]),
            dataset_size=5,
            forget_fraction=0.6,
            seed=1,
        )


def test_incomplete_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not cover"):
        UnlearningSplit(
            forget_indices=np.array([0, 1]),
            retain_indices=np.array([2, 3]),
            dataset_size=10,
            forget_fraction=0.2,
            seed=1,
        )


# --------------------------------------------------------------------------
# AMUN-compatible CSV round-trip
# --------------------------------------------------------------------------

def test_saved_csv_uses_the_amun_format(tmp_path: Path) -> None:
    split = create_split(1000, 0.1, seed=1)
    csv_path = save_split(split, tmp_path / "forget.csv")

    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == [AMUN_INDEX_COLUMN]
    assert len(frame) == 100

    # No pandas index column may leak into the file.
    first_line = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == AMUN_INDEX_COLUMN


def test_split_round_trips_through_csv(tmp_path: Path) -> None:
    original = create_split(1000, 0.1, seed=7)
    path = save_split(original, tmp_path / "forget.csv")
    restored = load_split(path, dataset_size=1000)

    np.testing.assert_array_equal(restored.forget_indices, original.forget_indices)
    np.testing.assert_array_equal(restored.retain_indices, original.retain_indices)
    assert restored.seed == 7


def test_json_sidecar_records_provenance(tmp_path: Path) -> None:
    import json

    split = create_split(1000, 0.1, seed=3)
    path = save_split(split, tmp_path / "forget.csv")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["seed"] == 3
    assert meta["n_forget"] == 100
    assert meta["n_retain"] == 900


def test_loading_a_non_amun_csv_raises(tmp_path: Path) -> None:
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"something_else": [1, 2, 3]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not an AMUN index file"):
        load_split(path, dataset_size=10)


def test_get_or_create_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "forget.csv"
    first, created_first = get_or_create_split(1000, 0.1, 1, path)
    second, created_second = get_or_create_split(1000, 0.1, 1, path)

    assert created_first is True
    assert created_second is False
    np.testing.assert_array_equal(first.forget_indices, second.forget_indices)


def test_get_or_create_rejects_a_mismatched_existing_split(tmp_path: Path) -> None:
    """A stale file from a different fraction must fail loudly, not be reused."""
    path = tmp_path / "forget.csv"
    get_or_create_split(1000, 0.1, 1, path)
    with pytest.raises(ValueError, match="Refusing to continue"):
        get_or_create_split(1000, 0.5, 1, path)


# --------------------------------------------------------------------------
# Loaders (require the downloaded dataset)
# --------------------------------------------------------------------------

def _cifar10_available(data_cfg: dict) -> bool:
    return (resolve_path(data_cfg["root"]) / "cifar-10-batches-py").is_dir()


@pytest.fixture(scope="module")
def cifar10_cfg() -> dict:
    return load_config("data/cifar10.yaml")


@pytest.fixture(scope="module")
def cifar10_bundle(cifar10_cfg: dict):
    data_cfg = cifar10_cfg["data"]
    if not _cifar10_available(data_cfg):
        pytest.skip("CIFAR-10 not downloaded; run experiments/prepare_data.py")
    from medus.data import load_cifar10

    return load_cifar10({**data_cfg, "download": False})


@pytest.mark.slow
def test_cifar10_sizes(cifar10_bundle) -> None:
    assert cifar10_bundle.train_size == 50_000
    assert cifar10_bundle.test_size == 10_000


@pytest.mark.slow
def test_loaders_have_the_expected_sizes(cifar10_bundle, cifar10_cfg) -> None:
    from medus.data import build_unlearning_loaders

    data_cfg = cifar10_cfg["data"]
    split = create_split(50_000, cifar10_cfg["split"]["forget_fraction"], seed=1)
    loaders = build_unlearning_loaders(cifar10_bundle, split, data_cfg, seed=42)

    sizes = loaders.sizes()
    assert sizes["forget"] == 5_000
    assert sizes["retain"] == 45_000
    assert sizes["test"] == 10_000
    assert sizes["forget"] + sizes["retain"] == 50_000


@pytest.mark.slow
def test_eval_loader_batch_shapes(cifar10_bundle, cifar10_cfg) -> None:
    from medus.data import build_unlearning_loaders

    data_cfg = cifar10_cfg["data"]
    split = create_split(50_000, 0.1, seed=1)
    loaders = build_unlearning_loaders(cifar10_bundle, split, data_cfg, seed=42)

    images, labels = next(iter(loaders.forget_eval))
    assert images.shape == (data_cfg["batch_size"]["eval"], 3, 32, 32)
    assert labels.shape == (data_cfg["batch_size"]["eval"],)
    assert images.dtype.is_floating_point


@pytest.mark.slow
def test_eval_transform_is_not_augmented(cifar10_bundle, cifar10_cfg) -> None:
    """Objectives must be measured on clean images, so eval must be deterministic."""
    from medus.data import build_unlearning_loaders

    data_cfg = cifar10_cfg["data"]
    split = create_split(50_000, 0.1, seed=1)
    loaders = build_unlearning_loaders(cifar10_bundle, split, data_cfg, seed=42)

    first = next(iter(loaders.forget_eval))[0]
    second = next(iter(loaders.forget_eval))[0]
    import torch

    assert torch.equal(first, second)


@pytest.mark.slow
def test_eval_subset_size_is_respected(cifar10_bundle, cifar10_cfg) -> None:
    from medus.data import build_unlearning_loaders

    data_cfg = cifar10_cfg["data"]
    split = create_split(50_000, 0.1, seed=1)
    loaders = build_unlearning_loaders(
        cifar10_bundle, split, data_cfg, seed=42, eval_subset_size=2_000
    )
    sizes = loaders.sizes()
    assert sizes["retain"] == 2_000
    assert sizes["test"] == 2_000
    assert sizes["forget"] == 5_000  # D_f is never subsampled -- f1 uses all of it
