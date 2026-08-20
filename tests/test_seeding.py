"""Phase 2 smoke test: seeding is reproducible.

This is the foundation of the whole project. If two evaluations of the same
chromosome can differ, the NSGA-II fitness signal is partly noise and no result
in the dissertation is defensible.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from medus.utils.seeding import derive_seed, make_generator, seed_everything


def test_python_random_reproducible() -> None:
    seed_everything(42)
    first = [random.random() for _ in range(5)]
    seed_everything(42)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_numpy_reproducible() -> None:
    seed_everything(42)
    first = np.random.randn(10)
    seed_everything(42)
    second = np.random.randn(10)
    np.testing.assert_array_equal(first, second)


def test_torch_cpu_reproducible() -> None:
    seed_everything(42)
    first = torch.randn(10)
    seed_everything(42)
    second = torch.randn(10)
    assert torch.equal(first, second)


def test_different_seeds_give_different_draws() -> None:
    seed_everything(42)
    first = torch.randn(10)
    seed_everything(43)
    second = torch.randn(10)
    assert not torch.equal(first, second)


def test_seed_state_reports_configuration() -> None:
    state = seed_everything(7, deterministic=True)
    assert state.seed == 7
    assert state.deterministic is True
    assert torch.backends.cudnn.deterministic is True
    assert state.cudnn_benchmark is False


def test_model_init_reproducible() -> None:
    """Weight initialisation must repeat exactly -- checkpoints depend on it."""
    seed_everything(42)
    layer_a = torch.nn.Linear(32, 16)
    seed_everything(42)
    layer_b = torch.nn.Linear(32, 16)
    assert torch.equal(layer_a.weight, layer_b.weight)
    assert torch.equal(layer_a.bias, layer_b.bias)


def test_generator_gives_reproducible_shuffle() -> None:
    """DataLoader shuffling order must repeat across runs."""
    data = torch.arange(100)
    order_a = data[torch.randperm(100, generator=make_generator(42))]
    order_b = data[torch.randperm(100, generator=make_generator(42))]
    assert torch.equal(order_a, order_b)


def test_derive_seed_is_stable_and_distinct() -> None:
    assert derive_seed(42, "forget_split", 10) == derive_seed(42, "forget_split", 10)
    assert derive_seed(42, "forget_split", 10) != derive_seed(42, "forget_split", 50)
    assert derive_seed(42, "a") != derive_seed(43, "a")
    assert 0 <= derive_seed(42, "a") < 2**32


@pytest.mark.gpu
def test_cuda_reproducible() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    seed_everything(42)
    first = torch.randn(10, device="cuda")
    seed_everything(42)
    second = torch.randn(10, device="cuda")
    assert torch.equal(first, second)
