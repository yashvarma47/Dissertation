"""Phase 2 smoke test: dependencies import and CUDA is usable.

The CUDA test is marked ``gpu`` and skipped when no device is present, so the
suite still runs on a CPU-only machine -- but ``test_cuda_expected_on_this_machine``
fails loudly on the target GTX 1650 box if the CPU-only torch wheel was
installed by mistake, which is the failure mode that silently costs days.
"""

from __future__ import annotations

import pytest

from medus.utils.device import describe_environment, get_device


def test_core_dependencies_import() -> None:
    import numpy
    import pandas
    import sklearn
    import torch
    import torchvision
    import yaml

    assert torch.__version__.startswith("2.5")
    assert torchvision.__version__.startswith("0.20")
    for module in (numpy, pandas, sklearn, yaml):
        assert module.__version__


def test_describe_environment_is_serialisable() -> None:
    import json

    snapshot = describe_environment()
    assert "torch" in snapshot and "python" in snapshot
    json.dumps(snapshot)  # must not raise


def test_get_device_returns_valid_device() -> None:
    info = get_device()
    assert info.device == "cpu" or info.device.startswith("cuda:")


def test_cpu_fallback_is_available() -> None:
    info = get_device(prefer="cpu")
    assert info.device == "cpu"
    assert not info.is_cuda


@pytest.mark.gpu
def test_cuda_tensor_roundtrip() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")

    info = get_device()
    x = torch.ones(64, 64, device=info.device)
    y = (x @ x).sum().item()
    torch.cuda.synchronize()
    assert y == pytest.approx(64 * 64 * 64)


def test_cuda_expected_on_this_machine() -> None:
    """The project targets a CUDA machine; a CPU-only wheel is a setup error."""
    import torch

    if not torch.cuda.is_available():
        pytest.fail(
            "CUDA is not available. If this machine has an NVIDIA GPU, the "
            "CPU-only torch wheel was installed. Reinstall with:\n"
            "  pip install -r requirements-torch.txt "
            "--index-url https://download.pytorch.org/whl/cu121"
        )
    assert torch.version.cuda is not None
