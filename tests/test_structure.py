"""Phase 2 smoke test: the repository skeleton exists and is importable.

Guards against a half-created scaffold (missing package directory, missing
``__init__.py``, results directory absent so a run crashes only after training).
"""

from __future__ import annotations

import importlib

import pytest

from medus.utils.config import PROJECT_ROOT

EXPECTED_DIRS = [
    "src/medus",
    "src/medus/data",
    "src/medus/models",
    "src/medus/operators",
    "src/medus/chromosome",
    "src/medus/evaluation",
    "src/medus/evolutionary",
    "src/medus/utils",
    "configs",
    "configs/data",
    "configs/model",
    "configs/operators",
    "configs/evolution",
    "experiments",
    "results",
    "results/splits",
    "results/checkpoints",
    "results/sec",
    "tests",
    "docs",
]

EXPECTED_FILES = [
    "README.md",
    "docs/operator_source_inventory.md",
    "docs/environment.md",
    "docs/phase_log.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-torch.txt",
    "configs/base.yaml",
    "configs/data/cifar10.yaml",
    "configs/data/tiny_imagenet.yaml",
    "configs/model/resnet18.yaml",
    "configs/model/vgg19.yaml",
    "configs/operators/lookup.yaml",
    "configs/evolution/nsga2.yaml",
    "experiments/check_env.py",
]

SUBPACKAGES = [
    "medus",
    "medus.data",
    "medus.models",
    "medus.operators",
    "medus.chromosome",
    "medus.evaluation",
    "medus.evolutionary",
    "medus.utils",
]


@pytest.mark.parametrize("relative", EXPECTED_DIRS)
def test_directory_exists(relative: str) -> None:
    assert (PROJECT_ROOT / relative).is_dir(), f"missing directory: {relative}"


@pytest.mark.parametrize("relative", EXPECTED_FILES)
def test_file_exists(relative: str) -> None:
    assert (PROJECT_ROOT / relative).is_file(), f"missing file: {relative}"


@pytest.mark.parametrize("module_name", SUBPACKAGES)
def test_subpackage_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__doc__, f"{module_name} should carry a module docstring"


def test_package_version() -> None:
    import medus

    assert medus.__version__ == "0.1.0"
