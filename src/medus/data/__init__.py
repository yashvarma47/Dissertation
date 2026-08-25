"""Datasets and the instance-level unlearning splits.

This is *instance* unlearning: ``D_f`` is a random subset of training indices,
never a whole class.

``splits.py``
    Deterministic ``D_f`` / ``D_r`` partition, reproducing AMUN's seeded
    sampling and written to ``results/splits/*.csv`` in the single-column
    ``unlearn_idx`` format AMUN's ``--unlearn_indices`` expects.
``datasets.py``
    CIFAR-10 loading with separate augmented (training) and clean (evaluation)
    transforms, and the ``D_f`` / ``D_r`` / ``D_T`` loader bundle.

Tiny ImageNet is deferred to Phase 9; only its config placeholder exists.
"""

from medus.data.datasets import (
    CIFAR10Bundle,
    IndexedDataset,
    UnlearningLoaders,
    build_transforms,
    build_unlearning_loaders,
    load_cifar10,
    make_loader,
)
from medus.data.splits import (
    AMUN_INDEX_COLUMN,
    UnlearningSplit,
    create_split,
    get_or_create_split,
    load_split,
    save_split,
)

__all__ = [
    "AMUN_INDEX_COLUMN",
    "UnlearningSplit",
    "create_split",
    "get_or_create_split",
    "load_split",
    "save_split",
    "CIFAR10Bundle",
    "IndexedDataset",
    "UnlearningLoaders",
    "build_transforms",
    "build_unlearning_loaders",
    "load_cifar10",
    "make_loader",
]
