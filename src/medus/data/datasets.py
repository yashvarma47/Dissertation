"""CIFAR-10 datasets and the D_f / D_r / D_T data loaders.

Two transform pipelines are built per dataset:

``train``
    random crop (padding 4) + horizontal flip + normalise. Used by the
    unlearning operators, which perform gradient steps.
``eval``
    normalise only. Used for every objective computation.

Keeping them separate matters: ``f1`` is the accuracy on ``D_f`` and must be
measured on clean, un-augmented images, otherwise the objective carries
augmentation noise and the same chromosome scores differently across runs.

Every loader is constructed with an explicit seeded generator and
``worker_init_fn``, so shuffling and augmentation are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from medus.data.splits import UnlearningSplit
from medus.utils.config import resolve_path
from medus.utils.seeding import make_generator, seed_worker


class IndexedDataset(Dataset):
    """Wrap a dataset so each item becomes ``(image, label, original_index)``.

    The original index is needed to key per-sample artefacts -- cached AMUN
    adversarial examples, per-sample MIA features -- back to the underlying
    training set even after the data has been passed through ``Subset``.
    """

    def __init__(self, dataset: Dataset, indices: np.ndarray | None = None) -> None:
        self.dataset = dataset
        self.indices = (
            np.arange(len(dataset)) if indices is None else np.asarray(indices)
        )

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int, int]:
        original_index = int(self.indices[position])
        image, label = self.dataset[original_index]
        return image, label, original_index


def build_transforms(data_cfg: dict[str, Any]) -> tuple[Any, Any]:
    """Return ``(train_transform, eval_transform)`` for a dataset config."""
    normalize = transforms.Normalize(
        mean=data_cfg["normalize"]["mean"], std=data_cfg["normalize"]["std"]
    )

    augment = data_cfg.get("augmentation", {}) or {}
    train_steps: list[Any] = []
    if augment.get("random_crop"):
        train_steps.append(
            transforms.RandomCrop(
                augment["random_crop"],
                padding=augment.get("random_crop_padding", 0),
            )
        )
    if augment.get("random_horizontal_flip"):
        train_steps.append(transforms.RandomHorizontalFlip())
    train_steps += [transforms.ToTensor(), normalize]

    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    return transforms.Compose(train_steps), eval_transform


@dataclass
class CIFAR10Bundle:
    """The three base datasets, in both augmented and clean form.

    ``train_augmented`` and ``train_clean`` wrap the *same* 50 000 images; only
    the transform differs, so an index means the same sample in both.
    """

    train_augmented: CIFAR10
    train_clean: CIFAR10
    test: CIFAR10

    @property
    def train_size(self) -> int:
        return len(self.train_augmented)

    @property
    def test_size(self) -> int:
        return len(self.test)


def load_cifar10(data_cfg: dict[str, Any]) -> CIFAR10Bundle:
    """Download (if needed) and construct the CIFAR-10 datasets."""
    root = resolve_path(data_cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    download = bool(data_cfg.get("download", True))

    train_transform, eval_transform = build_transforms(data_cfg)

    return CIFAR10Bundle(
        train_augmented=CIFAR10(
            root=str(root), train=True, download=download, transform=train_transform
        ),
        train_clean=CIFAR10(
            root=str(root), train=True, download=False, transform=eval_transform
        ),
        test=CIFAR10(
            root=str(root), train=False, download=download, transform=eval_transform
        ),
    )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    data_cfg: dict[str, Any],
    seed: int,
) -> DataLoader:
    """Build a reproducible ``DataLoader``.

    ``persistent_workers`` is disabled for empty-or-tiny datasets and whenever
    ``num_workers == 0``, which torch rejects.
    """
    num_workers = int(data_cfg.get("num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(data_cfg.get("pin_memory", False)),
        persistent_workers=bool(data_cfg.get("persistent_workers", False))
        and num_workers > 0,
        drop_last=False,
        generator=make_generator(seed),
        worker_init_fn=seed_worker,
    )


@dataclass
class UnlearningLoaders:
    """The loaders an unlearning strategy and the SEC need.

    ================  ==============================================
    ``forget_train``  ``D_f``, augmented + shuffled -- gradient steps
    ``retain_train``  ``D_r``, augmented + shuffled -- gradient steps
    ``forget_eval``   ``D_f``, clean + ordered -- objective ``f1``
    ``retain_eval``   ``D_r``, clean + ordered -- objective ``f2``
    ``test_eval``     ``D_T``, clean + ordered -- objectives ``f2``/``f3``
    ================  ==============================================
    """

    forget_train: DataLoader
    retain_train: DataLoader
    forget_eval: DataLoader
    retain_eval: DataLoader
    test_eval: DataLoader
    #: Held-out non-member samples for the MIA (objective ``f3``). Drawn from the
    #: test set and kept **disjoint** from ``test_eval``, so the utility
    #: objective and the privacy objective never share a sample.
    mia_nonmember: DataLoader | None = None

    def sizes(self) -> dict[str, int]:
        sizes = {
            "forget": len(self.forget_eval.dataset),
            "retain": len(self.retain_eval.dataset),
            "test": len(self.test_eval.dataset),
        }
        if self.mia_nonmember is not None:
            sizes["mia_nonmember"] = len(self.mia_nonmember.dataset)
        return sizes


def build_unlearning_loaders(
    bundle: CIFAR10Bundle,
    split: UnlearningSplit,
    data_cfg: dict[str, Any],
    seed: int = 42,
    batch_size_key: str = "train",
    eval_subset_size: int | None = None,
    forget_subset_size: int | None = None,
    mia_nonmember_size: int | None = None,
) -> UnlearningLoaders:
    """Assemble the ``D_f`` / ``D_r`` / ``D_T`` loaders for one split.

    Parameters
    ----------
    batch_size_key:
        Which entry of ``data.batch_size`` to use for the training loaders
        (``"debug"``, ``"train"`` or ``"eval"``).
    eval_subset_size:
        If given, the ``D_r`` and ``D_T`` evaluation loaders are restricted to a
        fixed, seeded subset of this many samples. This is the main SEC cost
        lever on a 4 GB GPU: the subset is chosen once and reused for every
        chromosome, so objectives stay comparable across the population.
    forget_subset_size:
        If given, the ``D_f`` loaders (both train and eval) are restricted to a
        fixed subset. Use for debug runs only -- in a real search ``f1`` should
        be measured over the whole forget set.
    mia_nonmember_size:
        If given, an extra loader of non-member samples is built for the MIA
        (objective ``f3``). Its indices are drawn from the test set **after**
        the utility subset has been taken, so the two never overlap: reusing the
        same test samples for both objectives would couple ``f2`` and ``f3``.

    Notes
    -----
    All subsets are drawn from one ``RandomState(seed)`` in a fixed order, so a
    given seed always yields the same subsets -- comparability across
    chromosomes depends on it.
    """
    batch_sizes = data_cfg["batch_size"]
    train_bs = int(batch_sizes[batch_size_key])
    eval_bs = int(batch_sizes["eval"])

    forget_idx = split.forget_indices
    retain_idx = split.retain_indices
    test_idx = np.arange(len(bundle.test))

    rng = np.random.RandomState(seed)

    if forget_subset_size is not None:
        forget_idx = _fixed_subset(forget_idx, forget_subset_size, rng)

    if eval_subset_size is not None:
        retain_eval_idx = _fixed_subset(retain_idx, eval_subset_size, rng)
        test_eval_idx = _fixed_subset(test_idx, eval_subset_size, rng)
    else:
        retain_eval_idx = retain_idx
        test_eval_idx = test_idx

    mia_loader = None
    if mia_nonmember_size is not None:
        remaining = np.setdiff1d(test_idx, test_eval_idx)
        if remaining.size == 0:
            raise ValueError(
                "no test samples left for MIA non-members: the utility subset "
                "already consumes the whole test set. Reduce eval_subset_size."
            )
        if remaining.size < mia_nonmember_size:
            raise ValueError(
                f"requested {mia_nonmember_size} MIA non-members but only "
                f"{remaining.size} test samples remain outside the utility "
                f"subset. Reduce mia_nonmember_size or eval_subset_size."
            )
        mia_idx = _fixed_subset(remaining, mia_nonmember_size, rng)
        mia_loader = make_loader(
            Subset(bundle.test, mia_idx.tolist()), eval_bs, False, data_cfg, seed
        )

    return UnlearningLoaders(
        forget_train=make_loader(
            Subset(bundle.train_augmented, forget_idx.tolist()),
            train_bs, True, data_cfg, seed,
        ),
        retain_train=make_loader(
            Subset(bundle.train_augmented, retain_idx.tolist()),
            train_bs, True, data_cfg, seed,
        ),
        forget_eval=make_loader(
            Subset(bundle.train_clean, forget_idx.tolist()),
            eval_bs, False, data_cfg, seed,
        ),
        retain_eval=make_loader(
            Subset(bundle.train_clean, retain_eval_idx.tolist()),
            eval_bs, False, data_cfg, seed,
        ),
        test_eval=make_loader(
            Subset(bundle.test, test_eval_idx.tolist()),
            eval_bs, False, data_cfg, seed,
        ),
        mia_nonmember=mia_loader,
    )


def _fixed_subset(
    indices: np.ndarray, size: int, rng: np.random.RandomState
) -> np.ndarray:
    """Take a sorted random subset, or all of ``indices`` when it is too small."""
    if size >= indices.size:
        return indices
    return np.sort(rng.choice(indices, size, replace=False))
