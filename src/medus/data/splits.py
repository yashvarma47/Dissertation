"""Deterministic instance-level unlearning splits.

MED-US performs **instance** unlearning: the forget set ``D_f`` is a random
subset of *training indices*, never a whole class.

.. math::

    D_f \\subset D, \\quad D_r = D \\setminus D_f, \\quad D_T = \\text{test set}

Sampling reproduces AMUN's ``forget_index_generate.py`` exactly -- seeded
``numpy.random.choice(dataset_size, forget_size, replace=False)`` -- and the
indices are written as a single-column CSV with the header ``unlearn_idx``,
which is the format AMUN's ``--unlearn_indices`` argument consumes. Splits are
therefore interchangeable between the two codebases, which matters when MED-US
results are compared against the published AMUN numbers.

A split is created **once** and then reloaded from disk. Regenerating it per run
would risk a silent change of ``D_f`` (for instance after a numpy upgrade) that
would invalidate every cached objective value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from medus.utils.config import resolve_path

#: Column name used by AMUN's unlearn-index CSV files.
AMUN_INDEX_COLUMN = "unlearn_idx"


@dataclass(frozen=True)
class UnlearningSplit:
    """An instance-level forget/retain partition of a training set.

    Attributes
    ----------
    forget_indices:
        Sorted training indices forming ``D_f``.
    retain_indices:
        Sorted training indices forming ``D_r``.
    dataset_size:
        Size of the full training set the indices refer to.
    forget_fraction:
        Requested fraction of the training set to forget.
    seed:
        Seed used to sample the forget indices.
    """

    forget_indices: np.ndarray
    retain_indices: np.ndarray
    dataset_size: int
    forget_fraction: float
    seed: int

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_forget(self) -> int:
        return int(self.forget_indices.size)

    @property
    def n_retain(self) -> int:
        return int(self.retain_indices.size)

    def validate(self) -> None:
        """Assert the split is a genuine partition of ``range(dataset_size)``.

        Raises
        ------
        ValueError
            If the sets overlap, do not cover the training set, contain
            duplicates, or fall outside the valid index range.
        """
        forget = self.forget_indices
        retain = self.retain_indices

        if forget.size != np.unique(forget).size:
            raise ValueError("forget_indices contains duplicates")
        if retain.size != np.unique(retain).size:
            raise ValueError("retain_indices contains duplicates")

        overlap = np.intersect1d(forget, retain)
        if overlap.size:
            raise ValueError(
                f"D_f and D_r overlap in {overlap.size} indices "
                f"(first few: {overlap[:5].tolist()})"
            )

        if forget.size + retain.size != self.dataset_size:
            raise ValueError(
                f"split does not cover the training set: "
                f"{forget.size} + {retain.size} != {self.dataset_size}"
            )

        combined = np.concatenate([forget, retain])
        if combined.min() < 0 or combined.max() >= self.dataset_size:
            raise ValueError(
                f"indices out of range [0, {self.dataset_size}): "
                f"min={combined.min()}, max={combined.max()}"
            )

    def summary(self) -> dict[str, object]:
        """JSON-serialisable description, saved alongside the split CSV."""
        return {
            "dataset_size": self.dataset_size,
            "forget_fraction": self.forget_fraction,
            "seed": self.seed,
            "n_forget": self.n_forget,
            "n_retain": self.n_retain,
            "actual_forget_fraction": round(self.n_forget / self.dataset_size, 6),
            "forget_indices_head": self.forget_indices[:10].tolist(),
        }


def create_split(
    dataset_size: int,
    forget_fraction: float,
    seed: int,
) -> UnlearningSplit:
    """Sample a fresh instance-level forget/retain split.

    Uses the same seeded ``np.random.choice`` call as AMUN's
    ``forget_index_generate.py``, so a given ``(dataset_size, forget_size, seed)``
    reproduces AMUN's forget set index-for-index.

    Parameters
    ----------
    dataset_size:
        Number of training samples (50 000 for CIFAR-10).
    forget_fraction:
        Fraction of the training set to place in ``D_f``, in ``(0, 1)``.
    seed:
        Sampling seed.
    """
    if not 0.0 < forget_fraction < 1.0:
        raise ValueError(f"forget_fraction must be in (0, 1), got {forget_fraction}")

    forget_size = int(round(dataset_size * forget_fraction))
    if forget_size == 0:
        raise ValueError(
            f"forget_fraction={forget_fraction} yields an empty D_f "
            f"for dataset_size={dataset_size}"
        )

    # A dedicated RandomState keeps this draw independent of the global numpy
    # RNG, so creating a split cannot perturb any other seeded stream.
    rng = np.random.RandomState(seed)
    forget_indices = rng.choice(dataset_size, forget_size, replace=False)

    forget_sorted = np.sort(forget_indices)
    retain_sorted = np.setdiff1d(np.arange(dataset_size), forget_sorted)

    return UnlearningSplit(
        forget_indices=forget_sorted,
        retain_indices=retain_sorted,
        dataset_size=dataset_size,
        forget_fraction=forget_fraction,
        seed=seed,
    )


def save_split(split: UnlearningSplit, path: str | Path) -> Path:
    """Write the forget indices to an AMUN-compatible CSV, plus a JSON sidecar.

    The CSV holds a single ``unlearn_idx`` column with a header and no pandas
    index column. Only the forget indices are stored -- ``D_r`` is always their
    complement, so storing both would allow the two files to disagree.
    """
    csv_path = resolve_path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({AMUN_INDEX_COLUMN: split.forget_indices}).to_csv(
        csv_path, index=False
    )

    meta_path = csv_path.with_suffix(".json")
    meta_path.write_text(json.dumps(split.summary(), indent=2), encoding="utf-8")
    return csv_path


def load_split(
    path: str | Path,
    dataset_size: int,
    forget_fraction: float | None = None,
    seed: int | None = None,
) -> UnlearningSplit:
    """Load forget indices from an AMUN-format CSV and rebuild the partition.

    ``forget_fraction`` and ``seed`` are metadata only; when omitted they are
    read from the JSON sidecar, or inferred/defaulted so that externally
    supplied AMUN index files can be loaded directly.
    """
    csv_path = resolve_path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"split file not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    if AMUN_INDEX_COLUMN not in frame.columns:
        raise ValueError(
            f"{csv_path} has no '{AMUN_INDEX_COLUMN}' column "
            f"(found: {list(frame.columns)}); it is not an AMUN index file"
        )

    forget_indices = np.sort(frame[AMUN_INDEX_COLUMN].to_numpy(dtype=np.int64))
    retain_indices = np.setdiff1d(np.arange(dataset_size), forget_indices)

    meta_path = csv_path.with_suffix(".json")
    if (forget_fraction is None or seed is None) and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        forget_fraction = forget_fraction if forget_fraction is not None else meta.get("forget_fraction")
        seed = seed if seed is not None else meta.get("seed")

    return UnlearningSplit(
        forget_indices=forget_indices,
        retain_indices=retain_indices,
        dataset_size=dataset_size,
        forget_fraction=(
            forget_fraction
            if forget_fraction is not None
            else forget_indices.size / dataset_size
        ),
        seed=seed if seed is not None else -1,
    )


def get_or_create_split(
    dataset_size: int,
    forget_fraction: float,
    seed: int,
    path: str | Path,
    overwrite: bool = False,
) -> tuple[UnlearningSplit, bool]:
    """Load the split at ``path``, creating and saving it if absent.

    This is the function the rest of the codebase should call: it guarantees a
    single stable ``D_f`` per (dataset, fraction, seed) for the whole project.

    Returns
    -------
    tuple
        ``(split, created)`` where ``created`` is ``True`` if the split was
        freshly sampled rather than loaded from disk.
    """
    csv_path = resolve_path(path)

    if csv_path.is_file() and not overwrite:
        split = load_split(csv_path, dataset_size, forget_fraction, seed)
        # A pre-existing file sampled for a different fraction is a silent
        # experiment-configuration error; fail rather than proceed.
        expected = int(round(dataset_size * forget_fraction))
        if split.n_forget != expected:
            raise ValueError(
                f"existing split {csv_path} has {split.n_forget} forget indices "
                f"but the config requests {expected} "
                f"(forget_fraction={forget_fraction}). Refusing to continue; "
                f"delete the file or change index_file in the config."
            )
        return split, False

    split = create_split(dataset_size, forget_fraction, seed)
    save_split(split, csv_path)
    return split, True
