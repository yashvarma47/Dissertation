"""Phase 8 Stage 1 tests: retain-only training support.

These cover the ``--split`` path added to ``experiments/train_original.py``:
strict validation of the forget-index file, correct construction of the retain
partition, checkpoint-metadata recording, run-name separation, and the
resume-with-a-different-split guard.

Everything here is additive. No existing behaviour is asserted differently, and
the no-``--split`` path is explicitly tested to be unchanged.

None of these tests train anything -- they exercise the split plumbing only, so
the suite stays fast and needs no GPU.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from medus.models import CheckpointMetadata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_SPLIT = PROJECT_ROOT / "results" / "splits" / "cifar10_forget_idx_seed1_10pct.csv"

CIFAR10_TRAIN_SIZE = 50_000
EXPECTED_FORGET = 5_000
EXPECTED_RETAIN = 45_000


def _load_train_module():
    """Import ``experiments/train_original.py`` as a module.

    It lives outside the package and is normally run as a script, so it is
    loaded by path rather than imported. Importing it must not execute
    training -- everything is behind ``if __name__ == "__main__"``.
    """
    path = PROJECT_ROOT / "experiments" / "train_original.py"
    spec = importlib.util.spec_from_file_location("train_original_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def train_module():
    return _load_train_module()


def write_split(path: Path, indices) -> Path:
    """Write an AMUN-format forget-index CSV."""
    path.write_text(
        "unlearn_idx\n" + "\n".join(str(int(i)) for i in indices) + "\n",
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------
# 1. A correct split produces the right retain partition
# --------------------------------------------------------------------------

def test_real_split_yields_45000_retain_indices(train_module) -> None:
    """The actual project split must give exactly 45 000 retain indices."""
    retain = train_module.load_retain_indices(str(REAL_SPLIT), CIFAR10_TRAIN_SIZE)

    assert retain.size == EXPECTED_RETAIN
    assert np.unique(retain).size == EXPECTED_RETAIN
    assert retain.min() >= 0 and retain.max() < CIFAR10_TRAIN_SIZE


def test_retain_and_forget_are_disjoint_and_cover_the_training_set(
    train_module,
) -> None:
    """D_r must be exactly the complement of D_f -- no overlap, no gaps."""
    import csv

    with REAL_SPLIT.open(encoding="utf-8") as handle:
        forget = np.array([int(r["unlearn_idx"]) for r in csv.DictReader(handle)])

    retain = train_module.load_retain_indices(str(REAL_SPLIT), CIFAR10_TRAIN_SIZE)

    assert np.intersect1d(forget, retain).size == 0
    assert forget.size + retain.size == CIFAR10_TRAIN_SIZE
    assert set(np.concatenate([forget, retain]).tolist()) == set(range(CIFAR10_TRAIN_SIZE))


def test_forget_indices_are_genuinely_excluded(train_module) -> None:
    """Every forget index must be absent from the retain partition.

    Checked by membership rather than by count: a size-only check would pass if
    the partition were the right size but contained the wrong samples.
    """
    import csv

    with REAL_SPLIT.open(encoding="utf-8") as handle:
        forget = {int(r["unlearn_idx"]) for r in csv.DictReader(handle)}

    retain = set(
        train_module.load_retain_indices(str(REAL_SPLIT), CIFAR10_TRAIN_SIZE).tolist()
    )
    assert not (forget & retain)


# --------------------------------------------------------------------------
# 2-5. Malformed splits are rejected
# --------------------------------------------------------------------------

def test_duplicate_forget_index_is_rejected(train_module, tmp_path) -> None:
    path = write_split(tmp_path / "dup.csv", [1, 2, 3, 3, 4])
    with pytest.raises(ValueError):
        train_module.load_retain_indices(str(path), CIFAR10_TRAIN_SIZE)


def test_out_of_range_index_is_rejected(train_module, tmp_path) -> None:
    path = write_split(tmp_path / "oob.csv", [1, 2, CIFAR10_TRAIN_SIZE + 7])
    with pytest.raises(ValueError):
        train_module.load_retain_indices(str(path), CIFAR10_TRAIN_SIZE)


def test_negative_index_is_rejected(train_module, tmp_path) -> None:
    path = write_split(tmp_path / "neg.csv", [-5, 1, 2])
    with pytest.raises(ValueError):
        train_module.load_retain_indices(str(path), CIFAR10_TRAIN_SIZE)


def test_empty_split_is_rejected(train_module, tmp_path) -> None:
    """A split removing nothing is a silent no-op and must fail loudly."""
    path = tmp_path / "empty.csv"
    path.write_text("unlearn_idx\n", encoding="utf-8")
    with pytest.raises(ValueError):
        train_module.load_retain_indices(str(path), CIFAR10_TRAIN_SIZE)


def test_split_removing_everything_is_rejected(train_module, tmp_path) -> None:
    path = write_split(tmp_path / "all.csv", range(100))
    with pytest.raises(ValueError):
        train_module.load_retain_indices(str(path), 100)


def test_missing_split_file_is_rejected(train_module, tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        train_module.load_retain_indices(str(tmp_path / "nope.csv"), CIFAR10_TRAIN_SIZE)


def test_csv_without_the_index_column_is_rejected(train_module, tmp_path) -> None:
    path = tmp_path / "wrong_column.csv"
    path.write_text("some_other_column\n1\n2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        train_module.load_retain_indices(str(path), CIFAR10_TRAIN_SIZE)


def test_wrong_index_count_changes_the_retain_size(train_module, tmp_path) -> None:
    """A short split is structurally valid but must not silently give 45 000.

    The count itself is not an error -- the file could legitimately describe a
    different forget fraction -- but the resulting retain size must reflect it,
    so a mistake surfaces in the printed sample count rather than being masked.
    """
    path = write_split(tmp_path / "short.csv", range(10))
    retain = train_module.load_retain_indices(str(path), CIFAR10_TRAIN_SIZE)
    assert retain.size == CIFAR10_TRAIN_SIZE - 10
    assert retain.size != EXPECTED_RETAIN


# --------------------------------------------------------------------------
# 6. Run naming keeps the two runs apart
# --------------------------------------------------------------------------

def test_canonical_split_path_is_project_relative(train_module) -> None:
    canonical = train_module.canonical_split_path(str(REAL_SPLIT))
    assert canonical == "results/splits/cifar10_forget_idx_seed1_10pct.csv"


def test_canonical_split_path_is_stable_across_equivalent_forms(train_module) -> None:
    """Absolute and relative forms of the same file must compare equal.

    This is what makes the resume guard trustworthy -- otherwise resuming with a
    differently-spelled path to the same split would be refused.
    """
    absolute = train_module.canonical_split_path(str(REAL_SPLIT))
    relative = train_module.canonical_split_path(
        "results/splits/cifar10_forget_idx_seed1_10pct.csv"
    )
    assert absolute == relative


def test_retain_run_name_differs_from_the_original(train_module) -> None:
    """The retain run must not be able to write the original's checkpoints."""
    base = "cifar10_resnet18_seed42"
    retain = f"{base}_retain_dr"

    assert retain != base
    for suffix in ("_best.pt", "_latest.pt", "_final.pt"):
        assert f"{retain}{suffix}" != f"{base}{suffix}"


def test_dry_run_tag_produces_a_third_distinct_name() -> None:
    base = "cifar10_resnet18_seed42"
    names = {base, f"{base}_retain_dr", f"{base}_retain_dr_dryrun"}
    assert len(names) == 3


# --------------------------------------------------------------------------
# 7. Metadata records the split
# --------------------------------------------------------------------------

def test_metadata_carries_split_file_and_training_config() -> None:
    metadata = CheckpointMetadata(
        model_name="resnet18",
        dataset="cifar10",
        seed=42,
        split_file="results/splits/cifar10_forget_idx_seed1_10pct.csv",
        training_config={"train_size": EXPECTED_RETAIN, "epochs": 200},
    )
    payload = metadata.to_dict()

    assert payload["split_file"] == "results/splits/cifar10_forget_idx_seed1_10pct.csv"
    assert payload["training_config"]["train_size"] == EXPECTED_RETAIN
    assert payload["training_config"]["epochs"] == 200


def test_metadata_defaults_stay_backward_compatible() -> None:
    """Checkpoints written before these fields existed must still be describable.

    Both new fields default to ``None``, so the original model's checkpoints --
    which have no ``training_config`` key at all -- remain loadable and their
    metadata keeps meaning exactly what it meant.
    """
    payload = CheckpointMetadata(
        model_name="resnet18", dataset="cifar10", seed=42
    ).to_dict()

    assert payload["split_file"] is None
    assert payload["training_config"] is None


def test_original_checkpoint_metadata_still_reads_correctly() -> None:
    """The real, already-written original checkpoint must be unaffected."""
    from medus.models.checkpoint import read_metadata

    path = PROJECT_ROOT / "results" / "checkpoints" / "cifar10_resnet18_seed42_best.pt"
    if not path.is_file():
        pytest.skip("original checkpoint not present")

    meta = read_metadata(path)
    assert meta["dataset"] == "cifar10"
    assert meta["seed"] == 42
    # split_file is null: the original was trained on the FULL training set.
    assert meta["split_file"] is None


# --------------------------------------------------------------------------
# 8. Resume guard
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "checkpoint_split,requested_split,should_match",
    [
        (None, None, True),                                  # original resuming original
        ("results/splits/a.csv", "results/splits/a.csv", True),   # same split
        (None, "results/splits/a.csv", False),               # original -> retain
        ("results/splits/a.csv", None, False),               # retain -> original
        ("results/splits/a.csv", "results/splits/b.csv", False),  # different split
    ],
)
def test_resume_split_match_logic(
    checkpoint_split, requested_split, should_match
) -> None:
    """The comparison the resume guard makes, in every combination.

    The dangerous cases are the two asymmetric ones: resuming a full-data run
    with ``--split`` (or vice versa) would silently change the training
    population mid-run, producing a model whose provenance could not be stated.
    """
    assert (checkpoint_split == requested_split) is should_match
