"""Phase 2 smoke test: configs load, compose, and hold the agreed values.

Several of these assertions pin down supervisor decisions (batch sizes for the
4 GB GPU, L = 6 layer groups, six ordinal intensity levels). If someone later
edits a config in a way that contradicts the design, a test fails rather than
the change passing silently into an experiment.
"""

from __future__ import annotations

import pytest

from medus.utils.config import deep_merge, load_config


def test_base_config_loads() -> None:
    cfg = load_config("base.yaml")
    assert cfg["seed"] == 42
    assert cfg["deterministic"] is True
    assert cfg["device"]["prefer"] == "cuda"


def test_amp_is_disabled_on_this_hardware() -> None:
    """The GTX 1650 has no tensor cores: fp16 is slower AND produces NaN.

    Measured with ResNet-18 / CIFAR-10 at batch 64: fp32 440 samples/s with a
    finite loss, fp16 AMP 165 samples/s with NaN appearing inside layer4.
    Re-enable only after re-measuring on a GPU that has tensor cores.
    """
    assert load_config("base.yaml")["device"]["amp"] is False


def test_deep_merge_is_recursive_and_non_destructive() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": [1, 2]}
    override = {"a": {"y": 99}, "b": [3]}
    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": 99}, "b": [3]}
    assert base == {"a": {"x": 1, "y": 2}, "b": [1, 2]}  # unchanged


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("does/not/exist.yaml")


# --- dataset configs -------------------------------------------------------

def test_cifar10_batch_sizes_fit_4gb_budget() -> None:
    cfg = load_config("data/cifar10.yaml")["data"]
    assert cfg["batch_size"] == {"debug": 32, "train": 64, "eval": 128}
    assert cfg["num_classes"] == 10


def test_tiny_imagenet_batch_sizes_fit_4gb_budget() -> None:
    cfg = load_config("data/tiny_imagenet.yaml")["data"]
    assert cfg["batch_size"] == {"debug": 16, "train": 32, "eval": 64}
    assert cfg["num_classes"] == 200


def test_split_is_instance_level_not_class_level() -> None:
    for name in ("data/cifar10.yaml", "data/tiny_imagenet.yaml"):
        split = load_config(name)["split"]
        assert split["strategy"] == "random_instances"
        assert 0.0 < split["forget_fraction"] < 1.0


# --- model configs ---------------------------------------------------------

@pytest.mark.parametrize("name", ["model/resnet18.yaml", "model/vgg19.yaml"])
def test_models_have_six_layer_groups(name: str) -> None:
    """L = 6 for both architectures in the first implementation."""
    groups = load_config(name)["model"]["layer_groups"]
    assert len(groups) == 6
    assert [g["name"] for g in groups] == list(dict.fromkeys(g["name"] for g in groups))
    for group in groups:
        assert group["modules"], f"layer group {group['name']} lists no modules"


def test_resnet18_layer_group_names() -> None:
    groups = load_config("model/resnet18.yaml")["model"]["layer_groups"]
    assert [g["name"] for g in groups] == [
        "stem", "layer1", "layer2", "layer3", "layer4", "fc",
    ]


# --- operator lookup table -------------------------------------------------

def test_intensity_levels_are_ordinal_zero_to_five() -> None:
    levels = load_config("operators/lookup.yaml")["intensity_levels"]
    assert set(levels) == {0, 1, 2, 3, 4, 5}
    assert levels[0] == "OFF"
    assert levels[5] == "VERY_HIGH"


def test_operator_counts_meet_the_target() -> None:
    """Target: >= 5 SELECTABLE gradient and >= 5 SELECTABLE smoothing operators.

    Counting lookup entries would be the wrong test after Phase 6e: the table
    also holds composite methods and unported declarations, none of which are
    part of the operator library.
    """
    from medus.operators import selectable_operator_ids

    assert len(selectable_operator_ids("gradient")) >= 5
    assert len(selectable_operator_ids("smoothing")) >= 5


def test_every_operator_defines_five_intensity_settings() -> None:
    """Levels 1..5 must each map to concrete hyperparameters; 0 = OFF is skipped."""
    lookup = load_config("operators/lookup.yaml")
    for family in ("gradient_operators", "smoothing_operators"):
        for op_id, spec in lookup[family].items():
            assert spec["name"], f"{family}[{op_id}] has no name"
            assert spec["reference"], f"{family}[{op_id}] has no reference"
            assert spec["provenance"] in {
                "reimplemented-verified",
                "adapted",
                "adapted-atomic",
                "original",
                "pending",
            }, f"{family}[{op_id}] has an unrecognised provenance status"
            for field in ("selectable", "atomic"):
                assert isinstance(spec.get(field), bool), (
                    f"{family}[{op_id}] ({spec['name']}) must declare a boolean "
                    f"`{field}` -- the atomicity rule is enforced from this file"
                )
            assert spec["role"] in {"operator", "baseline_reference"}, (
                f"{family}[{op_id}] ({spec['name']}) has an unrecognised role"
            )
            assert len(spec["levels"]) == 5, (
                f"{family}[{op_id}] ({spec['name']}) defines "
                f"{len(spec['levels'])} levels, expected 5"
            )
            for level in spec["levels"]:
                assert isinstance(level, dict) and level


def test_operator_ids_are_contiguous_from_zero() -> None:
    """IDs index directly into the genome's g / s genes, so no gaps allowed."""
    lookup = load_config("operators/lookup.yaml")
    for family in ("gradient_operators", "smoothing_operators"):
        ids = sorted(lookup[family])
        assert ids == list(range(len(ids))), f"{family} ids are not contiguous: {ids}"


# --- evolution config ------------------------------------------------------

def test_implemented_operators_are_not_marked_pending() -> None:
    """Provenance must track reality: an implemented operator cannot be 'pending'."""
    from medus.operators import implemented_operator_ids

    lookup = load_config("operators/lookup.yaml")
    for family, key in (
        ("gradient", "gradient_operators"),
        ("smoothing", "smoothing_operators"),
    ):
        for operator_id in implemented_operator_ids(family):
            spec = lookup[key][operator_id]
            assert spec["provenance"] != "pending", (
                f"{spec['name']} is implemented but marked pending"
            )


def test_unimplemented_operators_are_marked_pending() -> None:
    from medus.operators import implemented_operator_ids

    lookup = load_config("operators/lookup.yaml")
    for family, key in (
        ("gradient", "gradient_operators"),
        ("smoothing", "smoothing_operators"),
    ):
        implemented = set(implemented_operator_ids(family))
        for operator_id, spec in lookup[key].items():
            if operator_id not in implemented:
                assert spec["provenance"] == "pending", (
                    f"{spec['name']} is not implemented but is not marked pending"
                )


# --- the atomicity rule (Phase 6e) ----------------------------------------

def test_every_selectable_operator_is_atomic() -> None:
    """The rule itself: nothing composite may be selectable by a chromosome."""
    lookup = load_config("operators/lookup.yaml")
    for key in ("gradient_operators", "smoothing_operators"):
        for operator_id, spec in lookup[key].items():
            if spec["selectable"]:
                assert spec["atomic"], (
                    f"{spec['name']} (id {operator_id}) is selectable but is not "
                    f"marked atomic -- full methods must be baseline/reference only"
                )
                assert spec["role"] == "operator"
                assert spec.get("atomic_action"), (
                    f"{spec['name']} is selectable but does not state its single "
                    f"atomic action"
                )


def test_known_composite_methods_are_not_selectable() -> None:
    """The specific entries the Phase 6e audit demoted, named explicitly.

    Pinning the names (rather than only the rule) means re-promoting one of them
    by accident fails here with a message that says which method came back.
    """
    lookup = load_config("operators/lookup.yaml")
    demoted = {
        ("gradient_operators", 2): "RL",          # forget pass + retain pass
        ("gradient_operators", 4): "BE",
        ("gradient_operators", 5): "AMUN",
        ("smoothing_operators", 0): "L1_SPARSE",  # retain CE + L1 penalty
        ("smoothing_operators", 3): "FF",
    }
    for (key, operator_id), name in demoted.items():
        spec = lookup[key][operator_id]
        assert spec["name"] == name, f"{key}[{operator_id}] is no longer {name}"
        assert spec["selectable"] is False, f"{name} must not be selectable"
        assert spec["role"] == "baseline_reference"


def test_selectable_ids_are_exactly_the_audited_set() -> None:
    """The selectable set is the gradient-free family, and only that.

    Updated 2026-08-25. IDs still never shift -- the ten gradient-free entries
    were APPENDED (gradient 8-12, smoothing 7-11) and the previous ten were
    demoted in place, so every id in results/nsga2/full_loss_kl/ still resolves
    to the operator that produced it.

    The split across the two channels keeps the genome at (b, g, s, d_g, d_s)
    with five selectable operators per channel, exactly as before, so chromosome
    length and search-space shape are unchanged.
    """
    from medus.operators import selectable_operator_ids, selectable_operators

    assert selectable_operator_ids("gradient") == [8, 9, 10, 11, 12]
    assert selectable_operator_ids("smoothing") == [7, 8, 9, 10, 11]
    assert selectable_operators("gradient") == [
        "MASK", "PRUNE", "RANDOM_PRUNE", "REINIT", "SIGN_FLIP"
    ]
    assert selectable_operators("smoothing") == [
        "DAMP", "NOISE", "CLIP", "QUANTIZE", "RESET"
    ]


def test_the_superseded_operators_are_kept_but_unselectable() -> None:
    """Demoted, not deleted: the 50 x 100 baseline stays interpretable.

    Every previously selectable operator must still be implemented and still
    resolve by id, so past results can be read and the change is revertible by
    flipping one flag per entry.
    """
    from medus.operators import (
        implemented_operators,
        is_selectable,
        operator_spec,
    )

    for family, ids in (("gradient", [0, 1, 3, 6, 7]), ("smoothing", [1, 2, 4, 5, 6])):
        for oid in ids:
            assert not is_selectable(family, oid), f"{family} {oid} should be demoted"
            assert operator_spec(family, oid)["name"] in implemented_operators(family)


def test_no_config_claims_a_direct_port() -> None:
    """Nothing may claim 'ported'/'adapted' unless a method body was actually used."""
    lookup = load_config("operators/lookup.yaml")
    for key in ("gradient_operators", "smoothing_operators"):
        for spec in lookup[key].values():
            assert spec["provenance"] != "adapted", (
                f"{spec['name']} claims 'adapted'; no MED-US operator currently "
                f"reuses a reference method body"
            )


# --- calibrated intensity ladders (Phase 6b) -------------------------------

CALIBRATED_LEVELS = {
    ("gradient", 0): [  # GA
        {"lr": 0.3, "epochs": 1}, {"lr": 0.4, "epochs": 1}, {"lr": 0.1, "epochs": 3},
        {"lr": 0.5, "epochs": 1}, {"lr": 1.0, "epochs": 1},
    ],
    ("gradient", 1): [  # FT
        {"lr": 0.1, "epochs": 1}, {"lr": 0.3, "epochs": 1}, {"lr": 0.3, "epochs": 5},
        {"lr": 1.0, "epochs": 5}, {"lr": 1.5, "epochs": 1},
    ],
    ("gradient", 2): [  # RL
        {"lr": 0.01, "epochs": 1}, {"lr": 0.03, "epochs": 1}, {"lr": 0.1, "epochs": 1},
        {"lr": 0.3, "epochs": 1}, {"lr": 0.7, "epochs": 1},
    ],
    ("gradient", 3): [  # BS -- calibrated Phase 6d
        {"lr": 0.005, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.007, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.01, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.02, "epochs": 1, "fgsm_eps": 0.1},
        {"lr": 0.03, "epochs": 1, "fgsm_eps": 0.1},
    ],
    ("smoothing", 0): [  # L1_SPARSE -- calibrated Phase 6d
        {"alpha": 1.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 2.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 3.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 5.0e-3, "lr": 0.1, "epochs": 1},
        {"alpha": 7.0e-3, "lr": 0.1, "epochs": 1},
    ],
    ("gradient", 6): [  # NEGGRAD_PLUS -- calibrated Phase 6d Wave 2
        {"alpha": 0.5, "lr": 0.3, "epochs": 1},
        {"alpha": 0.5, "lr": 0.5, "epochs": 1},
        {"alpha": 0.9, "lr": 1.0, "epochs": 1},
        {"alpha": 0.7, "lr": 1.0, "epochs": 1},
        {"alpha": 0.5, "lr": 1.0, "epochs": 1},
    ],
    ("smoothing", 1): [  # SALUN -- fraction of weights KEPT
        {"mask_ratio": 0.9}, {"mask_ratio": 0.7}, {"mask_ratio": 0.5},
        {"mask_ratio": 0.3}, {"mask_ratio": 0.1},
    ],
    ("smoothing", 2): [  # WFISHER -- calibrated Phase 6d Wave 2
        {"alpha": 10.0}, {"alpha": 30.0}, {"alpha": 50.0},
        {"alpha": 70.0}, {"alpha": 85.0},
    ],
    ("smoothing", 4): [  # WNOISE -- relative sigma, calibrated Phase 6c
        {"sigma": 0.5}, {"sigma": 0.75}, {"sigma": 1.0},
        {"sigma": 1.5}, {"sigma": 2.0},
    ],
    ("gradient", 7): [  # RL_FORGET -- atomic, recalibrated Phase 6e
        {"lr": 0.006, "epochs": 1}, {"lr": 0.008, "epochs": 1},
        {"lr": 0.010, "epochs": 1}, {"lr": 0.012, "epochs": 1},
        {"lr": 0.015, "epochs": 1},
    ],
    ("smoothing", 5): [  # L1_SHRINK -- atomic, calibrated Phase 6e
        {"strength": 0.3}, {"strength": 0.5}, {"strength": 0.7},
        {"strength": 0.9}, {"strength": 1.1},
    ],
    ("smoothing", 6): [  # EWC_PB -- atomic, calibrated Phase 6e
        {"lambda": 0.1, "fisher_quantile": 0.99},
        {"lambda": 0.2, "fisher_quantile": 0.99},
        {"lambda": 0.3, "fisher_quantile": 0.99},
        {"lambda": 0.4, "fisher_quantile": 0.99},
        {"lambda": 0.6, "fisher_quantile": 0.99},
    ],
}

#: Upper bounds from docs/intensity_calibration.md.
#:
#: "Unsafe" here means a value the sweep showed to be *uninformative* -- it
#: destroys the model without telling the search anything the level below has
#: not already said, or (for WNOISE) collapses straight to chance accuracy.
#:
#: It does NOT mean "destructive". GA levels 4-5 are deliberately destructive:
#: a multi-objective search needs its Pareto endpoints, and a solution with
#: obj1 near 0 and obj2 near 1 is a legitimate corner of the front.
UNSAFE_THRESHOLDS = {
    ("gradient", 0): ("lr", 3.0),       # GA: beyond this, ||dW|| explodes, no gain
    ("gradient", 1): ("lr", 2.0),       # FT: >= 2.0 -> test_acc < 0.20
    ("gradient", 2): ("lr", 1.0),       # RL: >= 1.0 -> test_acc 0.75, off the ladder
    # WNOISE sigma is RELATIVE (multiples of a tensor's std) since Phase 6c.
    # sigma 3.0 drops layer4 to test_acc 0.21; the ladder stops well below it.
    ("smoothing", 4): ("sigma", 3.0),
    # BS: lr >= 0.1 drives layer4 to chance (test_acc 0.12).
    ("gradient", 3): ("lr", 0.1),
    # L1_SPARSE: alpha >= 0.01 overshoots (lr * alpha exceeds the weight scale,
    # so weights are driven past zero and oscillate) -> test_acc 0.11.
    ("smoothing", 0): ("alpha", 0.01),
    # WFISHER: alpha >= 100 drives layer4 to test_acc 0.34, then to chance.
    ("smoothing", 2): ("alpha", 100.0),
    # RL_FORGET: without the retain repair the whole usable range sits below
    # lr 0.03, where layer4 collapses to test_acc 0.09. An order of magnitude
    # tighter than the composite RL threshold above -- that gap IS the retain
    # pass the composite entry was hiding.
    ("gradient", 7): ("lr", 0.03),
    # L1_SHRINK: strength >= 1.5 zeroes so much of layer4 that it hits chance.
    ("smoothing", 5): ("strength", 1.5),
    # EWC_PB: lambda >= 0.8 saturates -- the pull-back is complete, so higher
    # values buy nothing and would waste two levels of the ladder.
    ("smoothing", 6): ("lambda", 0.8),
}

#: GA collapses completely at lr 0.1 with 5 or more epochs, so the epoch count
#: is capped independently of the learning rate.
MAX_EPOCHS = {("gradient", 0): 3}


@pytest.mark.parametrize("key,expected", list(CALIBRATED_LEVELS.items()))
def test_calibrated_levels_are_the_measured_ones(key, expected) -> None:
    """Pin the Phase 6b ladder so an accidental edit cannot silently undo it."""
    from medus.operators import resolve_hparams

    family, operator_id = key
    actual = [resolve_hparams(family, operator_id, level) for level in range(1, 6)]
    assert actual == expected


@pytest.mark.parametrize("key,threshold", list(UNSAFE_THRESHOLDS.items()))
def test_no_level_reaches_a_measured_collapse_threshold(key, threshold) -> None:
    """No intensity level may sit at a value the sweep showed destroys the model."""
    from medus.operators import resolve_hparams

    family, operator_id = key
    field, limit = threshold
    for level in range(1, 6):
        value = resolve_hparams(family, operator_id, level)[field]
        assert value < limit, (
            f"{family}[{operator_id}] level {level} has {field}={value}, at or "
            f"beyond the measured collapse threshold {limit}"
        )


@pytest.mark.parametrize("key,max_epochs", list(MAX_EPOCHS.items()))
def test_epoch_counts_stay_below_the_measured_collapse_point(key, max_epochs) -> None:
    from medus.operators import resolve_hparams

    family, operator_id = key
    for level in range(1, 6):
        epochs = resolve_hparams(family, operator_id, level)["epochs"]
        assert epochs <= max_epochs, (
            f"{family}[{operator_id}] level {level} runs {epochs} epochs; the "
            f"sweep showed total collapse at {max_epochs + 2}"
        )


def test_ga_levels_are_distinct() -> None:
    """GA cannot be monotone in lr x epochs -- its response is a knife edge.

    The sweep found GA doing nothing at lr 0.4 and destroying the model at 0.5,
    so its ladder is ordered by *measured* test-accuracy degradation and mixes
    the lr and epochs levers (level 3 is lr 0.1 x 3 epochs). Distinctness is
    what can be asserted statically; the ordering evidence is in
    docs/intensity_calibration.md.
    """
    from medus.operators import resolve_hparams

    levels = [tuple(sorted(resolve_hparams("gradient", 0, i).items())) for i in range(1, 6)]
    assert len(set(levels)) == 5


def test_wnoise_ladder_is_strictly_monotonic() -> None:
    """WNOISE has a single scalar, so its ladder must increase strictly."""
    from medus.operators import resolve_hparams

    sigmas = [resolve_hparams("smoothing", 4, level)["sigma"] for level in range(1, 6)]
    assert sigmas == sorted(sigmas)
    assert len(set(sigmas)) == 5


def test_rl_ladder_is_strictly_monotonic_in_learning_rate() -> None:
    """RL was the only operator with a smooth response; its ladder reflects that."""
    from medus.operators import resolve_hparams

    lrs = [resolve_hparams("gradient", 2, level)["lr"] for level in range(1, 6)]
    assert lrs == sorted(lrs)
    assert len(set(lrs)) == 5


def test_every_level_still_resolves_after_calibration() -> None:
    from medus.operators import implemented_operator_ids, resolve_hparams

    for family in ("gradient", "smoothing"):
        for operator_id in implemented_operator_ids(family):
            for level in range(1, 6):
                assert resolve_hparams(family, operator_id, level)


def test_privacy_metric_default_is_cheap_mia() -> None:
    """RMIA must not be the in-loop metric -- it is post-hoc only."""
    cfg = load_config("evolution/nsga2.yaml")
    assert cfg["evaluation"]["privacy_metric"] == "mia_auc"


def test_three_objectives_are_defined() -> None:
    objectives = load_config("evolution/nsga2.yaml")["objectives"]
    assert set(objectives) == {"f1", "f2", "f3"}
