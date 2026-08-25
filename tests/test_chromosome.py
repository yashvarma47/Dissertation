"""Phase 5 smoke tests: chromosome encoding and the decoder.

These tests pin down the decoding rules agreed with the supervisor. If a future
change breaks one of them, the meaning of every objective value in the
dissertation changes with it, so they are deliberately explicit rather than
generic.
"""

from __future__ import annotations

import numpy as np
import pytest

from medus.chromosome import Chromosome, ChromosomeBounds, decode
from medus.models import build_model, build_registry
from medus.operators import resolve_hparams, selectable_operators
from medus.utils.config import load_config

L = 6
GROUP_NAMES = ["stem", "layer1", "layer2", "layer3", "layer4", "fc"]


@pytest.fixture()
def bounds() -> ChromosomeBounds:
    """Bounds over the SELECTABLE (atomic) operator library: 5 + 5."""
    return ChromosomeBounds.from_registry(n_groups=L, implemented_only=True)


@pytest.fixture()
def gradient_only_bounds() -> ChromosomeBounds:
    """Bounds with the smoothing channel disabled, to test the d_s pinning."""
    return ChromosomeBounds(n_groups=L, gradient_operator_ids=(0, 1, 2))


@pytest.fixture()
def full_bounds() -> ChromosomeBounds:
    """Bounds over every declared lookup entry, selectable or not."""
    return ChromosomeBounds.from_registry(n_groups=L, implemented_only=False)


#: Lookup-table IDs of the operators these tests address by name.
#: Updated 2026-08-25: WNOISE and L1_SHRINK were demoted with the rest of the
#: superseded library, so the smoothing-channel tests now address their
#: gradient-free counterparts. NOISE is WNOISE with forget-informed masking;
#: DAMP is the graded weakening operator that replaced L1_SHRINK's role.
WNOISE_LOOKUP_ID = 8      # NOISE
L1_SHRINK_LOOKUP_ID = 7   # DAMP


def smoothing_gene(bounds: ChromosomeBounds, lookup_id: int) -> int:
    """Resolve a gene value from a lookup-table ID.

    Never hardcode gene values: they index into the selectable-ID tuple, which
    shifts whenever the selectable set changes. The Phase 6e atomicity cleanup
    demoted composite L1_SPARSE (lookup id 0), moving WNOISE's gene from 1 to 2.
    """
    return bounds.smoothing_operator_ids.index(lookup_id)


def make(bounds: ChromosomeBounds, **genes) -> Chromosome:
    """Build a chromosome from partial gene specs, defaulting the rest to zero."""
    zeros = np.zeros(bounds.n_groups, dtype=np.int64)
    fields = {name: zeros.copy() for name in ("b", "g", "s", "d_g", "d_s")}
    for name, values in genes.items():
        fields[name] = np.asarray(values, dtype=np.int64)
    return Chromosome(bounds=bounds, **fields)


# --------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------

def test_bounds_reflect_only_implemented_operators(bounds) -> None:
    """The search space must equal the atomic operator library: 5 + 5.

    Note "implemented" is no longer the gate -- `selectable` is. Composite RL
    and L1_SPARSE are implemented and runnable as baselines but must not appear
    in the search space, so the counts below are 5 and 5, not 6 and 6.
    """
    assert bounds.n_gradient_operators == 5  # GA, FT, BS, NEGGRAD_PLUS, RL_FORGET
    assert bounds.n_smoothing_operators == 5  # SALUN, WFISHER, WNOISE, L1_SHRINK, EWC_PB
    assert bounds.smoothing_enabled is True


def test_selectable_ids_are_lookup_table_ids_not_positions(bounds) -> None:
    """Genes index into the selectable-ID tuple; they are not lookup IDs.

    Both tuples have holes, from two different causes that must both be handled:
    unported entries (gradient 4 BE, 5 AMUN; smoothing 3 FF) and demoted
    composite methods (gradient 2 RL; smoothing 0 L1_SPARSE). Storing counts
    instead of IDs would let gene 0 select a non-selectable operator.
    """
    assert bounds.gradient_operator_ids == (8, 9, 10, 11, 12)
    assert bounds.smoothing_operator_ids == (7, 8, 9, 10, 11)
    assert bounds.gradient_operator_id(0) == 8      # MASK -- gene 0 is NOT id 0
    assert bounds.gradient_operator_id(2) == 10     # RANDOM_PRUNE
    assert bounds.gradient_operator_id(4) == 12     # SIGN_FLIP
    assert bounds.smoothing_operator_id(0) == 7     # DAMP -- gene 0 is NOT id 0
    assert bounds.smoothing_operator_id(2) == 9     # CLIP


def test_every_selectable_operator_is_buildable(bounds) -> None:
    from medus.operators import build_operator

    for operator_id in bounds.gradient_operator_ids:
        assert build_operator("gradient", operator_id).family == "gradient"
    for operator_id in bounds.smoothing_operator_ids:
        assert build_operator("smoothing", operator_id).family == "smoothing"


def test_full_bounds_cover_the_whole_lookup_table(full_bounds) -> None:
    # 8 original + 5 gradient-free removal operators (ids 8-12)
    assert full_bounds.n_gradient_operators == 13
    # 7 original + 5 gradient-free modulation operators (ids 7-11)
    assert full_bounds.n_smoothing_operators == 12
    assert full_bounds.smoothing_enabled is True


def test_genome_length_is_five_times_l(bounds) -> None:
    assert bounds.n_genes == 5 * L == 30


def test_gene_bounds(full_bounds) -> None:
    assert full_bounds.gene_bounds("b") == (0, 1)
    assert full_bounds.gene_bounds("g") == (0, 12)
    assert full_bounds.gene_bounds("s") == (0, 11)
    assert full_bounds.gene_bounds("d_g") == (0, 5)
    assert full_bounds.gene_bounds("d_s") == (0, 5)


def test_smoothing_intensity_is_selectable_now(bounds) -> None:
    """With WNOISE implemented, d_s must span the full ordinal range."""
    assert bounds.gene_bounds("d_s") == (0, 5)
    make(bounds, b=[1] * L, d_s=[1] * L)  # must not raise


def test_smoothing_intensity_is_pinned_off_when_unavailable(
    gradient_only_bounds,
) -> None:
    """With no smoothing operator available, d_s must not be selectable."""
    assert gradient_only_bounds.gene_bounds("d_s") == (0, 0)
    with pytest.raises(ValueError, match="d_s"):
        make(gradient_only_bounds, b=[1] * L, d_s=[1] * L)


def test_selecting_smoothing_without_an_operator_raises(gradient_only_bounds) -> None:
    with pytest.raises(IndexError, match="no smoothing operator"):
        gradient_only_bounds.smoothing_operator_id(0)


def test_unknown_gene_raises(bounds) -> None:
    with pytest.raises(KeyError, match="unknown gene"):
        bounds.gene_bounds("nonsense")


def test_bounds_reject_a_model_with_no_groups() -> None:
    with pytest.raises(ValueError, match="n_groups"):
        ChromosomeBounds(n_groups=0, gradient_operator_ids=(0, 1, 2))


def test_bounds_reject_an_empty_gradient_channel() -> None:
    with pytest.raises(ValueError, match="at least one gradient operator"):
        ChromosomeBounds(n_groups=L, gradient_operator_ids=())


def test_search_space_size_is_reported(full_bounds) -> None:
    # per group: 2 (b) x 13 (g) x 6 (d_g) x 12 (s) x 6 (d_s) = 11232
    assert full_bounds.search_space_size() == 11232**L


# --------------------------------------------------------------------------
# Construction and validation
# --------------------------------------------------------------------------

def test_identity_chromosome_is_a_no_op(bounds) -> None:
    chromosome = Chromosome.identity(bounds)
    assert chromosome.n_active_groups == 0
    assert chromosome.is_no_op()
    assert decode(chromosome, GROUP_NAMES).is_no_op


def test_random_chromosome_is_within_bounds(bounds) -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        chromosome = Chromosome.random(bounds, rng)
        chromosome.validate()  # raises if out of range
        assert chromosome.s.min() >= 0
        assert chromosome.s.max() < bounds.n_smoothing_operators
        assert chromosome.d_s.min() >= 0
        assert chromosome.d_s.max() <= bounds.max_level


def test_random_chromosomes_produce_smoothing_actions(bounds) -> None:
    """The smoothing channel must actually be reachable by the search."""
    rng = np.random.default_rng(0)
    smoothing_actions = sum(
        decode(Chromosome.random(bounds, rng), GROUP_NAMES).n_smoothing_actions
        for _ in range(50)
    )
    assert smoothing_actions > 0


def test_random_is_reproducible(bounds) -> None:
    a = Chromosome.random(bounds, np.random.default_rng(7))
    b = Chromosome.random(bounds, np.random.default_rng(7))
    assert a == b


def test_p_active_controls_sparsity(bounds) -> None:
    rng = np.random.default_rng(0)
    sparse = [Chromosome.random(bounds, rng, p_active=0.1).n_active_groups for _ in range(200)]
    dense = [Chromosome.random(bounds, rng, p_active=0.9).n_active_groups for _ in range(200)]
    assert np.mean(sparse) < np.mean(dense)


def test_out_of_range_gene_is_rejected(bounds) -> None:
    with pytest.raises(ValueError, match="outside"):
        make(bounds, b=[2, 0, 0, 0, 0, 0])


def test_wrong_length_gene_is_rejected(bounds) -> None:
    with pytest.raises(ValueError, match="shape"):
        make(bounds, b=[1, 0, 1])


def test_clip_brings_genes_back_into_range(bounds) -> None:
    chromosome = Chromosome.identity(bounds)
    chromosome.g[0] = 99  # bypass validation deliberately
    clipped = chromosome.clip()
    assert clipped.g[0] == bounds.n_gradient_operators - 1


# --------------------------------------------------------------------------
# Flat-vector interface (what NSGA-II operates on)
# --------------------------------------------------------------------------

def test_vector_round_trip(bounds) -> None:
    original = Chromosome.random(bounds, np.random.default_rng(3))
    restored = Chromosome.from_vector(original.to_vector(), bounds)
    assert restored == original


def test_vector_layout_is_gene_major(bounds) -> None:
    chromosome = make(bounds, b=[1, 1, 1, 1, 1, 1], d_g=[5, 0, 0, 0, 0, 0])
    vector = chromosome.to_vector()
    assert vector.size == 30
    assert list(vector[:L]) == [1] * L        # b block first
    assert vector[3 * L] == 5                 # d_g block starts at index 18


def test_from_vector_rejects_a_wrong_length(bounds) -> None:
    with pytest.raises(ValueError, match="length 30"):
        Chromosome.from_vector([0] * 12, bounds)


def test_bound_vectors_match_the_genome_layout(bounds) -> None:
    chromosome = Chromosome.identity(bounds)
    assert chromosome.lower_bounds().size == bounds.n_genes
    assert list(chromosome.upper_bounds()[:L]) == [1] * L          # b
    assert list(chromosome.upper_bounds()[L : 2 * L]) == [4] * L   # g: 5 operators


def test_copy_is_independent(bounds) -> None:
    original = Chromosome.random(bounds, np.random.default_rng(1))
    duplicate = original.copy()
    duplicate.b[0] = 1 - duplicate.b[0]
    assert not np.array_equal(original.b, duplicate.b)


# --------------------------------------------------------------------------
# Decoding rules -- the supervisor's specification
# --------------------------------------------------------------------------

def test_inactive_group_is_ignored_entirely(bounds) -> None:
    """b_i = 0 must suppress the group even with maximum intensity set."""
    chromosome = make(bounds, b=[0] * L, g=[0] * L, d_g=[5] * L)
    strategy = decode(chromosome, GROUP_NAMES)
    assert strategy.is_no_op
    assert strategy.active_groups == []


def test_active_group_with_zero_intensity_produces_no_action(bounds) -> None:
    chromosome = make(bounds, b=[1] * L, d_g=[0] * L)
    strategy = decode(chromosome, GROUP_NAMES)
    assert strategy.is_no_op
    assert strategy.active_groups == GROUP_NAMES  # active, but nothing applied


def test_single_action_decodes_correctly(bounds) -> None:
    chromosome = make(
        bounds,
        b=[0, 0, 0, 1, 0, 0],   # layer3 only
        g=[0, 0, 0, 0, 0, 0],   # first selectable gradient-channel operator
        d_g=[0, 0, 0, 3, 0, 0], # MEDIUM
    )
    strategy = decode(chromosome, GROUP_NAMES)

    expected = selectable_operators("gradient")[0]

    assert len(strategy) == 1
    action = strategy.actions[0]
    assert action.group_name == "layer3"
    assert action.group_index == 3
    assert action.family == "gradient"
    assert action.operator_name == expected
    assert action.level == 3
    assert action.level_name == "MEDIUM"
    # Gradient-free operators are dosed by the fraction of connections they
    # touch, not by a learning rate and an epoch count.
    assert 0.0 < action.hparams["ratio"] <= 1.0


def test_actions_are_emitted_in_forward_layer_order(bounds) -> None:
    chromosome = make(
        bounds,
        b=[1, 0, 1, 0, 0, 1],
        g=[0, 0, 1, 0, 0, 2],
        d_g=[2, 0, 2, 0, 0, 2],
    )
    strategy = decode(chromosome, GROUP_NAMES)
    assert [a.group_name for a in strategy.actions] == ["stem", "layer2", "fc"]
    assert [a.group_index for a in strategy.actions] == [0, 2, 5]


def test_gradient_precedes_smoothing_within_a_group(full_bounds) -> None:
    """The fixed intra-group order: gradient first, smoothing second."""
    chromosome = make(
        full_bounds,
        b=[0, 0, 0, 0, 1, 0],   # layer4
        g=[0] * L, d_g=[0, 0, 0, 0, 2, 0],
        s=[0] * L, d_s=[0, 0, 0, 0, 4, 0],
    )
    strategy = decode(chromosome, GROUP_NAMES)
    assert [a.family for a in strategy.actions] == ["gradient", "smoothing"]
    assert strategy.n_gradient_actions == 1
    assert strategy.n_smoothing_actions == 1


def test_group_major_ordering_across_multiple_groups(full_bounds) -> None:
    """A group is fully processed before the next one begins."""
    chromosome = make(
        full_bounds,
        b=[1, 1, 0, 0, 0, 0],
        d_g=[1, 1, 0, 0, 0, 0],
        d_s=[1, 1, 0, 0, 0, 0],
    )
    strategy = decode(chromosome, GROUP_NAMES)
    assert [(a.group_name, a.family) for a in strategy.actions] == [
        ("stem", "gradient"),
        ("stem", "smoothing"),
        ("layer1", "gradient"),
        ("layer1", "smoothing"),
    ]


def test_zero_smoothing_intensity_skips_the_smoothing_step(bounds) -> None:
    """d_s,i = 0 must produce no smoothing action, even on an active group."""
    chromosome = make(bounds, b=[1] * L, d_g=[2] * L, d_s=[0] * L)
    strategy = decode(chromosome, GROUP_NAMES)
    assert strategy.n_smoothing_actions == 0
    assert strategy.n_gradient_actions == L


def test_nonzero_smoothing_intensity_creates_a_smoothing_action(bounds) -> None:
    """b_i = 1 and d_s,i > 0 must produce exactly one smoothing action."""
    gene = smoothing_gene(bounds, WNOISE_LOOKUP_ID)
    chromosome = make(
        bounds,
        b=[0, 0, 1, 0, 0, 0],
        s=[0, 0, gene, 0, 0, 0],
        d_s=[0, 0, 4, 0, 0, 0],
    )
    strategy = decode(chromosome, GROUP_NAMES)

    assert len(strategy) == 1
    action = strategy.actions[0]
    assert action.family == "smoothing"
    assert action.operator_name == "NOISE"
    assert action.group_name == "layer2"
    assert action.level == 4 and action.level_name == "HIGH"
    # Read from the lookup table rather than pinning a number: these ladders
    # are calibrated and are expected to move. The property under test is that
    # the decoder resolves the level to whatever the table currently holds.
    expected = resolve_hparams("smoothing", WNOISE_LOOKUP_ID, 4)["sigma"]
    assert action.hparams["sigma"] == expected  # relative sigma, calibrated Phase 6c


def test_smoothing_gene_selects_between_the_two_operators(bounds) -> None:
    """Distinct smoothing operators must be reachable by the s gene."""
    names = []
    for lookup_id in (L1_SHRINK_LOOKUP_ID, WNOISE_LOOKUP_ID):
        gene = smoothing_gene(bounds, lookup_id)
        chromosome = make(
            bounds, b=[1] + [0] * 5, s=[gene] + [0] * 5, d_s=[3] + [0] * 5
        )
        names.append(decode(chromosome, GROUP_NAMES).actions[0].operator_name)
    assert names == ["DAMP", "NOISE"]


def test_inactive_group_makes_smoothing_genes_inert(bounds) -> None:
    """b_i = 0 must suppress the smoothing channel too, not just the gradient one."""
    chromosome = make(bounds, b=[0] * L, s=[0] * L, d_s=[5] * L)
    strategy = decode(chromosome, GROUP_NAMES)
    assert strategy.is_no_op
    assert strategy.n_smoothing_actions == 0


def test_both_channels_can_fire_on_one_group(bounds) -> None:
    gene = smoothing_gene(bounds, WNOISE_LOOKUP_ID)
    chromosome = make(
        bounds,
        b=[0, 0, 0, 0, 1, 0],
        d_g=[0, 0, 0, 0, 2, 0],
        s=[0, 0, 0, 0, gene, 0],
        d_s=[0, 0, 0, 0, 3, 0],
    )
    strategy = decode(chromosome, GROUP_NAMES)
    assert [(a.family, a.operator_name) for a in strategy.actions] == [
        ("gradient", "MASK"),
        ("smoothing", "NOISE"),
    ]


def test_smoothing_sigma_levels_are_monotonic(bounds) -> None:
    gene = smoothing_gene(bounds, WNOISE_LOOKUP_ID)
    sigmas = []
    for level in range(1, 6):
        chromosome = make(
            bounds, b=[1] + [0] * 5, s=[gene] + [0] * 5, d_s=[level] + [0] * 5
        )
        sigmas.append(decode(chromosome, GROUP_NAMES).actions[0].hparams["sigma"])
    assert sigmas == sorted(sigmas)
    # Phase 6c: sigma is now RELATIVE (multiples of each tensor's std), so one
    # value means a comparable perturbation in every layer group.
    # The ladder must rise with intensity and give five distinct rungs. The
    # actual values come from calibration and change when it is re-run, so
    # pinning them makes the test fail on every recalibration for no reason.
    expected = [
        resolve_hparams("smoothing", WNOISE_LOOKUP_ID, level)["sigma"]
        for level in range(1, 6)
    ]
    assert sigmas == expected
    assert sigmas == sorted(sigmas), "intensity ladder must be non-decreasing"
    assert len(set(sigmas)) == 5, "five levels must give five distinct doses"


def test_smoothing_only_group_skips_the_gradient_step(full_bounds) -> None:
    chromosome = make(
        full_bounds, b=[0, 0, 0, 0, 0, 1], d_g=[0] * L, d_s=[0, 0, 0, 0, 0, 3]
    )
    strategy = decode(chromosome, GROUP_NAMES)
    assert len(strategy) == 1
    assert strategy.actions[0].family == "smoothing"


def test_every_level_resolves_to_hyperparameters(bounds) -> None:
    for level in range(1, 6):
        chromosome = make(bounds, b=[1] + [0] * 5, d_g=[level] + [0] * 5)
        action = decode(chromosome, GROUP_NAMES).actions[0]
        assert action.level == level
        assert action.hparams


def test_decode_rejects_a_group_name_mismatch(bounds) -> None:
    with pytest.raises(ValueError, match="expected 6 group names"):
        decode(Chromosome.identity(bounds), ["stem", "fc"])


# --------------------------------------------------------------------------
# Canonical form and caching
# --------------------------------------------------------------------------

def test_latent_genes_do_not_change_the_canonical_key(bounds) -> None:
    """Two genomes differing only in ignored genes must share a cache entry."""
    active = make(bounds, b=[1, 0, 0, 0, 0, 0], g=[1, 0, 0, 0, 0, 0], d_g=[2, 0, 0, 0, 0, 0])
    # Group 1 is inactive, so its g / d_g values are irrelevant.
    latent = make(bounds, b=[1, 0, 0, 0, 0, 0], g=[1, 2, 0, 0, 0, 0], d_g=[2, 5, 0, 0, 0, 0])

    assert active != latent  # different genomes
    assert decode(active, GROUP_NAMES).canonical_key() == (
        decode(latent, GROUP_NAMES).canonical_key()
    )


def test_operator_gene_is_irrelevant_when_intensity_is_off(bounds) -> None:
    a = make(bounds, b=[1] * L, g=[0] * L, d_g=[0] * L)
    b = make(bounds, b=[1] * L, g=[2] * L, d_g=[0] * L)
    assert decode(a, GROUP_NAMES).canonical_key() == decode(b, GROUP_NAMES).canonical_key()


def test_different_strategies_have_different_keys(bounds) -> None:
    a = make(bounds, b=[1] + [0] * 5, g=[0] * L, d_g=[2] + [0] * 5)  # GA
    b = make(bounds, b=[1] + [0] * 5, g=[1] + [0] * 5, d_g=[2] + [0] * 5)  # FT
    assert decode(a, GROUP_NAMES).canonical_key() != decode(b, GROUP_NAMES).canonical_key()


def test_intensity_affects_the_key(bounds) -> None:
    a = make(bounds, b=[1] + [0] * 5, d_g=[2] + [0] * 5)
    b = make(bounds, b=[1] + [0] * 5, d_g=[4] + [0] * 5)
    assert decode(a, GROUP_NAMES).canonical_key() != decode(b, GROUP_NAMES).canonical_key()


def test_canonical_key_is_stable_across_processes(bounds) -> None:
    """SHA-256, not Python's salted hash(), so the cache survives a restart."""
    chromosome = make(bounds, b=[1] + [0] * 5, g=[1] + [0] * 5, d_g=[3] + [0] * 5)
    key = decode(chromosome, GROUP_NAMES).canonical_key()
    assert len(key) == 16 and all(c in "0123456789abcdef" for c in key)
    assert key == decode(chromosome, GROUP_NAMES).canonical_key()


def test_no_op_strategies_share_one_key(bounds) -> None:
    identity = Chromosome.identity(bounds)
    all_active_zero_intensity = make(bounds, b=[1] * L, d_g=[0] * L)
    assert decode(identity, GROUP_NAMES).canonical_key() == (
        decode(all_active_zero_intensity, GROUP_NAMES).canonical_key()
    )


# --------------------------------------------------------------------------
# Reporting helpers
# --------------------------------------------------------------------------

def test_estimated_epochs_sums_the_plan(bounds) -> None:
    chromosome = make(bounds, b=[1, 1, 0, 0, 0, 0], d_g=[1, 5, 0, 0, 0, 0])
    strategy = decode(chromosome, GROUP_NAMES)
    # Gradient-free operators carry no `epochs` key at all; the estimator
    # defaults them to 1, and this test must use the same convention or it is
    # asserting a different quantity from the one under test.
    expected = sum(a.hparams.get("epochs", 1) for a in strategy.actions)
    assert strategy.estimated_epochs() == expected


def test_describe_lists_every_action(bounds) -> None:
    chromosome = make(bounds, b=[1, 0, 0, 0, 0, 1], d_g=[2, 0, 0, 0, 0, 3])
    text = decode(chromosome, GROUP_NAMES).describe()
    assert "stem" in text and "fc" in text
    assert text.count("\n") == 2  # header + two actions


def test_describe_handles_the_no_op_case(bounds) -> None:
    assert "no-op" in decode(Chromosome.identity(bounds), GROUP_NAMES).describe()


def test_to_dict_is_json_serialisable(bounds) -> None:
    import json

    chromosome = make(bounds, b=[1] + [0] * 5, d_g=[3] + [0] * 5)
    payload = decode(chromosome, GROUP_NAMES).to_dict()
    json.dumps(payload)  # must not raise
    assert payload["n_actions"] == 1
    assert payload["chromosome"]["b"] == [1, 0, 0, 0, 0, 0]


# --------------------------------------------------------------------------
# Integration with the real model registry
# --------------------------------------------------------------------------

def test_decodes_against_the_real_resnet18_registry() -> None:
    """L and the group names must come from the actual model, not a constant."""
    model_cfg = load_config("model/resnet18.yaml")["model"]
    registry = build_registry(build_model(model_cfg, num_classes=10), model_cfg)

    bounds = ChromosomeBounds.from_registry(n_groups=len(registry))
    chromosome = Chromosome.random(bounds, np.random.default_rng(0), p_active=1.0)
    strategy = decode(chromosome, registry.names)

    assert bounds.n_groups == 6
    assert set(strategy.active_groups) <= set(registry.names)
    for action in strategy.actions:
        assert registry[action.group_name].name == action.group_name


def test_every_decoded_action_is_executable(bounds) -> None:
    """Any random chromosome must decode to operators that actually exist."""
    from medus.operators import build_operator

    rng = np.random.default_rng(0)
    for _ in range(30):
        strategy = decode(Chromosome.random(bounds, rng), GROUP_NAMES)
        for action in strategy.actions:
            operator = build_operator(action.family, action.operator_id)
            assert operator.name == action.operator_name
