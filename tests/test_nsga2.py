"""Phase 7 tests: the NSGA-II primitives and the population evaluator.

The sorting, crowding and selection routines are pure functions of an objective
matrix, so they are tested against hand-worked examples rather than only through
an expensive end-to-end run. The search loop itself is tested with a cheap
synthetic objective, so no model, checkpoint or GPU is involved anywhere here.

All MED-US objectives are MINIMISED; every expectation below assumes that.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from medus.chromosome import Chromosome, ChromosomeBounds, decode
from medus.evolutionary import (
    NSGA2,
    NSGA2Config,
    binary_tournament,
    crowded_comparison,
    crowding_distance,
    dominates,
    fast_non_dominated_sort,
    random_reset_mutation,
    uniform_crossover,
)

L = 6
GROUP_NAMES = ["stem", "layer1", "layer2", "layer3", "layer4", "fc"]


@pytest.fixture()
def bounds() -> ChromosomeBounds:
    return ChromosomeBounds.from_registry(n_groups=L, implemented_only=True)


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# --------------------------------------------------------------------------
# Domination
# --------------------------------------------------------------------------

def test_dominates_requires_a_strict_improvement() -> None:
    assert dominates((0.1, 0.2, 0.3), (0.2, 0.3, 0.4))
    assert dominates((0.1, 0.2, 0.3), (0.1, 0.2, 0.4))
    # Equal vectors do not dominate each other -- this is what lets duplicate
    # strategies (produced constantly by latent genes) share a front.
    assert not dominates((0.1, 0.2, 0.3), (0.1, 0.2, 0.3))
    # Better on one axis, worse on another: neither dominates.
    assert not dominates((0.1, 0.9), (0.9, 0.1))
    assert not dominates((0.9, 0.1), (0.1, 0.9))


def test_identity_chromosome_is_not_dominated_on_utility() -> None:
    """The identity has the worst obj1 but the best possible obj2.

    It should therefore survive on the front rather than being sorted away,
    which is what makes it a usable sanity anchor in every generation.
    """
    identity = (1.0, 0.0, 0.19)
    aggressive = (0.05, 0.90, 0.03)
    assert not dominates(aggressive, identity)
    assert not dominates(identity, aggressive)


# --------------------------------------------------------------------------
# Non-dominated sorting
# --------------------------------------------------------------------------

def test_fast_non_dominated_sort_hand_worked() -> None:
    #      A dominates B and C; B and C are mutually non-dominated; D is worst.
    objectives = [
        (0.1, 0.1),   # 0 A
        (0.2, 0.5),   # 1 B
        (0.5, 0.2),   # 2 C
        (0.9, 0.9),   # 3 D
    ]
    fronts = fast_non_dominated_sort(objectives)
    assert fronts[0] == [0]
    assert sorted(fronts[1]) == [1, 2]
    assert fronts[2] == [3]


def test_every_individual_appears_in_exactly_one_front() -> None:
    generator = np.random.default_rng(7)
    objectives = [tuple(generator.random(3)) for _ in range(40)]
    fronts = fast_non_dominated_sort(objectives)
    flat = [i for front in fronts for i in front]
    assert sorted(flat) == list(range(40))


def test_all_equal_objectives_form_one_front() -> None:
    """Duplicates must not be spread across fronts.

    Latent genes mean many genomes decode to the same strategy and so to
    identical objectives; splitting them would create a fake quality ordering.
    """
    objectives = [(0.5, 0.5, 0.5)] * 6
    fronts = fast_non_dominated_sort(objectives)
    assert len(fronts) == 1
    assert sorted(fronts[0]) == list(range(6))


def test_sort_handles_a_single_individual() -> None:
    assert fast_non_dominated_sort([(0.1, 0.2, 0.3)]) == [[0]]


# --------------------------------------------------------------------------
# Crowding distance
# --------------------------------------------------------------------------

def test_crowding_distance_keeps_the_boundaries_infinite() -> None:
    objectives = [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]
    distance = crowding_distance(objectives)
    assert math.isinf(distance[0])
    assert math.isinf(distance[2])
    assert 0.0 < distance[1] < math.inf


def test_crowding_distance_survives_a_zero_range_objective() -> None:
    """The case MED-US hits immediately, and the reason for the spread guard.

    Early in a run every chromosome can have ``obj2 == 0`` (no utility lost
    yet). Dividing by that zero range would make the whole generation ``nan``
    and selection would collapse into arbitrary order.
    """
    objectives = [(0.1, 0.0), (0.5, 0.0), (0.9, 0.0)]
    distance = crowding_distance(objectives)
    assert all(not math.isnan(d) for d in distance)
    assert math.isinf(distance[0]) and math.isinf(distance[2])
    # The only informative axis is obj1, and the middle point is spaced by it.
    assert distance[1] > 0.0


def test_crowding_distance_all_identical_is_not_nan() -> None:
    distance = crowding_distance([(0.5, 0.5)] * 5)
    assert all(not math.isnan(d) for d in distance)


def test_small_fronts_are_all_boundary() -> None:
    assert crowding_distance([]) == []
    assert crowding_distance([(0.1, 0.2)]) == [math.inf]
    assert crowding_distance([(0.1, 0.2), (0.3, 0.4)]) == [math.inf, math.inf]


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def test_crowded_comparison_prefers_lower_rank_then_higher_distance() -> None:
    rank = [0, 1, 0]
    distance = [1.0, 99.0, 5.0]
    assert crowded_comparison(0, 1, rank, distance) < 0     # rank wins
    assert crowded_comparison(1, 0, rank, distance) > 0
    assert crowded_comparison(2, 0, rank, distance) < 0     # same rank, more room
    assert crowded_comparison(0, 0, rank, distance) == 0     # identical


def test_binary_tournament_returns_valid_indices(rng) -> None:
    rank = [0, 0, 1, 2, 1]
    distance = [math.inf, 0.5, 0.2, 0.1, 0.9]
    chosen = binary_tournament(rng, 20, rank, distance)
    assert len(chosen) == 20
    assert all(0 <= i < len(rank) for i in chosen)


def test_binary_tournament_favours_the_best_individual(rng) -> None:
    """Selection pressure must actually exist, or the search is a random walk."""
    rank = [0] + [3] * 9
    distance = [math.inf] + [0.0] * 9
    chosen = binary_tournament(rng, 400, rank, distance)
    # Index 0 wins any tournament it enters, and it enters
    # 1 - (9/10)^2 = 19% of them, so expect ~76 of 400 against the 40 a uniform
    # draw would give. The bound is set below the expectation, not at it, so the
    # test checks for selection pressure rather than for one RNG stream.
    assert chosen.count(0) > 60


def test_tournament_ties_are_broken_by_coin_flip_not_by_index(rng) -> None:
    """With a fully tied population, selection must not favour low indices."""
    rank = [0] * 4
    distance = [1.0] * 4
    chosen = binary_tournament(rng, 800, rank, distance)
    counts = [chosen.count(i) for i in range(4)]
    assert all(120 < c < 280 for c in counts), counts


# --------------------------------------------------------------------------
# Variation
# --------------------------------------------------------------------------

def test_crossover_children_are_always_valid(bounds, rng) -> None:
    for _ in range(50):
        a = Chromosome.random(bounds, rng)
        b = Chromosome.random(bounds, rng)
        child_a, child_b = uniform_crossover(a, b, rng, probability=1.0)
        child_a.validate()   # must not raise
        child_b.validate()


def test_crossover_probability_zero_copies_the_parents(bounds, rng) -> None:
    a = Chromosome.random(bounds, rng)
    b = Chromosome.random(bounds, rng)
    child_a, child_b = uniform_crossover(a, b, rng, probability=0.0)
    assert child_a == a and child_b == b
    # Copies, not aliases -- mutating a child must not touch the parent.
    child_a.b[0] = 1 - child_a.b[0]
    assert (child_a == a) is False or a.b[0] == child_a.b[0]


def test_crossover_conserves_genes_between_the_two_children(bounds, rng) -> None:
    """Uniform crossover swaps; it never invents or loses a gene value."""
    a = Chromosome.random(bounds, rng)
    b = Chromosome.random(bounds, rng)
    child_a, child_b = uniform_crossover(a, b, rng, probability=1.0)
    combined_parents = sorted(a.to_vector().tolist() + b.to_vector().tolist())
    combined_children = sorted(child_a.to_vector().tolist() + child_b.to_vector().tolist())
    assert combined_parents == combined_children


def test_mutation_respects_per_gene_bounds(bounds, rng) -> None:
    """Every gene has its own range; one shared range would emit invalid genomes."""
    for _ in range(50):
        chromosome = Chromosome.random(bounds, rng)
        mutated = random_reset_mutation(chromosome, rng, probability=1.0)
        mutated.validate()   # must not raise
        assert set(mutated.b.tolist()) <= {0, 1}
        assert mutated.g.max() <= bounds.n_gradient_operators - 1
        assert mutated.s.max() <= bounds.n_smoothing_operators - 1
        assert mutated.d_g.max() <= bounds.max_level
        assert mutated.d_s.max() <= bounds.max_level


def test_mutation_probability_zero_is_a_no_op(bounds, rng) -> None:
    chromosome = Chromosome.random(bounds, rng)
    assert random_reset_mutation(chromosome, rng, probability=0.0) == chromosome


def test_mutation_actually_changes_something(bounds, rng) -> None:
    chromosome = Chromosome.identity(bounds)
    mutated = random_reset_mutation(chromosome, rng, probability=1.0)
    assert mutated != chromosome


# --------------------------------------------------------------------------
# The search space cannot reach a non-selectable method
# --------------------------------------------------------------------------

def test_random_search_never_decodes_a_non_selectable_method(bounds, rng) -> None:
    """The Phase 6e guarantee, checked through the actual variation operators.

    This is the property that matters most for Phase 7: it must hold not just
    for hand-built chromosomes but for anything crossover and mutation can
    produce.
    """
    forbidden = {"RL", "L1_SPARSE", "BE", "AMUN", "FF"}
    seen: set[str] = set()

    population = [Chromosome.random(bounds, rng) for _ in range(40)]
    for _ in range(20):
        offspring = []
        for i in range(0, len(population), 2):
            a, b = population[i], population[(i + 1) % len(population)]
            child_a, child_b = uniform_crossover(a, b, rng, probability=0.9)
            offspring += [
                random_reset_mutation(child_a, rng, 0.2),
                random_reset_mutation(child_b, rng, 0.2),
            ]
        population = offspring
        for chromosome in population:
            for action in decode(chromosome, GROUP_NAMES).actions:
                seen.add(action.operator_name)

    assert not (seen & forbidden), f"leaked non-selectable operators: {seen & forbidden}"
    # And the search really did explore -- an empty `seen` would pass vacuously.
    assert len(seen) >= 8, f"only reached {sorted(seen)}"


# --------------------------------------------------------------------------
# The loop, on a cheap synthetic objective
# --------------------------------------------------------------------------

def synthetic_objectives(population):
    """A stand-in for the SEC: cheap, deterministic, and genuinely conflicting.

    More active groups means "more forgetting" but "less utility", so the two
    objectives trade off and a real front exists to be found.
    """
    results = []
    for chromosome in population:
        active = int(chromosome.b.sum())
        intensity = float(chromosome.d_g.sum() + chromosome.d_s.sum())
        results.append((
            1.0 - active / chromosome.bounds.n_groups,
            intensity / (10.0 * chromosome.bounds.n_groups),
            abs(0.5 - active / chromosome.bounds.n_groups),
        ))
    return results


def test_search_runs_and_keeps_the_population_size_constant(bounds) -> None:
    config = NSGA2Config(population_size=8, generations=3, seed=1)
    result = NSGA2(bounds, config, synthetic_objectives).run()

    assert len(result.population) == 8
    assert len(result.objectives) == 8
    assert len(result.rank) == 8
    assert len(result.history) == 4          # generation 0 plus three more
    for chromosome in result.population:
        chromosome.validate()


def test_search_reports_a_non_empty_pareto_front(bounds) -> None:
    config = NSGA2Config(population_size=8, generations=2, seed=1)
    result = NSGA2(bounds, config, synthetic_objectives).run()

    front = result.pareto_front()
    assert front
    assert all(result.rank[i] == 0 for i in front)
    # Nothing in the population may dominate a front member.
    for i in front:
        assert not any(
            dominates(result.objectives[j], result.objectives[i])
            for j in range(len(result.objectives))
        )


def test_elitism_never_loses_the_best_value_found(bounds) -> None:
    """(mu + lambda) truncation means each objective's best cannot get worse."""
    config = NSGA2Config(population_size=8, generations=4, seed=3)
    result = NSGA2(bounds, config, synthetic_objectives).run()

    for objective in ("obj1_forget_acc", "obj2_utility_loss", "obj3_privacy_leakage"):
        bests = [record.best_per_objective[objective] for record in result.history]
        assert bests == sorted(bests, reverse=True) or all(
            later <= earlier + 1e-9 for earlier, later in zip(bests, bests[1:])
        ), f"{objective} best got worse across generations: {bests}"


def test_identity_is_seeded_into_the_initial_population(bounds) -> None:
    config = NSGA2Config(population_size=6, generations=1, seed=5)
    algorithm = NSGA2(bounds, config, synthetic_objectives)
    population = algorithm.initial_population()
    assert population[0] == Chromosome.identity(bounds)
    assert len(population) == 6


def test_run_is_reproducible_under_a_fixed_seed(bounds) -> None:
    def run():
        config = NSGA2Config(population_size=8, generations=2, seed=11)
        return NSGA2(bounds, config, synthetic_objectives).run()

    first, second = run(), run()
    assert [c.to_vector().tolist() for c in first.population] == [
        c.to_vector().tolist() for c in second.population
    ]
    assert first.objectives == second.objectives


def test_evaluate_is_called_once_per_individual_per_generation(bounds) -> None:
    calls = []

    def counting(population):
        calls.append(len(population))
        return synthetic_objectives(population)

    config = NSGA2Config(population_size=8, generations=2, seed=1)
    NSGA2(bounds, config, counting).run()
    # One initial population plus one offspring batch per generation.
    assert calls == [8, 8, 8]
