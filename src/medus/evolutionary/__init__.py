"""Population handling and the NSGA-II search.

``nsga2.py``       fast non-dominated sorting, crowding distance, binary
                   tournament selection, and integer-coded uniform crossover /
                   random-reset mutation suited to the ``(b, g, s, d_g, d_s)``
                   genome.
``population.py``  batch evaluation of a generation over one SEC instance, with
                   objective caching keyed by the canonical decoded strategy and
                   per-individual CSV logging.

The NSGA-II implementation is written from scratch as part of the dissertation
contribution. The sorting, crowding and selection routines are pure functions of
an objective matrix, so they are tested against hand-worked examples rather than
only through an expensive end-to-end run.

The search never selects an operator itself: it varies gene *values*, and
:class:`~medus.chromosome.genome.ChromosomeBounds` maps those onto the selectable
lookup-table IDs. A non-selectable method is therefore unreachable by
construction, not by a check inside the algorithm.
"""

from medus.evolutionary.nsga2 import (
    NSGA2,
    OBJECTIVE_NAMES,
    GenerationRecord,
    NSGA2Config,
    NSGA2Result,
    binary_tournament,
    crowded_comparison,
    crowding_distance,
    dominates,
    fast_non_dominated_sort,
    objective_matrix,
    record_from_dict,
    random_reset_mutation,
    uniform_crossover,
)
from medus.evolutionary.checkpoint import (
    CHECKPOINT_VERSION,
    ResumeMismatch,
    SearchState,
    assert_compatible,
    build_fingerprint,
    load_state,
    restore_population,
    save_state,
)
from medus.evolutionary.population import EvaluationRecord, PopulationEvaluator

__all__ = [
    "NSGA2",
    "NSGA2Config",
    "NSGA2Result",
    "GenerationRecord",
    "OBJECTIVE_NAMES",
    "dominates",
    "fast_non_dominated_sort",
    "crowding_distance",
    "crowded_comparison",
    "binary_tournament",
    "uniform_crossover",
    "random_reset_mutation",
    "objective_matrix",
    "CHECKPOINT_VERSION",
    "ResumeMismatch",
    "SearchState",
    "assert_compatible",
    "build_fingerprint",
    "load_state",
    "restore_population",
    "save_state",
    "record_from_dict",
    "PopulationEvaluator",
    "EvaluationRecord",
]
