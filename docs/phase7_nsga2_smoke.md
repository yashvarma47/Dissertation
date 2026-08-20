# Phase 7 — NSGA-II smoke test

> **This is a plumbing test, not an experiment.** Eight individuals over two
> generations cannot say anything about the Pareto front: the front is whatever
> the initial random draw happened to contain. Any statement of the form "operator
> X is good" derived from these numbers would be an artefact of the sample size.
> The purpose is to prove that chromosomes can be generated, decoded through the
> final atomic lookup table, evaluated by the SEC, sorted, and saved.

## 1. What was built

| File | Purpose |
|---|---|
| `src/medus/evolutionary/nsga2.py` | Non-dominated sorting, crowding distance, binary tournament, integer-coded variation, the NSGA-II loop |
| `src/medus/evolutionary/population.py` | Batch evaluation over one SEC instance, objective caching, per-individual logging |
| `configs/search/nsga2_smoke.yaml` | Smoke configuration |
| `experiments/run_nsga2_smoke.py` | Runner, with the eleven checks asserted |
| `tests/test_nsga2.py` | 27 unit tests on the primitives, all on synthetic objectives |

NSGA-II is written from scratch rather than taken from a library. The genome is
not a real vector — five integer gene blocks with different bounds, latent genes
behind a `b` mask — so SBX and polynomial mutation do not apply. The sorting,
crowding and selection routines are pure functions of an objective matrix, which
is what makes them testable against hand-worked examples without a GPU.

Two design choices worth recording:

* **Uniform crossover, not one-point.** The flat genome is gene-major
  `[b | g | s | d_g | d_s]`, so a single cut point would almost always split
  between gene *types* and children would inherit whole channels intact. Uniform
  crossover mixes at the level of individual (gene, group) pairs, which is what a
  layer-wise strategy is actually made of.
* **Random-reset mutation drawn from each gene's own bounds.** Operator IDs are
  unordered categoricals — ID 2 is not "between" 1 and 3 — so a local step has no
  meaning on the `g`/`s` genes, and a single shared range would emit invalid
  genomes.

## 2. Configuration used

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10 / ResNet-18, `cifar10_resnet18_seed42_best.pt` |
| Population size | 8 |
| Generations | 2 |
| Seed | 42 |
| Crossover | uniform integer, p = 0.9 |
| Mutation | random reset, p = 1/30 (= 1/`n_genes`) |
| `p_active` | 0.5 |
| Objective caching | on, keyed by canonical decoded strategy |
| SEC settings | inherited from `evaluation/sec_debug.yaml` — forget 512, retain 1024, test 1024, MIA non-members 512, `batch_cap` 8 |
| Search space | L = 6 groups; gradient IDs `(0,1,3,6,7)`, smoothing IDs `(1,2,4,5,6)`; intensities 0–5 |

No operator ladder was modified, and no lookup ID or gene mapping was changed.

## 3. Results

**23 individuals evaluated + 1 cache hit = 24 slots. 23 successes, 0 failures,
0 NaN.**

| Generation | Evaluated | Fronts | best obj1 | best obj2 | best obj3 | Wall |
|---|---|---|---|---|---|---|
| 0 (initial) | 8 | 5 \| 2 \| 1 | 0.0781 | 0.0000 | 0.0149 | — |
| 1 | 8 | 8 | 0.0781 | 0.0000 | 0.0104 | 61.3 s |
| 2 | 8 | 8 | 0.0156 | 0.0000 | 0.0027 | 36.4 s |

Objective ranges across the final population:

| Objective | Best (min) | Worst (max) |
|---|---|---|
| `obj1` forget accuracy | 0.015625 | 1.000000 |
| `obj2` utility loss | 0.000000 | 0.978417 |
| `obj3` privacy leakage | 0.002678 | 0.162811 |

Final Pareto front — **all 8 individuals, rank 0**:

| # | obj1 | obj2 | obj3 | Operators |
|---|---|---|---|---|
| 0 | 0.8516 | 0.1840 | 0.1628 | BS \| GA \| WNOISE |
| 1 | 0.0156 | 0.9784 | 0.0326 | L1_SHRINK \| SALUN \| GA \| WNOISE |
| 2 | 1.0000 | 0.0000 | 0.1565 | GA |
| 3 | 0.0879 | 0.9003 | 0.0027 | RL_FORGET \| NEGGRAD_PLUS \| WNOISE |
| 4 | 0.4863 | 0.5108 | 0.0193 | RL_FORGET \| GA |
| 5 | 0.3262 | 0.6763 | 0.0840 | EWC_PB \| NEGGRAD_PLUS \| EWC_PB \| SALUN \| BS \| WNOISE |
| 6 | 0.9922 | 0.0021 | 0.1455 | GA \| EWC_PB |
| 7 | 0.0938 | 0.8756 | 0.0601 | RL_FORGET \| L1_SHRINK \| L1_SHRINK |

Runtime: mean **6.88 s** per individual, range 2.99–15.85 s, 158 s wall clock.

## 4. Checks

All eleven passed.

| # | Check | Evidence |
|---|---|---|
| 1 | Chromosomes generated correctly | 8 individuals, 30 genes, all `validate()` clean |
| 2 | Gene indices map to correct lookup IDs | `g=[0,1,3,6,7]`, `s=[1,2,4,5,6]` |
| 3a | No non-selectable operator in the search space | blocked: RL, BE, AMUN, L1_SPARSE, FF |
| 3b | No non-selectable method executed | 10 operators used, none forbidden |
| 4 | SEC ran successfully for every individual | 23/23 ok |
| 5 | All three objectives finite | 24 evaluations |
| 6 | No NaN, no failed evaluations | `failures = 0` |
| 7 | Pareto front saved | 8 rows → `pareto_front.csv` |
| 8 | Population history saved | 24 rows → `evaluation_history.csv` |
| 9 | Runtime logged per individual | mean 6.88 s, range 2.99–15.85 s |
| 10 | Level-0 / no-op behaviour valid | identity → `obj1 = 1.0`, `obj2 = 0.0`, 0 actions, seen twice |
| 11 | Original checkpoint unchanged | `67dde6058de6ab83…` |

All ten selectable operators appeared across the run: GA, FT, BS, NEGGRAD_PLUS,
RL_FORGET, SALUN, WFISHER, WNOISE, L1_SHRINK, EWC_PB.

## 5. Outputs

```
results/nsga2/smoke/pareto_front.csv        final non-dominated set, decoded
results/nsga2/smoke/evaluation_history.csv  every individual, every generation
results/nsga2/smoke/generations.csv         per-generation front sizes and bests
results/nsga2/smoke/final_population.csv    survivors with rank and objectives
results/nsga2/smoke/smoke_summary.json      configuration, counts, all checks
```

## 6. Issues to address before scaling up

Nothing blocking, but four things should be settled first.

**a. Objective caching barely fires, and that is expected — but it will matter.**
1 hit in 24 slots (23 unique strategies from 24 genomes). With `p_active = 0.5`
and a 5×5 operator library the space is enormous, so early generations collide
rarely. Collisions rise as the population converges, so the cache earns its keep
late rather than early. It is worth reporting the hit rate in the full run rather
than assuming a saving.

**b. Runtime varies 5× between individuals (2.99 s to 15.85 s).** Cost scales
with the number of active groups and with which operators are drawn — `FT` at 5
epochs and `WFISHER`'s recursion are far more expensive than a direct write. A
budget for the full search cannot use the mean alone: 20 × 30 = 600 evaluations
at 6.88 s is ~69 minutes, but a population that drifts towards expensive
multi-group strategies could be several times that. Worth logging cost per
generation and considering `estimated_epochs` as a tie-breaker.

**c. The whole final population is one front.** With 8 individuals and 3
objectives, nothing dominates anything — the front is the population. This is
the expected behaviour of NSGA-II at tiny population sizes and is not a bug, but
it means crowding distance is doing all of the selection work here and rank is
doing none. The full run needs a population large enough for rank to discriminate;
20 is the current plan and is probably the minimum.

**d. `obj2` is exactly 0.0 for several individuals, so its crowding range can
collapse.** The guard in `crowding_distance` handles a zero-range objective
(tested), but it means those individuals are separated only by `obj1`/`obj3`.
Not a defect — worth remembering when reading early-generation diversity.

One observation that is *not* a concern: the front contains both the identity
(`obj1 = 1.0`, `obj2 = 0.0`) and near-total forgetting (`obj1 = 0.0156`,
`obj2 = 0.978`). Both corners being present is the correct shape for a
multi-objective front — the identity is genuinely non-dominated because nothing
else preserves utility perfectly.

---

**Status:** Phase 7 smoke test complete and passing. The full NSGA-II search has
**not** been started.
