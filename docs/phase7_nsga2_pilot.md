# Phase 7 — NSGA-II pilot run

20 individuals × 5 generations against the final Phase 6e atomic operator
library. Larger than the smoke test, still controlled. **The full experiment has
not been started.**

The run itself passed every check. The interesting result is not the front — it
is what the front's *shape* reveals about the problem, and it changes the
recommendation for scaling up. See §7.

## 1. Configuration

| Setting | Value |
|---|---|
| Dataset / model | CIFAR-10 / ResNet-18, `cifar10_resnet18_seed42_best.pt` |
| Population × generations | 20 × 5 |
| Seed | 42 |
| Crossover / mutation | uniform integer p = 0.9 / random reset p = 1/30 |
| `p_active` | 0.5 |
| Caching | on, keyed by canonical decoded strategy |
| SEC subsets | forget 512, retain 1024, test 1024, MIA non-member 512, `batch_cap` 8 |
| Search space | L = 6, genome 30, gradient IDs `(0,1,3,6,7)`, smoothing IDs `(1,2,4,5,6)`, intensities 0–5 |

No operator ID, gene mapping, ladder or calibrated value was changed; no
operator was added; no calibration was re-run.

## 2. Run result

**120 slots = 100 evaluated + 20 cache hits (16.7%). 100 successes, 0 failures,
0 NaN.** Wall clock 13.6 min; mean 8.17 s per individual (2.63–16.60 s).
Checkpoint unchanged (`67dde6058de6ab83…`).

All eleven checks passed: gene-to-ID mapping unchanged, no non-selectable
operator reachable or executed, all objectives finite, runtime logged per
individual, cache hit rate reported, all outputs saved.

## 3. Pareto front summary

| Generation | Fronts | best obj1 | best obj2 | best obj3 |
|---|---|---|---|---|
| 0 | 14 \| 4 \| 2 | 0.0781 | 0.0000 | 0.0004 |
| 1 | **20** | 0.0039 | 0.0000 | 0.0004 |
| 2 | **20** | 0.0039 | 0.0000 | 0.0002 |
| 3 | **20** | 0.0039 | 0.0000 | 0.0002 |
| 4 | **20** | 0.0039 | 0.0000 | 0.0002 |
| 5 | **20** | 0.0020 | 0.0000 | 0.0002 |

Final objective ranges: `obj1` 0.0020–1.0000, `obj2` 0.0000–0.9959,
`obj3` 0.0002–0.1763.

**Rank structure is *not* more meaningful than in the smoke test.** After
generation 0 the whole population is a single front, exactly as at 8
individuals. My Phase 7 smoke-test note predicted that 20 individuals would let
rank start discriminating. That prediction was wrong, and §7 explains why — the
cause is not population size.

## 4. Balanced candidates

Filters: `forget_acc < 0.5`, `utility_loss < 0.3`, `privacy_leakage < 0.08`.

**Zero candidates**, out of 120 evaluations. Not one individual satisfied even
the first two conditions together:

| Condition | Count |
|---|---|
| `forget_acc < 0.5` | 78 / 120 |
| `utility_loss < 0.3` | 34 / 120 |
| `privacy_leakage < 0.08` | 89 / 120 |
| **`forget_acc < 0.5` AND `utility_loss < 0.3`** | **0 / 120** |

Near-misses:

* *forgets well, utility cost 0.3–0.5*: **0**
* *keeps utility, `forget_acc` 0.5–0.8*: **4**

| obj1 | obj2 | obj3 | Operators |
|---|---|---|---|
| 0.6680 | 0.2980 | 0.0750 | FT \| WFISHER \| BS \| FT \| L1_SHRINK |
| 0.7227 | 0.2621 | 0.0419 | BS \| L1_SHRINK \| BS \| L1_SHRINK |
| 0.7441 | 0.2590 | 0.0455 | NEGGRAD_PLUS \| WNOISE \| BS \| SALUN |
| 0.7988 | 0.2477 | 0.1566 | BS \| SALUN |

## 5. Operator usage

Every operator was selected — **no operator is dead**.

| Gradient | Count | | Smoothing | Count |
|---|---|---|---|---|
| `RL_FORGET` | 71 | | `EWC_PB` | 76 |
| `FT` | 53 | | `WNOISE` | 70 |
| `GA` | 46 | | `L1_SHRINK` | 64 |
| `NEGGRAD_PLUS` | 43 | | `WFISHER` | 43 |
| `BS` | 40 | | `SALUN` | 28 |

Most common co-occurring pairs: `RL_FORGET+WNOISE` (33), `EWC_PB+FT` (32),
`L1_SHRINK+RL_FORGET` (30), `L1_SHRINK+WNOISE` (26), `EWC_PB+NEGGRAD_PLUS` (23).

These frequencies are close to what random sampling would give (each operator is
1 of 5 in its channel). With 5 generations there is not enough selection pressure
to read preference into them, and they should not be reported as evidence that
the search *prefers* any operator.

## 6. Action counts

| `n_actions` | Individuals | mean `obj1` | mean `obj2` | fraction with `obj2 > 0.8` |
|---|---|---|---|---|
| 0 | 3 | 1.0000 | 0.0000 | 0.00 |
| 1 | 4 | 1.0000 | 0.0039 | 0.00 |
| 2 | 14 | 0.6656 | 0.3359 | 0.29 |
| 3 | 19 | 0.2777 | 0.7078 | 0.63 |
| 4 | 27 | 0.5037 | 0.4888 | 0.48 |
| 5 | 19 | 0.1834 | 0.8089 | 0.79 |
| 6 | 13 | 0.2191 | 0.7624 | 0.69 |
| 7 | 8 | 0.1169 | 0.8727 | 0.88 |
| 8 | 10 | 0.3074 | 0.6917 | 0.60 |
| 9–10 | 3 | ~0.06 | ~0.90 | 1.00 |

**Yes — high action counts usually collapse utility.** Pearson *r* between
`n_actions` and `obj2` is **+0.55**, and every strategy with 9 or more actions
lost more than 80% of test accuracy. Two or fewer actions is the only regime
that reliably preserves utility, and it is also the regime that barely forgets.

## 7. The finding that matters: the objective space is degenerate

Across all 120 evaluations:

```
corr(obj1, obj2) = -0.9992
obj1 + obj2      =  0.9921  (sd 0.0165, min 0.9550, max 1.0465)
|obj1 + obj2 - 1| <= 0.05 for 120/120 individuals (100%)
```

`obj1` and `obj2` are **the same axis with opposite sign**. Since
`obj2 = (0.9502 - test_acc)/0.9502`, the identity `obj1 + obj2 ≈ 1` says

> `forget_acc ≈ test_acc / 0.9502`

— accuracy on the forget set tracks accuracy on the *unseen test set* almost
exactly. **Nothing in the operator library forgets `D_f` selectively.** Every
strategy that destroys the model's fit to `D_f` destroys its general
classification ability by the same amount, and every strategy that preserves
utility also preserves the memorisation.

This explains all three otherwise-puzzling observations at once:

* **Zero balanced candidates.** The filter needs `obj1 + obj2 < 0.8`. The lowest
  sum observed in 120 evaluations is 0.955. The target region is not merely
  unvisited — it is not reachable along this line.
* **Single Pareto front from generation 1.** A monotone one-dimensional
  trade-off curve has *every* point mutually non-dominated by construction.
  Rank cannot discriminate because there is genuinely nothing to discriminate,
  and a bigger population will not change that.
* **`obj3` is not independent either** — `corr(obj1, obj3) = 0.83`. MIA leakage
  falls simply because the model is being destroyed, not because the forget set
  is being made to look like a non-member.

**This is a property of the problem, not a defect in the search.** NSGA-II did
exactly what it should: it traced the available trade-off curve from end to end,
found both extremes, and spread its population along it.

Why the setup produces this: `D_f` is a random 10% *instance-level* split of
CIFAR-10, statistically identical to `D_r`, and the model fits both to ~0.001
loss. There is no feature, and no set of weights, that supports `D_f` and not
`D_r` — so no layer-scoped perturbation can separate them.

The most selective strategies found (lowest `obj1 + obj2`) deviate from the line
by only about 4.5%:

| `obj1+obj2` | obj1 | obj2 | Operators |
|---|---|---|---|
| 0.9550 | 0.2109 | 0.7441 | GA \| L1_SHRINK \| EWC_PB |
| 0.9552 | 0.4238 | 0.5313 | RL_FORGET \| L1_SHRINK \| SALUN \| NEGGRAD_PLUS \| RL_FORGET \| L1_SHRINK |
| 0.9556 | 0.0625 | 0.8931 | WNOISE \| BS \| SALUN |

## 8. Runtime

Mean **8.17 s**, min 2.63 s, max 16.60 s per individual — a 6× spread. The
slowest strategies are consistently the ones combining many actions with `FT`
and `WFISHER`:

| Runtime | `n_actions` | Operators |
|---|---|---|
| 16.60 s | 8 | FT \| WFISHER \| RL_FORGET \| FT \| NEGGRAD_PLUS \| EWC_PB \| … |
| 16.29 s | 10 | NEGGRAD_PLUS \| L1_SHRINK \| FT \| WNOISE \| FT \| WFISHER \| … |
| 16.20 s | 8 | NEGGRAD_PLUS \| WFISHER \| NEGGRAD_PLUS \| EWC_PB \| … |

Projection for a 20 × 30 run (620 evaluations before caching):
**≈ 84 min at the mean, ≈ 172 min worst case.** With the pilot's 16.7% cache
rate, expect roughly 70–145 min. Compute is not the binding constraint.

## 9. Outputs

```
results/nsga2/pilot/pareto_front.csv          20 rows, decoded strategies
results/nsga2/pilot/evaluation_history.csv    120 rows, every individual
results/nsga2/pilot/generations.csv           6 rows, per-generation fronts
results/nsga2/pilot/final_population.csv      20 survivors with rank
results/nsga2/pilot/pilot_summary.json        config, counts, all five analyses
```

## 10. Recommendation for the next scaling step

**Do not scale to 20 × 30 yet.** The pilot shows that a longer run would trace
the same degenerate line more finely, at 6× the cost, and still return zero
balanced candidates. The blocker is the objective geometry, not the budget.

Three things to settle first, in order:

1. **Establish whether selective forgetting is achievable at all in this setup.**
   Run the retrained-from-scratch reference (train without `D_f`) and measure its
   `forget_acc`. If the gold standard also sits near `test_acc`, then
   `obj1 + obj2 ≈ 1` is the correct behaviour for a random instance-level split
   and the objectives need redefining — `obj1` should measure the *gap to the
   retrained model*, not raw forget accuracy. This is the single most important
   experiment and it is cheap relative to a full search.
2. **Raise `batch_cap`.** At 8 batches, `FT` and `NEGGRAD_PLUS` cannot repair
   collateral damage — they are gradient-starved *and* truncated. Selective
   forgetting, if it exists, most likely needs a forget action followed by a
   *real* retain repair. Measure the cost first: `batch_cap` is the dominant
   runtime lever.
3. **Only then decide the population size.** If the front becomes genuinely
   two-dimensional after (1) and (2), rank will start discriminating and 20 × 30
   is reasonable. If it stays one-dimensional, a large NSGA-II run is the wrong
   instrument regardless of size.

A correction to my own Phase 7 smoke-test note: I recorded there that the
single-front collapse was an artefact of the 8-individual population and that 20
should fix it. The pilot disproves that. The collapse is caused by the degenerate
objective geometry, and population size was never the relevant variable.

---

**Status:** Pilot complete, all checks passed. Full NSGA-II experiment **not**
started.
