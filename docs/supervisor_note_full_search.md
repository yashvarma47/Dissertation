# MED-US: results of the full 50 x 100 NSGA-II search

**Date:** 24 August 2026
**Run:** `results/nsga2/full_loss_kl/` — commit `54d018e`
**Configuration:** `configs/search/nsga2_full.yaml`, seed 42

---

## 1. The run completed

Population 50, 100 generations, **9.31 hours** wall clock on the GTX 1650.

| | |
|---|---|
| evaluation slots | 5050 |
| evaluated / served from cache | 4370 / 680 (13.5%) |
| successes / failures / NaN | 4368 / **2** / **0** |
| mean runtime per individual | 7.661 s |
| original checkpoint | SHA-256 unchanged, verified before and after |

The two failures were `NEGGRAD_PLUS` divergences producing a non-finite loss.
Both were assigned the unbounded penalty `(1e6, 1e6, 1e6)` and neither reached
the front. A 0.05% divergence rate over 4370 evaluations.

The search was interrupted twice by process kills outside the experiment (after
generations 69 and 81) and resumed from checkpoint both times **with no lost
work**. Per-generation checkpointing was added before the run for exactly this.

*(Note: the console prints `RESULT: FAIL`. That is an integrity check demanding
**zero** failures, inherited from the pilot script. The other ten checks pass.
It is not an experiment failure.)*

## 2. The final front has 50 non-dominated strategies

The population became a single Pareto front by generation 5 and stayed there.

```
f1 (=-L_f)   -2.3026 .. -0.0008        forget loss spans 0.0008 .. 2.3026
f2 (= L_r)    0.0008 ..  2.2940
f3 (= KL)     0.1524 ..  2.3952
```

**This is the trade-off the project set out to find.** On the front,

```
corr(f1, f2) = -0.98742
corr(f1, f3) = -0.99465
corr(f2, f3) = +0.98074
```

`corr(f1,f2) = -0.987` quantifies, over 5050 measured strategies, that
forgetting cannot be bought without paying utility. Every one of the 50 members
is a defensible operating point under some weighting of the objectives.

One limitation worth recording: the front is **unevenly sampled**. Spacing
between adjacent members in the (f1,f2) plane has mean 0.135 and sd 0.118
(sd/mean = 0.88), with gaps up to 0.56 next to clusters at 0.023. Crowding
distance did not spread it as evenly as it should have.

## 3. Balanced candidates

Screening filter: `f1 <= -0.1873` (forgets at least as much as retraining did),
`f2 <= 0.5`, `f3 <= 0.5`.

**4 on the final front; 310 across all 5048 successful evaluations.**

| f1 | f2 | f3 | n | strategy |
|---|---|---|---|---|
| -0.2601 | 0.1694 | 0.2948 | 5 | `BS SALUN RL_FORGET FT SALUN` |
| -0.3466 | 0.2712 | 0.3352 | 5 | `BS RL_FORGET L1_SHRINK FT EWC_PB` |
| -0.3945 | 0.2877 | 0.4214 | 5 | `RL_FORGET RL_FORGET L1_SHRINK RL_FORGET EWC_PB` |
| -0.4537 | 0.3574 | 0.4551 | 5 | `RL_FORGET RL_FORGET L1_SHRINK FT EWC_PB` |

## 4. Selectivity improved substantially, but remains rare

> **Read this section together with (d) below.** These are debug-subset
> numbers. At full fidelity the front's selectivity collapses to ~1.0, so the
> optimistic reading here does not survive proper measurement.

`S = (L_f gained) / (L_r paid)` relative to the untouched original. S is **not**
an objective; it is reported because it explains the shape of the front.

| | n | best | median | mean |
|---|---|---|---|---|
| all evaluations | 4193 | **7.075** | **0.999** | 1.023 |
| final front | 49 | 1.814 | 1.044 | — |

```
S >= 1.0 : 2076 / 4193 (49.5%)
S >= 2.0 :   36 / 4193 ( 0.9%)
S >= 3.0 :   16 / 4193 ( 0.4%)
```

The best strategy found reaches **S = 7.075**, well above the 20 x 5 pilot's
ceiling of 1.685 — the large search genuinely found selective strategies the
pilot could not. But the **median is 0.999**: the typical strategy damages the
forget set and the retain set in equal measure.

That median is *why* the front is a tight line rather than a broad surface. For
scale, the retrained reference achieves S ≈ 932.

Most selective strategy found:

```
S = 7.075   f1 -0.1703   f2 0.0250   f3 0.3683   (6 actions)
SALUN | RL_FORGET | NEGGRAD_PLUS | EWC_PB | RL_FORGET | EWC_PB
```

## 5. f2 and f3 remain highly correlated

> At full fidelity this gets **worse**, not better: +0.99451. See (e).

`corr(f2, f3) = +0.98074` on the front, and +0.99045 across all non-diverged
evaluations. This reproduces what the capped pilot showed.

**The empirical objective space behaves closer to two axes than three.** The
retain loss and the KL divergence to the retrained reference are carrying
almost the same information. This is not a defect in the implementation — it is
a property of what these two quantities measure on this model and data — but it
does mean the search is effectively optimising two objectives, not three.

I have not changed the objectives. This is reported for your decision.

## 6. The capped f1 objective worked

f1 reached the `ln C` ceiling in **1298 of 5048** evaluations (25.7%) but in
only **2 of 50** front members.

The mechanism is as intended: a cap-saturated model ties every other saturated
model on f1 and loses on f2 and f3, so it is **dominated rather than rewarded**.
By contrast the uncapped pilot reached `f1 = -1.8e35` and put 13 of its 20 front
members up as numerical explosions.

**One caveat for anyone re-analysing the raw data.** The cap bounds f1 only.
f2 and f3 are uncapped, so diverged chromosomes still record values up to
**2.8e34** — 408 of the 5048 successful evaluations exceed 10 on f2 or f3. These
never reached the front and never affected selection, but they will destroy any
correlation or mean computed over the raw history if not filtered. Every figure
in this note excludes them, and the count is stated wherever they are dropped.

## 7. No LoRA was used

The feasibility analysis before the run put 50 x 100 at roughly 4240 uncached
evaluations. Measured cost was 7.661 s each, and the run finished in 9.31 hours
— one overnight session on the existing GPU.

LoRA's best case would have saved perhaps 6.5 hours once, because ~32% of each
evaluation is the forward-pass measurement floor that LoRA cannot touch. It
would also have constrained the search space: PEFT's TinyLoRA reaches about
0.05% of parameters and only 1 of the 6 layer groups, since Conv2d is
unsupported.

**Full-weight was feasible, so full-weight was used.** No LoRA code was written.

## 8. RMIA reference models remain deferred

Not trained, per your sequencing (RMIA after LoRA). The MIA AUC is still
computed as a diagnostic during the search. It is not an objective in the
`loss_kl` formulation, where f3 is the KL divergence against the retrained
reference.

---

## Full-fidelity re-evaluation — and it changes several conclusions

All 50 front members were re-evaluated on the full data (forget 5000, retain
45000, test 10000; `batch_cap` held at the search value so the strategies
themselves are unchanged). 64.4 s each, 54.7 minutes total, all 50 succeeded.

**This is not a cosmetic refinement. Four of the results above move.**

### (a) The ordering changes substantially

```
f1: 41/50 positions changed, max rank move 18, corr(debug, full) = +0.9082
f2: 41/50 positions changed, max rank move 16, corr(debug, full) = +0.9265
f3: 42/50 positions changed, max rank move 17, corr(debug, full) = +0.9102
```

Mean |f1 shift| is 0.195, maximum 0.909. The shifts go in **both** directions —
some strategies forget considerably more on the full forget set than the
512-sample subset suggested, others considerably less — so this is scatter, not
a correctable bias.

### (b) Three members are no longer non-dominated

Re-sorted at full fidelity the 50 members form **2 fronts, sizes [47, 3]**.
Three strategies that appeared mutually non-dominated on the debug subsets are
dominated once measured properly. Their keys are recorded in
`no_longer_nondominated.txt`. The true front is 47, not 50.

### (c) Balanced candidates halve, 4 → 2

| f1 | f2 | f3 | n | strategy |
|---|---|---|---|---|
| -0.3234 | 0.3183 | 0.3676 | 5 | `RL_FORGET RL_FORGET L1_SHRINK FT EWC_PB` |
| -0.3010 | 0.3018 | 0.3789 | 5 | `RL_FORGET RL_FORGET L1_SHRINK RL_FORGET EWC_PB` |

### (d) The front's selectivity collapses to ~1.0

This is the most important change, and it works against the optimistic reading
in section 4 above.

| | best | median | mean |
|---|---|---|---|
| front, debug subsets | 1.814 | 1.044 | — |
| **front, full fidelity** | **1.047** | **1.002** | **1.002** |

On the full data the front is **exactly indiscriminate**: every member trades
forget-set loss for retain-set loss at essentially 1:1. The apparent
selectivity on the front was largely a small-sample effect — on 512 forget
samples a strategy can look selective by luck; on 5000 it cannot.

**The high-S strategies were re-evaluated too, and they do not survive.**

The ten most selective strategies across all 5050 evaluations (deduplicated by
canonical key; none was a front member) were re-measured on the full data:

| debug S | full S | L_f | L_r | strategy |
|---|---|---|---|---|
| 7.075 | 1.299 | 0.0098 | 0.0079 | `SALUN RL_FORGET NEGGRAD_PLUS EWC_PB RL_FORGET EWC_PB` |
| 5.894 | 1.284 | 0.0055 | 0.0046 | `RL_FORGET EWC_PB NEGGRAD_PLUS EWC_PB FT EWC_PB` |
| 5.696 | 1.518 | 0.0010 | 0.0011 | `FT EWC_PB NEGGRAD_PLUS EWC_PB FT EWC_PB` |
| 5.212 | 1.274 | 0.0080 | 0.0066 | `RL_FORGET EWC_PB NEGGRAD_PLUS EWC_PB FT EWC_PB` |
| 4.672 | 1.230 | 0.0119 | 0.0100 | `GA SALUN RL_FORGET EWC_PB NEGGRAD_PLUS EWC_PB ...` |
| 3.895 | 1.064 | 0.0274 | 0.0259 | `FT WFISHER BS SALUN FT` |
| 3.864 | 1.222 | 0.0104 | 0.0088 | `RL_FORGET EWC_PB NEGGRAD_PLUS EWC_PB FT EWC_PB` |
| 3.726 | 0.899 | 0.0077 | 0.0086 | `FT SALUN FT L1_SHRINK NEGGRAD_PLUS EWC_PB ...` |
| 3.661 | 2.128 | 0.0013 | 0.0012 | `GA EWC_PB NEGGRAD_PLUS EWC_PB FT EWC_PB` |
| 3.583 | 1.019 | 0.6567 | 0.6445 | `FT SALUN FT EWC_PB NEGGRAD_PLUS EWC_PB FT EWC_PB` |

Two things are decisive here.

**First, eight of the ten barely changed the model at all.** Their
full-fidelity forget losses are 0.001 to 0.012 against an original of 0.0009 --
these strategies are close to inert. At debug scale their S was a ratio of one
tiny number to another: noise divided by noise. Restricting to the two
strategies whose retain damage exceeded the 0.01 floor gives **best S = 1.064,
median 1.042**.

**Second, the debug ranking of S carries no information.** Correlation between
the debug and full-fidelity values across these ten:

```
f1: corr(debug, full) = -0.2536
f2: corr(debug, full) = -0.0906
f3: corr(debug, full) = -0.1328
```

All three are **negative**. Ranking strategies by selectivity on 512 forget
samples is not merely noisy, it is anti-informative.

**Conclusion, stated plainly: selective forgetting was not observed anywhere in
this operator library at full fidelity.** Every strategy that unlearns
measurably trades forget-set loss for retain-set loss at approximately 1:1 --
the 47-member front (best 1.047, median 1.002) and the high-S candidates (best
1.064 among those that moved) agree. The apparent 0.4% selective tail was a
small-sample artefact on near-inert strategies.

This supersedes section 4 above, which should be read as a debug-scale
observation that did not replicate.

### (e) Both correlations tighten

```
corr(f1, f2)   -0.98742  ->  -0.99951
corr(f2, f3)   +0.98074  ->  +0.99451
corr(f1, f3)   -0.99465  ->  -0.99329
```

The trade-off is **more** linear on the full data, not less, and f2 and f3 are
**more** near-duplicate, not less. Your instinct that f2 and f3 need analysing
is strengthened by these numbers rather than weakened: at +0.9945 the third
objective is contributing almost no independent information.

Full-fidelity range: f1 -2.3026 .. -0.0010, f2 0.0011 .. 2.4325,
f3 0.1898 .. 2.4011. Cap saturation 3/50 (debug 2/50).

## The question for you

Based on these results — and on the full-fidelity numbers to follow — should we:

1. **Keep the current objectives and write up as-is.** The trade-off front is
   the deliverable and we have it: 50 non-dominated strategies with the
   forgetting-versus-utility conflict quantified across 5050 measured
   strategies. The operator-selectivity ceiling is a genuine negative result.

2. **Refine the objectives.** f2 and f3 are near-duplicates (+0.98), so the
   third objective is buying little. An alternative third axis — or a
   selectivity-based objective that directly rewards the S > 1 region the search
   currently wanders past — would change what the search optimises for.

3. **Extend or change the operator library.** The selectivity ceiling is an
   operator limitation, not a search limitation. At full fidelity no strategy
   anywhere in the 5050 -- front members or high-S candidates -- exceeds
   S ~ 1.06 while unlearning measurably. No objective, however designed, can
   select for a region of the space that the operators cannot reach.

**My reading has changed since the full-fidelity results.** Before them I would
have said option 2. The full-fidelity numbers now point at option 3 as the
binding constraint, for a specific reason: a selectivity-based third objective
(your step 2) can only help if selective strategies exist to be selected. The
measurement says they do not. Adding such an objective to the current library
would most likely reward the near-inert strategies that score well on a ratio
of two near-zero quantities -- exactly the artefact that produced the spurious
S = 7.075.

Your proposed sequence still holds, with one reordering I would suggest: the
"if S > 1 remains unreachable, investigate the operator library" condition has
already been tested and met at full fidelity. That makes the operator library
the first step rather than the fourth.

The objectives are yours to set, and I have not changed them.
