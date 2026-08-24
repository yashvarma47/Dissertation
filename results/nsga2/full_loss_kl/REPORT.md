# MED-US full NSGA-II search: 50 x 100, capped loss/KL objectives

Run date 2026-08-23/24. Seed 42. `configs/search/nsga2_full.yaml`.

This is the main search of the project. It supersedes the three pilots
(`smoke`, `pilot`, `pilot_gap`, `pilot_loss_kl`), which were each run to settle
one design question and are kept for provenance rather than for their numbers.

**All values here come from the DEBUG evaluation subsets** (forget 512, retain
1024, test 1024, MIA non-members 512, `batch_cap 8`). They are internally
consistent and directly comparable with every pilot, but they are not
full-fidelity figures. A full-fidelity re-evaluation of the 50 front members is
a separate step; those are the numbers that belong in a results table.

## Objectives

All minimised, all unbounded except f1's ceiling.

    f1 = -min(L_f, ln C)             maximise forget-set loss, capped at ln(10)
    f2 =  L_r                        minimise retain-set loss
    f3 =  KL(P_r(D_f) || P(D_f))     match the retrained reference on D_f

`ln C = 2.302585092994046` is the cross-entropy of a uniform predictor over 10
classes. Below it a model is uncertain; above it it is confidently *wrong*,
which is a different behaviour from forgetting. Test loss is reported but not
optimised. MIA is an evaluation metric, not an objective.

Reference model for f3: `cifar10_resnet18_seed42_retain_dr_best.pt`, trained on
D_r only. Measured `reference_forget_acc = 0.9492`.

## Result summary

| quantity | value |
|---|---|
| evaluation slots | 5050 |
| evaluated / cached | 4370 / 680 (13.5% hit rate) |
| successes / failures / NaN | 4368 / 2 / 0 |
| runtime per individual | mean 7.661 s (min 2.865, max 19.939) |
| wall clock | 558.4 min = **9.31 h** |
| Pareto front / fronts | **50 / 1** |
| original checkpoint SHA-256 | unchanged (`67dde605...96f53968`) |

Both failures were `NEGGRAD_PLUS` divergences (non-finite loss), correctly
assigned the unbounded penalty `(1e6, 1e6, 1e6)`. The run prints
`RESULT: FAIL` **only** because integrity check 1 requires zero failures; the
other ten checks pass. A 0.05% divergence rate is not an experiment failure.

The run was interrupted twice by external process kills (after generations 69
and 81) and resumed from checkpoint both times with **zero lost work**. The
elapsed clock carried across resumes, so the 9.31 h above is the true total.

## The Pareto front

50 mutually non-dominated strategies. The population collapsed to a single
front by generation 5 and stayed there.

    f1 (=-L_f)   -2.3026 .. -0.0008      forget loss 0.0008 .. 2.3026
    f2 (= L_r)    0.0008 ..  2.2940
    f3 (= KL)     0.1524 ..  2.3952

Correlations on the front:

    corr(f1, f2) = -0.98742
    corr(f1, f3) = -0.99465
    corr(f2, f3) = +0.98074

`corr(f1,f2) = -0.987` **is the trade-off**: forgetting cannot be bought without
paying utility, now quantified over 5050 measured strategies. A single front of
50 means every member is a defensible operating point under some weighting.

Front spacing in the (f1,f2) plane is uneven: mean 0.1346, sd 0.1182
(sd/mean 0.88), gaps up to 0.5600 beside clusters at 0.0228. Crowding distance
did not spread the front as evenly as it should have.

## Balanced candidates

Screening filter `f1 <= -0.1873` (forgets at least as much as retraining did),
`f2 <= 0.5`, `f3 <= 0.5`. **4 on the front**, 310 across all 5048 successful
evaluations.

| f1 | f2 | f3 | n | strategy |
|---|---|---|---|---|
| -0.2601 | 0.1694 | 0.2948 | 5 | `BS SALUN RL_FORGET FT SALUN` |
| -0.3466 | 0.2712 | 0.3352 | 5 | `BS RL_FORGET L1_SHRINK FT EWC_PB` |
| -0.3945 | 0.2877 | 0.4214 | 5 | `RL_FORGET RL_FORGET L1_SHRINK RL_FORGET EWC_PB` |
| -0.4537 | 0.3574 | 0.4551 | 5 | `RL_FORGET RL_FORGET L1_SHRINK FT EWC_PB` |

## Cap saturation

f1 reached the `ln C` ceiling in **1298 of 5048** successful evaluations
(25.7%), but in only **2 of 50** front members. Selection removed them: a
cap-saturated model ties every other saturated model on f1 and loses on f2 and
f3, so it is dominated rather than rewarded. This is exactly the mechanism the
cap was introduced for. The uncapped pilot, by contrast, reached f1 = -1.8e35
and put 13 of 20 exploded models on its front.

## Selectivity (diagnostic, not an objective)

    S = (L_f gained) / (L_r paid)     relative to the untouched original

S is not optimised by the search. It is reported because it explains the shape
of the front.

| set | n | best | median | mean |
|---|---|---|---|---|
| all evaluations | 4193 | **7.075** | 0.999 | 1.023 |
| final front | 49 | 1.814 | 1.044 | - |

    S >= 1.0 : 2076 / 4193 (49.5%)
    S >= 2.0 :   36 / 4193 ( 0.9%)
    S >= 3.0 :   16 / 4193 ( 0.4%)

Median S = 0.999 means the typical strategy damages D_f and D_r in equal
measure, which is *why* the front hugs the diagonal rather than bulging into a
broad surface. Selective strategies do exist and the large search found much
better ones than the 20 x 5 pilot could (best 7.075 vs 1.685), but they are rare
and the objectives do not steer toward them. For scale, the retrained reference
achieves S ~ 932.

Most selective strategy found:

    S = 7.075   f1 -0.1703  f2 0.0250  f3 0.3683   n=6
    SALUN RL_FORGET NEGGRAD_PLUS EWC_PB RL_FORGET EWC_PB

## Operator usage

All ten selectable operators were used; none was never selected.

    gradient   FT 4362, RL_FORGET 3825, NEGGRAD_PLUS 1911, BS 1787, GA 855
    smoothing  L1_SHRINK 4229, EWC_PB 3747, SALUN 2568, WNOISE 1631, WFISHER 664

Frequency in the top vs bottom quartile by selectivity (1048 each):

| operator | top | bottom | lift |
|---|---|---|---|
| RL_FORGET | 785 | 609 | 1.29 |
| EWC_PB | 668 | 547 | 1.22 |
| WNOISE | 396 | 347 | 1.14 |
| FT | 731 | 646 | 1.13 |
| SALUN | 488 | 438 | 1.11 |
| NEGGRAD_PLUS | 376 | 414 | 0.91 |
| BS | 292 | 413 | 0.71 |
| L1_SHRINK | 529 | 749 | 0.71 |
| WFISHER | 89 | 189 | 0.47 |
| GA | 92 | 213 | 0.43 |

`GA` and `WFISHER` are more than twice as frequent among the worst strategies as
the best, consistent with the pilot finding that neither appeared in any
top-quartile strategy. The highest-S strategies repeatedly pair
`NEGGRAD_PLUS` with `EWC_PB`.

## A caveat for anyone computing statistics from evaluation_history.csv

The `ln C` cap bounds **f1 only**. f2 and f3 are uncoupled from it, so a
diverged model can still record astronomically large values: **408 successful
evaluations have f2 or f3 above 10, reaching 2.8e34**.

These are harmless to the search (they are dominated on every axis and none
reached the final front) but they silently dominate any correlation, mean or
variance computed over the raw history. The raw all-evaluations
`corr(f2,f3)` is +1.00000 purely because of them; excluding the 408 gives
+0.99045. **Filter `f2 > 10 or f3 > 10` before computing any aggregate.**

## Files

| file | contents |
|---|---|
| `evaluation_history.csv` | all 5050 evaluation slots, one row each |
| `pareto_front.csv` | the 50 non-dominated strategies |
| `final_population.csv` | generation-100 population |
| `generations.csv` | per-generation history, 100 rows |
| `pilot_summary.json` | config, integrity checks, operator statistics |
| `search_state.pkl` | final resume checkpoint (RNG, cache, records) |
| `search_state.pkl.prev` | previous-generation fallback |
| `search_state.json` | human-readable checkpoint sidecar |

Console logs live one level up in `results/nsga2/`:
`full_loss_kl_console.log` covers generations 0-81 (segments 1 and 2),
`full_loss_kl_resume2.out` covers 82-100 plus the final summary.
`full_loss_kl_console_gen0-69.log` and `..._gen0-81.log` are pre-resume
snapshots taken as insurance; `_gen0-81` is byte-identical to
`full_loss_kl_console.log` and `_gen0-69` is a strict prefix of it.
