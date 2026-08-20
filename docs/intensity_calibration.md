# Operator intensity calibration (Phase 6b)

## 1. Why calibration was needed

Phase 6 got the SEC working, and immediately showed a problem: **GA at LOW
intensity changed `forget_acc` by exactly nothing** (1.0000 → 1.0000). The
provisional levels in `configs/operators/lookup.yaml` had been written from the
learning-rate *range* the AMUN paper reports (`[1e-6, 1e-1]`) and never measured
against anything.

If most levels behave like the identity chromosome, then most of the search
space produces identical objective vectors, NSGA-II has no gradient to follow,
and the Pareto front is an artefact of the few settings that happen to do
something. Calibrating first is cheaper than discovering this after a
population run.

## 2. Current provisional values (before)

| Level | GA | FT | RL | WNOISE |
|---|---|---|---|---|
| 1 | lr 1e-5, ep 1 | lr 1e-4, ep 1 | lr 1e-4, ep 1 | σ 0.0005 |
| 2 | lr 1e-4, ep 1 | lr 1e-3, ep 1 | lr 1e-3, ep 1 | σ 0.001 |
| 3 | lr 1e-4, ep 2 | lr 1e-3, ep 2 | lr 1e-3, ep 2 | σ 0.005 |
| 4 | lr 1e-3, ep 2 | lr 1e-2, ep 2 | lr 1e-2, ep 2 | σ 0.01 |
| 5 | lr 1e-2, ep 3 | lr 1e-2, ep 3 | lr 1e-2, ep 3 | σ 0.02 |

## 3. Sweep setup

Everything ran through the real SEC, so the numbers are the ones the search
will see.

| | |
|---|---|
| Model | ResNet-18, `results/checkpoints/cifar10_resnet18_seed42_best.pt` |
| Data | CIFAR-10, forget split seed 1 / 10% |
| Subsets | \|D_f\| 512, \|D_r\| 1024, \|D_T\| 1024, 512 MIA non-members |
| `batch_cap` | 8 |
| Layer group | `layer4` (primary), `fc` (confirmation) |
| Seed | 42, deterministic, `num_workers = 0` |
| Baseline | `forget_acc` 1.0000, `test_acc` 0.9502 |

Chromosomes activated exactly one operator on one layer group; all other groups
frozen. Hyperparameters were injected via a calibration-only
`SEC.evaluate(..., override_hparams=...)` so the ladder could be probed beyond
its current values without editing the config mid-sweep.

**96 SEC calls** across five passes: `current` (the existing ladder), `probe`
(a wider grid), `strong` (extreme values), `fine` (across the discovered cliff),
`epochs` (steps rather than learning rate), `confirm` (`fc`).

## 4. Observed behaviour per operator

### The finding that explains most of the rest

**The original model has ≈ zero loss on both `D_f` (0.0009) and `D_r` (0.0010).**
Cross-entropy gradients are therefore ≈ 0, so **every loss-based operator is
gradient-starved on an untouched model**. GA and FT barely move the weights
until the learning rate is raised into a regime where a single step is enormous
— at which point they overshoot and destroy the network. There is almost no
middle.

This is not a bug in the operators; it is a property of unlearning a model that
has fully memorised its training set. Two consequences worth carrying into the
dissertation:

* It explains why RL and WNOISE behave well: RL's random labels are *wrong*, so
  its loss is high and its gradient healthy, and WNOISE bypasses gradients
  entirely.
* It gives the **sequencing** in a chromosome real meaning. GA and FT are
  ineffective on a pristine group but should become effective *after* another
  operator has perturbed it. That is a mechanism MED-US can discover and a
  layer-uniform baseline cannot.

### GA — knife-edge

| lr (ep 1) | forget_acc | test_acc | ‖ΔW‖ |
|---|---|---|---|
| 0.1 | 1.0000 | 0.9512 | 0.07 |
| 0.3 | 1.0000 | 0.9521 | 0.24 |
| **0.4** | **0.9941** | **0.9502** | 0.37 |
| **0.5** | **0.2578** | **0.2373** | 1.78 |
| 1.0 | 0.0859 | 0.0781 | 13.3 |

Everything happens between lr 0.4 and 0.5. Raising `epochs` instead does not
help: lr 0.1 × 3 epochs is mild (0.9980 / 0.9463) but lr 0.1 × 5 epochs is total
collapse (0.0000 / 0.0088). GA has essentially two regimes, which is inherent to
descending an **unbounded** negative cross-entropy.

On `fc`, GA does nothing at all at any tested value (‖ΔW‖ ≤ 0.004 at lr 0.3) —
the classifier alone cannot express forgetting.

### FT — same shape, one stage later

Nothing up to lr 1.0 (test_acc 0.9531, marginally *better* than baseline);
lr 1.5 gives 0.7168 / 0.6641; lr 2.0 collapses. Increasing epochs is the gentler
lever: lr 0.3 × 5 gives 1.0000 / 0.9453. FT barely moving `forget_acc` is
**correct behaviour** — it is a utility-preserving operator, not a forgetting
one.

### RL — the workhorse

| lr (ep 1) | forget_acc | test_acc |
|---|---|---|
| 0.01 | 1.0000 | 0.9434 |
| 0.03 | 0.9980 | 0.9365 |
| 0.1 | 0.9902 | 0.9248 |
| 0.3 | 0.9688 | 0.9121 |
| 0.7 | 0.9062 | 0.8770 |
| 1.0 | 0.7676 | 0.7500 |

Strictly monotone in both objectives across two orders of magnitude — exactly
what a five-level ladder wants. RL is the only operator that currently gives
NSGA-II a smooth trade-off to explore.

### WNOISE — smooth then a cliff, and **not transferable**

On `layer4`: σ 0.005 → nothing; 0.01 → 0.9961 / 0.9326; 0.0125 → 0.9277 /
0.8672; 0.015 → 0.6992 / 0.6777; 0.0175 → 0.4727 / 0.4980; **0.02 → 0.3496 /
0.3535**; ≥ 0.05 → chance (0.0996).

On `fc`: **σ 0.5 still leaves test_acc at 0.8848.** That is 30× the top of the
`layer4` ladder and still barely felt.

## 5. Recommended new mapping (applied)

Provenance label: **"MED-US calibrated values, source-informed but empirically
adjusted on the SEC debug subset."** The searched *range* follows AMUN's
reported band; the selected values are ours and were measured.

| Level | GA | FT | RL | WNOISE |
|---|---|---|---|---|
| 1 VERY_LOW | lr 0.3, ep 1 | lr 0.1, ep 1 | lr 0.01, ep 1 | σ 0.005 |
| 2 LOW | lr 0.4, ep 1 | lr 0.3, ep 1 | lr 0.03, ep 1 | σ 0.01 |
| 3 MEDIUM | lr 0.1, ep 3 | lr 0.3, ep 5 | lr 0.1, ep 1 | σ 0.0125 |
| 4 HIGH | lr 0.5, ep 1 | lr 1.0, ep 5 | lr 0.3, ep 1 | σ 0.015 |
| 5 VERY_HIGH | lr 1.0, ep 1 | lr 1.5, ep 1 | lr 0.7, ep 1 | σ 0.0175 |

Levels are ordered by measured `test_acc` degradation, which is monotone for
every operator. `forget_acc` is monotone for RL and WNOISE; for GA it jumps
discontinuously between levels 3 and 4, which the sweep shows is unavoidable.

GA levels 4–5 are deliberately destructive. They are kept because a
multi-objective search needs its Pareto endpoints: a solution with `obj1` near 0
and `obj2` near 1 is a legitimate corner of the front, and NSGA-II needs to see
it to know the shape of the trade-off.

## 6. Unsafe values (measured, excluded)

| Operator | Unsafe | Observed |
|---|---|---|
| WNOISE | σ ≥ 0.02 on `layer4` | collapse to 0.35, then 0.0996 (chance) |
| GA | lr 0.1, epochs ≥ 5 | forget_acc 0.0000, test_acc 0.0088 |
| GA | lr ≥ 0.6 | test_acc < 0.05 |
| FT | lr ≥ 2.0 | test_acc < 0.20 |

**No NaN or exception occurred in any of the 96 calls.** Collapse here means the
model degrades to chance, not that it diverges — the SEC's `diverged` path was
never triggered, so every point produced a valid, rankable objective vector.

## 7. What Phase 7 should use

Use the calibrated ladder now in `configs/operators/lookup.yaml`, **with
`batch_cap: 8`**.

Two validity conditions and one open decision:

1. **`batch_cap` is part of the calibration.** It truncates every operator epoch,
   so it partly substitutes for the `epochs` field. Changing it invalidates the
   ladder — recalibrate.
2. **The ladder is calibrated on `layer4`.** GA/FT/RL transfer poorly to `fc`
   (which is simply too small to express forgetting) but at least fail safely.
3. **WNOISE.** ~~Absolute σ cannot be shared across layer groups.~~
   **Resolved in Phase 6c** — see below. The operator is now relative and has
   been recalibrated.

---

# Phase 6c — relative WNOISE

## Why the change

Phase 6b's absolute WNOISE could not work as a layer-wise gene. Weight scales
differ by more than an order of magnitude across groups, so the same σ meant
something completely different in each position:

| | absolute σ that first bites | absolute σ that destroys |
|---|---|---|
| `layer4` | 0.010 | 0.020 |
| `fc` | > 0.5 (never observed) | not reached at 0.5 |

A ladder tuned for `layer4` was inert on `fc`; one tuned for `fc` would have
destroyed `layer4` many times over. The `s` gene therefore had no consistent
meaning across gene positions — the one property a layer-wise encoding needs.

## New semantics

```
theta  <-  theta + eps * sigma * std(theta)        eps ~ N(0, 1)
```

`std` is computed **per parameter tensor** with `unbiased=False` (so a
single-element tensor yields 0 rather than `nan`). Tensors with zero or
non-finite std are skipped and counted in the result: a constant tensor has no
scale to be relative to, so scaling by it would be a silent no-op, and scaling
by `nan` would poison the model. σ is now dimensionless — "perturb every weight
by σ standard deviations of its own tensor".

Provenance: **MED-US relative WeightNoise, empirically calibrated. Not copied
from any paper** — no external reference implementation exists for this
operator, and none is claimed.

## Sweep

39 SEC calls over σ ∈ {0.01 … 3.0} × {`layer4`, `layer2`, `fc`}, plus 15
verification calls on the final ladder. Same SEC, checkpoint, split, debug
subsets, `batch_cap` 8, seed 42, `num_workers` 0. Zero failures, zero NaN.

Raw: `results/calibration/wnoise_relative_sweep_raw.csv`
Summary: `results/calibration/wnoise_relative_sweep_summary.csv`

## Absolute vs relative — did it work?

**Yes, between the convolutional groups.** `forget_acc` at the point each group
first degrades:

| σ (relative) | `layer4` | `layer2` | `fc` |
|---|---|---|---|
| 0.50 | 1.0000 | 0.9980 | 1.0000 |
| 0.75 | 1.0000 | 0.9512 | 1.0000 |
| 1.00 | 1.0000 | 0.5508 | 1.0000 |
| 1.50 | 0.9727 | 0.1309 | 1.0000 |
| 2.00 | 0.5117 | 0.0996 | 1.0000 |
| 3.00 | 0.1816 | 0.0996 | 1.0000 |

* **`layer4` vs `layer2` mismatch: >30× under absolute σ, ~1.7× under relative σ.**
  `layer2` starts degrading at σ ≈ 0.75 and `layer4` at σ ≈ 1.25. They are now
  on the same ladder, which is exactly what the change was for.
* **`fc` remains inert at every σ up to 3.0** (`forget_acc` 1.0000, `test_acc`
  0.9443). This is *not* a scaling artefact. The trained model is extremely
  confident (loss on `D_f` is 0.0009), so the correct-class logit dominates by a
  margin that survives noise of several times the classifier's own weight
  spread. Perturbing the last linear layer alone cannot induce forgetting.

## Recommended relative ladder (applied)

| Level | σ | `layer4` (f_acc / test) | `layer2` (f_acc / test) | `fc` |
|---|---|---|---|---|
| 1 VERY_LOW | 0.50 | 1.0000 / 0.9512 | 0.9980 / 0.9502 | inert |
| 2 LOW | 0.75 | 1.0000 / 0.9531 | 0.9512 / 0.8936 | inert |
| 3 MEDIUM | 1.00 | 1.0000 / 0.9482 | 0.5508 / 0.5459 | inert |
| 4 HIGH | 1.50 | 0.9727 / 0.9092 | 0.1309 / 0.1533 | inert |
| 5 VERY_HIGH | 2.00 | 0.5117 / 0.5391 | 0.0996 / 0.1123 | inert |

The ladder deliberately **spans the union** of the two convolutional groups'
useful ranges rather than optimising for either: `layer2` is graded at levels
1–3, `layer4` at levels 3–5. That is the right choice because `d_s` is a
**per-group vector** — a chromosome can select level 2 on `layer2` and level 5
on `layer4` in the same strategy. What matters is that the same level means a
comparable *relative* perturbation everywhere, which it now does; a single
ladder that is simultaneously graded for every group is not achievable and not
required.

At level 5, `layer4` reaches `test_acc` 0.5391 — strong but well above chance
(0.10), as specified. `layer2` does saturate at levels 4–5; that is documented
rather than designed away, since compressing the ladder to protect `layer2`
would leave `layer4` untouched at every level.

## Unsafe values

| Setting | Observed |
|---|---|
| σ ≥ 1.25 on `layer2` | ≤ 0.23 test_acc, approaching chance |
| σ ≥ 3.0 on `layer4` | 0.2119 test_acc |

No NaN, no exception, no diverged evaluation in any of the 54 calls.

## Limitation to carry forward

**WNOISE on `fc` is effectively a no-op gene.** A chromosome selecting WNOISE on
the classifier spends evaluation budget for no objective movement. This is a
property of the operator/architecture pair, not a bug, and it is a legitimate
thing for the search to discover — but it means the `s` gene carries less
information in position 5 than elsewhere. Worth stating explicitly in the
dissertation rather than leaving the reader to infer it from a flat Pareto
contribution.

---

# Phase 6d (Wave 1) — Boundary Shrink and L1-Sparse

51 SEC calls, zero failures, zero NaN.
Raw: `results/calibration/wave1_sweep_raw.csv` ·
Summary: `results/calibration/wave1_sweep_summary.csv`

## Boundary Shrink — bites ~40× earlier than GA

BS trains on adversarially-derived *wrong* labels, so its loss is high and its
gradient healthy. Compare with GA, which needs lr 0.4 before anything happens:

| lr (ε = 0.1) | `layer4` f_acc / test | `layer2` f_acc / test |
|---|---|---|
| 0.005 | 1.0000 / 0.9502 | 0.9863 / 0.9150 |
| 0.007 | 1.0000 / 0.9473 | 0.8750 / 0.8301 |
| 0.010 | 0.7812 / 0.7031 | 0.5039 / 0.4336 |
| 0.020 | 0.4688 / 0.4209 | 0.1680 / 0.1514 |
| 0.030 | 0.2559 / 0.2295 | 0.1465 / 0.1211 |

This is the general pattern the project keeps rediscovering: **operators whose
targets are wrong labels (RL, BS) behave well; operators that descend the true
loss (GA, FT) are gradient-starved.**

`fgsm_eps` matters independently — at fixed lr 0.3, ε 0.02 → f_acc 0.7676 while
ε 0.1 → 0.0664 — so the gene carries a live second hyperparameter rather than a
dead one. Levels vary lr with ε pinned at the reference's 0.1, since lr gave the
cleaner monotone response.

**Calibrated ladder:** lr = 0.005 / 0.007 / 0.01 / 0.02 / 0.03, ε = 0.1.
Monotone in both objectives on both groups; level 5 lands at test_acc 0.2295 on
`layer4`, strong but above chance.

## L1-Sparse — the best-behaved smoothing operator so far

| α (lr 0.1) | `layer4` f_acc / test | `layer2` f_acc / test |
|---|---|---|
| 0.001 | 1.0000 / 0.9512 | 1.0000 / 0.9463 |
| 0.002 | 1.0000 / 0.9443 | 1.0000 / 0.9463 |
| 0.003 | 0.9980 / 0.9414 | 1.0000 / 0.9434 |
| 0.005 | 0.9082 / 0.8525 | 0.9941 / 0.9365 |
| 0.007 | 0.5039 / 0.4375 | 0.9746 / 0.9209 |

Strictly monotone on both groups, and gentler on `layer2` than `layer4` — the
opposite ordering to WNOISE, which is useful: the two smoothing operators cover
different sensitivities, so the `s` gene is a real choice rather than a
formality.

**α, not lr, is the lever.** FT's cross-entropy term is gradient-starved on the
original model, but the L1 term's gradient is `α·sign(θ)` — a *constant*
magnitude that does not vanish. That is exactly why L1-Sparse works where plain
FT does not.

**Calibrated ladder:** α = 0.001 / 0.002 / 0.003 / 0.005 / 0.007, lr 0.1.

### Why L1-Sparse "collapses" above α ≈ 0.01

Not graceful over-sparsification — **overshoot**. Each step moves every weight
by exactly `lr · α` regardless of its size. Once that exceeds the weights' own
scale (~0.01 for `fc`), weights are driven past zero and oscillate, and the
group's L1 norm *grows* rather than shrinks. Verified directly in
`test_l1_overshoots_when_alpha_times_lr_exceeds_the_weight_scale`. The ladder's
upper bound is set by this, and it is the reason α is capped at 0.007.

## A correction worth recording

The first draft of the L1-Sparse docstring claimed that restricting the penalty
to the active layer group *prevents frozen groups from being shrunk*. **That is
false.** Since

```
d/d(theta_group) sum_all |theta| = sign(theta_group) = d/d(theta_group) sum_group |theta|
```

and parameters outside the group are frozen anyway, the two scopes give
**bit-identical** updates — confirmed empirically
(`test_l1_scope_does_not_change_the_update`, max abs difference 0.0). What the
restriction actually buys is a *meaningful reported loss* (a whole-model penalty
would add a large constant dominated by frozen groups, making `mean_loss`
useless for comparing levels) and a cheaper norm over 8.4M rather than 11.2M
parameters. The restriction is still right; the justification was wrong.

## Unsafe values

| Setting | Observed |
|---|---|
| BS lr ≥ 0.1 on `layer4` | test_acc 0.12, at chance |
| L1-Sparse α ≥ 0.01 | test_acc 0.11, via overshoot |

---

# Phase 6d (Wave 2) — NegGrad+, SalUn, Wfisher

60 SEC calls, zero failures, zero NaN.
Raw: `results/calibration/wave2_sweep_raw.csv` ·
Summary: `results/calibration/wave2_sweep_summary.csv`

## NegGrad+ — gradient-starved, as predicted, and locally unstable

The Wave-2 proposal predicted NegGrad+ would inherit GA and FT's gradient
starvation, since *both* terms of `α·CE(retain) − (1−α)·CE(forget)` are ≈0 on a
pristine model. It did. `lr` alone does nothing until it doesn't:

| α, lr (layer4) | f_acc / test |
|---|---|
| 0.5, 0.3 | 1.0000 / 0.9502 |
| 0.5, 0.5 | 1.0000 / 0.9482 |
| 0.5, 1.0 | 0.2285 / 0.2334 |

`α` turned out to be the usable lever at fixed `lr = 1.0` — but the response is
**locally non-monotone**: α 0.85 → f_acc 0.8535, α 0.8 → 0.9707, α 0.7 → 0.5645.
The ladder is therefore built only from points that are monotone *in sequence*;
the operator is genuinely unstable in between and that is reported rather than
smoothed over.

**Calibrated ladder:** (α 0.5, lr 0.3), (0.5, 0.5), (0.9, 1.0), (0.7, 1.0),
(0.5, 1.0) → f_acc 1.0000 / 1.0000 / 0.8750 / 0.5645 / 0.2285.

**⚠️ NegGrad+ is completely inert on `layer2`** — all five levels give
`forget_acc` 1.0000 and `test_acc` ≈ 0.949, with ‖ΔW‖ ≤ 0.35. The ladder is
`layer4`-specific. This is the same pattern as WNOISE-on-`fc`: an operator whose
`d_g` gene carries no information in some gene positions.

## Wfisher — the best-behaved operator in the whole library

| α | `layer4` f_acc / test | `layer2` f_acc / test |
|---|---|---|
| 10 | 1.0000 / 0.9512 | 0.9961 / 0.9453 |
| 30 | 0.9512 / 0.8926 | 0.9004 / 0.8584 |
| 50 | 0.7676 / 0.7246 | 0.5234 / 0.5332 |
| 70 | 0.5137 / 0.4932 | 0.3047 / 0.3125 |
| 85 | 0.4180 / 0.3906 | 0.2363 / 0.2471 |

Strictly monotone in both objectives **on both groups**, spanning test accuracy
0.95 → 0.39, with no cliff. Level 5 stays well above chance. It also costs only
two batched passes plus the recursion — no fine-tuning loop.

**Calibrated ladder:** α = 10 / 30 / 50 / 70 / 85.

## SalUn — works, and behaves *inversely* by design

SalUn was swept paired with RL[HIGH] on the same group, because alone it is a
no-op (it restores the non-salient part of a preceding gradient update).

| mask_ratio (kept) | `layer4` f_acc / test | `layer2` f_acc / test |
|---|---|---|
| 0.9 | 0.9688 / 0.9189 | 0.3887 / 0.3984 |
| 0.7 | 0.9707 / 0.9180 | 0.3848 / 0.3975 |
| 0.5 | 0.9746 / 0.9170 | 0.3867 / 0.4014 |
| 0.3 | 0.9766 / 0.9189 | 0.4180 / 0.4199 |
| 0.1 | 0.9980 / 0.9365 | 0.5469 / 0.5557 |

Note the direction: **a lower `mask_ratio` reverts more coordinates, so it undoes
more of RL's damage** — forgetting *decreases* and utility *recovers* as the
level rises. SalUn is a damage limiter, not an amplifier. That is exactly what
the reference's `param = param*mask + theta0*(1-mask)` does, and it makes SalUn
the only operator in the library that can *trade forgetting back* for utility —
genuinely useful for a Pareto front, but it means "higher level = stronger
effect" reads as "stronger restriction", not "more forgetting".

The effect on `layer4` is modest (f_acc 0.9688 → 0.9980) because RL[HIGH] does
little damage there; on `layer2`, where RL bites harder, SalUn recovers
`test_acc` from 0.3984 to 0.5557.

**Ladder kept as declared:** mask_ratio = 0.9 / 0.7 / 0.5 / 0.3 / 0.1, monotone
on both groups.

## Unsafe values

| Setting | Observed |
|---|---|
| NegGrad+ α ≤ 0.3 at lr ≥ 0.5 | test_acc ≤ 0.05 |
| Wfisher α ≥ 100 | test_acc 0.34 on `layer4`, then chance |

## Transfer summary across the library

| Operator | `layer4` | `layer2` | `fc` |
|---|---|---|---|
| GA | knife-edge | — | inert |
| RL | graded | graded | — |
| BS | graded | graded | — |
| NegGrad+ | graded | **inert** | — |
| L1-Sparse | graded | graded (gentler) | — |
| SalUn | graded (modest) | graded | — |
| Wfisher | graded | graded | — |
| WNOISE | graded | graded | **inert** |

Two operators carry no information in at least one gene position. That is worth
stating in the dissertation: the `b` gene can switch a group off, but a chromosome
can also waste budget selecting an operator that is inert *for that group*, and a
well-formed Pareto front should show the search learning to avoid it.

---

### Follow-up worth doing later

The whole sweep is single-operator on a pristine group. Because GA and FT are
gradient-starved *on a pristine group*, their behaviour after a preceding
operator has perturbed the weights is unmeasured — and that is precisely the
regime a real chromosome puts them in. A short two-operator sweep (WNOISE or RL
first, then GA) would test whether the intensity ladder still holds in sequence.

---

# Phase 6e recalibration: the atomic operators

The atomicity cleanup (`docs/operator_method_audit.md`) demoted two composite
entries and added three atomic operators. Only operators whose **behaviour
changed** were recalibrated; `GA`, `FT`, `BS`, `NEGGRAD_PLUS`, `SALUN`,
`WFISHER` and `WNOISE` were audited as already atomic and keep their existing
ladders untouched.

| Operator | Action taken | Why |
|---|---|---|
| `RL_FORGET` (g7) | **recalibrated from scratch** | replaces composite `RL`; behaviour changed drastically |
| `L1_SHRINK` (s5) | **calibrated from scratch** | new operator, different units entirely |
| `EWC_PB` (s6) | **calibrated from scratch** | new operator |
| `BS` (g3) | none — ladder kept | audited atomic, implementation unchanged |
| `NEGGRAD_PLUS` (g6) | none — ladder kept | audited atomic, implementation unchanged |
| `GA`, `FT`, `SALUN`, `WFISHER`, `WNOISE` | none — ladders kept | unchanged by the cleanup |

Same setup as every earlier sweep: real SEC, real checkpoint, `batch_cap = 8`,
debug subsets, baseline `forget_acc 1.0000 / test_acc 0.9502`. 79 SEC calls
across four passes, **zero failures and zero NaN**.

Raw evidence: `results/calibration/phase6e_sweep_raw.csv`,
`phase6e-fine_sweep_raw.csv`, `phase6e-pullback_sweep_raw.csv`,
`phase6e-levels_sweep_raw.csv`.

## RL_FORGET — the retain pass was worth an order of magnitude

The single most important measurement in this phase. Composite `RL` and atomic
`RL_FORGET` differ only by the retain pass, on `layer4`:

| lr | `RL` (forget + retain) | `RL_FORGET` (forget only) |
|---|---|---|
| 0.01 | 1.0000 / 0.9434 | 0.6895 / 0.6133 |
| 0.03 | 0.9980 / 0.9365 | 0.0879 / 0.0889 |
| 0.1 | 0.9902 / 0.9248 | 0.0254 / 0.0439 |
| 0.7 | 0.9062 / 0.8770 | 0.1406 / 0.1289 |

The retain pass was repairing collateral damage on every epoch. Without it the
model is destroyed by `lr = 0.03`, so the entire usable range sits **below** that
— roughly 10× tighter than the composite ladder, which is why the old values
could not be inherited.

**Calibrated ladder** (fine grid over `lr ∈ [0.004, 0.02]`):

| Level | lr | `layer4` | `layer2` |
|---|---|---|---|
| 1 VERY_LOW | 0.006 | 0.9941 / 0.9443 | 1.0000 / 0.9414 |
| 2 LOW | 0.008 | 0.8926 / 0.8369 | 0.9980 / 0.9375 |
| 3 MEDIUM | 0.010 | 0.6895 / 0.6133 | 0.9785 / 0.9219 |
| 4 HIGH | 0.012 | 0.4746 / 0.4287 | 0.9336 / 0.8867 |
| 5 VERY_HIGH | 0.015 | 0.2852 / 0.2646 | 0.8496 / 0.8115 |

Strictly monotone in both objectives on both groups. It keeps the property that
made composite RL well-behaved — wrong labels give a high loss, so nothing is
gradient-starved — just at a 10× smaller learning rate.

## L1_SHRINK — monotone, and the overshoot pathology is gone

`L1_SPARSE` levels 4–5 were recorded in Phase 6d as "collapse". They were
**overshoot**: a `−lr·α·sign(θ)` step drives a weight past zero once `lr·α`
exceeds the weight scale, flipping its sign every step. The atomic replacement is
the proximal operator of the same penalty and clamps at zero, so that cannot
happen (`test_l1_shrink_never_flips_a_sign`).

`strength` is the threshold as a multiple of each tensor's own std — relative for
the same cross-group reason `WNOISE` was made relative in Phase 6c.

**Calibrated ladder:**

| Level | strength | `layer4` | `layer2` |
|---|---|---|---|
| 1 VERY_LOW | 0.3 | 1.0000 / 0.9453 | 0.9336 / 0.8740 |
| 2 LOW | 0.5 | 0.9941 / 0.9277 | 0.5918 / 0.5752 |
| 3 MEDIUM | 0.7 | 0.9375 / 0.8828 | 0.2891 / 0.3184 |
| 4 HIGH | 0.9 | 0.7441 / 0.6992 | 0.2109 / 0.2422 |
| 5 VERY_HIGH | 1.1 | 0.4082 / 0.3838 | 0.2031 / 0.2285 |

Monotone on both groups, no cliff, no NaN, and monotone all the way out to
`strength = 2.0` in the probe. **`layer2` is markedly more sensitive** and is
effectively saturated from level 3 — the same asymmetry `WNOISE` shows, and the
ladder is centred on `layer4` as the other ladders are. Relative scaling narrows
the gap but does not remove it.

## EWC_PB — a graded damage limiter

Swept **paired** with `RL_FORGET[HIGH]` as the damage source; unpaired it is a
no-op by construction (no anchor to pull towards), exactly like `SALUN`.

**Direction warning.** Like `SALUN` and unlike every gradient operator, rising
intensity means a stronger pull-back, so `forget_acc` goes **up** and utility
**recovers**. Level 5 is "strongest protection", not "most forgetting".

**Calibrated ladder** (`RL_FORGET[HIGH]` alone gives 0.4746 / 0.4287 on `layer4`
and 0.9375 / 0.8877 on `layer2`):

| Level | λ | `layer4` | `layer2` |
|---|---|---|---|
| 1 VERY_LOW | 0.1 | 0.5625 / 0.5000 | 0.9473 / 0.9023 |
| 2 LOW | 0.2 | 0.6504 / 0.5840 | 0.9688 / 0.9189 |
| 3 MEDIUM | 0.3 | 0.7598 / 0.6914 | 0.9785 / 0.9287 |
| 4 HIGH | 0.4 | 0.8809 / 0.8096 | 0.9863 / 0.9346 |
| 5 VERY_HIGH | 0.6 | 0.9980 / 0.9385 | 0.9980 / 0.9385 |

Strictly monotone on both groups. The ladder stops at 0.6 because `λ ≥ 0.8`
**saturates** — the pull-back is complete (`forget_acc` back to 1.0000 on
`layer4`) and further λ buys nothing, so extending to 1.0 would waste two levels.

## Unsafe values added in Phase 6e

| Setting | Observed |
|---|---|
| `RL_FORGET` lr ≥ 0.03 | `layer4` at chance (test_acc 0.09) |
| `L1_SHRINK` strength ≥ 1.5 | `layer4` at chance (test_acc 0.10) |
| `EWC_PB` λ ≥ 0.8 | saturated; no further effect |

## Updated transfer summary

| Operator | `layer4` | `layer2` | `fc` |
|---|---|---|---|
| `GA` | knife-edge | — | inert |
| `FT` | knife-edge | — | — |
| `BS` | graded | graded | — |
| `NEGGRAD_PLUS` | graded | **inert** | — |
| `RL_FORGET` | graded | graded (gentler) | — |
| `SALUN` | graded (modest) | graded | — |
| `WFISHER` | graded | graded | — |
| `WNOISE` | graded | graded | **inert** |
| `L1_SHRINK` | graded | graded (saturates by L3) | — |
| `EWC_PB` | graded | graded (compressed) | — |

Best-behaved operators in the library, by monotonicity across both groups:
`WFISHER`, `RL_FORGET`, `EWC_PB`, `L1_SHRINK`. `NEGGRAD_PLUS` remains the least
stable (locally non-monotone in α, inert on `layer2`) and `GA`/`FT` remain
knife-edged; all three are gradient-starved on a pristine model, and that is
reported rather than smoothed over.
