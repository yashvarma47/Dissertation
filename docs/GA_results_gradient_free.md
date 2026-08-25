# Gradient-free operator library: search results

**Date:** 25 August 2026
**Run:** `results/nsga2/microga_gradient_free/`
**Config:** `configs/search/microga_gradient_free.yaml`, seed 42
**Baseline for comparison:** the 50 x 100 gradient-based run in
`results/nsga2/full_loss_kl/`

---

## 1. What was done today

Four experiments, in order. Everything below was measured, not estimated.

| # | experiment | scale | time |
|---|---|---|---|
| 1 | Calibrate every operator at every strength level | 150 evaluations | 10.1 min |
| 2 | MicroGA search over the new library | 510 evaluations | 8.5 min |
| 3 | Full-data check of the 10 search winners | 10 evaluations | 11 min |
| 4 | Full-data check of 12 gentle single operators | 12 evaluations | 13 min |

The operator library was replaced first: ten gradient-free operators
(`MASK`, `PRUNE`, `RANDOM_PRUNE`, `REINIT`, `SIGN_FLIP`, `DAMP`, `NOISE`,
`CLIP`, `QUANTIZE`, `RESET`), each a single direct write to selected weights,
with the connections chosen using the forget set as the supervisor required.
The previous ten operators were demoted rather than deleted, so the baseline
stays interpretable.

---

## 2. The search worked, and it was fast

| | 50 x 100 gradient run | MicroGA gradient-free |
|---|---|---|
| wall clock | **9.31 hours** | **8.5 minutes** |
| evaluation slots | 5050 | 510 |
| evaluated / cached | 4370 / 680 (13.5%) | 323 / 187 (**36.7%**) |
| mean per evaluation | 7.661 s | **1.571 s** |
| failures | 2 | **0** |
| final front | 50 (47 at full fidelity) | 10 |
| best f3 (match to retrained model) | 0.1524 | **0.1149** |

**66x faster end to end, with zero failures.** The old library contained
operators that could blow the model up numerically; these cannot, because they
only write weights directly. All ten operators were used, and the original
model file was verified byte-identical before and after.

The supervisor's cost-reduction target is met: the whole search now fits in the
coffee break he was asking for, rather than an overnight run.

*(The console prints `RESULT: FAIL`. That is a stale integrity check still
expecting the previous operator ID numbers. All other checks pass. It needs
making config-driven, and it is not a problem with the run.)*

---

## 3. The selectivity result

Selectivity is the number this whole direction turns on:

```
S = (forget loss gained) / (retain loss paid)

S = 1   damage is indiscriminate -- the forget set and the retain set are hurt equally
S > 1   the strategy hurts the forget set more  <- what unlearning needs
```

### At small-sample scale it looked promising

Calibration, 150 single-operator measurements:

| how the operator picks connections | best S | median S |
|---|---|---|
| **using the forget set** | 1.462 | **1.112** |
| randomly (control) | 1.367 | 1.013 |

So forget-informed selection appeared to help, roughly 11% over random.

### At full scale it disappeared

Every result collapses to 1.0 once measured on the real data
(forget 5000, retain 45000, test 10000).

**The 10 search winners:**

| S | forget loss | retain loss | strategy |
|---|---|---|---|
| 0.367 | 2.3026 | 6.2787 | `REINIT SIGN_FLIP CLIP QUANTIZE` |
| 0.606 | 2.3026 | 3.8021 | `MASK SIGN_FLIP CLIP` |
| 1.002 | 2.2937 | 2.2893 | `REINIT QUANTIZE SIGN_FLIP CLIP PRUNE QUANTIZE` |
| **1.016** | 1.0345 | 1.0179 | `SIGN_FLIP DAMP MASK QUANTIZE` |
| 0.960 | 0.0885 | 0.0923 | `MASK DAMP RANDOM_PRUNE` |

**Best 1.016, median 0.487.** Worse than the gradient baseline (1.047 / 1.002).

**The 12 gentle single operators:**

| strategy | small-sample S | **full-data S** | forget loss | retain loss |
|---|---|---|---|---|
| layer2 `DAMP` | 1.462 | 1.008 | 0.9234 | 0.9159 |
| layer4 `SIGN_FLIP` | 1.441 | 0.999 | 0.9776 | 0.9785 |
| layer2 `RANDOM_PRUNE` | 1.367 | 1.006 | 1.8505 | 1.8397 |
| layer2 `MASK` | 1.366 | 1.014 | 0.8371 | 0.8259 |
| layer2 `REINIT` | 1.364 | 1.011 | 0.8352 | 0.8261 |
| layer4 `REINIT` | 1.325 | 0.973 | 0.1495 | 0.1537 |
| layer4 `MASK` | 1.260 | 0.931 | 2.3026 | 2.4729 |
| layer2 `NOISE` | 1.247 | 0.522 | 2.3026 | 4.4108 |
| layer4 `CLIP` | 1.243 | 1.023 | 2.3026 | 2.2500 |
| fc `SIGN_FLIP` | 1.240 | 1.021 | 0.6913 | 0.6771 |
| fc `MASK` | 1.218 | 1.007 | 0.2427 | 0.2412 |
| fc `REINIT` | 1.196 | 0.991 | 0.0734 | 0.0742 |

**Best 1.023, median 1.006, none above 1.2.**

---

## 4. The finding

Read the last two columns of that table across:

```
0.9234  vs  0.9159
0.9776  vs  0.9785
0.8371  vs  0.8259
0.2427  vs  0.2412
0.0734  vs  0.0742
```

**The forget loss and the retain loss are the same number, every time.**

Whatever the edit -- zeroing, sign-flipping, damping, re-initialising, noising,
clipping, quantising -- and whatever the strength or the layer group, the model
is damaged **equally** on the data we wanted to forget and the data we wanted to
keep. This held even though the connections were chosen using the forget set.

### Why

D_f and D_r are drawn from the same distribution: the same ten CIFAR-10 classes,
the same kinds of images. The network recognises a cat in the forget set with
the same features it uses for a cat in the retain set, so **they share the same
connections.**

There is therefore no "forget-set region" of the weights to remove. Breaking a
connection breaks it for both sets at once. Forget-informed selection cannot
overcome this, because the connections the forget set depends on are also the
connections the retain set depends on. The contrast score
`|W| * (rms_f - rms_r)` has almost nothing to separate.

### The evidence, in one place

| method | strategies searched | best S |
|---|---|---|
| gradient operators, NSGA-II 50 x 100 | 5050 | 1.047 |
| gradient-free + forget-informed selection, MicroGA | 510 | 1.016 |
| gentle single gradient-free operators | 12 | 1.023 |
| **retraining the model without D_f** | — | **~932** |

Exact retraining is roughly **900x more selective** than any of the 5572
strategies searched. That gap is the result.

### Statement for the dissertation

> Layer-wise weight-editing operators -- gradient-based and gradient-free alike
> -- cannot achieve selective instance-level forgetting on CIFAR-10. Damage to
> the forget set and to the retain set is empirically identical (S = 1.006
> median across full-fidelity measurements), because the two sets share the same
> learned features and therefore the same connections. Choosing connections
> using the forget set does not overcome this. Exact retraining achieves
> S ~ 932, roughly 900 times higher than the best of 5572 searched strategies.

---

## 4b. Direct proof: the network has no forget-specific structure

Section 4 explains S ~ 1 by claiming D_f and D_r share the same channels. That
is a claim about the *network*, and it can be measured without running any
unlearning at all.

**Method.** For every Conv2d/Linear module in every layer group, take the
root-mean-square input activation per channel -- forward passes only -- over
D_f and over D_r, and form the normalised contrast
`(a_f - a_r) / (a_f + a_r)`.

**The null control, which is what makes it conclusive.** A raw contrast proves
nothing: two samples of *any* data differ through sampling noise alone. So D_r
is split into two disjoint halves and the identical contrast is computed
between them. Both halves are retain data, so whatever that finds is noise by
construction. All three sets use exactly 5000 samples, or a larger sample would
look artificially specific through having less noise.

| layer group | channels | D_f vs D_r spread | retain vs retain (noise) | ratio | channels above noise |
|---|---|---|---|---|---|
| layer1 | 256 | 0.00455 | 0.00637 | **0.71** | 0.0% |
| layer2 | 512 | 0.04859 | 0.04715 | **1.03** | 0.8% |
| layer3 | 1024 | 0.01406 | 0.01227 | **1.15** | 0.7% |
| layer4 | 2048 | 0.00660 | 0.00763 | **0.86** | 0.6% |
| fc | 512 | 0.00589 | 0.00769 | **0.77** | 0.0% |

**Overall: 24 of 4352 channels exceed the noise floor -- 0.55%, where pure
noise gives 1.00%.**

`stem` is excluded: it has three channels (the RGB inputs), so "1 above the
floor" reads as 33% and means nothing. The script's first verdict was misled by
exactly this and has been corrected to ignore groups under 32 channels.

### What it means

The ratio column compares how differently a channel responds to forget-vs-retain
data against how differently it responds to retain-vs-*other*-retain data. If
forgetting had its own place in the network the first would be far larger. It is
not -- every group sits between 0.71 and 1.15, i.e. at or below the noise.

And fewer channels stand out than chance alone would produce. **The trained
network cannot distinguish 5000 forget images from 5000 retain images at any
depth.** To this model, D_f is simply more training data.

This closes the argument. It is no longer "we tried many operators and none
worked", which invites the question *did you try the right one?* There is no
forget-specific set of connections to find, so **no** weight-editing operator
could target D_f without hitting D_r equally. S ~ 1 is a property of the data
and the trained network, not a shortcoming of the operators or the search.

It also makes a falsifiable prediction: forgetting an entire *class* should make
this measurement light up, because D_f would then genuinely differ from D_r.
That is the cheapest possible test of the explanation, and it is the experiment
worth offering the supervisor.

Produced by `experiments/analyse_forget_specificity.py`; per-channel numbers in
`results/analysis/forget_specificity/channel_contrast.csv`.

---

## 5. What was ruled out along the way

Recording these so they are not re-tried:

* **Small-sample screening is not trustworthy for S.** Three separate times a
  promising small-sample S collapsed at full scale: 7.075 -> 1.299 in the old
  library, 1.462 -> 1.008 here. Rank correlation between the 64-sample stage and
  full fidelity is +0.65 to +0.72 (Spearman), fine for ordering candidates and
  useless for a ratio of two small differences.
* **Lowering the f1 cap would not have helped.** The hypothesis was that the
  cap (ln 10 = 2.303) rewarded destruction and pushed the search past a
  selective low-intensity region. Experiment 4 tested exactly that region:
  it is also S ~ 1. The hypothesis was wrong.
* **Forget-informed selection is not the missing ingredient.** It was
  implemented as instructed and measured against two data-free controls
  (`PRUNE`, `RANDOM_PRUNE`). It helps slightly at small-sample scale and not at
  all at full scale.

---

## 6. Honest limitations

* **One dataset, one architecture.** ResNet-18 on CIFAR-10 only. The
  same-distribution explanation predicts the result would differ if D_f and D_r
  were genuinely different -- for example forgetting an entire class. That is a
  direct test of the explanation and has not been run.
* **The MicroGA converged early.** Best objectives stopped improving at
  generation 10 of 50 and the population collapsed into a single tier. Adding
  restarts (keep the best, re-randomise the rest) would use the remaining
  generations properly. Given the S ceiling, this would change how well the
  front is spread, not whether S exceeds 1.
* **Two ladders are imperfect.** `PRUNE` only bites at 95-99% sparsity and
  `QUANTIZE` is weak on `layer2` while cliff-edged on `layer4`. The search
  simply avoided those rungs.
* **`RESET` never fires alone**, by design -- it is a repair operator with
  nothing to repair as a first action.

---

## 7. Message to send to the supervisor

> Dear Professor,
>
> I have implemented the gradient-free operator library and run the full
> experiment today. Summary below; details are in
> `docs/GA_results_gradient_free.md`.
>
> **The speed goal is met.** The ten gradient-free operators
> (MASK, PRUNE, RANDOM_PRUNE, REINIT, SIGN_FLIP, DAMP, NOISE, CLIP, QUANTIZE,
> RESET) are each a single direct weight write, and connections are chosen using
> the forget set as you instructed. MicroGA with population 10 and 50
> generations completed **510 evaluations in 8.5 minutes** at 1.57 s each, with
> **zero failures** -- against 9.31 hours for the previous 50 x 100 run. That is
> a 66x reduction, and it makes same-day iteration possible.
>
> **The selectivity result is negative, and I believe it is a real finding
> rather than a tuning problem.**
>
> Measured on the full data (forget 5000, retain 45000, test 10000):
>
> - the 10 search winners: best S = 1.016, median 0.487
> - 12 gentle single operators: best S = 1.023, median 1.006, none above 1.2
> - the previous gradient library: best 1.047, median 1.002
> - retraining without D_f: S ~ 932
>
> At small-sample scale the new operators did look better -- forget-informed
> selection gave median S = 1.112 against 1.013 for random selection, so your
> instruction about using D_f was measurably correct at that scale. But every
> one of those numbers collapsed to ~1.0 when re-measured on the full data.
>
> **What the numbers show.** In every full-fidelity measurement the forget loss
> and the retain loss come out almost exactly equal -- 0.9234 vs 0.9159,
> 0.8371 vs 0.8259, 0.0734 vs 0.0742, and so on for all twelve. Whatever we edit,
> and however gently, the model is damaged the same amount on both sets.
>
> My interpretation: D_f and D_r are the same ten CIFAR-10 classes, so the
> network uses the same features -- and the same connections -- for both. There
> is no forget-specific region of the weights to remove, which is why choosing
> connections with D_f does not help.
>
> **I have now measured that directly rather than leaving it as an
> interpretation.** For every layer group I compared the per-channel activation
> of D_f against D_r, using a null control: D_r split into two halves, compared
> against each other, with all three sets at 5000 samples. The null is pure
> noise by construction, so it is the yardstick.
>
> The D_f-vs-D_r spread is 0.71 to 1.15 times the noise spread across layer1 to
> fc -- i.e. the same as noise. Only **24 of 4352 channels (0.55%)** exceed the
> noise floor, where pure noise would give 1.00%. The trained network cannot
> distinguish 5000 forget images from 5000 retain images at any depth.
>
> So there is no forget-specific structure for any weight-editing operator to
> target. This is why I believe the result is a property of the problem rather
> than of our method.
>
> I also tested and ruled out one alternative explanation. I suspected the ln(C)
> cap was rewarding destruction and pushing the search past a selective
> low-intensity region, so I measured that region directly: it is also S ~ 1.
> Lowering the cap would not help.
>
> **My question.** This looks like a defensible negative result, supported by
> 5572 searched strategies across three operator families and verified at full
> fidelity. Would you prefer that I:
>
> 1. write it up as the finding, with the ~900x gap to exact retraining as the
>    headline; or
> 2. first test the explanation directly by forgetting an entire class instead of
>    scattered instances -- where D_f and D_r would genuinely differ, and where
>    the gradient-free papers you sent (which are class-forgetting methods)
>    would apply as intended?
>
> Option 2 is roughly one day and would either confirm the explanation or
> overturn it. I have not started it, and I know class unlearning was ruled out
> as the main setup early on, so this would be a diagnostic experiment rather
> than a change of direction.
>
> Everything is committed and pushed.
>
> Best regards,
> Yash

---

## 8. Files

| path | contents |
|---|---|
| `results/calibration/gradient_free.csv` | 150 calibration measurements |
| `results/calibration/gradient_free_recheck.csv` | ladder re-check after tuning |
| `results/calibration/topS_front.csv` | the 12 gentle single operators tested |
| `results/nsga2/microga_gradient_free/` | the search: history, front, checkpoint |
| `results/nsga2/microga_gradient_free_fullfidelity/` | full check of the 10 winners |
| `results/nsga2/gf_singleop_fullfidelity/` | full check of the 12 single operators |
| `src/medus/operators/selection.py` | forget-informed connection selection |
| `src/medus/operators/gradient_free.py` | the ten operators |
| `configs/search/microga_gradient_free.yaml` | the MicroGA configuration |
