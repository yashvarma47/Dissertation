# Report to supervisor — gradient-free experiments

**Date:** 26 August 2026
**Covers:** everything since the instruction that connections must be chosen
using D_f
**Repository:** all code, configs and results committed and pushed

---

## Summary

Your gradient-free operator library is implemented and the speed target is met:
**8.5 minutes instead of 9.31 hours**, a 66x reduction, with zero failures.

Selectivity did not improve. Across **10,534 evaluated strategies** and
**162 full-fidelity confirmations**, no configuration exceeded **S = 1.158**.
Exact retraining achieves **S ~ 932**.

I have measured *why*, and tested and rejected two alternative explanations.

---

## 1. What was implemented

**The ten operators**, each a single direct weight write, no forward or backward
pass: `MASK`, `PRUNE`, `RANDOM_PRUNE`, `REINIT`, `SIGN_FLIP`, `DAMP`, `NOISE`,
`CLIP`, `QUANTIZE`, `RESET`.

**Forget-informed connection selection**, as you instructed. Each weight scores
`|W| * (rms_f - rms_r)`, computed from forward passes over D_f and D_r
separately, so the connections chosen are those the forget set drives and the
retain set does not. Gradient-free throughout.

**Two data-free controls kept deliberately**: `PRUNE` selects by weight
magnitude, `RANDOM_PRUNE` at random. Without them, "forget-informed selection
works" could not be tested, only asserted.

**Calibration**: all ten operators at all five intensities across three layer
groups, 150 measurements. Six ladders were healthy; four were not and were
re-tuned against the measured values (`PRUNE` was inert at every level,
`QUANTIZE` was a cliff rather than a ladder).

---

## 2. Speed — the goal is met

| | previous 50 x 100 gradient run | MicroGA gradient-free |
|---|---|---|
| wall clock | 9.31 hours | **8.5 minutes** |
| per evaluation | 7.661 s | **1.571 s** |
| failures | 2 | **0** |
| cache reuse | 13.5% | 36.7% |

Nothing can diverge now: these operators edit weights directly rather than
descending a loss. Same-day iteration is possible, which is what the whole
change was for.

---

## 3. Selectivity — every experiment

`S = (forget loss gained) / (retain loss paid)`, measured at full fidelity
(forget 5000, retain 45000, test 10000). S = 1 means damage is indiscriminate.

### 3.1 Your library with forget-informed selection

| | best S | median S |
|---|---|---|
| 10 search winners | 1.016 | 0.487 |
| 12 gentle single operators | 1.023 | 1.006 |

At small-sample scale these looked much better -- forget-informed selection gave
median 1.112 against 1.013 for random, so your instruction was measurably
correct *at that scale*. Every one of those numbers collapsed to ~1.0 on the
full data.

### 3.2 Selector comparison (three arms, identical except the selector)

| selector | best S | useful | wrecked |
|---|---|---|---|
| random (null model) | 1.003 | 2 | 8 |
| magnitude (data-free) | **1.097** | 4 | 4 |
| forget-informed, per instance | 1.000 | **0** | 8 |

The forget-informed arm produced **no usable candidates at all** -- every
strategy it found had damaged the retain set more than the forget set.

### 3.3 Damage-controlled repeat

Removing the two most destructive operators (`REINIT`, `SIGN_FLIP`) and capping
intensity at levels 1-2 fixed the *experiment*: the forget-informed arm went
from 0 usable candidates to 6, and had the fewest wrecked models of any arm.

| selector | best S | useful | wrecked |
|---|---|---|---|
| random | 1.000 | 1 | 8 |
| magnitude | **1.121** | 7 | 3 |
| forget-informed | 1.017 | 6 | **2** |

Selectivity still did not move, and the data-free magnitude selector still won.

### 3.4 Objective diagnosis

I tested whether the objective itself was the problem: `f1 = -min(L_f, ln C)`
rewards reaching the forget-loss ceiling, and the fronts were full of models
sitting exactly there.

**Re-scoring 132 saved candidates** under alternative objectives, no GPU:

| f1 | front | wrecked | best S | median retain loss |
|---|---|---|---|---|
| `-min(L_f, ln C)` (current) | 91 | 24 | 1.121 | 0.8469 |
| `\|L_f - ln C\|` | 91 | 24 | 1.121 | 0.8469 |
| `\|L_f - 0.1873\|` (target the reference) | 22 | 5 | 1.121 | **0.0108** |

Note the middle row is **not a different objective**: below the cap, minimising
`|L_f - ln C|` and minimising `-min(L_f, ln C)` both reduce to maximising `L_f`,
so they give identical fronts. Reporting rather than absorbing it silently.

**Then a full search under the reference-band objective**, three selectors:

| selector | best S | median retain loss (before -> after) |
|---|---|---|
| random | 1.042 | 3.2807 -> 1.3450 |
| magnitude | **1.158** | 0.5130 -> **0.0399** |
| forget-informed | 1.014 | 2.2097 -> **0.0334** |

**Front quality improved enormously** -- median retain loss fell 13x and 66x,
test loss by two thirds. The searches stopped destroying the model.
**Selectivity moved 1.121 -> 1.158**, about 3%, still inside the band every
configuration has produced.

---

## 4. Why: there is no forget-specific structure to target

This is the measurement I would most like your view on, because it explains
everything above without reference to any operator or search.

For every layer group I compared per-channel activation on D_f against D_r --
**with a null control**: D_r split into two disjoint halves, compared against
each other, all three sets at exactly 5000 samples. The null is noise by
construction, so it is the yardstick.

| layer group | channels | D_f vs D_r | retain vs retain (noise) | ratio |
|---|---|---|---|---|
| layer1 | 256 | 0.00455 | 0.00637 | **0.71** |
| layer2 | 512 | 0.04859 | 0.04715 | **1.03** |
| layer3 | 1024 | 0.01406 | 0.01227 | **1.15** |
| layer4 | 2048 | 0.00660 | 0.00763 | **0.86** |
| fc | 512 | 0.00589 | 0.00769 | **0.77** |

**24 of 4352 channels exceed the noise floor -- 0.55%, where pure noise gives
1.00%.** Fewer channels stand out than chance alone would produce.

The trained network cannot distinguish 5000 forget images from 5000 retain
images at any depth. D_f and D_r are the same ten CIFAR-10 classes, so the
network uses the same features -- and the same connections -- for both. There is
no forget-specific region of the weights to remove, which is exactly why
choosing connections with D_f does not help.

---

## 5. Two explanations tested and rejected

Recording these so they are not re-attempted.

**"The intensity ladders were pushing the search into destruction."** Tested by
restricting to levels 1-2 and removing the destructive operators. Front quality
improved; S did not (section 3.3).

**"The capped f1 was hiding better candidates."** Tested twice -- by re-scoring
132 saved candidates and by running a new search under the reference-band
objective. Front quality improved dramatically; S did not (section 3.4).

A logical point that constrains this: **S is computed from the forget and retain
losses, so no choice of f1 can change any candidate's S.** An objective only
decides which candidates are selected. Re-ranking can reveal a selective
candidate that was found and buried; it cannot create one that was never
evaluated. None was buried.

---

## 6. Totals

| | |
|---|---|
| evaluated strategies | **10,534** |
| full-fidelity confirmations | **162** |
| operator families | 3 (gradient, gradient-free, gradient-free restricted) |
| selectors compared | 5 |
| objective formulations compared | 4 |
| best S ever measured | **1.158** |
| retraining without D_f | **~932** |

---

## 7. What I believe this shows

Layer-wise weight-editing operators -- gradient-based or gradient-free -- cannot
achieve selective *instance-level* forgetting on CIFAR-10. The forget and retain
sets share the same learned features and therefore the same connections, so any
edit damages both equally. This is a property of the problem rather than of the
operators, the selector, the objective or the search algorithm, each of which
has now been varied independently while S stayed near 1.

I want to be careful not to overstate it: this is **one dataset and one
architecture**, and the forget set is a random sample of the same classes as the
retain set.

---

## 8. Proposed next experiment, and the question for you

The explanation makes a falsifiable prediction. If the ceiling exists because
D_f and D_r are statistically identical, then making them genuinely *different*
should break it.

**Forget an entire class instead of scattered instances.** The channel
measurement in section 4 should then show real structure rather than noise, and
the operators should become selective. If it does not, my explanation is wrong
and the cause lies elsewhere.

It is roughly one day, it reuses everything already built, and it is also the
setting the three gradient-free papers you sent were designed for -- two of them
are class-forgetting methods.

**My question:** should I run that contrast, or would you prefer I write up the
instance-level result as it stands? I am conscious that class unlearning was
ruled out as the main setup early on, so I would run this as a diagnostic to
explain the negative result rather than as a change of direction.

Everything is committed and pushed, and every number above is reproducible from
the repository.
