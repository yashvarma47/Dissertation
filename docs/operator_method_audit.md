# Operator atomicity audit (Phase 6e)

**Rule (supervisor-confirmed).** The MED-US lookup table may contain only
**atomic / basic layer-wise operators** as selectable entries. Full published
*methods* — AMUN, SCRUB, Fisher Forgetting, Boundary Expand, the full
Fine-Tuning method, the full SalUn method, and any influence / distillation /
Bayesian / certified method — are **baseline / reference material only** and must
never appear inside a chromosome.

**Definition used throughout this audit.** An entry is *atomic* if applying it to
one layer group performs **exactly one** of:

* one loss and one update loop over one data source; or
* one loss and one update loop over several data sources combined into a
  **single** backward pass; or
* one direct parameter write.

Auxiliary work that produces no parameter update — generating target labels from
a frozen copy, estimating a Fisher matrix, ranking weights by saliency — does not
break atomicity, because it changes nothing. What breaks atomicity is a **second
update** the chromosome cannot see, dose, or remove.

Every selectable entry states its single action in the `atomic_action:` field of
`configs/operators/lookup.yaml`, and `tests/test_config.py` fails if a selectable
entry is missing it or is marked non-atomic.

---

## 1. Audit results

### 1a. Atomic operators — kept unchanged

Already atomic before the audit; implementation and calibration untouched.

| ID | Name | Single atomic action | Why it passes |
|---|---|---|---|
| g0 | `GA` | one update loop over `D_f` descending `-CE(f(x_f), y_f)` | one loss, one loader, one loop |
| g1 | `FT` | one update loop over `D_r` descending `CE(f(x_r), y_r)` | one loss, one loader, one loop |
| g3 | `BS` | one update loop over `D_f` descending `CE(f(x_f), y_adv)` | frozen copy generates labels only, is never updated, and is dropped in `cleanup()`; there is no second stage |
| g6 | `NEGGRAD_PLUS` | one update loop descending `α·CE(retain) − (1−α)·CE(forget)` | **two loaders but one loss and one backward per step** — a single action, verified against `neggrad.py` |
| s4 | `WNOISE` | one direct noise write | no data, no optimiser |

Two of these deserve their reasoning spelled out, because a superficial reading
would demote them.

**`BS` is atomic even though it deep-copies the model.** The supervisor's rule
explicitly permits a frozen copy *for target-label generation*. The copy is
`eval()`-mode, has `requires_grad=False` on every parameter, and receives no
optimiser. Exactly one set of parameters is ever written: the active group's.

**`NEGGRAD_PLUS` is atomic even though it reads two loaders.** Atomicity is
about *updates*, not *inputs*. The reference performs one `loss.backward()` and
one `optimizer.step()` per iteration on the combined loss. Splitting it into "GA
then FT" would be a genuinely different algorithm — the joint gradient cancels
where the two objectives conflict, which sequential steps cannot do.

### 1b. Adapted atomic operators — one action extracted from a larger method

The method itself is **not** in the library; only the single action is.

| ID | Name | Extracted action | Method it came from (not selectable) |
|---|---|---|---|
| g7 | `RL_FORGET` | one update loop over `D_f` with uniformly resampled labels | the RL method (`RL`, g2), which adds a retain pass |
| s1 | `SALUN` | one masked parameter write, `θ ← θ⊙m + θ_anchor⊙(1−m)` | the SalUn method, which threads the mask into a whole fine-tuning run |
| s2 | `WFISHER` | one WoodFisher-corrected influence write | Fisher Forgetting (`FF`, s3) |
| s5 | `L1_SHRINK` | one soft-thresholding write, `θ ← sign(θ)·max(\|θ\|−λ, 0)` | l1-sparse fine-tuning (`L1_SPARSE`, s0) |
| s6 | `EWC_PB` | one Fisher-weighted pull-back write, `θ ← θ − λ·F̂⊙(θ−θ_anchor)` | EWC, which adds that penalty to a task loss and trains |

All five are marked `provenance: adapted-atomic` — a new status added in this
phase, distinct from `reimplemented-verified` (a faithful reimplementation of a
whole method body) and from `adapted` (reference code actually reused, which
still applies to nothing in MED-US).

### 1c. Composite entries — demoted to baseline reference

Implemented and runnable, so published-baseline numbers can still be reported,
but `selectable: false`. **No chromosome can reach them.**

| ID | Name | The two actions it bundles | Atomic replacement |
|---|---|---|---|
| g2 | `RL` | (1) random-label update on `D_f`, then (2) true-label update on `D_r` | `RL_FORGET` (g7); the retain half is `FT` (g1) |
| s0 | `L1_SPARSE` | (1) retain-set gradient descent `CE(f(x_r), y_r)`, plus (2) an L1 penalty | `L1_SHRINK` (s5); the retain half is `FT` (g1) |

Both hid the *same* structural problem: a second update the chromosome could
neither dose nor remove. `L1_SPARSE` was worse, because the hidden action was a
**gradient-descent step sitting inside the smoothing channel** — the `s` gene was
silently buying a `g`-gene action.

Removing the hidden action is not cosmetic. Section 3 shows it moved
`RL_FORGET`'s entire usable range by an order of magnitude.

### 1d. Full methods — reference only, unchanged

| ID | Name | Why it is a method, not an operator |
|---|---|---|
| g4 | `BE` | multi-stage: extends the classifier with an extra logit, trains towards it, removes it |
| g5 | `AMUN` | full pipeline: PGD-L2 generation for every forget sample, then fine-tuning on the augmented set |
| s3 | `FF` | full-model Fisher estimation followed by curvature-scaled noise across the whole network |

Also out of scope and never declared: SCRUB and every other teacher–student
method, and any influence / distillation / Bayesian / certified method. The
`NEGGRAD_PLUS` entry is the **extracted NegGrad+ update only**; SCRUB itself is
not in the table at all.

---

## 2. ID stability and the gene remapping

**No lookup ID was renumbered.** Demoted entries keep their original IDs; the
atomic replacements were **appended** at the next free IDs.

| | Before | After |
|---|---|---|
| gradient entries | 0–6 | 0–7 (`RL_FORGET` appended at 7) |
| smoothing entries | 0–4 | 0–6 (`L1_SHRINK` at 5, `EWC_PB` at 6) |
| selectable gradient IDs | `(0, 1, 2, 3, 6)` | `(0, 1, 3, 6, 7)` |
| selectable smoothing IDs | `(0, 1, 2, 4)` | `(1, 2, 4, 5, 6)` |

What **did** change is which IDs are selectable, and therefore what each **gene
value** means — genes index into the selectable tuple, not into the table. The
full mapping:

**Gradient gene (`g`)**

| Gene | Before | After |
|---|---|---|
| 0 | `GA` | `GA` |
| 1 | `FT` | `FT` |
| 2 | `RL` *(demoted)* | `BS` |
| 3 | `BS` | `NEGGRAD_PLUS` |
| 4 | `NEGGRAD_PLUS` | `RL_FORGET` |

**Smoothing gene (`s`)**

| Gene | Before | After |
|---|---|---|
| 0 | `L1_SPARSE` *(demoted)* | `SALUN` |
| 1 | `SALUN` | `WFISHER` |
| 2 | `WFISHER` | `WNOISE` |
| 3 | `WNOISE` | `L1_SHRINK` |
| 4 | — | `EWC_PB` |

**Nothing recorded is invalidated by this.** No population search has been run,
so no genome exists whose meaning changes. Past SEC result files record
`operator_id` (the stable lookup ID) and `operator_name`, not the gene value, so
they stay interpretable. The shift is recorded here rather than applied silently,
which was the explicit requirement.

### How the rule is enforced in code

Selectability is a property of `configs/operators/lookup.yaml`, read once by
`registry.selectable_operator_ids()`, which is the **only** thing
`ChromosomeBounds.from_registry` builds from. Three guards make a regression
loud rather than silent:

1. `selectable_operator_ids` raises `NotImplementedError` if an entry is marked
   selectable but has no implementation — so a typo cannot open a hole that only
   fails halfway through an expensive SEC call.
2. `tests/test_config.py::test_every_selectable_operator_is_atomic` fails if any
   selectable entry is not marked `atomic: true` with an `atomic_action`.
3. `tests/test_config.py::test_known_composite_methods_are_not_selectable` pins
   `RL`, `BE`, `AMUN`, `L1_SPARSE` and `FF` by name, so accidentally
   re-promoting one fails with a message naming the method that came back.

---

## 3. What the cleanup actually changed in behaviour

Two of the three changed operators behave measurably differently, which is the
point: the composite entries were not merely untidy, they were doing extra work.

### `RL` → `RL_FORGET`: the retain pass was worth an order of magnitude

Measured on `layer4`, `batch_cap = 8`, baseline `1.0000 / 0.9502`:

| lr | composite `RL` (forget + retain) | atomic `RL_FORGET` (forget only) |
|---|---|---|
| 0.01 | 1.0000 / 0.9434 | 0.6895 / 0.6133 |
| 0.03 | 0.9980 / 0.9365 | 0.0879 / 0.0889 |
| 0.1 | 0.9902 / 0.9248 | 0.0254 / 0.0439 |
| 0.3 | 0.9688 / 0.9121 | 0.0879 / 0.1006 |
| 0.7 | 0.9062 / 0.8770 | 0.1406 / 0.1289 |

The retain pass was repairing the collateral damage on every epoch, which is why
the composite ladder could run all the way to `lr = 0.7` while staying at
`forget_acc = 0.91`. Stripped of it, the model is destroyed by `lr = 0.03`. The
usable range moved down by roughly 10×, and the ladder had to be rebuilt from
scratch — inheriting it would have made all five levels read "model destroyed".

This is the clearest single piece of evidence for the supervisor's rule: one gene
value was buying a forgetting action *and* a hidden utility repair, and the
search could not have separated them.

### `L1_SPARSE` → `L1_SHRINK`: a pathology removed, not just an action

`L1_SPARSE`'s levels 4–5 were recorded in Phase 6d as "collapse". Re-reading
them during this audit shows they were **overshoot**, not sparsification: the
update is a step of `−lr·α·sign(θ)`, so once `lr·α` exceeds the weight scale a
weight is driven *past* zero and its sign flips every step.

The atomic replacement is the proximal operator of the same penalty,
`θ ← sign(θ)·max(|θ| − λ, 0)`, which clamps at zero by construction. A weight can
reach zero but can never change sign
(`tests/test_operators.py::test_l1_shrink_never_flips_a_sign`, checked at a
strength far past the ladder). The result is a strictly monotone response with no
cliff, and — since it needs no loader, optimiser or backward pass — the cheapest
operator in the library alongside `WNOISE`.

### `BS` and `NEGGRAD_PLUS`: audited, unchanged, not flagged

Both were examined against the atomicity definition and pass, for the reasons in
§1a. Their implementations and calibrated ladders are untouched.

---

## 4. Final library

**5 selectable gradient + 5 selectable smoothing operators**, all atomic, all
with intensity levels 0–5 where 0 is a verified no-op.

| Gene | Gradient (`g`) | Smoothing (`s`) |
|---|---|---|
| 0 | `GA` — Gradient Ascent Forget Update | `SALUN` — Saliency-Masked Restore Update |
| 1 | `FT` — Gradient Descent Retain Update | `WFISHER` — WoodFisher-Weighted Direct Update |
| 2 | `BS` — Boundary-Label Forget Update | `WNOISE` — Relative Weight Noise |
| 3 | `NEGGRAD_PLUS` — Joint Ascent–Descent Update | `L1_SHRINK` — L1 Shrinkage Update |
| 4 | `RL_FORGET` — Random-Label Forget Update | `EWC_PB` — Fisher-Weighted Pull-Back Update |

Non-selectable, kept in the table at their original IDs: `RL` (g2), `BE` (g4),
`AMUN` (g5), `L1_SPARSE` (s0), `FF` (s3).

### A structural note for the dissertation

The smoothing channel now contains **two damage limiters** that revert part of a
preceding gradient update, weighting by opposite quantities:

| Operator | Weights by | Keeps | Shape |
|---|---|---|---|
| `SALUN` | `\|grad\|` on `D_f` | forget-salient change | hard top-`k` mask |
| `EWC_PB` | Fisher on `D_r` | retain-unimportant change | soft graded pull |

Both are **inverted in direction** relative to every gradient operator: rising
intensity means *less* forgetting and *more* retained utility. Level 5 means
"strongest protection", not "most forgetting". Reading their ladders as though
higher = more forgetting would invert their meaning, and this is noted in the
lookup table beside both.

They are also both **no-ops without a preceding gradient action on the same
group** — reported explicitly (`no_snapshot`) rather than skipped silently,
because it means the chromosome is spending an `s` gene on nothing.
